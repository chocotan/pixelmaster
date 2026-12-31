//! File encoders for a bounded typed raster. No full Frame or full output Vec.
#[cfg(test)]
#[path = "test_support/public_bounded_export.rs"]
mod public_tests;
use anyhow::{ensure, Context, Result};
use pm_gpu_engine::export::{product_renderer::{execute_to_raster, ExportProductRenderer, TypedRaster, ExportPoint, ExportResult, JobSnapshot,
    JobSnapshotCurrent, PrivateOutput, RasterReader, Reservation, TransactionalEncoder},
    portrait_checkpoint::CheckpointMemory, ExportFormat, ExportJob, ExportReport, OutputContract,
    SourceDescriptor, SourceReader, SourceWindow};
use pm_render_contract::{ElementType, RenderExtent};
use std::{cell::RefCell, io::{BufWriter, Seek, Write}, path::Path};

const ENCODE_IO_BUF_BYTES: usize = 256 * 1024;
const ENCODE_STRIP_BUDGET: usize = 256 * 1024;

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            crc = if (crc & 1) != 0 { (crc >> 1) ^ 0xedb8_8320 } else { crc >> 1 };
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

fn crc32_update(mut crc: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        crc = (crc >> 8) ^ CRC32_TABLE[((crc ^ u32::from(b)) & 0xff) as usize];
    }
    crc
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BoundedFileFormat { OpenExr, Jpeg { quality: u8 }, Png, Tiff }
pub struct BoundedFileEncoder { pub format: BoundedFileFormat, pub exif_tiff: Option<Vec<u8>> }
#[derive(Clone,Copy,Debug)]
pub struct BoundedSourceMetadata {pub as_shot_wb:Option<crate::AsShotWb>,pub exposure_bias:f32}
impl super::WgpuBackend {
    pub fn load_bounded_source_reader(&self,reader:RasterReader,
        metadata:BoundedSourceMetadata)->Result<pm_gpu_engine::export::product_renderer::BoundedSourceOwner> {
        let descriptor=reader.descriptor();descriptor.validate()?;
        let info=super::wgpu_params::GpuSourceInfo {width:descriptor.extent.width,height:descriptor.extent.height,
            encoding:descriptor.encoding,as_shot_wb:metadata.as_shot_wb,exposure_bias:metadata.exposure_bias};info.validate()?;
        let mut state=self.state()?;
        ensure!(state.private_file_cache.is_none(), "source replacement conflicts with private file export");
        let owner=self.engine.load_bounded_source_reader(reader)?;
        *state=super::state::BackendState {source:Some(info),..Default::default()};Ok(owner)
    }
}
/// Object-safe bridge for RenderBackend/SDK. Implementations use the owner's publication
/// lock and captured native witness; they must not re-enter backend/engine render locks.
pub trait BoundedExportGuard {
    fn validate_backend(&self, actual:&crate::backend::snapshot::BackendRevisionSnapshot)->Result<()>;
    fn check(&self, expected: &JobSnapshot, point: ExportPoint) -> Result<()>;
    fn commit(&self, expected: &JobSnapshot, publish: &mut dyn FnMut() -> Result<()>) -> Result<()>;
}
struct FileGuard<'a>(&'a dyn BoundedExportGuard);
impl JobSnapshotCurrent for FileGuard<'_> {
    fn check(&self, expected:&JobSnapshot, point:ExportPoint)->Result<()> {self.0.check(expected,point)}
    fn commit<T>(&self, expected:&JobSnapshot, publish:impl FnOnce()->Result<T>)->Result<T> {
        let mut publish=Some(publish);let mut value=None;
        self.0.commit(expected,&mut || {value=Some(publish.take().context("file publication callback invoked twice")?()?);Ok(())})?;
        value.context("file publication callback was not invoked")
    }
}
pub struct BoundedExportRequest<'a> {
    pub params: &'a crate::AdjustParams,
    pub snapshot: &'a JobSnapshot,
    pub current: &'a dyn BoundedExportGuard,
    pub ledger: std::sync::Arc<dyn pm_gpu_engine::export::portrait_checkpoint::CheckpointLedger>,
    pub source_owner: Option<&'a pm_gpu_engine::export::product_renderer::BoundedSourceOwner>,
    pub target: &'a Path,
    pub spool_directory: &'a Path,
    pub format: BoundedFileFormat,
    pub tile_edge: u32,
    pub host_limit: u64,
}
impl super::WgpuBackend {
    /// Public full native S1-S7 producer. SDK owns cancellation and final publication locking.
    pub fn export_file_with_snapshot(&self, request: BoundedExportRequest<'_>) -> Result<ExportResult> {
        use pm_gpu_engine::{export::{product_renderer::with_product_renderer,Halo,TilePlan},
            passes::s5_tone_local::hdr::NativeHdrParams,uniforms::local::LocalControlRecord};
        request.snapshot.validate()?;
        ensure!((1..=512).contains(&request.tile_edge),"bounded production tile edge must be 1..512");
        let current=FileGuard(request.current);JobSnapshotCurrent::check(&current,request.snapshot,ExportPoint::BeforeTile)?;
        let state=self.state()?;
        let source=state.source.context("no wgpu source loaded")?;
        let params=state.source_params(request.params)?;
        let (width,height)=params.crop.frame(crate::crop::SourceSize {width:source.width,height:source.height})
            .map_err(anyhow::Error::msg)?.native_size();
        let mut parameters=crate::HalideParameterSnapshot::new(request.snapshot.revisions.params_revision,params,[])?;
        let hdr=request.format==BoundedFileFormat::OpenExr;
        if hdr {ensure!(params.hdr_enabled,"EXR requires actual HDR controls");parameters=parameters.with_hdr_export()?;}
        let parameters=parameters.render_parameters();let output=OutputContract::from_parameters(&parameters)?;
        let mut packed=super::wgpu_params::pack_with_geometry_for_output(&params,source,width,height,self.engine.has_geometry_sidecar()?,output.format())?;
        let (effective_sidecars, lut_size)=state.effective_color_sidecars(&params)?;
        super::state::BackendState::patch_color_params(&mut packed,&effective_sidecars,lut_size);
        let records=super::wgpu_params::local_records(&params)?.into_iter().map(|r|LocalControlRecord {mask:u32::from(r.mask),semantic:u32::from(r.semantic),values:r.values}).collect::<Vec<_>>();
        let local_color=super::wgpu_params::local_color_sidecars(&params)?;
        let portrait=super::wgpu_params::portrait::pack(&params)?;
        let native_hdr=hdr.then(||NativeHdrParams::new(params.hdr_enabled,params.hdr_max_ev,true,
            [params.sdr_brightness,params.sdr_contrast,params.sdr_highlights,params.sdr_shadows,params.sdr_whites,params.sdr_clarity])).transpose()?;
        let admitted = std::cell::Cell::new(false);
        let backend_snapshot = |n: &pm_gpu_engine::revision_snapshot::GpuRevisionWitness| {
            use crate::backend::snapshot::{BackendRevisionSnapshot,AcceptedGraphNode,WgpuSidecarSnapshot};
            let s=&n.sidecars;
            BackendRevisionSnapshot::Wgpu {source_content:n.source_content,sidecars:WgpuSidecarSnapshot {
                source:s.source,mask_bank:s.mask_bank,ai_mask:s.ai_mask,portrait_mask:s.portrait_mask,active_face:s.active_face,
                geometry:s.geometry,optical_lut:s.optical_lut,relight:s.relight,local_curve:s.local_curve,repair:s.repair,repair_strength_bits:s.repair_strength_bits,
                analysis_key:s.analysis_key,statistics_key:s.statistics_key.map(|k|(k.source_id,k.source_revision,k.source_analysis_revision,k.mask_revision,k.semantic_revision,k.active_face,k.denoise_bits)),
                custom_key:s.custom_key.map(|k|(k.source_id,k.source_revision,k.mask_revision,k.semantic_revision,k.controls_hash)),local_data_key:s.local_data_key},
                accepted_graph:n.graph_keys.iter().map(|k|AcceptedGraphNode {node:k.node as u8,upstream:k.upstream,parameters:k.parameters,sidecars:k.sidecars,
                    roi:[k.roi.origin_x,k.roi.origin_y,k.roi.width,k.roi.height,k.roi.canvas_width,k.roi.canvas_height,k.roi.mip]}).collect(),
                curves:state.curves.channels.clone(),local_curves:state.local_curves.banks.iter().map(|b|b.channels.clone()).collect(),raw_amount:state.raw_amount}
        };
        self.engine.with_export_resources(request.ledger,|resources| {
            use crate::backend::snapshot::AcceptedGraphNode;
            let n=&resources.witness;
            let points=state.curves.channels.iter().map(Vec::len).sum::<usize>()
                +state.local_curves.banks.iter().flat_map(|b|b.channels.iter()).map(Vec::len).sum::<usize>();
            let _snapshot_host=Reservation::new(resources.ledger.clone(),CheckpointMemory {
                host_bytes:n.graph_keys.len()as u64*std::mem::size_of::<AcceptedGraphNode>()as u64
                    +state.local_curves.banks.len()as u64*std::mem::size_of::<[Vec<(f32,f32)>;4]>()as u64+points as u64*8,
                ..Default::default()})?;
            request.current.validate_backend(&backend_snapshot(n))?;
            admitted.set(true);
            if resources.source.is_f32() && state.raw_amount.is_none() {
                request.source_owner.context("reader-backed source requires its actual sealed source owner")?.require(&resources.witness,&resources.ledger)?;
            }
            ensure!(resources.witness.source_content.0==request.snapshot.revisions.source_id
                && resources.witness.source_content.1==request.snapshot.revisions.source_revision,"actual backend source differs from snapshot");
            let descriptor=resources.source_input_descriptor(&portrait,hdr);
            let plan=TilePlan::new(RenderExtent::source(width,height)?,request.tile_edge,Halo::new(0)?)?;
            let job=ExportJob::new(plan,descriptor,request.snapshot.revisions,parameters,
                pm_gpu_engine::texture_pool::DEFAULT_TEXTURE_BUDGET,request.host_limit)?;
            with_product_renderer(resources,&job,packed,portrait,native_hdr,&effective_sidecars,&records,&local_color,
                request.spool_directory,request.snapshot,&current,|source,renderer| {
                    let revision=pm_gpu_engine::graph::node::fingerprint(&format!("{:?}{:?}{:?}",request.snapshot,params,request.format)).max(1);
                    render_bounded_export(&job,request.snapshot,&current,source,renderer,revision,request.target,request.format)
                })
        }).map_err(|error| crate::backend::export_file::bind_retry_witness(error, admitted.get(), backend_snapshot))
    }
}
impl TransactionalEncoder for BoundedFileEncoder {
    fn output_limit(&self, d: SourceDescriptor, output: OutputContract) -> Result<u64> {
        match (self.format, output.format()) {
            (BoundedFileFormat::OpenExr, ExportFormat::HdrRgba32Float) => {
                ensure!(d.element_type == ElementType::F32, "EXR requires actual final F32 raster");
                Ok(d.extent.pixels() * 16 + u64::from(d.extent.height) * 32 + 65536)
            },
            (BoundedFileFormat::Jpeg { quality }, ExportFormat::SdrRgba8) => {
                ensure!((1..=100).contains(&quality), "JPEG quality must be 1..100");
                Ok(d.extent.pixels() * 24 + 131_072)
            },
            (BoundedFileFormat::Png | BoundedFileFormat::Tiff, ExportFormat::SdrRgba8) => Ok(d.extent.pixels() * 4 + u64::from(d.extent.height) * 64 + 131_072),
            _ => anyhow::bail!("requested file format does not match native HDR/SDR output contract"),
        }
    }
    fn encode(&mut self, pixels: &mut RasterReader, output: OutputContract,
        file: &mut PrivateOutput, guard: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        ensure!(std::sync::Arc::ptr_eq(pixels.ledger(), file.ledger()), "encoder/raster use different ledgers");
        self.output_limit(pixels.descriptor(), output)?;
        pixels.verify()?; guard()?;
        match self.format {
            BoundedFileFormat::OpenExr => encode_exr(pixels, output, file, guard),
            BoundedFileFormat::Jpeg { quality } => encode_jpeg(pixels, file, quality, self.exif_tiff.as_deref(), guard),
            BoundedFileFormat::Png => encode_png(pixels, file, self.exif_tiff.as_deref(), guard),
            BoundedFileFormat::Tiff => encode_tiff(pixels, file, self.exif_tiff.as_deref(), guard),
        }?;
        pixels.verify()?; guard()?; file.flush()?; Ok(())
    }
}
struct DeviceChecked<'a,C> {current:&'a C,device:&'a dyn Fn()->Result<()>}
impl<C:JobSnapshotCurrent> JobSnapshotCurrent for DeviceChecked<'_,C> {
    fn check(&self,s:&JobSnapshot,p:ExportPoint)->Result<()> {(self.device)()?;self.current.check(s,p)}
    fn commit<T>(&self,s:&JobSnapshot,publish:impl FnOnce()->Result<T>)->Result<T> {
        self.current.commit(s,||{(self.device)()?;publish()})
    }
}
/// The production late-stage job entry. Originals, real S3 stream reader and all immutable
/// global materials belong to the renderer's typed snapshot. No full output Frame/Vec exists.
#[allow(clippy::too_many_arguments)]
pub fn render_bounded_export<C: JobSnapshotCurrent, S: SourceReader + ?Sized>(
    job: &ExportJob, snapshot: &JobSnapshot, current: &C, source: &mut S,
    renderer: &mut ExportProductRenderer<'_, '_, C>, output_revision: u64,
    target: &Path, format: BoundedFileFormat,
) -> Result<ExportResult> {
    snapshot.validate()?;
    ensure!(output_revision != 0 && output_revision != snapshot.revisions.source_revision,
        "final output producer is missing/aliases original source");
    current.check(snapshot, ExportPoint::BeforeTile)?;
    let output=job.output();
    let descriptor=SourceDescriptor {extent:job.plan().output_extent(),identity:(snapshot.revisions.source_id,output_revision),
        encoding:if output.format()==ExportFormat::HdrRgba32Float {pm_render_contract::SourceEncoding::LinearSrgb}
            else {pm_render_contract::SourceEncoding::GammaSrgb},
        element_type:if output.format()==ExportFormat::HdrRgba32Float {ElementType::F32}else{ElementType::U8}};
    let ledger=renderer.ledger().clone();
    let mut encoder=BoundedFileEncoder {format, exif_tiff: None};
    let limit=encoder.output_limit(descriptor,output)?;
    let mut file=PrivateOutput::create(target,limit,ledger.clone())?;
    let directory=target.parent().filter(|p|!p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut raster=TypedRaster::create(directory,descriptor,job.plan(),ledger)?;
    let windows=renderer.source_windows();
    let (report,mut pixels)=execute_to_raster(job,snapshot,current,source,&windows,renderer,&mut raster)?;
    let device=||renderer.check_device();let checked=DeviceChecked {current,device:&device};
    encoder.encode(&mut pixels,output,&mut file,&mut ||JobSnapshotCurrent::check(&checked,snapshot,ExportPoint::EncodeBlock))?;
    file.commit(snapshot,&checked,report,descriptor,output)
}
/// Entry for SDK/NAPI once the production renderer has sealed all exact final pixels.
/// The owner performs the final current check AND rename under its publication lock.
pub fn encode_bounded_export(pixels: &mut RasterReader, output: OutputContract,
    report: ExportReport, snapshot: &JobSnapshot, current: &impl JobSnapshotCurrent,
    target: &Path, format: BoundedFileFormat) -> Result<ExportResult> {
    encode_bounded_export_with_exif(pixels, output, report, snapshot, current, target, format, None)
}

pub fn encode_bounded_export_with_exif(pixels: &mut RasterReader, output: OutputContract,
    report: ExportReport, snapshot: &JobSnapshot, current: &impl JobSnapshotCurrent,
    target: &Path, format: BoundedFileFormat, exif_tiff: Option<Vec<u8>>) -> Result<ExportResult> {
    snapshot.validate()?; current.check(snapshot, ExportPoint::BeforeEncode)?;
    let mut encoder = BoundedFileEncoder { format, exif_tiff };
    let limit = encoder.output_limit(pixels.descriptor(), output)?;
    let mut file = PrivateOutput::create(target, limit, pixels.ledger().clone())?;
    encoder.encode(pixels, output, &mut file, &mut || current.check(snapshot, ExportPoint::EncodeBlock))?;
    file.commit(snapshot, current, report, pixels.descriptor(), output)
}
fn row(pixels: &mut RasterReader, y: u32, destination: &mut [u8]) -> Result<()> {
    let d = pixels.descriptor();
    pixels.read_window(SourceWindow { origin: [0,y], extent: RenderExtent { width: d.extent.width, height: 1 } }, destination)
}
fn encode_exr(pixels: &mut RasterReader, output: OutputContract, file: &mut PrivateOutput,
    guard: &mut dyn FnMut() -> Result<()>) -> Result<()> {
    use exr::{block::{self, UncompressedBlock, writer::ChunksWriter}, math::Vec2,
        meta::{attribute::{AttributeValue, ChannelDescription, Chromaticities, Compression, LineOrder, SampleType, Text}, header::Header, BlockDescription}};
    let d = pixels.descriptor(); let color = output.hdr().context("EXR has no native HDR metadata")?;
    let mut header = Header::new(Text::from("PixelMaster"), (d.extent.width as usize,d.extent.height as usize),
        ["A","B","G","R"].into_iter().map(|n| ChannelDescription::new(n, SampleType::F32, true)).collect());
    // Sequential uncompressed scanline blocks are lossless and bound both codec and host scratch.
    header = header.with_encoding(Compression::Uncompressed, BlockDescription::ScanLines, LineOrder::Increasing);
    header.shared_attributes.chromaticities = Some(Chromaticities {
        red: Vec2(color.primaries[0][0],color.primaries[0][1]), green: Vec2(color.primaries[1][0],color.primaries[1][1]),
        blue: Vec2(color.primaries[2][0],color.primaries[2][1]), white: Vec2(color.white_xy[0],color.white_xy[1]),
    });
    header.own_attributes.white_luminance = Some(color.reference_white_nits);
    header.own_attributes.other.insert(Text::from("pixelmasterPeakLinear"), AttributeValue::F32(color.peak_linear));
    header.own_attributes.other.insert(Text::from("pixelmasterTransfer"), AttributeValue::Text(Text::from("linear")));
    let row_bytes = d.extent.width as usize * 16;
    let io_buf = ((d.extent.pixels() * 16 + 4096) as usize).min(ENCODE_IO_BUF_BYTES);
    // Input row + planar EXR block + the crate's lossless debug/check scratch + offset tables.
    let _host = Reservation::new(pixels.ledger().clone(), CheckpointMemory {
        host_bytes: row_bytes as u64 * 5 + u64::from(d.extent.height)*32 + io_buf as u64 + 65536, ..Default::default()
    })?;
    let mut input = vec![0;row_bytes];
    let mut failure = None;
    let mut buffered = BufWriter::with_capacity(io_buf, &mut *file);
    block::write(&mut buffered, std::iter::once(header).collect(), true, |meta, writer| {
        for (index, at) in block::enumerate_ordered_header_block_indices(&meta.headers) {
            let result = (|| -> Result<_> {
                guard()?; pixels.verify()?;
                ensure!(at.pixel_size.1 == 1 && at.pixel_size.0 == d.extent.width as usize, "EXR writer unexpectedly requested an unbounded block");
                row(pixels, at.pixel_position.1 as u32, &mut input)?;
                for pixel in input.chunks_exact(16) {
                    let v: [f32;4] = std::array::from_fn(|c| f32::from_le_bytes(pixel[c*4..c*4+4].try_into().unwrap()));
                    ensure!(v[..3].iter().all(|v| v.is_finite() && (0.0..=color.peak_linear).contains(v))
                        && v[3].is_finite() && (0.0..=1.0).contains(&v[3]), "invalid final native HDR raster pixel");
                }
                let block = UncompressedBlock::from_lines(&meta.headers[0].channels, at, |line| {
                    let channel = [3,2,1,0][line.location.channel];
                    for (x, value) in line.value.chunks_exact_mut(4).enumerate() {
                        value.copy_from_slice(&input[x*16+channel*4..x*16+channel*4+4]);
                    }
                });
                guard()?; Ok(block)
            })();
            match result {
                Ok(block) => writer.write_chunk(index, block.compress_to_chunk(&meta.headers)?)?,
                Err(error) => { failure = Some(error); return Err(exr::error::Error::Aborted); },
            }
        }
        Ok(())
    }).map_err(|e| failure.take().unwrap_or_else(|| e.into()))?;
    buffered.flush()?;
    Ok(())
}
struct JpegRows<'a> {
    pixels: RefCell<&'a mut RasterReader>,
    strip: RefCell<Vec<u8>>,
    strip_start: RefCell<u32>,
    strip_len: RefCell<u32>,
    strip_cap_rows: u32,
    error: RefCell<Option<anyhow::Error>>,
    guard: RefCell<&'a mut dyn FnMut() -> Result<()>>,
    width: u16,
    height: u16,
}
impl jpeg_encoder::ImageBuffer for &JpegRows<'_> {
    fn get_jpeg_color_type(&self) -> jpeg_encoder::JpegColorType { jpeg_encoder::JpegColorType::Ycbcr }
    fn width(&self) -> u16 { self.width }
    fn height(&self) -> u16 { self.height }
    fn fill_buffers(&self, y: u16, buffers: &mut [Vec<u8>;4]) {
        let row_bytes = usize::from(self.width) * 4;
        let y_u32 = u32::from(y);
        let mut strip = self.strip.borrow_mut();
        let mut start = self.strip_start.borrow_mut();
        let mut len = self.strip_len.borrow_mut();
        if self.error.borrow().is_none() && (y_u32 < *start || y_u32 >= *start + *len) {
            let remaining = u32::from(self.height).saturating_sub(y_u32);
            let rows = self.strip_cap_rows.min(remaining).max(1);
            let needed = rows as usize * row_bytes;
            strip.resize(needed, 0);
            let result = (|| {
                (self.guard.borrow_mut())()?;
                self.pixels.borrow_mut().read_window(
                    SourceWindow { origin: [0, y_u32], extent: RenderExtent { width: u32::from(self.width), height: rows } },
                    &mut strip[..needed],
                )
            })();
            match result {
                Ok(()) => { *start = y_u32; *len = rows; }
                Err(e) => { *self.error.borrow_mut() = Some(e); *start = y_u32; *len = rows; strip[..needed].fill(0); }
            }
        }
        let local_row = y_u32.saturating_sub(*start) as usize;
        let off = local_row * row_bytes;
        let slice = strip.get(off..off + row_bytes).unwrap_or(&[]);
        buffers[0].reserve(usize::from(self.width));
        buffers[1].reserve(usize::from(self.width));
        buffers[2].reserve(usize::from(self.width));
        for rgba in slice.chunks_exact(4) {
            let (yy, cb, cr) = jpeg_encoder::rgb_to_ycbcr(rgba[0], rgba[1], rgba[2]);
            buffers[0].push(yy); buffers[1].push(cb); buffers[2].push(cr);
        }
    }
}
fn encode_jpeg(pixels: &mut RasterReader, file: &mut PrivateOutput, quality: u8,
    exif_tiff: Option<&[u8]>, guard: &mut dyn FnMut() -> Result<()>) -> Result<()> {
    let d = pixels.descriptor();
    let row_bytes = d.extent.width as usize * 4;
    let strip_cap_rows = (ENCODE_STRIP_BUDGET / row_bytes.max(1)).clamp(1, 64) as u32;
    let _host = Reservation::new(pixels.ledger().clone(), CheckpointMemory {
        host_bytes: u64::from(d.extent.width)*128 + 1024*1024, ..Default::default()
    })?;
    let image = JpegRows {
        pixels: RefCell::new(pixels),
        strip: RefCell::new(Vec::with_capacity(strip_cap_rows as usize * row_bytes)),
        strip_start: RefCell::new(0),
        strip_len: RefCell::new(0),
        strip_cap_rows,
        error: RefCell::new(None),
        guard: RefCell::new(guard),
        width: d.extent.width.try_into()?,
        height: d.extent.height.try_into()?,
    };
    let mut buffered = BufWriter::with_capacity(ENCODE_IO_BUF_BYTES, &mut *file);
    let mut encoder = jpeg_encoder::Encoder::new(&mut buffered, quality);
    // The installed crate's baseline interleaved path retains MCU rows; progressive/optimized paths retain a frame.
    encoder.set_optimized_huffman_tables(false); encoder.set_progressive(false);
    let _ = encoder.add_icc_profile(crate::encode::srgb_icc_profile());
    if let Some(exif_bytes) = exif_tiff {
        if exif_bytes.len() + 6 <= 65_530 {
            let mut app1 = Vec::with_capacity(6 + exif_bytes.len());
            app1.extend_from_slice(b"Exif\0\0");
            app1.extend_from_slice(exif_bytes);
            let _ = encoder.add_app_segment(1, &app1);
        }
    }
    let result = encoder.encode_image(&image);
    if let Some(e) = image.error.borrow_mut().take() { return Err(e); }
    result?;
    buffered.flush()?;
    Ok(())
}
// The installed image PNG/TIFF facades accept only whole slices. These lossless baseline
// serializations use buffered strip IO and table-driven CRC32, avoiding a new dependency or image-sized buffer.
fn png_chunk<W: Write>(out: &mut W, tag: &[u8;4], bytes: &[u8]) -> Result<()> {
    out.write_all(&(bytes.len() as u32).to_be_bytes())?;
    out.write_all(tag)?;
    out.write_all(bytes)?;
    let crc = !crc32_update(crc32_update(!0u32, tag), bytes);
    out.write_all(&crc.to_be_bytes())?;
    Ok(())
}
struct ChunkedIdatWriter<'a, W: Write> {
    out: &'a mut W,
    buf: Vec<u8>,
}
impl<'a, W: Write> ChunkedIdatWriter<'a, W> {
    fn new(out: &'a mut W) -> Self {
        Self { out, buf: Vec::with_capacity(65536) }
    }
    fn flush_chunk(&mut self) -> std::io::Result<()> {
        if !self.buf.is_empty() {
            png_chunk(self.out, b"IDAT", &self.buf)
                .map_err(|e| std::io::Error::other(e.to_string()))?;
            self.buf.clear();
        }
        Ok(())
    }
}
impl<W: Write> Write for ChunkedIdatWriter<'_, W> {
    fn write(&mut self, mut input: &[u8]) -> std::io::Result<usize> {
        let total = input.len();
        while !input.is_empty() {
            let space = 65536 - self.buf.len();
            let take = space.min(input.len());
            self.buf.extend_from_slice(&input[..take]);
            input = &input[take..];
            if self.buf.len() >= 65536 {
                self.flush_chunk()?;
            }
        }
        Ok(total)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.flush_chunk()
    }
}

fn encode_png(pixels: &mut RasterReader, file: &mut PrivateOutput,
    exif_tiff: Option<&[u8]>, guard: &mut dyn FnMut() -> Result<()>) -> Result<()> {
    let d = pixels.descriptor();
    let row_bytes = d.extent.width as usize * 4;
    let strip_rows = (ENCODE_STRIP_BUDGET / row_bytes.max(1)).clamp(1, 64).min(d.extent.height as usize).max(1) as u32;
    let strip_bytes = strip_rows as usize * row_bytes;
    let io_buf = ((d.extent.pixels() * 4 + 4096) as usize).min(ENCODE_IO_BUF_BYTES);
    let _host = Reservation::new(pixels.ledger().clone(), CheckpointMemory {
        host_bytes: strip_bytes as u64 + row_bytes as u64 + io_buf as u64 + 524_288,
        ..Default::default()
    })?;
    let mut out = BufWriter::with_capacity(io_buf, &mut *file);
    out.write_all(b"\x89PNG\r\n\x1a\n")?;
    let mut ihdr = [0; 13];
    ihdr[..4].copy_from_slice(&d.extent.width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&d.extent.height.to_be_bytes());
    ihdr[8] = 8; ihdr[9] = 6;
    png_chunk(&mut out, b"IHDR", &ihdr)?;
    // Canonical W3C PNG sRGB + embedded ICC v2.1 sRGB + fallback gAMA/cHRM + source eXIf metadata.
    png_chunk(&mut out, b"sRGB", &[0])?;
    png_chunk(&mut out, b"iCCP", crate::encode::png_iccp_srgb_chunk())?;
    png_chunk(&mut out, b"gAMA", &45455u32.to_be_bytes())?;
    let mut chrm = [0u8; 32];
    for (i, val) in [31270u32, 32900, 64000, 33000, 30000, 60000, 15000, 6000].into_iter().enumerate() {
        chrm[i * 4..(i + 1) * 4].copy_from_slice(&val.to_be_bytes());
    }
    png_chunk(&mut out, b"cHRM", &chrm)?;
    if let Some(exif_bytes) = exif_tiff {
        png_chunk(&mut out, b"eXIf", exif_bytes)?;
    }
    let mut strip = vec![0u8; strip_bytes];
    let mut filtered = vec![0u8; row_bytes + 1];
    {
        let mut zlib = flate2::write::ZlibEncoder::new(
            ChunkedIdatWriter::new(&mut out),
            flate2::Compression::fast(),
        );
        let mut y = 0u32;
        while y < d.extent.height {
            guard()?;
            let rows = strip_rows.min(d.extent.height - y);
            let len = rows as usize * row_bytes;
            pixels.read_window(
                SourceWindow { origin: [0, y], extent: RenderExtent { width: d.extent.width, height: rows } },
                &mut strip[..len],
            )?;
            for r in 0..rows as usize {
                let line = &strip[r * row_bytes..(r + 1) * row_bytes];
                // PNG Sub filter (type 1, bpp = 4) dramatically improves DEFLATE ratio on 45MP photos
                // and collapses constant opaque alpha (255) to a single run of zeros.
                filtered[0] = 1u8;
                if row_bytes >= 4 {
                    filtered[1..5].copy_from_slice(&line[0..4]);
                    for i in 4..row_bytes {
                        filtered[i + 1] = line[i].wrapping_sub(line[i - 4]);
                    }
                } else {
                    filtered[1..=row_bytes].copy_from_slice(line);
                }
                zlib.write_all(&filtered[..=row_bytes])?;
            }
            y += rows;
        }
        let mut idat = zlib.finish()?;
        idat.flush()?;
    }
    png_chunk(&mut out, b"IEND", &[])?;
    out.flush()?;
    Ok(())
}
fn encode_tiff(pixels: &mut RasterReader, file: &mut PrivateOutput,
    exif_tiff: Option<&[u8]>, guard: &mut dyn FnMut() -> Result<()>) -> Result<()> {
    let d = pixels.descriptor();
    let row_bytes = d.extent.width as usize * 4;
    let strip_rows = (ENCODE_STRIP_BUDGET / row_bytes.max(1)).clamp(1, 64).min(d.extent.height as usize).max(1) as u32;
    let strip_bytes = strip_rows as usize * row_bytes;
    let num_strips = d.extent.height.div_ceil(strip_rows) as usize;
    let io_buf = ((d.extent.pixels() * 4 + 4096) as usize).min(ENCODE_IO_BUF_BYTES);
    let _host = Reservation::new(pixels.ledger().clone(), CheckpointMemory {
        host_bytes: strip_bytes as u64 + io_buf as u64 + (num_strips as u64 * 8) + 262_144,
        ..Default::default()
    })?;
    // Streaming LE TIFF with Adobe Deflate (tag 259 = 8) multi-strips + embedded sRGB ICC (tag 34675).
    let mut out = BufWriter::with_capacity(io_buf, &mut *file);
    out.write_all(b"II\x2a\0")?;
    out.write_all(&0u32.to_le_bytes())?; // IFD offset patched after writing compressed strips
    let mut pos: u64 = 8;
    let mut strip_offsets = Vec::with_capacity(num_strips);
    let mut strip_counts = Vec::with_capacity(num_strips);
    let mut strip = vec![0u8; strip_bytes];
    let mut compressed = Vec::new();
    let mut y = 0u32;
    while y < d.extent.height {
        guard()?;
        let rows = strip_rows.min(d.extent.height - y);
        let len = rows as usize * row_bytes;
        pixels.read_window(
            SourceWindow { origin: [0, y], extent: RenderExtent { width: d.extent.width, height: rows } },
            &mut strip[..len],
        )?;
        compressed.clear();
        {
            let mut enc = flate2::write::ZlibEncoder::new(&mut compressed, flate2::Compression::fast());
            enc.write_all(&strip[..len])?;
            enc.finish()?;
        }
        strip_offsets.push(u32::try_from(pos)?);
        strip_counts.push(u32::try_from(compressed.len())?);
        out.write_all(&compressed)?;
        pos += compressed.len() as u64;
        y += rows;
    }
    if pos % 2 != 0 {
        out.write_all(&[0u8])?;
        pos += 1;
    }
    let icc = crate::encode::srgb_icc_profile();
    let (make_str, model_str, dt_str) = exif_tiff
        .map(crate::encode::extract_tiff_ascii_exif)
        .unwrap_or((None, None, None));
    let mut ascii_fields: Vec<(u16, Vec<u8>)> = Vec::with_capacity(4);
    if let Some(s) = make_str {
        let mut b = s.into_bytes();
        b.push(0);
        ascii_fields.push((271, b));
    }
    if let Some(s) = model_str {
        let mut b = s.into_bytes();
        b.push(0);
        ascii_fields.push((272, b));
    }
    if exif_tiff.is_some() {
        ascii_fields.push((305, b"PixelMaster Studio\0".to_vec()));
    }
    if let Some(s) = dt_str {
        let mut b = s.into_bytes();
        b.push(0);
        ascii_fields.push((306, b));
    }
    let has_exif_subifd = exif_tiff
        .and_then(|raw| crate::encode::build_tiff_exif_subifd(raw, 0))
        .is_some();
    let has_gps_subifd = exif_tiff
        .and_then(|raw| crate::encode::build_tiff_gps_subifd(raw, 0))
        .is_some();
    let ifd_offset = u32::try_from(pos)?;
    let num_tags = 13u16
        + ascii_fields.len() as u16
        + u16::from(has_exif_subifd)
        + u16::from(has_gps_subifd);
    let extra_start = ifd_offset + 2 + u32::from(num_tags) * 12 + 4;
    let mut cursor = extra_start;
    let bps_offset = cursor; // 4 * u16 = 8 bytes
    cursor += 8;
    let offsets_offset = cursor;
    let counts_offset = if num_strips > 1 {
        cursor += (num_strips as u32) * 4;
        let c = cursor;
        cursor += (num_strips as u32) * 4;
        c
    } else {
        offsets_offset
    };
    let mut ascii_offsets: Vec<(u16, u32, u32)> = Vec::with_capacity(ascii_fields.len());
    for (tag, bytes) in &ascii_fields {
        let len = bytes.len() as u32;
        if len <= 4 {
            let mut inline = [0u8; 4];
            inline[..bytes.len()].copy_from_slice(bytes);
            ascii_offsets.push((*tag, len, u32::from_le_bytes(inline)));
        } else {
            ascii_offsets.push((*tag, len, cursor));
            cursor += len + (len % 2);
        }
    }
    let icc_offset = cursor;
    let icc_padded_len = (icc.len() as u32) + ((icc.len() as u32) % 2);
    let exif_subifd_offset = icc_offset + icc_padded_len;
    let exif_subifd = if has_exif_subifd {
        exif_tiff.and_then(|raw| crate::encode::build_tiff_exif_subifd(raw, exif_subifd_offset))
    } else {
        None
    };
    let exif_padded_len = exif_subifd
        .as_ref()
        .map_or(0u32, |b| (b.len() as u32) + ((b.len() as u32) % 2));
    let gps_subifd_offset = exif_subifd_offset + exif_padded_len;
    let gps_subifd = if has_gps_subifd {
        exif_tiff.and_then(|raw| crate::encode::build_tiff_gps_subifd(raw, gps_subifd_offset))
    } else {
        None
    };
    let offsets_val = if num_strips == 1 { strip_offsets[0] } else { offsets_offset };
    let counts_val = if num_strips == 1 { strip_counts[0] } else { counts_offset };
    let mut tags: Vec<(u16, u16, u32, u32)> = vec![
        (256, 4, 1, d.extent.width),
        (257, 4, 1, d.extent.height),
        (258, 3, 4, bps_offset),
        (259, 3, 1, 8), // Adobe Deflate
        (262, 3, 1, 2), // RGB
        (273, 4, num_strips as u32, offsets_val),
        (274, 3, 1, 1), // Normal orientation
        (277, 3, 1, 4), // SamplesPerPixel = 4 (RGBA)
        (278, 4, 1, strip_rows),
        (279, 4, num_strips as u32, counts_val),
        (284, 3, 1, 1), // Chunky
        (338, 3, 1, 2), // Unassociated alpha
        (34675, 7, icc.len() as u32, icc_offset), // ICCProfile (UNDEFINED)
    ];
    if exif_subifd.is_some() {
        tags.push((34665, 4, 1, exif_subifd_offset)); // ExifIFDPointer (LONG)
    }
    if gps_subifd.is_some() {
        tags.push((34853, 4, 1, gps_subifd_offset)); // GPSInfoIFDPointer (LONG)
    }
    for (tag, len, val) in ascii_offsets {
        tags.push((tag, 2, len, val)); // ASCII
    }
    tags.sort_by_key(|t| t.0);
    out.write_all(&num_tags.to_le_bytes())?;
    for (tag, kind, count, value) in tags {
        out.write_all(&tag.to_le_bytes())?;
        out.write_all(&kind.to_le_bytes())?;
        out.write_all(&count.to_le_bytes())?;
        out.write_all(&value.to_le_bytes())?;
    }
    out.write_all(&0u32.to_le_bytes())?;
    for _ in 0..4 {
        out.write_all(&8u16.to_le_bytes())?;
    }
    if num_strips > 1 {
        for o in &strip_offsets { out.write_all(&o.to_le_bytes())?; }
        for c in &strip_counts { out.write_all(&c.to_le_bytes())?; }
    }
    for (_, bytes) in &ascii_fields {
        if bytes.len() > 4 {
            out.write_all(bytes)?;
            if bytes.len() % 2 != 0 {
                out.write_all(&[0u8])?;
            }
        }
    }
    out.write_all(icc)?;
    if exif_subifd.is_some() || gps_subifd.is_some() {
        if icc.len() % 2 != 0 {
            out.write_all(&[0u8])?;
        }
    }
    if let Some(subifd) = &exif_subifd {
        out.write_all(subifd)?;
        if gps_subifd.is_some() && subifd.len() % 2 != 0 {
            out.write_all(&[0u8])?;
        }
    }
    if let Some(gps) = &gps_subifd {
        out.write_all(gps)?;
    }
    out.flush()?;
    let inner = out.into_inner().map_err(|e| e.into_error())?;
    inner.seek(std::io::SeekFrom::Start(4))?;
    inner.write_all(&ifd_offset.to_le_bytes())?;
    inner.seek(std::io::SeekFrom::End(0))?;
    Ok(())
}
