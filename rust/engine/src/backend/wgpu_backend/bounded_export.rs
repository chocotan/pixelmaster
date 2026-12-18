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
pub struct BoundedFileEncoder { pub format: BoundedFileFormat }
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
        let packed=super::wgpu_params::pack_with_geometry_for_output(&params,source,width,height,self.engine.has_geometry_sidecar()?,output.format())?;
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
                geometry:s.geometry,optical_lut:s.optical_lut,local_curve:s.local_curve,repair:s.repair,repair_strength_bits:s.repair_strength_bits,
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
            with_product_renderer(resources,&job,packed,portrait,native_hdr,&state.sidecars,&records,&local_color,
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
                Ok(d.extent.pixels() * 24 + 65536)
            },
            (BoundedFileFormat::Png | BoundedFileFormat::Tiff, ExportFormat::SdrRgba8) => Ok(d.extent.pixels() * 4 + u64::from(d.extent.height) * 64 + 65536),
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
            BoundedFileFormat::Jpeg { quality } => encode_jpeg(pixels, file, quality, guard),
            BoundedFileFormat::Png => encode_png(pixels, file, guard),
            BoundedFileFormat::Tiff => encode_tiff(pixels, file, guard),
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
    let mut encoder=BoundedFileEncoder {format};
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
    snapshot.validate()?; current.check(snapshot, ExportPoint::BeforeEncode)?;
    let mut encoder = BoundedFileEncoder { format };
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
    guard: &mut dyn FnMut() -> Result<()>) -> Result<()> {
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
fn encode_png(pixels: &mut RasterReader, file: &mut PrivateOutput, guard: &mut dyn FnMut() -> Result<()>) -> Result<()> {
    let d = pixels.descriptor();
    let row_bytes = d.extent.width as usize * 4;
    let strip_rows = (ENCODE_STRIP_BUDGET / row_bytes.max(1)).clamp(1, 64).min(d.extent.height as usize).max(1) as u32;
    let strip_bytes = strip_rows as usize * row_bytes;
    let io_buf = ((d.extent.pixels() * 4 + 4096) as usize).min(ENCODE_IO_BUF_BYTES);
    let _host = Reservation::new(pixels.ledger().clone(), CheckpointMemory {
        host_bytes: strip_bytes as u64 + row_bytes as u64 + io_buf as u64 + 131_072,
        ..Default::default()
    })?;
    let mut out = BufWriter::with_capacity(io_buf, &mut *file);
    out.write_all(b"\x89PNG\r\n\x1a\n")?;
    let mut ihdr = [0; 13];
    ihdr[..4].copy_from_slice(&d.extent.width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&d.extent.height.to_be_bytes());
    ihdr[8] = 8; ihdr[9] = 6;
    png_chunk(&mut out, b"IHDR", &ihdr)?;
    png_chunk(&mut out, b"sRGB", &[0])?;
    png_chunk(&mut out, b"IDAT", &[0x78, 0x01])?;
    let mut strip = vec![0u8; strip_bytes];
    let mut pending = Vec::with_capacity(65535 + 5);
    let (mut a, mut b) = (1u32, 0u32);
    let mut flush_block = |data: &mut Vec<u8>, last: bool| -> Result<()> {
        if data.is_empty() && !last {
            return Ok(());
        }
        let n = data.len() as u16;
        let mut block = Vec::with_capacity(data.len() + 5);
        block.push(u8::from(last));
        block.extend_from_slice(&n.to_le_bytes());
        block.extend_from_slice(&(!n).to_le_bytes());
        block.extend_from_slice(data);
        data.clear();
        png_chunk(&mut out, b"IDAT", &block)
    };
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
            // Update Adler-32 in 5552-byte chunks to avoid per-byte modulo division.
            // Leading filter byte is 0x00: a += 0, b += a.
            b = (b + a) % 65521;
            for chunk in line.chunks(5552) {
                for &byte in chunk {
                    a += u32::from(byte);
                    b += a;
                }
                a %= 65521;
                b %= 65521;
            }
            if pending.len() + 1 > 65535 {
                flush_block(&mut pending, false)?;
            }
            pending.push(0u8);
            let mut slice = line;
            while !slice.is_empty() {
                let space = 65535 - pending.len();
                if space == 0 {
                    flush_block(&mut pending, false)?;
                    continue;
                }
                let take = space.min(slice.len());
                pending.extend_from_slice(&slice[..take]);
                slice = &slice[take..];
            }
        }
        y += rows;
    }
    flush_block(&mut pending, true)?;
    png_chunk(&mut out, b"IDAT", &((b << 16) | a).to_be_bytes())?;
    png_chunk(&mut out, b"IEND", &[])?;
    out.flush()?;
    Ok(())
}
fn encode_tiff(pixels: &mut RasterReader, file: &mut PrivateOutput, guard: &mut dyn FnMut() -> Result<()>) -> Result<()> {
    let d = pixels.descriptor();
    let row_bytes = d.extent.width as usize * 4;
    let strip_rows = (ENCODE_STRIP_BUDGET / row_bytes.max(1)).clamp(1, 64).min(d.extent.height as usize).max(1) as u32;
    let strip_bytes = strip_rows as usize * row_bytes;
    let io_buf = ((d.extent.pixels() * 4 + 4096) as usize).min(ENCODE_IO_BUF_BYTES);
    let _host = Reservation::new(pixels.ledger().clone(), CheckpointMemory {
        host_bytes: strip_bytes as u64 + io_buf as u64 + 65536,
        ..Default::default()
    })?;
    // Baseline LE TIFF, a single uncompressed strip emitted in bounded strips, straight RGBA8.
    const TAGS: u16 = 12;
    let extra = 8+2+u32::from(TAGS)*12+4; let start = extra+8;
    let mut out = BufWriter::with_capacity(io_buf, &mut *file);
    out.write_all(b"II\x2a\0")?; out.write_all(&8u32.to_le_bytes())?; out.write_all(&TAGS.to_le_bytes())?;
    let tags = [(256,4,1,d.extent.width),(257,4,1,d.extent.height),(258,3,4,extra),(259,3,1,1),
        (262,3,1,2),(273,4,1,start),(274,3,1,1),(277,3,1,4),(278,4,1,d.extent.height),
        (279,4,1,(d.extent.pixels()*4).try_into()?),(284,3,1,1),(338,3,1,2)];
    for (tag,kind,count,value) in tags { out.write_all(&(tag as u16).to_le_bytes())?; out.write_all(&(kind as u16).to_le_bytes())?;
        out.write_all(&(count as u32).to_le_bytes())?; out.write_all(&value.to_le_bytes())?; }
    out.write_all(&0u32.to_le_bytes())?; for _ in 0..4 { out.write_all(&8u16.to_le_bytes())?; }
    out.flush()?;
    ensure!(out.get_mut().stream_position()? == u64::from(start), "TIFF header layout mismatch");
    let mut strip = vec![0u8; strip_bytes];
    let mut y = 0u32;
    while y < d.extent.height {
        guard()?;
        let rows = strip_rows.min(d.extent.height - y);
        let len = rows as usize * row_bytes;
        pixels.read_window(
            SourceWindow { origin: [0, y], extent: RenderExtent { width: d.extent.width, height: rows } },
            &mut strip[..len],
        )?;
        out.write_all(&strip[..len])?;
        y += rows;
    }
    out.flush()?;
    Ok(())
}
