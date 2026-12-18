use super::{checked_reader::CheckedReader, gpu, ExportPoint, GlobalDetailGuide,
    GlobalToneStatistics, JobSnapshot, JobSnapshotCurrent, RasterReader, Reservation, TypedRaster};
use crate::{aux::repair::{AcceptedRepairs, CompositionResources, PreparedComposition,
    RepairCompositionPass, SourceGeometry}, export::{portrait_checkpoint::{CheckpointLedger, CheckpointMemory},
    SourceDescriptor, SourceReader, SourceWindow, TilePlan}, passes::{s1_geometry::{OpticalLutBinding, SourceWindowFactory,
    window::{GeometryWindowDomain, GeometryWindowTexture, SourceWindowBudget, WholeSourceMip}},
    s2_denoise_dehaze::DenoiseDehazePass}, texture_pool::{TextureKey, TexturePool},
    uniforms::{denoise::DenoiseParams, geometry::GeometryParams}, GpuContext};
use anyhow::{ensure, Result};
use pm_render_contract::{ElementType, RenderExtent, SourceEncoding};
use std::sync::{Arc, atomic::AtomicBool};

pub struct RepairCanvas<'a> {
    pub accepted: &'a AcceptedRepairs<'a>, pub atlas: &'a wgpu::Buffer,
    pub metadata: &'a wgpu::Buffer, pub strength: f32, pub epoch: crate::aux::repair::RepairEpoch,
}
pub struct PreparedS2Canvas {
    pub scene: RasterReader, pub source_fields: RasterReader,
    pub snapshot: JobSnapshot, pub geometry: GeometryParams, pub mip: WholeSourceMip,
}
/// The exact S1 factory plus the original S2 kernel; it never calls Core's whole-canvas path.
pub struct S1S2Factory<'ctx> {
    ctx: &'ctx GpuContext, s1: SourceWindowFactory<'ctx>, denoise: DenoiseDehazePass,
    repair: RepairCompositionPass, s1_format:wgpu::TextureFormat, s2_format:wgpu::TextureFormat,
    _assets: crate::texture_pool::ExternalReservation, _ledger: Reservation,
}
impl<'ctx> S1S2Factory<'ctx> {
    pub fn new(ctx: &'ctx GpuContext, pool: &mut TexturePool, ledger: Arc<dyn CheckpointLedger>) -> Result<Self> {
        Self::for_precision(ctx,pool,ledger,wgpu::TextureFormat::Rgba32Float,wgpu::TextureFormat::Rgba32Float)
    }
    pub(super) fn for_precision(ctx:&'ctx GpuContext,pool:&mut TexturePool,ledger:Arc<dyn CheckpointLedger>,s1_format:wgpu::TextureFormat,s2_format:wgpu::TextureFormat)->Result<Self> {
        let opt_assets = 2 * pm_render_contract::OpticalCorrectionLut::BYTE_SIZE as u64;
        let assets = pool.reserve_external(40 + opt_assets)?;
        let charge = Reservation::new(ledger, CheckpointMemory { buffer_bytes: opt_assets, texture_bytes:40,..Default::default() })?;
        let s1 = SourceWindowFactory::new(&ctx.device, s1_format)?;
        let denoise = if s2_format==wgpu::TextureFormat::Rgba32Float {DenoiseDehazePass::new_f32(&ctx.device)}else{DenoiseDehazePass::new(&ctx.device)};
        let repair = RepairCompositionPass::with_rgba_coverage(&ctx.device);
        ctx.check()?; Ok(Self { ctx, s1, denoise, repair, s1_format,s2_format,_assets:assets, _ledger:charge })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(&self, pool: &mut TexturePool, source: &mut dyn SourceReader,
        geometry: GeometryParams, mip: WholeSourceMip, plan: TilePlan, prepared_revision: u64,
        guide: &GlobalDetailGuide, statistics: &GlobalToneStatistics, denoise: DenoiseParams,
        warp: Option<GeometryWindowTexture<'_>>, person: Option<GeometryWindowTexture<'_>>,
        local_controls: Option<&wgpu::Texture>, repair: Option<RepairCanvas<'_>>,
        directory: &std::path::Path, ledger: Arc<dyn CheckpointLedger>,
        snapshot: &JobSnapshot, current: &impl JobSnapshotCurrent) -> Result<PreparedS2Canvas> {
        self.prepare_with_optical(
            pool, source, geometry, mip, plan, prepared_revision, guide, statistics, denoise,
            warp, person, None, local_controls, repair, directory, ledger, snapshot, current,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_with_optical(&self, pool: &mut TexturePool, source: &mut dyn SourceReader,
        geometry: GeometryParams, mip: WholeSourceMip, plan: TilePlan, prepared_revision: u64,
        guide: &GlobalDetailGuide, statistics: &GlobalToneStatistics, mut denoise: DenoiseParams,
        warp: Option<GeometryWindowTexture<'_>>, person: Option<GeometryWindowTexture<'_>>,
        optical_lut: Option<OpticalLutBinding<'_>>,
        local_controls: Option<&wgpu::Texture>, repair: Option<RepairCanvas<'_>>,
        directory: &std::path::Path, ledger: Arc<dyn CheckpointLedger>,
        snapshot: &JobSnapshot, current: &impl JobSnapshotCurrent) -> Result<PreparedS2Canvas> {
        snapshot.validate()?; guide.snapshot.require(snapshot)?; statistics.snapshot.require(snapshot)?;
        ensure!(plan.roi_origin() == [0,0] && plan.output_extent() == plan.canvas()
            && [plan.canvas().width,plan.canvas().height] == geometry.canvas_size && plan.halo().radius() == 0,
            "S2 preparation requires the full global canvas core plan");
        ensure!(prepared_revision > 0 && prepared_revision != snapshot.revisions.source_revision,
            "S2 actual prepared revision is missing/aliases original");
        let descriptor = source.descriptor();
        ensure!(descriptor.identity == (snapshot.revisions.source_id,snapshot.revisions.source_revision)
            && matches!(descriptor.element_type,ElementType::F16|ElementType::F32) && descriptor.encoding == SourceEncoding::LinearSrgb
            && [descriptor.extent.width,descriptor.extent.height] == mip.extent
            && [statistics.source.extent.width,statistics.source.extent.height] == geometry.full_size,
            "S1/S2 original/whole mip/statistics producer differs");
        // Clear publications and inactive mask banks retain real revisions without active inputs.
        if let Some(r) = &repair {
            ensure!(r.epoch.source_id == snapshot.revisions.source_id
                && r.epoch.inpaint_revision == snapshot.revisions.sidecars.inpaint, "stale accepted repair composition");
        }
        let output = SourceDescriptor { extent: plan.canvas(), identity: (descriptor.identity.0,prepared_revision),
            encoding: SourceEncoding::LinearSrgb, element_type: ElementType::F32 };
        let mut scene = TypedRaster::create(directory,output,plan,ledger.clone())?;
        let fields_revision=super::source_fields_producer_with_optical(snapshot,geometry,mip,optical_lut)?;
        let mut fields = TypedRaster::create(directory, SourceDescriptor { identity: (descriptor.identity.0,fields_revision), ..output },plan,ledger.clone())?;
        denoise.tone_high_ev = statistics.ev[2]; denoise.input_origin = [4,4]; denoise.padding = [0;2]; denoise.validate()?;
        let active = denoise.luminance_amount != 0. || denoise.chroma_amount != 0. || denoise.dehaze != 0. || local_controls.is_some();
        let ctx = self.ctx;
        for tile in plan.tiles() {
            current.check(snapshot,ExportPoint::BeforeTile)?;
            let expanded = RenderExtent { width:tile.region.extent.width+8, height:tile.region.extent.height+8 };
            let domain = GeometryWindowDomain { geometry, render_origin: [tile.region.origin_x as i32-4,tile.region.origin_y as i32-4],
                render_extent: [expanded.width,expanded.height], mip };
            let stop = AtomicBool::new(false);
            let budget = SourceWindowBudget { resident_host_bytes:0,host_limit:u64::MAX };
            let _bounds_host = Reservation::new(ledger.clone(), CheckpointMemory { host_bytes:272,..Default::default() })?;
            let binding = self.s1.preflight_with_optical(ctx,pool,domain,descriptor,warp,person,optical_lut,budget,&stop)?;
            let n = binding.window().byte_len(descriptor)? as u64;
            let pitch = (u64::from(binding.window().extent.width)*16).div_ceil(256)*256;
            let _host = Reservation::new(ledger.clone(), CheckpointMemory { host_bytes:n+pitch*u64::from(binding.window().extent.height)+176,..Default::default() })?;
            let core = tile.region.extent;
            let mut keys: Vec<_> = [expanded,expanded,core,core,expanded,expanded].into_iter()
                .take(if repair.is_some(){6}else{4}).map(|e| TextureKey { width:e.width,height:e.height,format:wgpu::TextureFormat::Rgba32Float }).collect();
            keys[0].format=self.s1_format;keys[3].format=if active {self.s2_format}else{self.s1_format};
            gpu::with_textures(ctx,pool,&keys,|pool,textures| {
                current.check(snapshot,ExportPoint::BeforeUpload)?;
                let mut checked = CheckedReader::new(source,current,snapshot,&stop);
                let result = self.s1.render_with_optical(ctx,pool,&binding,&mut checked,
                    GeometryWindowTexture::new(&ctx.device,&textures[0].texture,prepared_revision),
                    Some(GeometryWindowTexture::new(&ctx.device,&textures[1].texture,fields_revision)),
                    warp,person,optical_lut,budget,&stop);
                checked.finish(result)?;
                let mut encoder = ctx.device.create_command_encoder(&Default::default());
                let _buffers = pool.reserve_external(48 + std::mem::size_of::<DenoiseParams>() as u64)?;
                let sampled = if let Some(repair) = &repair {
                    let prepared = PreparedComposition::with_rgba_coverage(repair.accepted,[expanded.width,expanded.height],repair.strength)?;
                    ensure!(prepared.epoch() == repair.epoch, "accepted repair epoch differs from snapshot");
                    self.repair.encode(&ctx.device,&mut encoder,&prepared,prepared.epoch(),&CompositionResources {
                        scene:&textures[0].texture,geometry:SourceGeometry { epoch:prepared.epoch(),texture:&textures[1].texture },
                        atlas:repair.atlas,metadata:repair.metadata,output:&textures[4].texture,coverage:&textures[5].texture,
                    },prepared.resource_plan().total_bytes)?;
                    &textures[4].texture
                } else { &textures[0].texture };
                copy_core(&mut encoder,&textures[1].texture,&textures[2].texture,[4,4]);
                if active {
                    self.denoise.encode_with_local(&ctx.device,&mut encoder,sampled,guide.texture(),&textures[2].texture,
                        &textures[3].texture,&denoise,local_controls)?;
                } else { copy_core(&mut encoder,sampled,&textures[3].texture,[4,4]); }
                current.check(snapshot,ExportPoint::BeforeSubmit)?; ctx.check()?;
                ensure!(source.descriptor()==descriptor,"S2 source changed before submit");
                ctx.queue.submit([encoder.finish()]);ctx.device.poll(wgpu::Maintain::Wait);ctx.check()?;
                let window = SourceWindow { origin:[tile.region.origin_x,tile.region.origin_y],extent:core };
                let bpp=if keys[3].format==wgpu::TextureFormat::Rgba16Float {8}else{16};
                let bytes = gpu::readback(ctx,pool,&textures[3].texture,bpp,ledger.clone(),&mut || current.check(snapshot,ExportPoint::AfterGpu))?;
                if bpp==8 {
                    let _expansion=Reservation::new(ledger.clone(),CheckpointMemory {host_bytes:core.pixels()*16,..Default::default()})?;
                    let expanded:Vec<u8>=bytes.bytes.chunks_exact(2).flat_map(|v|half::f16::from_le_bytes(v.try_into().unwrap()).to_f32().to_le_bytes()).collect();
                    scene.write_next(window,&expanded)?;
                }else{scene.write_next(window,&bytes.bytes)?;}drop(bytes);
                let bytes = gpu::readback(ctx,pool,&textures[2].texture,16,ledger.clone(),&mut || current.check(snapshot,ExportPoint::AfterGpu))?;
                fields.write_next(window,&bytes.bytes)
            })?;
        }
        current.check(snapshot,ExportPoint::AfterGpu)?;
        Ok(PreparedS2Canvas { scene:scene.seal()?,source_fields:fields.seal()?,snapshot:snapshot.clone(),geometry,mip })
    }
}
pub(super) fn copy_core(encoder: &mut wgpu::CommandEncoder,input:&wgpu::Texture,output:&wgpu::Texture,origin:[u32;2]) {
    encoder.copy_texture_to_texture(wgpu::TexelCopyTextureInfo { texture:input,mip_level:0,
        origin:wgpu::Origin3d { x:origin[0],y:origin[1],z:0 },aspect:wgpu::TextureAspect::All },output.as_image_copy(),output.size());
}
