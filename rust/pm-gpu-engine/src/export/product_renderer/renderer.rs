use super::{GlobalDetailGuide, GlobalToneStatistics, JobSnapshot, JobSnapshotCurrent,
    ProductWindows, RepairCanvas, Reservation};
use crate::{export::{portrait_checkpoint::{CheckpointLedger, CheckpointMemory}},
    lut_registry::LutRegistry, passes::{beauty_makeup::{MakeupResources,MakeupTileFactory,MakeupTileInputs},
    s1_geometry::{OpticalLutBinding,SourceWindowFactory,window::{GeometryWindowTexture,SourceWindowBinding}},
    portrait_relight::PortraitRelightPass,
    s5_tone_local::{TonePass,hdr::NativeHdrParams}, s7_color_finish::ColorPass,
    skin_tone::{SkinToneInputs,SkinTonePass}, tone_fields::ToneFieldsPass},
    texture_pool::{ExternalReservation,TexturePool}, uniforms::{RenderParams,color::ColorSidecars,portrait::PortraitParams,
    local_color::LocalColorBindings}, GpuContext};
use anyhow::{ensure,Result};
use std::{cell::RefCell,sync::Arc};

pub struct ProductResources<'a> {
    /// The engine's actual existing pool and LUT registry, including old frames/runtime/assets.
    pub pool: &'a mut TexturePool,
    pub registry: &'a mut LutRegistry,
    pub original_mip: crate::export::SourceDescriptor,
    pub prepared_scene: &'a mut dyn crate::export::moisture_consumer::VerifiedReader,
    pub prepared_window_pixels: u64,
    pub warp: Option<GeometryWindowTexture<'a>>,
    pub person: Option<GeometryWindowTexture<'a>>,
    pub optical_lut: Option<OpticalLutBinding<'a>>,
    pub(crate) relight_sidecar: Option<&'a crate::sidecars::relight::ActiveRelightSidecar>,
    pub guide: &'a GlobalDetailGuide,
    pub statistics: &'a GlobalToneStatistics,
    pub local_controls: Option<&'a wgpu::Texture>,
    pub local_color: Option<&'a LocalColorBindings>,
    pub skin: SkinToneInputs<'a>,
    pub makeup: MakeupTileInputs<'a>,
    pub makeup_assets: MakeupResources<'a>,
    pub repair: Option<RepairCanvas<'a>>,
    pub curves: &'a ColorSidecars,
}
/// S3 output -> S4 -> S5 -> real global-window S6 -> S7. Original S1 fields/alpha and
/// tone support are reevaluated from the immutable original mip, never synthesized from S3.
pub struct ExportProductRenderer<'a,'ctx,C> {
    pub(super) ctx:&'ctx GpuContext,
    pub(super) pool:std::rc::Rc<RefCell<&'a mut TexturePool>>,
    pub(super) registry:&'a mut LutRegistry,
    pub(super) original:crate::export::SourceDescriptor,
    pub(super) prepared_scene:&'a mut dyn crate::export::moisture_consumer::VerifiedReader,
    pub(super) prepared_window_pixels:u64,
    pub(super) warp:Option<GeometryWindowTexture<'a>>,
    pub(super) person:Option<GeometryWindowTexture<'a>>,
    pub(super) optical_lut:Option<OpticalLutBinding<'a>>,
    pub(super) relight_sidecar:Option<&'a crate::sidecars::relight::ActiveRelightSidecar>,
    pub(super) guide:&'a GlobalDetailGuide,
    pub(super) statistics:&'a GlobalToneStatistics,
    pub(super) local_controls:Option<&'a wgpu::Texture>,
    pub(super) local_color:Option<&'a LocalColorBindings>,
    pub(super) skin_inputs:SkinToneInputs<'a>,
    pub(super) makeup_inputs:MakeupTileInputs<'a>,
    pub(super) eyelight:Option<&'a pm_render_contract::eye_material::EyelightBank>,
    pub(super) makeup_slot_mask:u64,
    pub(super) makeup_assets:MakeupResources<'a>,
    pub(super) repair:Option<RepairCanvas<'a>>,
    pub(super) curves:&'a ColorSidecars,
    pub(super) params:RenderParams,
    pub(super) s1_format:wgpu::TextureFormat,
    pub(super) tone_format:wgpu::TextureFormat,
    pub(super) portrait:PortraitParams,
    pub(super) hdr:Option<NativeHdrParams>,
    pub(super) windows:ProductWindows,
    pub(super) snapshot:&'a JobSnapshot,
    pub(super) current:&'a C,
    pub(super) ledger:Arc<dyn CheckpointLedger>,
    pub(super) s1:Arc<SourceWindowFactory<'ctx>>,
    pub(super) s4:SkinTonePass,
    pub(super) relight:Option<PortraitRelightPass>,
    pub(super) s5:TonePass,
    pub(super) s6:MakeupTileFactory<'ctx>,
    pub(super) s7:ColorPass,
    pub(super) fields:ToneFieldsPass,
    pub(super) repair_pass:crate::aux::repair::RepairCompositionPass,
    pub(super) binding:std::rc::Rc<RefCell<Option<SourceWindowBinding<'ctx>>>>,
    _assets:ExternalReservation,
    _ledger:Reservation,
}
impl<'a,'ctx,C:JobSnapshotCurrent> ExportProductRenderer<'a,'ctx,C> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(ctx:&'ctx GpuContext, resources:ProductResources<'a>, params:RenderParams,
        portrait:PortraitParams, hdr:Option<NativeHdrParams>, windows:ProductWindows,
        ledger:Arc<dyn CheckpointLedger>, snapshot:&'a JobSnapshot,current:&'a C)->Result<Self> {
        Self::for_precision(ctx,resources,params,portrait,hdr,windows,ledger,snapshot,current,wgpu::TextureFormat::Rgba32Float,wgpu::TextureFormat::Rgba32Float)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn for_precision(ctx:&'ctx GpuContext, resources:ProductResources<'a>, params:RenderParams,
        portrait:PortraitParams,hdr:Option<NativeHdrParams>,windows:ProductWindows,ledger:Arc<dyn CheckpointLedger>,
        snapshot:&'a JobSnapshot,current:&'a C,s1_format:wgpu::TextureFormat,tone_format:wgpu::TextureFormat)->Result<Self> {
        snapshot.validate()?;resources.guide.snapshot.require(snapshot)?;resources.statistics.snapshot.require(snapshot)?;
        portrait.validate()?;resources.curves.validate()?;
        ensure!(params.geometry.full_size==windows.full_source && params.geometry.canvas_size==windows.full_canvas
            && windows.makeup.eyelight==portrait.makeup.eyelight && windows.makeup.values()==portrait.makeup.values(),"product window controls/geometry differ");
        // Revisions also track empty clears and inactive banks; they do not imply active inputs.
        ensure!(snapshot.revisions.sidecars.local_hsl==0 || resources.local_color.is_some(),"active local color bindings are missing");
        ensure!(hdr.as_ref().is_none_or(|h|h.is_hdr()),"Float product requires an actual native HDR companion");
        ensure!(hdr.is_some()==(windows.boundary==crate::passes::beauty_makeup::MakeupBoundary::NativeDisplaySrgbF32),"explicit HDR S5/S6 boundary differs");
        ensure!(portrait.skin.is_identity() || resources.skin.masks.is_some(),"active S4 has no real portrait masks");
        if let Some(opt) = resources.optical_lut { opt.validate(&ctx.device)?; }
        ensure!(windows.producer.source_fields==super::source_fields_producer_with_optical(snapshot,params.geometry,windows.mip,resources.optical_lut)?,
            "S6 SourceFields producer differs from original S1");
        ensure!(windows.has_coverage == resources.makeup.masks.has_coverage && windows.producer == resources.makeup.producer,
            "S6 actual coverage/producer differs from window plan");
        ensure!(resources.prepared_scene.descriptor().extent == pm_render_contract::RenderExtent {width:windows.full_canvas[0],height:windows.full_canvas[1]},
            "prepared S3 scene is not the complete global canvas");
        resources.original_mip.validate()?;resources.prepared_scene.verify()?;
        ensure!(resources.prepared_window_pixels > 0, "prepared output reader has no actual window lease");
        ensure!(resources.original_mip.identity == (snapshot.revisions.source_id,snapshot.revisions.source_revision),"original source identity differs from snapshot");
        let opt_assets = 2 * pm_render_contract::OpticalCorrectionLut::BYTE_SIZE as u64;
        let relight_assets = if params.relight.is_active() { PortraitRelightPass::IMMUTABLE_ASSET_BYTES } else { 0 };
        let bytes=TonePass::IMMUTABLE_ASSET_BYTES+opt_assets+relight_assets+120;
        let assets=resources.pool.reserve_external(bytes)?;
        let charge=Reservation::new(ledger.clone(),CheckpointMemory {buffer_bytes:TonePass::IMMUTABLE_ASSET_BYTES+opt_assets,texture_bytes:120+relight_assets,..Default::default()})?;
        let s1=Arc::new(SourceWindowFactory::new(&ctx.device,s1_format)?);
        let s4=SkinTonePass::new(ctx)?;
        let relight=params.relight.is_active().then(||PortraitRelightPass::new_for_format_cached(&ctx.device,&ctx.queue,wgpu::TextureFormat::Rgba32Float,ctx.pipeline_cache()));
        let s5=if hdr.is_some(){TonePass::new_native_hdr(&ctx.device)}else{TonePass::new_for_format(&ctx.device,tone_format)};
        let s6=MakeupTileFactory::new(ctx,windows.boundary)?;
        let s7=if hdr.is_some(){ColorPass::new_native_hdr(&ctx.device)?}else{ColorPass::new(&ctx.device)?};
        let fields=ToneFieldsPass::new(&ctx.device);
        let repair_pass=crate::aux::repair::RepairCompositionPass::with_rgba_coverage(&ctx.device);ctx.check()?;
        Ok(Self {ctx,pool:std::rc::Rc::new(RefCell::new(resources.pool)),registry:resources.registry,original:resources.original_mip,prepared_scene:resources.prepared_scene,prepared_window_pixels:resources.prepared_window_pixels,
            warp:resources.warp,person:resources.person,optical_lut:resources.optical_lut,relight_sidecar:resources.relight_sidecar,guide:resources.guide,statistics:resources.statistics,
            local_controls:resources.local_controls,local_color:resources.local_color,skin_inputs:resources.skin,
            makeup_inputs:resources.makeup,eyelight:None,makeup_slot_mask:0,makeup_assets:resources.makeup_assets,repair:resources.repair,curves:resources.curves,
            params,s1_format,tone_format,portrait,hdr,windows,snapshot,current,ledger,s1,s4,relight,s5,s6,s7,fields,repair_pass,binding:std::rc::Rc::new(RefCell::new(None)),_assets:assets,_ledger:charge})
    }
    pub(super) fn with_makeup_slot_mask(mut self, mask: u64, eyelight: Option<&'a pm_render_contract::eye_material::EyelightBank>) -> Self {
        self.eyelight = eyelight;
        self.makeup_slot_mask = mask;
        self
    }
    pub fn check_device(&self)->Result<()> {self.ctx.check()}
    pub fn windows(&self)->&ProductWindows {&self.windows}
    pub fn ledger(&self)->&Arc<dyn CheckpointLedger> {&self.ledger}
}
