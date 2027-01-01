use super::{
    wgpu_params::{self, GpuSourceInfo},
    RenderBackend,
};
use crate::{AdjustParams, DecodedImage, Frame};
use anyhow::{anyhow, ensure, Context, Result};
#[cfg(test)]
use pm_gpu_engine::uniforms::RenderParams;
use pm_gpu_engine::WgpuRenderEngine;
use pm_render_contract::{gpu_abi::warp_mode_b::AnchorTable, GpuIdentity, RendererState};
use std::sync::{Arc, Mutex, MutexGuard, Once, TryLockError};
#[path = "wgpu_backend/custom_document.rs"]
mod custom_document;
#[path = "wgpu_backend/geometry.rs"]
mod geometry;
#[path = "wgpu_backend/hdr.rs"]
mod hdr;
#[path = "wgpu_backend/bounded_export.rs"]
pub mod bounded_export;
#[path = "wgpu_backend/private_file_cache.rs"]
mod private_file_cache;
#[path = "wgpu_backend/lifecycle.rs"]
mod lifecycle;
#[path = "wgpu_backend/local_color.rs"]
mod local_color;
#[path = "wgpu_backend/repair.rs"]
mod repair;
#[path = "wgpu_backend/sidecars.rs"]
mod sidecars;
#[path = "wgpu_backend/raw_publication.rs"]
mod raw_publication;
#[path = "wgpu_backend/snapshot.rs"]
mod snapshot;
#[path = "wgpu_backend/state.rs"]
mod state;
#[cfg(test)]
#[path = "wgpu_backend/tests.rs"]
mod tests;
#[cfg(test)]
use lifecycle::validate_source;
use state::BackendState;
/// Product strategy; one transaction guard spans source resolution, GPU work and publication.
pub struct WgpuBackend {
    engine: Arc<WgpuRenderEngine>,
    portrait_warmup: Once,
    state: Mutex<BackendState>,
}
impl RenderBackend for WgpuBackend {
    fn set_node_cache_coordinator(&self, coordinator: Option<std::sync::Arc<dyn super::gpu_cache::NodeCacheCoordinator>>) -> Result<()> {
        self.engine.set_node_cache_coordinator(coordinator)
    }
    fn begin_private_file_cache(&self) -> Result<()> { self.begin_native_private_file_cache() }
    fn end_private_file_cache(&self) -> Result<()> { self.end_native_private_file_cache() }
    fn export_file(&self, request: super::export_file::ExportFileRequest<'_>) -> Result<super::export_file::ExportFileResult> {
        self.export_sdk_file(request)
    }
    fn revision_snapshot(&self) -> Result<Option<super::snapshot::BackendRevisionSnapshot>> {
        self.read_revision_snapshot()
    }
    fn raw_source_stamp(&self)->Result<super::RawSourceStamp> {WgpuBackend::raw_source_stamp(self)}
    fn reserve_raw_runtime(&self,plan:&super::RawImagePlan,host:&super::RawHostBudget)->Result<std::sync::Arc<super::RawSessionMemory>> {
        WgpuBackend::reserve_raw_runtime(self,plan,host)
    }
    fn reserve_raw_for_runtime(&self,plan:&super::RawImagePlan,host:&super::RawHostBudget,runtime:std::sync::Arc<super::RawSessionMemory>)->Result<std::sync::Arc<super::RawResidentMemory>> {
        WgpuBackend::reserve_raw_for_runtime(self,plan,host,runtime)
    }
    fn reserve_raw_residents(&self,plan:&super::RawImagePlan,host:&super::RawHostBudget)->Result<std::sync::Arc<super::RawResidentMemory>> {
        WgpuBackend::reserve_raw_residents(self,plan,host)
    }
    fn reauthorize_raw_source(&self,r:super::RawReauthorizationRequest<'_>)->Result<super::SourceLineage> {
        WgpuBackend::reauthorize_raw_source(self,r)
    }
    fn prepare_raw_publication(&self,r:super::RawPublicationRequest<'_>)->Result<super::PreparedRawSource<'_>> {
        WgpuBackend::prepare_raw_publication(self,r)
    }
    fn prepare_raw_amount(&self,r:super::RawAmountRequest<'_>)->Result<super::PreparedRawSource<'_>> {
        WgpuBackend::prepare_raw_amount(self,r)
    }
    fn publish_raw_source(&self,p:super::PreparedRawSource<'_>,bridge:&pm_gpu_engine::aux::ai_region::HostTensorBridge,guard:&mut dyn FnMut(&pm_gpu_engine::aux::raw_denoise::image::ImageEpoch)->Result<()>)->Result<super::SourceLineage> {
        WgpuBackend::publish_raw_source(self,p,bridge,guard)
    }

    fn set_cancellation_flag(&self,flag:Option<std::sync::Arc<std::sync::atomic::AtomicBool>>) {self.engine.set_cancellation_flag(flag);}
    fn readback_ms_total(&self)->Option<f64> { self.engine.readback_ms_total().ok() }
    fn graph_stats(&self) -> Option<(u32, u32, u32, u16)> {
        self.engine
            .graph_stats()
            .ok()
            .map(|s| (s.hits, s.dispatches, s.bypasses, s.dirty.bits()))
    }
    fn prepare_portrait_background(&self) {
        self.portrait_warmup.call_once(|| {
            let engine = Arc::clone(&self.engine);
            let result = std::thread::Builder::new().name("pm-portrait-warmup".into()).spawn(move || {
                if let Err(error) = engine.prepare_portrait_pipelines() {
                    eprintln!("[portrait_prepare] deferred warmup failed: {error:#}");
                }
            });
            if let Err(error) = result {
                eprintln!("[portrait_prepare] deferred warmup unavailable: {error}");
            }
        });
    }
    fn prewarm_ui_core(&self) -> Result<bool> {
        self.engine.prewarm_ui_core()
    }
    fn backend_identity(&self) -> &GpuIdentity {
        self.engine.backend_identity()
    }
    fn renderer_state(&self) -> Result<RendererState> {
        self.lifecycle_state()
    }
    fn explicit_retry_renderer(&self) -> Result<()> {
        // Reclaim caches under the source transaction lock; trim still reports device loss.
        self.trim_vram(true)
    }
    fn trim_vram(&self, aggressive: bool) -> Result<()> {
        let _state = self.state()?;
        self.engine.trim_vram(aggressive)
    }
    fn trim_vram_for_export(&self) -> Result<()> {
        let _state = self.state()?;
        self.engine.trim_vram_for_export()
    }
    fn gpu_budget_owner_id(&self) -> Option<String> {
        self.engine.budget_owner_id()
    }
    fn load_source(&self, source: &DecodedImage) -> Result<()> {
        self.load_original(source)
    }
    fn source_size(&self) -> Option<(u32, u32)> {
        self.state.lock().ok()?.source.map(|s| (s.width, s.height))
    }
    fn source_identity(&self) -> Option<(u64, u64)> {
        let _state = self.state.lock().ok()?;
        self.engine.source_identity()
    }
    fn output_size(&self, params: &AdjustParams) -> Result<(u32, u32)> {
        self.geometry_size(params)
    }
    fn set_face_mask_rgba(&self, w: u32, h: u32, rgba: &[u8]) -> Result<()> {
        self.set_selected_face_mask_rgba(w, h, rgba, -1.)
    }
    fn set_selected_face_mask_rgba(
        &self,
        w: u32,
        h: u32,
        rgba: &[u8],
        active_face: f32,
    ) -> Result<()> {
        WgpuBackend::set_selected_face_mask_rgba(self, w, h, rgba, active_face)
    }
    fn set_selected_face_mask_with_exclusion(
        &self,
        w: u32,
        h: u32,
        rgba: &[u8],
        active_face: f32,
        exclusion: Option<&[u8]>,
    ) -> Result<()> {
        WgpuBackend::set_selected_face_mask_with_exclusion(self, w, h, rgba, active_face, exclusion)
    }
    fn set_face_hlf_data(
        &self,
        w: u32,
        h: u32,
        rgba: &[u8],
        regions: &[pm_render_contract::semantics::FaceHlfRegion],
    ) -> Result<()> {
        WgpuBackend::set_face_hlf_data(self, w, h, rgba, regions)
    }
    fn set_eye_highlight_bank(
        &self,
        bank: Option<&pm_render_contract::eye_highlight::EyeHighlightBank>,
    ) -> Result<()> {
        WgpuBackend::set_eye_highlight_bank(self, bank)
    }
    fn set_eyelight_bank(
        &self,
        bank: Option<&pm_render_contract::eye_material::EyelightBank>,
    ) -> Result<()> {
        WgpuBackend::set_eyelight_bank(self, bank)
    }
    fn set_skin_texture_bank(
        &self,
        bank: Option<&pm_render_contract::SkinTextureBank>,
    ) -> Result<()> {
        WgpuBackend::set_skin_texture_bank(self, bank)
    }
    fn set_hlf_data(
        &self,
        w: u32,
        h: u32,
        rgba: &[u8],
        regions: &[pm_render_contract::semantics::FaceHlfRegion],
        body_planned: bool,
    ) -> Result<()> {
        WgpuBackend::set_hlf_data(self, w, h, rgba, regions, body_planned)
    }
    fn set_local_mask_bank(&self, w: u32, h: u32, c: u16, b: &[u8]) -> Result<()> {
        self.publish_local_mask(w, h, c, b)
    }
    fn set_custom_mask_bank(&self, w: u32, h: u32, c: u16, b: &[u8]) -> Result<()> {
        self.publish_custom_mask(w, h, c, b)
    }
    fn set_geometry_anchors(&self, faces: &[AnchorTable]) -> Result<()> {
        self.publish_anchors(faces)
    }
    fn set_gingiva_plan(&self, plan: Option<&pm_render_contract::geometry::GingivaPlan>) -> anyhow::Result<()> {
        self.publish_gingiva(plan)
    }
    fn set_face_surgery_plan(
        &self,
        plan: std::sync::Arc<pm_render_contract::geometry::FaceSurgeryPlan>,
    ) -> Result<std::sync::Arc<[f32]>> {
        self.publish_face_surgery(plan, &Default::default())
    }
    fn set_face_surgery_plan_with_regions(
        &self,
        plan: std::sync::Arc<pm_render_contract::geometry::FaceSurgeryPlan>,
        regions: &pm_render_contract::geometry::SubjectRegions,
    ) -> Result<std::sync::Arc<[f32]>> {
        self.publish_face_surgery(plan, regions)
    }
    fn set_warp_field(&self, w: u32, h: u32, xy: &[f32]) -> Result<()> {
        self.set_dense_warp(pm_render_contract::geometry::WarpFieldView {
            size: [w, h], xy, sampling: Default::default(),
        })
    }
    fn set_dense_warp(&self, field: pm_render_contract::geometry::WarpFieldView<'_>) -> Result<()> {
        self.publish_warp(field, &Default::default())
    }
    fn set_dense_warp_with_regions(
        &self,
        field: pm_render_contract::geometry::WarpFieldView<'_>,
        regions: &pm_render_contract::geometry::SubjectRegions,
    ) -> Result<()> {
        self.publish_warp(field, regions)
    }
    fn set_optical_lut(
        &self,
        lut: Option<&pm_render_contract::OpticalCorrectionLut>,
    ) -> Result<()> {
        WgpuBackend::set_optical_lut(self, lut)
    }
    fn set_relight_sidecar(
        &self,
        sidecar: Option<&super::RelightSidecarInput<'_>>,
    ) -> Result<()> {
        WgpuBackend::set_relight_sidecar(self, sidecar)
    }
    fn set_global_lut_path(&self, path: Option<&std::path::Path>) -> Result<()> {
        self.publish_global_lut_path(path)
    }
    fn set_ai_color_match_sidecar(
        &self,
        sidecar: Option<crate::color_match::AiColorMatchData>,
    ) -> Result<()> {
        self.publish_ai_color_match_sidecar(sidecar)
    }
    fn set_creative_look_source(
        &self,
        path: Option<&std::path::Path>,
        raw_meta: Option<&crate::dcp::RawColorMeta>,
    ) -> Result<()> {
        self.publish_creative_look_source(path, raw_meta)
    }
    fn set_curve_points(&self, c: u8, points: &[(f32, f32)]) -> Result<()> {
        self.publish_curve(c, points)
    }
    fn set_local_curve_points(&self, r: u8, c: u8, points: &[(f32, f32)]) -> Result<()> {
        self.publish_local_curve(r, c, points)
    }
    fn set_local_pro_grading(
        &self,
        bank: &crate::local_pro_grading::LocalProGradingBank,
    ) -> Result<()> {
        self.publish_local_pro_grading(bank)
    }
    fn run_lens_blur_rgba8(
        &self,
        rgba: &mut [u8],
        frame_w: u32,
        frame_h: u32,
        depth_w: u32,
        depth_h: u32,
        depth_values: &[f32],
        controls: [f32; 4],
        region: [f32; 4],
        scale: [f32; 4],
    ) -> Result<()> {
        self.engine.run_lens_blur_rgba8(
            rgba,
            frame_w,
            frame_h,
            depth_w,
            depth_h,
            depth_values,
            pm_gpu_engine::passes::lens_blur::LensBlurUniform {
                controls,
                region,
                scale,
            },
        )
    }
    fn set_custom_mask_raster_planes(&self, packed_planes: &[u8]) -> Result<()> {
        self.engine.set_custom_mask_raster_planes(packed_planes)
    }
    fn set_custom_mask_document_for_crop(
        &self,
        d: pm_render_contract::CustomMaskDocument,
        s: Option<u8>,
        c: Option<crate::crop::CropSettings>,
    ) -> Result<Option<Vec<u8>>> {
        self.publish_custom_document(d, s, c)
    }
    fn publish_custom_masks(
        &self,
        source: (u64, u64),
        document: pm_render_contract::CustomMaskDocument,
        _crop: Option<crate::crop::CropSettings>,
        packed_planes: Option<&[u8]>,
        verify: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        // Rasterization is source-aligned. Only a diagnostic overlay uses a crop transform.
        let state = self.state()?;
        ensure!(state.source.is_some(), "custom mask requires a loaded source");
        self.engine.publish_custom_masks(source, document, packed_planes, verify)
    }
    fn repair_state(&self) -> Result<(u64, u64, u64)> {
        self.repair_call(|e| e.repair_state())
    }
    fn inpaint_patches_snapshot(&self) -> Result<Vec<([u32; 4], Vec<u8>, bool)>> {
        self.repair_call(|e| e.inpaint_patches_snapshot())
    }
    fn automatic_inpaint_patches_snapshot(&self) -> Result<Vec<([u32; 4], Vec<u8>, bool)>> {
        self.repair_call(|e| e.automatic_inpaint_patches_snapshot())
    }
    fn replace_inpaint_patches(&self, p: &[([u32; 4], Vec<u8>, bool)]) -> Result<()> {
        self.repair_replace(p)
    }
    fn replace_automatic_inpaint_patches(&self, p: &[([u32; 4], &[u8])]) -> Result<()> {
        self.repair_call(|e| e.replace_automatic_inpaint_patches(p))
    }
    fn remove_diagnostics(&self, w: u32, h: u32, s: u8, input: Option<&[u8]>) -> Result<Vec<u8>> {
        self.repair_diagnostic(w, h, s, input)
    }
    fn repaired_source_preview(&self, rect: [u32; 4]) -> Result<Vec<u8>> {
        self.repair_call(|e| e.repaired_source_preview(rect))
    }
    fn remove_patch(&self, op: &pm_render_contract::RemoveOperation) -> Result<Vec<u8>> {
        self.repair_call(|e| e.remove_patch(op))
    }
    fn remove_scores(&self, op: &pm_render_contract::RemoveOperation) -> Result<[f32; 48]> {
        self.repair_call(|e| e.remove_scores(op))
    }
    fn apply_remove_operation(&self, op: &pm_render_contract::RemoveOperation) -> Result<u64> {
        self.repair_call(|e| e.apply_remove_operation(op))
    }
    fn export_rgba(&self, params: &AdjustParams) -> Result<Frame> {
        self.render_geometry_export(params)
    }
    fn export_hdr_f32(&self, params: &AdjustParams) -> Result<crate::hdr::HdrFrame> {
        self.export_native_hdr(params)
    }
    fn render_display(&self, target: &wgpu::Texture, p: &AdjustParams,
        tile: Option<([u32; 2], [u32; 4])>) -> Result<()> {
        self.render_geometry_display(target, p, tile)
    }
    fn render_portrait_display(&self, target: &wgpu::Texture, p: &AdjustParams,
        tile: Option<([u32; 2], [u32; 4])>) -> Result<()> {
        self.render_geometry_portrait_display(target, p, tile)
    }
    fn render_preview_rgba(&self, w: u32, h: u32, p: &AdjustParams) -> Result<Frame> {
        self.render_geometry_region(None, w, h, p)
    }
    fn render_region_rgba(
        &self,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        p: &AdjustParams,
    ) -> Result<Frame> {
        self.render_geometry_region(Some([x, y, w, h]), w, h, p)
    }
    fn supports_scaled_region(&self) -> bool {
        true
    }
    fn render_scaled_region_rgba(
        &self,
        canvas_w: u32,
        canvas_h: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        p: &AdjustParams,
    ) -> Result<Frame> {
        self.render_geometry_scaled_region([canvas_w, canvas_h], [x, y, w, h], p)
    }
    fn supports_gpu_retouch_composite(&self) -> bool {
        true
    }
    fn has_retouch_atlases(&self, atlas_keys: &[u64]) -> Vec<bool> {
        self.engine.has_retouch_atlases(atlas_keys)
    }
    fn composite_retouch_sequence_rgba8(
        &self,
        base_extent: [u32; 2],
        base_rgba8: &[u8],
        ops: &[super::GpuRetouchOp<'_>],
        color_space: super::RetouchColorSpace,
        l3_live: Option<(&[u8], [u32; 2], [u32; 2], bool)>,
        crop_rect_when_no_l3: [u32; 4],
    ) -> Result<Vec<u8>> {
        self.engine.composite_retouch_sequence_rgba8(
            base_extent,
            base_rgba8,
            ops,
            color_space,
            l3_live,
            crop_rect_when_no_l3,
        )
    }
    fn composite_retouch_sequence_rgba8_with_keep_texture(
        &self,
        base_extent: [u32; 2],
        base_rgba8: &[u8],
        ops: &[super::GpuRetouchOp<'_>],
        keep_texture: Option<&super::GpuRetouchKeepTexture<'_>>,
        color_space: super::RetouchColorSpace,
        l3_live: Option<(&[u8], [u32; 2], [u32; 2], bool)>,
        crop_rect_when_no_l3: [u32; 4],
    ) -> Result<Vec<u8>> {
        self.engine
            .composite_retouch_sequence_rgba8_with_keep_texture(
                base_extent,
                base_rgba8,
                ops,
                color_space,
                l3_live,
                crop_rect_when_no_l3,
                keep_texture,
            )
    }
    fn composite_retouch_sequence_rgba8_for_display(
        &self,
        base_extent: [u32; 2],
        base_rgba8: &[u8],
        ops: &[super::GpuRetouchOp<'_>],
        keep_texture: Option<&super::GpuRetouchKeepTexture<'_>>,
        color_space: super::RetouchColorSpace,
        l3_live: Option<(&[u8], [u32; 2], [u32; 2], bool)>,
        crop_rect_when_no_l3: [u32; 4],
        display_extent: Option<[u32; 2]>,
    ) -> Result<Vec<u8>> {
        self.engine.composite_retouch_sequence_rgba8_for_display(
            base_extent, base_rgba8, ops, color_space, l3_live,
            crop_rect_when_no_l3, keep_texture, display_extent,
        )
    }
    fn transfer_l3_rgba8_for_display(
        &self,
        pair_ids: Option<(u64, u64)>,
        base_extent: [u32; 2],
        base_rgba8: &[u8],
        l2_rgba8: &[u8],
        l3_rgba8: &[u8],
        l3_extent: [u32; 2],
        l2_offset: [u32; 2],
        clean_neighborhood: bool,
        display_extent: Option<[u32; 2]>,
    ) -> Result<Vec<u8>> {
        self.engine.transfer_l3_rgba8_for_display(
            pair_ids,
            base_extent,
            base_rgba8,
            l2_rgba8,
            l3_rgba8,
            l3_extent,
            l2_offset,
            clean_neighborhood,
            display_extent,
        )
    }
    fn render_display_with_l3_transfer(
        &self,
        target: &wgpu::Texture,
        params: &AdjustParams,
        pair_ids: Option<(u64, u64)>,
        base_extent: [u32; 2],
        base_rgba8: &[u8],
        l2_rgba8: &[u8],
        clean_neighborhood: bool,
    ) -> Result<()> {
        self.render_geometry_display_with_l3_transfer(
            target,
            params,
            pair_ids,
            base_extent,
            base_rgba8,
            l2_rgba8,
            clean_neighborhood,
        )
    }
}
#[cfg(test)]
fn parameters_for_render(
    p: &AdjustParams,
    s: GpuSourceInfo,
    w: u32,
    h: u32,
) -> Result<RenderParams> {
    wgpu_params::pack(p, s, w, h)
}
