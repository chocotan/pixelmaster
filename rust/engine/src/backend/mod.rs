//! Production render boundary for the in-process wgpu backend.
//! Unsupported optional operations fail explicitly.

mod capabilities;
pub use capabilities::{RegionReader, WarpPublisher};
pub mod snapshot;
#[cfg(feature = "wgpu-backend")]
pub mod export_file;
mod raw_denoise;
pub use raw_denoise::RawDenoiseBackend;
#[cfg(feature = "wgpu-backend")]
pub mod raw_owned;
#[cfg(feature = "wgpu-backend")]
mod wgpu_adapter;
#[cfg(feature = "wgpu-backend")]
pub(crate) mod wgpu_params;

#[cfg(feature = "wgpu-backend")]
pub use wgpu_adapter::WgpuBackend;
#[cfg(feature = "wgpu-backend")]
pub use pm_gpu_engine::RelightSidecarInput;
#[cfg(feature = "wgpu-backend")]
pub use wgpu_adapter::bounded_export::{
    BoundedFileFormat, BoundedFileEncoder, encode_bounded_export, render_bounded_export,
};
#[cfg(feature = "wgpu-backend")]
pub use raw_owned::{PreparedRawSource,RawAmountRequest,RawPublicationRequest,RawReauthorizationRequest,SourceLineage,
    RawSourceStamp,RawImagePlan,RawHostBudget,RawResidentMemory,RawSessionMemory};

use crate::{crop::CropSettings, hdr::HdrFrame, AdjustParams, DecodedImage, Frame};
use anyhow::{bail, ensure, Result};
use pm_render_contract::{
    gpu_abi::warp_mode_b::AnchorTable, CustomMaskDocument, GpuIdentity, RemoveOperation, RendererState, SourceRgbStatistics,
    SourceRgbStatisticsRegion,
};

pub trait RenderBackend: RawDenoiseBackend {
    #[cfg(feature = "wgpu-backend")]
    fn set_node_cache_coordinator(&self, _coordinator: Option<std::sync::Arc<dyn gpu_cache::NodeCacheCoordinator>>) -> Result<()> { Ok(()) }
    #[cfg(feature = "wgpu-backend")]
    fn begin_private_file_cache(&self) -> Result<()> { unsupported("private file cache") }
    #[cfg(feature = "wgpu-backend")]
    fn end_private_file_cache(&self) -> Result<()> { unsupported("private file cache") }
    #[cfg(feature = "wgpu-backend")]
    fn export_file(&self, _request: export_file::ExportFileRequest<'_>) -> Result<export_file::ExportFileResult> {
        unsupported("bounded file export")
    }
    #[cfg(feature = "wgpu-backend")]
    fn raw_source_stamp(&self)->Result<RawSourceStamp> {unsupported("owned RAW source stamp")}
    #[cfg(feature = "wgpu-backend")]
    fn reserve_raw_runtime(&self,_plan:&RawImagePlan,_host:&RawHostBudget)->Result<std::sync::Arc<RawSessionMemory>> {
        unsupported("owned RAW runtime reservation")
    }
    #[cfg(feature = "wgpu-backend")]
    fn reserve_raw_for_runtime(&self,_plan:&RawImagePlan,_host:&RawHostBudget,_runtime:std::sync::Arc<RawSessionMemory>)->Result<std::sync::Arc<RawResidentMemory>> {
        unsupported("owned RAW per-source reservation")
    }
    #[cfg(feature = "wgpu-backend")]
    fn reserve_raw_residents(&self,_plan:&RawImagePlan,_host:&RawHostBudget)->Result<std::sync::Arc<RawResidentMemory>> {
        unsupported("owned RAW resident reservations")
    }
    #[cfg(feature = "wgpu-backend")]
    fn reauthorize_raw_source(&self,_request:RawReauthorizationRequest<'_>)->Result<SourceLineage> {
        unsupported("owned RAW source reauthorization")
    }
    #[cfg(feature = "wgpu-backend")]
    fn prepare_raw_publication(&self,_request:RawPublicationRequest<'_>)->Result<PreparedRawSource<'_>> {
        unsupported("owned RAW source preparation")
    }
    #[cfg(feature = "wgpu-backend")]
    fn prepare_raw_amount(&self,_request:RawAmountRequest<'_>)->Result<PreparedRawSource<'_>> {
        unsupported("owned RAW amount replay")
    }
    #[cfg(feature = "wgpu-backend")]
    fn publish_raw_source(&self,_prepared:PreparedRawSource<'_>,_bridge:&pm_gpu_engine::aux::ai_region::HostTensorBridge,
        _guard:&mut dyn FnMut(&pm_gpu_engine::aux::raw_denoise::image::ImageEpoch)->Result<()>)->Result<SourceLineage> {
        unsupported("owned RAW source publication")
    }

    /// Read accepted state only. Unsupported/custom backends may report no witness.
    fn revision_snapshot(&self) -> Result<Option<snapshot::BackendRevisionSnapshot>> { Ok(None) }
    /// Bind only around one synchronous render call; cancellation never marks the device lost.
    fn set_cancellation_flag(&self,_flag:Option<std::sync::Arc<std::sync::atomic::AtomicBool>>) {}
    /// Cumulative submission/wait/map/copy wall time; absent on backends without instrumentation.
    fn readback_ms_total(&self) -> Option<f64> { None }
    /// Last executed graph cache stats `(hits, dispatches, bypasses, dirty_mask)` if tracked.
    fn graph_stats(&self) -> Option<(u32, u32, u32, u16)> { None }
    fn prepare_portrait_background(&self) {}
    fn prewarm_ui_core(&self) -> Result<bool> { Ok(false) }
    fn backend_identity(&self) -> &GpuIdentity;
    fn renderer_state(&self) -> Result<RendererState>;
    fn load_source(&self, decoded: &DecodedImage) -> Result<()>;
    fn source_size(&self) -> Option<(u32, u32)>;
    fn source_identity(&self) -> Option<(u64, u64)>;
    fn output_size(&self, params: &AdjustParams) -> Result<(u32, u32)>;

    /// Render at the exact requested dimensions, matching the existing product API.
    #[cfg(feature = "wgpu-backend")]
    fn render_display(&self, _target: &wgpu::Texture, _params: &AdjustParams,
        _tile: Option<([u32; 2], [u32; 4])>) -> Result<()> {
        unsupported("direct display texture")
    }
    #[cfg(feature = "wgpu-backend")]
    fn render_portrait_display(&self, _target: &wgpu::Texture, _params: &AdjustParams,
        _tile: Option<([u32; 2], [u32; 4])>) -> Result<()> {
        unsupported("direct portrait display texture")
    }
    fn render_preview_rgba(&self, width: u32, height: u32, params: &AdjustParams) -> Result<Frame>;

    fn explicit_retry_renderer(&self) -> Result<()> {
        unsupported("explicit renderer retry")
    }
    fn trim_vram(&self, _aggressive: bool) -> Result<()> {
        unsupported("VRAM trimming")
    }
    fn trim_vram_for_export(&self) -> Result<()> {
        self.trim_vram(false)
    }
    fn gpu_budget_owner_id(&self) -> Option<String> {
        None
    }
    fn source_rgb_statistics(
        &self,
        _region: SourceRgbStatisticsRegion,
    ) -> Result<SourceRgbStatistics> {
        unsupported("source RGB statistics")
    }
    fn set_curve_points(&self, _channel: u8, _points: &[(f32, f32)]) -> Result<()> {
        unsupported("curves")
    }
    fn set_local_curve_points(
        &self,
        _record: u8,
        _channel: u8,
        _points: &[(f32, f32)],
    ) -> Result<()> {
        unsupported("local curves")
    }
    fn set_local_pro_grading(
        &self,
        _bank: &crate::local_pro_grading::LocalProGradingBank,
    ) -> Result<()> {
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn run_lens_blur_rgba8(
        &self,
        _rgba: &mut [u8],
        _frame_w: u32,
        _frame_h: u32,
        _depth_w: u32,
        _depth_h: u32,
        _depth_values: &[f32],
        _controls: [f32; 4],
        _region: [f32; 4],
        _scale: [f32; 4],
    ) -> Result<()> {
        unsupported("GPU lens blur")
    }
    fn set_face_mask_rgba(&self, _width: u32, _height: u32, _rgba: &[u8]) -> Result<()> {
        unsupported("face masks")
    }
    fn set_selected_face_mask_rgba(
        &self,
        _width: u32,
        _height: u32,
        _rgba: &[u8],
        _active_face: f32,
    ) -> Result<()> {
        unsupported("selected face masks")
    }
    /// Publish S3-only skin exclusion with the selected mask in one revision.
    /// S4, S6 and face selection continue to use the original RGBA.
    fn set_selected_face_mask_with_exclusion(
        &self,
        width: u32,
        height: u32,
        rgba: &[u8],
        active_face: f32,
        exclusion: Option<&[u8]>,
    ) -> Result<()> {
        if exclusion.is_some() {
            return unsupported("S3 face skin exclusion");
        }
        self.set_selected_face_mask_rgba(width, height, rgba, active_face)
    }
    fn set_face_hlf_data(
        &self,
        _width: u32,
        _height: u32,
        _rgba: &[u8],
        _regions: &[pm_render_contract::semantics::FaceHlfRegion],
    ) -> Result<()> {
        Ok(())
    }
    /// Publish (or clear) the per-eye `200x200` catchlight masks consumed by `eye_bright`.
    fn set_eye_highlight_bank(
        &self,
        _bank: Option<&pm_render_contract::eye_highlight::EyeHighlightBank>,
    ) -> Result<()> {
        Ok(())
    }
    /// Source-owned native iris meshes; a new analysis may clear the bank.
    fn set_eyelight_bank(
        &self,
        _bank: Option<&pm_render_contract::eye_material::EyelightBank>,
    ) -> Result<()> {
        Ok(())
    }
    fn set_skin_texture_bank(&self, bank: Option<&pm_render_contract::SkinTextureBank>) -> Result<()> {
        anyhow::ensure!(bank.is_none(), "backend does not support skin texture banks");
        Ok(())
    }
    /// Publish per-person HLF masks; with `body_planned` the RGBA is a Face (top) + Body (bottom) atlas.
    fn set_hlf_data(
        &self,
        width: u32,
        height: u32,
        rgba: &[u8],
        regions: &[pm_render_contract::semantics::FaceHlfRegion],
        _body_planned: bool,
    ) -> Result<()> {
        self.set_face_hlf_data(width, height, rgba, regions)
    }
    fn set_local_mask_bank(
        &self,
        _width: u32,
        _height: u32,
        _channels: u16,
        _bank: &[u8],
    ) -> Result<()> {
        unsupported("local masks")
    }
    fn set_custom_mask_bank(
        &self,
        _width: u32,
        _height: u32,
        _channels: u16,
        _bank: &[u8],
    ) -> Result<()> {
        unsupported("custom mask banks")
    }
    fn set_custom_mask_raster_planes(&self, _packed_planes: &[u8]) -> Result<()> {
        unsupported("custom mask raster planes")
    }
    fn set_custom_mask_document_for_crop(
        &self,
        _document: CustomMaskDocument,
        _diagnostic_slot: Option<u8>,
        _crop: Option<CropSettings>,
    ) -> Result<Option<Vec<u8>>> {
        unsupported("custom masks")
    }
    /// Commit the document and its referenced planes together. A missing payload reuses
    /// the installed planes for this source or clears them for a raster-free document.
    /// Verify immediately before the irreversible swap. The callback must not re-enter the backend.
    fn publish_custom_masks(
        &self,
        source: (u64, u64),
        document: CustomMaskDocument,
        crop: Option<CropSettings>,
        packed_planes: Option<&[u8]>,
        verify: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        // Legacy backends can still accept vector documents. Two separate writes cannot
        // guarantee rollback when their document setter fails after uploading planes.
        if packed_planes.is_some() || document.requires_raster_planes() {
            return unsupported("atomic custom raster mask publication");
        }
        ensure!(self.source_identity() == Some(source), "custom mask source changed");
        verify()?;
        self.set_custom_mask_document_for_crop(document, None, crop)?;
        Ok(())
    }
    fn set_geometry_anchors(&self, _faces: &[AnchorTable]) -> Result<()> {
        unsupported("geometry anchors")
    }
    fn set_gingiva_plan(&self, plan: Option<&pm_render_contract::geometry::GingivaPlan>) -> anyhow::Result<()> {
        anyhow::ensure!(plan.is_none(), "backend does not support RemoveGingiva");
        Ok(())
    }
    fn set_face_surgery_plan(
        &self,
        _plan: std::sync::Arc<pm_render_contract::geometry::FaceSurgeryPlan>,
    ) -> Result<std::sync::Arc<[f32]>> {
        anyhow::bail!("backend does not support FaceSurgery RGBA32F")
    }
    fn set_face_surgery_plan_with_regions(
        &self,
        plan: std::sync::Arc<pm_render_contract::geometry::FaceSurgeryPlan>,
        regions: &pm_render_contract::geometry::SubjectRegions,
    ) -> Result<std::sync::Arc<[f32]>> {
        if !regions.is_empty() {
            return unsupported("regional subject reconstruction with face surgery");
        }
        self.set_face_surgery_plan(plan)
    }
    fn set_warp_field(&self, _width: u32, _height: u32, _warp_xy: &[f32]) -> Result<()> {
        unsupported("warp fields")
    }
    fn set_dense_warp(&self, field: pm_render_contract::geometry::WarpFieldView<'_>) -> Result<()> {
        match field.sampling {
            pm_render_contract::geometry::WarpSampling::WholeImage => {
                self.set_warp_field(field.size[0], field.size[1], field.xy)
            }
            pm_render_contract::geometry::WarpSampling::Subject => unsupported("subject warp sampling"),
        }
    }
    fn set_dense_warp_with_regions(
        &self,
        field: pm_render_contract::geometry::WarpFieldView<'_>,
        regions: &pm_render_contract::geometry::SubjectRegions,
    ) -> Result<()> {
        if !regions.is_empty() {
            return unsupported("regional subject reconstruction");
        }
        self.set_dense_warp(field)
    }
    fn set_optical_lut(
        &self,
        _lut: Option<&pm_render_contract::OpticalCorrectionLut>,
    ) -> Result<()> {
        Ok(())
    }
    #[cfg(feature = "wgpu-backend")]
    fn set_relight_sidecar(&self, _sidecar: Option<&RelightSidecarInput<'_>>) -> Result<()> {
        Ok(())
    }
    fn set_global_lut_path(&self, _path: Option<&std::path::Path>) -> Result<()> {
        Ok(())
    }
    fn set_ai_color_match_sidecar(
        &self,
        _sidecar: Option<crate::color_match::AiColorMatchData>,
    ) -> Result<()> {
        Ok(())
    }
    fn set_creative_look_source(
        &self,
        _path: Option<&std::path::Path>,
        _raw_meta: Option<&crate::dcp::RawColorMeta>,
    ) -> Result<()> {
        Ok(())
    }
    fn replace_automatic_inpaint_patches(&self, _patches: &[([u32; 4], &[u8])]) -> Result<()> {
        unsupported("automatic inpainting")
    }
    fn render_region_rgba(
        &self,
        _origin_x: u32,
        _origin_y: u32,
        _width: u32,
        _height: u32,
        _params: &AdjustParams,
    ) -> Result<Frame> {
        unsupported("region rendering")
    }
    fn supports_scaled_region(&self) -> bool {
        false
    }
    #[allow(clippy::too_many_arguments)]
    fn render_scaled_region_rgba(
        &self,
        _canvas_width: u32,
        _canvas_height: u32,
        _origin_x: u32,
        _origin_y: u32,
        _width: u32,
        _height: u32,
        _params: &AdjustParams,
    ) -> Result<Frame> {
        unsupported("scaled region rendering")
    }
    fn export_rgba(&self, _params: &AdjustParams) -> Result<Frame> {
        unsupported("tiled export")
    }
    fn export_hdr_f32(&self, _params: &AdjustParams) -> Result<HdrFrame> {
        unsupported("HDR export")
    }
    fn repair_state(&self) -> Result<(u64,u64,u64)> {unsupported("repair epoch")}
    fn inpaint_patches_snapshot(&self) -> Result<Vec<([u32;4],Vec<u8>,bool)>> {unsupported("repair snapshot")}
    fn automatic_inpaint_patches_snapshot(&self) -> Result<Vec<([u32;4],Vec<u8>,bool)>> {unsupported("automatic repair snapshot")}
    fn replace_inpaint_patches(&self, _patches:&[([u32;4],Vec<u8>,bool)]) -> Result<()> {unsupported("repair replay")}
    fn clear_inpaint_patches(&self) -> Result<()> {self.replace_inpaint_patches(&[])}
    fn remove_diagnostics(&self, _width:u32,_height:u32,_sensitivity:u8,_input:Option<&[u8]>) -> Result<Vec<u8>> {unsupported("repair diagnostics")}
    fn repaired_source_preview(&self, _rect:[u32;4]) -> Result<Vec<u8>> {unsupported("repaired source preview")}
    fn apply_remove_operation(&self, _operation: &RemoveOperation) -> Result<u64> {
        unsupported("repair publication")
    }
    fn remove_patch(&self, _operation: &RemoveOperation) -> Result<Vec<u8>> {
        unsupported("repair patches")
    }
    fn remove_scores(&self, _operation: &RemoveOperation) -> Result<[f32; 48]> {
        unsupported("repair scores")
    }
    fn install_cleaned_base(&self, _width: u32, _height: u32, _rgba_f32: &[f32]) -> Result<()> {
        unsupported("cleaned base installation")
    }
    #[cfg(feature = "wgpu-backend")]
    fn supports_gpu_retouch_composite(&self) -> bool {
        false
    }
    #[cfg(feature = "wgpu-backend")]
    fn has_retouch_atlases(&self, atlas_keys: &[u64]) -> Vec<bool> {
        vec![false; atlas_keys.len()]
    }
    #[cfg(feature = "wgpu-backend")]
    fn composite_retouch_sequence_rgba8(
        &self,
        _base_extent: [u32; 2],
        _base_rgba8: &[u8],
        _ops: &[pm_gpu_engine::GpuRetouchOp<'_>],
        _color_space: pm_gpu_engine::RetouchColorSpace,
        _l3_live: Option<(&[u8], [u32; 2], [u32; 2], bool)>,
        _crop_rect_when_no_l3: [u32; 4],
    ) -> Result<Vec<u8>> {
        unsupported("GPU retouch delta compositing")
    }
    #[cfg(feature = "wgpu-backend")]
    fn composite_retouch_sequence_rgba8_with_keep_texture(
        &self,
        _base_extent: [u32; 2],
        _base_rgba8: &[u8],
        _ops: &[pm_gpu_engine::GpuRetouchOp<'_>],
        _keep_texture: Option<&pm_gpu_engine::GpuRetouchKeepTexture<'_>>,
        _color_space: pm_gpu_engine::RetouchColorSpace,
        _l3_live: Option<(&[u8], [u32; 2], [u32; 2], bool)>,
        _crop_rect_when_no_l3: [u32; 4],
    ) -> Result<Vec<u8>> {
        unsupported("GPU retouch delta compositing with keep_texture")
    }
    /// Final byte-domain display resize; backends must honor the extent or fail explicitly.
    #[cfg(feature = "wgpu-backend")]
    fn composite_retouch_sequence_rgba8_for_display(
        &self,
        base_extent: [u32; 2],
        base_rgba8: &[u8],
        ops: &[pm_gpu_engine::GpuRetouchOp<'_>],
        keep_texture: Option<&pm_gpu_engine::GpuRetouchKeepTexture<'_>>,
        color_space: pm_gpu_engine::RetouchColorSpace,
        l3_live: Option<(&[u8], [u32; 2], [u32; 2], bool)>,
        crop_rect_when_no_l3: [u32; 4],
        display_extent: Option<[u32; 2]>,
    ) -> Result<Vec<u8>> {
        let native = l3_live.map(|(_, extent, _, _)| extent)
            .unwrap_or([crop_rect_when_no_l3[2], crop_rect_when_no_l3[3]]);
        if display_extent.is_some_and(|extent| extent != native) {
            return unsupported("GPU retouch final RGBA8 display resize");
        }
        self.composite_retouch_sequence_rgba8_with_keep_texture(
            base_extent, base_rgba8, ops, keep_texture, color_space,
            l3_live, crop_rect_when_no_l3,
        )
    }
    #[cfg(feature = "wgpu-backend")]
    #[allow(clippy::too_many_arguments)]
    fn transfer_l3_rgba8_for_display(
        &self,
        _pair_ids: Option<(u64, u64)>,
        _base_extent: [u32; 2],
        _base_rgba8: &[u8],
        _l2_rgba8: &[u8],
        _l3_rgba8: &[u8],
        _l3_extent: [u32; 2],
        _l2_offset: [u32; 2],
        _clean_neighborhood: bool,
        _display_extent: Option<[u32; 2]>,
    ) -> Result<Vec<u8>> {
        unsupported("GPU standalone L3 transfer")
    }
    #[cfg(feature = "wgpu-backend")]
    #[allow(clippy::too_many_arguments)]
    fn render_display_with_l3_transfer(
        &self,
        _target: &wgpu::Texture,
        _params: &AdjustParams,
        _pair_ids: Option<(u64, u64)>,
        _base_extent: [u32; 2],
        _base_rgba8: &[u8],
        _l2_rgba8: &[u8],
        _clean_neighborhood: bool,
    ) -> Result<()> {
        unsupported("Direct GPU display render with L3 transfer")
    }
}

#[cfg(feature = "wgpu-backend")]
pub use pm_gpu_engine::{graph::cache as gpu_cache, graph::node as gpu_node, texture_pool::AllocationLedger as GpuAllocationLedger};

#[cfg(feature = "wgpu-backend")]
pub use pm_gpu_engine::{
    GpuRetouchKeepTexture, GpuRetouchOp, RetouchAtlasCacheMissError, RetouchAtlasHostSlices,
    RetouchBlendMode, RetouchColorSpace, RetouchPatchDesc,
};

#[cfg(any(feature = "wgpu-backend", test))]
pub(crate) fn validate_face_selection(value: f32) -> Result<pm_render_contract::semantics::ActiveFace> {
    pm_render_contract::semantics::ActiveFace::try_from(value).map_err(anyhow::Error::msg)
}

fn unsupported<T>(operation: &str) -> Result<T> {
    bail!("render backend does not support {operation}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn face_selection_rejects_nonfinite_fractional_and_out_of_range_values() {
        for valid in [-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 49.0] {
            assert!(validate_face_selection(valid).is_ok());
        }
        for invalid in [-2.0, 50.0, 0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(validate_face_selection(invalid).is_err());
        }
    }

    #[test]
    fn backends_are_object_safe_and_thread_safe() {
        fn assert_backend<T: RenderBackend>() {}
        fn accepts_trait_object(_: Option<Box<dyn RenderBackend>>) {}
        #[cfg(feature = "wgpu-backend")]
        assert_backend::<WgpuBackend>();
        accepts_trait_object(None);
        assert!(unsupported::<()>("curves")
            .unwrap_err()
            .to_string()
            .contains("curves"));
    }
}
