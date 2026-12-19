//! Source-guarded sidecar and curve transactions.
use super::*;
impl WgpuBackend {
    pub fn set_selected_face_mask_rgba(
        &self,
        w: u32,
        h: u32,
        rgba: &[u8],
        active_face: f32,
    ) -> Result<()> {
        let state = self.state()?;
        state
            .source
            .context("portrait masks require active source")?;
        self.engine.set_selected_face_mask_rgba(
            w,
            h,
            rgba,
            wgpu_params::portrait::active_face(active_face)?,
        )
    }
    pub fn set_face_hlf_data(
        &self,
        w: u32,
        h: u32,
        rgba: &[u8],
        regions: &[pm_render_contract::semantics::FaceHlfRegion],
    ) -> Result<()> {
        let state = self.state()?;
        state
            .source
            .context("face HLF masks require active source")?;
        self.engine.set_face_hlf_data(w, h, rgba, regions)
    }
    pub fn set_eye_highlight_bank(
        &self,
        bank: Option<&pm_render_contract::eye_highlight::EyeHighlightBank>,
    ) -> Result<()> {
        let state = self.state()?;
        state
            .source
            .context("eye highlight masks require active source")?;
        self.engine.set_eye_highlight_bank(bank)
    }
    pub fn set_eyelight_bank(
        &self,
        bank: Option<&pm_render_contract::eye_material::EyelightBank>,
    ) -> Result<()> {
        let state = self.state()?;
        state.source.context("eyelight meshes require active source")?;
        self.engine.set_eyelight_bank(bank)
    }
    pub fn set_skin_texture_bank(
        &self,
        bank: Option<&pm_render_contract::SkinTextureBank>,
    ) -> Result<()> {
        let state = self.state()?;
        let source = state.source.context("skin texture requires active source")?;
        if let Some(bank) = bank {
            bank.validate().map_err(anyhow::Error::msg)?;
            anyhow::ensure!(bank.full_extent == [source.width, source.height], "skin texture source extent mismatch");
        }
        self.engine.set_skin_texture_bank(bank)
    }
    pub fn set_hlf_data(
        &self,
        w: u32,
        h: u32,
        rgba: &[u8],
        regions: &[pm_render_contract::semantics::FaceHlfRegion],
        body_planned: bool,
    ) -> Result<()> {
        let state = self.state()?;
        state
            .source
            .context("HLF masks require active source")?;
        self.engine.set_hlf_data(w, h, rgba, regions, body_planned)
    }
    pub(super) fn publish_local_mask(
        &self,
        w: u32,
        h: u32,
        channels: u16,
        bytes: &[u8],
    ) -> Result<()> {
        let state = self.state()?;
        state.source.context("local masks require source")?;
        ensure!(
            matches!(channels, 1 | 20 | 48 | 68 | 69),
            "local mask bank layout must have 1, 20, 48, 68 or ROI1 layout"
        );
        self.engine
            .set_local_mask_bank(w, h, u32::from(channels), bytes)
    }
    pub(super) fn publish_custom_mask(
        &self,
        w: u32,
        h: u32,
        channels: u16,
        bytes: &[u8],
    ) -> Result<()> {
        let state = self.state()?;
        state.source.context("custom masks require source")?;
        self.engine
            .set_custom_mask_bank(w, h, u32::from(channels), bytes)
    }
    pub(super) fn publish_curve(&self, c: u8, points: &[(f32, f32)]) -> Result<()> {
        crate::curves::validate_curve_points(c, points)?;
        let mut state = self.state()?;
        state.source.context("curves require source")?;
        if let Some(saved) = &state.private_file_cache { saved.check_curve(&saved.curves, c, points)?; }
        state.replace_curve(c, points)
    }
    pub(super) fn publish_local_curve(&self, r: u8, c: u8, points: &[(f32, f32)]) -> Result<()> {
        let mut state = self.state()?;
        state.source.context("local curves require source")?;
        let candidate = state.local_curves.candidate(r, c, points)?;
        if let Some(saved) = &state.private_file_cache { saved.check_curve(&saved.local_curves.banks[r as usize], c, points)?; }
        self.engine.set_local_curve_lut(&candidate.samples())?;
        state.local_curves = candidate;
        Ok(())
    }
    pub(super) fn publish_anchors(&self, faces: &[[[f32; 4]; 64]]) -> Result<()> {
        let state = self.state()?;
        state.source.context("geometry requires source")?;
        self.engine.set_geometry_anchors(faces)
    }
    pub(super) fn publish_gingiva(&self, plan: Option<&pm_render_contract::geometry::GingivaPlan>) -> Result<()> {
        let state = self.state()?;
        state.source.context("RemoveGingiva requires source")?;
        self.engine.set_gingiva_plan(plan)
    }
    pub(super) fn publish_face_surgery(
        &self,
        plan: std::sync::Arc<pm_render_contract::geometry::FaceSurgeryPlan>,
    ) -> Result<std::sync::Arc<[f32]>> {
        let state = self.state()?;
        state.source.context("face surgery requires source")?;
        self.engine.set_face_surgery_plan(plan)
    }
    pub(super) fn publish_warp(&self, w: u32, h: u32, xy: &[f32]) -> Result<()> {
        let state = self.state()?;
        state.source.context("warp requires source")?;
        self.engine.set_warp_field(w, h, xy)
    }
    pub fn set_optical_lut(
        &self,
        lut: Option<&pm_render_contract::OpticalCorrectionLut>,
    ) -> Result<()> {
        let state = self.state()?;
        if lut.is_some() {
            state.source.context("optical LUT requires source")?;
        }
        self.engine.set_optical_lut(lut)?;
        Ok(())
    }
}
