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
    pub(super) fn publish_warp(&self, field: pm_render_contract::geometry::WarpFieldView<'_>) -> Result<()> {
        let state = self.state()?;
        state.source.context("warp requires source")?;
        self.engine.set_dense_warp(field)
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
    pub fn set_relight_sidecar(
        &self,
        sidecar: Option<&pm_gpu_engine::RelightSidecarInput<'_>>,
    ) -> Result<()> {
        let state = self.state()?;
        if sidecar.is_some() {
            state.source.context("relight sidecar requires source")?;
        }
        self.engine.set_relight_sidecar(sidecar)?;
        Ok(())
    }
    pub(super) fn publish_global_lut_path(&self, path: Option<&std::path::Path>) -> Result<()> {
        let mut state = self.state()?;
        state.global_lut_path = path.map(std::path::Path::to_path_buf);
        Ok(())
    }
    pub(super) fn publish_ai_color_match_sidecar(
        &self,
        sidecar: Option<crate::color_match::AiColorMatchData>,
    ) -> Result<()> {
        let mut state = self.state()?;
        state.ai_color_match = sidecar;
        Ok(())
    }
    pub(super) fn publish_creative_look_source(
        &self,
        path: Option<&std::path::Path>,
        raw_meta: Option<&crate::dcp::RawColorMeta>,
    ) -> Result<()> {
        let mut state = self.state()?;
        let Some(p) = path else {
            state.creative_look_source = None;
            return Ok(());
        };
        let native_sr2 = crate::sony_sr2::parse_sony_sr2_cached(p).ok().flatten();
        let header_cal = if raw_meta.is_some() || native_sr2.is_some() {
            crate::raw::read_header_calibration(p).ok()
        } else {
            None
        };
        let current_rgb_cam = raw_meta
            .map(|m| m.rgb_cam)
            .or_else(|| header_cal.as_ref().map(|c| c.rgb_cam));
        let raw_h2_scale = header_cal.as_ref().map_or(1.0, |c| c.h2_scale);
        state.creative_look_source = Some(super::state::CreativeLookSourceState {
            source_tag: p.to_string_lossy().into_owned(),
            current_rgb_cam,
            raw_h2_scale,
            native_sr2,
        });
        Ok(())
    }
    pub(super) fn publish_local_pro_grading(
        &self,
        bank: &crate::local_pro_grading::LocalProGradingBank,
    ) -> Result<()> {
        use crate::cube_lut::CubeLut3D;
        use pm_gpu_engine::passes::local_pro_grading::{
            LocalPointColorGpu, ProGradingRecordGpu, FLAG_DETAIL, FLAG_LUT_3D, FLAG_POINT_COLOR,
        };
        use std::{
            collections::HashMap,
            sync::{Arc, Mutex, OnceLock},
        };

        static LUT_CACHE: OnceLock<Mutex<HashMap<String, Arc<CubeLut3D>>>> = OnceLock::new();
        let resolve_cached_lut = |spec: &str| -> Result<Arc<CubeLut3D>> {
            let cache = LUT_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
            if let Some(hit) = cache.lock().unwrap_or_else(|p| p.into_inner()).get(spec).cloned() {
                return Ok(hit);
            }
            let parsed = Arc::new(CubeLut3D::resolve_ref(spec)?);
            let mut guard = cache.lock().unwrap_or_else(|p| p.into_inner());
            if guard.len() >= 32 {
                guard.clear();
            }
            guard.insert(spec.to_owned(), parsed.clone());
            Ok(parsed)
        };

        let mut records = Vec::new();
        let mut lut_data: Vec<[f32; 4]> = Vec::new();

        for (&rec_idx, entry) in bank {
            if entry.is_neutral() {
                continue;
            }
            entry.validate()?;
            let rec_usize = usize::from(rec_idx);
            if rec_usize >= crate::LOCAL_ADJUSTMENT_RECORDS {
                continue;
            }
            let (mask, semantic) = if rec_usize < pm_render_contract::LOCAL_ADJUSTMENT_AI_RECORDS {
                ((rec_usize / 17) as u32 + 1, (rec_usize % 17) as u32)
            } else {
                (7 + (rec_usize - pm_render_contract::LOCAL_ADJUSTMENT_AI_RECORDS) as u32, 0)
            };

            let mut flags = 0u32;
            let mut points_gpu = [LocalPointColorGpu::default(); 4];
            let mut point_count = 0u32;
            for pt in entry.point_colors.iter().take(4) {
                if !pt.is_neutral() {
                    let packed = pt.pack_gpu();
                    points_gpu[point_count as usize] = LocalPointColorGpu {
                        sample: packed[0],
                        adjustment: packed[1],
                        widths: packed[2],
                    };
                    point_count += 1;
                }
            }
            if point_count > 0 {
                flags |= FLAG_POINT_COLOR;
            }

            let mut lut_meta = [0u32; 4];
            let mut lut_domain_min = [0.0_f32; 4];
            let mut lut_domain_max = [1.0_f32; 4];
            let mut lut_strength = 0.0_f32;
            if entry.has_lut() {
                if let Some(spec) = entry.lut_3d.path.as_deref() {
                    if let Ok(lut) = resolve_cached_lut(spec) {
                        let offset = lut_data.len() as u32;
                        lut_data.extend_from_slice(lut.packed_gpu_rgba32f());
                        lut_meta = [offset, lut.size, 0, 0];
                        lut_domain_min = [lut.domain_min[0], lut.domain_min[1], lut.domain_min[2], 0.0];
                        lut_domain_max = [lut.domain_max[0], lut.domain_max[1], lut.domain_max[2], 0.0];
                        lut_strength = entry.lut_3d.strength.clamp(0.0, 1.0);
                        flags |= FLAG_LUT_3D;
                    }
                }
            }

            if entry.has_detail() {
                flags |= FLAG_DETAIL;
            }

            if flags != 0 {
                records.push(ProGradingRecordGpu {
                    header: [mask, semantic, flags, point_count],
                    detail0: [
                        entry.detail.sharpness,
                        entry.detail.sharpness_radius,
                        entry.detail.sharpness_masking,
                        entry.detail.denoise_luma,
                    ],
                    detail1: [
                        entry.detail.denoise_chroma,
                        entry.detail.moire,
                        lut_strength,
                        entry.blend_mode as u8 as f32,
                    ],
                    lut_meta,
                    lut_domain_min,
                    lut_domain_max,
                    points: points_gpu,
                });
            }
        }

        self.engine.set_local_pro_grading(records, lut_data)
    }
}
