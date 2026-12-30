use super::super::wgpu_params::GpuSourceInfo;
use crate::curves::CurveBank;
use anyhow::Result;
use pm_gpu_engine::uniforms::color::ColorSidecars;

#[derive(Clone, Debug)]
pub(super) struct CreativeLookSourceState {
    pub source_tag: String,
    pub current_rgb_cam: Option<[[f32; 3]; 3]>,
    pub raw_h2_scale: f32,
    pub native_sr2: Option<std::sync::Arc<crate::sony_sr2::SonySr2Data>>,
}

/// The adapter holds one transaction lock from source metadata resolution through
/// GPU submission/readback. Points/LUTs reset only after source upload succeeds.
#[derive(Default)]
pub(super) struct BackendState {
    pub source: Option<GpuSourceInfo>,
    pub source_color_match_stats: Option<crate::color_match::ColorMatchStats>,
    pub ai_color_match: Option<crate::color_match::AiColorMatchData>,
    pub global_lut_path: Option<std::path::PathBuf>,
    pub creative_look_source: Option<CreativeLookSourceState>,
    pub raw_amount: Option<f32>,
    pub curves: CurveBank,
    pub sidecars: ColorSidecars,
    pub local_curves: super::local_color::LocalCurveBanks,
    pub private_file_cache: Option<super::private_file_cache::ScopedPrivateFileCurves>,
}
impl BackendState {
    pub fn source_params(&self,params:&crate::AdjustParams)->Result<crate::AdjustParams> {
        let mut packed=*params;
        if let Some(amount)=self.raw_amount {
            anyhow::ensure!(params.ai_denoise_amount==amount*100.,"RAW amount differs from accepted source; prepare/publish the requested amount first");
            packed.ai_denoise_amount=0.;
        }
        Ok(packed)
    }
    pub fn replace_curve(&mut self, channel: u8, points: &[(f32, f32)]) -> Result<()> {
        let mut candidate = self.curves.clone();
        candidate.replace(channel, points)?;
        let sidecars = ColorSidecars {
            curves: candidate.sample_major(256),
            ..Default::default()
        };
        sidecars.validate()?;
        self.curves = candidate;
        self.sidecars = sidecars;
        Ok(())
    }
    pub fn effective_color_sidecars(
        &self,
        params: &crate::AdjustParams,
    ) -> Result<(ColorSidecars, u32)> {
        let mut sidecars = self.sidecars.clone();
        let mut lut_size = 0u32;
        let lut_id = params.global_lut_id.round().max(0.0) as u32;
        if lut_id > 0 && params.global_lut_strength > 1e-4 {
            if let Some(lut) =
                crate::cube_lut::resolve_global_lut(lut_id, self.global_lut_path.as_deref())?
            {
                use std::hash::{Hash, Hasher};
                let input_color_space = if lut_id == crate::cube_lut::CUSTOM_GLOBAL_LUT_ID {
                    crate::cube_lut::LutInputColorSpace::from_f32(params.global_lut_color_space)
                        .as_u32()
                } else {
                    0
                };
                let rgb_vec = lut.packed_rgb_f32();
                let mut h = std::collections::hash_map::DefaultHasher::new();
                lut_id.hash(&mut h);
                lut.size.hash(&mut h);
                input_color_space.hash(&mut h);
                lut.title.hash(&mut h);
                for v in &rgb_vec {
                    v.to_bits().hash(&mut h);
                }
                let content_hash = h.finish().max(1);
                lut_size = lut.size;
                sidecars.global_lut = Some(pm_gpu_engine::uniforms::color::GlobalLutSidecar {
                    size: lut.size,
                    domain_min: lut.domain_min,
                    domain_max: lut.domain_max,
                    input_color_space,
                    rgb: std::sync::Arc::from(rgb_vec),
                    content_hash,
                });
            }
        }
        if params.color_match_strength > 1e-4 {
            let tone_scale = (params.color_match_tone / 100.0).clamp(0.0, 2.0);
            let color_scale = (params.color_match_color / 100.0).clamp(0.0, 2.0);
            if let Some(ai) = &self.ai_color_match {
                sidecars.ai_color_match = Some(pm_gpu_engine::uniforms::color::AiColorMatchSidecar {
                    lut_size: ai.lut_size,
                    lut_rgb: std::sync::Arc::clone(&ai.lut_rgb),
                    grid_d: ai.grid_d,
                    grid_h: ai.grid_h,
                    grid_w: ai.grid_w,
                    grid_affine: std::sync::Arc::clone(&ai.grid_affine),
                    tone_scale,
                    color_scale,
                    content_hash: ai.content_hash,
                });
            } else if params.color_match_stats.is_active() {
                if let Some(src) = self.source_color_match_stats {
                    if src.is_active() {
                        sidecars.color_match = Some(pm_gpu_engine::uniforms::color::ColorMatchTransfer {
                            src_l_q: src.l_quantiles,
                            ref_l_q: params.color_match_stats.l_quantiles,
                            src_ab_mean: [src.a_mean, src.b_mean],
                            src_ab_std: [src.a_std, src.b_std],
                            ref_ab_mean: [
                                params.color_match_stats.a_mean,
                                params.color_match_stats.b_mean,
                            ],
                            ref_ab_std: [
                                params.color_match_stats.a_std,
                                params.color_match_stats.b_std,
                            ],
                            tone_scale,
                            color_scale,
                        });
                    }
                }
            }
        }
        if params.creative_look_strength > 1e-4 {
            if let (Some(look_code), Some(source)) = (
                crate::sony_sr2::SonyLookCode::from_f32(params.creative_look_id),
                self.source,
            ) {
                let illuminant =
                    crate::sony_sr2::CreativeLookIlluminant::from_f32(params.creative_look_illuminant);
                let as_shot_kelvin = source.as_shot_wb.map(|wb| wb.kelvin);
                let effective_kelvin = if params.kelvin > 0.0 {
                    params.kelvin
                } else {
                    as_shot_kelvin.unwrap_or(5500.0)
                };
                let (source_tag, current_rgb_cam, raw_h2_scale, native_sr2) = self
                    .creative_look_source
                    .as_ref()
                    .map(|s| {
                        (
                            s.source_tag.as_str(),
                            s.current_rgb_cam,
                            s.raw_h2_scale,
                            s.native_sr2.clone(),
                        )
                    })
                    .unwrap_or(("", None, 1.0, None));
                let ctx = crate::sony_look::CreativeLookContext {
                    source_encoding: source.encoding,
                    exposure_bias: source.exposure_bias,
                    current_rgb_cam,
                    raw_h2_scale,
                    as_shot_kelvin,
                    native_sr2,
                };
                if let Some(resolved) = crate::sony_look::resolve_and_bake_creative_look_cached(
                    source_tag,
                    &ctx,
                    look_code,
                    illuminant,
                    effective_kelvin,
                ) {
                    sidecars.creative_look =
                        Some(pm_gpu_engine::uniforms::color::CreativeLookSidecar {
                            size: resolved.size,
                            rgb: resolved.rgb,
                            content_hash: resolved.content_hash,
                        });
                }
            }
        }
        Ok((sidecars, lut_size))
    }
    pub fn patch_color_params(
        packed: &mut pm_gpu_engine::uniforms::RenderParams,
        sidecars: &ColorSidecars,
        lut_size: u32,
    ) {
        if lut_size >= 2 && sidecars.global_lut.is_some() {
            packed.color.parametric_splits[3] = lut_size as f32;
        } else {
            packed.color.parametric_splits[3] = 0.0;
            packed.color.vignette_extra[2] = 0.0;
        }
        if sidecars.color_match.is_none() && sidecars.ai_color_match.is_none() {
            packed.color.vignette_extra[3] = 0.0;
            packed.color.calibration_sat[3] = 0.0;
        }
        if let Some(cl) = &sidecars.creative_look {
            packed.color.guide_options[3] = cl.size as f32;
        } else {
            packed.color.guide_options[2] = 0.0;
            packed.color.guide_options[3] = 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn raw_amount_requires_explicit_publication_and_only_consumes_its_own_field() {
        let state=BackendState{raw_amount:Some(0.37),..Default::default()};
        let p=crate::AdjustParams{ai_denoise_amount:37.,exposure:0.25,..Default::default()};
        let packed=state.source_params(&p).unwrap();
        assert_eq!(packed.ai_denoise_amount,0.);assert_eq!(packed.exposure,p.exposure);
        assert!(state.source_params(&crate::AdjustParams::default()).is_err());
        assert!(state.source_params(&crate::AdjustParams{ai_denoise_amount:f32::NAN,..p}).is_err());
        assert_eq!(BackendState::default().source_params(&p).unwrap().ai_denoise_amount,37.);
    }
    #[test]
    fn curve_failure_leaves_points_and_packed_lut_unchanged() {
        let mut state = BackendState::default();
        state
            .replace_curve(0, &[(0.0, 0.0), (0.5, 0.7), (1.0, 1.0)])
            .unwrap();
        let old = state.sidecars.curves.clone();
        let points = state.curves.channels.clone();
        assert!(state.replace_curve(4, &[]).is_err());
        assert!(state.replace_curve(0, &[(f32::NAN, 0.0)]).is_err());
        assert_eq!(state.sidecars.curves, old);
        assert_eq!(state.curves.channels, points);
    }
}
