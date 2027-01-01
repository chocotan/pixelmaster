//! Unified 256-tap radial optical LUT baker combining Strategy-selected providers
//! (Sony embedded, DNG Opcode, pure-Rust Lensfun) with sensor-crop optical center
//! compensation, EV-linear vignetting blending, monotonicity enforcement, and auto-crop.

use crate::optical::embedded::{
    eval_dng_vignette_gain, eval_dng_warp, eval_sony_distortion_scale, eval_sony_tca_scale,
    eval_sony_vignette_gain,
};
use crate::optical::lensfun_provider::sample_lensfun_profile;
use crate::optical::meta::{DngEmbeddedCorrection, RawOpticalMeta, SonyEmbeddedCorrection};
use pm_render_contract::{solve_auto_crop_scale, OpticalCorrectionLut, OPTICAL_LUT_TAPS};
use serde::{Deserialize, Serialize};

/// Active optical correction provider selected by the baker Strategy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum OpticalProfileSource {
    #[default]
    None,
    EmbeddedSony,
    EmbeddedDng,
    Lensfun,
}

/// Human-readable & UI-consumable summary of the resolved optical correction profile.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct OpticalProfileSummary {
    pub source: OpticalProfileSource,
    pub profile_name: String,
    pub has_distortion: bool,
    pub has_tca: bool,
    pub has_vignette: bool,
    pub auto_crop_scale: f32,
    pub camera_label: String,
    pub lens_label: String,
}

/// Parameters controlling optical LUT baking for a single frame/source.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct OpticalBakeRequest {
    /// `0=Off`, `1=Auto`, `2=Embedded`, `3=Lensfun`, `4=CustomLcp` (Phase 3 -> identity).
    pub mode: u8,
    /// Distortion correction strength (`0..=200`, nominal `100`).
    pub distortion_amount: f32,
    /// Transverse chromatic aberration strength (`0..=200`, nominal `100`).
    pub tca_amount: f32,
    /// Vignetting correction strength (`0..=200`, nominal `100`, EV-linear).
    pub vignette_amount: f32,
    /// Whether to compute inscribed no-black-border `auto_crop_scale`.
    pub auto_crop: bool,
    /// Optional manual Lensfun lens model override (empty/None = automatic).
    pub lens_override: Option<String>,
}

impl Default for OpticalBakeRequest {
    fn default() -> Self {
        Self {
            mode: 1,
            distortion_amount: 100.0,
            tca_amount: 100.0,
            vignette_amount: 100.0,
            auto_crop: true,
            lens_override: None,
        }
    }
}

impl OpticalBakeRequest {
    /// Construct an optical bake request directly from `AdjustParams` fields.
    pub fn from_adjust_params(
        params: &crate::AdjustParams,
        lens_override: Option<String>,
    ) -> Self {
        Self {
            mode: params.lens_profile_mode.round().clamp(0.0, 4.0) as u8,
            distortion_amount: params.lens_distortion_amount.clamp(0.0, 200.0),
            tca_amount: params.lens_tca_amount.clamp(0.0, 200.0),
            vignette_amount: params.lens_vignette_amount.clamp(0.0, 200.0),
            auto_crop: params.lens_auto_crop > 0.5,
            lens_override,
        }
    }
}

/// Complete output of optical LUT baking: GPU/CPU LUT + UI/telemetry summary.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedOpticalProfile {
    pub lut: OpticalCorrectionLut,
    pub summary: OpticalProfileSummary,
}

impl ResolvedOpticalProfile {
    pub fn identity(decoded_size: [u32; 2], meta: Option<&RawOpticalMeta>) -> Self {
        let [w, h] = [decoded_size[0].max(1), decoded_size[1].max(1)];
        let (camera_label, lens_label) = meta
            .map(|m| {
                (
                    format!("{} {}", m.camera_make, m.camera_model).trim().to_string(),
                    m.lens_model.trim().to_string(),
                )
            })
            .unwrap_or_default();
        Self {
            lut: OpticalCorrectionLut::identity(w, h),
            summary: OpticalProfileSummary {
                source: OpticalProfileSource::None,
                profile_name: String::new(),
                has_distortion: false,
                has_tca: false,
                has_vignette: false,
                auto_crop_scale: 1.0,
                camera_label,
                lens_label,
            },
        }
    }
}

/// Internal provider-normalized nominal (100% strength) radial curves prior to strength blending.
struct NominalProviderCurves {
    source: OpticalProfileSource,
    profile_name: String,
    camera_label: String,
    lens_label: String,
    optical_center_px: [f64; 2],
    inv_r_dist_px: f64,
    r_max_dist: f64,
    inv_r_vig_px: f64,
    r_max_vig: f64,
    has_distortion: bool,
    has_tca: bool,
    has_vignette: bool,
    distortion_scale: [f64; OPTICAL_LUT_TAPS],
    tca_r_scale: [f64; OPTICAL_LUT_TAPS],
    tca_b_scale: [f64; OPTICAL_LUT_TAPS],
    vignette_gain: [f64; OPTICAL_LUT_TAPS],
}

fn max_corner_distance_px(decoded_size: [u32; 2], center_px: [f64; 2]) -> f64 {
    let w = decoded_size[0].max(1) as f64;
    let h = decoded_size[1].max(1) as f64;
    [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)]
        .into_iter()
        .map(|(x, y)| (x - center_px[0]).hypot(y - center_px[1]))
        .fold(1.0_f64, f64::max)
}

fn sample_sony_provider(
    meta: &RawOpticalMeta,
    sony: &SonyEmbeddedCorrection,
    decoded_size: [u32; 2],
) -> Option<NominalProviderCurves> {
    if !sony.has_any() {
        return None;
    }
    let [full_w, full_h] = meta.sensor_crop.effective_full_size(decoded_size);
    let center_px = meta.sensor_crop.optical_center_px(decoded_size);
    let half_diag_full = (full_w.hypot(full_h) * 0.5).max(1.0);
    let inv_r = 1.0 / half_diag_full;
    let r_max = ((max_corner_distance_px(decoded_size, center_px) * 1.02) * inv_r).max(1e-3);

    let has_distortion = sony.has_distortion();
    let has_tca = sony.has_tca();
    let has_vignette = sony.has_vignette();

    let mut distortion_scale = [1.0_f64; OPTICAL_LUT_TAPS];
    let mut tca_r_scale = [1.0_f64; OPTICAL_LUT_TAPS];
    let mut tca_b_scale = [1.0_f64; OPTICAL_LUT_TAPS];
    let mut vignette_gain = [1.0_f64; OPTICAL_LUT_TAPS];

    let denom = (OPTICAL_LUT_TAPS - 1) as f64;
    for i in 0..OPTICAL_LUT_TAPS {
        let r = (i as f64 / denom) * r_max;
        if has_distortion {
            distortion_scale[i] = eval_sony_distortion_scale(&sony.dist_knots, r, 1.0);
        }
        if has_tca {
            tca_r_scale[i] = eval_sony_tca_scale(&sony.ca_r_knots, r, 1.0);
            tca_b_scale[i] = eval_sony_tca_scale(&sony.ca_b_knots, r, 1.0);
        }
        if has_vignette {
            vignette_gain[i] = eval_sony_vignette_gain(&sony.vig_knots, r, 1.0);
        }
    }

    let camera_label = format!("{} {}", meta.camera_make, meta.camera_model)
        .trim()
        .to_string();
    let lens_label = meta.lens_model.trim().to_string();
    let profile_name = if lens_label.is_empty() {
        "Sony Embedded RAW".to_string()
    } else {
        format!("{lens_label} (Embedded)")
    };

    Some(NominalProviderCurves {
        source: OpticalProfileSource::EmbeddedSony,
        profile_name,
        camera_label,
        lens_label,
        optical_center_px: center_px,
        inv_r_dist_px: inv_r,
        r_max_dist: r_max,
        inv_r_vig_px: inv_r,
        r_max_vig: r_max,
        has_distortion,
        has_tca,
        has_vignette,
        distortion_scale,
        tca_r_scale,
        tca_b_scale,
        vignette_gain,
    })
}

fn dng_norm_radius_px(full_w: f64, full_h: f64, center_norm: [f64; 2]) -> ([f64; 2], f64) {
    let cx = center_norm[0] * full_w;
    let cy = center_norm[1] * full_h;
    let mx = cx.abs().max((full_w - cx).abs());
    let my = cy.abs().max((full_h - cy).abs());
    ([cx, cy], mx.hypot(my).max(1.0))
}

fn sample_dng_provider(
    meta: &RawOpticalMeta,
    dng: &DngEmbeddedCorrection,
    decoded_size: [u32; 2],
) -> Option<NominalProviderCurves> {
    if !dng.has_any() {
        return None;
    }
    let [full_w, full_h] = meta.sensor_crop.effective_full_size(decoded_size);
    let [crop_ox, crop_oy] = meta.sensor_crop.effective_crop_origin();

    let primary_center_norm = dng
        .warp
        .as_ref()
        .map(|w| w.center)
        .or_else(|| dng.vignette.as_ref().map(|v| v.center))
        .unwrap_or([0.5, 0.5]);
    let ([cx_full, cy_full], m_dist) = dng_norm_radius_px(full_w, full_h, primary_center_norm);
    let center_px = [cx_full - crop_ox, cy_full - crop_oy];

    let vig_center_norm = dng
        .vignette
        .as_ref()
        .map(|v| v.center)
        .unwrap_or(primary_center_norm);
    let (_, m_vig) = dng_norm_radius_px(full_w, full_h, vig_center_norm);

    let inv_r_dist = 1.0 / m_dist;
    let inv_r_vig = 1.0 / m_vig;
    let max_corner = max_corner_distance_px(decoded_size, center_px) * 1.02;
    let r_max_dist = (max_corner * inv_r_dist).max(1e-3);
    let r_max_vig = (max_corner * inv_r_vig).max(1e-3);

    let has_distortion = dng.has_distortion();
    let has_tca = dng.has_tca();
    let has_vignette = dng.has_vignette();

    let mut distortion_scale = [1.0_f64; OPTICAL_LUT_TAPS];
    let mut tca_r_scale = [1.0_f64; OPTICAL_LUT_TAPS];
    let mut tca_b_scale = [1.0_f64; OPTICAL_LUT_TAPS];
    let mut vignette_gain = [1.0_f64; OPTICAL_LUT_TAPS];

    let denom = (OPTICAL_LUT_TAPS - 1) as f64;
    for i in 0..OPTICAL_LUT_TAPS {
        let frac = i as f64 / denom;
        if let Some(warp) = &dng.warp {
            let r_d = frac * r_max_dist;
            let (ds, tr, tb) = eval_dng_warp(warp, r_d);
            if has_distortion {
                distortion_scale[i] = ds;
            }
            if has_tca {
                tca_r_scale[i] = tr;
                tca_b_scale[i] = tb;
            }
        }
        if let Some(vig) = &dng.vignette {
            if has_vignette {
                let r_v = frac * r_max_vig;
                vignette_gain[i] = eval_dng_vignette_gain(vig, r_v);
            }
        }
    }

    let camera_label = format!("{} {}", meta.camera_make, meta.camera_model)
        .trim()
        .to_string();
    let lens_label = meta.lens_model.trim().to_string();
    let profile_name = if lens_label.is_empty() {
        "DNG Embedded Opcode".to_string()
    } else {
        format!("{lens_label} (DNG Opcode)")
    };

    Some(NominalProviderCurves {
        source: OpticalProfileSource::EmbeddedDng,
        profile_name,
        camera_label,
        lens_label,
        optical_center_px: center_px,
        inv_r_dist_px: inv_r_dist,
        r_max_dist,
        inv_r_vig_px: inv_r_vig,
        r_max_vig,
        has_distortion,
        has_tca,
        has_vignette,
        distortion_scale,
        tca_r_scale,
        tca_b_scale,
        vignette_gain,
    })
}

fn sample_lensfun_provider(
    meta: &RawOpticalMeta,
    decoded_size: [u32; 2],
    override_name: Option<&str>,
) -> Option<NominalProviderCurves> {
    let sampled = sample_lensfun_profile(meta, decoded_size, override_name)?;
    Some(NominalProviderCurves {
        source: OpticalProfileSource::Lensfun,
        profile_name: sampled.profile_name,
        camera_label: sampled.camera_label,
        lens_label: sampled.lens_label,
        optical_center_px: sampled.optical_center_px,
        inv_r_dist_px: sampled.inv_r_px,
        r_max_dist: sampled.r_max,
        inv_r_vig_px: sampled.inv_r_px,
        r_max_vig: sampled.r_max,
        has_distortion: sampled.has_distortion,
        has_tca: sampled.has_tca,
        has_vignette: sampled.has_vignette,
        distortion_scale: sampled.distortion_scale,
        tca_r_scale: sampled.tca_r_scale,
        tca_b_scale: sampled.tca_b_scale,
        vignette_gain: sampled.vignette_gain,
    })
}

fn try_embedded_providers(
    meta: &RawOpticalMeta,
    decoded_size: [u32; 2],
) -> Option<NominalProviderCurves> {
    if let Some(sony) = meta.sony_embedded.as_ref() {
        if let Some(curves) = sample_sony_provider(meta, sony, decoded_size) {
            return Some(curves);
        }
    }
    if let Some(dng) = meta.dng_embedded.as_ref() {
        if let Some(curves) = sample_dng_provider(meta, dng, decoded_size) {
            return Some(curves);
        }
    }
    None
}

fn select_provider(
    meta: &RawOpticalMeta,
    decoded_size: [u32; 2],
    req: &OpticalBakeRequest,
) -> Option<NominalProviderCurves> {
    let override_name = req
        .lens_override
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    match req.mode {
        0 => None,
        // Auto: skip raster unless user explicitly specifies a lens override (avoid double-correcting camera JPEGs).
        1 => {
            if !meta.is_raw && override_name.is_none() {
                return None;
            }
            if override_name.is_some() {
                sample_lensfun_provider(meta, decoded_size, override_name)
            } else {
                try_embedded_providers(meta, decoded_size)
                    .or_else(|| sample_lensfun_provider(meta, decoded_size, None))
            }
        }
        // Forced Embedded only.
        2 => try_embedded_providers(meta, decoded_size),
        // Forced Lensfun (allowed for both RAW and raster).
        3 => sample_lensfun_provider(meta, decoded_size, override_name),
        // Phase 3 Custom LCP (not yet implemented -> graceful None).
        _ => None,
    }
}

fn enforce_radial_monotonicity(distortion: &mut [f32; OPTICAL_LUT_TAPS], r_max_dist: f32) {
    let r_max = r_max_dist as f64;
    let denom = (OPTICAL_LUT_TAPS - 1) as f64;
    let dr = r_max / denom;

    distortion[0] = if distortion[0].is_finite() {
        distortion[0].clamp(0.05, 4.0)
    } else {
        1.0
    };

    let mut prev_mapped = 0.0_f64;
    for i in 1..OPTICAL_LUT_TAPS {
        let r = (i as f64 / denom) * r_max;
        let mut d = if distortion[i].is_finite() {
            (distortion[i] as f64).clamp(0.05, 4.0)
        } else {
            1.0
        };
        let min_step = (dr * 0.05).max(1e-5);
        let min_mapped = prev_mapped + min_step;
        if r * d < min_mapped {
            d = (min_mapped / r).clamp(0.05, 4.0);
        }
        let mut d_f32 = d as f32;
        // Guard against f32 rounding dipping below `prev_mapped + 1e-7`.
        while r * (d_f32 as f64) <= prev_mapped + 1e-7 && d_f32 < 4.0 {
            d_f32 = f32::from_bits(d_f32.to_bits() + 1);
        }
        distortion[i] = d_f32;
        prev_mapped = r * (d_f32 as f64);
    }
}

/// Resolve and bake a 256-tap `OpticalCorrectionLut` for GPU (`@binding(7)`) & CPU inverse backmap.
pub fn bake_optical_lut(
    meta: Option<&RawOpticalMeta>,
    decoded_size: [u32; 2],
    req: &OpticalBakeRequest,
) -> ResolvedOpticalProfile {
    bake_optical_lut_with_source(meta, decoded_size, req, None, true)
}

/// Resolve and bake a 256-tap `OpticalCorrectionLut`, optionally running automatic radial
/// chromatic aberration (`auto_ca`) on `source_f16` when no embedded or Lensfun TCA exists.
pub fn bake_optical_lut_with_source(
    meta: Option<&RawOpticalMeta>,
    decoded_size: [u32; 2],
    req: &OpticalBakeRequest,
    source_f16: Option<&[u8]>,
    is_linear: bool,
) -> ResolvedOpticalProfile {
    let [dec_w, dec_h] = [decoded_size[0].max(1), decoded_size[1].max(1)];
    if req.mode == 0 {
        return ResolvedOpticalProfile::identity([dec_w, dec_h], meta);
    }
    // Metadata-free raster files can still use an explicitly selected
    // Lensfun profile. The provider checks which corrections are supported.
    let raster = RawOpticalMeta::default();
    let meta = match meta {
        Some(meta) => meta,
        None if matches!(req.mode, 1 | 3)
            && req.lens_override.as_deref().is_some_and(|s| !s.trim().is_empty()) => &raster,
        None => return ResolvedOpticalProfile::identity([dec_w, dec_h], None),
    };
    let mut curves = select_provider(meta, [dec_w, dec_h], req);
    // Automatic unprofiled lateral CA fallback when enabled (`mode == 1`) and TCA missing.
    if req.mode == 1 && meta.is_raw && req.tca_amount > 1e-3 {
        let needs_tca = curves.as_ref().is_none_or(|c| !c.has_tca);
        if needs_tca {
            if let Some(pixels) = source_f16 {
                let [full_w, full_h] = meta.sensor_crop.effective_full_size([dec_w, dec_h]);
                let center_px = meta.sensor_crop.optical_center_px([dec_w, dec_h]);
                let inv_r = 1.0 / (full_w.hypot(full_h) * 0.5).max(1.0);
                let r_max = ((max_corner_distance_px([dec_w, dec_h], center_px) * 1.02) * inv_r).max(1e-3);
                if let Some(est) = crate::optical::auto_ca::estimate_auto_tca_curves(
                    pixels, dec_w, dec_h, is_linear, center_px, inv_r, r_max,
                ) {
                    if let Some(ref mut existing) = curves {
                        existing.has_tca = true;
                        existing.tca_r_scale = est.tca_r_scale;
                        existing.tca_b_scale = est.tca_b_scale;
                    } else {
                        curves = Some(NominalProviderCurves {
                            source: OpticalProfileSource::None,
                            profile_name: "Auto Lateral CA".to_string(),
                            camera_label: format!("{} {}", meta.camera_make, meta.camera_model).trim().to_string(),
                            lens_label: meta.lens_model.trim().to_string(),
                            optical_center_px: center_px,
                            inv_r_dist_px: inv_r,
                            r_max_dist: r_max,
                            inv_r_vig_px: inv_r,
                            r_max_vig: r_max,
                            has_distortion: false,
                            has_tca: true,
                            has_vignette: false,
                            distortion_scale: [1.0; OPTICAL_LUT_TAPS],
                            tca_r_scale: est.tca_r_scale,
                            tca_b_scale: est.tca_b_scale,
                            vignette_gain: [1.0; OPTICAL_LUT_TAPS],
                        });
                    }
                }
            }
        }
    }
    let Some(curves) = curves else {
        return ResolvedOpticalProfile::identity([dec_w, dec_h], Some(meta));
    };

    let dist_k = if req.distortion_amount.is_finite() {
        (req.distortion_amount / 100.0).clamp(0.0, 2.0) as f64
    } else {
        1.0
    };
    let tca_k = if req.tca_amount.is_finite() {
        (req.tca_amount / 100.0).clamp(0.0, 2.0) as f64
    } else {
        1.0
    };
    let vig_k = if req.vignette_amount.is_finite() {
        (req.vignette_amount / 100.0).clamp(0.0, 2.0) as f64
    } else {
        1.0
    };

    let mut distortion_scale = [1.0_f32; OPTICAL_LUT_TAPS];
    let mut tca_r_scale = [1.0_f32; OPTICAL_LUT_TAPS];
    let mut tca_b_scale = [1.0_f32; OPTICAL_LUT_TAPS];
    let mut vignette_gain = [1.0_f32; OPTICAL_LUT_TAPS];

    let mut dist_active = false;
    let mut tca_active = false;
    let mut vig_active = false;

    for i in 0..OPTICAL_LUT_TAPS {
        if curves.has_distortion && dist_k > 1e-6 {
            let s = curves.distortion_scale[i];
            let blended = if s.is_finite() {
                (1.0 + (s - 1.0) * dist_k).clamp(0.05, 4.0)
            } else {
                1.0
            };
            distortion_scale[i] = blended as f32;
            if (blended - 1.0).abs() > 1e-6 {
                dist_active = true;
            }
        }

        if curves.has_tca && tca_k > 1e-6 {
            let sr = curves.tca_r_scale[i];
            let sb = curves.tca_b_scale[i];
            let br = if sr.is_finite() {
                (1.0 + (sr - 1.0) * tca_k).clamp(0.5, 2.0)
            } else {
                1.0
            };
            let bb = if sb.is_finite() {
                (1.0 + (sb - 1.0) * tca_k).clamp(0.5, 2.0)
            } else {
                1.0
            };
            tca_r_scale[i] = br as f32;
            tca_b_scale[i] = bb as f32;
            if (br - 1.0).abs() > 1e-6 || (bb - 1.0).abs() > 1e-6 {
                tca_active = true;
            }
        }

        if curves.has_vignette && vig_k > 1e-6 {
            let g = curves.vignette_gain[i];
            let blended = if g.is_finite() && g > 0.0 {
                g.powf(vig_k).clamp(
                    OpticalCorrectionLut::MIN_VIGNETTE_GAIN as f64,
                    OpticalCorrectionLut::MAX_VIGNETTE_GAIN as f64,
                )
            } else {
                1.0
            };
            vignette_gain[i] = blended as f32;
            if (blended - 1.0).abs() > 1e-6 {
                vig_active = true;
            }
        }
    }

    let r_max_dist = (curves.r_max_dist as f32).max(1e-3);
    let r_max_vig = (curves.r_max_vig as f32).max(1e-3);
    if dist_active {
        enforce_radial_monotonicity(&mut distortion_scale, r_max_dist);
    }

    let mut flags = 0u32;
    if dist_active {
        flags |= OpticalCorrectionLut::FLAG_DISTORTION;
    }
    if tca_active {
        flags |= OpticalCorrectionLut::FLAG_TCA;
    }
    if vig_active {
        flags |= OpticalCorrectionLut::FLAG_VIGNETTE;
    }

    let mut lut = OpticalCorrectionLut {
        flags,
        auto_crop_scale: 1.0,
        optical_center_px: [
            curves.optical_center_px[0] as f32,
            curves.optical_center_px[1] as f32,
        ],
        inv_r_dist_px: (curves.inv_r_dist_px as f32).max(1e-9),
        r_max_dist,
        inv_r_vig_px: (curves.inv_r_vig_px as f32).max(1e-9),
        r_max_vig,
        tangential: [0.0, 0.0],
        _pad: [0.0, 0.0],
        distortion_scale,
        tca_r_scale,
        tca_b_scale,
        vignette_gain,
    };

    if req.auto_crop && lut.has_distortion() {
        lut.auto_crop_scale = solve_auto_crop_scale([dec_w as f32, dec_h as f32], &lut);
    }

    if lut.validate().is_err() {
        return ResolvedOpticalProfile::identity([dec_w, dec_h], Some(meta));
    }

    ResolvedOpticalProfile {
        summary: OpticalProfileSummary {
            source: curves.source,
            profile_name: curves.profile_name,
            has_distortion: curves.has_distortion,
            has_tca: curves.has_tca,
            has_vignette: curves.has_vignette,
            auto_crop_scale: lut.auto_crop_scale,
            camera_label: curves.camera_label,
            lens_label: curves.lens_label,
        },
        lut,
    }
}
