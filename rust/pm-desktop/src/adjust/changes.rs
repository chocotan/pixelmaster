//! The inspector's edit indicators, temporary bypass and section resets use the
//! same photo-specific defaults. The preset and batch dialogs have their own groups.
use super::{creative_look, curve, film, AdjustParams, PhotoEntry};
use std::sync::LazyLock;

// A full recipe includes large local adjustment banks. Build it once per source kind,
// not once per frame, and never retain the currently selected photo.
pub(super) fn defaults(is_raw: bool) -> &'static AdjustParams {
    static RAW: LazyLock<AdjustParams> = LazyLock::new(|| pm_engine::project::edit_baseline(true));
    static RASTER: LazyLock<AdjustParams> =
        LazyLock::new(|| pm_engine::project::edit_baseline(false));
    if is_raw {
        &RAW
    } else {
        &RASTER
    }
}

const BADGE_EPSILON: f32 = 1e-3;

fn changed(value: f32, baseline: f32) -> usize {
    usize::from((value - baseline).abs() > BADGE_EPSILON)
}

// The display tolerance is only for badges. An explicit reset still restores
// even sub-threshold differences and reports whether it should create history.
macro_rules! sections {
    ($($name:ident: [$($scalar:ident),+ $(,)?] $(exact [$($flag:ident),+])?;)+) => {
        #[derive(Clone, Copy)]
        pub(super) enum Section { $($name),+ }

        impl Section {
            fn count(self, p: &AdjustParams, base: &AdjustParams) -> usize {
                match self {
                    $(Self::$name => 0 $(+ changed(p.$scalar, base.$scalar))+
                        $($(+ usize::from(p.$flag != base.$flag))+)?,)+
                }
            }

            pub(super) fn reset(self, p: &mut AdjustParams, base: &AdjustParams) -> bool {
                match self {
                    $(Self::$name => {
                        let mut modified = false;
                        $(if p.$scalar != base.$scalar {
                            p.$scalar = base.$scalar;
                            modified = true;
                        })+
                        $($(if p.$flag != base.$flag {
                            p.$flag = base.$flag;
                            modified = true;
                        })+)?
                        modified
                    },)+
                }
            }
        }
    };
}

sections! {
    Color: [kelvin, temperature, tint, vibrance, saturation] exact [wb_model_version];
    Tone: [
        exposure, contrast, brightness, highlights, shadows, whites, blacks, clarity, dehaze,
        hdr_max_ev, sdr_brightness, sdr_contrast, sdr_highlights, sdr_shadows, sdr_whites,
        sdr_clarity,
    ] exact [tone_mapping_mode, hdr_enabled];
    Detail: [
        sharpen, sharpen_radius, sharpen_detail, sharpen_masking, texture, color_noise,
        noise_reduction, ai_denoise_amount, color_noise_detail, color_noise_smoothness,
        noise_reduction_detail, noise_reduction_contrast,
    ];
    Grain: [grain_amount, grain_size, grain_roughness] exact [grain_version];
    Vignette: [
        vignette_style, vignette, vignette_roundness, vignette_feather, vignette_mid,
        vignette_highlights,
    ];
    Atmosphere: [fade, soft_glow, color_dispersion, radial_blur];
    LensBlur: [lens_blur_amount, lens_blur_focus, lens_blur_range, lens_blur_catseye];
    Calibration: [calib_rh, calib_rs, calib_gh, calib_gs, calib_bh, calib_bs] exact [calibration_version];
}

impl Section {
    pub(super) fn reset_effects(p: &mut AdjustParams, base: &AdjustParams) -> bool {
        let mut modified = Self::Vignette.reset(p, base);
        modified |= Self::Grain.reset(p, base);
        modified |= Self::Atmosphere.reset(p, base);
        modified
    }
}

#[derive(Default, PartialEq, Eq)]
pub(super) struct Counts {
    pub color: usize,
    pub tone: usize,
    pub curves: usize,
    pub profile: usize,
    pub creative_look: usize,
    pub film: usize,
    pub color_match: usize,
    pub hsl: usize,
    pub points: usize,
    pub grading: usize,
    pub detail: usize,
    pub optics: usize,
    pub grain: usize,
    pub vignette: usize,
    pub atmosphere: usize,
    pub lens_blur: usize,
    pub calibration: usize,
}

impl Counts {
    pub(super) fn measure(photo: &PhotoEntry, is_raw: bool) -> Self {
        let p = &photo.params;
        let base = defaults(is_raw);
        let count = |section: Section| section.count(p, base);
        // Compound controls have their own units: one curve per channel,
        // one grading change per wheel, and one profile even if both IDs are set.
        Self {
            color: count(Section::Color),
            tone: count(Section::Tone),
            curves: photo
                .curves
                .iter()
                .filter(|pts| pts.as_slice() != curve::IDENTITY)
                .count()
                + usize::from(p.apply_curve <= 0.5)
                + p.parametric_regions
                    .iter()
                    .map(|&v| changed(v, 0.))
                    .sum::<usize>()
                + usize::from(p.parametric_splits != base.parametric_splits),
            profile: usize::from(
                p.profile_id != base.profile_id || (is_raw && photo.dcp_profile_path().is_some()),
            ) + changed(p.profile_amount, base.profile_amount),
            creative_look: creative_look::modified_count(p),
            film: film::film_modified_count(photo),
            color_match: film::color_match_modified_count(p),
            hsl: p
                .hsl
                .iter()
                .flatten()
                .map(|&v| changed(v, 0.))
                .sum::<usize>()
                + usize::from(p.bw_enabled > 0.5)
                + p.bw_mix.iter().map(|&v| changed(v, 0.)).sum::<usize>(),
            points: p.point_samples().len(),
            grading: p
                .color_grading
                .iter()
                .filter(|band| band.iter().any(|&v| v.abs() > BADGE_EPSILON))
                .count()
                + changed(p.grading_blending, base.grading_blending)
                + changed(p.grading_balance, base.grading_balance),
            detail: count(Section::Detail),
            optics: usize::from(photo.lens_profile_override().is_some())
                + changed(p.lens_profile_mode, base.lens_profile_mode)
                + changed(p.lens_distortion_amount, base.lens_distortion_amount)
                + changed(p.lens_tca_amount, base.lens_tca_amount)
                + changed(p.lens_vignette_amount, base.lens_vignette_amount)
                + changed(p.lens_auto_crop, base.lens_auto_crop)
                + changed(p.defringe_amount, base.defringe_amount)
                + changed(p.chromatic_aberration, base.chromatic_aberration),
            grain: count(Section::Grain),
            vignette: count(Section::Vignette),
            atmosphere: count(Section::Atmosphere),
            lens_blur: count(Section::LensBlur),
            calibration: count(Section::Calibration),
        }
    }
}
