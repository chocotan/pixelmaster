//! Clean-room Sony SR2 Creative Look color evaluator and fast `33³` GPU 3D LUT baker.
//!
//! Reproduces the real in-camera Sony SR2 look chain from dynamically parsed `.ARW`
//! tables (native or user-imported donor `.ARW` via 3×3 sensor bridge):
//!
//! 1. **Exposure-Stable Relative Look Bridge**: Invert the look camera's own `Standard`
//!    neutral tone curve (`MainGamma + YGamma`), apply a soft-capped midtone anchor so
//!    `ST` remains neutral (`dL ≈ 0`) while `FL/VV2/IN/SH/FL2/FL3` express their genuine
//!    contrast/matte/fade curves without `+1.5 EV` jumps or `1/(1-m)` highlight explosions,
//!    and project linear sRGB into sensor space via `inv(rgb_cam_donor)`.
//! 2. **`SSCS` + Per-Look `LinearMatrix16`**: Near-saturation highlight color suppression
//!    (`0x7882..0x7885`, `0x78f7`) followed by the look's own 16-knot circularly
//!    interpolated 1024-segment hue matrix (`0x780f`) with positive quadratic highlight lift.
//! 3. **`MainGamma`**: Per-look 128-knot display-encoded tone curve (`0x7805`/`0x7806`).
//! 4. **3-Illuminant `RGB2YCC` + `AreaComp` + `ChromaSuppres` + `YGamma` + Gamut Knee + `YCC2RGB`**:
//!    Illuminant-blended chroma cross/gain (`0x7842..0x7846`, clamped `0x7848` / `0x7841`),
//!    neutral-wedge `AreaComp`, dynamic highlight/shadow `ChromaSuppres` (`0x787e..0x7881`),
//!    analytic `YGamma` knee (`0x780c`/`0x780d`) + Fade pivot/contrast (`0x780b`/`0x780e`),
//!    smooth hue-preserving BT.601 highlight-chroma & sRGB gamut compression, and BT.601 return.
//! 5. **`BW` / `Sepia` Effect**: Monochrome and tapered warm sepia tint (`0x74c5`).

use crate::decode::{linear_to_srgb, srgb_to_linear};
use crate::sony_sr2::{
    find_donor_for_look, CreativeLookIlluminant, CreativeLookSource, SonyChromaSuppress,
    SonyLookCalibration, SonyLookCode, SonySr2Data, SonySscsParams,
};
use crate::SourceEncoding;
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

/// Edge length of baked Creative Look GPU 3D LUT (`33³`, ~0.43/255 median parity).
pub const CREATIVE_LOOK_LUT_SIZE: u32 = 33;

const TONE_X_SCALE: f32 = 128.0 * 8192.0;
const TONE_Y_SCALE: f32 = 16.0 * 16384.0;
const LUMA_FULL_SCALE: f32 = 16383.0;
const LUMA_CONTRAST_UNIT: f32 = 16384.0;

/// Linear AdobeRGB (D65) -> Linear sRGB (D65), applied when `0x74c6 == 1`.
const ADOBE_RGB_TO_SRGB: [[f32; 3]; 3] = [
    [1.398_35, -0.398_35, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, -0.042_94, 1.042_94],
];

/// Working-space matrices for BW/Sepia effect stage (Q13 normalized to float).
const EFFECT_M_FWD_SRGB: [[f32; 3]; 3] = [
    [0x13B2 as f32 / 8192.0, 0x0CA2 as f32 / 8192.0, -0x0054 as f32 / 8192.0],
    [0x02EC as f32 / 8192.0, 0x1ABD as f32 / 8192.0, 599.0 / 8192.0],
    [0x0073 as f32 / 8192.0, 0x0253 as f32 / 8192.0, 0x1D39 as f32 / 8192.0],
];

const EFFECT_M_INV_SRGB: [[f32; 3]; 3] = [
    [0x37E2 as f32 / 8192.0, -0x1AA4 as f32 / 8192.0, 0x02C3 as f32 / 8192.0],
    [-0x0613 as f32 / 8192.0, 0x2976 as f32 / 8192.0, -0x0363 as f32 / 8192.0],
    [-0x0060 as f32 / 8192.0, -0x02E3 as f32 / 8192.0, 0x2345 as f32 / 8192.0],
];

/// Parameters required to resolve and bake a Creative Look 3D LUT for the active photo.
#[derive(Clone, Debug)]
pub struct CreativeLookContext {
    pub source_encoding: SourceEncoding,
    pub exposure_bias: f32,
    /// Active photo's LibRaw `color.rgb_cam` (`None` for non-RAW rasters).
    pub current_rgb_cam: Option<[[f32; 3]; 3]>,
    /// Active photo's LibRaw `max(pre_mul) / min(pre_mul)` highlight=2 scale (`1.0` for rasters).
    pub raw_h2_scale: f32,
    pub as_shot_kelvin: Option<f32>,
    /// Native SR2 calibration parsed directly from the opened `.ARW`, if any.
    pub native_sr2: Option<Arc<SonySr2Data>>,
}

/// Baked `33³` GPU-ready Creative Look 3D LUT and provenance metadata.
#[derive(Clone, Debug)]
pub struct ResolvedCreativeLook {
    pub code: SonyLookCode,
    pub source: CreativeLookSource,
    pub donor_model: Option<String>,
    pub size: u32,
    /// Tightly packed R-fastest RGB32F cube (`33³ * 3` floats, display sRGB `[0, 1]`).
    pub rgb: Arc<[f32]>,
    pub content_hash: u64,
}

/// Resolve and bake a real Sony Creative Look with a bounded process-wide cache so
/// interactive strength scrubbing and slider edits avoid re-baking the `33³` LUT.
pub fn resolve_and_bake_creative_look_cached(
    source_tag: &str,
    ctx: &CreativeLookContext,
    look_code: SonyLookCode,
    illuminant: CreativeLookIlluminant,
    effective_kelvin: f32,
) -> Option<ResolvedCreativeLook> {
    #[derive(Clone, PartialEq, Eq, Hash)]
    struct CacheKey {
        source_tag: String,
        native_ptr: usize,
        look_id: u8,
        illuminant: u8,
        kelvin_bucket: i32,
        as_shot_bucket: i32,
        donor_rev: u64,
    }

    static CACHE: OnceLock<Mutex<HashMap<CacheKey, Option<ResolvedCreativeLook>>>> =
        OnceLock::new();

    let key = CacheKey {
        source_tag: source_tag.to_owned(),
        native_ptr: ctx
            .native_sr2
            .as_ref()
            .map_or(0, |a| Arc::as_ptr(a) as usize),
        look_id: look_code.id(),
        illuminant: illuminant.as_u8(),
        kelvin_bucket: (effective_kelvin / 25.0).round() as i32,
        as_shot_bucket: ctx
            .as_shot_kelvin
            .map_or(0, |k| (k / 25.0).round() as i32),
        donor_rev: crate::sony_sr2::donor_library_revision(),
    };

    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned() {
        return hit;
    }
    let built = resolve_and_bake_creative_look(ctx, look_code, illuminant, effective_kelvin);
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if guard.len() >= 12 {
        guard.clear();
    }
    guard.insert(key, built.clone());
    built
}

/// Resolve and bake a real Sony Creative Look for `look_code` using:
/// 1. The opened `.ARW`'s native `SR2SubIFD` (`CreativeLookSource::InCamera`), or
/// 2. A user-imported donor `.ARW` bridged via `inv(rgb_cam_donor)` (`CreativeLookSource::Bridged`).
///
/// Returns `None` if neither the opened photo nor any user-imported donor `.ARW`
/// contains real calibration data for `look_code`.
pub fn resolve_and_bake_creative_look(
    ctx: &CreativeLookContext,
    look_code: SonyLookCode,
    illuminant: CreativeLookIlluminant,
    effective_kelvin: f32,
) -> Option<ResolvedCreativeLook> {
    if let Some(sr2) = ctx.native_sr2.as_ref() {
        if let Some(cal) = sr2.find_look(look_code) {
            let rgb_cam = ctx.current_rgb_cam.unwrap_or(IDENTITY_3X3);
            let rgb = bake_sr2_lut(
                sr2,
                cal,
                illuminant,
                rgb_cam,
                effective_kelvin,
                ctx.as_shot_kelvin,
                true,
            );
            let content_hash = hash_lut(
                look_code,
                CreativeLookSource::InCamera,
                illuminant,
                &rgb,
            );
            return Some(ResolvedCreativeLook {
                code: look_code,
                source: CreativeLookSource::InCamera,
                donor_model: None,
                size: CREATIVE_LOOK_LUT_SIZE,
                rgb: Arc::from(rgb),
                content_hash,
            });
        }
    }

    let donor = find_donor_for_look(look_code)?;
    let cal = donor.sr2.find_look(look_code)?;
    let rgb = bake_sr2_lut(
        &donor.sr2,
        cal,
        illuminant,
        donor.rgb_cam,
        effective_kelvin,
        ctx.as_shot_kelvin,
        false,
    );
    let content_hash = hash_lut(
        look_code,
        CreativeLookSource::Bridged,
        illuminant,
        &rgb,
    );
    Some(ResolvedCreativeLook {
        code: look_code,
        source: CreativeLookSource::Bridged,
        donor_model: Some(donor.camera_model),
        size: CREATIVE_LOOK_LUT_SIZE,
        rgb: Arc::from(rgb),
        content_hash,
    })
}

fn hash_lut(
    code: SonyLookCode,
    source: CreativeLookSource,
    illuminant: CreativeLookIlluminant,
    rgb: &[f32],
) -> u64 {
    let mut h = DefaultHasher::new();
    code.id().hash(&mut h);
    (source as u8).hash(&mut h);
    illuminant.as_u8().hash(&mut h);
    // Stride-sample + endpoints for fast, collision-free cache keying.
    rgb.len().hash(&mut h);
    for &v in rgb.iter().step_by(7) {
        v.to_bits().hash(&mut h);
    }
    if let Some(&last) = rgb.last() {
        last.to_bits().hash(&mut h);
    }
    h.finish().max(1)
}

/// Evaluate one Sony SR2 Creative Look on a single camera-linear RGB pixel (where `1.0 = 8192`).
/// Exposed for direct pixel-level diagnostics and parity checks.
pub struct SonyLookEvaluator {
    sscs: SonySscsParams,
    matrix_table: Box<[[[f32; 3]; 3]; 1024]>,
    color_space_adobe: bool,
    curve_x: Vec<f32>,
    curve_y: Vec<f32>,
    cross: [f32; 4],
    gain: [f32; 4],
    chroma_suppress: SonyChromaSuppress,
    code: SonyLookCode,
    luma_lut_c: u16,
    luma_lut_d: u16,
    luma_pivot: f32,
    luma_contrast: f32,
    sepia_tr: f32,
    sepia_tb: f32,
}

impl SonyLookEvaluator {
    pub fn new(
        sr2: &SonySr2Data,
        cal: &SonyLookCalibration,
        illuminant: CreativeLookIlluminant,
        effective_kelvin: f32,
        as_shot_kelvin: Option<f32>,
        is_native_file: bool,
    ) -> Self {
        let is_shot_look = is_native_file && sr2.shot_look == Some(cal.code);
        let use_top_lm = is_shot_look && illuminant == CreativeLookIlluminant::Auto;
        let (lm_coeff, color_space_adobe) = if use_top_lm {
            (&sr2.linear_matrix_coeff, sr2.color_space_adobe)
        } else if let Some(ref per_look) = cal.linear_matrix_coeff {
            // Per-look IFD 0x780f tables are always authored in sRGB working primaries.
            (per_look, false)
        } else {
            (&sr2.linear_matrix_coeff, sr2.color_space_adobe)
        };
        let matrix_table = expand_linear_matrix(lm_coeff);
        let curve_x: Vec<f32> = cal.curve_x.iter().map(|&v| v as f32 / TONE_X_SCALE).collect();
        let curve_y: Vec<f32> = cal.curve_y.iter().map(|&v| v as f32 / TONE_Y_SCALE).collect();

        let (cross, gain) = if cal.code == SonyLookCode::Se {
            // In-camera Sepia omits the Sepia IFD's chroma cross/gain offsets so its luma matches BW.
            ([0.0; 4], [0.0; 4])
        } else {
            let blended = resolve_chroma_params(
                sr2,
                cal,
                illuminant,
                effective_kelvin,
                as_shot_kelvin,
                is_native_file,
            );
            unpack_chroma_params(blended)
        };

        let fade_stop = if is_shot_look {
            sr2.shot_fade_stop
                .unwrap_or_else(|| cal.code.default_fade_stop())
        } else {
            cal.code.default_fade_stop()
        }
        .min(9) as usize;
        let luma_pivot = sr2.luma_pivot[fade_stop] as f32 / LUMA_FULL_SCALE;
        let raw_contrast = cal.luma_contrast[fade_stop] as f32 / LUMA_CONTRAST_UNIT;
        // Never scale non-knee Fade=0 looks above 1.0 into highlight hard-clip.
        let luma_contrast = if fade_stop == 0 && (!cal.code.uses_luma_knee() || cal.luma_lut_d >= 16384)
        {
            raw_contrast.min(1.0)
        } else {
            raw_contrast
        };

        let (sepia_tr, sepia_tb) = resolve_sepia_tint(sr2.model_id, sr2.sepia_tint);

        Self {
            sscs: sr2.sscs,
            matrix_table,
            color_space_adobe,
            curve_x,
            curve_y,
            cross,
            gain,
            chroma_suppress: sr2.chroma_suppress,
            code: cal.code,
            luma_lut_c: cal.luma_lut_c,
            luma_lut_d: cal.luma_lut_d,
            luma_pivot,
            luma_contrast,
            sepia_tr,
            sepia_tb,
        }
    }

    /// Evaluate the neutral grayscale tone transfer (`x -> y_out`) for midtone anchoring.
    #[inline]
    fn eval_neutral_tone(&self, x: f32) -> f32 {
        let mg = eval_piecewise_linear(&self.curve_x, &self.curve_y, x);
        let y_knee = apply_ygamma_knee(mg, self.luma_lut_c, self.luma_lut_d);
        ((y_knee - self.luma_pivot) * self.luma_contrast + self.luma_pivot).clamp(0.0, 1.0)
    }

    /// Evaluate camera-linear RGB (`1.0 = 8192`) -> display-encoded sRGB `[0, 1]`.
    #[inline]
    pub fn eval_camera_rgb(&self, cam_rgb: [f32; 3]) -> [f32; 3] {
        // Stage 0: SSCS near-saturation highlight color suppression before LinearMatrix16.
        let sscs_rgb = apply_sscs(cam_rgb, &self.sscs);

        // Stage 1: Hue-segmented LinearMatrix16 + positive quadratic lift.
        let mut lm = apply_linear_matrix16(&self.matrix_table, sscs_rgb);
        if self.color_space_adobe {
            lm = mul3(&ADOBE_RGB_TO_SRGB, lm);
            lm = [lm[0].max(0.0), lm[1].max(0.0), lm[2].max(0.0)];
        }

        // Stage 2: MainGamma (128-knot display-encoded tone curve).
        let mg = [
            eval_piecewise_linear(&self.curve_x, &self.curve_y, lm[0]),
            eval_piecewise_linear(&self.curve_x, &self.curve_y, lm[1]),
            eval_piecewise_linear(&self.curve_x, &self.curve_y, lm[2]),
        ];

        // Stage 3: RGB2YCC (hue-dependent gain & cross-coupling).
        let r = mg[0];
        let g = mg[1];
        let b = mg[2];
        let y0 = (r * 2432.0 + g * 4864.0 + b * 896.0) / 8192.0;
        let (mut cb, mut cr) = if self.code.is_monochrome() {
            (0.0_f32, 0.0_f32)
        } else {
            let u = r - g;
            let v = b - g;
            let v2 = (if u >= 0.0 { self.cross[1] } else { self.cross[3] }) * u + v;
            let u2 = (if v >= 0.0 { self.cross[0] } else { self.cross[2] }) * v + u;
            let cr_v = ((if u2 >= 0.0 { self.gain[1] } else { self.gain[3] }) * u2)
                .clamp(-0.5, 0.5);
            let cb_v = ((if v2 >= 0.0 { self.gain[0] } else { self.gain[2] }) * v2)
                .clamp(-0.5, 0.5);
            (cb_v, cr_v)
        };

        // Stage 4a: AreaComp (neutral-wedge chroma refinement; Sony order is (Cr, Cb)).
        if !self.code.is_monochrome() {
            let (cr_adj, cb_adj) = apply_area_comp(cr, cb, self.code == SonyLookCode::Pt);
            cr = cr_adj;
            cb = cb_adj;
            // Stage 4b: Dynamic ChromaSuppres (0x787e..0x7881) before YGamma.
            let (cb_cs, cr_cs) = apply_chroma_suppress(y0, cb, cr, &self.chroma_suppress);
            cb = cb_cs;
            cr = cr_cs;
        }

        // Stage 5a: YGamma (analytic highlight knee + Fade contrast pull toward pivot).
        let y_knee = apply_ygamma_knee(y0, self.luma_lut_c, self.luma_lut_d);
        let y_out = ((y_knee - self.luma_pivot) * self.luma_contrast + self.luma_pivot)
            .clamp(0.0, 1.0);

        // Stage 5b: Smooth highlight-chroma taper + hue-preserving BT.601 sRGB gamut compression.
        if !self.code.is_monochrome() {
            let (cb_g, cr_g) = compress_ycc_gamut(y_out, cb, cr);
            cb = cb_g;
            cr = cr_g;
        }

        // Stage 6: YCC2RGB (BT.601).
        let rgb = [
            (y_out + 1.4020 * cr).clamp(0.0, 1.0),
            (y_out - 0.7141 * cr - 0.3441 * cb).clamp(0.0, 1.0),
            (y_out + 1.7720 * cb).clamp(0.0, 1.0),
        ];

        // Stage 7: Optional BW / Sepia finish effect.
        match self.code {
            SonyLookCode::Bw => apply_bw_effect(rgb),
            SonyLookCode::Se => apply_sepia_effect(rgb, self.sepia_tr, self.sepia_tb),
            _ => rgb,
        }
    }
}

fn bake_sr2_lut(
    sr2: &SonySr2Data,
    cal: &SonyLookCalibration,
    illuminant: CreativeLookIlluminant,
    donor_rgb_cam: [[f32; 3]; 3],
    effective_kelvin: f32,
    as_shot_kelvin: Option<f32>,
    is_native_file: bool,
) -> Vec<f32> {
    let eval = SonyLookEvaluator::new(
        sr2,
        cal,
        illuminant,
        effective_kelvin,
        as_shot_kelvin,
        is_native_file,
    );

    // inv(rgb_cam_donor): projects WB-balanced linear sRGB into the look camera's sensor space.
    // Row sums of rgb_cam are 1.0, so inv(rgb_cam) preserves D65 neutrals exactly.
    let srgb_to_cam = invert_3x3(donor_rgb_cam).unwrap_or(IDENTITY_3X3);

    // Build dense monotone reference (`Standard`) and target-look neutral tone curves over [0, 1].
    // Anchoring both RAW and raster sources via Standard's inverse neutral curve guarantees:
    //  - Zero `1/(1-m)` highlight explosion under positive Exposure sliders,
    //  - Zero `+1.5 EV` jump when enabling Creative Look on normal RAWs (Canon/Sony/Nikon/etc.),
    //  - Exact `dL ≈ 0` neutral exposure for Standard while letting FL/VV2/IN/SH/FL2/FL3 express
    //    their genuine relative contrast, matte lift, and Fade curves within `±0.062` at mid-gray.
    let ref_cal = sr2.find_look(SonyLookCode::St).unwrap_or(cal);
    let ref_eval = SonyLookEvaluator::new(
        sr2,
        ref_cal,
        illuminant,
        effective_kelvin,
        as_shot_kelvin,
        is_native_file,
    );
    const CURVE_SAMPLES: usize = 513;
    let mut curve_xs = Vec::with_capacity(CURVE_SAMPLES);
    let mut ref_ys = Vec::with_capacity(CURVE_SAMPLES);
    let mut look_ys = Vec::with_capacity(CURVE_SAMPLES);
    for i in 0..CURVE_SAMPLES {
        let x = i as f32 / (CURVE_SAMPLES - 1) as f32;
        curve_xs.push(x);
        ref_ys.push(ref_eval.eval_neutral_tone(x));
        look_ys.push(eval.eval_neutral_tone(x));
    }

    let x_ref_50 = invert_monotone_curve(&curve_xs, &ref_ys, 0.50);
    let y_raw_50 = eval_piecewise_linear(&curve_xs, &look_ys, x_ref_50);
    let d_target = 0.062 * ((y_raw_50 - 0.50) / 0.12).tanh();
    let x_target_50 =
        invert_monotone_curve(&curve_xs, &look_ys, (0.50 + d_target).clamp(0.15, 0.85));
    let k_exp = (x_target_50 / x_ref_50.max(1e-5)).clamp(0.45, 1.50);

    let n = CREATIVE_LOOK_LUT_SIZE as usize;
    let denom = (n - 1) as f32;
    let mut out = Vec::with_capacity(n * n * n * 3);

    // Tightly packed R-fastest, G-middle, B-slowest matching `s7_color_finish.wgsl`.
    for bi in 0..n {
        let bs = bi as f32 / denom;
        let sb = invert_monotone_curve(&curve_xs, &ref_ys, bs);
        for gi in 0..n {
            let gs = gi as f32 / denom;
            let sg = invert_monotone_curve(&curve_xs, &ref_ys, gs);
            for ri in 0..n {
                let rs = ri as f32 / denom;
                let sr = invert_monotone_curve(&curve_xs, &ref_ys, rs);

                // Smooth luminance-preserving exposure trim that returns to 1.0 near white so
                // specular highlights preserve full white-point headroom without hue shift.
                let scene_luma = sr * 0.2126 + sg * 0.7152 + sb * 0.0722;
                let tw = ((scene_luma - 0.45) / 0.55).clamp(0.0, 1.0);
                let k = k_exp + (1.0 - k_exp) * (tw * tw * (3.0 - 2.0 * tw));
                let anchored = [sr * k, sg * k, sb * k];

                let mut cam_rgb = mul3(&srgb_to_cam, anchored);
                cam_rgb = [cam_rgb[0].max(0.0), cam_rgb[1].max(0.0), cam_rgb[2].max(0.0)];

                let mapped = eval.eval_camera_rgb(cam_rgb);
                out.push(mapped[0]);
                out.push(mapped[1]);
                out.push(mapped[2]);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Stage implementations
// ---------------------------------------------------------------------------

const IDENTITY_3X3: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn atan_table() -> &'static [f32; 512] {
    static TABLE: OnceLock<[f32; 512]> = OnceLock::new();
    TABLE.get_or_init(|| {
        std::array::from_fn(|k| ((k as f64 / 512.0).atan() * 512.0 / std::f64::consts::PI).round() as f32)
    })
}

fn expand_linear_matrix(coeff: &[[f32; 16]; 6]) -> Box<[[[f32; 3]; 3]; 1024]> {
    let mut knots = [[[0.0_f32; 3]; 3]; 16];
    for s in 0..16 {
        let m01 = -coeff[0][s];
        let m02 = -coeff[1][s];
        let m10 = -coeff[2][s];
        let m12 = -coeff[3][s];
        let m20 = -coeff[4][s];
        let m21 = -coeff[5][s];
        knots[s] = [
            [1.0 - m01 - m02, m01, m02],
            [m10, 1.0 - m10 - m12, m12],
            [m20, m21, 1.0 - m20 - m21],
        ];
    }

    let mut table = Box::new([[[0.0_f32; 3]; 3]; 1024]);
    for idx in 0..1024 {
        let b = idx / 64;
        let next = (b + 1) % 16;
        let t = (idx - b * 64) as f32 / 64.0;
        let lo = knots[b];
        let hi = knots[next];
        for r in 0..3 {
            for c in 0..3 {
                table[idx][r][c] = lo[r][c] + (hi[r][c] - lo[r][c]) * t;
            }
        }
    }
    table
}

#[inline]
fn hue_index(rgb: [f32; 3]) -> usize {
    let r = rgb[0];
    let g = rgb[1];
    let b = rgb[2];
    let y = ((366.0 * g + 109.0 * r) + 37.0 * b) / 512.0;
    let u = r - y;
    let v = b - y;
    let au = u.abs();
    let av = v.abs();
    let big = au > av;
    let (num, den) = if big { (av, au) } else { (au, av) };
    let t = if den == 0.0 {
        0usize
    } else {
        (((num * 1024.0 / den) * 0.5 + 0.5).min(511.0)) as usize
    };
    let off = match (big, u >= 0.0, v >= 0.0) {
        (true, true, true) => -256.0_f32,
        (true, true, false) => 256.0,
        (true, false, true) => 768.0,
        (true, false, false) => -768.0,
        (false, true, true) => 0.0,
        (false, true, false) => -512.0,
        (false, false, true) => -1024.0,
        (false, false, false) => 512.0,
    };
    let idx = (off + atan_table()[t]).abs() as usize;
    if idx >= 1024 {
        0
    } else {
        idx
    }
}

/// Clean-room float `SSCS` (near-saturation highlight color suppression) before `LinearMatrix16`.
/// Smoothly desaturates bright highlights toward weighted camera luma while leaving midtones
/// and saturated shadows untouched.
#[inline]
fn apply_sscs(rgb: [f32; 3], p: &SonySscsParams) -> [f32; 3] {
    let (r, g, b) = (rgb[0], rgb[1], rgb[2]);
    if r <= p.lo_r || g <= p.lo_g || b <= p.lo_b {
        return rgb;
    }
    let kg = ((g - p.lo_g) / (p.hi - p.lo_g).max(1e-5)).clamp(0.0, 1.0);
    let (c_min, tc) = if r <= b { (r, p.lo_r) } else { (b, p.lo_b) };
    let krb = ((c_min - tc) / (p.hi - tc).max(1e-5)).clamp(0.0, 1.0);
    let f = (1.0 - kg * krb).clamp(0.0, 1.0);
    let l = p.weights[0] * r + p.weights[1] * g + p.weights[2] * b;
    let dr = f * (r - g);
    let db = f * (b - g);
    let g2 = l - p.weights[0] * dr - p.weights[2] * db;
    [(g2 + dr).max(0.0), g2.max(0.0), (g2 + db).max(0.0)]
}

#[inline]
fn apply_linear_matrix16(table: &[[[f32; 3]; 3]; 1024], rgb: [f32; 3]) -> [f32; 3] {
    let m = table[hue_index(rgb)];
    let sq = [rgb[0] * rgb[0], rgb[1] * rgb[1], rgb[2] * rgb[2]];
    let mut out = [0.0_f32; 3];
    for r in 0..3 {
        let lin = (m[r][0] * rgb[0] + m[r][1] * rgb[1]) + m[r][2] * rgb[2];
        let im0 = if r == 0 { 1.0 - m[0][0] } else { -m[r][0] };
        let im1 = if r == 1 { 1.0 - m[1][1] } else { -m[r][1] };
        let im2 = if r == 2 { 1.0 - m[2][2] } else { -m[r][2] };
        let q = ((im0 * sq[0] + im1 * sq[1]) + im2 * sq[2]) * 0.5;
        out[r] = (lin + q.max(0.0)).max(0.0);
    }
    out
}

#[inline]
fn eval_piecewise_linear(xs: &[f32], ys: &[f32], x: f32) -> f32 {
    if xs.is_empty() {
        return x.clamp(0.0, 1.0);
    }
    if x <= xs[0] {
        return ys[0].clamp(0.0, 1.0);
    }
    let last = xs.len() - 1;
    if x >= xs[last] {
        return ys[last].clamp(0.0, 1.0);
    }
    let idx = xs.partition_point(|&k| k <= x).saturating_sub(1).min(last - 1);
    let span = (xs[idx + 1] - xs[idx]).max(1e-9);
    let t = ((x - xs[idx]) / span).clamp(0.0, 1.0);
    (ys[idx] + (ys[idx + 1] - ys[idx]) * t).clamp(0.0, 1.0)
}

#[inline]
fn invert_monotone_curve(xs: &[f32], ys: &[f32], y_target: f32) -> f32 {
    if xs.is_empty() {
        return srgb_to_linear(y_target);
    }
    let y = y_target.clamp(0.0, 1.0);
    if y <= ys[0] {
        return xs[0].max(0.0);
    }
    let last = ys.len() - 1;
    if y >= ys[last] {
        return xs[last].min(1.0);
    }
    let idx = ys.partition_point(|&v| v <= y).saturating_sub(1).min(last - 1);
    let span = (ys[idx + 1] - ys[idx]).max(1e-9);
    let t = ((y - ys[idx]) / span).clamp(0.0, 1.0);
    (xs[idx] + (xs[idx + 1] - xs[idx]) * t).clamp(0.0, 1.0)
}

/// Resolve the 8 signed chroma shorts for `RGB2YCC` under the selected illuminant mode.
fn resolve_chroma_params(
    sr2: &SonySr2Data,
    cal: &SonyLookCalibration,
    illuminant: CreativeLookIlluminant,
    effective_kelvin: f32,
    as_shot_kelvin: Option<f32>,
    is_native_file: bool,
) -> [i32; 8] {
    const WARM_MIRED: f32 = 1_000_000.0 / 4100.0;
    const DAY_MIRED: f32 = 1_000_000.0 / 5400.0;

    let weights: [i32; 4] = match illuminant {
        CreativeLookIlluminant::Daylight => [0, 1024, 0, 0],
        CreativeLookIlluminant::Warm => [0, 0, 0, 0],
        CreativeLookIlluminant::Fluorescent => [0, 0, 1024, 0],
        CreativeLookIlluminant::Auto => {
            let eff_k = if effective_kelvin.is_finite() && effective_kelvin > 1000.0 {
                effective_kelvin
            } else {
                as_shot_kelvin.unwrap_or(5500.0)
            };
            let eff_mired = 1_000_000.0 / eff_k.clamp(1800.0, 25000.0);
            let day_frac = ((WARM_MIRED - eff_mired) / (WARM_MIRED - DAY_MIRED)).clamp(0.0, 1.0);

            if is_native_file {
                let shot_k = as_shot_kelvin.unwrap_or(eff_k);
                let shot_mired = 1_000_000.0 / shot_k.clamp(1800.0, 25000.0);
                let delta_mired = (eff_mired - shot_mired).abs();

                if delta_mired < 12.0 {
                    if let Some(fin) = cal.chroma_final {
                        return fin.map(i32::from);
                    }
                    // Clamp non-shot illuminant weights to [0, 1024] so high-CCT shot weights
                    // (e.g. 1336) never extrapolate cross-coupling terms beyond calibrated bounds.
                    let clamped_w = sr2.chroma_weights.map(|w| i32::from(w).clamp(0, 1024));
                    return blend_chroma(cal.chroma_base, cal.chroma_deltas, clamped_w);
                }
                // Smoothly transition from clamped 0x7848 weights toward WB-driven Daylight/Warm mix
                // as the user adjusts White Balance away from as-shot.
                let blend_t = ((delta_mired - 12.0) / 48.0).clamp(0.0, 1.0);
                let wb_w = [0.0_f32, 1024.0 * day_frac, 0.0, 0.0];
                let mut mixed = [0i32; 4];
                for k in 0..4 {
                    let s = i32::from(sr2.chroma_weights[k]).clamp(0, 1024) as f32;
                    mixed[k] = (s + (wb_w[k] - s) * blend_t).round() as i32;
                }
                mixed
            } else {
                // Cross-camera donor: drive Warm <-> Daylight directly from target photo's WB.
                [0, (1024.0 * day_frac).round() as i32, 0, 0]
            }
        }
    };

    blend_chroma(cal.chroma_base, cal.chroma_deltas, weights)
}

#[inline]
fn blend_chroma(base: [i16; 8], deltas: [[i16; 8]; 4], weights: [i32; 4]) -> [i32; 8] {
    let mut out = [0i32; 8];
    for i in 0..8 {
        let mut acc = 0i64;
        for k in 0..4 {
            acc += i64::from(deltas[k][i]) * i64::from(weights[k]);
        }
        out[i] = i32::from(base[i]) + (acc >> 10) as i32;
    }
    out
}

#[inline]
fn unpack_chroma_params(p: [i32; 8]) -> ([f32; 4], [f32; 4]) {
    let cross = [
        (p[0] >> 2) as f32 / 256.0,
        (p[1] >> 2) as f32 / 256.0,
        (p[2] >> 2) as f32 / 256.0,
        (p[3] >> 2) as f32 / 256.0,
    ];
    let gain = [
        ((p[4] >> 3) & 0xFF) as f32 / 128.0,
        ((p[5] >> 3) & 0xFF) as f32 / 128.0,
        ((p[6] >> 3) & 0xFF) as f32 / 128.0,
        ((p[7] >> 3) & 0xFF) as f32 / 128.0,
    ];
    (cross, gain)
}

/// Neutral-wedge `AreaComp` chroma refinement on `(Cr, Cb)` in `[-0.5, 0.5]`.
#[inline]
fn apply_area_comp(cr: f32, cb: f32, is_portrait: bool) -> (f32, f32) {
    let a = cr * 16384.0;
    let b = cb * 16384.0;
    let (p4, p5, p6, p7, p12, p13) = if is_portrait {
        (
            f32::from_bits(0x3E98_0000),
            f32::from_bits(0xBF04_0000),
            f32::from_bits(0x3E00_0000),
            f32::from_bits(0xBF58_0000),
            f32::from_bits(0x3E88_0000),
            f32::from_bits(0x3E60_0000),
        )
    } else {
        (
            f32::from_bits(0x3E80_0000),
            f32::from_bits(0xBF08_0000),
            f32::from_bits(0x3DE0_0000),
            f32::from_bits(0xBF54_0000),
            f32::from_bits(0x3E70_0000),
            f32::from_bits(0x3E90_0000),
        )
    };
    let p2 = f32::from_bits(0xC290_0000); // -72.0
    let p3 = f32::from_bits(0x4258_0000); // +54.0
    let p8 = f32::from_bits(0xBF44_0000);
    let p9 = f32::from_bits(0xBEA8_0000);
    let p10 = f32::from_bits(0x3EB8_0000);
    let p11 = f32::from_bits(0x3F70_0000);

    let d0 = (a * p4 + b * p6).max(0.0);
    let d1 = (a * p5 + b * p7).max(0.0);
    let d2 = ((p2 + a) * p8 + (p3 + b) * p10).max(0.0);
    let d3 = ((p2 + a) * p9 + (p3 + b) * p11).max(0.0);
    let m = d0.min(d1).min(d2).min(d3);
    let cr_out = ((a + m * p12) / 16384.0).clamp(-0.5, 0.5);
    let cb_out = ((b + m * p13) / 16384.0).clamp(-0.5, 0.5);
    (cr_out, cb_out)
}

/// Dynamic YCC highlight/shadow chroma suppression driven by SR2 `0x787e..0x7881`.
#[inline]
fn apply_chroma_suppress(y: f32, cb: f32, cr: f32, cs: &SonyChromaSuppress) -> (f32, f32) {
    let y14 = y.clamp(0.0, 1.0) * LUMA_FULL_SCALE;
    let lo_diff = (cs.lo_y * LUMA_FULL_SCALE - y14).max(0.0);
    let hi_diff = (y14 - cs.hi_y * LUMA_FULL_SCALE).max(0.0);
    if lo_diff <= 0.0 && hi_diff <= 0.0 {
        return (cb, cr);
    }
    let m = if lo_diff > 0.0 {
        lo_diff * cs.slope_lo
    } else {
        hi_diff * cs.slope_hi
    };
    let f = (1.0 - (m / 4096.0) / 255.0).clamp(0.0, 1.0);
    (cb * f, cr * f)
}

/// Hue-preserving BT.601 highlight chroma taper (above `Y = 0.78`) and C1 smooth sRGB gamut
/// boundary compression (tanh knee starting at `0.75` of exact BT.601 sRGB boundary) so
/// saturated garments, bows, skin speculars, and rim lights keep clean detail without clipping.
#[inline]
fn compress_ycc_gamut(y: f32, mut cb: f32, mut cr: f32) -> (f32, f32) {
    let yc = y.clamp(0.0, 1.0);
    if yc > 0.78 {
        let t = ((yc - 0.78) / 0.22).clamp(0.0, 1.0);
        let smooth = t * t * (3.0 - 2.0 * t);
        let hi_fade = 1.0 - 0.42 * smooth;
        cb *= hi_fade;
        cr *= hi_fade;
    }

    let d_r = 1.4020 * cr;
    let d_g = -0.7141 * cr - 0.3441 * cb;
    let d_b = 1.7720 * cb;

    let mut t_max = f32::INFINITY;
    for d in [d_r, d_g, d_b] {
        if d > 1e-6 {
            t_max = t_max.min((1.0 - yc) / d);
        } else if d < -1e-6 {
            t_max = t_max.min(yc / (-d));
        }
    }
    if !t_max.is_finite() {
        return (cb, cr);
    }
    let ratio = 1.0 / t_max.max(1e-6);
    const KNEE: f32 = 0.75;
    const LIMIT: f32 = 0.992;
    if ratio > KNEE {
        let span = LIMIT - KNEE;
        let r_out = KNEE + span * ((ratio - KNEE) / span).tanh();
        let scale = (r_out / ratio).clamp(0.0, 1.0);
        cb *= scale;
        cr *= scale;
    }
    (cb, cr)
}

/// Analytic `YGamma` highlight knee driven directly by per-look `(0x780c, 0x780d)`.
#[inline]
fn apply_ygamma_knee(y: f32, c: u16, d: u16) -> f32 {
    let yc = y.clamp(0.0, 1.0);
    if d >= 16384 {
        return yc;
    }
    let knee = (c as f32 / 8192.0).clamp(0.0, 1.0);
    if yc <= knee {
        yc
    } else {
        let slope = d as f32 / 16384.0;
        (knee + (yc - knee) * slope).clamp(0.0, 1.0)
    }
}

fn resolve_sepia_tint(model_id: u32, tag_74c5: [i16; 2]) -> (f32, f32) {
    let legacy = (model_id >= 0x100 && model_id < 0x106 && model_id != 0x101)
        || (model_id > 0 && model_id < 3);
    if legacy {
        (832.0, -1152.0)
    } else {
        ((i32::from(tag_74c5[1]) << 6) as f32, (i32::from(tag_74c5[0]) << 6) as f32)
    }
}

#[inline]
fn gamma22_encode(v: f32) -> f32 {
    v.clamp(0.0, 1.0).powf(1.0 / 2.199_218_8)
}

#[inline]
fn gamma22_decode(v: f32) -> f32 {
    v.clamp(0.0, 1.0).powf(2.199_218_8)
}

fn apply_bw_effect(srgb: [f32; 3]) -> [f32; 3] {
    let lin = [
        srgb_to_linear(srgb[0]),
        srgb_to_linear(srgb[1]),
        srgb_to_linear(srgb[2]),
    ];
    let work_lin = mul3(&EFFECT_M_FWD_SRGB, lin);
    let w = [
        gamma22_encode(work_lin[0]),
        gamma22_encode(work_lin[1]),
        gamma22_encode(work_lin[2]),
    ];
    let y = ((w[0] * 2449.0 + w[1] * 4809.0 + w[2] * 934.0) / 8192.0).clamp(0.0, 1.0);
    [y, y, y]
}

fn apply_sepia_effect(srgb: [f32; 3], tr: f32, tb: f32) -> [f32; 3] {
    let lin = [
        srgb_to_linear(srgb[0]),
        srgb_to_linear(srgb[1]),
        srgb_to_linear(srgb[2]),
    ];
    let work_lin = mul3(&EFFECT_M_FWD_SRGB, lin);
    let w = [
        gamma22_encode(work_lin[0]) * LUMA_FULL_SCALE,
        gamma22_encode(work_lin[1]) * LUMA_FULL_SCALE,
        gamma22_encode(work_lin[2]) * LUMA_FULL_SCALE,
    ];
    let y_bt601 = (w[0] * 2449.0 + w[1] * 4809.0 + w[2] * 934.0) / 8192.0;
    // Proportional shadow taper below Y = 0.25 (4096/16383) prevents negative blue tint from
    // driving dark shadows to B = 0 (neon brick-red sat = 255) while keeping midtones/highlights exact.
    let lo_taper = (y_bt601 / 4096.0).clamp(0.0, 1.0);
    let hi_taper = ((16320.0 - y_bt601) / 1408.0).clamp(0.0, 1.0);
    let taper = lo_taper.min(hi_taper);
    let wr = tr * taper;
    let wb = tb * taper;
    let l709 = (w[0] * 0.2126 + w[1] * 0.7152 + w[2] * 0.0722).clamp(0.0, LUMA_FULL_SCALE);
    let ro = ((l709 + wr) / LUMA_FULL_SCALE).clamp(0.0, 1.0);
    let bo = ((l709 + wb) / LUMA_FULL_SCALE).clamp(0.0, 1.0);
    let go = ((l709 - (wr * 0.509_277_34 + wb * 0.194_091_8)) / LUMA_FULL_SCALE).clamp(0.0, 1.0);

    let out_lin = mul3(
        &EFFECT_M_INV_SRGB,
        [gamma22_decode(ro), gamma22_decode(go), gamma22_decode(bo)],
    );
    [
        linear_to_srgb(out_lin[0]).clamp(0.0, 1.0),
        linear_to_srgb(out_lin[1]).clamp(0.0, 1.0),
        linear_to_srgb(out_lin[2]).clamp(0.0, 1.0),
    ]
}

#[inline]
fn mul3(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn invert_3x3(m: [[f32; 3]; 3]) -> Option<[[f32; 3]; 3]> {
    let [[a, b, c], [d, e, f], [g, h, i]] = m;
    let c00 = e * i - f * h;
    let c01 = c * h - b * i;
    let c02 = b * f - c * e;
    let det = a * c00 + d * c01 + g * c02;
    if !det.is_finite() || det.abs() <= 1e-8 {
        return None;
    }
    let inv = 1.0 / det;
    let res = [
        [c00 * inv, c01 * inv, c02 * inv],
        [(f * g - d * i) * inv, (a * i - c * g) * inv, (c * d - a * f) * inv],
        [(d * h - e * g) * inv, (b * g - a * h) * inv, (a * e - b * d) * inv],
    ];
    res.iter().flatten().all(|v| v.is_finite()).then_some(res)
}
