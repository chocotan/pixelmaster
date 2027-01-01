use super::*;

#[repr(C)]
pub struct PmEngine {
    _private: [u8; 0],
}

#[repr(C)]
pub struct PmSource {
    _private: [u8; 0],
}

#[repr(C)]
pub struct PmFrame {
    pub rgba: *mut u8,
    pub width: u32,
    pub height: u32,
    pub mip: u32,
    pub gpu_ms: f64,
}

#[repr(C)]
pub struct PmBytes {
    pub data: *mut u8,
    pub len: usize,
}

/// Versioned native banks. Both layouts have the same scalar fields but the
/// tail starts at a different offset. Never cast a pointer between layouts.
#[repr(C)]
pub struct AdjustmentLayout<const ADJUSTMENTS: usize, const HSL: usize, const FLAGS: usize> {
    pub exposure: f32,
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub whites: f32,
    pub blacks: f32,
    pub brightness: f32,
    pub kelvin: f32,
    pub tint: f32,
    pub saturation: f32,
    pub vibrance: f32,
    pub texture: f32,
    pub clarity: f32,
    pub dehaze: f32,
    pub sharpen: f32,
    pub sharpen_radius: f32,
    pub sharpen_detail: f32,
    pub hsl: [f32; 24],
    pub lt_mask: f32,
    pub lt_semantic: f32,
    pub lt_exposure: f32,
    pub lt_contrast: f32,
    pub lt_brightness: f32,
    pub lt_highlights: f32,
    pub lt_shadows: f32,
    pub lt_whites: f32,
    pub lt_blacks: f32,
    pub lt_texture: f32,
    pub lt_clarity: f32,
    pub lt_dehaze: f32,
    pub lt_vibrance: f32,
    pub lt_saturation: f32,
    pub lt_adjustment_bank: [f32; ADJUSTMENTS],
    pub lt_hsl_bank: [f32; HSL],
    pub lt_curve_active: [u8; FLAGS],
    pub skin_smooth: f32,
    pub blemish: f32,
    pub keep_texture: f32,
    pub deoil: f32,
    pub skin_texture: f32,
    pub skin_glow: f32,
    pub skin_whiten: f32,
    pub skin_ruddy: f32,
    pub face_bright: f32,
    pub face_skin_uniform: f32,
    pub face_slim: f32,
    pub face_small: f32,
    pub v_face: f32,
    pub chin_len: f32,
    pub chin_sharp: f32,
    pub eye_size: f32,
    pub eye_dist: f32,
    pub nose_size: f32,
    pub mouth_size: f32,
    pub mouth_width: f32,
    /// 1 = apply tone curves (default), 0 = bypass (pre-curve reference).
    pub apply_curve: f32,
    /// Legacy editor stereo control; original effect binding remains under correction.
    pub neutral_gray_stereoscopic: f32,
    pub body_skin_uniform: f32,
    pub dark_circle: f32,
    pub teeth_white: f32,
    pub eye_bright: f32,
    pub eye_red: f32,
    pub teeth_brightness: f32,
    pub teeth_desaturation: f32,
    pub skin_temperature: f32,
    pub skin_tint: f32,
    /// Bit 0 authorizes overlay of extended fields. It is not a version tag.
    pub extended_flags: u32,
    pub sharpen_masking: f32,
    pub noise_reduction: f32,
    pub noise_reduction_detail: f32,
    pub noise_reduction_contrast: f32,
    pub color_noise: f32,
    pub color_noise_detail: f32,
    pub color_noise_smoothness: f32,
    pub ai_denoise_amount: f32,
    pub vignette: f32,
    pub vignette_mid: f32,
    pub vignette_style: f32,
    pub vignette_feather: f32,
    pub vignette_roundness: f32,
    pub vignette_highlights: f32,
    pub grain_amount: f32,
    pub grain_size: f32,
    pub grain_roughness: f32,
    pub calib_rh: f32,
    pub calib_rs: f32,
    pub calib_gh: f32,
    pub calib_gs: f32,
    pub calib_bh: f32,
    pub calib_bs: f32,
    pub bw_enabled: f32,
    pub bw_mix: [f32; 8],
    pub color_grading: [f32; 12],
    pub grading_blending: f32,
    pub grading_balance: f32,
    pub parametric_regions: [f32; 4],
    pub distortion: f32,
    pub chromatic_aberration: f32,
    pub keystone_v: f32,
    pub keystone_h: f32,
    pub silkworm: f32,
    pub body_slim: f32,
    pub long_legs: f32,
    pub fade: f32,
    pub soft_glow: f32,
    pub portrait_blur: f32,
    pub color_dispersion: f32,
    pub radial_blur: f32,
    /// Per-side face slimming (left/right), read when `extended_flags & 1`.
    pub face_slim_left: f32,
    pub face_slim_right: f32,
    /// Eye symmetry master, horizontal/size weights, and reference eye (`0=auto, 1=left, 2=right`),
    /// read when `extended_flags & 1`.
    pub eye_sym: f32,
    pub eye_sym_hori: f32,
    pub eye_sym_size: f32,
    pub eye_sym_ref: f32,
}

/// Current Rust layout, 134 records × 14 adjustment values, 24 HSL values, one curve flag.
pub type PmAdjustments = AdjustmentLayout<1876, 3216, 134>;
/// Original C layout, 110 records × 12 adjustment values, 24 HSL values, one curve flag.
pub type PmAdjustmentsV1 = AdjustmentLayout<1320, 2640, 110>;

pub const PM_ADJUSTMENTS_V1_SIZE: usize = 16572;
pub const PM_ADJUSTMENTS_V1_LT_ADJUSTMENT_BANK_OFFSET: usize = 220;
pub const PM_ADJUSTMENTS_V1_LT_HSL_BANK_OFFSET: usize = 5500;
pub const PM_ADJUSTMENTS_V1_LT_CURVE_ACTIVE_OFFSET: usize = 16060;
pub const PM_ADJUSTMENTS_V1_NEUTRAL_GRAY_STEREOSCOPIC_OFFSET: usize = 16256;

/// Independent extension; PmAdjustments retains its original layout.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PmSkinTextureV1 {
    pub size: u32,
    pub version: u32,
    pub gloss: f32,
    pub texture: f32,
    pub clarity: f32,
}

// Keep a fixed independent expectation for each layout. A change in the
// internal bank capacity must never silently resize either C ABI.
macro_rules! assert_tail {
    ($ty:ty, $shift:expr) => {{
        use std::mem::offset_of;
        assert!(offset_of!($ty, neutral_gray_stereoscopic) == 16256 + $shift);
        assert!(offset_of!($ty, eye_red) == 16276 + $shift);
        assert!(offset_of!($ty, teeth_brightness) == 16280 + $shift);
        assert!(offset_of!($ty, teeth_desaturation) == 16284 + $shift);
        assert!(offset_of!($ty, skin_temperature) == 16288 + $shift);
        assert!(offset_of!($ty, skin_tint) == 16292 + $shift);
        assert!(offset_of!($ty, extended_flags) == 16296 + $shift);
        assert!(offset_of!($ty, radial_blur) == 16544 + $shift);
        assert!(offset_of!($ty, face_slim_left) == 16548 + $shift);
        assert!(offset_of!($ty, face_slim_right) == 16552 + $shift);
        assert!(offset_of!($ty, eye_sym) == 16556 + $shift);
        assert!(offset_of!($ty, eye_sym_hori) == 16560 + $shift);
        assert!(offset_of!($ty, eye_sym_size) == 16564 + $shift);
        assert!(offset_of!($ty, eye_sym_ref) == 16568 + $shift);
    }};
}

const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<PmFrame>() == crate::PM_FRAME_SIZE);
    assert!(size_of::<PmBytes>() == crate::PM_BYTES_SIZE);
    assert!(size_of::<PmAdjustmentsV1>() == PM_ADJUSTMENTS_V1_SIZE);
    assert!(
        offset_of!(PmAdjustmentsV1, lt_adjustment_bank)
            == PM_ADJUSTMENTS_V1_LT_ADJUSTMENT_BANK_OFFSET
    );
    assert!(offset_of!(PmAdjustmentsV1, lt_hsl_bank) == PM_ADJUSTMENTS_V1_LT_HSL_BANK_OFFSET);
    assert!(
        offset_of!(PmAdjustmentsV1, lt_curve_active) == PM_ADJUSTMENTS_V1_LT_CURVE_ACTIVE_OFFSET
    );
    assert!(
        offset_of!(PmAdjustmentsV1, neutral_gray_stereoscopic)
            == PM_ADJUSTMENTS_V1_NEUTRAL_GRAY_STEREOSCOPIC_OFFSET
    );
    assert_tail!(PmAdjustmentsV1, 0);

    assert!(
        LOCAL_ADJUSTMENT_BANK_LEN == 1876
            && LOCAL_HSL_BANK_LEN == 3216
            && LOCAL_CURVE_ACTIVE_LEN == 134
    );
    assert!(size_of::<PmAdjustments>() == crate::PM_ADJUSTMENTS_SIZE);
    assert!(
        offset_of!(PmAdjustments, lt_adjustment_bank)
            == crate::PM_ADJUSTMENTS_LT_ADJUSTMENT_BANK_OFFSET
    );
    assert!(offset_of!(PmAdjustments, lt_hsl_bank) == crate::PM_ADJUSTMENTS_LT_HSL_BANK_OFFSET);
    assert!(
        offset_of!(PmAdjustments, lt_curve_active) == crate::PM_ADJUSTMENTS_LT_CURVE_ACTIVE_OFFSET
    );
    assert!(
        offset_of!(PmAdjustments, neutral_gray_stereoscopic)
            == crate::PM_ADJUSTMENTS_NEUTRAL_GRAY_STEREOSCOPIC_OFFSET
    );
    assert_tail!(PmAdjustments, 4552);
};

/// Defaults for the expanded Rust layout. Native clients use the matching
/// versioned initializer rather than an untagged return buffer.
pub extern "C" fn pm_adjustments_default() -> PmAdjustments {
    AdjustmentLayout::defaults()
}

impl<const A: usize, const H: usize, const F: usize> AdjustmentLayout<A, H, F> {
    pub(super) fn defaults() -> Self {
        // All fields are numeric scalars or arrays with valid zero bit patterns.
        let mut adj: Self = unsafe { std::mem::zeroed() };
        let d = AdjustParams::default();
        adj.extended_flags = 1;
        adj.apply_curve = d.apply_curve;
        adj.sharpen_radius = d.sharpen_radius;
        adj.sharpen_detail = d.sharpen_detail;
        adj.keep_texture = d.keep_texture;
        adj.teeth_brightness = d.teeth_brightness;
        adj.teeth_desaturation = d.teeth_desaturation;
        adj.noise_reduction_detail = d.noise_reduction_detail;
        adj.color_noise_detail = d.color_noise_detail;
        adj.color_noise_smoothness = d.color_noise_smoothness;
        adj.vignette_mid = d.vignette_mid;
        adj.vignette_feather = d.vignette_feather;
        adj.grain_size = d.grain_size;
        adj.grain_roughness = d.grain_roughness;
        adj.grading_blending = d.grading_blending;
        adj.eye_sym = d.eye_sym;
        adj.eye_sym_hori = d.eye_sym_hori;
        adj.eye_sym_size = d.eye_sym_size;
        adj.eye_sym_ref = d.eye_sym_ref;
        adj
    }
}
