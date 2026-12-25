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

#[repr(C)]
pub struct PmAdjustments {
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
    pub lt_adjustment_bank: [f32; LOCAL_ADJUSTMENT_BANK_LEN],
    pub lt_hsl_bank: [f32; LOCAL_HSL_BANK_LEN],
    pub lt_curve_active: [u8; LOCAL_CURVE_ACTIVE_LEN],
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
    /// Non-zero (1) when initialized via `pm_adjustments_default()`, authorizing overlay of extended fields.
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

// Compile-time ABI layout guard: any field added/resized on PmAdjustments must
// update the exported PM_* constants in lib.rs, or the crate stops compiling.
const _: () = {
    assert!(std::mem::size_of::<PmAdjustments>() == crate::PM_ADJUSTMENTS_SIZE);
    assert!(std::mem::offset_of!(PmAdjustments, lt_adjustment_bank) == crate::PM_ADJUSTMENTS_LT_ADJUSTMENT_BANK_OFFSET);
    assert!(std::mem::offset_of!(PmAdjustments, lt_hsl_bank) == crate::PM_ADJUSTMENTS_LT_HSL_BANK_OFFSET);
    assert!(std::mem::offset_of!(PmAdjustments, lt_curve_active) == crate::PM_ADJUSTMENTS_LT_CURVE_ACTIVE_OFFSET);
    assert!(std::mem::offset_of!(PmAdjustments, neutral_gray_stereoscopic) == crate::PM_ADJUSTMENTS_NEUTRAL_GRAY_STEREOSCOPIC_OFFSET);
    assert!(std::mem::offset_of!(PmAdjustments, eye_red) == 16276);
    assert!(std::mem::offset_of!(PmAdjustments, teeth_brightness) == 16280);
    assert!(std::mem::offset_of!(PmAdjustments, teeth_desaturation) == 16284);
    assert!(std::mem::offset_of!(PmAdjustments, skin_temperature) == 16288);
    assert!(std::mem::offset_of!(PmAdjustments, skin_tint) == 16292);
    assert!(std::mem::offset_of!(PmAdjustments, extended_flags) == 16296);
    assert!(std::mem::offset_of!(PmAdjustments, radial_blur) == 16544);
    assert!(std::mem::offset_of!(PmAdjustments, face_slim_left) == 16548);
    assert!(std::mem::offset_of!(PmAdjustments, face_slim_right) == 16552);
    assert!(std::mem::offset_of!(PmAdjustments, eye_sym) == 16556);
    assert!(std::mem::offset_of!(PmAdjustments, eye_sym_hori) == 16560);
    assert!(std::mem::offset_of!(PmAdjustments, eye_sym_size) == 16564);
    assert!(std::mem::offset_of!(PmAdjustments, eye_sym_ref) == 16568);
    assert!(std::mem::size_of::<PmFrame>() == crate::PM_FRAME_SIZE);
    assert!(std::mem::size_of::<PmBytes>() == crate::PM_BYTES_SIZE);
};

#[no_mangle]
pub extern "C" fn pm_adjustments_default() -> PmAdjustments {
    let mut adj: PmAdjustments = unsafe { std::mem::zeroed() };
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
