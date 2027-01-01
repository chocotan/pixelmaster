//! Shared Rust/WGSL GPU ABI flags, sentinels, shader constants, and WGSL header generator.
//!
//! Every bit position and numeric constant matches the live WGSL shaders and GPU passes
//! bit-for-bit so host packing and shader decoding share one authoritative definition.

use crate::geometry::lens_constants;
use crate::semantics::{
    FaceMaskChannel, LocalToneSemantic, BANK_STRIDE, FACE_MASK_CHANNELS, PERSON_SLOTS,
    SEMANTICS_PER_SLOT,
};
use std::fmt::Write as _;
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign};

macro_rules! impl_u32_flags {
    ($name:ident) => {
        impl $name {
            pub const EMPTY: Self = Self(0);

            #[inline]
            pub const fn from_bits(bits: u32) -> Self {
                Self(bits)
            }

            #[inline]
            pub const fn bits(self) -> u32 {
                self.0
            }

            #[inline]
            pub const fn is_empty(self) -> bool {
                self.0 == 0
            }

            #[inline]
            pub const fn contains(self, other: Self) -> bool {
                (self.0 & other.0) == other.0
            }

            #[inline]
            pub const fn union(self, other: Self) -> Self {
                Self(self.0 | other.0)
            }

            #[inline]
            pub const fn intersection(self, other: Self) -> Self {
                Self(self.0 & other.0)
            }

            #[inline]
            pub fn insert(&mut self, other: Self) {
                self.0 |= other.0;
            }

            #[inline]
            pub fn remove(&mut self, other: Self) {
                self.0 &= !other.0;
            }

            #[inline]
            pub fn set(&mut self, other: Self, enabled: bool) {
                if enabled {
                    self.insert(other);
                } else {
                    self.remove(other);
                }
            }
        }

        impl BitOr for $name {
            type Output = Self;
            #[inline]
            fn bitor(self, rhs: Self) -> Self::Output {
                Self(self.0 | rhs.0)
            }
        }

        impl BitOrAssign for $name {
            #[inline]
            fn bitor_assign(&mut self, rhs: Self) {
                self.0 |= rhs.0;
            }
        }

        impl BitAnd for $name {
            type Output = Self;
            #[inline]
            fn bitand(self, rhs: Self) -> Self::Output {
                Self(self.0 & rhs.0)
            }
        }

        impl BitAndAssign for $name {
            #[inline]
            fn bitand_assign(&mut self, rhs: Self) {
                self.0 &= rhs.0;
            }
        }
    };
}

/// Bitflags packed into `CompositeParams.tex_dims.z` in `retouch_composite.wgsl`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RetouchCompositeFlags(pub u32);

impl_u32_flags!(RetouchCompositeFlags);

impl RetouchCompositeFlags {
    pub const HAS_MASK: Self = Self(1 << 0);
    pub const HAS_BODY_MASK: Self = Self(1 << 1);
    pub const HAS_WOCAN_MASK: Self = Self(1 << 2);
    pub const HAS_MULTIHEAD: Self = Self(1 << 3);
    pub const HAS_HIGH_FREQ: Self = Self(1 << 4);
    pub const DO_FEATHER: Self = Self(1 << 5);
    pub const MASK_DIV_080: Self = Self(1 << 6);
    pub const LINEAR_WORKING: Self = Self(1 << 7);
    pub const QUANTIZE_F16: Self = Self(1 << 8);
    pub const ROI_DISPATCH: Self = Self(1 << 9);
}

/// Blend mode discriminant packed into `CompositeParams.tex_dims.w` in `retouch_composite.wgsl`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RetouchBlendModeCode {
    Standard = 0,
    BlemishMultiHead = 1,
    BodyMask080 = 2,
    BodyNeutralGraySat = 3,
    WocanKeep = 4,
    Sxb = 5,
    FlwLeftRight = 6,
    QhqProtect = 7,
    ClothesTopBottom = 8,
    LerpEndpoint = 9,
    MaskSupportOnly = 10,
    MakeupSnapshot = 11,
    MakeupRestore = 12,
}

impl RetouchBlendModeCode {
    #[inline]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    #[inline]
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Standard),
            1 => Some(Self::BlemishMultiHead),
            2 => Some(Self::BodyMask080),
            3 => Some(Self::BodyNeutralGraySat),
            4 => Some(Self::WocanKeep),
            5 => Some(Self::Sxb),
            6 => Some(Self::FlwLeftRight),
            7 => Some(Self::QhqProtect),
            8 => Some(Self::ClothesTopBottom),
            9 => Some(Self::LerpEndpoint),
            10 => Some(Self::MaskSupportOnly),
            11 => Some(Self::MakeupSnapshot),
            12 => Some(Self::MakeupRestore),
            _ => None,
        }
    }
}

/// Bitflags packed into `KeepTextureParams.extent.z` in `retouch_composite.wgsl`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RetouchKeepTextureFlags(pub u32);

impl_u32_flags!(RetouchKeepTextureFlags);

impl RetouchKeepTextureFlags {
    pub const HAS_MASK: Self = Self(1 << 0);
    pub const SOFTEN: Self = Self(1 << 1);
    pub const LINEAR_WORKING: Self = Self(1 << 2);
    pub const QUANTIZE_F16: Self = Self(1 << 3);
}

/// Bitflags packed into `TransferParams.l1_extent.z` in `retouch_composite.wgsl`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TransferL3Flags(pub u32);

impl_u32_flags!(TransferL3Flags);

impl TransferL3Flags {
    pub const CLEAN_NEIGHBORHOOD: Self = Self(1 << 0);
    pub const QUANTIZE_F16: Self = Self(1 << 1);
    pub const L3_IS_U8: Self = Self(1 << 2);
}

/// Anatomical protection bitmask shared between `pm-ai::warp` and `aux_warp_analytic.wgsl`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct WarpProtectMask(pub u32);

impl_u32_flags!(WarpProtectMask);

impl WarpProtectMask {
    pub const NONE: Self = Self(0);
    pub const EYES: Self = Self(1 << 0);
    pub const NOSE: Self = Self(1 << 1);
    pub const MOUTH: Self = Self(1 << 2);
    pub const SOFT_65: Self = Self(1 << 3);
    pub const SEM_TEETH: Self = Self(1 << 4);
    pub const SEM_EYES: Self = Self(1 << 5);
    pub const SEM_HEAD: Self = Self(1 << 6);
    pub const SEM_GLASSES: Self = Self(1 << 7);
    pub const SEM_BROWS: Self = Self(1 << 8);
    pub const SEM_BG: Self = Self(1 << 9);

    /// Order of the three ellipse rows following the analytic table header.
    pub const ZONES: [Self; 3] = [Self::EYES, Self::NOSE, Self::MOUTH];
    pub const ELLIPSES: Self = Self::EYES.union(Self::NOSE).union(Self::MOUTH);
    pub const SEMANTIC: Self = Self::SEM_TEETH
        .union(Self::SEM_EYES)
        .union(Self::SEM_HEAD)
        .union(Self::SEM_GLASSES)
        .union(Self::SEM_BROWS)
        .union(Self::SEM_BG);
}

/// S6 selection in flags.zw (low word first). Zero means all; the first bit outside
/// the slot range disables all owners, including slot 4 which used to be the sentinel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MakeupSlotMask {
    #[default]
    All,
    None,
    Selected(u64),
}

impl MakeupSlotMask {
    pub const UNIFORM_ALL: u64 = 0;
    pub const UNIFORM_NONE: u64 = 1u64 << PERSON_SLOTS;
    pub const ALL_SLOTS_BITS: u64 = Self::UNIFORM_NONE - 1;

    pub const fn from_slot_bits(bits: u64) -> Self {
        match bits & Self::ALL_SLOTS_BITS {
            0 => Self::None,
            valid => Self::Selected(valid),
        }
    }

    pub const fn from_uniform_u64(raw: u64) -> Self {
        if raw == Self::UNIFORM_ALL { Self::All } else { Self::from_slot_bits(raw) }
    }

    pub const fn to_uniform_u64(self) -> u64 {
        match self {
            Self::All => Self::UNIFORM_ALL,
            Self::None => Self::UNIFORM_NONE,
            Self::Selected(bits) => match bits & Self::ALL_SLOTS_BITS {
                0 => Self::UNIFORM_NONE,
                valid => valid,
            },
        }
    }

    pub const fn uniform_words(self) -> [u32; 2] {
        let bits = self.to_uniform_u64();
        [bits as u32, (bits >> 32) as u32]
    }

    pub const fn slot_enabled(self, slot: usize) -> bool {
        slot < PERSON_SLOTS && (matches!(self, Self::All) || self.to_uniform_u64() & (1u64 << slot) != 0)
    }
}

/// Constants for Mode B analytic facial warp anchor tables (`pm-ai::warp` and `aux_warp_analytic.wgsl`).
pub mod warp_mode_b {
    pub const ROWS_PER_FACE: usize = 64;
    pub type AnchorTable = [[f32; 4]; ROWS_PER_FACE];
    pub const HEADER_ROWS: usize = 1 + super::WarpProtectMask::ZONES.len();
    pub const MAX_OPS: usize = 28;
    pub const ROWS_PER_OP: usize = 2;
    pub const SENTINEL: f32 = -10.0;
    pub const SENTINEL_THRESHOLD: f32 = -5.0;
    pub const OP_SCALE: f32 = 1.0;
    pub const OP_PUSH: f32 = 2.0;
    pub const OP_ROTATE: f32 = 3.0;
    pub const OP_ANISO_SCALE: f32 = 4.0;
    // Keep the literal squared radii used by both samplers. Multiplying
    // 1.42 twice in f32 rounds the outer boundary one ULP lower.
    pub const PROTECT_ELLIPSE_INNER_R2: f32 = 0.8464;
    pub const PROTECT_ELLIPSE_OUTER_R2: f32 = 2.0164;
    pub const PROTECT_SOFT_STRENGTH: f32 = 0.65;
    pub const SCALE_CLAMP: f32 = 0.25;
    pub const PUSH_UV_CLAMP: f32 = 0.40;
}

/// Shared luma weights across CPU analysis, histograms, and WGSL shaders.
pub mod color_constants {
    pub const REC601_LUMA: [f32; 3] = [0.299, 0.587, 0.114];
    pub const REC709_LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];
    pub const BT709_FIXED_WEIGHTS: [u32; 3] = [54, 183, 19];
    pub const BT709_FIXED_SHIFT: u32 = 8;
}

/// Shared retouch compositing, keep-texture, and L3 transfer constants.
pub mod retouch_constants {
    pub const MASK_ALPHA_NORM: f32 = 0.80;
    pub const MAKEUP_PROTECT_MAX: f32 = 0.95;
    pub const ROI_FEATHER_FRACTION: f32 = 0.12;
    pub const ROI_FEATHER_MIN_PX: f32 = 2.0;
    pub const QHQ_PROTECT_MIN: f32 = 0.005;
    pub const QHQ_PROTECT_STRENGTH: f32 = 0.88;
    pub const SXB_SHADOW_LUMA_START: f32 = 0.04;
    pub const SXB_SHADOW_LUMA_WIDTH: f32 = 0.18;
    pub const SXB_SHADOW_ABSORPTION: [f32; 3] = [0.125, 0.148, 0.162];

    /// Confidence calibration and spatial support are separate ramps.
    pub const BLEMISH_CONFIDENCE_START: f32 = 0.12;
    pub const BLEMISH_CONFIDENCE_WIDTH: f32 = 0.14;
    pub const BLEMISH_MASK_START: f32 = 0.04;
    pub const BLEMISH_MASK_END: f32 = 0.45;

    pub const KEEP_TEX_NEUTRAL: f32 = 0.5;
    pub const KEEP_TEX_NG_DEGREE_EPS: f32 = 1e-4;
    pub const KEEP_TEX_DELTA_EPS: f32 = 1e-3;
    pub const KEEP_TEX_RESTORE_GAIN: f32 = 0.72;
    pub const KEEP_TEX_SOFTEN_GAIN: f32 = 0.35;
    pub const KEEP_TEX_MASK_EPS: f32 = 1e-4;
    pub const KEEP_TEX_WEIGHT_MAX: f32 = 0.85;
    pub const KEEP_TEX_HF_CLAMP: f32 = 0.12;
    pub const KEEP_TEX_BOX_RADIUS: u32 = 2;

    pub const TRANSFER_L3_EPS: f32 = 0.004;
    pub const TRANSFER_L3_L2_DIFF_THRESHOLD: f32 = 0.025;
    pub const TRANSFER_L3_DESAT_FRAC: f32 = 0.25;
    pub const TRANSFER_L3_MAX_RATIO: f32 = 16.0;
    pub const TRANSFER_L3_THRESHOLDS: [f32; 4] = [
        TRANSFER_L3_EPS,
        TRANSFER_L3_L2_DIFF_THRESHOLD,
        TRANSFER_L3_DESAT_FRAC,
        TRANSFER_L3_MAX_RATIO,
    ];
    pub const TRANSFER_L3_IDENTITY_EPS: f32 = 1e-6;
    pub const TRANSFER_L3_MIN_CLEAN_NB_EDGE: u32 = 8;
    pub const TRANSFER_L3_NB_CHANGE_DECAY: f32 = 32.0;
    pub const TRANSFER_L3_NB_COLOR_DECAY: f32 = 12.0;
    pub const TRANSFER_L3_NB_RATIO_DECAY: f32 = 2.5;
    pub const TRANSFER_L3_DOUBLE_LIFT_RATIO: f32 = 2.8;
    pub const TRANSFER_L3_DOUBLE_LIFT_DIFF: f32 = 0.15;
    pub const TRANSFER_L3_CENTER_CHANGE_MIN: f32 = 0.015;
    pub const TRANSFER_L3_NEIGHBOR_CHANGE_MIN: f32 = 0.004;
    pub const TRANSFER_L3_NB_WEIGHT_EPS: f32 = 1e-3;
    pub const TRANSFER_L3_NB_WEIGHT_SUM_MIN: f32 = 0.15;
    pub const TRANSFER_L3_NB_WEIGHT_SUM_SPAN: f32 = 1.35;
    pub const TRANSFER_L3_DIFF_SMOOTH_SPAN: f32 = 0.060;
}

fn format_wgsl_f32(value: f32) -> String {
    let mut s = format!("{value}");
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        s.push_str(".0");
    }
    s
}

fn push_u32(out: &mut String, name: &str, value: u32) {
    let _ = writeln!(out, "const {name}: u32 = {value}u;");
}

fn push_f32(out: &mut String, name: &str, value: f32) {
    let lit = format_wgsl_f32(value);
    let _ = writeln!(out, "const {name}: f32 = {lit};");
}

fn push_vec3f(out: &mut String, name: &str, value: [f32; 3]) {
    let x = format_wgsl_f32(value[0]);
    let y = format_wgsl_f32(value[1]);
    let z = format_wgsl_f32(value[2]);
    let _ = writeln!(out, "const {name}: vec3<f32> = vec3<f32>({x}, {y}, {z});");
}

/// Emit deterministic, fixed-order WGSL `const PM_*: ...` ABI declarations for shader injection.
pub fn emit_wgsl_abi_header() -> String {
    let mut out = String::with_capacity(4096);
    out.push_str("// Auto-generated from pm_render_contract::gpu_abi — do not hand-edit.\n");

    // 1. Semantic bank layout & channel indices
    push_u32(&mut out, "PM_PERSON_SLOTS", PERSON_SLOTS as u32);
    push_u32(&mut out, "PM_SEMANTICS_PER_SLOT", SEMANTICS_PER_SLOT as u32);
    push_u32(&mut out, "PM_BANK_STRIDE", BANK_STRIDE as u32);
    push_u32(&mut out, "PM_SEM_WHOLE_PERSON", LocalToneSemantic::WholePerson as u32);
    push_u32(&mut out, "PM_SEM_CLOTHES", LocalToneSemantic::Clothes as u32);
    push_u32(&mut out, "PM_SEM_ALL_SKIN", LocalToneSemantic::AllSkin as u32);
    push_u32(&mut out, "PM_SEM_FACE_SKIN", LocalToneSemantic::FaceSkin as u32);
    push_u32(&mut out, "PM_SEM_BODY_SKIN", LocalToneSemantic::BodySkin as u32);
    push_u32(&mut out, "PM_SEM_HAIR", LocalToneSemantic::Hair as u32);
    push_u32(&mut out, "PM_SEM_BROWS", LocalToneSemantic::Brows as u32);
    push_u32(&mut out, "PM_SEM_EYES", LocalToneSemantic::Eyes as u32);
    push_u32(&mut out, "PM_SEM_LIPS", LocalToneSemantic::Lips as u32);
    push_u32(&mut out, "PM_SEM_TEETH", LocalToneSemantic::Teeth as u32);
    push_u32(&mut out, "PM_SEM_MOUTH", LocalToneSemantic::Mouth as u32);
    push_u32(&mut out, "PM_SEM_BACKGROUND", LocalToneSemantic::Background as u32);
    push_u32(&mut out, "PM_SEM_ALL_FACE", LocalToneSemantic::AllFace as u32);
    push_u32(&mut out, "PM_SEM_NECK_SKIN", LocalToneSemantic::NeckSkin as u32);
    push_u32(&mut out, "PM_SEM_ORAL_CAVITY", LocalToneSemantic::OralCavity as u32);
    push_u32(&mut out, "PM_SEM_EYE_WHITE", LocalToneSemantic::EyeWhite as u32);
    push_u32(&mut out, "PM_SEM_IRIS", LocalToneSemantic::Iris as u32);

    // 2. Portrait RGBA8 face mask channels
    push_u32(&mut out, "PM_FACE_MASK_CHANNELS", FACE_MASK_CHANNELS as u32);
    push_u32(
        &mut out,
        "PM_FACE_MASK_SKIN_AND_NECK",
        FaceMaskChannel::FaceSkinAndNeck as u32,
    );
    push_u32(
        &mut out,
        "PM_FACE_MASK_PROTECTION",
        FaceMaskChannel::Protection as u32,
    );
    push_u32(
        &mut out,
        "PM_FACE_MASK_BODY_SKIN",
        FaceMaskChannel::BodySkin as u32,
    );
    push_u32(
        &mut out,
        "PM_FACE_MASK_UNDER_EYE_POUCH",
        FaceMaskChannel::UnderEyePouch as u32,
    );

    // 3. Makeup sampling and slot mask sentinels, low word first as in Params.flags.zw.
    use crate::eye_highlight;
    push_u32(&mut out, "PM_EYE_HIGHLIGHT_ROI", eye_highlight::EYE_HIGHLIGHT_ROI as u32);
    push_u32(&mut out, "PM_SILKWORM_CURVE_WORDS", eye_highlight::SILKWORM_CURVE_WORDS as u32);
    push_f32(&mut out, "PM_IRIS_SHARPEN_SCALE", eye_highlight::IRIS_SHARPEN_SCALE);
    push_f32(&mut out, "PM_IRIS_SHARPEN_MIN_PX", eye_highlight::IRIS_SHARPEN_MIN_PX);
    push_f32(&mut out, "PM_IRIS_SHARPEN_MAX_PX", eye_highlight::IRIS_SHARPEN_MAX_PX);
    for (name, mask) in [
        ("PM_MAKEUP_SLOT_MASK_ALL", MakeupSlotMask::All),
        ("PM_MAKEUP_SLOT_MASK_ALL_BITS", MakeupSlotMask::Selected(MakeupSlotMask::ALL_SLOTS_BITS)),
        ("PM_MAKEUP_SLOT_MASK_NONE", MakeupSlotMask::None),
    ] {
        let [lo, hi] = mask.uniform_words();
        let _ = writeln!(out, "const {name}: vec2<u32> = vec2<u32>({lo}u, {hi}u);");
    }

    // 4. Retouch composite flags, modes, and scalar constants
    push_u32(&mut out, "PM_RETOUCH_FLAG_HAS_MASK", RetouchCompositeFlags::HAS_MASK.bits());
    push_u32(
        &mut out,
        "PM_RETOUCH_FLAG_HAS_BODY_MASK",
        RetouchCompositeFlags::HAS_BODY_MASK.bits(),
    );
    push_u32(
        &mut out,
        "PM_RETOUCH_FLAG_HAS_WOCAN_MASK",
        RetouchCompositeFlags::HAS_WOCAN_MASK.bits(),
    );
    push_u32(
        &mut out,
        "PM_RETOUCH_FLAG_HAS_MULTIHEAD",
        RetouchCompositeFlags::HAS_MULTIHEAD.bits(),
    );
    push_u32(
        &mut out,
        "PM_RETOUCH_FLAG_HAS_HIGH_FREQ",
        RetouchCompositeFlags::HAS_HIGH_FREQ.bits(),
    );
    push_u32(
        &mut out,
        "PM_RETOUCH_FLAG_DO_FEATHER",
        RetouchCompositeFlags::DO_FEATHER.bits(),
    );
    push_u32(
        &mut out,
        "PM_RETOUCH_FLAG_MASK_DIV_080",
        RetouchCompositeFlags::MASK_DIV_080.bits(),
    );
    push_u32(
        &mut out,
        "PM_RETOUCH_FLAG_LINEAR_WORKING",
        RetouchCompositeFlags::LINEAR_WORKING.bits(),
    );
    push_u32(
        &mut out,
        "PM_RETOUCH_FLAG_QUANTIZE_F16",
        RetouchCompositeFlags::QUANTIZE_F16.bits(),
    );
    push_u32(
        &mut out,
        "PM_RETOUCH_FLAG_ROI_DISPATCH",
        RetouchCompositeFlags::ROI_DISPATCH.bits(),
    );
    push_u32(&mut out, "PM_RETOUCH_MODE_STANDARD", RetouchBlendModeCode::Standard as u32);
    push_u32(
        &mut out,
        "PM_RETOUCH_MODE_BLEMISH_MULTIHEAD",
        RetouchBlendModeCode::BlemishMultiHead as u32,
    );
    push_u32(
        &mut out,
        "PM_RETOUCH_MODE_BODY_MASK_080",
        RetouchBlendModeCode::BodyMask080 as u32,
    );
    push_u32(
        &mut out,
        "PM_RETOUCH_MODE_BODY_NEUTRAL_GRAY_SAT",
        RetouchBlendModeCode::BodyNeutralGraySat as u32,
    );
    push_u32(
        &mut out,
        "PM_RETOUCH_MODE_WOCAN_KEEP",
        RetouchBlendModeCode::WocanKeep as u32,
    );
    push_u32(&mut out, "PM_RETOUCH_MODE_SXB", RetouchBlendModeCode::Sxb as u32);
    push_u32(
        &mut out,
        "PM_RETOUCH_MODE_FLW_LEFT_RIGHT",
        RetouchBlendModeCode::FlwLeftRight as u32,
    );
    push_u32(
        &mut out,
        "PM_RETOUCH_MODE_QHQ_PROTECT",
        RetouchBlendModeCode::QhqProtect as u32,
    );
    push_u32(
        &mut out,
        "PM_RETOUCH_MODE_CLOTHES_TOP_BOTTOM",
        RetouchBlendModeCode::ClothesTopBottom as u32,
    );
    push_u32(
        &mut out,
        "PM_RETOUCH_MODE_LERP_ENDPOINT",
        RetouchBlendModeCode::LerpEndpoint as u32,
    );
    push_u32(
        &mut out,
        "PM_RETOUCH_MODE_MASK_SUPPORT_ONLY",
        RetouchBlendModeCode::MaskSupportOnly as u32,
    );
    push_u32(
        &mut out,
        "PM_RETOUCH_MODE_MAKEUP_SNAPSHOT",
        RetouchBlendModeCode::MakeupSnapshot as u32,
    );
    push_u32(
        &mut out,
        "PM_RETOUCH_MODE_MAKEUP_RESTORE",
        RetouchBlendModeCode::MakeupRestore as u32,
    );
    push_f32(&mut out, "PM_RETOUCH_MASK_ALPHA_NORM", retouch_constants::MASK_ALPHA_NORM);
    push_f32(
        &mut out,
        "PM_RETOUCH_MAKEUP_PROTECT_MAX",
        retouch_constants::MAKEUP_PROTECT_MAX,
    );
    let [red, green, blue] = retouch_constants::SXB_SHADOW_ABSORPTION;
    for (name, value) in [
        ("PM_RETOUCH_ROI_FEATHER_FRACTION", retouch_constants::ROI_FEATHER_FRACTION),
        ("PM_RETOUCH_ROI_FEATHER_MIN_PX", retouch_constants::ROI_FEATHER_MIN_PX),
        ("PM_RETOUCH_QHQ_PROTECT_MIN", retouch_constants::QHQ_PROTECT_MIN),
        ("PM_RETOUCH_QHQ_PROTECT_STRENGTH", retouch_constants::QHQ_PROTECT_STRENGTH),
        ("PM_RETOUCH_SXB_SHADOW_LUMA_START", retouch_constants::SXB_SHADOW_LUMA_START),
        ("PM_RETOUCH_SXB_SHADOW_LUMA_WIDTH", retouch_constants::SXB_SHADOW_LUMA_WIDTH),
        ("PM_RETOUCH_SXB_SHADOW_RED", red),
        ("PM_RETOUCH_SXB_SHADOW_GREEN", green),
        ("PM_RETOUCH_SXB_SHADOW_BLUE", blue),
        ("PM_RETOUCH_BLEMISH_CONFIDENCE_START", retouch_constants::BLEMISH_CONFIDENCE_START),
        ("PM_RETOUCH_BLEMISH_CONFIDENCE_WIDTH", retouch_constants::BLEMISH_CONFIDENCE_WIDTH),
        ("PM_RETOUCH_BLEMISH_MASK_START", retouch_constants::BLEMISH_MASK_START),
        ("PM_RETOUCH_BLEMISH_MASK_END", retouch_constants::BLEMISH_MASK_END),
    ] {
        push_f32(&mut out, name, value);
    }

    // 5. Keep-texture flags & constants
    push_u32(&mut out, "PM_KT_FLAG_HAS_MASK", RetouchKeepTextureFlags::HAS_MASK.bits());
    push_u32(&mut out, "PM_KT_FLAG_SOFTEN", RetouchKeepTextureFlags::SOFTEN.bits());
    push_u32(
        &mut out,
        "PM_KT_FLAG_LINEAR_WORKING",
        RetouchKeepTextureFlags::LINEAR_WORKING.bits(),
    );
    push_u32(
        &mut out,
        "PM_KT_FLAG_QUANTIZE_F16",
        RetouchKeepTextureFlags::QUANTIZE_F16.bits(),
    );
    push_f32(&mut out, "PM_KT_MASK_EPS", retouch_constants::KEEP_TEX_MASK_EPS);
    push_f32(&mut out, "PM_KT_WEIGHT_MAX", retouch_constants::KEEP_TEX_WEIGHT_MAX);
    push_f32(&mut out, "PM_KT_HF_CLAMP", retouch_constants::KEEP_TEX_HF_CLAMP);
    push_u32(&mut out, "PM_KT_BOX_RADIUS", retouch_constants::KEEP_TEX_BOX_RADIUS);

    // 6. Transfer-L3 flags & constants
    push_u32(
        &mut out,
        "PM_TRANSFER_L3_FLAG_CLEAN_NEIGHBORHOOD",
        TransferL3Flags::CLEAN_NEIGHBORHOOD.bits(),
    );
    push_u32(
        &mut out,
        "PM_TRANSFER_L3_FLAG_QUANTIZE_F16",
        TransferL3Flags::QUANTIZE_F16.bits(),
    );
    push_u32(&mut out, "PM_TRANSFER_L3_FLAG_L3_IS_U8", TransferL3Flags::L3_IS_U8.bits());
    push_f32(&mut out, "PM_TRANSFER_L3_EPS", retouch_constants::TRANSFER_L3_EPS);
    push_f32(
        &mut out,
        "PM_TRANSFER_L3_L2_DIFF_THRESHOLD",
        retouch_constants::TRANSFER_L3_L2_DIFF_THRESHOLD,
    );
    push_f32(
        &mut out,
        "PM_TRANSFER_L3_DESAT_FRAC",
        retouch_constants::TRANSFER_L3_DESAT_FRAC,
    );
    push_f32(
        &mut out,
        "PM_TRANSFER_L3_MAX_RATIO",
        retouch_constants::TRANSFER_L3_MAX_RATIO,
    );
    push_u32(&mut out, "PM_TRANSFER_L3_MIN_CLEAN_NB_EDGE", retouch_constants::TRANSFER_L3_MIN_CLEAN_NB_EDGE);
    for (name, value) in [
        ("PM_TRANSFER_L3_IDENTITY_EPS", retouch_constants::TRANSFER_L3_IDENTITY_EPS),
        ("PM_TRANSFER_L3_NB_CHANGE_DECAY", retouch_constants::TRANSFER_L3_NB_CHANGE_DECAY),
        ("PM_TRANSFER_L3_NB_COLOR_DECAY", retouch_constants::TRANSFER_L3_NB_COLOR_DECAY),
        ("PM_TRANSFER_L3_NB_RATIO_DECAY", retouch_constants::TRANSFER_L3_NB_RATIO_DECAY),
        ("PM_TRANSFER_L3_DOUBLE_LIFT_RATIO", retouch_constants::TRANSFER_L3_DOUBLE_LIFT_RATIO),
        ("PM_TRANSFER_L3_DOUBLE_LIFT_DIFF", retouch_constants::TRANSFER_L3_DOUBLE_LIFT_DIFF),
        ("PM_TRANSFER_L3_CENTER_CHANGE_MIN", retouch_constants::TRANSFER_L3_CENTER_CHANGE_MIN),
        ("PM_TRANSFER_L3_NEIGHBOR_CHANGE_MIN", retouch_constants::TRANSFER_L3_NEIGHBOR_CHANGE_MIN),
        ("PM_TRANSFER_L3_NB_WEIGHT_EPS", retouch_constants::TRANSFER_L3_NB_WEIGHT_EPS),
        ("PM_TRANSFER_L3_NB_WEIGHT_SUM_MIN", retouch_constants::TRANSFER_L3_NB_WEIGHT_SUM_MIN),
        ("PM_TRANSFER_L3_NB_WEIGHT_SUM_SPAN", retouch_constants::TRANSFER_L3_NB_WEIGHT_SUM_SPAN),
        ("PM_TRANSFER_L3_DIFF_SMOOTH_SPAN", retouch_constants::TRANSFER_L3_DIFF_SMOOTH_SPAN),
    ] {
        push_f32(&mut out, name, value);
    }

    // 7. Warp Mode B layout, ops, and protect flags
    push_u32(&mut out, "PM_WARP_ROWS_PER_FACE", warp_mode_b::ROWS_PER_FACE as u32);
    push_u32(&mut out, "PM_WARP_HEADER_ROWS", warp_mode_b::HEADER_ROWS as u32);
    push_u32(&mut out, "PM_WARP_MAX_OPS", warp_mode_b::MAX_OPS as u32);
    push_f32(&mut out, "PM_WARP_SENTINEL", warp_mode_b::SENTINEL);
    push_f32(
        &mut out,
        "PM_WARP_SENTINEL_THRESHOLD",
        warp_mode_b::SENTINEL_THRESHOLD,
    );
    push_f32(&mut out, "PM_WARP_OP_SCALE", warp_mode_b::OP_SCALE);
    push_f32(&mut out, "PM_WARP_OP_PUSH", warp_mode_b::OP_PUSH);
    push_f32(&mut out, "PM_WARP_OP_ROTATE", warp_mode_b::OP_ROTATE);
    push_f32(&mut out, "PM_WARP_OP_ANISO_SCALE", warp_mode_b::OP_ANISO_SCALE);
    push_f32(
        &mut out,
        "PM_WARP_PROTECT_ELLIPSE_INNER_R2",
        warp_mode_b::PROTECT_ELLIPSE_INNER_R2,
    );
    push_f32(
        &mut out,
        "PM_WARP_PROTECT_ELLIPSE_OUTER_R2",
        warp_mode_b::PROTECT_ELLIPSE_OUTER_R2,
    );
    push_f32(
        &mut out,
        "PM_WARP_PROTECT_SOFT_STRENGTH",
        warp_mode_b::PROTECT_SOFT_STRENGTH,
    );
    push_f32(&mut out, "PM_WARP_SCALE_CLAMP", warp_mode_b::SCALE_CLAMP);
    push_f32(&mut out, "PM_WARP_PUSH_UV_CLAMP", warp_mode_b::PUSH_UV_CLAMP);
    push_u32(&mut out, "PM_WARP_PROTECT_NONE", WarpProtectMask::NONE.bits());
    push_u32(&mut out, "PM_WARP_PROTECT_EYES", WarpProtectMask::EYES.bits());
    push_u32(&mut out, "PM_WARP_PROTECT_NOSE", WarpProtectMask::NOSE.bits());
    push_u32(&mut out, "PM_WARP_PROTECT_MOUTH", WarpProtectMask::MOUTH.bits());
    push_u32(&mut out, "PM_WARP_PROTECT_SOFT_65", WarpProtectMask::SOFT_65.bits());
    push_u32(&mut out, "PM_WARP_PROTECT_SEM_TEETH", WarpProtectMask::SEM_TEETH.bits());
    push_u32(&mut out, "PM_WARP_PROTECT_SEM_EYES", WarpProtectMask::SEM_EYES.bits());
    push_u32(&mut out, "PM_WARP_PROTECT_SEM_HEAD", WarpProtectMask::SEM_HEAD.bits());
    push_u32(&mut out, "PM_WARP_PROTECT_SEM_GLASSES", WarpProtectMask::SEM_GLASSES.bits());
    push_u32(&mut out, "PM_WARP_PROTECT_SEM_BROWS", WarpProtectMask::SEM_BROWS.bits());
    push_u32(&mut out, "PM_WARP_PROTECT_SEM_BG", WarpProtectMask::SEM_BG.bits());

    // 8. Lens backmap constants
    push_f32(&mut out, "PM_LENS_PERSPECTIVE_GAIN", lens_constants::PERSPECTIVE_GAIN);
    push_f32(&mut out, "PM_LENS_DISTORTION_GAIN", lens_constants::DISTORTION_GAIN);
    push_f32(&mut out, "PM_LENS_BARREL_SCALE_GAIN", lens_constants::BARREL_SCALE_GAIN);
    push_f32(&mut out, "PM_LENS_PERSP_DENOM_MIN", lens_constants::PERSP_DENOM_MIN);
    push_f32(&mut out, "PM_LENS_IDENTITY_EPS", lens_constants::IDENTITY_EPS);

    // 9. Luma weights
    push_vec3f(&mut out, "PM_REC601_LUMA", color_constants::REC601_LUMA);
    push_vec3f(&mut out, "PM_REC709_LUMA", color_constants::REC709_LUMA);

    out
}
