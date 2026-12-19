//! 7.3 display-domain makeup presets. Reference order keys are immutable.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FilterType {
    Normal,
    Multiply,
    SoftLight,
    Lighten,
    Screen,
    Overlay,
    ColorBurn,
    VividLight,
    Darken,
    HardLight,
    ColorDodge,
    Color,
    LinearLight,
    Add,
    PinLight,
}

impl TryFrom<i32> for FilterType {
    type Error = String;

    fn try_from(id: i32) -> Result<Self, Self::Error> {
        Ok(match id {
            10 | 40 => Self::Normal,
            11 | 41 => Self::Multiply,
            12 | 42 => Self::SoftLight,
            13 | 43 => Self::Lighten,
            14 | 44 => Self::Screen,
            15 | 45 => Self::Overlay,
            16 | 46 => Self::ColorBurn,
            17 | 47 => Self::VividLight,
            18 | 48 => Self::Darken,
            19 | 49 => Self::HardLight,
            20 | 50 => Self::ColorDodge,
            21 | 51 => Self::Color,
            22 | 52 => Self::LinearLight,
            23 | 53 => Self::Add,
            54 => Self::PinLight,
            _ => return Err(format!("unsupported makeup FilterType {id}")),
        })
    }
}

pub const REFERENCE_NORDER_MAKEUP_ENHANCE: u32 = 80_013_000;
pub const REFERENCE_NORDER_BRONZER: u32 = 80_014_000;
pub const REFERENCE_NORDER_BLUSHER: u32 = 80_015_000;
pub const REFERENCE_NORDER_EYE_PUPIL: u32 = 80_016_000;
pub const REFERENCE_NORDER_EYE_CATCH_LIGHT: u32 = 80_017_000;
pub const REFERENCE_NORDER_IRIS_EDITING_RED_MASK: u32 = 80_018_000;
pub const REFERENCE_NORDER_EYE_MAKEUP: u32 = 80_019_000;
pub const REFERENCE_NORDER_SILKWORM: u32 = 80_020_000;
pub const REFERENCE_NORDER_EYE_LINER: u32 = 80_021_000;
pub const REFERENCE_NORDER_EYELASH: u32 = 80_022_000;
pub const REFERENCE_NORDER_EYEBROW: u32 = 80_023_000;
pub const REFERENCE_NORDER_LIPSTICK: u32 = 80_024_000;
pub const REFERENCE_NORDER_FACIAL_DECORATION: u32 = 80_025_000;
pub const REFERENCE_NORDER_CONTOUR: u32 = 80_026_000;
pub const REFERENCE_NORDER_FACE_STEREO: u32 = 80_027_000;

/// PM explicitly orders 6.7 catchlight before 7.3 contacts, reversing the reference pair.
pub const ORDER_POLICY: &str = "pm_specified_eyelight_first_v1";
pub const PM_SEQUENCE: [u32; 15] = [
    REFERENCE_NORDER_MAKEUP_ENHANCE,
    REFERENCE_NORDER_BRONZER,
    REFERENCE_NORDER_BLUSHER,
    REFERENCE_NORDER_EYE_CATCH_LIGHT,
    REFERENCE_NORDER_EYE_PUPIL,
    REFERENCE_NORDER_IRIS_EDITING_RED_MASK, // external, conditional
    REFERENCE_NORDER_EYE_MAKEUP,
    REFERENCE_NORDER_SILKWORM,
    REFERENCE_NORDER_EYE_LINER,
    REFERENCE_NORDER_EYELASH,
    REFERENCE_NORDER_EYEBROW,
    REFERENCE_NORDER_LIPSTICK,
    REFERENCE_NORDER_FACIAL_DECORATION,
    REFERENCE_NORDER_CONTOUR,
    REFERENCE_NORDER_FACE_STEREO,
];

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum OverrideState<T> {
    #[default]
    Unset,
    None,
    Preset(T),
}

impl<T> OverrideState<T> {
    /// Only an untouched selector inherits the theme child, even at zero degree.
    pub fn resolve(self, theme_child: Option<T>) -> Option<T> {
        match self {
            Self::Unset => theme_child,
            Self::None => None,
            Self::Preset(value) => Some(value),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(u8)]
pub enum LipFinish {
    Matte = 0,
    #[default]
    Satin = 1,
    Creamy = 2,
    Glossy = 3,
    Shimmer = 4,
}

pub const MATTE_SHADE_CAPS: [u8; 13] = [65, 80, 100, 100, 85, 75, 75, 75, 90, 78, 65, 90, 85];

impl LipFinish {
    /// One-based catalogue shade (not the legacy swatch index); degree is in percent.
    pub fn clamp_degree(self, shade: usize, degree: f32) -> Option<f32> {
        let &matte_cap = MATTE_SHADE_CAPS.get(shade.checked_sub(1)?)?;
        let cap = if self == Self::Matte { matte_cap } else { 100 };
        degree
            .is_finite()
            .then(|| degree.clamp(0.0, f32::from(cap)))
    }
}
