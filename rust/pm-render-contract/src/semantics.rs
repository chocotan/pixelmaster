//! Canonical semantic channel indices, mask target addressing, and wire op/mode codes.
//!
//! Persisted edits and GPU buffers share these discriminants and channel
//! groupings across `pm-ai`, `pm-gpu-engine`, `pm-sdk`, and WGSL shaders.

use crate::{CUSTOM_MASK_SLOTS, LOCAL_ADJUSTMENT_SEMANTICS};

mod bank;
pub use bank::{Bank, BankWriter, SPARSE_CHANNELS};

/// Logical owners, including face-only and unassociated body slots.
pub const PERSON_SLOTS: usize = 50;
/// Width of the original interleaved page, independent of logical capacity.
pub const DENSE_SLOTS: usize = 4;

/// An index addresses a detection, not a page in the mask bank. Each consumer
/// must still resolve that index against the current photo before editing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ActiveFace {
    #[default]
    All,
    Index(u32),
}

impl TryFrom<f32> for ActiveFace {
    type Error = &'static str;

    fn try_from(value: f32) -> Result<Self, Self::Error> {
        if value == -1.0 {
            Ok(Self::All)
        } else if value.fract() == 0.0 && (0.0..PERSON_SLOTS as f32).contains(&value) {
            Ok(Self::Index(value as u32))
        } else {
            Err("activeFace must be -1 or an integer index 0..49")
        }
    }
}

impl ActiveFace {
    /// Encode only at the existing recipe or renderer boundary.
    #[inline]
    pub const fn as_recipe_value(self) -> f32 {
        match self {
            Self::All => -1.0,
            Self::Index(id) => id as f32,
        }
    }

    /// Only All is unscoped. A missing detection stays selected until resolved
    /// by the consumer, even if this photo has fewer faces.
    #[inline]
    pub const fn index(self) -> Option<usize> {
        match self {
            Self::All => None,
            Self::Index(id) => Some(id as usize),
        }
    }

    /// Unassociated body owners can participate only in the all-person scope.
    /// Callers that require facial landmarks must also verify the detection.
    #[inline]
    pub fn includes_owner(self, face_id: i32) -> bool {
        match self {
            Self::All => true,
            Self::Index(id) => u32::try_from(face_id) == Ok(id),
        }
    }
}

/// Number of semantic channels per person slot.
pub const SEMANTICS_PER_SLOT: usize = LOCAL_ADJUSTMENT_SEMANTICS;

/// Interleaved bytes per pixel in the canonical 4 × 17 semantic mask bank.
pub const BANK_STRIDE: usize = DENSE_SLOTS * SEMANTICS_PER_SLOT;

/// Accepted channel counts for `SidecarKind::LocalTone` (legacy banks plus canonical 68-channel).
pub const LEGACY_BANK_CHANNELS: [u16; 5] = [1, 20, 48, 60, 68];

/// Per-owner analysis ROI channels, NOT wire IDs or offsets into the 4 × 17 bank.
/// Left/right are anatomical sides. The analysis cache persists this exact order.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FineSemantic {
    LeftFoot = 0,
    LeftHand,
    LeftLowArm,
    LeftLowLeg,
    LeftShoe,
    LeftSock,
    LeftUpArm,
    LeftUpLeg,
    RightFoot,
    RightHand,
    RightLowArm,
    RightLowLeg,
    RightShoe,
    RightSock,
    RightUpArm,
    RightUpLeg,
    Torso,
    EyeGlasses,
    UpperCloth,
    LowerCloth,
    /// Hair coverage multiplied by the owner mask before face/hat promotion.
    BodyHairOwner,
}

impl FineSemantic {
    pub const COUNT: usize = Self::BodyHairOwner as usize + 1;
}

/// Stable ABI order inside each 17-channel slot of the 68-channel semantic bank.
/// New semantics must append so persisted indices preserve meaning.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LocalToneSemantic {
    WholePerson = 0,
    Clothes = 1,
    AllSkin = 2,
    FaceSkin = 3,
    BodySkin = 4,
    Hair = 5,
    Brows = 6,
    Eyes = 7,
    Lips = 8,
    Teeth = 9,
    /// Aggregate mouth coverage, including lips and teeth.
    Mouth = 10,
    Background = 11,
    AllFace = 12,
    NeckSkin = 13,
    /// Inner mouth only, excluding lips and teeth.
    OralCavity = 14,
    EyeWhite = 15,
    Iris = 16,
}

impl LocalToneSemantic {
    pub const PERSON_SLOTS: usize = PERSON_SLOTS;
    pub const SEMANTICS_PER_SLOT: usize = SEMANTICS_PER_SLOT;
    pub const BANK_STRIDE: usize = BANK_STRIDE;
    pub const LEGACY_BANK_CHANNELS: [u16; 5] = LEGACY_BANK_CHANNELS;

    pub const ALL: [Self; SEMANTICS_PER_SLOT] = [
        Self::WholePerson,
        Self::Clothes,
        Self::AllSkin,
        Self::FaceSkin,
        Self::BodySkin,
        Self::Hair,
        Self::Brows,
        Self::Eyes,
        Self::Lips,
        Self::Teeth,
        Self::Mouth,
        Self::Background,
        Self::AllFace,
        Self::NeckSkin,
        Self::OralCavity,
        Self::EyeWhite,
        Self::Iris,
    ];

    /// Logical channel. Use `Bank::byte` to translate it to a physical offset.
    #[inline]
    pub const fn channel_index(slot: usize, sem: Self) -> usize {
        slot * SEMANTICS_PER_SLOT + sem as usize
    }

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn as_usize(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::WholePerson),
            1 => Some(Self::Clothes),
            2 => Some(Self::AllSkin),
            3 => Some(Self::FaceSkin),
            4 => Some(Self::BodySkin),
            5 => Some(Self::Hair),
            6 => Some(Self::Brows),
            7 => Some(Self::Eyes),
            8 => Some(Self::Lips),
            9 => Some(Self::Teeth),
            10 => Some(Self::Mouth),
            11 => Some(Self::Background),
            12 => Some(Self::AllFace),
            13 => Some(Self::NeckSkin),
            14 => Some(Self::OralCavity),
            15 => Some(Self::EyeWhite),
            16 => Some(Self::Iris),
            _ => None,
        }
    }
}

/// Facial features protected during skin retouching and makeup protection.
pub const FACE_PROTECTION: [LocalToneSemantic; 8] = [
    LocalToneSemantic::Brows,
    LocalToneSemantic::Eyes,
    LocalToneSemantic::Lips,
    LocalToneSemantic::Teeth,
    LocalToneSemantic::Mouth,
    LocalToneSemantic::OralCavity,
    LocalToneSemantic::EyeWhite,
    LocalToneSemantic::Iris,
];

/// Complete face mask channels (face/neck skin + protected facial features) for AI Face Freeze.
pub const FACE_FREEZE: [LocalToneSemantic; 10] = [
    LocalToneSemantic::FaceSkin,
    LocalToneSemantic::NeckSkin,
    LocalToneSemantic::Brows,
    LocalToneSemantic::Eyes,
    LocalToneSemantic::Lips,
    LocalToneSemantic::Teeth,
    LocalToneSemantic::Mouth,
    LocalToneSemantic::OralCavity,
    LocalToneSemantic::EyeWhite,
    LocalToneSemantic::Iris,
];

/// Full 10-channel face exclusion set sampled when building hair-halo morphological masks (`mask_cache`).
/// Distinct from [`HAIR_HALO_GATE_EXCLUSION`] and [`HAIR_PERSON_HALO_GATE_EXCLUSION`]: do not merge.
pub const HAIR_HALO_SAMPLE_EXCLUSION: [LocalToneSemantic; 10] = [
    LocalToneSemantic::FaceSkin,
    LocalToneSemantic::AllFace,
    LocalToneSemantic::Brows,
    LocalToneSemantic::Eyes,
    LocalToneSemantic::Lips,
    LocalToneSemantic::Teeth,
    LocalToneSemantic::Mouth,
    LocalToneSemantic::OralCavity,
    LocalToneSemantic::EyeWhite,
    LocalToneSemantic::Iris,
];

/// 4-channel face exclusion set used by `MaskMode::HairHalo` scalar gating (`rois.rs`).
/// Distinct from [`HAIR_HALO_SAMPLE_EXCLUSION`] and [`HAIR_PERSON_HALO_GATE_EXCLUSION`]: do not merge.
pub const HAIR_HALO_GATE_EXCLUSION: [LocalToneSemantic; 4] = [
    LocalToneSemantic::FaceSkin,
    LocalToneSemantic::AllFace,
    LocalToneSemantic::Brows,
    LocalToneSemantic::Eyes,
];

/// 8-channel facial-organ exclusion set used by `MaskMode::HairPersonHalo` scalar gating (`rois.rs`):
/// preserves `FaceSkin`, `NeckSkin`, `BodySkin`, and `Clothes` inside `WholePerson` while strictly
/// protecting facial organs (aligned with [`FACE_PROTECTION`] and `build_hair_person_halo_mask_v2`).
pub const HAIR_PERSON_HALO_GATE_EXCLUSION: [LocalToneSemantic; 8] = FACE_PROTECTION;

/// Fine-semantic accessory exclusion set protected inside `MaskMode::HairPersonHalo`
/// (prevents erasing eyeglasses frames/lenses when cleaning person-surface stray hairs).
pub const HAIR_PERSON_HALO_FINE_EXCLUSION: [FineSemantic; 1] = [FineSemantic::EyeGlasses];

/// Channel count of the 4-channel RGBA8 portrait face mask sidecar.
pub const FACE_MASK_CHANNELS: usize = 4;

/// Apply a one-byte exclusion to the red skin coverage of a portrait or face HLF
/// plane. Other channels (body, ownership, detail, under-eye) stay byte-exact.
pub fn attenuate_face_skin(rgba: &mut [u8], exclusion: &[u8]) {
    assert_eq!(rgba.len(), exclusion.len() * FACE_MASK_CHANNELS);
    for (pixel, &m) in rgba.chunks_exact_mut(FACE_MASK_CHANNELS).zip(exclusion) {
        pixel[0] = ((u16::from(pixel[0]) * u16::from(255 - m) + 127) / 255) as u8;
    }
}

/// Channel layout of the RGBA8 portrait face mask sidecar (`[skin, protection, body, under_eye]`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FaceMaskChannel {
    FaceSkinAndNeck = 0,
    Protection = 1,
    BodySkin = 2,
    UnderEyePouch = 3,
}

impl FaceMaskChannel {
    pub const COUNT: usize = FACE_MASK_CHANNELS;

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn as_usize(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::FaceSkinAndNeck),
            1 => Some(Self::Protection),
            2 => Some(Self::BodySkin),
            3 => Some(Self::UnderEyePouch),
            _ => None,
        }
    }
}

/// Face selection coverage stored in [`FaceMaskChannel::FaceSkinAndNeck`] (`max(FaceSkin, NeckSkin)`).
///
/// Used when building the RGBA8 portrait mask and resolving active-face slot membership.
/// Distinct from [`body_unification_coverage`].
#[inline]
pub fn face_selection_coverage(face_skin: u8, neck_skin: u8) -> u8 {
    face_skin.max(neck_skin)
}

/// Body-skin unification coverage (`max(BodySkin, NeckSkin)`).
///
/// Used by body unification statistics and shaders (`s3_unification.wgsl`).
/// Distinct from [`face_selection_coverage`].
#[inline]
pub fn body_unification_coverage(body_skin: u8, neck_skin: u8) -> u8 {
    body_skin.max(neck_skin)
}

/// Logical local-adjustment / overlay mask target bridging the two distinct wire numberings:
/// - Local adjustment wire IDs (`1..=38`): `1=AllPeople, 2=Background, 3..=6=PersonSlot(0..=3), 7..=38=Custom(0..=31)`.
/// - Overlay / custom-mask semantic IDs (`0..=51`): `0=AllPeople, 1=Background, 2..=51=PersonSlot(0..=49)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LocalMaskTarget {
    AllPeople,
    Background,
    /// Logical owner index in `0..PERSON_SLOTS`.
    PersonSlot(u8),
    /// Custom mask slot index in `0..CUSTOM_MASK_SLOTS` (`0..=31`).
    Custom(u8),
}

impl LocalMaskTarget {
    /// Decode a local-adjustment wire mask ID (`1..=38`).
    #[inline]
    pub const fn from_wire_id(id: u8) -> Option<Self> {
        match id {
            1 => Some(Self::AllPeople),
            2 => Some(Self::Background),
            3..=6 => Some(Self::PersonSlot(id - 3)),
            7..=38 if ((id - 7) as usize) < CUSTOM_MASK_SLOTS => Some(Self::Custom(id - 7)),
            _ => None,
        }
    }

    /// Encode to a checked local-adjustment wire mask ID (`1..=38`).
    #[inline]
    pub const fn to_wire_id(self) -> Option<u8> {
        match self {
            Self::AllPeople => Some(1),
            Self::Background => Some(2),
            Self::PersonSlot(slot) if (slot as usize) < DENSE_SLOTS => Some(3 + slot),
            Self::Custom(slot) if (slot as usize) < CUSTOM_MASK_SLOTS => Some(7 + slot),
            Self::PersonSlot(_) | Self::Custom(_) => None,
        }
    }

    /// Decode an overlay / semantic-geometry mask ID (`0..=51`, bounded by `PERSON_SLOTS + 2`).
    #[inline]
    pub const fn from_overlay_id(id: u8) -> Option<Self> {
        if (id as usize) >= PERSON_SLOTS + 2 {
            return None;
        }
        match id {
            0 => Some(Self::AllPeople),
            1 => Some(Self::Background),
            _ => Some(Self::PersonSlot(id - 2)),
        }
    }

    /// Encode to a checked overlay / semantic-geometry mask ID (`0..=51`).
    /// Returns `None` for `Custom` targets and out-of-range person slots.
    #[inline]
    pub const fn to_overlay_id(self) -> Option<u8> {
        match self {
            Self::AllPeople => Some(0),
            Self::Background => Some(1),
            Self::PersonSlot(slot) if (slot as usize) < PERSON_SLOTS => Some(2 + slot),
            Self::PersonSlot(_) | Self::Custom(_) => None,
        }
    }

    /// Validate a local-adjustment wire semantic ID (`0..17`) for this target.
    ///
    /// Wire records (`crate::local_adjustment_record`) allow any semantic (`0..17`) for
    /// `AllPeople` and `PersonSlot(0..=3)`, and strictly require `semantic_id == 0` for
    /// `Background` and `Custom(0..=31)`. Distinct from [`Self::validate_overlay_semantic`].
    #[inline]
    pub const fn validate_wire_semantic(self, semantic_id: u8) -> Option<LocalToneSemantic> {
        match self {
            Self::AllPeople => LocalToneSemantic::from_u8(semantic_id),
            Self::PersonSlot(slot) if (slot as usize) < PERSON_SLOTS => {
                LocalToneSemantic::from_u8(semantic_id)
            }
            Self::Background => {
                if semantic_id == 0 {
                    Some(LocalToneSemantic::WholePerson)
                } else {
                    None
                }
            }
            Self::Custom(slot) if (slot as usize) < CUSTOM_MASK_SLOTS => {
                if semantic_id == 0 {
                    Some(LocalToneSemantic::WholePerson)
                } else {
                    None
                }
            }
            Self::PersonSlot(_) | Self::Custom(_) => None,
        }
    }

    /// Checked boundary conversion for a local-adjustment wire `(wire_id, semantic_id)` pair.
    #[inline]
    pub const fn from_wire_pair(wire_id: u8, semantic_id: u8) -> Option<(Self, LocalToneSemantic)> {
        match Self::from_wire_id(wire_id) {
            Some(target) => match target.validate_wire_semantic(semantic_id) {
                Some(semantic) => Some((target, semantic)),
                None => None,
            },
            None => None,
        }
    }

    /// Validate and resolve an overlay semantic ID (`0..17`) for this target.
    ///
    /// Preserves the overlay domain rule where `Background` (`overlay_id = 1`) accepts either
    /// default channel `0` or explicit `LocalToneSemantic::Background` (`11`) and resolves both
    /// to `LocalToneSemantic::Background`, whereas `Custom` targets are not valid overlay targets.
    /// Distinct from [`Self::validate_wire_semantic`].
    #[inline]
    pub const fn validate_overlay_semantic(self, semantic_id: u8) -> Option<LocalToneSemantic> {
        match self {
            Self::AllPeople => LocalToneSemantic::from_u8(semantic_id),
            Self::Background => {
                if semantic_id == 0 || semantic_id == LocalToneSemantic::Background.as_u8() {
                    Some(LocalToneSemantic::Background)
                } else {
                    None
                }
            }
            Self::PersonSlot(slot) if (slot as usize) < PERSON_SLOTS => {
                LocalToneSemantic::from_u8(semantic_id)
            }
            Self::PersonSlot(_) | Self::Custom(_) => None,
        }
    }

    /// Checked boundary conversion for an overlay `(overlay_id, semantic_id)` pair.
    #[inline]
    pub const fn from_overlay_pair(
        overlay_id: u8,
        semantic_id: u8,
    ) -> Option<(Self, LocalToneSemantic)> {
        match Self::from_overlay_id(overlay_id) {
            Some(target) => match target.validate_overlay_semantic(semantic_id) {
                Some(semantic) => Some((target, semantic)),
                None => None,
            },
            None => None,
        }
    }
}

/// Wire mode discriminant for [`crate::RemoveOperation::mode`] (`0..=4`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RemoveMode {
    /// Resolved automatic heal (`0`).
    Remove = 0,
    /// Manual heal (`1`).
    Heal = 1,
    /// Clone stamp (`2`).
    Clone = 2,
    /// Red-eye repair (`3`).
    RedEye = 3,
    /// Pet-eye repair (`4`).
    PetEye = 4,
}

impl RemoveMode {
    pub const MAX_WIRE_ID: u8 = 4;

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Remove),
            1 => Some(Self::Heal),
            2 => Some(Self::Clone),
            3 => Some(Self::RedEye),
            4 => Some(Self::PetEye),
            _ => None,
        }
    }

    #[inline]
    pub const fn requires_eye_repair(self) -> bool {
        matches!(self, Self::RedEye | Self::PetEye)
    }
}

/// Packed control operation discriminant written to custom-mask record slot `r[1]`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CustomMaskOpCode {
    Add = 0,
    Subtract = 1,
    Intersect = 2,
}

impl CustomMaskOpCode {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn as_f32(self) -> f32 {
        self as u8 as f32
    }

    #[inline]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Add),
            1 => Some(Self::Subtract),
            2 => Some(Self::Intersect),
            _ => None,
        }
    }
}

/// Packed control geometry-kind discriminant written to custom-mask record slot `r[0]`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CustomMaskKindCode {
    Brush = 0,
    Linear = 1,
    Radial = 2,
    LuminanceRange = 3,
    ColorRange = 4,
    Semantic = 5,
    InvertPrevious = 6,
    RotatedRadial = 7,
    Raster = 8,
}

impl CustomMaskKindCode {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn as_f32(self) -> f32 {
        self as u8 as f32
    }

    #[inline]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Brush),
            1 => Some(Self::Linear),
            2 => Some(Self::Radial),
            3 => Some(Self::LuminanceRange),
            4 => Some(Self::ColorRange),
            5 => Some(Self::Semantic),
            6 => Some(Self::InvertPrevious),
            7 => Some(Self::RotatedRadial),
            8 => Some(Self::Raster),
            _ => None,
        }
    }
}

/// Which HLF pipeline instance a region belongs to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum HlfRegionKind {
    /// Per-face pure `FaceSkin` ROI.
    #[default]
    Face,
    /// Per-person body-skin ROI (`FaceSkin`/`AllFace`, hair, and clothes excluded).
    Body,
}

/// `face_area_pct` sentinel for Body regions without any detected face (`detailScale = 1.0`).
pub const HLF_NO_FACE_AREA_PCT: f32 = -1.0;

/// Per-person High/Low Frequency (HLF) smoothing region metadata in normalized source coordinates.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FaceHlfRegion {
    /// Per-person 1.125x-expanded ROI in normalized source coordinates `[x0, y0, x1, y1]` in `[0, 1]`.
    pub roi_norm: [f32; 4],
    /// Full-resolution source ROI long side in pixels (`max(full_roi_w, full_roi_h)`).
    pub full_roi_side: u32,
    /// Single-face detection bounding-box area as a percentage of full source image area (`0..=100`).
    /// Body regions without a face use [`HLF_NO_FACE_AREA_PCT`].
    pub face_area_pct: f32,
    /// Face or Body pipeline instance.
    #[serde(default)]
    pub kind: HlfRegionKind,
}

impl FaceHlfRegion {
    /// Exact bit-key representation suitable for hashing and cache invalidation.
    #[inline]
    pub fn key_bits(&self) -> ([u32; 4], u32, u32, HlfRegionKind) {
        (
            self.roi_norm.map(f32::to_bits),
            self.full_roi_side,
            self.face_area_pct.to_bits(),
            self.kind,
        )
    }

    /// Returns `true` when ROI coordinates, full side, and area percentage are finite and in range.
    #[inline]
    pub fn is_valid(&self) -> bool {
        let area_ok = (0.0..=100.0).contains(&self.face_area_pct)
            || (self.kind == HlfRegionKind::Body && self.face_area_pct == HLF_NO_FACE_AREA_PCT);
        self.roi_norm.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v))
            && self.roi_norm[2] > self.roi_norm[0]
            && self.roi_norm[3] > self.roi_norm[1]
            && self.full_roi_side > 0
            && area_ok
    }
}
