use super::features;
use anyhow::Result;

/// Declarative static specification for a fixed retouch model preset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetouchPresetDescriptor {
    pub key: &'static str,
    pub is_batch_masked_v3: bool,
    pub input_channels: u8,
    pub output_channels: u8,
    pub canonical_shape: (u32, u32),
    pub default_bytes: u64,
}

macro_rules! define_retouch_presets {
    ($(
        $variant:ident => {
            key: $key:literal,
            batch_v3: $batch_v3:literal,
            in_ch: $in_ch:literal,
            out_ch: $out_ch:literal,
            shape: ($h:literal, $w:literal),
            bytes: $bytes:literal $(,)?
        }
    ),* $(,)?) => {
        #[repr(u8)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum RetouchPreset {
            $($variant,)*
        }

        const ALL_PRESETS: &[RetouchPreset] = &[
            $(RetouchPreset::$variant,)*
        ];

        const PRESET_COUNT: usize = ALL_PRESETS.len();

        const PRESET_SPECS: [RetouchPresetDescriptor; PRESET_COUNT] = [
            $(RetouchPresetDescriptor {
                key: $key,
                is_batch_masked_v3: $batch_v3,
                input_channels: $in_ch,
                output_channels: $out_ch,
                canonical_shape: ($h, $w),
                default_bytes: $bytes,
            },)*
        ];
    };
}

define_retouch_presets! {
    FaceTexturedSmooth   => { key: "face_textured_smooth",   batch_v3: false, in_ch: 4, out_ch: 4, shape: (384, 320),   bytes: 11_433_147 },
    FaceNeutralGrayFlat  => { key: "face_neutral_gray_flat", batch_v3: false, in_ch: 3, out_ch: 4, shape: (768, 768),   bytes: 10_507_802 },
    FaceNeutralGrayStereo => { key: "face_neutral_gray_stereo", batch_v3: false, in_ch: 3, out_ch: 5, shape: (768, 768), bytes: 10_511_209 },
    FaceBlemish          => { key: "face_blemish",           batch_v3: true,  in_ch: 4, out_ch: 6, shape: (512, 512),   bytes: 17_491_899 },
    FaceSkinUnify        => { key: "face_skin_unify",        batch_v3: false, in_ch: 3, out_ch: 3, shape: (768, 768),   bytes: 10_563_620 },
    EyeRedness           => { key: "eye_redness",            batch_v3: false, in_ch: 3, out_ch: 3, shape: (256, 256),   bytes: 24_750_465 },
    BodyNeutralGray      => { key: "body_neutral_gray",      batch_v3: false, in_ch: 4, out_ch: 4, shape: (768, 768),   bytes: 10_491_941 },
    BodyHLSmooth         => { key: "body_hlsmooth",          batch_v3: false, in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 22_413_725 },
    FaceWrinkles         => { key: "face_wrinkles",          batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 10_514_378 },
    BodyBlemish          => { key: "body_blemish",           batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    BodyBlemishDeep      => { key: "body_blemish_deep",      batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    FaceMole             => { key: "face_mole",              batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    EyeDarkCircles       => { key: "eye_dark_circles",       batch_v3: true,  in_ch: 4, out_ch: 3, shape: (384, 384),   bytes: 34_880_817 },
    EyeBag               => { key: "eye_bag",                batch_v3: false, in_ch: 3, out_ch: 4, shape: (384, 512),   bytes: 10_515_134 },
    EyeAegyosalRemove    => { key: "eye_aegyosal_remove",    batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    LipWrinkles          => { key: "lip_wrinkles",           batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 24_154_392 },
    BeardShadow          => { key: "beard_shadow",           batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 22_413_725 },
    BeardStubble         => { key: "beard_stubble",          batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 22_413_725 },
    NeckWrinkles         => { key: "neck_wrinkles",          batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 10_520_270 },
    DoubleChin           => { key: "double_chin",            batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 10_861_018 },
    ArmpitFold           => { key: "armpit_fold",            batch_v3: true,  in_ch: 4, out_ch: 4, shape: (512, 512),   bytes: 10_643_735 },
    FaceFeatureLighting  => { key: "face_feature_lighting",  batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    FaceContourLighting  => { key: "face_contour_lighting",  batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    TeethBlemish         => { key: "teeth_blemish",          batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 10_514_034 },
    TeethEdge            => { key: "teeth_edge",             batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 5_941_105 },
    HairFlyaway          => { key: "hair_flyaway",           batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 24_753_069 },
    HairSmooth           => { key: "hair_smooth",            batch_v3: false, in_ch: 4, out_ch: 4, shape: (448, 448),   bytes: 4_275_018 },
    HairGloss            => { key: "hair_gloss",             batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 2_713_772 },
    HairGray             => { key: "hair_gray",              batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 3_420_085 },
    HairPart             => { key: "hair_part",              batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    HairStrand           => { key: "hair_strand",            batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 24_753_069 },
    HairColPos           => { key: "hair_col_pos",           batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    HairColNeg           => { key: "hair_col_neg",           batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    ClothesWrinkleGuide  => { key: "clothes_wrinkle_guide",  batch_v3: false, in_ch: 4, out_ch: 4, shape: (512, 512),   bytes: 24_253_922 },
    FaceDeoil            => { key: "face_deoil",             batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 13_008_831 },
    HandVeins            => { key: "hand_veins",             batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 22_413_725 },
    HandNeutral          => { key: "hand_neutral",           batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 22_413_725 },
    GlassesGlare         => { key: "glasses_glare",          batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 17_604_263 },
    EyelidTape           => { key: "eyelid_tape",            batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 24_753_069 },
    EyeWhiten            => { key: "eye_whiten",             batch_v3: false, in_ch: 3, out_ch: 3, shape: (256, 256),   bytes: 24_750_465 },
    BodySkinUnify        => { key: "body_skin_unify",        batch_v3: true,  in_ch: 4, out_ch: 10, shape: (512, 512),  bytes: 22_827_807 },
    FootVeins            => { key: "foot_veins",             batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 15_881_047 },
    StretchMarks         => { key: "stretch_marks",          batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 15_881_047 },
    TeethRepair          => { key: "teeth_repair",           batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 15_881_047 },
    EyelidEnhance        => { key: "eyelid_enhance",         batch_v3: true,  in_ch: 4, out_ch: 3, shape: (256, 256),   bytes: 10_410_709 },
    MakeupRemoval        => { key: "makeup_removal",         batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 24_753_069 },
    ClavicleEnhance      => { key: "clavicle_enhance",       batch_v3: true,  in_ch: 4, out_ch: 4, shape: (768, 768),   bytes: 10_492_308 },
    Plump                => { key: "plump",                  batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 7_379_477 },
    JawlineEnhance       => { key: "jawline_enhance",        batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 15_881_047 },
    TattooRemove         => { key: "tattoo_remove",          batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 15_881_047 },
    EyeAegyosalSeg       => { key: "eye_aegyosal_seg",       batch_v3: false, in_ch: 3, out_ch: 1, shape: (128, 384),   bytes: 21_769_581 },
}

impl RetouchPreset {
    #[inline]
    pub(crate) const fn descriptor(self) -> &'static RetouchPresetDescriptor {
        &PRESET_SPECS[self as usize]
    }

    pub fn parse(value: &str) -> Result<Self> {
        PRESET_SPECS
            .iter()
            .position(|spec| spec.key == value)
            .map(|idx| ALL_PRESETS[idx])
            .ok_or_else(|| anyhow::anyhow!("unsupported fixed retouch preset: {value}"))
    }

    #[inline]
    pub const fn key(self) -> &'static str {
        self.descriptor().key
    }

    #[inline]
    pub const fn is_batch_masked_v3(self) -> bool {
        self.descriptor().is_batch_masked_v3
    }

    #[inline]
    pub const fn supports_teeth_strip(self) -> bool {
        matches!(self, Self::TeethBlemish | Self::TeethEdge)
    }

    #[inline]
    pub const fn input_channels(self) -> usize {
        self.descriptor().input_channels as usize
    }

    #[inline]
    pub const fn output_channels(self) -> usize {
        self.descriptor().output_channels as usize
    }

    #[inline]
    pub const fn model_bytes(self) -> u64 {
        self.descriptor().default_bytes
    }

    #[inline]
    pub const fn canonical_shape(self) -> (usize, usize) {
        let (h, w) = self.descriptor().canonical_shape;
        (h as usize, w as usize)
    }

    pub fn identity(self) -> RetouchIdentity {
        match self {
            Self::FaceTexturedSmooth => RetouchIdentity {
                id: "v4-resunet-fp32-final",
                model_sha256: "bdd00f8cbc5ed8d025bfd16d3666e4820cf739ab82e2ca2d531fb98eda46c16a",
                report_sha256: "bf2081d908ebc9de8aa347b046245a5f8c23f9f33f4baf212fb0cd5470211420",
                reference_manifest_sha256: "",
                reference_signature: "",
                split_sha256: "",
                degree_field: "retouch_textured_smooth",
            },
            Self::FaceNeutralGrayFlat | Self::FaceNeutralGrayStereo => RetouchIdentity {
                id: match self {
                    Self::FaceNeutralGrayFlat => "pm-skin-db-v2-flat-768",
                    _ => "pm-skin-db-v2-stereo-768",
                },
                model_sha256: "",
                report_sha256: "",
                reference_manifest_sha256: "",
                reference_signature: "",
                split_sha256: "",
                degree_field: match self {
                    Self::FaceNeutralGrayFlat => "retouch_neutral_gray",
                    _ => "neutral_gray_stereoscopic",
                },
            },
            Self::ClothesWrinkleGuide => RetouchIdentity {
                id: "pm-clothes-wrinkle-1to1-pair",
                model_sha256: "",
                report_sha256: "",
                reference_manifest_sha256: "",
                reference_signature: "",
                split_sha256: "",
                degree_field: "retouch_clothes_coarse",
            },
            Self::EyeBag | Self::EyeAegyosalSeg => RetouchIdentity {
                id: match self {
                    Self::EyeBag => "pm-eye-bag-v41-dual-head",
                    _ => "pm-eye-aegyosal-seg-v4",
                },
                model_sha256: "",
                report_sha256: "",
                reference_manifest_sha256: "",
                reference_signature: "",
                split_sha256: "",
                degree_field: "retouch_eye_bag",
            },
            _ => features::identity(self),
        }
    }
}

/// Fixed artifact identity, separate from any commercial model approval.
#[derive(Clone, Copy, Debug)]
pub struct RetouchIdentity {
    pub id: &'static str,
    pub model_sha256: &'static str,
    pub report_sha256: &'static str,
    pub reference_manifest_sha256: &'static str,
    pub reference_signature: &'static str,
    pub split_sha256: &'static str,
    pub degree_field: &'static str,
}
