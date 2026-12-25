use super::features;
use anyhow::Result;

const REFERENCE_MANIFEST_SHA: &str =
    "035d899f36a0a9767e27366daa7d9a2d3e9ea283040e21ee65905b5deab8fe8f";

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
    FaceTexturedSmooth   => { key: "face_textured_smooth",   batch_v3: false, in_ch: 4, out_ch: 4, shape: (384, 320),   bytes: 13_421_706 },
    FaceNeutralGray      => { key: "face_neutral_gray",      batch_v3: false, in_ch: 3, out_ch: 3, shape: (832, 832),   bytes: 19_616_960 },
    FaceBlemishLegacy    => { key: "face_blemish_legacy",    batch_v3: true,  in_ch: 4, out_ch: 3, shape: (1024, 1024), bytes: 34_880_817 },
    FaceBlemish          => { key: "face_blemish",           batch_v3: true,  in_ch: 4, out_ch: 6, shape: (512, 512),   bytes: 27_636_076 },
    FaceSkinUnify        => { key: "face_skin_unify",        batch_v3: false, in_ch: 3, out_ch: 3, shape: (512, 512),   bytes: 19_616_960 },
    EyeRedness           => { key: "eye_redness",            batch_v3: false, in_ch: 3, out_ch: 3, shape: (256, 256),   bytes: 24_750_465 },
    BodyNeutralGray      => { key: "body_neutral_gray",      batch_v3: false, in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 22_413_725 },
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
    ArmpitFold           => { key: "armpit_fold",            batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 22_413_725 },
    FaceFeatureLighting  => { key: "face_feature_lighting",  batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    FaceContourLighting  => { key: "face_contour_lighting",  batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    TeethBlemish         => { key: "teeth_blemish",          batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    TeethEdge            => { key: "teeth_edge",             batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    HairFlyaway          => { key: "hair_flyaway",           batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 24_753_069 },
    HairSmooth           => { key: "hair_smooth",            batch_v3: false, in_ch: 4, out_ch: 4, shape: (448, 448),   bytes: 4_275_018 },
    HairGloss            => { key: "hair_gloss",             batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 38_241_135 },
    HairGray             => { key: "hair_gray",              batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 22_413_725 },
    HairPart             => { key: "hair_part",              batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    HairStrand           => { key: "hair_strand",            batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 24_753_069 },
    HairColPos           => { key: "hair_col_pos",           batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    HairColNeg           => { key: "hair_col_neg",           batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    ClothesWrinkleDetail => { key: "clothes_wrinkle_detail", batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 29_717_466 },
    ClothesWrinkleCoarse => { key: "clothes_wrinkle_coarse", batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 29_717_466 },
    FaceDeoil            => { key: "face_deoil",             batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 13_008_831 },
    HandVeins            => { key: "hand_veins",             batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 22_413_725 },
    HandNeutral          => { key: "hand_neutral",           batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 22_413_725 },
    GlassesGlare         => { key: "glasses_glare",          batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 24_753_069 },
    EyelidTape           => { key: "eyelid_tape",            batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 24_753_069 },
    EyeWhiten            => { key: "eye_whiten",             batch_v3: false, in_ch: 3, out_ch: 3, shape: (256, 256),   bytes: 24_750_465 },
    BodySkinUnify        => { key: "body_skin_unify",        batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 24_753_069 },
    FootVeins            => { key: "foot_veins",             batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 15_881_047 },
    StretchMarks         => { key: "stretch_marks",          batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 15_881_047 },
    TeethRepair          => { key: "teeth_repair",           batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 15_881_047 },
    EyelidEnhance        => { key: "eyelid_enhance",         batch_v3: true,  in_ch: 4, out_ch: 3, shape: (256, 256),   bytes: 24_753_069 },
    MakeupRemoval        => { key: "makeup_removal",         batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 24_753_069 },
    ClavicleEnhance      => { key: "clavicle_enhance",       batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 15_881_047 },
    Plump                => { key: "plump",                  batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 15_881_047 },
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
                id: "f10-tiera20k-3080-v31-polish-aligned142",
                model_sha256: "ac1857979c8d724594b7a98991552b41830931e528484ad5e011db19675a9cbc",
                report_sha256: "182d37382c3d09a86333e67332767deea72cf2b6461a7fc35d51ddfad393b8ff",
                reference_manifest_sha256: "",
                reference_signature: "",
                split_sha256: "",
                degree_field: "retouch_textured_smooth",
            },
            Self::FaceNeutralGray => RetouchIdentity {
                id: "pm-local-research-neutral-gray-strength100-10k-v4",
                model_sha256: "c0bfd412b96a303202a85de925e9f29ba0359dd5f2ac167973eee441e18fc627",
                report_sha256: "71c0507ab70d0043655a15ce8f0ab523f9fd0841df906aa5c77918fea019cdf7",
                reference_manifest_sha256: REFERENCE_MANIFEST_SHA,
                reference_signature: "b6d141edb92ef3b7e936cfdabae8592d331f80f722d5a2bb8cd7721edba966d5",
                split_sha256: "b5845e3a16ba6c7288f38e0ffc9feabe66943a1fe331d5e34bf13ed25496e35e",
                degree_field: "retouch_neutral_gray",
            },
            Self::FaceBlemishLegacy => RetouchIdentity {
                id: "pm-local-research-blemish-hd1024-rgbmask4-v2",
                model_sha256: "f6024d71318d9ebc51b955db8ccf88715551c4262dc447a565855b0f5bafedbd",
                report_sha256: "2dcd51ad6d260b09c07341e8df6628cf610505f3800c56852fc63cf487db9ddd",
                reference_manifest_sha256: "",
                reference_signature: "",
                split_sha256: "",
                degree_field: "retouch_blemish_legacy",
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
