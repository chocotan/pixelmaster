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
    Textured         => { key: "textured",          batch_v3: false, in_ch: 3, out_ch: 3, shape: (832, 832),   bytes: 19_616_960 },
    NeutralGray      => { key: "neutral_gray",      batch_v3: false, in_ch: 3, out_ch: 3, shape: (832, 832),   bytes: 19_616_960 },
    Blemish          => { key: "blemish",           batch_v3: true,  in_ch: 4, out_ch: 3, shape: (1024, 1024), bytes: 34_880_817 },
    BlemishMultiHead => { key: "blemish_multihead", batch_v3: true,  in_ch: 4, out_ch: 6, shape: (512, 512),   bytes: 27_636_076 },
    FaceSkinUnify    => { key: "face_skin_unify",   batch_v3: false, in_ch: 3, out_ch: 3, shape: (512, 512),   bytes: 19_616_960 },
    EyeHxs           => { key: "eye_hxs",           batch_v3: false, in_ch: 3, out_ch: 3, shape: (256, 256),   bytes: 24_750_465 },
    BodyNeutralGray  => { key: "body_neutral_gray", batch_v3: false, in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 22_413_725 },
    BodyHLSmooth     => { key: "body_hlsmooth",     batch_v3: false, in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 22_413_725 },
    Flw              => { key: "flw",               batch_v3: false, in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 34_880_817 },
    BodyBlemish      => { key: "body_blemish",      batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    BodyBlemishDeep  => { key: "body_blemish_deep", batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    Quzhi            => { key: "quzhi",             batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    Ttw              => { key: "ttw",               batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    Yzw              => { key: "yzw",               batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    Hyq              => { key: "hyq",               batch_v3: true,  in_ch: 4, out_ch: 3, shape: (384, 384),   bytes: 34_880_817 },
    Qyd              => { key: "qyd",               batch_v3: true,  in_ch: 4, out_ch: 3, shape: (384, 384),   bytes: 22_413_725 },
    Qwc              => { key: "qwc",               batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    Cw               => { key: "cw",                batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 22_413_725 },
    Mow              => { key: "mow",               batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    Czw              => { key: "czw",               batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    Qhq              => { key: "qhq",               batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 22_413_725 },
    Qhz              => { key: "qhz",               batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 22_413_725 },
    Jw               => { key: "jw",                batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 24_753_859 },
    Sxb              => { key: "sxb",               batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 22_413_725 },
    Furu             => { key: "furu",              batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 22_413_725 },
    Wg               => { key: "wg",                batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    Lk               => { key: "lk",                batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    Ycxc             => { key: "ycxc",              batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    Ycby             => { key: "ycby",              batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    Qsf              => { key: "qsf",               batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 24_753_069 },
    HairSmooth       => { key: "hair_smooth",       batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    HairGloss        => { key: "hair_gloss",        batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 38_241_135 },
    HairGray         => { key: "hair_gray",         batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 22_413_725 },
    HairPart         => { key: "hair_part",         batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    HairStrand       => { key: "hair_strand",       batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 24_753_069 },
    HairColPos       => { key: "hair_col_pos",      batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    HairColNeg       => { key: "hair_col_neg",      batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    ClothesDetail    => { key: "clothes_detail",    batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 29_717_466 },
    ClothesCoarse    => { key: "clothes_coarse",    batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 29_717_466 },
    Qyg              => { key: "qyg",               batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 34_880_817 },
    HandVeins        => { key: "hand_veins",        batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 22_413_725 },
    HandNeutral      => { key: "hand_neutral",      batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 22_413_725 },
    Bbw              => { key: "bbw",               batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    Ljw              => { key: "ljw",               batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    Zzw              => { key: "zzw",               batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 19_620_795 },
    Yjfg             => { key: "yjfg",              batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 24_753_069 },
    Sypt             => { key: "sypt",              batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 24_753_069 },
    EyeWhiten        => { key: "eye_whiten",        batch_v3: false, in_ch: 3, out_ch: 3, shape: (256, 256),   bytes: 24_750_465 },
    BodySkinUnify    => { key: "body_skin_unify",   batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 24_753_069 },
    FootVeins        => { key: "foot_veins",        batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 15_881_047 },
    StretchMarks     => { key: "stretch_marks",     batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 15_881_047 },
    ToothRepair      => { key: "tooth_repair",      batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 15_881_047 },
    EyelidGen        => { key: "eyelid_gen",        batch_v3: true,  in_ch: 4, out_ch: 3, shape: (256, 256),   bytes: 24_753_069 },
    MakeupRemoval    => { key: "makeup_removal",    batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 24_753_069 },
    ClavicleEnhance  => { key: "clavicle_enhance",  batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 15_881_047 },
    Plump            => { key: "plump",             batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 15_881_047 },
    JawlineEnhance   => { key: "jawline_enhance",   batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 15_881_047 },
    TattooRemove     => { key: "tattoo_remove",     batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 15_881_047 },
    WrinklesV2       => { key: "wrinkles_v2",       batch_v3: true,  in_ch: 4, out_ch: 3, shape: (512, 512),   bytes: 24_753_859 },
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
            Self::Textured => RetouchIdentity {
                id: "pm-local-research-textured-strength100-10k-v4",
                model_sha256: "38bb20c2473301643372fc1db9db8410e0a10d4dc06357040becbf0396b48816",
                report_sha256: "3b9078735d6657372c8caee8a277b2f1e79e72a15de67350a309a4020da604be",
                reference_manifest_sha256: REFERENCE_MANIFEST_SHA,
                reference_signature: "6c2dbc3359106e7f52b3afe673998cca98f0d05c710bc19a48968b66d7e4dad5",
                split_sha256: "53dc894f0d0586a181efd83e496f42d66d43c5f0622fe12740a20ea97f5c9ec6",
                degree_field: "textured_smooth",
            },
            Self::NeutralGray => RetouchIdentity {
                id: "pm-local-research-neutral-gray-strength100-10k-v4",
                model_sha256: "c0bfd412b96a303202a85de925e9f29ba0359dd5f2ac167973eee441e18fc627",
                report_sha256: "71c0507ab70d0043655a15ce8f0ab523f9fd0841df906aa5c77918fea019cdf7",
                reference_manifest_sha256: REFERENCE_MANIFEST_SHA,
                reference_signature: "b6d141edb92ef3b7e936cfdabae8592d331f80f722d5a2bb8cd7721edba966d5",
                split_sha256: "b5845e3a16ba6c7288f38e0ffc9feabe66943a1fe331d5e34bf13ed25496e35e",
                degree_field: "neutral_gray",
            },
            Self::Blemish => RetouchIdentity {
                id: "pm-local-research-blemish-qxc-hd1024-rgbmask4-v2",
                model_sha256: "f6024d71318d9ebc51b955db8ccf88715551c4262dc447a565855b0f5bafedbd",
                report_sha256: "2dcd51ad6d260b09c07341e8df6628cf610505f3800c56852fc63cf487db9ddd",
                reference_manifest_sha256: "",
                reference_signature: "",
                split_sha256: "",
                degree_field: "blemish",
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
