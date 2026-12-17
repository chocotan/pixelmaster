use super::features;
use anyhow::Result;

const REFERENCE_MANIFEST_SHA: &str =
    "035d899f36a0a9767e27366daa7d9a2d3e9ea283040e21ee65905b5deab8fe8f";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetouchPreset {
    Textured,
    NeutralGray,
    Blemish,
    BlemishMultiHead,
    FaceSkinUnify,
    EyeHxs,
    BodyNeutralGray,
    BodyHLSmooth,
    Flw,
    BodyBlemish,
    BodyBlemishDeep,
    Quzhi,
    Ttw,
    Yzw,
    Hyq,
    Qyd,
    Qwc,
    Cw,
    Mow,
    Czw,
    Qhq,
    Qhz,
    Jw,
    Sxb,
    Furu,
    Wg,
    Lk,
    Ycxc,
    Ycby,
    Qsf,
    HairSmooth,
    HairGloss,
    HairGray,
    HairPart,
    HairStrand,
    HairColPos,
    HairColNeg,
    ClothesDetail,
    ClothesCoarse,
    Qyg,
    HandVeins,
    HandNeutral,
    Bbw,
    Ljw,
    Zzw,
    Yjfg,
    Sypt,
    EyeWhiten,
    BodySkinUnify,
    FootVeins,
    StretchMarks,
    ToothRepair,
    EyelidGen,
    MakeupRemoval,
    ClavicleEnhance,
    Plump,
    JawlineEnhance,
    TattooRemove,
    WrinklesV2,
}

impl RetouchPreset {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "textured" => Ok(Self::Textured),
            "neutral_gray" => Ok(Self::NeutralGray),
            "blemish" => Ok(Self::Blemish),
            "blemish_multihead" => Ok(Self::BlemishMultiHead),
            "face_skin_unify" => Ok(Self::FaceSkinUnify),
            "eye_hxs" => Ok(Self::EyeHxs),
            "body_neutral_gray" => Ok(Self::BodyNeutralGray),
            "body_hlsmooth" => Ok(Self::BodyHLSmooth),
            "flw" => Ok(Self::Flw),
            "body_blemish" => Ok(Self::BodyBlemish),
            "body_blemish_deep" => Ok(Self::BodyBlemishDeep),
            "quzhi" => Ok(Self::Quzhi),
            "ttw" => Ok(Self::Ttw),
            "yzw" => Ok(Self::Yzw),
            "hyq" => Ok(Self::Hyq),
            "qyd" => Ok(Self::Qyd),
            "qwc" => Ok(Self::Qwc),
            "cw" => Ok(Self::Cw),
            "mow" => Ok(Self::Mow),
            "czw" => Ok(Self::Czw),
            "qhq" => Ok(Self::Qhq),
            "qhz" => Ok(Self::Qhz),
            "jw" => Ok(Self::Jw),
            "sxb" => Ok(Self::Sxb),
            "furu" => Ok(Self::Furu),
            "wg" => Ok(Self::Wg),
            "lk" => Ok(Self::Lk),
            "ycxc" => Ok(Self::Ycxc),
            "ycby" => Ok(Self::Ycby),
            "qsf" => Ok(Self::Qsf),
            "hair_smooth" => Ok(Self::HairSmooth),
            "hair_gloss" => Ok(Self::HairGloss),
            "hair_gray" => Ok(Self::HairGray),
            "hair_part" => Ok(Self::HairPart),
            "hair_strand" => Ok(Self::HairStrand),
            "hair_col_pos" => Ok(Self::HairColPos),
            "hair_col_neg" => Ok(Self::HairColNeg),
            "clothes_detail" => Ok(Self::ClothesDetail),
            "clothes_coarse" => Ok(Self::ClothesCoarse),
            "qyg" => Ok(Self::Qyg),
            "hand_veins" => Ok(Self::HandVeins),
            "hand_neutral" => Ok(Self::HandNeutral),
            "bbw" => Ok(Self::Bbw),
            "ljw" => Ok(Self::Ljw),
            "zzw" => Ok(Self::Zzw),
            "yjfg" => Ok(Self::Yjfg),
            "sypt" => Ok(Self::Sypt),
            "eye_whiten" => Ok(Self::EyeWhiten),
            "body_skin_unify" => Ok(Self::BodySkinUnify),
            "foot_veins" => Ok(Self::FootVeins),
            "stretch_marks" => Ok(Self::StretchMarks),
            "tooth_repair" => Ok(Self::ToothRepair),
            "eyelid_gen" => Ok(Self::EyelidGen),
            "makeup_removal" => Ok(Self::MakeupRemoval),
            "clavicle_enhance" => Ok(Self::ClavicleEnhance),
            "plump" => Ok(Self::Plump),
            "jawline_enhance" => Ok(Self::JawlineEnhance),
            "tattoo_remove" => Ok(Self::TattooRemove),
            "wrinkles_v2" => Ok(Self::WrinklesV2),
            _ => anyhow::bail!("unsupported fixed retouch preset: {value}"),
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Textured => "textured",
            Self::NeutralGray => "neutral_gray",
            Self::Blemish => "blemish",
            Self::BlemishMultiHead => "blemish_multihead",
            Self::FaceSkinUnify => "face_skin_unify",
            Self::EyeHxs => "eye_hxs",
            Self::BodyNeutralGray => "body_neutral_gray",
            Self::BodyHLSmooth => "body_hlsmooth",
            Self::Flw => "flw",
            Self::BodyBlemish => "body_blemish",
            Self::BodyBlemishDeep => "body_blemish_deep",
            Self::Quzhi => "quzhi",
            Self::Ttw => "ttw",
            Self::Yzw => "yzw",
            Self::Hyq => "hyq",
            Self::Qyd => "qyd",
            Self::Qwc => "qwc",
            Self::Cw => "cw",
            Self::Mow => "mow",
            Self::Czw => "czw",
            Self::Qhq => "qhq",
            Self::Qhz => "qhz",
            Self::Jw => "jw",
            Self::Sxb => "sxb",
            Self::Furu => "furu",
            Self::Wg => "wg",
            Self::Lk => "lk",
            Self::Ycxc => "ycxc",
            Self::Ycby => "ycby",
            Self::Qsf => "qsf",
            Self::HairSmooth => "hair_smooth",
            Self::HairGloss => "hair_gloss",
            Self::HairGray => "hair_gray",
            Self::HairPart => "hair_part",
            Self::HairStrand => "hair_strand",
            Self::HairColPos => "hair_col_pos",
            Self::HairColNeg => "hair_col_neg",
            Self::ClothesDetail => "clothes_detail",
            Self::ClothesCoarse => "clothes_coarse",
            Self::Qyg => "qyg",
            Self::HandVeins => "hand_veins",
            Self::HandNeutral => "hand_neutral",
            Self::Bbw => "bbw",
            Self::Ljw => "ljw",
            Self::Zzw => "zzw",
            Self::Yjfg => "yjfg",
            Self::Sypt => "sypt",
            Self::EyeWhiten => "eye_whiten",
            Self::BodySkinUnify => "body_skin_unify",
            Self::FootVeins => "foot_veins",
            Self::StretchMarks => "stretch_marks",
            Self::ToothRepair => "tooth_repair",
            Self::EyelidGen => "eyelid_gen",
            Self::MakeupRemoval => "makeup_removal",
            Self::ClavicleEnhance => "clavicle_enhance",
            Self::Plump => "plump",
            Self::JawlineEnhance => "jawline_enhance",
            Self::TattooRemove => "tattoo_remove",
            Self::WrinklesV2 => "wrinkles_v2",
        }
    }

    pub fn is_batch_masked_v3(self) -> bool {
        matches!(
            self,
            Self::Blemish
                | Self::BlemishMultiHead
                | Self::BodyBlemish
                | Self::BodyBlemishDeep
                | Self::Quzhi
                | Self::Ttw
                | Self::Yzw
                | Self::Hyq
                | Self::Qyd
                | Self::Qwc
                | Self::Cw
                | Self::Mow
                | Self::Czw
                | Self::Qhq
                | Self::Qhz
                | Self::Jw
                | Self::Sxb
                | Self::Furu
                | Self::Wg
                | Self::Lk
                | Self::Ycxc
                | Self::Ycby
                | Self::Qsf
                | Self::HairSmooth
                | Self::HairGloss
                | Self::HairGray
                | Self::HairPart
                | Self::HairStrand
                | Self::HairColPos
                | Self::HairColNeg
                | Self::ClothesDetail
                | Self::ClothesCoarse
                | Self::Qyg
                | Self::HandVeins
                | Self::HandNeutral
                | Self::Bbw
                | Self::Ljw
                | Self::Zzw
                | Self::Yjfg
                | Self::Sypt
                | Self::BodySkinUnify
                | Self::FootVeins
                | Self::StretchMarks
                | Self::ToothRepair
                | Self::EyelidGen
                | Self::MakeupRemoval
                | Self::ClavicleEnhance
                | Self::Plump
                | Self::JawlineEnhance
                | Self::TattooRemove
                | Self::WrinklesV2
        )
    }

    pub fn input_channels(self) -> usize {
        if matches!(self, Self::BodyNeutralGray | Self::BodyHLSmooth | Self::Flw)
            || self.is_batch_masked_v3()
        {
            4
        } else {
            3
        }
    }

    pub fn output_channels(self) -> usize {
        if matches!(self, Self::BlemishMultiHead) {
            6
        } else {
            3
        }
    }

    pub fn model_bytes(self) -> u64 {
        match self {
            Self::Textured | Self::NeutralGray | Self::FaceSkinUnify => 19_616_960,
            Self::BodyBlemish
            | Self::BodyBlemishDeep
            | Self::Quzhi
            | Self::Ttw
            | Self::Yzw
            | Self::Mow
            | Self::Czw
            | Self::Qwc
            | Self::Wg
            | Self::Lk
            | Self::Ycxc
            | Self::Ycby
            | Self::HairSmooth
            | Self::HairPart
            | Self::HairColPos
            | Self::HairColNeg
            | Self::Bbw
            | Self::Ljw
            | Self::Zzw => 19_620_795,
            Self::BodyNeutralGray
            | Self::BodyHLSmooth
            | Self::Qyd
            | Self::Cw
            | Self::Qhq
            | Self::Qhz
            | Self::Sxb
            | Self::Furu
            | Self::HairGray
            | Self::HandVeins
            | Self::HandNeutral => 22_413_725,
            Self::FootVeins
            | Self::StretchMarks
            | Self::ToothRepair
            | Self::ClavicleEnhance
            | Self::Plump
            | Self::JawlineEnhance
            | Self::TattooRemove => 15_881_047,
            Self::EyeHxs | Self::EyeWhiten => 24_750_465,
            Self::Qsf
            | Self::HairStrand
            | Self::Yjfg
            | Self::Sypt
            | Self::BodySkinUnify
            | Self::EyelidGen
            | Self::MakeupRemoval => 24_753_069,
            Self::Jw | Self::WrinklesV2 => 24_753_859,
            Self::BlemishMultiHead => 27_636_076,
            Self::ClothesDetail | Self::ClothesCoarse => 29_717_466,
            Self::Flw | Self::Hyq | Self::Qyg | Self::Blemish => 34_880_817,
            Self::HairGloss => 38_241_135,
        }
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
