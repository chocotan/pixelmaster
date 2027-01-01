// See assets/luts/manifest.json. Makeup tables are original gen_makeup_enhance_luts.py outputs.
use super::AssetMetadata;
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum LutId {
    EyeLumaNeg,
    EyeLumaPos,
    EyePupilSat,
    EyeSatNeg,
    EyeSatPos,
    EyebrowLut,
    EyeshadowLut,
    LipLumaNeg,
    LipLumaPos,
    LipSatNeg,
    LipSatPos,
    SkinCold,
    SkinLightness,
    SkinRuddy,
    SkinTintGreen,
    SkinTintMagenta,
    SkinWarm,
    SkinWhiten,
    TeethBright,
    TeethWhiten,
    SkinTonePreset1,
    SkinTonePreset2,
    SkinTonePreset3,
    SkinTonePreset4,
    SkinTonePreset5,
    SkinTonePreset6,
    SkinTonePreset7,
    SkinTonePreset8,
    EyebrowDodge,
    EyeshadowDodge,
    LipMaster,
    LipDodge,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum CurveId {
    EyePupilHighlight,
    EyePupilOther,
    EyeWhiteArea,
}
pub const ALL_LUTS: [LutId; 32] = [
    LutId::EyeLumaNeg,
    LutId::EyeLumaPos,
    LutId::EyePupilSat,
    LutId::EyeSatNeg,
    LutId::EyeSatPos,
    LutId::EyebrowLut,
    LutId::EyeshadowLut,
    LutId::LipLumaNeg,
    LutId::LipLumaPos,
    LutId::LipSatNeg,
    LutId::LipSatPos,
    LutId::SkinCold,
    LutId::SkinLightness,
    LutId::SkinRuddy,
    LutId::SkinTintGreen,
    LutId::SkinTintMagenta,
    LutId::SkinWarm,
    LutId::SkinWhiten,
    LutId::TeethBright,
    LutId::TeethWhiten,
    LutId::SkinTonePreset1,
    LutId::SkinTonePreset2,
    LutId::SkinTonePreset3,
    LutId::SkinTonePreset4,
    LutId::SkinTonePreset5,
    LutId::SkinTonePreset6,
    LutId::SkinTonePreset7,
    LutId::SkinTonePreset8,
    LutId::EyebrowDodge,
    LutId::EyeshadowDodge,
    LutId::LipMaster,
    LutId::LipDodge,
];
pub const ALL_CURVES: [CurveId; 3] = [
    CurveId::EyePupilHighlight,
    CurveId::EyePupilOther,
    CurveId::EyeWhiteArea,
];
impl LutId {
    /// Skin corrections are sampled as separate 3D textures in S4. Only S6
    /// consumes the packed RGB buffer, even for cubes of the same size.
    pub(super) const fn is_makeup_atlas(self) -> bool {
        use LutId::*;
        matches!(
            self,
            TeethWhiten
                | TeethBright
                | EyePupilSat
                | EyebrowLut
                | EyebrowDodge
                | EyeshadowLut
                | EyeshadowDodge
                | EyeLumaNeg
                | EyeLumaPos
                | EyeSatNeg
                | EyeSatPos
                | LipMaster
                | LipDodge
                | LipLumaNeg
                | LipLumaPos
                | LipSatNeg
                | LipSatPos
        )
    }

    pub fn metadata(self) -> AssetMetadata {
        match self {
            Self::EyeLumaNeg => AssetMetadata {
                name: "eye-luma-neg.rgb",
                sha256: "e2c60b60677877517514d05e18e6073562971dbbd35801be73c93f8ba3850b94",
                source_bytes: 786432,
                edge: 64,
            },
            Self::EyeLumaPos => AssetMetadata {
                name: "eye-luma-pos.rgb",
                sha256: "8df8119b5a5934887ab0bf15a98f8a66d8713e505c9f7466e19875fa08668edd",
                source_bytes: 786432,
                edge: 64,
            },
            Self::EyePupilSat => AssetMetadata {
                name: "eye-pupil-sat.rgb",
                sha256: "215c1dc8d363fcdefa1532b270319751b0416e97a2aae4a4ea933516aa5aacfe",
                source_bytes: 786432,
                edge: 64,
            },
            Self::EyeSatNeg => AssetMetadata {
                name: "eye-sat-neg.rgb",
                sha256: "f3b5540a6954ef95754125c15ec6d446a2cb93c064ed9c27bd1454a809f82ca7",
                source_bytes: 786432,
                edge: 64,
            },
            Self::EyeSatPos => AssetMetadata {
                name: "eye-sat-pos.rgb",
                sha256: "9814f2391cd702a8855c8ce82edffb1b083c15f520bb5657c03f0d1b8e389803",
                source_bytes: 786432,
                edge: 64,
            },
            Self::EyebrowLut => AssetMetadata {
                name: "eyebrow-lut.rgb",
                sha256: "e1919383baa5f8ba55663ffe528103af058ecd638c39ae49fc064f0e44072e81",
                source_bytes: 786432,
                edge: 64,
            },
            Self::EyeshadowLut => AssetMetadata {
                name: "eyeshadow-lut.rgb",
                sha256: "269ba708a5d76c8c7e3e90f1996ae8023eab2d16879f6d5c9e6a09ec7dc23952",
                source_bytes: 786432,
                edge: 64,
            },
            Self::EyebrowDodge => AssetMetadata {
                name: "eyebrow-dodge.rgb",
                sha256: "c7f13921bebda12fabe49b7e6a52666f386abfea132ec725442204ae4c3195aa",
                source_bytes: 786432,
                edge: 64,
            },
            Self::EyeshadowDodge => AssetMetadata {
                name: "eyeshadow-dodge.rgb",
                sha256: "a0183e26aa129e14ca19d4abc9ac70f8479c2dfa27440d3f820c35d05defbdd2",
                source_bytes: 786432,
                edge: 64,
            },
            Self::LipMaster => AssetMetadata {
                name: "lip-master.rgb",
                sha256: "d567dbfcbd78c4f4ddba0ddb03282fbb0bd09bd30106540f86ef293e956f1eac",
                source_bytes: 786432,
                edge: 64,
            },
            Self::LipDodge => AssetMetadata {
                name: "lip-dodge.rgb",
                sha256: "729033d3e7083d0adbdb2da3991a29c9cb5e4b309c9c25cfbc98c8e243466583",
                source_bytes: 786432,
                edge: 64,
            },
            Self::LipLumaNeg => AssetMetadata {
                name: "lip-luma-neg.rgb",
                sha256: "942c47277d3ed3ba7a3202621c79cb1d21fc0f31aaa026c739163c1db83e435b",
                source_bytes: 786432,
                edge: 64,
            },
            Self::LipLumaPos => AssetMetadata {
                name: "lip-luma-pos.rgb",
                sha256: "a5378822ff051a37f9dd3704bcd154dbd709da5c4d18920a2a4a82331062d291",
                source_bytes: 786432,
                edge: 64,
            },
            Self::LipSatNeg => AssetMetadata {
                name: "lip-sat-neg.rgb",
                sha256: "13eac823b9150bfdac5996833546ec0368fe18a558f7666b8b465248f1ae8678",
                source_bytes: 786432,
                edge: 64,
            },
            Self::LipSatPos => AssetMetadata {
                name: "lip-sat-pos.rgb",
                sha256: "9c3595a60c25d2425b74fcae3d08443a149974cb58c8f5d95ba63de6f07430fe",
                source_bytes: 786432,
                edge: 64,
            },
            Self::SkinCold => AssetMetadata {
                name: "skin-cold.rgb",
                sha256: "f8113b9bd53057d1ef58f817f973a5f57e67d927a3fb978f0d8a90e6a23fb712",
                source_bytes: 786432,
                edge: 64,
            },
            Self::SkinLightness => AssetMetadata {
                name: "skin-lightness.rgb",
                sha256: "6d208b9caad661fd5b1609df1cd99df2bdd33b56c43101bb807dfa8033152f71",
                source_bytes: 786432,
                edge: 64,
            },
            Self::SkinRuddy => AssetMetadata {
                name: "skin-ruddy.rgb",
                sha256: "fac7e59f2eb16b31ea38179fe0a460c56a6492d411e86994166ecc81a3ff25c0",
                source_bytes: 786432,
                edge: 64,
            },
            Self::SkinTintGreen => AssetMetadata {
                name: "skin-tint-green.rgb",
                sha256: "6b2c95ea7c2f381383020a3444105e46a6968aba812b85ecb304614f0b18937a",
                source_bytes: 786432,
                edge: 64,
            },
            Self::SkinTintMagenta => AssetMetadata {
                name: "skin-tint-magenta.rgb",
                sha256: "da9d4ecb87b34e50fed98f0966bad8d6ca72e385aebfc7984e46a0c235e5f4d4",
                source_bytes: 786432,
                edge: 64,
            },
            Self::SkinWarm => AssetMetadata {
                name: "skin-warm.rgb",
                sha256: "83049ce75c2b68ea70d644b8037dd7231ad2cfd535e0ff7525ec7337d92afb11",
                source_bytes: 786432,
                edge: 64,
            },
            Self::SkinWhiten => AssetMetadata {
                name: "skin-whiten.rgb",
                sha256: "a0f6aaed19e2bd2aa521b7ac0269914308238182066c219c878469f0b0a5e0ad",
                source_bytes: 786432,
                edge: 64,
            },
            Self::TeethBright => AssetMetadata {
                name: "teeth-bright.rgb",
                sha256: "112f2d16c36cfdfda00e902d7467820b0fd175b14b10f5c80ef611b21fb8a6f7",
                source_bytes: 786432,
                edge: 64,
            },
            Self::TeethWhiten => AssetMetadata {
                name: "teeth-whiten.rgb",
                sha256: "1c783ab2b335b8d036c77ce99347c18b73d0fc4b92edb3a39471210c339ba2ed",
                source_bytes: 786432,
                edge: 64,
            },
            Self::SkinTonePreset1 => AssetMetadata {
                name: "skin-tone-preset-1.rgb",
                sha256: "84ff58396a8d46455623e28fcc5a386378b4fefdcd592e360746cbb77cc88e85",
                source_bytes: 786432,
                edge: 64,
            },
            Self::SkinTonePreset2 => AssetMetadata {
                name: "skin-tone-preset-2.rgb",
                sha256: "f91eae69df36e0204ae37e517234efb496f42df08130a7bf648d48e8a1f5ee68",
                source_bytes: 786432,
                edge: 64,
            },
            Self::SkinTonePreset3 => AssetMetadata {
                name: "skin-tone-preset-3.rgb",
                sha256: "706af7c61ac897ea7a5b757856da79f931fdbf2cacea23375bd7841d60720953",
                source_bytes: 786432,
                edge: 64,
            },
            Self::SkinTonePreset4 => AssetMetadata {
                name: "skin-tone-preset-4.rgb",
                sha256: "08ae72244a6e4f2781d3347b6c442c917851f87dd6d6736e2d845b2474ae0a2a",
                source_bytes: 786432,
                edge: 64,
            },
            Self::SkinTonePreset5 => AssetMetadata {
                name: "skin-tone-preset-5.rgb",
                sha256: "8a321df69ed2fd1625cddc457535ac16652fde36c0ddf269c20a91f51997ac0f",
                source_bytes: 786432,
                edge: 64,
            },
            Self::SkinTonePreset6 => AssetMetadata {
                name: "skin-tone-preset-6.rgb",
                sha256: "7dddec1bbc744c5cf849cb672fa700d9519f81dd5cd106602511d5cf2e7664af",
                source_bytes: 786432,
                edge: 64,
            },
            Self::SkinTonePreset7 => AssetMetadata {
                name: "skin-tone-preset-7.rgb",
                sha256: "5b8e3c0ddf8b686fb7fdda6116d7c79c06dabbb8fb5e9b8dfcbbbc0ea75b69ba",
                source_bytes: 786432,
                edge: 64,
            },
            Self::SkinTonePreset8 => AssetMetadata {
                name: "skin-tone-preset-8.rgb",
                sha256: "e592caebafae297f5807909752538820461cba68f548217085d0954a349b1c0a",
                source_bytes: 786432,
                edge: 64,
            },
        }
    }
    pub fn source(self) -> &'static [u8] {
        match self {
            Self::EyeLumaNeg => include_bytes!("../../assets/luts/eye-luma-neg.rgb"),
            Self::EyeLumaPos => include_bytes!("../../assets/luts/eye-luma-pos.rgb"),
            Self::EyePupilSat => include_bytes!("../../assets/luts/eye-pupil-sat.rgb"),
            Self::EyeSatNeg => include_bytes!("../../assets/luts/eye-sat-neg.rgb"),
            Self::EyeSatPos => include_bytes!("../../assets/luts/eye-sat-pos.rgb"),
            Self::EyebrowLut => include_bytes!("../../assets/luts/eyebrow-lut.rgb"),
            Self::EyeshadowLut => include_bytes!("../../assets/luts/eyeshadow-lut.rgb"),
            Self::EyebrowDodge => include_bytes!("../../assets/luts/eyebrow-dodge.rgb"),
            Self::EyeshadowDodge => include_bytes!("../../assets/luts/eyeshadow-dodge.rgb"),
            Self::LipMaster => include_bytes!("../../assets/luts/lip-master.rgb"),
            Self::LipDodge => include_bytes!("../../assets/luts/lip-dodge.rgb"),
            Self::LipLumaNeg => include_bytes!("../../assets/luts/lip-luma-neg.rgb"),
            Self::LipLumaPos => include_bytes!("../../assets/luts/lip-luma-pos.rgb"),
            Self::LipSatNeg => include_bytes!("../../assets/luts/lip-sat-neg.rgb"),
            Self::LipSatPos => include_bytes!("../../assets/luts/lip-sat-pos.rgb"),
            Self::SkinCold => include_bytes!("../../assets/luts/skin-cold.rgb"),
            Self::SkinLightness => include_bytes!("../../assets/luts/skin-lightness.rgb"),
            Self::SkinRuddy => include_bytes!("../../assets/luts/skin-ruddy.rgb"),
            Self::SkinTintGreen => include_bytes!("../../assets/luts/skin-tint-green.rgb"),
            Self::SkinTintMagenta => include_bytes!("../../assets/luts/skin-tint-magenta.rgb"),
            Self::SkinWarm => include_bytes!("../../assets/luts/skin-warm.rgb"),
            Self::SkinWhiten => include_bytes!("../../assets/luts/skin-whiten.rgb"),
            Self::TeethBright => include_bytes!("../../assets/luts/teeth-bright.rgb"),
            Self::TeethWhiten => include_bytes!("../../assets/luts/teeth-whiten.rgb"),
            Self::SkinTonePreset1 => include_bytes!("../../assets/luts/skin-tone-preset-1.rgb"),
            Self::SkinTonePreset2 => include_bytes!("../../assets/luts/skin-tone-preset-2.rgb"),
            Self::SkinTonePreset3 => include_bytes!("../../assets/luts/skin-tone-preset-3.rgb"),
            Self::SkinTonePreset4 => include_bytes!("../../assets/luts/skin-tone-preset-4.rgb"),
            Self::SkinTonePreset5 => include_bytes!("../../assets/luts/skin-tone-preset-5.rgb"),
            Self::SkinTonePreset6 => include_bytes!("../../assets/luts/skin-tone-preset-6.rgb"),
            Self::SkinTonePreset7 => include_bytes!("../../assets/luts/skin-tone-preset-7.rgb"),
            Self::SkinTonePreset8 => include_bytes!("../../assets/luts/skin-tone-preset-8.rgb"),
        }
    }
}
impl CurveId {
    pub fn metadata(self) -> AssetMetadata {
        match self {
            Self::EyePupilHighlight => AssetMetadata {
                name: "eye-pupil-highlight.lut",
                sha256: "bde1b6e9886cd7551eedde55f2a58a2400bcafb55b463d53119ed11aeb999a8c",
                source_bytes: 256,
                edge: 0,
            },
            Self::EyePupilOther => AssetMetadata {
                name: "eye-pupil-other.lut",
                sha256: "e1be16225f0adeb80e8b01701ee6312afecb51fef0e7a302e41755fbad983cc4",
                source_bytes: 256,
                edge: 0,
            },
            Self::EyeWhiteArea => AssetMetadata {
                name: "eye-white-area.lut",
                sha256: "ede962c9417cd69030f9030838b71332831e96f51a81b2d6dd6c98a36c03ca6d",
                source_bytes: 256,
                edge: 0,
            },
        }
    }
    pub fn source(self) -> &'static [u8] {
        match self {
            Self::EyePupilHighlight => include_bytes!("../../assets/luts/eye-pupil-highlight.lut"),
            Self::EyePupilOther => include_bytes!("../../assets/luts/eye-pupil-other.lut"),
            Self::EyeWhiteArea => include_bytes!("../../assets/luts/eye-white-area.lut"),
        }
    }
}
