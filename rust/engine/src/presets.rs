//! Versioned modular Edit & Portrait Beauty presets.
//! Photo-specific geometry (crop/rotate/keystone), local masks, manual tools and per-face slots
//! belong to the destination photo and are deliberately excluded.
use crate::project::CurveBank;
use crate::{AdjustParams, HalideParameterSnapshot};
use anyhow::{Context, Result};
use pm_render_contract::makeup_presets::{MakeupPresetsV2, OverrideState};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        OnceLock,
    },
    time::{SystemTime, UNIX_EPOCH},
};

#[path = "xmp_presets.rs"]
pub mod xmp;

const MAX_PRESET_BYTES: u64 = 256 * 1024;
const MAX_PRESET_LIBRARY_FILES: usize = 2048;
static NEXT_SAVE: AtomicU64 = AtomicU64::new(1);

pub(crate) fn identity_curves() -> CurveBank {
    std::array::from_fn(|_| vec![(0.0, 0.0), (1.0, 1.0)])
}

/// Bitmask selecting which parameter groups to capture into a modular preset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PresetGroups(u32);

impl PresetGroups {
    pub const NONE: Self = Self(0);
    // Color / Global Edit groups
    pub const TONE: Self = Self(1 << 0);
    pub const COLOR: Self = Self(1 << 1);
    pub const CURVES: Self = Self(1 << 2);
    pub const DETAIL: Self = Self(1 << 3);
    pub const EFFECTS: Self = Self(1 << 4);
    /// Optical lens correction (`lensAutoCrop`, `lensProfileMode`, `distortion`, etc.).
    /// Deliberately excluded from `DEFAULT_COLOR` so color presets never shift framing/coordinates.
    pub const LENS: Self = Self(1 << 5);
    // Portrait Beauty groups
    pub const BLEMISH: Self = Self(1 << 6);
    pub const SKIN: Self = Self(1 << 7);
    pub const RESHAPE: Self = Self(1 << 8);
    pub const EYES_TEETH: Self = Self(1 << 9);
    pub const MAKEUP_HAIR: Self = Self(1 << 10);
    pub const BODY_CLOTHES: Self = Self(1 << 11);

    pub const DEFAULT_COLOR: Self = Self(
        Self::TONE.0 | Self::COLOR.0 | Self::CURVES.0 | Self::DETAIL.0 | Self::EFFECTS.0,
    );
    pub const ALL_COLOR: Self = Self(Self::DEFAULT_COLOR.0 | Self::LENS.0);
    pub const ALL_BEAUTY: Self = Self(
        Self::BLEMISH.0
            | Self::SKIN.0
            | Self::RESHAPE.0
            | Self::EYES_TEETH.0
            | Self::MAKEUP_HAIR.0
            | Self::BODY_CLOTHES.0,
    );
    pub const ALL_SAFE: Self = Self(Self::DEFAULT_COLOR.0 | Self::ALL_BEAUTY.0);

    pub const COLOR_ITEMS: &'static [(Self, &'static str, &'static str)] = &[
        (Self::TONE, "影调", "曝光、对比度、高光/阴影、清晰、去雾"),
        (Self::COLOR, "色彩与白平衡", "色温色调、饱和度、HSL、色彩分级、点颜色、校准、配置"),
        (Self::CURVES, "曲线", "RGB 主曲线与参数曲线"),
        (Self::DETAIL, "细节与颗粒", "锐化、降噪、纹理与胶片颗粒"),
        (Self::EFFECTS, "暗角与光效", "暗角、胶片褪色、高光柔光、色散、径向模糊"),
        (Self::LENS, "镜头光学矫正", "默认排除：避免覆盖目标照片的自动裁切黑边与畸变矫正"),
    ];

    pub const BEAUTY_ITEMS: &'static [(Self, &'static str, &'static str)] = &[
        (Self::BLEMISH, "祛除瑕疵", "祛斑祛痘、祛痣、祛油光、黑眼圈、眼袋、面部祛纹、身体祛瑕"),
        (Self::SKIN, "磨皮与肤色", "中性灰、质感/高低频磨皮、皮肤质感、肤色统一、肤色选择、美白红润"),
        (Self::RESHAPE, "面部重塑", "脸型预设、瘦脸、五官微调、3D 塑颜、对称液化"),
        (Self::EYES_TEETH, "表情、眼神与美牙", "微笑嘴角、牙齿美化、眼睛对称、亮眼、红血丝、眼神光"),
        (Self::MAKEUP_HAIR, "妆容与美发", "立体妆容、主题/口红/腮红/美瞳、发缝/碎发、柔顺、发色"),
        (Self::BODY_CLOTHES, "全身美型与去褶", "AI 塑形、长腿瘦腰、手足美化、衣物去褶皱"),
    ];

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0 && other.0 != 0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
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

    #[inline]
    pub const fn has_color(self) -> bool {
        (self.0 & Self::ALL_COLOR.0) != 0
    }

    #[inline]
    pub const fn has_beauty(self) -> bool {
        (self.0 & Self::ALL_BEAUTY.0) != 0
    }

    /// Detects which modular groups have been modified relative to a neutral photo baseline.
    pub fn modified_on(params: &AdjustParams, curves: &CurveBank, is_raw: bool) -> Self {
        let mut base = AdjustParams::default();
        if is_raw {
            base.color_noise = 25.0;
        }
        let Ok(Value::Object(cur_map)) = serde_json::to_value(params) else {
            return Self::NONE;
        };
        let Ok(Value::Object(base_map)) = serde_json::to_value(base) else {
            return Self::NONE;
        };
        let mut out = Self::NONE;
        for (key, value) in &cur_map {
            let changed = match base_map.get(key) {
                Some(default_val) => default_val != value,
                None => !value.is_null(),
            };
            if !changed {
                continue;
            }
            if let Some(g) = modular_edit_group(key) {
                out.insert(g);
            } else if let Some(g) = beauty_group_for_key(key) {
                out.insert(g);
            }
        }
        if *curves != identity_curves() {
            out.insert(Self::CURVES);
        }
        out
    }

    pub fn summary_labels(self) -> Vec<&'static str> {
        let mut labels = Vec::new();
        for &(g, name, _) in Self::COLOR_ITEMS.iter().chain(Self::BEAUTY_ITEMS.iter()) {
            if self.contains(g) {
                labels.push(name);
            }
        }
        labels
    }
}

fn edit_key(key: &str) -> bool {
    matches!(
        key,
        "exposure"
            | "contrast"
            | "saturation"
            | "vibrance"
            | "highlights"
            | "shadows"
            | "whites"
            | "blacks"
            | "kelvin"
            | "temperature"
            | "tint"
            | "levelsInBlack"
            | "levelsInWhite"
            | "levelsGamma"
            | "levelsOutBlack"
            | "levelsOutWhite"
            | "brightness"
            | "texture"
            | "clarity"
            | "dehaze"
            | "calibRh"
            | "calibRs"
            | "calibGh"
            | "calibGs"
            | "calibBh"
            | "calibBs"
            | "sharpen"
            | "noiseReduction"
            | "sharpenRadius"
            | "sharpenDetail"
            | "colorNoise"
            | "grainAmount"
            | "grainSize"
            | "vignette"
            | "vignetteMid"
            | "distortion"
            | "chromaticAberration"
            | "applyCurve"
            | "hsl"
            | "bwEnabled"
            | "bwMix"
            | "lensProfileMode"
            | "lensDistortionAmount"
            | "lensTcaAmount"
            | "lensVignetteAmount"
            | "lensAutoCrop"
            | "colorGrading"
            | "gradingBlending"
            | "gradingBalance"
            | "profileId"
            | "profileAmount"
            | "globalLutId"
            | "globalLutStrength"
            | "globalLutColorSpace"
            | "colorMatchStats"
            | "colorMatchStrength"
            | "colorMatchTone"
            | "colorMatchColor"
            | "colorMatchSkinProtect"
            | "creativeLookId"
            | "creativeLookStrength"
            | "creativeLookIlluminant"
            | "pointCount"
            | "pointColors"
            | "vignetteStyle"
            | "vignetteFeather"
            | "vignetteRoundness"
            | "vignetteHighlights"
            | "grainRoughness"
            | "fade"
            | "softGlow"
            | "portraitBlur"
            | "colorDispersion"
            | "radialBlur"
    ) || key.starts_with("parametric")
        || key.starts_with("hdr")
        || key.starts_with("sdr")
        || key.starts_with("noiseReduction")
        || key.starts_with("colorNoise")
        || key.starts_with("sharpen")
}

/// Maps an `edit_key` to its modular group for new captures (intentionally omitting hidden `portraitBlur`).
fn modular_edit_group(key: &str) -> Option<PresetGroups> {
    if matches!(
        key,
        "exposure"
            | "contrast"
            | "brightness"
            | "highlights"
            | "shadows"
            | "whites"
            | "blacks"
            | "clarity"
            | "dehaze"
            | "levelsInBlack"
            | "levelsInWhite"
            | "levelsGamma"
            | "levelsOutBlack"
            | "levelsOutWhite"
    ) || key.starts_with("hdr")
        || key.starts_with("sdr")
    {
        Some(PresetGroups::TONE)
    } else if matches!(
        key,
        "kelvin"
            | "temperature"
            | "tint"
            | "vibrance"
            | "saturation"
            | "hsl"
            | "bwEnabled"
            | "bwMix"
            | "colorGrading"
            | "gradingBlending"
            | "gradingBalance"
            | "profileId"
            | "profileAmount"
            | "globalLutId"
            | "globalLutStrength"
            | "globalLutColorSpace"
            | "colorMatchStats"
            | "colorMatchStrength"
            | "colorMatchTone"
            | "colorMatchColor"
            | "colorMatchSkinProtect"
            | "creativeLookId"
            | "creativeLookStrength"
            | "creativeLookIlluminant"
            | "pointCount"
            | "pointColors"
            | "calibRh"
            | "calibRs"
            | "calibGh"
            | "calibGs"
            | "calibBh"
            | "calibBs"
    ) {
        Some(PresetGroups::COLOR)
    } else if key == "applyCurve" || key.starts_with("parametric") {
        Some(PresetGroups::CURVES)
    } else if matches!(
        key,
        "texture" | "grainAmount" | "grainSize" | "grainRoughness"
    ) || key.starts_with("sharpen")
        || key.starts_with("noiseReduction")
        || key.starts_with("colorNoise")
    {
        Some(PresetGroups::DETAIL)
    } else if matches!(
        key,
        "vignette"
            | "vignetteMid"
            | "vignetteStyle"
            | "vignetteFeather"
            | "vignetteRoundness"
            | "vignetteHighlights"
            | "fade"
            | "softGlow"
            | "colorDispersion"
            | "radialBlur"
    ) {
        Some(PresetGroups::EFFECTS)
    } else if matches!(
        key,
        "lensProfileMode"
            | "lensDistortionAmount"
            | "lensTcaAmount"
            | "lensVignetteAmount"
            | "lensAutoCrop"
            | "distortion"
            | "chromaticAberration"
    ) {
        Some(PresetGroups::LENS)
    } else {
        None
    }
}

/// Active portrait beauty keys allowed in `EditPreset::beauty`.
/// Strictly excludes retired/blocked/legacy/per-photo fields (`retouchEyelidTape*`,
/// `qwc`, `blemish`, `retouchBlemishLegacy`, `retouchBlemishTexture`, `keepTexture`,
/// `faceSkinUniform`, `retouchTeethRepair`, `activeFace`, `skinTextureOverrides`).
fn beauty_group_for_key(key: &str) -> Option<PresetGroups> {
    if matches!(
        key,
        "retouchBlemish"
            | "retouchAcne"
            | "retouchSpot"
            | "retouchMole"
            | "deoil"
            | "darkCircle"
            | "retouchEyeBag"
            | "retouchAegyosalKeep"
            | "retouchLipWrinkles"
            | "retouchDoubleChin"
            | "retouchDoubleChinFold"
            | "retouchDoubleChinShadow"
            | "retouchJawline"
            | "retouchBeard"
            | "retouchBeardShadow"
            | "retouchBeardStubble"
            | "retouchBeardProtect"
            | "retouchNeckWrinkles"
            | "makeupProtect"
            | "retouchForeheadWrinkles"
            | "retouchFrownWrinkles"
            | "retouchCrowFeet"
            | "retouchNasalWrinkles"
            | "retouchNasolabialFolds"
            | "retouchNasolabialFoldsLeft"
            | "retouchNasolabialFoldsRight"
            | "retouchCheekWrinkles"
            | "retouchMarionetteLines"
            | "retouchPerioralWrinkles"
            | "retouchBodyBlemish"
            | "retouchArmpitFold"
            | "retouchStretchMarks"
            | "retouchTattooRemove"
    ) {
        Some(PresetGroups::BLEMISH)
    } else if matches!(
        key,
        "retouchNeutralGray"
            | "retouchBodyNeutralGray"
            | "retouchTexturedSmooth"
            | "faceHlSmooth"
            | "faceHlHigh"
            | "faceHlLow"
            | "retouchBodyHLSmooth"
            | "bodyHlHigh"
            | "bodyHlLow"
            | "faceMoisturize"
            | "bodyMoisturize"
            | "retouchClavicle"
            | "skinSmooth"
            | "neutralGrayStereoscopic"
            | "retouchFeatureLighting"
            | "retouchContourLighting"
            | "retouchPlump"
            | "skinGlow"
            | "skinTexture"
            | "skinClarity"
            | "skinTranslucency"
            | "skinWhiten"
            | "skinRuddy"
            | "retouchFaceSkinUnify"
            | "bodySkinUniform"
            | "skinTonePreset"
            | "skinTonePresetAmount"
            | "skinTemperature"
            | "skinTint"
            | "faceBright"
            | "skinPickerAmount"
            | "skinPickerR"
            | "skinPickerG"
            | "skinPickerB"
            | "relightEnabled"
            | "relightPreset"
            | "relightAmount"
            | "relightAmbient"
            | "relightBgDim"
            | "relightDelight"
            | "relightSss"
            | "relightNormalStrength"
            | "relightAo"
            | "relightActiveSlot"
            | "relightLights"
    ) {
        Some(PresetGroups::SKIN)
    } else if matches!(
        key,
        "faceSlim"
            | "faceSlimLeft"
            | "faceSlimRight"
            | "temple"
            | "templeLeft"
            | "templeRight"
            | "quangu"
            | "quanguLeft"
            | "quanguRight"
            | "hegu"
            | "heguLeft"
            | "heguRight"
            | "faceFluency"
            | "faceSmall"
            | "vFace"
            | "vFaceLeft"
            | "vFaceRight"
            | "shortFace"
            | "faceWidth"
            | "faceWidthLeft"
            | "faceWidthRight"
            | "hairline"
            | "foreheadWidth"
            | "foreheadWidthLeft"
            | "foreheadWidthRight"
            | "foreheadHeight"
            | "foreheadHeightLeft"
            | "foreheadHeightRight"
            | "philtrum"
            | "midFace"
            | "lowerFace"
            | "chinLen"
            | "chinSharp"
            | "chinSharpLeft"
            | "chinSharpRight"
            | "chinTuck"
            | "dianxiaba"
            | "shouxiaba"
            | "face3dPitch"
            | "face3dYaw"
            | "face3dRoll"
            | "browThick"
            | "browThickLeft"
            | "browThickRight"
            | "browTilt"
            | "browTiltLeft"
            | "browTiltRight"
            | "browHeight"
            | "browHeightLeft"
            | "browHeightRight"
            | "browDist"
            | "browDistLeft"
            | "browDistRight"
            | "browShape"
            | "browShapeLeft"
            | "browShapeRight"
            | "browLen"
            | "browLenLeft"
            | "browLenRight"
            | "browTail"
            | "browTailLeft"
            | "browTailRight"
            | "eyeSize"
            | "eyeSizeLeft"
            | "eyeSizeRight"
            | "pupilSize"
            | "pupilSizeLeft"
            | "pupilSizeRight"
            | "eyeHeight"
            | "eyeHeightLeft"
            | "eyeHeightRight"
            | "eyeWidth"
            | "eyeWidthLeft"
            | "eyeWidthRight"
            | "eyeDist"
            | "eyeDistLeft"
            | "eyeDistRight"
            | "eyePos"
            | "eyePosLeft"
            | "eyePosRight"
            | "eyeCornerIn"
            | "eyeCornerInLeft"
            | "eyeCornerInRight"
            | "eyeCornerOut"
            | "eyeCornerOutLeft"
            | "eyeCornerOutRight"
            | "eyeLidDown"
            | "eyeLidDownLeft"
            | "eyeLidDownRight"
            | "eyeTilt"
            | "eyeTiltLeft"
            | "eyeTiltRight"
            | "noseSize"
            | "noseLen"
            | "noseWing"
            | "noseBridge"
            | "noseRoot"
            | "noseTip"
            | "noseShift"
            | "mouthSize"
            | "mouthWidth"
            | "mouthPos"
            | "mouthShift"
            | "upperLip"
            | "lowerLip"
            | "mouthM"
            | "mouthTilt"
            | "symLiquify"
            | "reshapeSidesVersion"
    ) {
        Some(PresetGroups::RESHAPE)
    } else if matches!(
        key,
        "smile"
            | "smile3d"
            | "retouchTeethBlemish"
            | "retouchTeethEdge"
            | "teethWhite"
            | "teethBrightness"
            | "teethDesaturation"
            | "gumReduce"
            | "gumReduceLeft"
            | "gumReduceRight"
            | "eyeSym"
            | "eyeSymHori"
            | "eyeSymSize"
            | "eyeSymRef"
            | "eyeBright"
            | "eyeBrightWhite"
            | "eyeBrightHighlight"
            | "eyeBrightPupil"
            | "retouchEyeRedness"
            | "eyeRed"
            | "retouchGlassesGlare"
            | "retouchEyelid"
            | "retouchEyelidStyle"
            | "retouchEyelidWidth"
            | "retouchEyelidLength"
            | "retouchEyelidMedialHeight"
            | "retouchEyelidLateralHeight"
            | "retouchEyelidMedialLength"
            | "retouchEyelidLateralLength"
            | "eyelightPreset"
            | "eyelightAmount"
            | "eyelightLeft"
            | "eyelightRight"
            | "eyelightRotation"
            | "eyelightOffsetX"
            | "eyelightOffsetY"
            | "eyelightFlip"
    ) {
        Some(PresetGroups::EYES_TEETH)
    } else if matches!(
        key,
        "stereoHighlight"
            | "stereoShadow"
            | "browEnhance"
            | "eyeMakeupEnhance"
            | "eyeMakeupSat"
            | "eyeMakeupLuma"
            | "eyeMakeupStereo"
            | "lipEnhance"
            | "lipSat"
            | "lipLuma"
            | "lipStereo"
            | "silkworm"
            | "retouchMakeupRemoval"
            | "makeupPresets"
            | "makeupTheme"
            | "makeupThemeAmount"
            | "makeupContactPreset"
            | "makeupContactAmount"
            | "makeupBlushColor"
            | "makeupBlushAmount"
            | "makeupLipColor"
            | "makeupLipAmount"
            | "retouchHairPart"
            | "hairCrown"
            | "hairCrownTop"
            | "hairVolume"
            | "hairVolumeLeft"
            | "hairVolumeRight"
            | "retouchHairRemove"
            | "retouchHairRemoveBg"
            | "retouchHairRemovePerson"
            | "retouchHairStrand"
            | "retouchHairFlyaway"
            | "retouchHairSmooth"
            | "retouchHairGloss"
            | "retouchHairGray"
            | "retouchHairColorUnify"
            | "hairColorCatalog"
            | "hairColorPreset"
            | "hairColorAmount"
    ) {
        Some(PresetGroups::MAKEUP_HAIR)
    } else if matches!(
        key,
        "retouchHandVeins"
            | "retouchHandNeutral"
            | "retouchFootVeins"
            | "bodySlim"
            | "bodySlimInc"
            | "bodyFluency"
            | "bodyHeight"
            | "upperBodyLen"
            | "waistLen"
            | "longLegs"
            | "longLegsThigh"
            | "longLegsCalf"
            | "thigh"
            | "calf"
            | "littleHead"
            | "neckLen"
            | "slimNeck"
            | "swanNeck"
            | "rightShoulder"
            | "shoulderWidth"
            | "slimArm"
            | "chestEnlarge"
            | "chestLift"
            | "slimWaist"
            | "hips"
            | "pregnantProtect"
            | "bodyBgProtect"
            | "retouchClothesCoarse"
            | "retouchClothesTopCoarse"
            | "retouchClothesBottomCoarse"
            | "retouchClothesDetail"
            | "retouchClothesTopDetail"
            | "retouchClothesBottomDetail"
    ) {
        Some(PresetGroups::BODY_CLOTHES)
    } else {
        None
    }
}

fn is_optional_beauty_key(key: &str) -> bool {
    matches!(
        key,
        "makeupPresets"
            | "reshapeSidesVersion"
            | "eyeDistLeft"
            | "eyeDistRight"
            | "foreheadWidthLeft"
            | "foreheadWidthRight"
            | "foreheadHeightLeft"
            | "foreheadHeightRight"
            | "browDistLeft"
            | "browDistRight"
    )
}

const LEGACY_MAKEUP_KEYS: [&str; 8] = [
    "makeupTheme",
    "makeupThemeAmount",
    "makeupLipColor",
    "makeupLipAmount",
    "makeupBlushColor",
    "makeupBlushAmount",
    "makeupContactPreset",
    "makeupContactAmount",
];

const RESHAPE_SIDE_KEYS: [&str; 9] = [
    "reshapeSidesVersion",
    "eyeDistLeft",
    "eyeDistRight",
    "foreheadWidthLeft",
    "foreheadWidthRight",
    "foreheadHeightLeft",
    "foreheadHeightRight",
    "browDistLeft",
    "browDistRight",
];

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditPreset {
    pub version: u32,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub favorite: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_curves: Option<bool>,
    pub adjustments: Map<String, Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beauty: Option<Map<String, Value>>,
    pub curves: CurveBank,
}

impl EditPreset {
    /// Legacy v1 capture: captures all global `edit_key` adjustments and curves, excluding beauty/local/crop.
    pub fn capture(name: String, params: AdjustParams, curves: CurveBank) -> Result<Self> {
        let Value::Object(values) = serde_json::to_value(params)? else {
            anyhow::bail!("invalid adjustment object");
        };
        let preset = Self {
            version: 1,
            name,
            category: None,
            favorite: false,
            include_curves: None,
            adjustments: values.into_iter().filter(|(key, _)| edit_key(key)).collect(),
            beauty: None,
            curves,
        };
        preset.validate()?;
        Ok(preset)
    }

    /// Modular studio preset capture supporting any combination of Color/Tone/Curves/Detail/Effects/Lens
    /// and Portrait Beauty groups (excluding retired/blocked/per-photo fields).
    pub fn capture_modular(
        name: String,
        category: Option<String>,
        params: AdjustParams,
        curves: CurveBank,
        groups: PresetGroups,
    ) -> Result<Self> {
        anyhow::ensure!(!groups.is_empty(), "请至少选择一组参数");
        let mut canonical = params;
        canonical.normalize_reshape_key();
        let Value::Object(values) = serde_json::to_value(canonical)? else {
            anyhow::bail!("invalid adjustment object");
        };
        let mut adjustments = Map::new();
        let mut beauty_map = Map::new();
        for (key, value) in values {
            if let Some(g) = modular_edit_group(&key) {
                if groups.contains(g) {
                    adjustments.insert(key, value);
                }
            } else if let Some(g) = beauty_group_for_key(&key) {
                if groups.contains(g) {
                    beauty_map.insert(key, value);
                }
            }
        }
        // Prevent MakeupPresetsV2 + legacy makeup fields from co-existing in a saved preset.
        if beauty_map.contains_key("makeupPresets") {
            for k in LEGACY_MAKEUP_KEYS {
                beauty_map.remove(k);
            }
        }
        let include_curves = groups.contains(PresetGroups::CURVES);
        let category = category
            .map(|c| c.trim().to_owned())
            .filter(|c| !c.is_empty());
        let preset = Self {
            version: 1,
            name,
            category,
            favorite: false,
            include_curves: Some(include_curves),
            adjustments,
            beauty: (!beauty_map.is_empty()).then_some(beauty_map),
            curves: if include_curves {
                curves
            } else {
                identity_curves()
            },
        };
        preset.validate()?;
        Ok(preset)
    }

    pub fn has_curves(&self) -> bool {
        self.include_curves.unwrap_or(true)
    }

    pub fn has_color(&self) -> bool {
        !self.adjustments.is_empty() || self.has_curves()
    }

    pub fn has_beauty(&self) -> bool {
        self.beauty.as_ref().is_some_and(|m| !m.is_empty())
    }

    pub fn groups(&self) -> PresetGroups {
        let mut g = PresetGroups::NONE;
        for key in self.adjustments.keys() {
            if let Some(group) = modular_edit_group(key) {
                g.insert(group);
            }
        }
        if self.has_curves() {
            g.insert(PresetGroups::CURVES);
        }
        if let Some(beauty) = &self.beauty {
            for key in beauty.keys() {
                if let Some(group) = beauty_group_for_key(key) {
                    g.insert(group);
                }
            }
        }
        g
    }

    pub fn scope_summary(&self) -> String {
        let labels = self.groups().summary_labels();
        if labels.is_empty() {
            "全局调整".into()
        } else if labels.len() <= 3 {
            labels.join(" · ")
        } else {
            format!("{} · {} 等 {} 组", labels[0], labels[1], labels.len())
        }
    }

    pub fn content_eq(&self, other: &Self) -> bool {
        self.version == other.version
            && self.name == other.name
            && self.category == other.category
            && self.favorite == other.favorite
            && self.include_curves == other.include_curves
            && self.adjustments == other.adjustments
            && self.beauty == other.beauty
            && self.curves == other.curves
    }

    pub fn validate(&self) -> Result<()> {
        anyhow::ensure!(self.version == 1, "不支持的预设版本 {}", self.version);
        anyhow::ensure!(
            !self.name.trim().is_empty()
                && self.name.chars().count() <= 80
                && !self.name.chars().any(char::is_control),
            "预设名称无效"
        );
        if let Some(cat) = &self.category {
            anyhow::ensure!(
                cat.chars().count() <= 40 && !cat.chars().any(char::is_control),
                "预设分类名称无效"
            );
        }
        let Value::Object(mut defaults) = serde_json::to_value(AdjustParams::default())? else {
            unreachable!()
        };
        for (key, value) in &self.adjustments {
            anyhow::ensure!(
                edit_key(key) && defaults.contains_key(key),
                "预设包含不支持的编辑项：{key}"
            );
            validate_values(value)?;
            if let Some(number) = value.as_f64() {
                let (low, high) = match key.as_str() {
                    "exposure" => (-5.0, 5.0),
                    "kelvin" => (0.0, 12500.0),
                    "levelsInBlack" | "levelsInWhite" | "levelsOutBlack" | "levelsOutWhite"
                    | "bwEnabled" | "applyCurve" => (0.0, 1.0),
                    "levelsGamma" => (0.2, 5.0),
                    "sharpenRadius" => (0.5, 3.0),
                    "grainSize" => (0.0, 4.0),
                    "profileAmount" | "lensDistortionAmount" | "lensTcaAmount"
                    | "lensVignetteAmount" => (0.0, 200.0),
                    "lensProfileMode" => (0.0, 4.0),
                    "lensAutoCrop" => (0.0, 1.0),
                    "sharpen" => (0.0, 150.0),
                    "profileId" => (0.0, (crate::profiles::PROFILES.len() - 1) as f64),
                    "pointCount" => (0.0, 8.0),
                    "vignetteStyle" => (0.0, 2.0),
                    "hdrMaxEv" => (0.0, 5.0),
                    "noiseReduction"
                    | "noiseReductionDetail"
                    | "noiseReductionContrast"
                    | "colorNoise"
                    | "colorNoiseDetail"
                    | "colorNoiseSmoothness"
                    | "sharpenDetail"
                    | "sharpenMasking"
                    | "grainAmount"
                    | "vignetteMid"
                    | "vignetteFeather"
                    | "vignetteHighlights"
                    | "grainRoughness"
                    | "gradingBlending"
                    | "fade"
                    | "softGlow"
                    | "portraitBlur"
                    | "colorDispersion"
                    | "radialBlur" => (0.0, 100.0),
                    _ => (-100.0, 100.0),
                };
                anyhow::ensure!(number >= low && number <= high, "预设 {key} 超出范围");
                if matches!(
                    key.as_str(),
                    "pointCount" | "profileId" | "vignetteStyle" | "lensProfileMode"
                        | "lensAutoCrop"
                ) {
                    anyhow::ensure!(number.fract() == 0.0, "预设 {key} 必须为整数");
                }
            }
            defaults.insert(key.clone(), value.clone());
        }
        let params: AdjustParams = serde_json::from_value(Value::Object(defaults))?;
        anyhow::ensure!(
            params
                .hsl
                .iter()
                .flatten()
                .chain(params.bw_mix.iter())
                .all(|v| (-100.0..=100.0).contains(v)),
            "预设颜色混合数值超出范围"
        );
        anyhow::ensure!(
            params.color_grading.iter().all(|[h, s, l]| {
                (0.0..=360.0).contains(h)
                    && (0.0..=100.0).contains(s)
                    && (-100.0..=100.0).contains(l)
            }),
            "预设分级色轮超出范围"
        );
        HalideParameterSnapshot::new(1, params, std::iter::empty())?;

        if let Some(beauty) = &self.beauty {
            let Value::Object(mut b_defaults) = serde_json::to_value(AdjustParams::default())?
            else {
                unreachable!()
            };
            for (key, value) in beauty {
                anyhow::ensure!(
                    beauty_group_for_key(key).is_some()
                        && (b_defaults.contains_key(key) || is_optional_beauty_key(key)),
                    "预设包含不支持的人像美颜项：{key}"
                );
                if key == "makeupPresets" {
                    validate_makeup_json(value)?;
                } else {
                    validate_values(value)?;
                    if let Some(number) = value.as_f64() {
                        validate_beauty_number(key, number)?;
                    }
                }
                b_defaults.insert(key.clone(), value.clone());
            }
            let mut b_params: AdjustParams = serde_json::from_value(Value::Object(b_defaults))?;
            b_params.canonicalize_reshape_sides()?;
            b_params.validate_skin_texture()?;
            b_params.eyelight_params()?;
            // Validate Halide contract (clearing Option<MakeupPresetsV2> whose OverrideState::None
            // serializes as null, which HalideParameterSnapshot's scalar finite walker doesn't handle).
            let mut halide_check = b_params;
            halide_check.makeup_presets = None;
            HalideParameterSnapshot::new(1, halide_check, std::iter::empty())?;
        }

        for curve in &self.curves {
            anyhow::ensure!((2..=4096).contains(&curve.len()), "曲线点数必须为 2 至 4096");
            let mut previous = -1.0;
            for &(x, y) in curve {
                anyhow::ensure!(
                    x.is_finite()
                        && y.is_finite()
                        && (0.0..=1.0).contains(&x)
                        && (0.0..=1.0).contains(&y)
                        && x > previous,
                    "预设曲线必须有限、递增且在 0 至 1 内"
                );
                previous = x;
            }
        }
        Ok(())
    }

    pub fn apply(&self, current: AdjustParams) -> Result<(AdjustParams, CurveBank)> {
        self.validate()?;
        let Value::Object(mut values) = serde_json::to_value(current)? else {
            unreachable!()
        };
        values.extend(self.adjustments.clone());
        if let Some(beauty) = &self.beauty {
            merge_beauty_json(&mut values, beauty);
        }
        let mut params: AdjustParams = serde_json::from_value(Value::Object(values))?;
        params.normalize_reshape_key();
        Ok((params, self.curves.clone()))
    }

    /// Applies this preset over `(base_params, base_curves)` at `strength` percent (`0..=150`),
    /// adapting RAW↔JPEG WB & chroma denoise cleanly, preserving destination curves when
    /// `include_curves == Some(false)`, and preventing `MakeupPresetsV2` conflicts with legacy makeup.
    pub fn apply_with_strength(
        &self,
        base_params: AdjustParams,
        base_curves: &CurveBank,
        dest_is_raw: bool,
        strength: f32,
    ) -> Result<(AdjustParams, CurveBank)> {
        self.validate()?;
        let t = if strength.is_finite() {
            (strength / 100.0).clamp(0.0, 1.5)
        } else {
            1.0
        };
        if t <= 1e-4 {
            return Ok((base_params, base_curves.clone()));
        }

        let Value::Object(mut values) = serde_json::to_value(base_params)? else {
            unreachable!()
        };
        merge_adjustments_smart(&mut values, &self.adjustments, &base_params, dest_is_raw);
        if let Some(beauty) = &self.beauty {
            merge_beauty_json(&mut values, beauty);
        }
        let mut full: AdjustParams = serde_json::from_value(Value::Object(values))?;
        // Never allow a preset to enable blocked/disabled endpoints on the destination.
        full.retouch_eyelid_tape = base_params.retouch_eyelid_tape;
        full.retouch_eyelid_tape_left = base_params.retouch_eyelid_tape_left;
        full.retouch_eyelid_tape_right = base_params.retouch_eyelid_tape_right;
        full.normalize_reshape_key();

        let target_curves = if self.has_curves() {
            &self.curves
        } else {
            base_curves
        };
        if (t - 1.0).abs() <= 1e-4 {
            return Ok((full, target_curves.clone()));
        }

        let out_params = interpolate_params(&base_params, &full, t);
        let out_curves = if self.has_curves() {
            interpolate_curves(base_curves, target_curves, t)
        } else {
            base_curves.clone()
        };
        Ok((out_params, out_curves))
    }

    pub fn load(path: &Path) -> Result<Self> {
        let file = fs::File::open(path).with_context(|| format!("打开预设 {}", path.display()))?;
        anyhow::ensure!(file.metadata()?.len() <= MAX_PRESET_BYTES, "预设文件过大");
        let preset: Self = serde_json::from_reader(file).context("读取预设 JSON")?;
        preset.validate()?;
        Ok(preset)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        self.validate()?;
        let bytes = serde_json::to_vec_pretty(self)?;
        anyhow::ensure!(bytes.len() as u64 <= MAX_PRESET_BYTES, "预设文件过大");
        let parent = path.parent().context("预设路径无目录")?;
        fs::create_dir_all(parent)?;
        let temporary = parent.join(format!(
            ".preset-{}-{}.tmp",
            std::process::id(),
            NEXT_SAVE.fetch_add(1, Ordering::Relaxed)
        ));
        let result = (|| -> Result<()> {
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
            drop(file);
            fs::rename(&temporary, path)?;
            pm_cache::blob::fsync_dir(parent).context("预设已保存，但目录同步失败")
        })();
        if result.is_err() {
            let _ = fs::remove_file(&temporary);
        }
        result
    }
}

fn validate_beauty_number(key: &str, number: f64) -> Result<()> {
    let (low, high, integer) = match key {
        "hairColorCatalog" => (1.0, 3.0, true),
        "hairColorPreset" => (0.0, 13.0, true),
        "skinTonePreset" => (0.0, 8.0, true),
        "eyelightPreset" => (0.0, 12.0, true),
        "makeupTheme" => (0.0, 7.0, true),
        "makeupContactPreset" | "makeupBlushColor" => (0.0, 8.0, true),
        "makeupLipColor" => (0.0, 10.0, true),
        "eyeSymRef" => (0.0, 2.0, true),
        "relightPreset" => (0.0, 6.0, true),
        "relightActiveSlot" => (0.0, 3.0, true),
        "relightAmbient" | "relightNormalStrength" => (0.0, 200.0, false),
        "reshapeSidesVersion" => (1.0, 1.0, true),
        "eyelightRotation" => (-180.0, 180.0, false),
        "skinPickerR" | "skinPickerG" | "skinPickerB" => (0.0, 255.0, false),
        "bodyBgProtect" => (0.0, 1.0, false),
        "skinGlow"
        | "skinTexture"
        | "skinTemperature"
        | "skinTint"
        | "faceBright"
        | "retouchHairColorUnify"
        | "browEnhance"
        | "eyeMakeupEnhance"
        | "eyeMakeupSat"
        | "eyeMakeupLuma"
        | "lipEnhance"
        | "lipSat"
        | "lipLuma"
        | "eyelightOffsetX"
        | "eyelightOffsetY"
        | "faceSmall"
        | "vFace"
        | "vFaceLeft"
        | "vFaceRight"
        | "temple"
        | "templeLeft"
        | "templeRight"
        | "faceWidth"
        | "faceWidthLeft"
        | "faceWidthRight"
        | "quangu"
        | "quanguLeft"
        | "quanguRight"
        | "hegu"
        | "heguLeft"
        | "heguRight"
        | "chinLen"
        | "chinSharp"
        | "chinSharpLeft"
        | "chinSharpRight"
        | "shortFace"
        | "chinTuck"
        | "dianxiaba"
        | "shouxiaba"
        | "philtrum"
        | "midFace"
        | "lowerFace"
        | "hairline"
        | "foreheadWidth"
        | "foreheadWidthLeft"
        | "foreheadWidthRight"
        | "foreheadHeight"
        | "foreheadHeightLeft"
        | "foreheadHeightRight"
        | "face3dPitch"
        | "face3dYaw"
        | "face3dRoll"
        | "browThick"
        | "browThickLeft"
        | "browThickRight"
        | "browTilt"
        | "browTiltLeft"
        | "browTiltRight"
        | "browHeight"
        | "browHeightLeft"
        | "browHeightRight"
        | "browDist"
        | "browDistLeft"
        | "browDistRight"
        | "browShape"
        | "browShapeLeft"
        | "browShapeRight"
        | "browLen"
        | "browLenLeft"
        | "browLenRight"
        | "browTail"
        | "browTailLeft"
        | "browTailRight"
        | "eyeSize"
        | "eyeSizeLeft"
        | "eyeSizeRight"
        | "pupilSize"
        | "pupilSizeLeft"
        | "pupilSizeRight"
        | "eyeHeight"
        | "eyeHeightLeft"
        | "eyeHeightRight"
        | "eyeWidth"
        | "eyeWidthLeft"
        | "eyeWidthRight"
        | "eyeDist"
        | "eyeDistLeft"
        | "eyeDistRight"
        | "eyePos"
        | "eyePosLeft"
        | "eyePosRight"
        | "eyeCornerIn"
        | "eyeCornerInLeft"
        | "eyeCornerInRight"
        | "eyeCornerOut"
        | "eyeCornerOutLeft"
        | "eyeCornerOutRight"
        | "eyeLidDown"
        | "eyeLidDownLeft"
        | "eyeLidDownRight"
        | "eyeTilt"
        | "eyeTiltLeft"
        | "eyeTiltRight"
        | "noseSize"
        | "noseLen"
        | "noseWing"
        | "noseBridge"
        | "noseRoot"
        | "noseTip"
        | "noseShift"
        | "mouthSize"
        | "mouthWidth"
        | "mouthPos"
        | "mouthShift"
        | "upperLip"
        | "lowerLip"
        | "mouthM"
        | "mouthTilt"
        | "hairCrown"
        | "hairCrownTop"
        | "hairVolume"
        | "hairVolumeLeft"
        | "hairVolumeRight"
        | "bodySlim"
        | "upperBodyLen"
        | "waistLen"
        | "longLegs"
        | "longLegsThigh"
        | "longLegsCalf"
        | "littleHead"
        | "thigh"
        | "calf"
        | "slimNeck"
        | "neckLen"
        | "shoulderWidth"
        | "slimArm"
        | "chestEnlarge" => (-100.0, 100.0, false),
        _ => (0.0, 100.0, false),
    };
    anyhow::ensure!(number >= low && number <= high, "人像预设 {key} 超出范围");
    if integer {
        anyhow::ensure!(number.fract() == 0.0, "人像预设 {key} 必须为整数");
    }
    Ok(())
}

fn validate_makeup_json(value: &Value) -> Result<()> {
    let parsed: MakeupPresetsV2 =
        serde_json::from_value(value.clone()).context("预设 makeupPresets 格式无效")?;
    anyhow::ensure!(
        parsed.catalog_version == 2,
        "不支持的 makeupPresets 目录版本 {}",
        parsed.catalog_version
    );
    Ok(())
}

fn merge_adjustments_smart(
    values: &mut Map<String, Value>,
    adjustments: &Map<String, Value>,
    base_params: &AdjustParams,
    dest_is_raw: bool,
) {
    let preset_kelvin = adjustments
        .get("kelvin")
        .and_then(Value::as_f64)
        .unwrap_or(0.0) as f32;
    let preset_temp = adjustments
        .get("temperature")
        .and_then(Value::as_f64)
        .unwrap_or(0.0) as f32;
    let preset_nr = adjustments
        .get("noiseReduction")
        .and_then(Value::as_f64)
        .unwrap_or(0.0) as f32;

    for (key, value) in adjustments {
        match key.as_str() {
            // Avoid RAW<->JPEG chroma noise baseline clobbering (25.0 on RAW vs 0.0 on JPEG).
            "colorNoise" => {
                let cn = value.as_f64().unwrap_or(0.0) as f32;
                if dest_is_raw && cn == 0.0 && (base_params.color_noise - 25.0).abs() < 1e-3 {
                    continue;
                }
                if !dest_is_raw
                    && (cn - 25.0).abs() < 1e-3
                    && base_params.color_noise == 0.0
                    && preset_nr == 0.0
                {
                    continue;
                }
                values.insert(key.clone(), value.clone());
            }
            // Never push RAW Kelvin (>0) onto a JPEG/PNG destination (would flip UI into RAW Kelvin mode).
            "kelvin" => {
                if !dest_is_raw {
                    if preset_kelvin > 0.0 && preset_temp == 0.0 {
                        let equiv_temp = ((preset_kelvin - 5500.0) / 100.0).clamp(-45.0, 45.0);
                        values.insert("temperature".into(), Value::from(equiv_temp));
                    }
                    values.insert("kelvin".into(), Value::from(0.0));
                } else if preset_kelvin == 0.0 && preset_temp != 0.0 && base_params.kelvin > 0.0 {
                    let shifted = (base_params.kelvin + preset_temp * 35.0).clamp(2000.0, 12500.0);
                    values.insert("kelvin".into(), Value::from(shifted));
                } else {
                    values.insert(key.clone(), value.clone());
                }
            }
            "temperature" => {
                if !dest_is_raw && preset_kelvin > 0.0 && preset_temp == 0.0 {
                    continue;
                }
                if dest_is_raw && preset_kelvin == 0.0 && preset_temp != 0.0 && base_params.kelvin > 0.0 {
                    values.insert("temperature".into(), Value::from(0.0));
                    continue;
                }
                values.insert(key.clone(), value.clone());
            }
            _ => {
                values.insert(key.clone(), value.clone());
            }
        }
    }
}

fn merge_beauty_json(values: &mut Map<String, Value>, beauty: &Map<String, Value>) {
    let touches_reshape = beauty
        .keys()
        .any(|k| beauty_group_for_key(k) == Some(PresetGroups::RESHAPE));
    if touches_reshape {
        for key in RESHAPE_SIDE_KEYS {
            values.remove(key);
        }
    }
    let has_v2_makeup = beauty.contains_key("makeupPresets");
    let has_legacy_makeup = LEGACY_MAKEUP_KEYS.iter().any(|k| beauty.contains_key(*k));
    if has_v2_makeup {
        for key in LEGACY_MAKEUP_KEYS {
            values.insert(key.into(), Value::from(0.0));
        }
    } else if has_legacy_makeup {
        values.remove("makeupPresets");
    }
    for (key, value) in beauty {
        values.insert(key.clone(), value.clone());
    }
}

#[inline]
fn lerp_clamped(a: f32, b: f32, t: f32, low: f32, high: f32) -> f32 {
    if (a - b).abs() <= 1e-6 {
        a
    } else {
        (a + (b - a) * t).clamp(low, high)
    }
}

fn lerp_opt(a: Option<f32>, b: Option<f32>, master_a: f32, master_b: f32, t: f32) -> Option<f32> {
    if a.is_none() && b.is_none() {
        return None;
    }
    let va = a.unwrap_or(master_a);
    let vb = b.unwrap_or(master_b);
    Some(lerp_clamped(va, vb, t, -100.0, 100.0))
}

fn interpolate_params(base: &AdjustParams, full: &AdjustParams, t: f32) -> AdjustParams {
    let mut out = *full;
    macro_rules! l {
        ($field:ident, $lo:expr, $hi:expr) => {
            out.$field = lerp_clamped(base.$field, full.$field, t, $lo, $hi);
        };
    }

    // Tone & Global
    l!(exposure, -5.0, 5.0);
    l!(hdr_max_ev, 0.0, 5.0);
    l!(sdr_brightness, -100.0, 100.0);
    l!(sdr_contrast, -100.0, 100.0);
    l!(sdr_highlights, -100.0, 100.0);
    l!(sdr_shadows, -100.0, 100.0);
    l!(sdr_whites, -100.0, 100.0);
    l!(sdr_clarity, -100.0, 100.0);
    l!(contrast, -100.0, 100.0);
    l!(saturation, -100.0, 100.0);
    l!(vibrance, -100.0, 100.0);
    l!(highlights, -100.0, 100.0);
    l!(shadows, -100.0, 100.0);
    l!(whites, -100.0, 100.0);
    l!(blacks, -100.0, 100.0);
    l!(temperature, -100.0, 100.0);
    l!(tint, -100.0, 100.0);
    if base.kelvin > 0.0 && full.kelvin > 0.0 {
        l!(kelvin, 2000.0, 12500.0);
    } else if t < 0.5 && full.kelvin != base.kelvin {
        out.kelvin = base.kelvin;
    }
    l!(brightness, -100.0, 100.0);
    l!(texture, -100.0, 100.0);
    l!(clarity, -100.0, 100.0);
    l!(dehaze, -100.0, 100.0);
    l!(calib_rh, -100.0, 100.0);
    l!(calib_rs, -100.0, 100.0);
    l!(calib_gh, -100.0, 100.0);
    l!(calib_gs, -100.0, 100.0);
    l!(calib_bh, -100.0, 100.0);
    l!(calib_bs, -100.0, 100.0);
    l!(sharpen, 0.0, 150.0);
    l!(sharpen_radius, 0.5, 3.0);
    l!(sharpen_detail, 0.0, 100.0);
    l!(sharpen_masking, 0.0, 100.0);
    l!(noise_reduction, 0.0, 100.0);
    l!(noise_reduction_detail, 0.0, 100.0);
    l!(noise_reduction_contrast, 0.0, 100.0);
    l!(color_noise, 0.0, 100.0);
    l!(color_noise_detail, 0.0, 100.0);
    l!(color_noise_smoothness, 0.0, 100.0);
    l!(grain_amount, 0.0, 100.0);
    l!(grain_size, 0.0, 4.0);
    l!(grain_roughness, 0.0, 100.0);
    l!(vignette, -100.0, 100.0);
    l!(vignette_mid, 0.0, 100.0);
    l!(vignette_feather, 0.0, 100.0);
    l!(vignette_roundness, -100.0, 100.0);
    l!(vignette_highlights, 0.0, 100.0);
    l!(distortion, -100.0, 100.0);
    l!(chromatic_aberration, -100.0, 100.0);
    l!(defringe_amount, 0.0, 100.0);
    l!(lens_blur_amount, 0.0, 100.0);
    l!(lens_blur_focus, 0.0, 1.0);
    l!(lens_blur_range, 0.05, 0.5);
    l!(lens_blur_catseye, 0.0, 100.0);
    if t < 0.5 {
        out.tone_mapping_mode = base.tone_mapping_mode;
        out.wb_model_version = base.wb_model_version;
        out.calibration_version = base.calibration_version;
        out.grain_version = base.grain_version;
    }
    l!(lens_distortion_amount, 0.0, 200.0);
    l!(lens_tca_amount, 0.0, 200.0);
    l!(lens_vignette_amount, 0.0, 200.0);
    l!(grading_blending, 0.0, 100.0);
    l!(grading_balance, -100.0, 100.0);
    l!(profile_amount, 0.0, 200.0);
    l!(fade, 0.0, 100.0);
    l!(soft_glow, 0.0, 100.0);
    l!(portrait_blur, 0.0, 100.0);
    l!(color_dispersion, 0.0, 100.0);
    l!(radial_blur, 0.0, 100.0);

    for i in 0..4 {
        out.parametric_regions[i] = lerp_clamped(
            base.parametric_regions[i],
            full.parametric_regions[i],
            t,
            -100.0,
            100.0,
        );
    }
    for i in 0..8 {
        for c in 0..3 {
            out.hsl[i][c] = lerp_clamped(base.hsl[i][c], full.hsl[i][c], t, -100.0, 100.0);
        }
        out.bw_mix[i] = lerp_clamped(base.bw_mix[i], full.bw_mix[i], t, -100.0, 100.0);
    }
    for i in 0..4 {
        out.color_grading[i][0] = full.color_grading[i][0];
        out.color_grading[i][1] = lerp_clamped(
            base.color_grading[i][1],
            full.color_grading[i][1],
            t,
            0.0,
            100.0,
        );
        out.color_grading[i][2] = lerp_clamped(
            base.color_grading[i][2],
            full.color_grading[i][2],
            t,
            -100.0,
            100.0,
        );
    }
    for i in 0..out.point_colors.len() {
        out.point_colors[i].hue_shift = lerp_clamped(
            base.point_colors[i].hue_shift,
            full.point_colors[i].hue_shift,
            t,
            -100.0,
            100.0,
        );
        out.point_colors[i].sat_shift = lerp_clamped(
            base.point_colors[i].sat_shift,
            full.point_colors[i].sat_shift,
            t,
            -100.0,
            100.0,
        );
        out.point_colors[i].lum_shift = lerp_clamped(
            base.point_colors[i].lum_shift,
            full.point_colors[i].lum_shift,
            t,
            -100.0,
            100.0,
        );
    }
    if full.bw_enabled != base.bw_enabled {
        out.bw_enabled = if t >= 0.5 {
            full.bw_enabled
        } else {
            base.bw_enabled
        };
    }

    // Portrait Beauty — Blemish & Skin
    l!(retouch_blemish, 0.0, 100.0);
    l!(retouch_acne, 0.0, 100.0);
    l!(retouch_spot, 0.0, 100.0);
    l!(deoil, 0.0, 100.0);
    l!(dark_circle, 0.0, 100.0);
    l!(retouch_eye_bag, 0.0, 100.0);
    l!(retouch_aegyosal_keep, 0.0, 100.0);
    l!(retouch_lip_wrinkles, 0.0, 100.0);
    l!(retouch_double_chin, 0.0, 100.0);
    l!(retouch_double_chin_fold, 0.0, 100.0);
    l!(retouch_double_chin_shadow, 0.0, 100.0);
    l!(retouch_jawline, 0.0, 100.0);
    l!(retouch_beard, 0.0, 100.0);
    l!(retouch_beard_shadow, 0.0, 100.0);
    l!(retouch_beard_stubble, 0.0, 100.0);
    l!(retouch_neck_wrinkles, 0.0, 100.0);
    l!(retouch_forehead_wrinkles, 0.0, 100.0);
    l!(retouch_frown_wrinkles, 0.0, 100.0);
    l!(retouch_crow_feet, 0.0, 100.0);
    l!(retouch_nasal_wrinkles, 0.0, 100.0);
    l!(retouch_nasolabial_folds, 0.0, 100.0);
    l!(retouch_nasolabial_folds_left, 0.0, 100.0);
    l!(retouch_nasolabial_folds_right, 0.0, 100.0);
    l!(retouch_cheek_wrinkles, 0.0, 100.0);
    l!(retouch_marionette_lines, 0.0, 100.0);
    l!(retouch_perioral_wrinkles, 0.0, 100.0);
    l!(retouch_body_blemish, 0.0, 100.0);
    l!(retouch_armpit_fold, 0.0, 100.0);
    l!(retouch_stretch_marks, 0.0, 100.0);
    l!(retouch_tattoo_remove, 0.0, 100.0);

    l!(retouch_neutral_gray, 0.0, 100.0);
    l!(retouch_body_neutral_gray, 0.0, 100.0);
    l!(retouch_textured_smooth, 0.0, 100.0);
    l!(face_hl_smooth, 0.0, 100.0);
    l!(face_hl_high, 0.0, 100.0);
    l!(face_hl_low, 0.0, 100.0);
    l!(retouch_body_hlsmooth, 0.0, 100.0);
    l!(body_hl_high, 0.0, 100.0);
    l!(body_hl_low, 0.0, 100.0);
    l!(face_moisturize, 0.0, 100.0);
    l!(body_moisturize, 0.0, 100.0);
    l!(retouch_clavicle, 0.0, 100.0);
    l!(skin_smooth, 0.0, 100.0);
    l!(neutral_gray_stereoscopic, 0.0, 100.0);
    l!(retouch_feature_lighting, 0.0, 100.0);
    l!(retouch_contour_lighting, 0.0, 100.0);
    l!(retouch_plump, 0.0, 100.0);
    l!(skin_glow, -100.0, 100.0);
    l!(skin_texture, -100.0, 100.0);
    l!(skin_clarity, 0.0, 100.0);
    l!(skin_translucency, 0.0, 100.0);
    l!(skin_whiten, 0.0, 100.0);
    l!(skin_ruddy, 0.0, 100.0);
    l!(retouch_face_skin_unify, 0.0, 100.0);
    l!(body_skin_uniform, 0.0, 100.0);
    l!(skin_tone_preset_amount, 0.0, 100.0);
    l!(skin_temperature, -100.0, 100.0);
    l!(skin_tint, -100.0, 100.0);
    l!(face_bright, -100.0, 100.0);
    l!(skin_picker_amount, 0.0, 100.0);

    // Portrait Beauty — Face Reshape
    l!(face_slim, 0.0, 100.0);
    l!(face_slim_left, 0.0, 100.0);
    l!(face_slim_right, 0.0, 100.0);
    l!(face_fluency, 0.0, 100.0);
    l!(face_small, -100.0, 100.0);
    l!(short_face, -100.0, 100.0);
    l!(v_face, -100.0, 100.0);
    l!(v_face_left, -100.0, 100.0);
    l!(v_face_right, -100.0, 100.0);
    l!(temple, -100.0, 100.0);
    l!(temple_left, -100.0, 100.0);
    l!(temple_right, -100.0, 100.0);
    l!(face_width, -100.0, 100.0);
    l!(face_width_left, -100.0, 100.0);
    l!(face_width_right, -100.0, 100.0);
    l!(quangu, -100.0, 100.0);
    l!(quangu_left, -100.0, 100.0);
    l!(quangu_right, -100.0, 100.0);
    l!(hegu, -100.0, 100.0);
    l!(hegu_left, -100.0, 100.0);
    l!(hegu_right, -100.0, 100.0);
    l!(chin_len, -100.0, 100.0);
    l!(chin_sharp, -100.0, 100.0);
    l!(chin_sharp_left, -100.0, 100.0);
    l!(chin_sharp_right, -100.0, 100.0);
    l!(chin_tuck, -100.0, 100.0);
    l!(dianxiaba, -100.0, 100.0);
    l!(shouxiaba, -100.0, 100.0);
    l!(philtrum, -100.0, 100.0);
    l!(mid_face, -100.0, 100.0);
    l!(lower_face, -100.0, 100.0);
    l!(hairline, -100.0, 100.0);
    l!(forehead_width, -100.0, 100.0);
    l!(forehead_height, -100.0, 100.0);
    l!(face3d_pitch, -100.0, 100.0);
    l!(face3d_yaw, -100.0, 100.0);
    l!(face3d_roll, -100.0, 100.0);
    l!(brow_thick, -100.0, 100.0);
    l!(brow_thick_left, -100.0, 100.0);
    l!(brow_thick_right, -100.0, 100.0);
    l!(brow_tilt, -100.0, 100.0);
    l!(brow_tilt_left, -100.0, 100.0);
    l!(brow_tilt_right, -100.0, 100.0);
    l!(brow_height, -100.0, 100.0);
    l!(brow_height_left, -100.0, 100.0);
    l!(brow_height_right, -100.0, 100.0);
    l!(brow_dist, -100.0, 100.0);
    l!(brow_shape, -100.0, 100.0);
    l!(brow_shape_left, -100.0, 100.0);
    l!(brow_shape_right, -100.0, 100.0);
    l!(brow_len, -100.0, 100.0);
    l!(brow_len_left, -100.0, 100.0);
    l!(brow_len_right, -100.0, 100.0);
    l!(brow_tail, -100.0, 100.0);
    l!(brow_tail_left, -100.0, 100.0);
    l!(brow_tail_right, -100.0, 100.0);
    l!(eye_size, -100.0, 100.0);
    l!(eye_size_left, -100.0, 100.0);
    l!(eye_size_right, -100.0, 100.0);
    l!(pupil_size, -100.0, 100.0);
    l!(pupil_size_left, -100.0, 100.0);
    l!(pupil_size_right, -100.0, 100.0);
    l!(eye_height, -100.0, 100.0);
    l!(eye_height_left, -100.0, 100.0);
    l!(eye_height_right, -100.0, 100.0);
    l!(eye_width, -100.0, 100.0);
    l!(eye_width_left, -100.0, 100.0);
    l!(eye_width_right, -100.0, 100.0);
    l!(eye_dist, -100.0, 100.0);
    l!(eye_pos, -100.0, 100.0);
    l!(eye_pos_left, -100.0, 100.0);
    l!(eye_pos_right, -100.0, 100.0);
    l!(eye_corner_in, -100.0, 100.0);
    l!(eye_corner_in_left, -100.0, 100.0);
    l!(eye_corner_in_right, -100.0, 100.0);
    l!(eye_corner_out, -100.0, 100.0);
    l!(eye_corner_out_left, -100.0, 100.0);
    l!(eye_corner_out_right, -100.0, 100.0);
    l!(eye_lid_down, -100.0, 100.0);
    l!(eye_lid_down_left, -100.0, 100.0);
    l!(eye_lid_down_right, -100.0, 100.0);
    l!(eye_tilt, -100.0, 100.0);
    l!(eye_tilt_left, -100.0, 100.0);
    l!(eye_tilt_right, -100.0, 100.0);
    l!(nose_size, -100.0, 100.0);
    l!(nose_len, -100.0, 100.0);
    l!(nose_wing, -100.0, 100.0);
    l!(nose_bridge, -100.0, 100.0);
    l!(nose_root, -100.0, 100.0);
    l!(nose_tip, -100.0, 100.0);
    l!(nose_shift, -100.0, 100.0);
    l!(mouth_size, -100.0, 100.0);
    l!(mouth_width, -100.0, 100.0);
    l!(mouth_pos, -100.0, 100.0);
    l!(mouth_shift, -100.0, 100.0);
    l!(upper_lip, -100.0, 100.0);
    l!(lower_lip, -100.0, 100.0);
    l!(mouth_m, -100.0, 100.0);
    l!(mouth_tilt, -100.0, 100.0);

    out.eye_dist_left = lerp_opt(
        base.eye_dist_left,
        full.eye_dist_left,
        base.eye_dist,
        full.eye_dist,
        t,
    );
    out.eye_dist_right = lerp_opt(
        base.eye_dist_right,
        full.eye_dist_right,
        base.eye_dist,
        full.eye_dist,
        t,
    );
    out.brow_dist_left = lerp_opt(
        base.brow_dist_left,
        full.brow_dist_left,
        base.brow_dist,
        full.brow_dist,
        t,
    );
    out.brow_dist_right = lerp_opt(
        base.brow_dist_right,
        full.brow_dist_right,
        base.brow_dist,
        full.brow_dist,
        t,
    );
    out.forehead_width_left = lerp_opt(
        base.forehead_width_left,
        full.forehead_width_left,
        base.forehead_width,
        full.forehead_width,
        t,
    );
    out.forehead_width_right = lerp_opt(
        base.forehead_width_right,
        full.forehead_width_right,
        base.forehead_width,
        full.forehead_width,
        t,
    );
    out.forehead_height_left = lerp_opt(
        base.forehead_height_left,
        full.forehead_height_left,
        base.forehead_height,
        full.forehead_height,
        t,
    );
    out.forehead_height_right = lerp_opt(
        base.forehead_height_right,
        full.forehead_height_right,
        base.forehead_height,
        full.forehead_height,
        t,
    );
    out.normalize_reshape_key();

    // Eyes, Teeth, Makeup, Hair, Body, Clothes
    l!(smile, 0.0, 100.0);
    l!(smile_3d, 0.0, 100.0);
    l!(retouch_teeth_blemish, 0.0, 100.0);
    l!(teeth_white, 0.0, 100.0);
    l!(teeth_brightness, 0.0, 100.0);
    l!(teeth_desaturation, 0.0, 100.0);
    l!(gum_reduce, 0.0, 100.0);
    l!(gum_reduce_left, 0.0, 100.0);
    l!(gum_reduce_right, 0.0, 100.0);
    l!(eye_sym, 0.0, 100.0);
    l!(eye_sym_hori, 0.0, 100.0);
    l!(eye_sym_size, 0.0, 100.0);
    l!(eye_bright, 0.0, 100.0);
    l!(eye_bright_white, 0.0, 100.0);
    l!(eye_bright_highlight, 0.0, 100.0);
    l!(eye_bright_pupil, 0.0, 100.0);
    l!(retouch_eye_redness, 0.0, 100.0);
    l!(eye_red, 0.0, 100.0);
    l!(retouch_glasses_glare, 0.0, 100.0);
    l!(retouch_eyelid, 0.0, 100.0);
    l!(retouch_eyelid_width, 0.0, 100.0);
    l!(retouch_eyelid_length, 0.0, 100.0);
    l!(retouch_eyelid_medial_height, 0.0, 100.0);
    l!(retouch_eyelid_lateral_height, 0.0, 100.0);
    l!(retouch_eyelid_medial_length, 0.0, 100.0);
    l!(retouch_eyelid_lateral_length, 0.0, 100.0);
    l!(eyelight_amount, 0.0, 100.0);
    l!(eyelight_left, 0.0, 100.0);
    l!(eyelight_right, 0.0, 100.0);
    l!(stereo_highlight, 0.0, 100.0);
    l!(stereo_shadow, 0.0, 100.0);
    l!(brow_enhance, -100.0, 100.0);
    l!(eye_makeup_enhance, -100.0, 100.0);
    l!(eye_makeup_sat, -100.0, 100.0);
    l!(eye_makeup_luma, -100.0, 100.0);
    l!(eye_makeup_stereo, 0.0, 100.0);
    l!(lip_enhance, -100.0, 100.0);
    l!(lip_sat, -100.0, 100.0);
    l!(lip_luma, -100.0, 100.0);
    l!(lip_stereo, 0.0, 100.0);
    l!(silkworm, 0.0, 100.0);
    l!(retouch_makeup_removal, 0.0, 100.0);
    l!(makeup_theme_amount, 0.0, 100.0);
    l!(makeup_contact_amount, 0.0, 100.0);
    l!(makeup_blush_amount, 0.0, 100.0);
    l!(makeup_lip_amount, 0.0, 100.0);
    if let Some(mut mp) = full.makeup_presets {
        if let OverrideState::Preset(ref mut theme) = mp.theme {
            theme.degree = (theme.degree * t).clamp(0.0, 100.0);
        }
        if let OverrideState::Preset(ref mut blush) = mp.blush {
            blush.degree = (blush.degree * t).clamp(0.0, 100.0);
        }
        if let OverrideState::Preset(ref mut contact) = mp.contact {
            contact.degree = (contact.degree * t).clamp(0.0, 100.0);
        }
        if let OverrideState::Preset(ref mut lip) = mp.lip {
            lip.degree = (lip.degree * t).clamp(0.0, 100.0);
        }
        out.makeup_presets = Some(mp);
    }
    l!(retouch_hair_part, 0.0, 100.0);
    l!(hair_crown, -100.0, 100.0);
    l!(hair_crown_top, -100.0, 100.0);
    l!(hair_volume, -100.0, 100.0);
    l!(hair_volume_left, -100.0, 100.0);
    l!(hair_volume_right, -100.0, 100.0);
    l!(retouch_hair_remove, 0.0, 100.0);
    l!(retouch_hair_remove_bg, 0.0, 100.0);
    l!(retouch_hair_remove_person, 0.0, 100.0);
    l!(retouch_hair_strand, 0.0, 100.0);
    l!(retouch_hair_flyaway, 0.0, 100.0);
    l!(retouch_hair_smooth, 0.0, 100.0);
    l!(retouch_hair_gloss, 0.0, 100.0);
    l!(retouch_hair_gray, 0.0, 100.0);
    l!(retouch_hair_color_unify, -100.0, 100.0);
    l!(hair_color_amount, 0.0, 100.0);
    l!(retouch_hand_veins, 0.0, 100.0);
    l!(retouch_hand_neutral, 0.0, 100.0);
    l!(retouch_foot_veins, 0.0, 100.0);
    l!(body_slim, -100.0, 100.0);
    l!(body_slim_inc, 0.0, 100.0);
    l!(body_fluency, 0.0, 100.0);
    l!(body_height, 0.0, 100.0);
    l!(upper_body_len, -100.0, 100.0);
    l!(waist_len, -100.0, 100.0);
    l!(long_legs, -100.0, 100.0);
    l!(long_legs_thigh, -100.0, 100.0);
    l!(long_legs_calf, -100.0, 100.0);
    l!(thigh, -100.0, 100.0);
    l!(calf, -100.0, 100.0);
    l!(little_head, -100.0, 100.0);
    l!(neck_len, -100.0, 100.0);
    l!(slim_neck, -100.0, 100.0);
    l!(swan_neck, 0.0, 100.0);
    l!(right_shoulder, 0.0, 100.0);
    l!(shoulder_width, -100.0, 100.0);
    l!(slim_arm, -100.0, 100.0);
    l!(chest_enlarge, -100.0, 100.0);
    l!(chest_lift, 0.0, 100.0);
    l!(slim_waist, 0.0, 100.0);
    l!(hips, 0.0, 100.0);
    l!(pregnant_protect, 0.0, 100.0);
    l!(retouch_clothes_coarse, 0.0, 100.0);
    l!(retouch_clothes_top_coarse, 0.0, 100.0);
    l!(retouch_clothes_bottom_coarse, 0.0, 100.0);
    l!(retouch_clothes_detail, 0.0, 100.0);
    l!(retouch_clothes_top_detail, 0.0, 100.0);
    l!(retouch_clothes_bottom_detail, 0.0, 100.0);
    let base_relight_amount = if base.relight_enabled { base.relight_amount } else { 0.0 };
    out.relight_amount = lerp_clamped(base_relight_amount, full.relight_amount, t, 0.0, 100.0);
    l!(relight_ambient, 0.0, 200.0);
    l!(relight_bg_dim, 0.0, 100.0);
    l!(relight_delight, 0.0, 100.0);
    l!(relight_sss, 0.0, 100.0);
    l!(relight_normal_strength, 0.0, 200.0);
    l!(relight_ao, 0.0, 100.0);
    out.relight_anchor = base.relight_anchor;
    out
}

fn eval_curve(points: &[(f32, f32)], x: f32) -> f32 {
    if points.is_empty() {
        return x;
    }
    if x <= points[0].0 {
        return points[0].1;
    }
    let last = points.len() - 1;
    if x >= points[last].0 {
        return points[last].1;
    }
    let idx = points.partition_point(|&(px, _)| px < x);
    if idx == 0 {
        return points[0].1;
    }
    let (x0, y0) = points[idx - 1];
    let (x1, y1) = points[idx];
    let span = (x1 - x0).max(1e-6);
    let frac = ((x - x0) / span).clamp(0.0, 1.0);
    y0 + (y1 - y0) * frac
}

fn interpolate_curves(base: &CurveBank, target: &CurveBank, t: f32) -> CurveBank {
    std::array::from_fn(|ch| {
        if base[ch] == target[ch] {
            return base[ch].clone();
        }
        let mut xs: Vec<f32> = base[ch]
            .iter()
            .chain(target[ch].iter())
            .map(|&(x, _)| x)
            .collect();
        xs.sort_by(f32::total_cmp);
        let mut dedup = Vec::with_capacity(xs.len());
        for x in xs {
            if dedup.last().is_none_or(|&prev: &f32| (x - prev).abs() > 1e-4) {
                dedup.push(x);
            }
        }
        if dedup.len() < 2 {
            return vec![(0.0, 0.0), (1.0, 1.0)];
        }
        dedup
            .into_iter()
            .map(|x| {
                let yb = eval_curve(&base[ch], x);
                let yt = eval_curve(&target[ch], x);
                (x, (yb + (yt - yb) * t).clamp(0.0, 1.0))
            })
            .collect()
    })
}

fn validate_values(value: &Value) -> Result<()> {
    match value {
        Value::Number(number) => anyhow::ensure!(
            number.as_f64().is_some_and(|v| v.is_finite() && v.abs() <= 12500.0),
            "预设数值无效"
        ),
        Value::Array(items) => {
            for item in items {
                validate_values(item)?;
            }
        }
        Value::Object(items) => {
            for item in items.values() {
                validate_values(item)?;
            }
        }
        Value::Bool(_) => {}
        _ => anyhow::bail!("预设只能包含编辑数值"),
    }
    Ok(())
}

/// Curated, read-only studio preset shipped with PixelMaster (Color Grading + Whole-Portrait Beauty).
#[derive(Clone, Debug)]
pub struct BuiltinPreset {
    pub id: &'static str,
    pub group: &'static str,
    pub summary: &'static str,
    pub swatch_rgb: [[u8; 3]; 3],
    pub preset: EditPreset,
}

fn build_color_builtin(
    name: &str,
    category: &str,
    mut params: AdjustParams,
    curves: Option<CurveBank>,
    groups: PresetGroups,
) -> EditPreset {
    params.normalize_reshape_key();
    let curves = curves.unwrap_or_else(identity_curves);
    EditPreset::capture_modular(name.into(), Some(category.into()), params, curves, groups)
        .expect("curated built-in color preset must be valid")
}

fn build_beauty_builtin(
    name: &str,
    category: &str,
    params: AdjustParams,
    groups: PresetGroups,
) -> EditPreset {
    EditPreset::capture_modular(
        name.into(),
        Some(category.into()),
        params,
        identity_curves(),
        groups,
    )
    .expect("curated built-in beauty preset must be valid")
}

/// Returns curated built-in Color Grading (6) & Whole-Portrait Beauty (5) studio presets.
pub fn builtins() -> &'static [BuiltinPreset] {
    static CATALOG: OnceLock<Vec<BuiltinPreset>> = OnceLock::new();
    CATALOG.get_or_init(|| {
        let mut items = Vec::with_capacity(11);

        // 1. 清透人像 (Clean Commercial Portrait)
        {
            let mut p = AdjustParams::default();
            p.exposure = 0.20;
            p.contrast = 4.0;
            p.highlights = -22.0;
            p.shadows = 18.0;
            p.whites = 8.0;
            p.blacks = 5.0;
            p.vibrance = 10.0;
            p.saturation = -3.0;
            p.hsl[1] = [0.0, -5.0, 8.0]; // Orange skin translucent lift
            p.hsl[2] = [0.0, -8.0, 4.0]; // Reduce yellow cast
            let mut curves = identity_curves();
            curves[0] = vec![(0.0, 0.01), (0.25, 0.26), (0.75, 0.78), (1.0, 1.0)];
            items.push(BuiltinPreset {
                id: "builtin:clean-portrait",
                group: "内置 · 人像调色",
                summary: "通透高光与自然暖白肤色",
                swatch_rgb: [[242, 224, 212], [218, 178, 158], [122, 146, 168]],
                preset: build_color_builtin(
                    "清透人像",
                    "人像调色",
                    p,
                    Some(curves),
                    PresetGroups::TONE.union(PresetGroups::COLOR).union(PresetGroups::CURVES),
                ),
            });
        }

        // 2. 冷白棚拍 (Cool Porcelain Editorial)
        {
            let mut p = AdjustParams::default();
            p.exposure = 0.18;
            p.contrast = 6.0;
            p.highlights = -18.0;
            p.shadows = 14.0;
            p.clarity = 5.0;
            p.temperature = -8.0;
            p.tint = 4.0;
            p.vibrance = 6.0;
            p.saturation = -6.0;
            p.hsl[0] = [0.0, -4.0, 6.0];
            p.hsl[1] = [-2.0, -10.0, 10.0];
            p.hsl[2] = [0.0, -16.0, 6.0];
            p.color_grading[0] = [215.0, 6.0, 0.0];
            p.color_grading[2] = [350.0, 4.0, 2.0];
            items.push(BuiltinPreset {
                id: "builtin:cold-porcelain",
                group: "内置 · 人像调色",
                summary: "高级冷白调，抑制肤色偏黄",
                swatch_rgb: [[236, 232, 240], [202, 198, 214], [108, 128, 158]],
                preset: build_color_builtin(
                    "冷白棚拍",
                    "人像调色",
                    p,
                    None,
                    PresetGroups::TONE.union(PresetGroups::COLOR),
                ),
            });
        }

        // 3. 日系奶调 (Japanese Creamy Daylight)
        {
            let mut p = AdjustParams::default();
            p.exposure = 0.25;
            p.contrast = -12.0;
            p.highlights = -28.0;
            p.shadows = 24.0;
            p.blacks = 12.0;
            p.temperature = -4.0;
            p.vibrance = 8.0;
            p.saturation = -8.0;
            p.fade = 8.0;
            p.hsl[3] = [-12.0, -14.0, 6.0];
            p.hsl[4] = [8.0, -10.0, 8.0];
            p.hsl[5] = [-8.0, -12.0, 6.0];
            let mut curves = identity_curves();
            curves[0] = vec![(0.0, 0.03), (0.25, 0.28), (0.75, 0.78), (1.0, 0.98)];
            items.push(BuiltinPreset {
                id: "builtin:japanese-creamy",
                group: "内置 · 人像调色",
                summary: "低反差空气感与青蓝胶片高光",
                swatch_rgb: [[240, 238, 232], [176, 206, 214], [142, 168, 154]],
                preset: build_color_builtin(
                    "日系奶调",
                    "人像调色",
                    p,
                    Some(curves),
                    PresetGroups::TONE
                        .union(PresetGroups::COLOR)
                        .union(PresetGroups::CURVES)
                        .union(PresetGroups::EFFECTS),
                ),
            });
        }

        // 4. 复古港风 (HK Vintage Cinema)
        {
            let mut p = AdjustParams::default();
            p.contrast = 14.0;
            p.highlights = -16.0;
            p.shadows = -6.0;
            p.whites = 6.0;
            p.blacks = -8.0;
            p.temperature = 10.0;
            p.tint = 3.0;
            p.saturation = 4.0;
            p.grain_amount = 14.0;
            p.grain_size = 1.2;
            p.vignette = -12.0;
            p.color_grading[0] = [196.0, 10.0, -2.0];
            p.color_grading[2] = [38.0, 14.0, 0.0];
            let mut curves = identity_curves();
            curves[0] = vec![(0.0, 0.02), (0.22, 0.19), (0.78, 0.82), (1.0, 0.97)];
            items.push(BuiltinPreset {
                id: "builtin:hk-vintage",
                group: "内置 · 人像调色",
                summary: "琥珀暖高光 + 青暗部 + 细胶片颗粒",
                swatch_rgb: [[224, 174, 114], [166, 92, 68], [52, 86, 92]],
                preset: build_color_builtin(
                    "复古港风",
                    "胶片氛围",
                    p,
                    Some(curves),
                    PresetGroups::DEFAULT_COLOR,
                ),
            });
        }

        // 5. 柔光婚纱 (Soft Bridal Glow)
        {
            let mut p = AdjustParams::default();
            p.exposure = 0.15;
            p.contrast = -8.0;
            p.highlights = -35.0;
            p.shadows = 20.0;
            p.whites = -6.0;
            p.blacks = 6.0;
            p.texture = -4.0;
            p.vibrance = 6.0;
            p.soft_glow = 16.0;
            p.color_grading[2] = [42.0, 6.0, 2.0];
            items.push(BuiltinPreset {
                id: "builtin:soft-bridal",
                group: "内置 · 人像调色",
                summary: "保留白纱高光细节与柔和圣光氛围",
                swatch_rgb: [[248, 244, 236], [234, 214, 196], [198, 184, 174]],
                preset: build_color_builtin(
                    "柔光婚纱",
                    "人像调色",
                    p,
                    None,
                    PresetGroups::TONE
                        .union(PresetGroups::COLOR)
                        .union(PresetGroups::DETAIL)
                        .union(PresetGroups::EFFECTS),
                ),
            });
        }

        // 6. 经典黑白 (Classic Silver B&W)
        {
            let mut p = AdjustParams::default();
            p.bw_enabled = 1.0;
            p.bw_mix = [12.0, 24.0, 18.0, -10.0, -8.0, -18.0, 0.0, 6.0];
            p.contrast = 18.0;
            p.highlights = -15.0;
            p.shadows = 8.0;
            p.clarity = 10.0;
            p.grain_amount = 12.0;
            p.vignette = -10.0;
            let mut curves = identity_curves();
            curves[0] = vec![(0.0, 0.0), (0.25, 0.21), (0.75, 0.80), (1.0, 1.0)];
            items.push(BuiltinPreset {
                id: "builtin:classic-bw",
                group: "内置 · 人像调色",
                summary: "银盐人像影调，提亮肤色层次",
                swatch_rgb: [[232, 232, 232], [134, 134, 134], [38, 38, 40]],
                preset: build_color_builtin(
                    "经典黑白",
                    "黑白影调",
                    p,
                    Some(curves),
                    PresetGroups::DEFAULT_COLOR,
                ),
            });
        }

        // 7. 自然清透精修 (Natural Clean Portrait Beauty)
        {
            let mut p = AdjustParams::default();
            p.retouch_blemish = 65.0;
            p.deoil = 30.0;
            p.dark_circle = 42.0;
            p.retouch_eye_bag = 35.0;
            p.retouch_aegyosal_keep = 100.0;
            p.retouch_nasolabial_folds = 28.0;
            p.retouch_neutral_gray = 38.0;
            p.skin_translucency = 18.0;
            p.eye_bright = 22.0;
            p.teeth_white = 25.0;
            items.push(BuiltinPreset {
                id: "builtin:beauty-natural",
                group: "内置 · 人像美颜",
                summary: "保留原生毛孔，轻度祛瑕祛疲惫",
                swatch_rgb: [[245, 214, 198], [226, 182, 162], [198, 152, 134]],
                preset: build_beauty_builtin(
                    "自然清透精修",
                    "人像美颜",
                    p,
                    PresetGroups::BLEMISH
                        .union(PresetGroups::SKIN)
                        .union(PresetGroups::EYES_TEETH),
                ),
            });
        }

        // 8. 商业杂志质感 (Commercial Editorial Retouch)
        {
            let mut p = AdjustParams::default();
            p.retouch_blemish = 80.0;
            p.deoil = 45.0;
            p.dark_circle = 55.0;
            p.retouch_eye_bag = 45.0;
            p.retouch_aegyosal_keep = 100.0;
            p.retouch_lip_wrinkles = 40.0;
            p.retouch_neck_wrinkles = 35.0;
            p.retouch_nasolabial_folds = 40.0;
            p.retouch_neutral_gray = 55.0;
            p.retouch_textured_smooth = 25.0;
            p.retouch_face_skin_unify = 40.0;
            p.skin_translucency = 25.0;
            p.skin_whiten = 20.0;
            p.skin_tone_preset = 1.0;
            p.skin_tone_preset_amount = 30.0;
            p.face_slim = 18.0;
            p.face_fluency = 35.0;
            p.eye_bright = 30.0;
            p.teeth_white = 35.0;
            p.retouch_hair_smooth = 35.0;
            p.retouch_hair_part = 30.0;
            items.push(BuiltinPreset {
                id: "builtin:beauty-commercial",
                group: "内置 · 人像美颜",
                summary: "棚拍中性灰 + 肤色统一 + 轻塑脸",
                swatch_rgb: [[250, 220, 214], [224, 174, 164], [156, 118, 110]],
                preset: build_beauty_builtin(
                    "商业杂志质感",
                    "人像美颜",
                    p,
                    PresetGroups::BLEMISH
                        .union(PresetGroups::SKIN)
                        .union(PresetGroups::RESHAPE)
                        .union(PresetGroups::EYES_TEETH)
                        .union(PresetGroups::MAKEUP_HAIR),
                ),
            });
        }

        // 9. 幼态精致女像 (Youthful Sweet Portrait)
        {
            let mut p = AdjustParams::default();
            p.retouch_blemish = 75.0;
            p.dark_circle = 50.0;
            p.retouch_eye_bag = 40.0;
            p.retouch_aegyosal_keep = 100.0;
            p.retouch_nasolabial_folds = 38.0;
            p.retouch_neutral_gray = 48.0;
            p.skin_whiten = 28.0;
            p.skin_ruddy = 15.0;
            p.skin_tone_preset = 1.0;
            p.skin_tone_preset_amount = 38.0;
            p.face_slim = 24.0;
            p.temple = 18.0;
            p.quangu = -18.0;
            p.face_fluency = 45.0;
            p.face_small = 18.0;
            p.short_face = 24.0;
            p.mid_face = -14.0;
            p.eye_size = 20.0;
            p.pupil_size = 18.0;
            p.nose_size = -22.0;
            p.nose_wing = -20.0;
            p.upper_lip = 14.0;
            p.lower_lip = 22.0;
            p.makeup_theme = 2.0;
            p.makeup_theme_amount = 40.0;
            p.eyelight_preset = 4.0;
            p.eyelight_amount = 45.0;
            items.push(BuiltinPreset {
                id: "builtin:beauty-sweet-youth",
                group: "内置 · 人像美颜",
                summary: "粉白透亮 + 幼态轮廓 + 蜜桃轻妆",
                swatch_rgb: [[250, 220, 214], [236, 152, 156], [208, 128, 134]],
                preset: build_beauty_builtin(
                    "幼态精致女像",
                    "人像美颜",
                    p,
                    PresetGroups::BLEMISH
                        .union(PresetGroups::SKIN)
                        .union(PresetGroups::RESHAPE)
                        .union(PresetGroups::EYES_TEETH)
                        .union(PresetGroups::MAKEUP_HAIR),
                ),
            });
        }

        // 10. 男士清爽质感 (Men's Clean Matte Retouch)
        {
            let mut p = AdjustParams::default();
            p.retouch_blemish = 70.0;
            p.deoil = 50.0;
            p.dark_circle = 45.0;
            p.retouch_eye_bag = 40.0;
            p.retouch_beard_protect = 100.0;
            p.retouch_forehead_wrinkles = 25.0;
            p.retouch_frown_wrinkles = 30.0;
            p.retouch_nasolabial_folds = 22.0;
            p.retouch_jawline = 28.0;
            p.retouch_neutral_gray = 28.0;
            p.skin_glow = -20.0;
            p.skin_texture = 15.0;
            p.skin_clarity = 12.0;
            p.eye_bright = 18.0;
            p.retouch_clothes_coarse = 40.0;
            p.retouch_clothes_detail = 35.0;
            items.push(BuiltinPreset {
                id: "builtin:beauty-mens-clean",
                group: "内置 · 人像美颜",
                summary: "哑光控油 + 护胡须 + 清晰下颌线与去衣褶",
                swatch_rgb: [[212, 174, 150], [164, 134, 118], [88, 98, 112]],
                preset: build_beauty_builtin(
                    "男士清爽质感",
                    "人像美颜",
                    p,
                    PresetGroups::BLEMISH
                        .union(PresetGroups::SKIN)
                        .union(PresetGroups::EYES_TEETH)
                        .union(PresetGroups::BODY_CLOTHES),
                ),
            });
        }

        // 11. 证件照标准精修 (ID / Corporate Headshot Standard)
        {
            let mut p = AdjustParams::default();
            p.retouch_blemish = 75.0;
            p.deoil = 45.0;
            p.dark_circle = 50.0;
            p.retouch_eye_bag = 45.0;
            p.retouch_aegyosal_keep = 100.0;
            p.retouch_lip_wrinkles = 35.0;
            p.retouch_nasolabial_folds = 30.0;
            p.retouch_neck_wrinkles = 30.0;
            p.retouch_neutral_gray = 42.0;
            p.retouch_face_skin_unify = 35.0;
            p.skin_whiten = 15.0;
            p.face_slim = 12.0;
            p.face_fluency = 25.0;
            p.sym_liquify = 100.0;
            p.eye_sym = 60.0;
            p.eye_bright = 25.0;
            p.teeth_white = 30.0;
            p.retouch_hair_strand = 45.0;
            p.retouch_hair_flyaway = 45.0;
            p.retouch_clothes_coarse = 50.0;
            p.retouch_clothes_detail = 40.0;
            items.push(BuiltinPreset {
                id: "builtin:beauty-id-standard",
                group: "内置 · 人像美颜",
                summary: "对称端庄 + 祛碎发 + 衬衣去褶",
                swatch_rgb: [[236, 212, 198], [136, 172, 214], [74, 96, 128]],
                preset: build_beauty_builtin(
                    "证件照标准精修",
                    "人像美颜",
                    p,
                    PresetGroups::BLEMISH
                        .union(PresetGroups::SKIN)
                        .union(PresetGroups::RESHAPE)
                        .union(PresetGroups::EYES_TEETH)
                        .union(PresetGroups::MAKEUP_HAIR)
                        .union(PresetGroups::BODY_CLOTHES),
                ),
            });
        }

        items
    })
}

pub fn directory() -> PathBuf {
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .unwrap_or_default();
    PathBuf::from(home).join("PixelMaster Native/presets")
}

/// Builds a readable, filesystem-safe `.pmpreset` filename for a preset name.
pub fn suggested_filename(name: &str) -> String {
    let slug: String = name
        .trim()
        .chars()
        .map(|ch| {
            if ch.is_control() || matches!(ch, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|')
            {
                '_'
            } else {
                ch
            }
        })
        .take(36)
        .collect();
    let slug = slug.trim_matches(|c| c == '.' || c == ' ' || c == '_');
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() % 1_000_000_000)
        .unwrap_or(0);
    let seq = NEXT_SAVE.fetch_add(1, Ordering::Relaxed);
    if slug.is_empty() {
        format!("preset-{stamp}-{seq}.pmpreset")
    } else {
        format!("{slug}-{stamp}-{seq}.pmpreset")
    }
}

pub fn list() -> Result<Vec<(PathBuf, EditPreset)>> {
    let (items, _) = list_with_diagnostics()?;
    Ok(items)
}

/// Loads all valid `.pmpreset` files from the native presets directory along with the count
/// of corrupt/unreadable files skipped (never crashing when >128 presets exist).
pub fn list_with_diagnostics() -> Result<(Vec<(PathBuf, EditPreset)>, usize)> {
    let dir = directory();
    if !dir.exists() {
        return Ok((Vec::new(), 0));
    }
    let mut files = fs::read_dir(dir)?
        .map(|item| item.map(|item| item.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    files.retain(|path| {
        path.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("pmpreset"))
    });
    files.sort();
    let mut skipped = files.len().saturating_sub(MAX_PRESET_LIBRARY_FILES);
    files.truncate(MAX_PRESET_LIBRARY_FILES);

    let mut loaded = Vec::with_capacity(files.len());
    for path in files {
        match EditPreset::load(&path) {
            Ok(preset) => loaded.push((path, preset)),
            Err(_) => skipped += 1,
        }
    }
    loaded.sort_by(|(_, a), (_, b)| {
        b.favorite
            .cmp(&a.favorite)
            .then_with(|| a.category.as_deref().unwrap_or("").cmp(b.category.as_deref().unwrap_or("")))
            .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
    });
    Ok((loaded, skipped))
}

/// Validates and copies an external `.pmpreset` or Lightroom `.xmp` preset file into the native presets library.
pub fn import_file(src: &Path) -> Result<(PathBuf, EditPreset)> {
    let (dst, preset, _) = import_file_with_warnings(src)?;
    Ok((dst, preset))
}

/// Imports an external `.pmpreset` or `.xmp` preset file, returning any approximate/skipped tag warnings.
pub fn import_file_with_warnings(src: &Path) -> Result<(PathBuf, EditPreset, Vec<String>)> {
    let (preset, warnings) = if xmp::is_xmp_file(src) {
        let imported = xmp::load_xmp_preset(src)?;
        (imported.preset, imported.warnings)
    } else {
        (EditPreset::load(src)?, Vec::new())
    };
    let dst = directory().join(suggested_filename(&preset.name));
    preset.save(&dst)?;
    Ok((dst, preset, warnings))
}

/// Exports a preset (user or built-in) to a user-selected destination path.
pub fn export_file(preset: &EditPreset, dst: &Path) -> Result<()> {
    preset.save(dst)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn identity() -> CurveBank {
        std::array::from_fn(|_| vec![(0.0, 0.0), (1.0, 1.0)])
    }
    #[test]
    fn preset_roundtrip_preserves_destination_crop_local_and_ai_controls() {
        let source = AdjustParams {
            exposure: 0.8,
            contrast: 30.0,
            skin_smooth: 70.0,
            lt_exposure: 2.0,
            ..Default::default()
        };
        let preset = EditPreset::capture("夜景".into(), source, identity()).unwrap();
        assert!(
            !preset.adjustments.contains_key("skinSmooth")
                && !preset.adjustments.contains_key("ltExposure")
        );
        let destination = AdjustParams {
            skin_smooth: 20.0,
            lt_exposure: -1.0,
            crop: crate::crop::CropSettings {
                flip_h: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let path =
            std::env::temp_dir().join(format!("pixelmaster-preset-{}.pmpreset", std::process::id()));
        preset.save(&path).unwrap();
        let (applied, curves) = EditPreset::load(&path).unwrap().apply(destination).unwrap();
        assert_eq!(applied.exposure, 0.8);
        assert_eq!(applied.skin_smooth, 20.0);
        assert_eq!(applied.lt_exposure, -1.0);
        assert_eq!(applied.crop, destination.crop);
        assert_eq!(curves, identity());
        fs::remove_file(path).unwrap();
    }
    #[test]
    fn hostile_and_unknown_preset_data_is_rejected() {
        let mut preset =
            EditPreset::capture("test".into(), Default::default(), identity()).unwrap();
        preset.version = 2;
        assert!(preset.validate().is_err());
        preset.version = 1;
        preset
            .adjustments
            .insert("ltExposure".into(), Value::from(1.0));
        assert!(preset.validate().is_err());
        preset.adjustments.remove("ltExposure");
        preset
            .adjustments
            .insert("exposure".into(), Value::from(500.0));
        assert!(preset.validate().is_err());
        preset
            .adjustments
            .insert("exposure".into(), Value::from(0.0));
        preset.curves[0] = vec![(0.5, 0.0), (0.5, 1.0)];
        assert!(preset.validate().is_err());
    }

    #[cfg(feature = "wgpu-backend")]
    #[test]
    #[ignore = "requires explicit GPU production pixel execution"]
    fn installed_preset_changes_production_pixels_and_matches_export() {
        use crate::RenderBackend;
        let engine = crate::WgpuBackend::new().unwrap();
        let pixels = [0x3400u16, 0x3600, 0x3800, 0x3c00]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>()
            .repeat(64 * 48);
        engine
            .load_source(&crate::DecodedImage {
                width: 64,
                height: 48,
                pixels_f16: pixels,
                encoding: crate::SourceEncoding::LinearSrgb,
                as_shot_wb: None,
                format: "test".into(),
                exif: Default::default(),
                optical: None,
            })
            .unwrap();
        let before = engine
            .render_preview_rgba(64, 48, &Default::default())
            .unwrap()
            .rgba;
        let mut curves = identity();
        curves[0] = vec![(0.0, 0.0), (0.5, 0.65), (1.0, 1.0)];
        let preset = EditPreset::capture(
            "亮调".into(),
            AdjustParams {
                exposure: 0.8,
                contrast: 10.0,
                ..Default::default()
            },
            curves,
        )
        .unwrap();
        let path = std::env::temp_dir().join(format!(
            "pixelmaster-preset-pixels-{}.pmpreset",
            std::process::id()
        ));
        preset.save(&path).unwrap();
        let (params, curves) = EditPreset::load(&path)
            .unwrap()
            .apply(Default::default())
            .unwrap();
        for (channel, points) in curves.iter().enumerate() {
            engine.set_curve_points(channel as u8, points).unwrap();
        }
        let after = engine.render_preview_rgba(64, 48, &params).unwrap().rgba;
        assert_ne!(before, after, "preset must affect actual wgpu production pixels");
        assert_eq!(
            after,
            engine.export_rgba(&params).unwrap().rgba,
            "applied preset preview/export must match"
        );
        for channel in 0..4 {
            engine
                .set_curve_points(channel, &identity()[channel as usize])
                .unwrap();
        }
        assert_eq!(
            before,
            engine.export_rgba(&Default::default()).unwrap().rgba,
            "restoring the pre-preset edit restores source rendering"
        );
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn modular_preset_captures_relight_under_skin_and_excludes_relight_anchor() {
        let mut src = AdjustParams::default();
        crate::apply_relight_preset(&mut src, 6);
        src.relight_ambient = 160.0;
        src.relight_normal_strength = 150.0;
        src.relight_anchor = Some([0.33, 0.44, 0.25, 12.0]);

        let groups = PresetGroups::modified_on(&src, &identity(), false);
        assert!(groups.contains(PresetGroups::SKIN));

        let preset = EditPreset::capture_modular(
            "3D Cyber Relight".into(),
            None,
            src,
            identity(),
            PresetGroups::ALL_SAFE,
        )
        .unwrap();
        let beauty = preset.beauty.as_ref().expect("beauty map present");
        assert!(beauty.contains_key("relightEnabled"));
        assert!(beauty.contains_key("relightPreset"));
        assert!(beauty.contains_key("relightLights"));
        assert!(
            !beauty.contains_key("relightAnchor") && !preset.adjustments.contains_key("relightAnchor"),
            "per-photo relightAnchor must never be captured into presets"
        );

        let dst = AdjustParams {
            relight_anchor: Some([0.70, 0.30, 0.40, -8.0]),
            ..Default::default()
        };
        let (applied, _) = preset.apply_with_strength(dst, &identity(), false, 100.0).unwrap();
        assert!(applied.is_relight_active());
        assert_eq!(applied.relight_preset, 6);
        assert_eq!(applied.relight_ambient, 160.0);
        assert_eq!(applied.relight_normal_strength, 150.0);
        assert_eq!(applied.relight_anchor, Some([0.70, 0.30, 0.40, -8.0]));

        let (half, _) = preset.apply_with_strength(dst, &identity(), false, 50.0).unwrap();
        assert!((half.relight_amount - 50.0).abs() < 1e-4);
        assert_eq!(half.relight_anchor, Some([0.70, 0.30, 0.40, -8.0]));
    }
}
