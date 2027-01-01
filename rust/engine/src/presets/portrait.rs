//! Eligible portrait controls, legacy compatibility and per-key bounds.
use super::{clothes, AdjustParams, PresetGroups};
use anyhow::{Context, Result};
use pm_render_contract::makeup_presets::MakeupPresetsV2;
use serde_json::{Map, Value};

/// Active portrait beauty keys allowed in `EditPreset::beauty`.
/// Strictly excludes retired/blocked/legacy/per-photo fields (`retouchEyelidTape*`,
/// `qwc`, `blemish`, `retouchBlemishLegacy`, `retouchBlemishTexture`, `keepTexture`,
/// `faceSkinUniform`, `retouchTeethRepair`, `activeFace`, `skinTextureOverrides`).
pub(super) fn beauty_group_for_key(key: &str) -> Option<PresetGroups> {
    if is_blemish(key) {
        Some(PresetGroups::BLEMISH)
    } else if is_skin(key) {
        Some(PresetGroups::SKIN)
    } else if is_reshape(key) {
        Some(PresetGroups::RESHAPE)
    } else if is_eyes_teeth(key) {
        Some(PresetGroups::EYES_TEETH)
    } else if is_makeup_hair(key) {
        Some(PresetGroups::MAKEUP_HAIR)
    } else if is_body(key) || clothes::is_key(key) {
        Some(PresetGroups::BODY_CLOTHES)
    } else {
        None
    }
}

fn is_blemish(key: &str) -> bool {
    matches!(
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
    )
}

fn is_skin(key: &str) -> bool {
    matches!(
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
    )
}

fn is_reshape(key: &str) -> bool {
    matches!(
        key,
        "faceSlim"
            | "faceSlimLeft"
            | "faceSlimRight"
            | "faceFluency"
            | "symLiquify"
            | "reshapeSidesVersion"
    ) || is_signed_reshape(key)
}

fn is_signed_reshape(key: &str) -> bool {
    matches!(
        key,
        "temple"
            | "templeLeft"
            | "templeRight"
            | "quangu"
            | "quanguLeft"
            | "quanguRight"
            | "hegu"
            | "heguLeft"
            | "heguRight"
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
    )
}

fn is_eyes_teeth(key: &str) -> bool {
    matches!(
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
            | "eyelightRotationSides"
            | "eyelightOffsetXSides"
            | "eyelightOffsetYSides"
            | "eyelightFlipSides"
    )
}

fn is_makeup_hair(key: &str) -> bool {
    matches!(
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
            | "retouchHairRemoveFrizzy"
            | "retouchHairGloss"
            | "retouchHairGray"
            | "retouchHairColorUnify"
            | "hairColorCatalog"
            | "hairColorPreset"
            | "hairColorAmount"
    ) || LEGACY_MAKEUP_KEYS.contains(&key)
}

fn is_body(key: &str) -> bool {
    matches!(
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
            | "rightShoulderLeft"
            | "rightShoulderRight"
            | "shoulderWidth"
            | "shoulderWidthLeft"
            | "shoulderWidthRight"
            | "slimArm"
            | "chestEnlarge"
            | "chestLift"
            | "slimWaist"
            | "hips"
            | "pregnantProtect"
            | "bodyBgProtect"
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

pub(super) fn validate_beauty_number(key: &str, number: f64) -> Result<()> {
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
        key if is_signed_reshape(key) => (-100.0, 100.0, false),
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
        | "shoulderWidthLeft"
        | "shoulderWidthRight"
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

pub(super) fn validate_makeup_json(value: &Value) -> Result<()> {
    let parsed: MakeupPresetsV2 =
        serde_json::from_value(value.clone()).context("预设 makeupPresets 格式无效")?;
    anyhow::ensure!(
        parsed.catalog_version == 2,
        "不支持的 makeupPresets 目录版本 {}",
        parsed.catalog_version
    );
    Ok(())
}

pub(super) fn retain_encoding(beauty: &mut Map<String, Value>) {
    if beauty.contains_key(clothes::V2) {
        clothes::remove_legacy(beauty);
    }
    if beauty.contains_key("makeupPresets") {
        for key in LEGACY_MAKEUP_KEYS {
            beauty.remove(key);
        }
    }
}

pub(super) fn touches_reshape(beauty: &Map<String, Value>) -> bool {
    beauty.keys().any(|key| is_reshape(key))
}

pub(super) fn merge(
    base: &AdjustParams,
    values: &mut Map<String, Value>,
    beauty: &Map<String, Value>,
) -> Result<()> {
    clothes::prepare_merge(base, values, beauty)?;
    // Older presets stored only the parent. Never inherit a stale reduced
    // replacement opacity on a destination that already used Hair Smooth.
    if beauty.contains_key("retouchHairSmooth") && !beauty.contains_key("retouchHairRemoveFrizzy") {
        values.insert("retouchHairRemoveFrizzy".into(), Value::from(100.0));
    }
    // A linked pose in a saved preset replaces both eyes for that axis.
    // Sparse presets changing only intensity must keep the existing pose.
    for (master, sides) in [
        ("eyelightRotation", "eyelightRotationSides"),
        ("eyelightOffsetX", "eyelightOffsetXSides"),
        ("eyelightOffsetY", "eyelightOffsetYSides"),
        ("eyelightFlip", "eyelightFlipSides"),
    ] {
        if beauty.contains_key(master) {
            values.remove(sides);
        }
    }
    // Replace both deviations only when that axis has a new linked value.
    // A sparse preset touching another axis must keep this pair intact.
    for [master, left, right] in [
        ["rightShoulder", "rightShoulderLeft", "rightShoulderRight"],
        ["shoulderWidth", "shoulderWidthLeft", "shoulderWidthRight"],
        ["eyeDist", "eyeDistLeft", "eyeDistRight"],
        ["foreheadWidth", "foreheadWidthLeft", "foreheadWidthRight"],
        ["foreheadHeight", "foreheadHeightLeft", "foreheadHeightRight"],
        ["browDist", "browDistLeft", "browDistRight"],
    ] {
        if beauty.contains_key(master) {
            values.remove(left);
            values.remove(right);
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
    Ok(())
}
