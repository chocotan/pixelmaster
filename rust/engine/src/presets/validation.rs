//! Validate serialized preset data before applying any part of it.
use super::{
    adjustment_members, beauty_group_for_key, clothes, edit_key, groups::AI_DENOISE, portrait,
    AdjustParams, EditPreset,
};
use crate::HalideParameterSnapshot;
use anyhow::Result;
use serde_json::{Map, Value};

impl EditPreset {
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
        self.validate_adjustments()?;
        if let Some(beauty) = &self.beauty {
            validate_portrait(beauty)?;
        }
        self.validate_curves()
    }

    fn validate_adjustments(&self) -> Result<()> {
        let mut defaults = adjustment_members(&AdjustParams::default())?;
        for (key, value) in &self.adjustments {
            anyhow::ensure!(
                edit_key(key) && defaults.contains_key(key),
                "预设包含不支持的编辑项：{key}"
            );
            validate_values(value)?;
            if matches!(
                key.as_str(),
                "toneMappingMode" | "wbModelVersion" | "calibrationVersion" | "grainVersion"
            ) {
                anyhow::ensure!(
                    matches!(value.as_u64(), Some(0 | 1)),
                    "预设 {key} 必须为整数 0 或 1"
                );
            } else if let Some(number) = value.as_f64() {
                let (low, high) = match key.as_str() {
                    "exposure" => (-5.0, 5.0),
                    "kelvin" => (0.0, 12500.0),
                    "levelsInBlack" | "levelsInWhite" | "levelsOutBlack" | "levelsOutWhite"
                    | "bwEnabled" | "applyCurve" | "lensBlurFocus" => (0.0, 1.0),
                    "lensBlurRange" => (0.05, 0.5),
                    "levelsGamma" => (0.2, 5.0),
                    "sharpenRadius" => (0.5, 3.0),
                    "grainSize" => (0.0, 4.0),
                    "profileAmount"
                    | "colorMatchTone"
                    | "colorMatchColor"
                    | "lensDistortionAmount"
                    | "lensTcaAmount"
                    | "lensVignetteAmount" => (0.0, 200.0),
                    "lensProfileMode" => (0.0, 4.0),
                    "lensAutoCrop" => (0.0, 1.0),
                    "sharpen" => (0.0, 150.0),
                    "profileId" => (0.0, (crate::profiles::PROFILES.len() - 1) as f64),
                    "pointCount" => (0.0, 8.0),
                    "vignetteStyle" => (0.0, 2.0),
                    "hdrMaxEv" => (0.0, 5.0),
                    AI_DENOISE
                    | "defringeAmount"
                    | "lensBlurAmount"
                    | "lensBlurCatseye"
                    | "noiseReduction"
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
                    | "colorMatchStrength"
                    | "colorMatchSkinProtect"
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
        Ok(())
    }

    fn validate_curves(&self) -> Result<()> {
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
}

fn validate_portrait(beauty: &Map<String, Value>) -> Result<()> {
    let mut defaults = adjustment_members(&AdjustParams::default())?;
    for (key, value) in beauty {
        anyhow::ensure!(
            beauty_group_for_key(key).is_some()
                && (defaults.contains_key(key) || portrait::is_optional_beauty_key(key)),
            "预设包含不支持的人像美颜项：{key}"
        );
        if key == "makeupPresets" {
            portrait::validate_makeup_json(value)?;
        } else if key == clothes::V2 {
            clothes::validate_v2(value)?;
        } else {
            validate_values(value)?;
            if let Some(number) = value.as_f64() {
                portrait::validate_beauty_number(key, number)?;
            }
        }
        defaults.insert(key.clone(), value.clone());
    }
    let mut params: AdjustParams = serde_json::from_value(Value::Object(defaults))?;
    params.validate_clothes()?;
    params.canonicalize_reshape_sides()?;
    params.validate_skin_texture()?;
    params.eyelight_params()?;
    // Validate Halide contract (clearing Option<MakeupPresetsV2> whose OverrideState::None
    // serializes as null, which HalideParameterSnapshot's scalar finite walker doesn't handle).
    params.makeup_presets = None;
    HalideParameterSnapshot::new(1, params, std::iter::empty())?;
    Ok(())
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
