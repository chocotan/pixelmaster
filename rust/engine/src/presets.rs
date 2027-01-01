//! Versioned modular Edit & Portrait Beauty presets.
//! Photo-specific geometry (crop/rotate/keystone), local masks, manual tools and per-face slots
//! belong to the destination photo and are deliberately excluded.
use crate::project::CurveBank;
use crate::AdjustParams;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
#[cfg(test)]
use std::fs;

mod apply;
mod catalog;
mod clothes;
mod groups;
mod interpolation;
mod portrait;
mod storage;
mod validation;

pub(crate) use crate::project::identity_curves;
pub use catalog::{builtins, BuiltinPreset};
use groups::edit_key;
pub use groups::PresetGroups;
use portrait::beauty_group_for_key;
pub use storage::{
    directory, export_file, import_file, import_file_with_warnings, list, list_with_diagnostics,
    suggested_filename,
};

#[path = "xmp_presets.rs"]
pub mod xmp;

/// Use the recipe's serialized names and omission rules for every preset operation.
fn adjustment_members(params: &AdjustParams) -> Result<Map<String, Value>> {
    match serde_json::to_value(params)? {
        Value::Object(values) => Ok(values),
        _ => anyhow::bail!("invalid adjustment object"),
    }
}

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
    /// Absent in older or source-independent presets.
    #[serde(default, rename = "sourceIsRaw", skip_serializing_if = "Option::is_none")]
    pub source_is_raw: Option<bool>,
    pub adjustments: Map<String, Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beauty: Option<Map<String, Value>>,
    pub curves: CurveBank,
}

impl EditPreset {
    /// Legacy v1 capture: captures all global `edit_key` adjustments and curves, excluding beauty/local/crop.
    pub fn capture(name: String, params: AdjustParams, curves: CurveBank) -> Result<Self> {
        let values = adjustment_members(&params)?;
        let preset = Self {
            version: 1,
            name,
            category: None,
            favorite: false,
            include_curves: None,
            source_is_raw: None,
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
        Self::capture_groups(
            name,
            category,
            params,
            curves,
            groups,
            PresetGroups::for_adjustment,
        )
    }

    fn capture_legacy_style(
        name: String,
        category: Option<String>,
        params: AdjustParams,
        curves: CurveBank,
        groups: PresetGroups,
    ) -> Result<Self> {
        Self::capture_groups(
            name,
            category,
            params,
            curves,
            groups,
            PresetGroups::for_legacy_style,
        )
    }

    fn capture_groups(
        name: String,
        category: Option<String>,
        params: AdjustParams,
        curves: CurveBank,
        groups: PresetGroups,
        adjustment_group: fn(&str) -> Option<PresetGroups>,
    ) -> Result<Self> {
        anyhow::ensure!(!groups.is_empty(), "请至少选择一组参数");
        if groups.contains(PresetGroups::BODY_CLOTHES) {
            params.validate_clothes()?;
        }
        let mut canonical = params;
        canonical.normalize_reshape_key();
        let values = adjustment_members(&canonical)?;
        let mut adjustments = Map::new();
        let mut beauty_map = Map::new();
        for (key, value) in values {
            if let Some(g) = adjustment_group(&key) {
                if groups.contains(g) {
                    adjustments.insert(key, value);
                }
            } else if let Some(g) = beauty_group_for_key(&key) {
                if groups.contains(g) {
                    beauty_map.insert(key, value);
                }
            }
        }
        portrait::retain_encoding(&mut beauty_map);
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
            source_is_raw: None,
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

    /// Omit controls that the source photo cannot set. A RAW preset may still
    /// explicitly store zero to switch off native denoise on another RAW photo.
    pub fn for_source(mut self, is_raw: bool) -> Self {
        self.source_is_raw = self.adjustments.contains_key("colorNoise").then_some(is_raw);
        self.adjustments.retain(|key, _| groups::applies_to_photo(key, is_raw));
        self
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
            if let Some(group) = PresetGroups::for_adjustment(key) {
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
            && self.source_is_raw == other.source_is_raw
            && self.name == other.name
            && self.category == other.category
            && self.favorite == other.favorite
            && self.include_curves == other.include_curves
            && self.adjustments == other.adjustments
            && self.beauty == other.beauty
            && self.curves == other.curves
    }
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
