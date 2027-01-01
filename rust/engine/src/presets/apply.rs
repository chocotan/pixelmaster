//! Apply a direct copy or adapt cross-format controls to a target photo.
use super::groups::applies_to_photo;
use super::interpolation::{interpolate_curves, interpolate_params};
use super::{adjustment_members, portrait, AdjustParams, CurveBank, EditPreset};
use crate::project::RAW_COLOR_NOISE;
use anyhow::Result;
use serde_json::{Map, Value};

enum Projection {
    Exact,
    Transfer { is_raw: bool },
    AdaptToPhoto { is_raw: bool },
}

impl EditPreset {
    fn project(&self, base: &AdjustParams, projection: Projection) -> Result<AdjustParams> {
        let mut values = adjustment_members(base)?;
        match projection {
            Projection::Exact => values.extend(self.adjustments.clone()),
            Projection::Transfer { is_raw } => {
                values.extend(
                    self.adjustments
                        .iter()
                        .filter(|(key, _)| applies_to_photo(key, is_raw))
                        .map(|(key, value)| (key.clone(), value.clone())),
                );
            }
            Projection::AdaptToPhoto { is_raw } => {
                merge_adjustments_smart(&mut values, &self.adjustments, base, is_raw);
            }
        }
        if let Some(beauty) = &self.beauty {
            portrait::merge(base, &mut values, beauty)?;
        }

        let mut params: AdjustParams = serde_json::from_value(Value::Object(values))?;
        if self.beauty.as_ref().is_some_and(portrait::touches_reshape) {
            params.normalize_reshape_key();
        }
        Ok(params)
    }

    /// Unconditional projection, including reset to the format's own defaults.
    pub fn apply(&self, current: AdjustParams) -> Result<(AdjustParams, CurveBank)> {
        self.validate()?;
        Ok((
            self.project(&current, Projection::Exact)?,
            self.curves.clone(),
        ))
    }

    /// A cross-photo copy preserves the target's unsupported sensor controls.
    /// White balance and chroma noise are handled by the caller's sync plan.
    pub fn apply_for_transfer(
        &self,
        current: AdjustParams,
        is_raw: bool,
    ) -> Result<(AdjustParams, CurveBank)> {
        self.validate()?;
        let params = self.project(&current, Projection::Transfer { is_raw })?;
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

        let mut full = self.project(
            &base_params,
            Projection::AdaptToPhoto {
                is_raw: dest_is_raw,
            },
        )?;
        // Never allow a preset to enable blocked/disabled endpoints on the destination.
        full.retouch_eyelid_tape = base_params.retouch_eyelid_tape;
        full.retouch_eyelid_tape_left = base_params.retouch_eyelid_tape_left;
        full.retouch_eyelid_tape_right = base_params.retouch_eyelid_tape_right;

        let target_curves = if self.has_curves() {
            &self.curves
        } else {
            base_curves
        };
        if (t - 1.0).abs() <= 1e-4 {
            return Ok((full, target_curves.clone()));
        }

        let out_params = interpolate_params(&base_params, &full, t, self.beauty.as_ref())?;
        let out_curves = if self.has_curves() {
            interpolate_curves(base_curves, target_curves, t)
        } else {
            base_curves.clone()
        };
        Ok((out_params, out_curves))
    }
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
        if !applies_to_photo(key, dest_is_raw) {
            continue;
        }
        match key.as_str() {
            // Avoid RAW<->JPEG chroma noise baseline clobbering (25.0 on RAW vs 0.0 on JPEG).
            "colorNoise" => {
                let cn = value.as_f64().unwrap_or(0.0) as f32;
                if dest_is_raw
                    && cn == 0.0
                    && (base_params.color_noise - RAW_COLOR_NOISE).abs() < 1e-3
                {
                    continue;
                }
                if !dest_is_raw
                    && (cn - RAW_COLOR_NOISE).abs() < 1e-3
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
                if dest_is_raw
                    && preset_kelvin == 0.0
                    && preset_temp != 0.0
                    && base_params.kelvin > 0.0
                {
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
