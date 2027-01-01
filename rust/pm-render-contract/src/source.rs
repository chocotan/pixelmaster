use crate::{ProtocolError, ProtocolResult};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum SourceEncoding {
    LinearSrgb,
    #[default]
    GammaSrgb,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SourceMetadata {
    pub as_shot_kelvin: Option<f32>,
    pub as_shot_tint: Option<f32>,
    #[serde(default)]
    pub exposure_bias: Option<f32>,
}

impl SourceMetadata {
    pub fn validate(self) -> ProtocolResult<()> {
        match (self.as_shot_kelvin, self.as_shot_tint) {
            (None, None) => Ok(()),
            (Some(kelvin), Some(tint))
                if kelvin.is_finite()
                    && tint.is_finite()
                    && (1_000.0..=50_000.0).contains(&kelvin)
                    && (-200.0..=200.0).contains(&tint) =>
            {
                Ok(())
            }
            (Some(_), Some(_)) => Err(ProtocolError::InvalidPacket(
                "as-shot metadata is non-finite or outside its bounded domain".into(),
            )),
            _ => Err(ProtocolError::InvalidPacket(
                "as-shot kelvin and tint must be present together".into(),
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum SourceRgbStatisticsRegion {
    WholeSourceAnalysis,
    SourceRoi {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
}

impl SourceRgbStatisticsRegion {
    pub fn validate(self) -> ProtocolResult<()> {
        if let Self::SourceRoi {
            x,
            y,
            width,
            height,
        } = self
        {
            if width == 0
                || height == 0
                || width > 32
                || height > 32
                || x.checked_add(width).is_none()
                || y.checked_add(height).is_none()
            {
                return Err(ProtocolError::InvalidPacket(
                    "source RGB statistics ROI exceeds its bounded contract".into(),
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SourceRgbStatistics {
    pub rgb: [f32; 3],
    pub samples: u32,
}

impl SourceRgbStatistics {
    pub fn validate(self) -> ProtocolResult<()> {
        if self.samples == 0
            || self
                .rgb
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0 || *value > 65504.0)
        {
            return Err(ProtocolError::InvalidPacket(
                "source RGB statistics are non-finite, empty, or outside f16 range".into(),
            ));
        }
        Ok(())
    }
}
