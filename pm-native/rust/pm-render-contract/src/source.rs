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
