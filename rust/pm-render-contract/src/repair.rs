//! Inputs and bounds for the in-process repair and diagnostic passes.
use crate::{ProtocolError, ProtocolResult};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EyeRepair {
    pub radius_y: f32,
    pub pupil_size: f32,
    pub darken: f32,
    pub catchlight: Option<[f32; 2]>,
}

/// Repair geometry is in full-source pixel-center coordinates. Automatic Remove
/// must resolve and persist its offset before requesting a patch.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RemoveOperation {
    pub source_id: u64,
    pub source_revision: u64,
    pub inpaint_revision: u64,
    pub rect: [u32; 4],
    pub points: Vec<[f32; 2]>,
    /// 0 = Remove (resolved auto-heal), 1 = Heal, 2 = Clone, 3 = Red Eye, 4 = Pet Eye.
    pub mode: u8,
    pub radius: f32,
    pub feather: f32,
    pub opacity: f32,
    pub offset: [f32; 2],
    #[serde(default)]
    pub eye: Option<EyeRepair>,
}

impl RemoveOperation {
    pub fn validate(&self) -> ProtocolResult<()> {
        let [x, y, w, h] = self.rect;
        if self.source_id == 0
            || self.source_revision == 0
            || self.mode > 4
            || w == 0
            || h == 0
            || w > 1024
            || h > 1024
            || x.checked_add(w).is_none()
            || y.checked_add(h).is_none()
            || self.points.is_empty()
            || self.points.len() > 1024
            || self
                .points
                .iter()
                .flatten()
                .chain(self.offset.iter())
                .chain([&self.radius, &self.feather, &self.opacity])
                .any(|v| !v.is_finite())
            || !(1.0..=64.0).contains(&self.radius)
            || !(0.0..=1.0).contains(&self.feather)
            || !(0.0..=1.0).contains(&self.opacity)
        {
            return Err(ProtocolError::InvalidPacket(
                "invalid bounded Remove operation".into(),
            ));
        }
        if (self.mode >= 3) != self.eye.is_some() {
            return Err(ProtocolError::InvalidPacket(
                "eye parameters do not match Remove mode".into(),
            ));
        }
        if let Some(eye) = &self.eye {
            if self.points.len() != 1
                || !eye.radius_y.is_finite()
                || !(1.0..=64.0).contains(&eye.radius_y)
                || !eye.pupil_size.is_finite()
                || !(0.0..=1.0).contains(&eye.pupil_size)
                || !eye.darken.is_finite()
                || !(0.0..=1.0).contains(&eye.darken)
                || eye
                    .catchlight
                    .is_some_and(|p| p.iter().any(|v| !v.is_finite() || v.abs() > 1.0))
            {
                return Err(ProtocolError::InvalidPacket(
                    "invalid bounded eye parameters".into(),
                ));
            }
        }
        Ok(())
    }

    pub fn validate_source(&self, width: u32, height: u32) -> ProtocolResult<()> {
        self.validate()?;
        let [x, y, w, h] = self.rect;
        if x > width
            || y > height
            || w > width - x
            || h > height - y
            || self.offset[0].abs() > width as f32
            || self.offset[1].abs() > height as f32
            || self.points.iter().any(|p| {
                p[0] < 0.5 || p[1] < 0.5 || p[0] > width as f32 - 0.5 || p[1] > height as f32 - 0.5
            })
        {
            return Err(ProtocolError::InvalidPacket(
                "Remove coordinates exceed source".into(),
            ));
        }
        Ok(())
    }
}

/// Dust detection returns candidate metadata. Visualization consumes a
/// tone-mapped preview and returns display RGBA.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RemoveDiagnostic {
    pub source_id: u64,
    pub source_revision: u64,
    pub inpaint_revision: u64,
    pub width: u32,
    pub height: u32,
    pub sensitivity: u8,
    pub visualize: bool,
}
impl RemoveDiagnostic {
    pub fn validate(&self) -> ProtocolResult<()> {
        let max_edge = if self.visualize { 2048 } else { 1024 };
        if self.source_id == 0
            || self.source_revision == 0
            || self.sensitivity > 100
            || self.width == 0
            || self.height == 0
            || self.width > max_edge
            || self.height > max_edge
        {
            return Err(ProtocolError::InvalidPacket(
                "invalid bounded Remove diagnostic".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod remove_tests {
    use super::*;

    fn operation() -> RemoveOperation {
        RemoveOperation {
            source_id: 1,
            source_revision: 2,
            inpaint_revision: 0,
            rect: [0, 0, 16, 16],
            points: vec![[8.5, 8.5]],
            mode: 2,
            radius: 4.0,
            feather: 0.5,
            opacity: 1.0,
            offset: [4.0, 0.0],
            eye: None,
        }
    }

    #[test]
    fn remove_rejects_hostile_geometry_and_parameters() {
        let valid = operation();
        valid.validate_source(32, 16).unwrap();
        for bad in [
            RemoveOperation {
                radius: f32::NAN,
                ..valid.clone()
            },
            RemoveOperation {
                opacity: 1.01,
                ..valid.clone()
            },
            RemoveOperation {
                mode: 3,
                ..valid.clone()
            },
            RemoveOperation {
                source_id: 0,
                ..valid.clone()
            },
            RemoveOperation {
                points: vec![[8.0, 8.0]; 1025],
                ..valid.clone()
            },
            RemoveOperation {
                rect: [u32::MAX, 0, 16, 16],
                ..valid.clone()
            },
            RemoveOperation {
                offset: [f32::INFINITY, 0.0],
                ..valid.clone()
            },
        ] {
            assert!(bad.validate().is_err());
        }
        assert!(valid.validate_source(8, 16).is_err());
        assert!(RemoveOperation {
            points: vec![[32.0, 8.5]],
            ..valid
        }
        .validate_source(32, 16)
        .is_err());
    }

    #[test]
    fn remove_diagnostics_validate_dimensions_sensitivity_and_identity() {
        let operation = RemoveDiagnostic {
            source_id: 1,
            source_revision: 2,
            inpaint_revision: 0,
            width: 128,
            height: 96,
            sensitivity: 80,
            visualize: false,
        };
        assert!(RemoveDiagnostic {
            width: 1025,
            ..operation.clone()
        }
        .validate()
        .is_err());
        assert!(RemoveDiagnostic {
            sensitivity: 101,
            ..operation.clone()
        }
        .validate()
        .is_err());
        assert!(RemoveDiagnostic {
            source_revision: 0,
            ..operation.clone()
        }
        .validate()
        .is_err());
    }
}
