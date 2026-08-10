use crate::AdjustParams;
use anyhow::{bail, Context, Result};
use pm_render_contract::{MappingDescriptor, SidecarKind, SidecarRevisions, MAX_RENDER_SIDECARS};

pub const HALIDE_PARAMETER_SCHEMA_REVISION: u64 = 1;

#[derive(Clone, Copy, Debug)]
pub struct HalideSidecarDescriptor {
    pub kind: SidecarKind,
    pub mapping: MappingDescriptor,
}

#[derive(Clone, Copy, Debug)]
pub struct HalideParameterSnapshot {
    pub schema_revision: u64,
    pub params_revision: u64,
    pub params: AdjustParams,
    sidecars: [Option<HalideSidecarDescriptor>; MAX_RENDER_SIDECARS],
}

impl HalideParameterSnapshot {
    pub fn new<I>(params_revision: u64, params: AdjustParams, sidecars: I) -> Result<Self>
    where
        I: IntoIterator<Item = (SidecarKind, MappingDescriptor)>,
    {
        if params_revision == 0 {
            bail!("Halide parameter revision must be non-zero");
        }
        validate_finite_params(&params)?;

        let mut slots: [Option<HalideSidecarDescriptor>; MAX_RENDER_SIDECARS] =
            [None; MAX_RENDER_SIDECARS];
        let mut source_id = None;
        for (count, (kind, mapping)) in sidecars.into_iter().enumerate() {
            if count >= slots.len() {
                bail!("Halide parameter sidecar capacity exceeded");
            }
            if !kind.is_render_sidecar() {
                bail!("{kind:?} is not a persistent render sidecar");
            }
            kind.validate_capacity(mapping)?;
            if slots[..count]
                .iter()
                .flatten()
                .any(|slot| slot.kind == kind)
            {
                bail!("duplicate {kind:?} sidecar descriptor");
            }
            if source_id.is_some_and(|current| current != mapping.source_id) {
                bail!("Halide parameter sidecars belong to different sources");
            }
            source_id = Some(mapping.source_id);
            slots[count] = Some(HalideSidecarDescriptor { kind, mapping });
        }

        Ok(Self {
            schema_revision: HALIDE_PARAMETER_SCHEMA_REVISION,
            params_revision,
            params,
            sidecars: slots,
        })
    }

    pub fn sidecar_count(&self) -> usize {
        self.sidecars.iter().flatten().count()
    }

    pub fn sidecars(&self) -> impl Iterator<Item = HalideSidecarDescriptor> + '_ {
        self.sidecars.iter().flatten().copied()
    }

    pub fn sidecar_revisions(&self) -> SidecarRevisions {
        let mut revisions = SidecarRevisions::default();
        for sidecar in self.sidecars() {
            let revision = sidecar.mapping.revision;
            match sidecar.kind {
                SidecarKind::Geometry => revisions.geometry = revision,
                SidecarKind::FaceMask => revisions.face_mask = revision,
                SidecarKind::SubjectMask => revisions.subject_mask = revision,
                SidecarKind::BodyMask => revisions.body_mask = revision,
                SidecarKind::LocalTone => revisions.local_tone = revision,
                SidecarKind::Curve => revisions.curve = revision,
                SidecarKind::ColorEditor => revisions.color_editor = revision,
                SidecarKind::Inpaint => revisions.inpaint = revision,
                _ => unreachable!("non-render sidecar passed validation"),
            }
        }
        revisions
    }
}

fn validate_finite_params(params: &AdjustParams) -> Result<()> {
    let value = serde_json::to_value(params).context("serialize typed Halide parameters")?;
    fn finite(value: &serde_json::Value) -> bool {
        match value {
            serde_json::Value::Number(number) => number.as_f64().is_some_and(f64::is_finite),
            serde_json::Value::Array(values) => values.iter().all(finite),
            serde_json::Value::Object(values) => values.values().all(finite),
            _ => false,
        }
    }
    if !finite(&value) {
        bail!("typed Halide parameters contain a non-finite or unexpected value");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_non_finite_public_parameter() {
        let mut params = AdjustParams::default();
        params.exposure = f32::NAN;
        assert!(HalideParameterSnapshot::new(1, params, []).is_err());
    }
}
