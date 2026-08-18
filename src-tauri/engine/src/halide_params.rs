use crate::AdjustParams;
use anyhow::{bail, Context, Result};
use pm_render_contract::{
    MappingDescriptor, RenderParameterBlock, SidecarKind, SidecarRevisions, MAX_RENDER_SIDECARS,
};

pub use pm_render_contract::render_parameter_index as indices;

pub const HALIDE_PARAMETER_SCHEMA_REVISION: u64 = 10;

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

    pub fn render_parameters(&self) -> RenderParameterBlock {
        use indices as index;
        let params = &self.params;
        let mut block = RenderParameterBlock::default();
        for (slot, value) in [
            params.exposure,
            params.contrast,
            params.highlights,
            params.shadows,
            params.whites,
            params.blacks,
            params.kelvin,
            params.temperature,
            params.tint,
            params.levels_in_black,
            params.levels_in_white,
            params.levels_gamma,
            params.levels_out_black,
            params.levels_out_white,
            params.brightness,
            params.saturation,
            params.vibrance,
            params.apply_curve,
            params.lt_mask,
            params.lt_exposure,
            params.lt_contrast,
            params.lt_highlights,
            params.lt_shadows,
            params.lt_whites,
            params.lt_blacks,
            params.lt_brightness,
            params.lt_vibrance,
            params.lt_saturation,
        ]
        .into_iter()
        .enumerate()
        {
            block.set(slot, value);
        }
        for (offset, value) in [
            params.cg_sh_h,
            params.cg_sh_s,
            params.cg_sh_l,
            params.cg_mid_h,
            params.cg_mid_s,
            params.cg_mid_l,
            params.cg_hi_h,
            params.cg_hi_s,
            params.cg_hi_l,
            params.cg_blend,
            params.cg_balance,
        ]
        .into_iter()
        .enumerate()
        {
            block.set(index::GRADING_BASE + offset, value);
        }
        for (offset, value) in [
            params.calib_rh,
            params.calib_rs,
            params.calib_gh,
            params.calib_gs,
            params.calib_bh,
            params.calib_bs,
        ]
        .into_iter()
        .enumerate()
        {
            block.set(index::CALIBRATION_BASE + offset, value);
        }
        for (sector, values) in params.hsl.iter().enumerate() {
            for (component, value) in values.iter().copied().enumerate() {
                block.set(index::HSL_BASE + sector * 3 + component, value);
            }
        }
        for (selection, values) in params.ce_selections.iter().enumerate() {
            for (component, value) in values.iter().copied().enumerate() {
                block.set(index::COLOR_EDITOR_BASE + selection * 12 + component, value);
            }
        }
        block.set(index::COLOR_EDITOR_SHOW_MASK, params.ce_show_mask);
        for (channel, values) in params.levels_rgb.iter().enumerate() {
            for (component, value) in values.iter().copied().enumerate() {
                block.set(index::RGB_LEVELS_BASE + channel * 5 + component, value);
            }
        }
        let (calibration, calibration_enabled) = crate::calibration_matrix(params);
        for (row, values) in calibration.iter().enumerate() {
            for (column, value) in values.iter().copied().enumerate() {
                block.set(index::CALIBRATION_MATRIX_BASE + row * 3 + column, value);
            }
        }
        block.set(index::CALIBRATION_MATRIX_ENABLED, calibration_enabled);
        for (offset, value) in [
            params.texture,
            params.clarity,
            params.dehaze,
            params.sharpen,
            params.noise_reduction,
            params.sharpen_radius,
            params.sharpen_detail,
            params.color_noise,
            params.lt_texture,
            params.lt_clarity,
            params.lt_dehaze,
        ]
        .into_iter()
        .enumerate()
        {
            block.set(index::TEXTURE + offset, value);
        }
        for (offset, value) in [
            params.skin_smooth,
            params.blemish,
            params.keep_texture,
            params.deoil,
            params.skin_texture,
            params.skin_glow,
            params.skin_whiten,
            params.skin_ruddy,
            params.face_bright,
            params.face_skin_uniform,
        ]
        .into_iter()
        .enumerate()
        {
            block.set(index::SKIN_SMOOTH + offset, value);
        }
        for (offset, value) in [
            params.grain_amount,
            params.grain_size,
            params.vignette,
            params.vignette_mid,
        ]
        .into_iter()
        .enumerate()
        {
            block.set(index::GRAIN_AMOUNT + offset, value);
        }
        block.set(index::LOCAL_SEMANTIC, params.lt_semantic);
        block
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
        let params = AdjustParams {
            exposure: f32::NAN,
            ..AdjustParams::default()
        };
        assert!(HalideParameterSnapshot::new(1, params, []).is_err());
    }
}
