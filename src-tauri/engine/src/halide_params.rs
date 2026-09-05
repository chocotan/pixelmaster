use crate::{AdjustParams, LOCAL_ADJUSTMENT_RECORDS};
use anyhow::{bail, Context, Result};
use pm_render_contract::{
    MappingDescriptor, RenderParameterBlock, SidecarKind, SidecarRevisions, MAX_RENDER_SIDECARS,
};

pub use pm_render_contract::render_parameter_index as indices;

pub const HALIDE_PARAMETER_SCHEMA_REVISION: u64 = 12;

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
        if local_record_count(&params) > indices::LOCAL_ADJUSTMENT_MAX_RECORDS {
            bail!(
                "at most {} non-zero local adjustment masks are supported",
                indices::LOCAL_ADJUSTMENT_MAX_RECORDS
            );
        }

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
                SidecarKind::LocalCurve => revisions.local_curve = revision,
                SidecarKind::LocalHsl => revisions.local_hsl = revision,
                SidecarKind::CustomMask => revisions.custom_mask = revision,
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
        // Supported beauty controls. Other retained ABI fields remain disabled
        // until they are rebuilt and get their own project keys.
        block.set(index::SKIN_SMOOTH, params.skin_smooth);
        block.set(index::BLEMISH, params.blemish);
        block.set(index::SKIN_GLOW, params.skin_glow);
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
        let mut record = 0usize;
        for (slot, values) in params
            .lt_adjustment_bank
            .chunks_exact(index::LOCAL_ADJUSTMENT_VALUE_COUNT)
            .enumerate()
            .filter(|(slot, _)| record_active(params, *slot))
        {
            pack_local_record(&mut block, record, slot, values);
            record += 1;
        }
        if let Some(slot) = local_scalar_slot(params) {
            let base = slot * index::LOCAL_ADJUSTMENT_VALUE_COUNT;
            if params.lt_adjustment_bank[base..base + index::LOCAL_ADJUSTMENT_VALUE_COUNT]
                .iter()
                .all(|value| value.abs() <= f32::EPSILON)
            {
                let values = local_scalar_values(params);
                if values.iter().any(|value| value.abs() > f32::EPSILON) {
                    pack_local_record(&mut block, record, slot, &values);
                }
            }
        }
        block.set(
            index::LOCAL_ADJUSTMENT_COUNT,
            local_record_count(params) as f32,
        );
        block
    }
}

fn local_scalar_values(params: &AdjustParams) -> [f32; 12] {
    [
        params.lt_exposure,
        params.lt_contrast,
        params.lt_brightness,
        params.lt_highlights,
        params.lt_shadows,
        params.lt_whites,
        params.lt_blacks,
        params.lt_texture,
        params.lt_clarity,
        params.lt_dehaze,
        params.lt_vibrance,
        params.lt_saturation,
    ]
}

fn local_scalar_slot(params: &AdjustParams) -> Option<usize> {
    let mask = params.lt_mask.round() as i32;
    let semantic = params.lt_semantic.round() as i32;
    (mask >= 1 && mask <= 6 && semantic >= 0)
        .then(|| pm_render_contract::local_adjustment_record(mask as u8, semantic as u8))
        .flatten()
}

fn record_active(params: &AdjustParams, slot: usize) -> bool {
    let base = slot * indices::LOCAL_ADJUSTMENT_VALUE_COUNT;
    params.lt_adjustment_bank[base..base + indices::LOCAL_ADJUSTMENT_VALUE_COUNT]
        .iter()
        .any(|value| value.abs() > f32::EPSILON)
        || params.lt_hsl_bank[slot * 24..(slot + 1) * 24]
            .iter()
            .any(|value| value.abs() > f32::EPSILON)
        || params.lt_curve_active[slot] != 0
}

fn local_record_count(params: &AdjustParams) -> usize {
    let dense = (0..LOCAL_ADJUSTMENT_RECORDS)
        .filter(|&slot| record_active(params, slot))
        .count();
    let scalar = local_scalar_slot(params).is_some_and(|slot| {
        let base = slot * indices::LOCAL_ADJUSTMENT_VALUE_COUNT;
        params.lt_adjustment_bank[base..base + indices::LOCAL_ADJUSTMENT_VALUE_COUNT]
            .iter()
            .all(|value| value.abs() <= f32::EPSILON)
            && local_scalar_values(params)
                .iter()
                .any(|value| value.abs() > f32::EPSILON)
    });
    dense + usize::from(scalar)
}

fn pack_local_record(block: &mut RenderParameterBlock, record: usize, slot: usize, values: &[f32]) {
    let base = indices::LOCAL_ADJUSTMENT_BANK + record * indices::LOCAL_ADJUSTMENT_RECORD_VALUES;
    let (mask, semantic) = pm_render_contract::local_adjustment_address(slot)
        .expect("local record slot is within the canonical mapping");
    block.set(base, f32::from(mask) * 32.0 + f32::from(semantic));
    for (control, value) in values.iter().copied().enumerate() {
        block.set(base + 1 + control, value);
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
    fn reports_all_extended_local_sidecar_revisions() {
        use pm_render_contract::{
            ElementType, MappingRole, LOCAL_ADJUSTMENT_RECORDS, LOCAL_CURVE_SAMPLES,
        };
        let descriptors = [
            (
                SidecarKind::LocalCurve,
                MappingDescriptor::tight(
                    MappingRole::Sidecar,
                    ElementType::F32,
                    LOCAL_CURVE_SAMPLES as u32,
                    LOCAL_ADJUSTMENT_RECORDS as u32,
                    4,
                    7,
                    11,
                )
                .unwrap(),
            ),
            (
                SidecarKind::LocalHsl,
                MappingDescriptor::tight(
                    MappingRole::Sidecar,
                    ElementType::F32,
                    24,
                    LOCAL_ADJUSTMENT_RECORDS as u32,
                    1,
                    7,
                    12,
                )
                .unwrap(),
            ),
            (
                SidecarKind::CustomMask,
                MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U8, 8, 8, 8, 7, 13)
                    .unwrap(),
            ),
        ];
        let revisions = HalideParameterSnapshot::new(1, AdjustParams::default(), descriptors)
            .unwrap()
            .sidecar_revisions();
        assert_eq!(revisions.local_curve, 11);
        assert_eq!(revisions.local_hsl, 12);
        assert_eq!(revisions.custom_mask, 13);
    }

    #[test]
    fn packs_all_local_controls_as_runtime_records() {
        let mut params = AdjustParams::default();
        params.lt_adjustment_bank[4] = 80.0; // slot 0 shadows
        let second = 5 * indices::LOCAL_ADJUSTMENT_VALUE_COUNT;
        params.lt_adjustment_bank[second] = 1.25; // slot 5 exposure
        let block = HalideParameterSnapshot::new(1, params, [])
            .unwrap()
            .render_parameters();
        assert_eq!(block.get(indices::LOCAL_ADJUSTMENT_COUNT), 2.0);
        assert_eq!(block.get(indices::LOCAL_ADJUSTMENT_BANK), 32.0);
        assert_eq!(block.get(indices::LOCAL_ADJUSTMENT_BANK + 1 + 4), 80.0);
        let record = indices::LOCAL_ADJUSTMENT_BANK + indices::LOCAL_ADJUSTMENT_RECORD_VALUES;
        assert_eq!(block.get(record), 37.0);
        assert_eq!(block.get(record + 1), 1.25);
    }

    #[test]
    fn rejects_non_finite_public_parameter() {
        let params = AdjustParams {
            exposure: f32::NAN,
            ..AdjustParams::default()
        };
        assert!(HalideParameterSnapshot::new(1, params, []).is_err());
    }
}
