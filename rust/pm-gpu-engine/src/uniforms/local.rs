//! Binary-compatible records and uniforms for runtime/local_controls.h.
use anyhow::{ensure, Result};
use pm_render_contract::{CUSTOM_MASK_SLOTS, LOCAL_ADJUSTMENT_RECORDS, LOCAL_ADJUSTMENT_VALUE_COUNT};

/// Number of `Rgba32Float` layers produced by `aux_local_controls.wgsl`
/// (layers 0..2 = 12 tone/detail/sat controls; layer 3 = `[temp, tint, 0, 0]`).
pub const LOCAL_CONTROL_LAYERS: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalControlRecord {
    pub mask: u32,
    pub semantic: u32,
    /// exposure, contrast, brightness, highlights, shadows, whites, blacks,
    /// texture, clarity, dehaze, vibrance, saturation, temperature, tint.
    pub values: [f32; LOCAL_ADJUSTMENT_VALUE_COUNT],
}
unsafe impl bytemuck::Zeroable for LocalControlRecord {}
unsafe impl bytemuck::Pod for LocalControlRecord {}

pub fn validate_records(records: &[LocalControlRecord]) -> Result<()> {
    let max_mask = 6 + CUSTOM_MASK_SLOTS as u32;
    ensure!(
        records.len() <= LOCAL_ADJUSTMENT_RECORDS,
        "local controls support at most {LOCAL_ADJUSTMENT_RECORDS} records"
    );
    for record in records {
        ensure!(
            (1..=max_mask).contains(&record.mask) && record.semantic < 17,
            "local record requires mask 1..{max_mask} and semantic 0..16"
        );
        ensure!(
            record.values.iter().all(|v| v.is_finite()),
            "local record values must be finite"
        );
    }
    Ok(())
}

// The product list also contains color-only records, which must not dilute tone controls.
pub(crate) fn tone_records(records: &[LocalControlRecord]) -> Result<std::borrow::Cow<'_, [LocalControlRecord]>> {
    validate_records(records)?;
    let active = |r: &LocalControlRecord| r.values.iter().any(|v| v.abs() > f32::EPSILON);
    if records.iter().all(active) {
        return Ok(std::borrow::Cow::Borrowed(records));
    }
    Ok(std::borrow::Cow::Owned(records.iter().copied().filter(active).collect()))
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct LocalControlParams {
    pub ai: [u32; 4],
    pub custom: [u32; 4],
    pub output: [u32; 4],
}
unsafe impl bytemuck::Zeroable for LocalControlParams {}
unsafe impl bytemuck::Pod for LocalControlParams {}
