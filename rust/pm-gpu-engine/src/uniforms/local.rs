//! Binary-compatible records and uniforms for runtime/local_controls.h.
use anyhow::{ensure, Result};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalControlRecord {
    pub mask: u32,
    pub semantic: u32,
    /// exposure, contrast, brightness, highlights, shadows, whites, blacks,
    /// texture, clarity, dehaze, vibrance, saturation.
    pub values: [f32; 12],
}
unsafe impl bytemuck::Zeroable for LocalControlRecord {}
unsafe impl bytemuck::Pod for LocalControlRecord {}

pub fn validate_records(records: &[LocalControlRecord]) -> Result<()> {
    ensure!(records.len() <= 110, "local controls support at most 110 records");
    for record in records {
        ensure!(
            (1..=14).contains(&record.mask) && record.semantic < 17,
            "local record requires mask 1..14 and semantic 0..16"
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
