//! Domain-specific local display-color sidecars; never the native flat parameter block.
use crate::uniforms::local::{validate_records, LocalControlRecord};
use anyhow::{ensure, Result};
use pm_render_contract::{CUSTOM_MASK_SLOTS, LOCAL_ADJUSTMENT_RECORDS};
#[cfg(test)]
use pm_render_contract::LOCAL_ADJUSTMENT_VALUE_COUNT;
pub const LOCAL_COLOR_RECORDS: usize = LOCAL_ADJUSTMENT_RECORDS;
pub const LOCAL_COLOR_SAMPLES: usize = 256;
pub const LOCAL_HSL_FLOATS: usize = LOCAL_COLOR_RECORDS * 24;

#[derive(Clone, Debug)]
pub struct LocalColorSidecars {
    pub hsl: Vec<[f32; 24]>,
}
impl Default for LocalColorSidecars {
    fn default() -> Self {
        Self {
            hsl: vec![[0.; 24]; LOCAL_COLOR_RECORDS],
        }
    }
}
impl LocalColorSidecars {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.hsl.len() == LOCAL_COLOR_RECORDS
                && self.hsl.iter().flatten().all(|v| v.is_finite() && v.abs() <= 65504.),
            "local HSL requires {LOCAL_COLOR_RECORDS} finite 24-value records"
        );
        Ok(())
    }
    pub(crate) fn packed(&self, records: &[LocalControlRecord]) -> Result<Vec<u8>> {
        self.validate()?;
        validate_records(records)?;
        let mut bytes = bytemuck::cast_slice(&self.hsl).to_vec();
        for record in records {
            let canonical = canonical(record.mask, record.semantic)?;
            bytes.extend_from_slice(bytemuck::cast_slice(&[record.mask, record.semantic, canonical, 0]));
        }
        if records.is_empty() {
            bytes.extend_from_slice(&[0; 16]);
        }
        Ok(bytes)
    }
}
pub fn validate_local_curves(lut: &[[f32; 4]]) -> Result<()> {
    ensure!(
        lut.len() == LOCAL_COLOR_RECORDS * LOCAL_COLOR_SAMPLES
            && lut.iter().flatten().all(|v| v.is_finite() && v.abs() <= 65504.),
        "local curves require {LOCAL_COLOR_RECORDS} record-major 256xRGBA finite LUTs"
    );
    Ok(())
}
pub(crate) fn identity_curves() -> Vec<[f32; 4]> {
    (0..LOCAL_COLOR_RECORDS)
        .flat_map(|_| (0..LOCAL_COLOR_SAMPLES).map(|i| [i as f32 / 255.; 4]))
        .collect()
}
pub fn canonical(mask: u32, semantic: u32) -> Result<u32> {
    let max_mask = 6 + CUSTOM_MASK_SLOTS as u32;
    ensure!((1..=max_mask).contains(&mask) && semantic < 17, "invalid local color address");
    let value = if mask <= 6 {
        (mask - 1) * 17 + semantic
    } else {
        102 + mask - 7
    };
    ensure!((value as usize) < LOCAL_COLOR_RECORDS, "invalid local color canonical index");
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn canonical_layout_and_local_payload_are_bounded() {
        assert_eq!(canonical(3,0).unwrap(),34);assert_eq!(canonical(6,16).unwrap(),101);assert_eq!(canonical(14,0).unwrap(),109);
        assert_eq!(canonical(38,0).unwrap(),133);
        assert!(canonical(0,0).is_err());assert!(canonical(1,17).is_err());assert!(canonical(39,0).is_err());
        let mut sidecars=LocalColorSidecars::default();sidecars.hsl[34][1]=17.;
        let records=[LocalControlRecord{mask:3,semantic:0,values:[0.;LOCAL_ADJUSTMENT_VALUE_COUNT]}];
        let bytes=sidecars.packed(&records).unwrap();assert_eq!(bytes.len(),LOCAL_HSL_FLOATS*4+16);
        let address:&[u32]=bytemuck::cast_slice(&bytes[LOCAL_HSL_FLOATS*4..]);assert_eq!(address,&[3,0,34,0]);
        let value=f32::from_le_bytes(bytes[(34*24+1)*4..(34*24+2)*4].try_into().unwrap());assert_eq!(value,17.);
        sidecars.hsl[0][0]=f32::NAN;assert!(sidecars.validate().is_err());
        let mut curves=identity_curves();assert!(validate_local_curves(&curves).is_ok());curves[0][0]=f32::INFINITY;assert!(validate_local_curves(&curves).is_err());
        assert!(validate_local_curves(&[]).is_err());
    }
}

/// Cloned GPU handles from source-owned, budgeted sidecar state.
#[derive(Clone)]
pub struct LocalColorBindings {
    pub curves: wgpu::Buffer,
    pub data: wgpu::Buffer,
    pub ai: wgpu::Buffer,
    pub custom: wgpu::Buffer,
    pub ai_metadata: [u32; 4],
    pub custom_metadata: [u32; 4],
    pub record_count: u32,
    pub version: u64,
}
impl LocalColorBindings {
    pub fn validate(&self, device: &wgpu::Device) -> Result<()> {
        ensure!((self.record_count as usize) <= LOCAL_COLOR_RECORDS, "too many local color records");
        let mask_bytes = |m: [u32; 4]| {
            crate::aux::local_controls::MaskMetadata {
                width: m[0],
                height: m[1],
                channels: m[2],
            }
            .byte_len()
        };
        let ai_bytes = if self.ai_metadata[2] == 69 { self.ai.size() } else { mask_bytes(self.ai_metadata)? };
        let custom_bytes = mask_bytes(self.custom_metadata)?;
        let lengths = [
            (self.curves.size(), (LOCAL_COLOR_RECORDS * LOCAL_COLOR_SAMPLES * 16) as u64),
            (
                self.data.size(),
                (LOCAL_HSL_FLOATS * 4 + self.record_count.max(1) as usize * 16) as u64,
            ),
            (self.ai.size(), ai_bytes),
            (self.custom.size(), custom_bytes),
        ];
        for ((capacity, needed), buffer) in lengths
            .into_iter()
            .zip([&self.curves, &self.data, &self.ai, &self.custom])
        {
            ensure!(
                needed > 0
                    && capacity >= needed.div_ceil(4) * 4
                    && needed.div_ceil(4) * 4 <= u64::from(device.limits().max_storage_buffer_binding_size)
                    && capacity <= u64::from(device.limits().max_storage_buffer_binding_size)
                    && buffer.usage().contains(wgpu::BufferUsages::STORAGE),
                "local color storage capacity/usage is invalid"
            );
        }
        ensure!(
            self.ai_metadata[2] <= 69 && self.custom_metadata[2] <= CUSTOM_MASK_SLOTS as u32,
            "local color mask channels invalid"
        );
        Ok(())
    }
}
