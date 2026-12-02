use crate::{ElementType, MappingDescriptor, MappingRole, ProtocolError, ProtocolResult};
use serde::{Deserialize, Serialize};

/// Unrotated active Bayer window; all numeric calibration is consumed by Halide AOT.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BayerMetadata {
    pub cfa_channels: [[u8; 2]; 2],
    pub red_offset: [u8; 2],
    pub black: u32,
    pub channel_black: [u32; 4],
    pub black_pattern_width: u32,
    pub black_pattern_height: u32,
    pub black_pattern: Vec<u32>,
    pub white_level: u32,
    pub daylight_wb: [f32; 4],
    pub rgb_cam: [[f32; 4]; 3],
    pub orientation: u8,
    /// Crop in oriented coordinates, matching the developed original's extent.
    pub crop: [u32; 4],
}

impl BayerMetadata {
    pub fn validate(&self, d: MappingDescriptor) -> ProtocolResult<()> {
        d.validate()?;
        let bad = |s: &str| ProtocolError::InvalidMapping(s.into());
        if d.role != MappingRole::Sidecar || d.element_type != ElementType::U16 || d.channels != 1
            || d.row_stride_bytes != u64::from(d.width) * 2 || d.width % 2 != 0 || d.height % 2 != 0
            || self.orientation > 7 || self.red_offset.iter().any(|v| *v > 1) {
            return Err(bad("denoise requires tight even integer U16 Bayer and valid orientation"));
        }
        let [rx, ry] = self.red_offset;
        for y in 0..2 { for x in 0..2 {
            let c = self.cfa_channels[y][x];
            let valid = if x == rx as usize && y == ry as usize { c == 0 }
                else if x != rx as usize && y != ry as usize { c == 2 } else { c == 1 || c == 3 };
            if !valid { return Err(bad("unsupported non-Bayer CFA")); }
        }}
        let n = u64::from(self.black_pattern_width) * u64::from(self.black_pattern_height);
        if n > 4096 || n != self.black_pattern.len() as u64
            || (self.black_pattern_width == 0) != (self.black_pattern_height == 0)
            || self.white_level == 0 || self.white_level > 65535 {
            return Err(bad("invalid Bayer black pattern or white level"));
        }
        let pattern_max = self.black_pattern.iter().copied().max().unwrap_or(0);
        if self.daylight_wb.iter().any(|v| !v.is_finite() || *v < 0.0 || *v > 100.0) {
            return Err(bad("invalid Bayer daylight white balance"));
        }
        for c in self.cfa_channels.iter().flatten() {
            let wb = if *c == 3 && self.daylight_wb[3] == 0.0 { self.daylight_wb[1] } else { self.daylight_wb[*c as usize] };
            if !wb.is_finite() || wb <= 0.0 || wb > 100.0
                || u64::from(self.black) + u64::from(self.channel_black[*c as usize]) + u64::from(pattern_max) >= u64::from(self.white_level) {
                return Err(bad("invalid Bayer channel calibration"));
            }
        }
        if self.rgb_cam.iter().flatten().any(|v| !v.is_finite() || v.abs() > 100.0)
            || self.rgb_cam.iter().any(|row| row.iter().all(|v| *v == 0.0)) {
            return Err(bad("invalid Bayer camera matrix"));
        }
        let (w,h) = if self.orientation & 4 != 0 { (d.height,d.width) } else { (d.width,d.height) };
        let [x,y,cw,ch] = self.crop;
        if cw == 0 || ch == 0 || u64::from(x)+u64::from(cw)>u64::from(w) || u64::from(y)+u64::from(ch)>u64::from(h) {
            return Err(bad("Bayer oriented crop exceeds active source"));
        }
        Ok(())
    }

    pub fn tiles(&self, width: u32, height: u32) -> Vec<[u32; 2]> {
        let axis = |n: u32| {
            if n <= 512 { return vec![0]; }
            let intervals = (n-512).div_ceil(448);
            (0..=intervals).map(|i| (i*(n-512)+intervals/2)/intervals).collect::<Vec<_>>()
        };
        let xs = axis(width/2 + u32::from(self.red_offset[0]));
        let ys = axis(height/2 + u32::from(self.red_offset[1]));
        ys.into_iter().flat_map(|y| xs.iter().map(move |x| [*x,y])).collect()
    }
}
