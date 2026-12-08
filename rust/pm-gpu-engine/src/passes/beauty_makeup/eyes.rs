//! Bright-eye assets and full-canvas catchlight lifetime; eye-red needs no LUT.
use super::MakeupParams;
use crate::lut_registry::LutId;
pub(super) fn saturation_lut(p: &MakeupParams) -> Option<LutId> {
    (p.eye_bright > 0.).then_some(LutId::EyePupilSat)
}
pub(super) fn scratch_extent(width: u32, height: u32, p: &MakeupParams, covered: bool) -> [u32; 2] {
    if p.eye_bright > 0. && covered {
        [width, height]
    } else {
        [1, 1]
    }
}
