//! Signed eye/lip LUT directions are chosen before borrowing any registry asset.
use super::MakeupParams;
use crate::lut_registry::LutId;
pub(super) fn luts(p: &MakeupParams) -> [Option<LutId>; 7] {
    use LutId::*;
    [
        (p.brow_enhance > 0.1).then_some(EyebrowLut),
        (p.eye_enhance > 0.1).then_some(EyeshadowLut),
        (p.eye_saturation.abs() > 0.1).then_some(if p.eye_saturation < 0. {
            EyeSatNeg
        } else {
            EyeSatPos
        }),
        (p.eye_luma.abs() > 0.1).then_some(if p.eye_luma < 0. {
            EyeLumaNeg
        } else {
            EyeLumaPos
        }),
        (p.lip_enhance > 0.1).then_some(LipSatPos),
        (p.lip_saturation.abs() > 0.1).then_some(if p.lip_saturation < 0. {
            LipSatNeg
        } else {
            LipSatPos
        }),
        (p.lip_luma.abs() > 0.1).then_some(if p.lip_luma < 0. {
            LipLumaNeg
        } else {
            LipLumaPos
        }),
    ]
}
