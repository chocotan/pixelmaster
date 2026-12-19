//! Each shared signed control selects at most one atlas for the current bank.
use super::MakeupParams;
use crate::lut_registry::LutId;

fn signed(value: f32, positive: LutId, negative: LutId) -> Option<LutId> {
    (value != 0.).then_some(if value < 0. { negative } else { positive })
}

pub(super) fn luts(p: &MakeupParams) -> [Option<LutId>; 7] {
    use LutId::*;
    let [master, saturation, luma] = p.lip_degrees();
    [
        signed(p.brow_enhance, EyebrowLut, EyebrowDodge),
        signed(p.eye_enhance, EyeshadowLut, EyeshadowDodge),
        signed(p.eye_saturation, EyeSatPos, EyeSatNeg),
        signed(p.eye_luma, EyeLumaPos, EyeLumaNeg),
        signed(master, LipMaster, LipDodge),
        signed(saturation, LipSatPos, LipSatNeg),
        signed(luma, LipLumaPos, LipLumaNeg),
    ]
}
