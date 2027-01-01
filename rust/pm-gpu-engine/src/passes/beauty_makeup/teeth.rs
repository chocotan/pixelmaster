//! Teeth whitening and brightness run before eye brightening.
use super::MakeupParams;
use crate::lut_registry::LutId;
pub(super) fn luts(p: &MakeupParams) -> [Option<LutId>; 2] {
    [
        (p.teeth_white * p.teeth_desaturation > 10.).then_some(LutId::TeethWhiten),
        (p.teeth_white * p.teeth_brightness > 10.).then_some(LutId::TeethBright),
    ]
}
