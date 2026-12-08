//! Exact finite-domain encoding used inside portrait.h's strict HLFreq apply.
//! This is an operator LUT, not a reference/oracle. Hardware parity still runs the
//! actual production Halide helper. The caller uploads/charges these 64 KiB once.
use std::sync::OnceLock;
pub const SURFACE_HIGH_LUT_BYTES: u64 = 256 * 256;
pub fn high_frequency_codes() -> &'static [u8] {
    static TABLE: OnceLock<Vec<u8>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut bytes = Vec::with_capacity(SURFACE_HIGH_LUT_BYTES as usize);
        for original in 0..256 {
            for low in 0..256 {
                let source = original as f32 * (1.0f32 / 255.);
                let base = low as f32 * (1.0f32 / 255.);
                let difference = source - base;
                let half = 0.5f32 * difference;
                let scaled = half * 255.;
                bytes.push((scaled + 128.).round_ties_even().clamp(0., 255.) as u8);
            }
        }
        bytes
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn encoding_lut_has_all_byte_pairs_and_keeps_neutral() {
        let t = high_frequency_codes();
        assert_eq!(t.len(), 65536);
        for value in 0..256 {
            assert_eq!(t[value * 256 + value], 128);
        }
        assert_eq!(t[255 * 256], 255);
        assert_eq!(t[255], 0);
    }
}
