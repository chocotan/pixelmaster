//! Shared access to little-endian RGBA16F channel values.
#[inline]
pub(crate) fn read_f16_le(bytes: [u8; 2]) -> f32 {
    half::f16::from_le_bytes(bytes).to_f32()
}
