//! Raw channel access for the engine's little-endian RGBA16F buffer.

/// Preserve signed zero and the sign and payload of a NaN. Clipping, transfer
/// functions and any canonicalization belong to each consumer.
#[inline]
fn decode_f16_bits(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1f;
    let frac = (bits & 0x03ff) as u32;
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let shift = frac.leading_zeros() - 21;
            let mant = (frac << shift) & 0x03ff;
            let e = 127 - 14 - shift;
            sign | (e << 23) | (mant << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        let e = (exp as u32) + (127 - 15);
        sign | (e << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
}

#[inline]
pub(crate) fn read_f16_le(bytes: [u8; 2]) -> f32 {
    decode_f16_bits(u16::from_le_bytes(bytes))
}
