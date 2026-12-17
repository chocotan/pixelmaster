//! Small pure-math primitives shared across render contract consumers.

/// SplitMix64 / Stafford Mix13 64-bit avalanche finalizer.
#[inline]
pub const fn splitmix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Bilinear corner interpolation over `(v00, v10, v01, v11)` using weights `(tx, ty)`.
///
/// Performs corner mixing only (no coordinate mapping or clamping) and preserves the exact
/// `a * (1.0 - t) + b * t` evaluation order shared by CPU mask and ROI resamplers.
#[inline]
pub fn bilinear_mix_f32(v00: f32, v10: f32, v01: f32, v11: f32, tx: f32, ty: f32) -> f32 {
    let itx = 1.0 - tx;
    let top = v00 * itx + v10 * tx;
    let bottom = v01 * itx + v11 * tx;
    top * (1.0 - ty) + bottom * ty
}
