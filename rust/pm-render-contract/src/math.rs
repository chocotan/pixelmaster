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

/// Two points in the same coordinate space. An unclamped t permits extrapolation.
#[inline]
pub fn lerp2(a: [f32; 2], b: [f32; 2], t: f32) -> [f32; 2] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

/// Signed double area. Mesh-specific degeneracy thresholds stay at the caller.
#[inline]
pub fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Cubic Hermite ramp with zero endpoint slopes, clamped to the unit interval.
#[inline]
pub fn smoothstep01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Signed, distinct edges. Callers that permit coincident edges choose their
/// own threshold and endpoint before invoking the unit ramp.
#[inline]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    smoothstep01((x - edge0) / (edge1 - edge0))
}

/// Increasing feather only. Preserve a finite slope even at zero width.
#[inline]
pub fn smoothstep_rising(edge0: f32, edge1: f32, x: f32) -> f32 {
    const MIN_WIDTH: f32 = 1e-6;
    smoothstep01((x - edge0) / (edge1 - edge0).max(MIN_WIDTH))
}
