// Scalar-weight HLF surface accumulation helpers (zero dynamic Expression::Access).
struct HlfSse41Sum { sum: vec3f, norm: f32 }
fn hlf_sse41_mul(a: vec3f, b: f32) -> vec3f { return fma(a, vec3f(b), vec3f(0.)); }
fn hlf_sse41_add(a: vec3f, b: vec3f) -> vec3f { return fma(vec3f(1.), a, b); }
fn hlf_sse41_accum(sum: vec3f, norm: f32, value: vec3f, weight: f32) -> HlfSse41Sum {
    return HlfSse41Sum(
        hlf_sse41_add(sum, hlf_sse41_mul(value, weight)),
        fma(1., norm, weight),
    );
}
