// Same positive-domain Halide IROperator log/exp polynomial and evaluation order
// as s1_basic_sample.wgsl. Standard libm powf moves hard range boundaries.
pub(super) fn gamma_to_linear(value: f32) -> f32 {
    if value <= 0.04045 { return value * (1.0f32 / 12.92f32); }
    let value = value * (1.0f32 / 1.055f32) + (0.055f32 / 1.055f32);
    let bits = value.to_bits() as i32;
    let mantissa = bits & 0x007fffff;
    let bias = 127 - (mantissa >> 22);
    let exponent = (bits >> 23) - bias;
    let r = f32::from_bits((mantissa | (bias << 23)) as u32) - 1.0;
    let r2 = r*r;
    let mut even = 0.05111976432738144643f32;
    let mut odd = -0.11793923497136414580f32;
    even = even*r2+0.14971993724699017569;
    odd = odd*r2-0.16862004708254804686;
    even = even*r2+0.19980668101718729313;
    odd = odd*r2-0.24991211576292837737;
    even = even*r2+0.33333435275479328386;
    odd = odd*r2-0.50000106292873236491;
    even = even*r2+1.0;
    odd *= r2;
    let logarithm = (odd+exponent as f32*std::f32::consts::LN_2)+even*r;
    let full = logarithm*2.4;
    let k = (logarithm*(2.4f32*std::f32::consts::LOG2_E)).floor();
    let x = full-k*std::f32::consts::LN_2;
    let x2 = x*x;
    even = 0.00031965933071842413;
    odd = 0.00119156835564003744;
    even = even*x2+0.00848988645943932717;
    odd = odd*x2+0.04160188091348320655;
    even = even*x2+0.16667983794100929562;
    odd = odd*x2+0.49999899033463041098;
    even = even*x2+1.0;
    odd = odd*x2+1.0;
    (even*x+odd)*f32::from_bits(((k as i32+127)<<23) as u32)
}
