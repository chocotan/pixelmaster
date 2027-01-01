//! Native target arithmetic is selected when compiling a pass, never from image data.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum NativeArithmetic {
    /// Existing standalone/plugin contract, qualified by the immutable Host/FMA fixtures.
    HostFma,
    /// Existing production CPU contract, qualified by the pinned SSE4.1 worker.
    CanonicalSse41,
}

use anyhow::{ensure, Context, Result};

/// Apply only the qualified expressions, in source order. Match against the
/// original text throughout so a replacement cannot become another input.
fn arithmetic_profile(base: &str, expressions: &[(&str, &str)]) -> Result<String> {
    let mut source = String::with_capacity(base.len() + 256);
    let mut cursor = 0;
    for &(original, variant) in expressions {
        let mut matches = base.match_indices(original);
        let (at, _) = matches.next().with_context(|| format!("missing WGSL expression: {original}"))?;
        ensure!(at >= cursor && matches.next().is_none(), "ambiguous WGSL expression: {original}");
        source.push_str(&base[cursor..at]);
        source.push_str(variant);
        cursor = at + original.len();
    }
    source.push_str(&base[cursor..]);
    Ok(source)
}

/// Band-pass neutral-gray surface shader uses one unified WGSL contract across both profiles.
pub fn surface_shader_from_components(base: &str, _arithmetic: NativeArithmetic) -> Result<String> {
    ensure!(
        base.matches("fn skin_smooth(").count() == 1
            && base.matches("fn pure_face_skin_mask(").count() == 1
            && base.matches("fn finish_byte(").count() == 1,
        "surface shader source drift"
    );
    Ok(base.to_owned())
}

const GLOW_SSE41_DOMINANT: [(&str, &str); 5] = [
    ("let light=fma(rgb.b,0.114f*(1.f/255.f),fma(rgb.g,0.587f*(1.f/255.f),fma(rgb.r,0.299f*(1.f/255.f),-0.54)));",
     "let light=fma(1.,fma(1.,fma(rgb.r,0.299f*(1.f/255.f),0.),-0.54),fma(1.,fma(rgb.g,0.587f*(1.f/255.f),0.),fma(rgb.b,0.114f*(1.f/255.f),0.)));"),
    ("let rp=fma(max((rgb.r-rgb.g)*(1./255.),0.14),8.,-1.12);",
     "let rp=fma(1.,fma(max((rgb.r-rgb.g)*(1./255.),0.14),8.,0.),-1.12);"),
    ("fma(rp,rp,1.)", "fma(1.,fma(rp,rp,0.),1.)"),
    ("return vec4f(fma(a.rgb,vec3f(a.a),b.rgb*b.a),a.a+b.a);",
     "return vec4f(fma(vec3f(1.),fma(a.rgb,vec3f(a.a),vec3f(0.)),fma(b.rgb,vec3f(b.a),vec3f(0.))),a.a+b.a);"),
    ("let sum=(a+c)+(b+d);", "let sum=(a+b)+(c+d);"),
];

/// Original SSE4.1 dominant dot/reduction tree; all water/deoil expressions stay unchanged.
pub fn glow_shader_from_components(base: &str, arithmetic: NativeArithmetic) -> Result<String> {
    match arithmetic {
        NativeArithmetic::HostFma => Ok(base.to_owned()),
        NativeArithmetic::CanonicalSse41 => arithmetic_profile(base, &GLOW_SSE41_DOMINANT),
    }
}

const UNIFICATION_POW_APPROX: &str = "fn positive_pow_approx(v:f32,power:f32)->f32 {\n    let bits=bitcast<i32>(select(v,1.,v==0.));let mantissa=bits&0x007fffff;let bias=127-(mantissa>>22u);\n    let exponent=(bits>>23u)-bias;let r=bitcast<f32>(mantissa|(bias<<23u))-1.;let r2=r*r;\n    var even=fma(0.05111976432738144643,r2,0.14971993724699017569);\n    var odd=fma(-0.11793923497136414580,r2,-0.16862004708254804686);\n    even=fma(even,r2,0.19980668101718729313);odd=fma(odd,r2,-0.24991211576292837737);\n    even=fma(even,r2,0.33333435275479328386);odd=fma(odd,r2,-0.50000106292873236491);\n    even=fma(even,r2,1.);odd=odd*r2;\n    let logarithm=fma(even,r,fma(f32(exponent),0.6931471805599453,odd));\n    let full=logarithm*power;let k=floor(logarithm*(power*1.4426950408889634));\n    let x=fma(-k,0.6931471805599453,full);let x2=x*x;\n    even=fma(0.00031965933071842413,x2,0.00848988645943932717);\n    odd=fma(0.00119156835564003744,x2,0.04160188091348320655);\n    even=fma(even,x2,0.16667983794100929562);odd=fma(odd,x2,0.49999899033463041098);\n    even=fma(even,x2,1.);odd=fma(odd,x2,1.);\n    let scale=bitcast<f32>((i32(k)+127)<<23u);return select(fma(even,x,odd)*scale,0.,v==0.);\n}";
const UNIFICATION_POW_STEP: &str = "fn pow_step_rounded(a:f32,b:f32,c:f32)->f32 {return fma(1.,fma(a,b,0.),c);}\n";

/// The SSE4.1 profile rounds multiply and add separately at 17 polynomial nodes.
pub fn unification_shader_from_components(base: &str, arithmetic: NativeArithmetic) -> Result<String> {
    if arithmetic == NativeArithmetic::HostFma {
        return Ok(base.to_owned());
    }
    ensure!(base.matches("fn positive_pow_approx(").count() == 1
        && !base.contains("pow_step_rounded"), "positive power approximation source drift");
    static ROUNDED_POW: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        let fragment = UNIFICATION_POW_APPROX.replace("fma(", "pow_step_rounded(");
        format!("{UNIFICATION_POW_STEP}{fragment}")
    });
    arithmetic_profile(base, &[(UNIFICATION_POW_APPROX, ROUNDED_POW.as_str())])
}

/// Raw complete correction component; only the two qualified local expressions vary.
pub fn correction_shader_from_components(base: &str, arithmetic: NativeArithmetic) -> Result<String> {
    const HOST_FMA: [(&str, &str); 2] = [
        ("let left=fma(a,vec3f(1.-t),vec3f(0.));let right=fma(b,vec3f(t),vec3f(0.));\n    return fma(vec3f(1.),left,right);",
         "return weighted(a,b,t);"),
        ("let range=s3_source_add(s3_source_mul(hi,1./1020.),-min(s3_source_mul(lo,1./1020.),1.));",
         "let range=fma(hi,1./1020.,-min(fma(lo,1./1020.,0.),1.));"),
    ];
    match arithmetic {
        NativeArithmetic::HostFma => arithmetic_profile(base, &HOST_FMA),
        NativeArithmetic::CanonicalSse41 => Ok(base.to_owned()),
    }
}

/// Prepared RGB8 HLF uses one explicit-rounding contract on both project profiles.
/// The retired Gaussian reduction is not an oracle for the recovered operator.
pub fn hlf_shader_from_components(base: &str, _sse41: &str, _arithmetic: NativeArithmetic) -> Result<String> {
    ensure!(base.matches("fn mean64(").count() == 1
        && base.matches("fn reconstruct_byte(").count() == 1
        && base.matches("fn resize_byte(").count() == 1,
        "prepared HLF shader source drift");
    Ok(base.to_owned())
}

pub fn hlf_shader_source(arithmetic: NativeArithmetic) -> Result<String> {
    hlf_shader_from_components(
        include_str!("../../shaders/s3_hlfreq.wgsl"),
        include_str!("../../shaders/s3_hlfreq_sse41.wgsl"),
        arithmetic,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hlf_profiles_share_the_prepared_byte_operator() {
        let base = include_str!("../../shaders/s3_hlfreq.wgsl");
        for profile in [NativeArithmetic::HostFma, NativeArithmetic::CanonicalSse41] {
            assert_eq!(hlf_shader_source(profile).unwrap(), base);
            assert!(hlf_shader_from_components("", "", profile).is_err());
        }
    }
    #[test]
    fn unification_profile_changes_only_whitelisted_pow_nodes() {
        let base = include_str!("../../shaders/s3_unification.wgsl");
        assert_eq!(UNIFICATION_POW_APPROX.matches("fma(").count(), 17);
        assert_eq!(unification_shader_from_components(base, NativeArithmetic::HostFma).unwrap(), base);
        let canonical = unification_shader_from_components(base, NativeArithmetic::CanonicalSse41).unwrap();
        let (prefix, suffix) = base.split_once(UNIFICATION_POW_APPROX).unwrap();
        let fragment = UNIFICATION_POW_APPROX.replace("fma(", "pow_step_rounded(");
        assert_eq!(canonical, format!("{prefix}{UNIFICATION_POW_STEP}{fragment}{suffix}"));
        assert_eq!(canonical.replace(&format!("{UNIFICATION_POW_STEP}{fragment}"), UNIFICATION_POW_APPROX), base);
        for drift in [base.replace(UNIFICATION_POW_APPROX, ""),
            format!("{base}{UNIFICATION_POW_APPROX}"),
            base.replace("var even=fma(", "var even = fma("),
            format!("{base}fn positive_pow_approx(v:f32)->f32 {{return v;}}"),
            format!("{base}{UNIFICATION_POW_STEP}")] {
            assert!(unification_shader_from_components(&drift, NativeArithmetic::CanonicalSse41).is_err());
        }
    }
    #[test]
    fn dominant_profile_changes_only_traced_sse41_dot_and_reduction() {
        let base = include_str!("../../shaders/s3_glow.wgsl");
        assert_eq!(glow_shader_from_components(base, NativeArithmetic::HostFma).unwrap(), base);
        let mut restored = glow_shader_from_components(base, NativeArithmetic::CanonicalSse41).unwrap();
        for (original, canonical) in GLOW_SSE41_DOMINANT {
            assert_eq!(base.matches(original).count(), 1);
            assert_eq!(restored.matches(canonical).count(), 1);
            restored = restored.replace(canonical, original);
            assert!(glow_shader_from_components(&base.replace(original, ""), NativeArithmetic::CanonicalSse41).is_err());
            assert!(glow_shader_from_components(&format!("{base}{original}"), NativeArithmetic::CanonicalSse41).is_err());
        }
        assert_eq!(restored, base);
    }
    #[test]
    fn arithmetic_changes_only_qualified_expressions() {
        let surface = include_str!("../../shaders/s3_surface.wgsl");
        let correction = include_str!("../../shaders/s3_correction.wgsl");
        for profile in [NativeArithmetic::HostFma, NativeArithmetic::CanonicalSse41] {
            assert_eq!(surface_shader_from_components(surface, profile).unwrap(), surface);
            assert!(surface_shader_from_components("", profile).is_err());
        }
        assert_eq!(correction_shader_from_components(correction, NativeArithmetic::CanonicalSse41).unwrap(), correction);
        let host = correction_shader_from_components(correction, NativeArithmetic::HostFma).unwrap();
        assert_eq!(host, correction.replace(
            "let range=s3_source_add(s3_source_mul(hi,1./1020.),-min(s3_source_mul(lo,1./1020.),1.));",
            "let range=fma(hi,1./1020.,-min(fma(lo,1./1020.,0.),1.));").replace(
            "let left=fma(a,vec3f(1.-t),vec3f(0.));let right=fma(b,vec3f(t),vec3f(0.));\n    return fma(vec3f(1.),left,right);",
            "return weighted(a,b,t);"));
        assert!(correction_shader_from_components("", NativeArithmetic::HostFma).is_err());
    }
}
