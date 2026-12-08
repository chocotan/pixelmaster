//! Native target arithmetic is selected when compiling a pass, never from image data.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum NativeArithmetic {
    /// Existing standalone/plugin contract, qualified by the immutable Host/FMA fixtures.
    HostFma,
    /// Existing production CPU contract, qualified by the pinned SSE4.1 worker.
    CanonicalSse41,
}

use anyhow::{ensure, Result};

fn replace(source: &mut String, canonical: &str, host: &str) -> Result<()> {
    ensure!(source.matches(canonical).count() == 1, "native arithmetic source drift: {canonical}");
    *source = source.replace(canonical, host);
    Ok(())
}

/// Raw complete surface component, before an output-format boundary is applied.
pub fn surface_shader_from_components(base: &str, arithmetic: NativeArithmetic) -> Result<String> {
    let mut source = base.to_owned();
    if arithmetic == NativeArithmetic::HostFma {
        replace(&mut source,
            "return quant(fma(vec3f(1.),fma(cons,vec3f(0.30),vec3f(0.)),fma(applied_byte,vec3f(0x1.67ce36p-9f),vec3f(0.))));",
            "return quant(fma(cons,vec3f(0.30),fma(applied_byte,vec3f(0x1.67ce36p-9f),vec3f(0.))));")?;
    } else {
        // The pinned SSE4.1 AOT rounds each mulps/addps separately (Native84 causal traces).
        for (original, canonical) in SURFACE_SSE41_ROUNDING {
            replace(&mut source, original, canonical)?;
        }
    }
    Ok(source)
}

const SURFACE_SSE41_ROUNDING: [(&str, &str); 4] = [
    ("let coarse_coefficient=fma(-wf,0x1.1ab45p-9f,1./255.);",
     "let coarse_coefficient=fma(1.,fma(-wf,0x1.1ab45p-9f,0.),1./255.);"),
    ("let environment=fma(round(wide*255.),vec3f(0x1.9b34dp-10f),round(regional*255.)*0x1.34679cp-9f);",
     "let environment=fma(vec3f(1.),fma(round(wide*255.),vec3f(0x1.9b34dp-10f),vec3f(0.)),fma(round(regional*255.),vec3f(0x1.34679cp-9f),vec3f(0.)));"),
    ("let wide_color=fma(round(coarse*255.),vec3f(coarse_coefficient),environment*(wf*0.55));",
     "let wide_color=fma(vec3f(1.),fma(round(coarse*255.),vec3f(coarse_coefficient),vec3f(0.)),fma(environment,vec3f(fma(wf,0.55,0.)),vec3f(0.)));"),
    ("let low=round(clamp(fma(vec3f(wf),wide_color-fine,fine),vec3f(0.),vec3f(1.))*255.);",
     "let low=round(clamp(fma(vec3f(1.),fma(vec3f(wf),wide_color-fine,vec3f(0.)),fine),vec3f(0.),vec3f(1.))*255.);"),
];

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
    let mut source = base.to_owned();
    if arithmetic == NativeArithmetic::CanonicalSse41 {
        for (original, canonical) in GLOW_SSE41_DOMINANT {
            replace(&mut source, original, canonical)?;
        }
    }
    Ok(source)
}

const UNIFICATION_NATIVE_POW: &str = "fn native_pow(v:f32,power:f32)->f32 {\n    let bits=bitcast<i32>(select(v,1.,v==0.));let mantissa=bits&0x007fffff;let bias=127-(mantissa>>22u);\n    let exponent=(bits>>23u)-bias;let r=bitcast<f32>(mantissa|(bias<<23u))-1.;let r2=r*r;\n    var even=fma(0.05111976432738144643,r2,0.14971993724699017569);\n    var odd=fma(-0.11793923497136414580,r2,-0.16862004708254804686);\n    even=fma(even,r2,0.19980668101718729313);odd=fma(odd,r2,-0.24991211576292837737);\n    even=fma(even,r2,0.33333435275479328386);odd=fma(odd,r2,-0.50000106292873236491);\n    even=fma(even,r2,1.);odd=odd*r2;\n    let logarithm=fma(even,r,fma(f32(exponent),0.6931471805599453,odd));\n    let full=logarithm*power;let k=floor(logarithm*(power*1.4426950408889634));\n    let x=fma(-k,0.6931471805599453,full);let x2=x*x;\n    even=fma(0.00031965933071842413,x2,0.00848988645943932717);\n    odd=fma(0.00119156835564003744,x2,0.04160188091348320655);\n    even=fma(even,x2,0.16667983794100929562);odd=fma(odd,x2,0.49999899033463041098);\n    even=fma(even,x2,1.);odd=fma(odd,x2,1.);\n    let scale=bitcast<f32>((i32(k)+127)<<23u);return select(fma(even,x,odd)*scale,0.,v==0.);\n}";
const UNIFICATION_POW_STEP: &str = "fn native_pow_step_rounded(a:f32,b:f32,c:f32)->f32 {return fma(1.,fma(a,b,0.),c);}\n";

/// Only the 17 traced polynomial nodes round mul/add separately on the pinned SSE4.1 AOT.
pub fn unification_shader_from_components(base: &str, arithmetic: NativeArithmetic) -> Result<String> {
    if arithmetic == NativeArithmetic::HostFma {
        return Ok(base.to_owned());
    }
    ensure!(base.matches("fn native_pow(").count() == 1
        && !base.contains("native_pow_step_rounded"), "native pow function source drift");
    let fragment = UNIFICATION_NATIVE_POW.replace("fma(", "native_pow_step_rounded(");
    let mut source = base.to_owned();
    replace(&mut source, UNIFICATION_NATIVE_POW, &format!("{UNIFICATION_POW_STEP}{fragment}"))?;
    Ok(source)
}

/// Raw complete correction component; only the two qualified local expressions vary.
pub fn correction_shader_from_components(base: &str, arithmetic: NativeArithmetic) -> Result<String> {
    let mut source = base.to_owned();
    if arithmetic == NativeArithmetic::HostFma {
        replace(&mut source,
            "let range=s3_source_add(s3_source_mul(hi,1./1020.),-min(s3_source_mul(lo,1./1020.),1.));",
            "let range=fma(hi,1./1020.,-min(fma(lo,1./1020.,0.),1.));")?;
        replace(&mut source,
            "let left=fma(a,vec3f(1.-t),vec3f(0.));let right=fma(b,vec3f(t),vec3f(0.));\n    return fma(vec3f(1.),left,right);",
            "return weighted(a,b,t);")?;
    }
    Ok(source)
}

const HLF_HOST_REDUCTION: &str = "    var nums:array<vec3f,4>;var dens:array<vec3f,4>;\n    for(var i=0u;i<4u;i++) {\n        nums[i]=fma(weights[i+8u],values[i+8u],fma(weights[i],values[i],vec3f(0.)))+fma(weights[i+4u],values[i+4u],vec3f(0.));\n        dens[i]=(weights[i]+weights[i+8u])+weights[i+4u];\n    }\n    let sum=fma(weights[12],values[12],(nums[0]+nums[2])+(nums[1]+nums[3]))+fma(weights[13],values[13],center);\n    let norm=((dens[0]+dens[2])+(dens[1]+dens[3])+(weights[12]+weights[13]))+1.;\n";
const HLF_SSE41_REDUCTION: &str = "    let reduced=hlf_sse41_reduce(center,values,weights);\n    let sum=reduced.sum;\n    let norm=reduced.norm;\n";

const HLF_HOST_WEIGHTS: &str = "weights[i]=fma(-distance,vec3f(coverage),vec3f(coverage));";
const HLF_SSE41_WEIGHTS: &str = "weights[i]=fma(vec3f(1.)-distance,vec3f(coverage),vec3f(0.));";
const HLF_HOST_RECONSTRUCT: &str = "    let gain=1.+(2.*a.y-1.);let recon=clamp(low+2.*(high-128.)*gain,vec3f(0.),vec3f(255.));\n    let blended=mix(source,recon,a.x);let coverage=f32(max(m.x,m.y))*(1./255.);\n    textureStore(byte_out,xy,vec4u(byte(mix(source,blended,coverage)),0u));";
const HLF_SSE41_RECONSTRUCT: &str = "    let gain=1.+(2.*a.y-1.);let recon=clamp(fma(vec3f(1.),fma(2.*(high-128.),vec3f(gain),vec3f(0.)),low),vec3f(0.),vec3f(255.));\n    let blended=fma(recon-source,vec3f(a.x),vec3f(0.));let coverage=f32(max(m.x,m.y))*(1./255.);\n    textureStore(byte_out,xy,vec4u(byte(fma(vec3f(1.),fma(blended,vec3f(coverage),vec3f(0.)),source)),0u));";

/// Complete native HLF source; Host keeps the immutable original byte for byte.
pub fn hlf_shader_from_components(base: &str, sse41: &str, arithmetic: NativeArithmetic) -> Result<String> {
    if arithmetic == NativeArithmetic::HostFma {
        return Ok(base.to_owned());
    }
    let mut source = base.to_owned();
    replace(&mut source, HLF_HOST_REDUCTION, HLF_SSE41_REDUCTION)?;
    replace(&mut source, HLF_HOST_RECONSTRUCT, HLF_SSE41_RECONSTRUCT)?;
    replace(&mut source, HLF_HOST_WEIGHTS, HLF_SSE41_WEIGHTS)?;
    Ok(format!("{sse41}\n{source}"))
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
    fn hlf_profile_keeps_legacy_and_all_other_math() {
        let base = include_str!("../../shaders/s3_hlfreq.wgsl");
        let boundary = include_str!("../../shaders/s3_hlfreq_sse41.wgsl");
        assert_eq!(hlf_shader_from_components(base, boundary, NativeArithmetic::HostFma).unwrap(), base);
        let canonical = hlf_shader_source(NativeArithmetic::CanonicalSse41).unwrap();
        let (prefix, suffix) = base.split_once(HLF_HOST_REDUCTION).unwrap();
        assert_eq!(prefix.matches(HLF_HOST_WEIGHTS).count(), 1);
        let prefix = prefix.replace(HLF_HOST_WEIGHTS, HLF_SSE41_WEIGHTS);
        let (middle, suffix) = suffix.split_once(HLF_HOST_RECONSTRUCT).unwrap();
        assert_eq!(canonical, format!("{boundary}\n{prefix}{HLF_SSE41_REDUCTION}{middle}{HLF_SSE41_RECONSTRUCT}{suffix}"));
        assert_eq!(canonical.strip_prefix(&format!("{boundary}\n")).unwrap()
            .replace(HLF_SSE41_REDUCTION, HLF_HOST_REDUCTION)
            .replace(HLF_SSE41_WEIGHTS, HLF_HOST_WEIGHTS)
            .replace(HLF_SSE41_RECONSTRUCT, HLF_HOST_RECONSTRUCT), base);
        let module = naga::front::wgsl::parse_str(boundary).unwrap();
        for (_, function) in module.functions.iter() {
            assert!(function.expressions.iter().all(|(_, expression)|
                !matches!(expression, naga::Expression::Access { .. })));
        }
        assert!(hlf_shader_from_components("", boundary, NativeArithmetic::CanonicalSse41).is_err());
        assert!(hlf_shader_from_components(&base.replace(HLF_HOST_RECONSTRUCT, ""), boundary, NativeArithmetic::CanonicalSse41).is_err());
        assert!(hlf_shader_from_components(&format!("{base}{HLF_HOST_RECONSTRUCT}"), boundary, NativeArithmetic::CanonicalSse41).is_err());
        assert!(hlf_shader_from_components(&base.replace(HLF_HOST_WEIGHTS, ""), boundary, NativeArithmetic::CanonicalSse41).is_err());
        assert!(hlf_shader_from_components(&format!("{base}{HLF_HOST_WEIGHTS}"), boundary, NativeArithmetic::CanonicalSse41).is_err());
    }
    #[test]
    fn unification_profile_changes_only_whitelisted_pow_nodes() {
        let base = include_str!("../../shaders/s3_unification.wgsl");
        assert_eq!(UNIFICATION_NATIVE_POW.matches("fma(").count(), 17);
        assert_eq!(unification_shader_from_components(base, NativeArithmetic::HostFma).unwrap(), base);
        let canonical = unification_shader_from_components(base, NativeArithmetic::CanonicalSse41).unwrap();
        let (prefix, suffix) = base.split_once(UNIFICATION_NATIVE_POW).unwrap();
        let fragment = UNIFICATION_NATIVE_POW.replace("fma(", "native_pow_step_rounded(");
        assert_eq!(canonical, format!("{prefix}{UNIFICATION_POW_STEP}{fragment}{suffix}"));
        assert_eq!(canonical.replace(&format!("{UNIFICATION_POW_STEP}{fragment}"), UNIFICATION_NATIVE_POW), base);
        for drift in [base.replace(UNIFICATION_NATIVE_POW, ""),
            format!("{base}{UNIFICATION_NATIVE_POW}"),
            base.replace("var even=fma(", "var even = fma("),
            format!("{base}fn native_pow(v:f32)->f32 {{return v;}}"),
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
        let canonical = surface_shader_from_components(surface, NativeArithmetic::CanonicalSse41).unwrap();
        let mut restored = canonical;
        for (original, canonical) in SURFACE_SSE41_ROUNDING {
            assert_eq!(surface.matches(original).count(), 1);
            assert_eq!(restored.matches(canonical).count(), 1);
            restored = restored.replace(canonical, original);
            assert!(surface_shader_from_components(&surface.replace(original, ""), NativeArithmetic::CanonicalSse41).is_err());
            assert!(surface_shader_from_components(&format!("{surface}{original}"), NativeArithmetic::CanonicalSse41).is_err());
        }
        assert_eq!(restored, surface);
        assert_eq!(correction_shader_from_components(correction, NativeArithmetic::CanonicalSse41).unwrap(), correction);
        let host = surface_shader_from_components(surface, NativeArithmetic::HostFma).unwrap();
        assert_eq!(host, surface.replace(
            "return quant(fma(vec3f(1.),fma(cons,vec3f(0.30),vec3f(0.)),fma(applied_byte,vec3f(0x1.67ce36p-9f),vec3f(0.))));",
            "return quant(fma(cons,vec3f(0.30),fma(applied_byte,vec3f(0x1.67ce36p-9f),vec3f(0.))));"));
        let host = correction_shader_from_components(correction, NativeArithmetic::HostFma).unwrap();
        assert_eq!(host, correction.replace(
            "let range=s3_source_add(s3_source_mul(hi,1./1020.),-min(s3_source_mul(lo,1./1020.),1.));",
            "let range=fma(hi,1./1020.,-min(fma(lo,1./1020.,0.),1.));").replace(
            "let left=fma(a,vec3f(1.-t),vec3f(0.));let right=fma(b,vec3f(t),vec3f(0.));\n    return fma(vec3f(1.),left,right);",
            "return weighted(a,b,t);"));
        assert!(surface_shader_from_components("", NativeArithmetic::HostFma).is_err());
        assert!(surface_shader_from_components("", NativeArithmetic::CanonicalSse41).is_err());
        assert!(correction_shader_from_components("", NativeArithmetic::HostFma).is_err());
    }
}
