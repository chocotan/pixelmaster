// Native S5 headroom algebra. Standalone-valid; the factory binds images and uniforms.
// LightCraft b70ae174 ToneMap::hdr/display_hdr (MIT), ArtCraft Team et al., 2026.
struct NativeHdrParams { mode: vec4<f32>, rendition_a: vec4<f32>, rendition_b: vec4<f32> }
fn native_wb_dot(v: vec3<f32>, w: vec3<f32>) -> f32 {
    // Canonicalize signed zero before adding. This also preserves the
    // individually rounded products for cancellation-sensitive inputs.
    let product = v * w;
    let products = select(product, vec3(0.0), product == vec3(0.0));
    return (products.x + products.y) + products.z;
}
fn native_from_cat(cone: vec3<f32>) -> vec3<f32> {
    // Original Float AOT folds inverse CAT × RGB coefficients before its nine-term reduction.
    let r0=native_wb_dot(cone,vec3(6.0339460372924805,-3.2769241333007812,0.4834330081939697));
    let r1=native_wb_dot(cone,vec3(-0.59568190574646,-0.9552506804466248,0.013794280588626862));
    let r2=native_wb_dot(cone,vec3(0.007897485978901386,0.017011336982250214,-0.5234402418136597));
    let r=fma(1.0,fma(1.0,r0,r1),r2);
    let g0=native_wb_dot(cone,vec3(-1.8048391342163086,0.9801746606826782,-0.1446017026901245));
    let g1=native_wb_dot(cone,vec3(0.7270039319992065,1.1658419370651245,-0.016835320740938187));
    let g2=native_wb_dot(cone,vec3(-0.0006583094364032149,-0.001418011263012886,0.04363232105970383));
    let g=fma(1.0,fma(1.0,g0,g1),g2);
    let b0=native_wb_dot(cone,vec3(0.1036117896437645,-0.05626963824033737,0.008301260881125927));
    let b1=native_wb_dot(cone,vec3(-0.07906544208526611,-0.1267913579940796,0.0018309283768758178));
    let b2=native_wb_dot(cone,vec3(-0.016748033463954926,-0.03607558831572533,1.1100488901138306));
    let b=fma(1.0,fma(1.0,b0,b1),b2);
    return vec3(r,g,b);
}
fn hdr_enabled(h: NativeHdrParams) -> bool { return h.mode.x>0.5 && h.mode.z>0.5; }
fn hdr_display(detailed: vec3<f32>, display: vec3<f32>, raw: bool, whites: f32, h: NativeHdrParams) -> vec4<f32> {
    let peak=select(1.0,h.mode.w,hdr_enabled(h));
    var scale=1.0; var normalized=display;
    if hdr_enabled(h) && peak>1.0 {
        let luma=detailed.r*0.2126+detailed.g*0.7152+detailed.b*0.0722;
        let scene_ev=log(max(luma,1e-6)/0.18)/0.69314718056;
        let white_ev=2.9-1.6*clamp(whites/100.0,-1.0,1.0);
        let t=clamp((scene_ev-1.5)/(max(white_ev+h.mode.y+1.0,2.0)-1.5),0.0,1.0);
        let lifted=clamp(luma,0.0,1.0)+(peak-1.0)*(t*t*(3.0-2.0*t));
        let shoulder=1.0+(peak-1.0)*(1.0-exp(-max(luma-1.0,0.0)/max(peak-1.0,1e-6)));
        let hdr_luma=select(select(shoulder,luma,luma<=1.0),lifted,raw);
        let hdr_linear=max(detailed,vec3(0.0))*select(0.0,hdr_luma/max(luma,1e-6),luma>1e-6);
        scale=max(1.0,max(hdr_linear.r,max(hdr_linear.g,hdr_linear.b)));
        normalized=hdr_linear/scale;
    }
    return vec4(normalized,scale);
}
