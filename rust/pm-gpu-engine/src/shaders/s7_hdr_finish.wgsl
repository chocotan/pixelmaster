// Standalone native Float tail algebra; common S7 owns finite-clean sRGB decoding.
struct NativeHdrParams { mode: vec4<f32>, rendition_a: vec4<f32>, rendition_b: vec4<f32> }
fn native_finish(decoded: vec3<f32>, scale: f32, alpha: f32, h: NativeHdrParams) -> vec4<f32> {
    let native_hdr=h.mode.x>0.5 && h.mode.z>0.5;
    let peak=select(1.0,pow(2.0,clamp(h.mode.y,0.0,5.0)),native_hdr);
    let straight_alpha=select(0.0,clamp(alpha,0.0,1.0),abs(alpha)<=65504.0);
    return vec4(clamp(decoded*scale,vec3(0.0),vec3(peak)),straight_alpha);
}
