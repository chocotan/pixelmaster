// Native graph/remove.h::source_scores, all 48 deterministic candidates.
struct Params {
    extent: vec4<u32>, roi: vec4<u32>, gather: vec4<i32>, operation: vec4<u32>,
    brush: vec4<f32>, offset_eye: vec4<f32>, eye: vec4<f32>, flags: vec4<u32>,
}
struct Pixel { base: vec4<f32>, sampled: vec4<f32> }
@group(0) @binding(0) var<storage,read> pixels: array<Pixel>;
@group(0) @binding(1) var<storage,read> points: array<vec2<f32>>;
@group(0) @binding(2) var<storage,read_write> a: array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> b: array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> c: array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> output: array<u32>;
@group(0) @binding(6) var<uniform> p: Params;
fn at(pos:vec2<i32>)->vec3<f32> {
    let local=clamp(pos-p.gather.xy,vec2<i32>(0),p.gather.zw-1);
    return pixels[u32(local.y*p.gather.z+local.x)].base.rgb;
}
fn sample(pos:vec2<f32>)->vec3<f32> {
    let s=clamp(pos-0.5,vec2<f32>(0.0),vec2<f32>(p.extent.zw)-1.0);
    let i=vec2<i32>(floor(s));let f=s-vec2<f32>(i);
    return mix(mix(at(i),at(i+vec2<i32>(1,0)),f.x),mix(at(i+vec2<i32>(0,1)),at(i+vec2<i32>(1,1)),f.x),f.y);
}
@compute @workgroup_size(8,8)
fn scores(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=48u || id.y!=0u {return;}
    let k=id.x;let r=max(p.brush.x,1.0);let center=points[0];
    let distance=select(select(4.2,3.2,k/16u==1u),2.4,k/16u==0u)*r;
    let angle=f32(k%16u)*(6.283185307179586/16.0);
    let offset=vec2<f32>(cos(angle),sin(angle))*distance;
    let lo=vec2<f32>(0.5);let hi=vec2<f32>(p.extent.zw);
    if any(center-r*1.6<lo) || any(center+r*1.6>=hi)
        || any(center+offset-r*1.6<lo) || any(center+offset+r*1.6>=hi) {
        output[k]=bitcast<u32>(1e30);return;
    }
    var mean=0.0;var error=0.0;
    for(var ring=0u;ring<3u;ring++) {
        let rr=select(select(1.6,1.325,ring==1u),1.05,ring==0u)*r;
        for(var j=0u;j<24u;j++) {
            let theta=f32(j)*(6.283185307179586/24.0);let unit=vec2<f32>(cos(theta),sin(theta));
            let aa=sqrt(max(sample(center+unit*rr),vec3<f32>(0.0)));
            let bb=sqrt(max(sample(center+offset+unit*rr),vec3<f32>(0.0)));
            let d=aa-bb;error+=dot(d,d);mean+=aa.g;
        }
    }
    mean/=72.0;var texture_error=0.0;
    for(var ring=0u;ring<3u;ring++) {
        let inner=select(select(0.9,0.55,ring==1u),0.2,ring==0u)*r;
        for(var j=0u;j<24u;j++) {
            let theta=f32(j)*(6.283185307179586/24.0);
            let si=sqrt(max(sample(center+offset+vec2<f32>(cos(theta),sin(theta))*inner).g,0.0));
            texture_error+=(si-mean)*(si-mean);
        }
    }
    output[k]=bitcast<u32>(error+texture_error*0.5);
}
