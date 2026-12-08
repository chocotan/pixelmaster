// Native graph/remove.h::spot + patch. Gaussian support is exact ceil(3*sigma).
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
fn ramp(lo:f32,hi:f32,x:f32)->f32 {
    let denominator=max(fma(-1.0,lo,hi),0.000001);
    let numerator=fma(-1.0,lo,x);
    let q=numerator/denominator;
    let t=clamp(q+fma(-q,denominator,numerator)/denominator,0.0,1.0);
    return fma(t,t,0.0)*fma(-2.0,t,3.0);
}
fn alpha(at:vec2<f32>)->f32 {
    var nearest=1e30;
    for(var k=0u;k<p.operation.y;k++) {nearest=min(nearest,length(at-points[k]));}
    let r=max(p.brush.x,1.0);
    if p.brush.y<=0.0 {return select(0.0,p.brush.z,nearest<r);}
    // Native rounds each inner-radius operation; contraction changes tiny feathers.
    let feather=fma(clamp(p.brush.y,0.0,1.0),0.8,0.0);
    let inner=fma(r,fma(-1.0,feather,1.0),0.0);
    return (1.0-ramp(inner,r,nearest))*p.brush.z;
}
fn weight(i:i32)->f32 {
    let sigma=max(p.brush.x*0.6,1.0);return exp(-f32(i*i)/(2.0*sigma*sigma));
}
fn pack(rgb:vec3<f32>,coverage:f32)->u32 {
    let v=clamp(rgb,vec3<f32>(0.0),vec3<f32>(1.0));
    let s=select(1.055*pow(v,vec3<f32>(1.0/2.4))-0.055,v*12.92,v<=vec3<f32>(0.0031308));
    let q=vec3<u32>(floor(s*255.0+0.5));
    return q.x|(q.y<<8u)|(q.z<<16u)|select(0u,0xff000000u,coverage>0.0);
}
@compute @workgroup_size(8,8)
fn difference(@builtin(global_invocation_id) id:vec3<u32>) {
    if any(id.xy>=vec2<u32>(p.gather.zw)) {return;}
    let index=id.y*u32(p.gather.z)+id.x;
    let at=vec2<f32>(clamp(vec2<i32>(id.xy)+p.gather.xy,vec2<i32>(0),vec2<i32>(p.extent.zw)-1))+0.5;
    let outside=select(0.0,1.0,alpha(at)<0.02);
    a[index]=vec4<f32>((pixels[index].base.rgb-pixels[index].sampled.rgb)*outside,outside);
}
@compute @workgroup_size(8,8)
fn horizontal(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=p.extent.x || id.y>=u32(p.gather.w) {return;}
    let support=i32(p.operation.z);var sum=vec4<f32>(0.0);
    for(var i=-support;i<=support;i++) {
        sum+=a[id.y*u32(p.gather.z)+id.x+u32(support+i)]*weight(i);
    }
    b[id.y*p.extent.x+id.x]=sum;
}
@compute @workgroup_size(8,8)
fn pack_patch(@builtin(global_invocation_id) id:vec3<u32>) {
    if any(id.xy>=p.extent.xy) {return;}
    let support=p.operation.z;
    let index=(id.y+support)*u32(p.gather.z)+id.x+support;
    let old=pixels[index].base;
    if p.operation.w==3u {output[id.y*p.extent.x+id.x]=pack(old.rgb,old.a);return;}
    let at=vec2<f32>(id.xy+p.roi.xy)+0.5;
    let coverage=alpha(at);var corrected=pixels[index].sampled.rgb;
    if p.operation.x!=2u {
        var sum=vec4<f32>(0.0);
        for(var i=-i32(support);i<=i32(support);i++) {
            sum+=b[(id.y+u32(i+i32(support)))*p.extent.x+id.x]*weight(i);
        }
        corrected+=sum.rgb/max(sum.a,0.0001);
    }
    var result=old.rgb;
    if coverage>0.0 {result=max(mix(old.rgb,corrected,coverage),vec3<f32>(0.0));}
    output[id.y*p.extent.x+id.x]=pack(result,max(old.a,coverage));
}
