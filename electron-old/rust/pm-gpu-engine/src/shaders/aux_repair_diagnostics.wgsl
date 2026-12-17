// Native graph/remove.h::dust/visualize, separable Gaussian stages without approximation.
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
fn index(pos:vec2<i32>)->u32 {
    let s=clamp(pos,vec2<i32>(0),vec2<i32>(p.extent.xy)-1);
    return u32(s.y)*p.extent.x+u32(s.x);
}
fn scratch_index(pos:vec2<i32>)->u32 {
    let local=pos+vec2<i32>(i32(p.operation.z));
    return u32(local.y)*(p.extent.x+2u*p.operation.z)+u32(local.x);
}
fn lum(pos:vec2<i32>)->f32 {return dot(pixels[index(pos)].base.rgb,vec3<f32>(0.2126,0.7152,0.0722));}
fn sigma()->f32 {
    let edge=f32(max(p.extent.x,p.extent.y));
    return select(max(edge*0.012,2.0),max(edge*0.006,0.8),p.operation.w==5u);
}
fn weight(i:i32,s:f32)->f32 {return exp(-f32(i*i)/(2.0*s*s));}
@compute @workgroup_size(8,8)
fn horizontal(@builtin(global_invocation_id) id:vec3<u32>) {
    if any(id.xy>=p.extent.xy+2u*p.operation.z) {return;}
    let pos=vec2<i32>(id.xy)-i32(p.operation.z);let s=sigma();let support=i32(ceil(3.0*s));
    var sum=0.0;var norm=0.0;
    for(var i=-support;i<=support;i++) {let w=weight(i,s);sum+=lum(pos+vec2<i32>(i,0))*w;norm+=w;}
    a[scratch_index(pos)]=vec4<f32>(sum/norm,0.0,0.0,0.0);
}
@compute @workgroup_size(8,8)
fn around(@builtin(global_invocation_id) id:vec3<u32>) {
    if any(id.xy>=p.extent.xy+2u*p.operation.z) {return;}
    let pos=vec2<i32>(id.xy)-i32(p.operation.z);let s=sigma();let support=i32(ceil(3.0*s));
    var sum=0.0;var norm=0.0;
    for(var i=-support;i<=support;i++) {
        let w=weight(i,s);
        let row=clamp(pos.y+i,0,i32(p.extent.y)-1);
        sum+=a[scratch_index(vec2<i32>(pos.x,row))].x*w;norm+=w;
    }
    let blurred=sum/norm;let k=scratch_index(pos);
    b[k]=vec4<f32>(blurred,0.0,0.0,0.0);c[k]=vec4<f32>(abs(lum(pos)-blurred),0.0,0.0,0.0);
}
@compute @workgroup_size(8,8)
fn texture_horizontal(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=p.extent.x || id.y>=p.extent.y+2u*p.operation.z {return;}
    let pos=vec2<i32>(id.xy)-vec2<i32>(0,i32(p.operation.z));
    let s=max(0.02*f32(max(p.extent.x,p.extent.y)),3.0);
    let support=i32(ceil(3.0*s));var sum=0.0;var norm=0.0;
    for(var i=-support;i<=support;i++) {let w=weight(i,s);sum+=c[scratch_index(pos+vec2<i32>(i,0))].x*w;norm+=w;}
    a[id.y*p.extent.x+id.x]=vec4<f32>(sum/norm,0.0,0.0,0.0);
}
@compute @workgroup_size(8,8)
fn diagnostic(@builtin(global_invocation_id) id:vec3<u32>) {
    if any(id.xy>=p.extent.xy) {return;}
    let pos=vec2<i32>(id.xy);let k=index(pos);
    if p.operation.w==5u {
        let sensitivity=1.0-f32(p.flags.z)/100.0;let threshold=0.01+0.2*sensitivity*sensitivity;
        output[k]=select(0xff000000u,0xffffffffu,c[k].x>threshold);return;
    }
    let s=max(0.02*f32(max(p.extent.x,p.extent.y)),3.0);let support=i32(ceil(3.0*s));
    var sum=0.0;var norm=0.0;
    for(var i=-support;i<=support;i++) {let w=weight(i,s);sum+=a[u32(pos.y+i+i32(p.operation.z))*p.extent.x+id.x].x*w;norm+=w;}
    let texture=sum/norm;let dark=max(b[scratch_index(pos)].x-lum(pos),0.0);
    let min_dark=0.03-0.022*clamp(f32(p.flags.z)/100.0,0.0,1.0);
    let detected=dark>min_dark && dark>3.0*texture && lum(pos)>0.08;
    let strength=u32(floor(clamp(dark,0.0,1.0)*255.0+0.5));
    output[k]=0xff000000u|select(0u,255u,detected)|(strength<<8u);
}
