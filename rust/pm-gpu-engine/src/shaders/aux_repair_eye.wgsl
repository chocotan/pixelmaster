// Native graph/remove.h::pupil/eye. Failed detection publishes no new coverage.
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
    // Halide distributes constant edges before clamping. Preserve its endpoint
    // rounding: tiny positive coverage is observable after binary alpha packing.
    let inv=1.0/max(hi-lo,0.000001);
    let scaled=clamp(x*inv,lo*inv,hi*inv);
    let t=scaled-lo*inv;
    return t*t*((3.0+2.0*lo*inv)-2.0*scaled);
}
fn luminance(v:vec3<f32>)->f32 {return dot(v,vec3<f32>(0.2126,0.7152,0.0722));}
@compute @workgroup_size(8,8)
fn detect(@builtin(global_invocation_id) id:vec3<u32>) {
    if any(id!=vec3<u32>(0u)) {return;}
    let start=p.extent.x*p.extent.y;
    var lum_sum=0.0;var count=0.0;var ymax=0.0;
    for(var i=0u;i<1600u;i++) {
        let pixel=pixels[start+i].base;
        if pixel.a>0.0 {let lum=luminance(pixel.rgb);lum_sum+=lum;count+=1.0;ymax=max(ymax,lum);}
    }
    ymax=max(ymax,0.000001);let mean=lum_sum/max(count,1.0);
    var total=0.0;var center=vec2<f32>(0.0);
    for(var i=0u;i<1600u;i++) {
        let pixel=pixels[start+i].base;var weight=0.0;
        if pixel.a>0.0 {
            if p.flags.x!=0u {
                if ymax>=mean*1.5 {weight=ramp(0.5,0.8,luminance(pixel.rgb)/ymax);}
            } else if pixel.r>0.001 {
                weight=ramp(0.22,0.42,(pixel.r-max(pixel.g,pixel.b))/(pixel.r+pixel.g+pixel.b+0.000001));
            }
        }
        total+=weight;center+=pixels[start+i].sampled.xy*weight;
    }
    var detected=vec4<f32>(points[0],min(p.offset_eye.z,p.offset_eye.w)*0.5,0.0);
    if total>=3.0 {detected=vec4<f32>(center/max(total,0.000001),sqrt(total/max(count,1.0)*p.offset_eye.z*p.offset_eye.w),1.0);}
    a[0]=detected;
}
fn pack(rgb:vec3<f32>,coverage:f32)->u32 {
    let v=clamp(rgb,vec3<f32>(0.0),vec3<f32>(1.0));
    let s=select(1.055*pow(v,vec3<f32>(1.0/2.4))-0.055,v*12.92,v<=vec3<f32>(0.0031308));
    let q=vec3<u32>(floor(s*255.0+0.5));
    return q.x|(q.y<<8u)|(q.z<<16u)|select(0u,0xff000000u,coverage>0.0);
}
@compute @workgroup_size(8,8)
fn eye_patch(@builtin(global_invocation_id) id:vec3<u32>) {
    if any(id.xy>=p.extent.xy) {return;}
    let index=id.y*p.extent.x+id.x;let old=pixels[index].base;let detected=a[0];
    if detected.w==0.0 {output[index]=pack(old.rgb,old.a);return;}
    let pet=p.flags.x!=0u;
    let r=max(detected.z*(0.5+clamp(p.eye.x,0.0,1.0)),0.5);
    let pos=vec2<f32>(id.xy+p.roi.xy)+0.5;
    let distance=length(pos-detected.xy)/r;
    let m=select(1.0-ramp(1.0,1.35,distance),1.0-ramp(0.95,1.2,distance),pet);
    let weight=m*select(ramp(0.25,0.5,(old.r-max(old.g,old.b))/max(old.r,0.000001)),1.0,pet);
    let neutral=select(0.5*(old.g+old.b)*(1.0-0.9*p.eye.y),min(luminance(old.rgb),0.04)*(1.0-0.85*p.eye.y),pet);
    let ld=length(pos-detected.xy-p.eye.zw*r)/max(r*0.22,0.5);
    let lm=select(0.0,1.0-ramp(0.5,1.0,ld),pet && p.flags.y!=0u);
    let coverage=max(weight,lm);
    var result=old.rgb;
    if coverage>0.0 {result=mix(mix(old.rgb,vec3<f32>(neutral),weight),vec3<f32>(0.9),lm);}
    result=mix(old.rgb,result,p.brush.z);
    output[index]=pack(result,max(old.a,coverage*p.brush.z));
}
