struct Params {
    input: array<vec4<f32>,3>, output: array<vec4<f32>,3>,
    hue: vec4<u32>, look: vec4<u32>, flags: vec4<u32>, scalars: vec4<f32>,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage,read> lut: array<f32>;
@group(0) @binding(2) var<storage,read_write> pixels: array<vec4<f32>>;
fn to_linear(value:f32)->f32 {
    let x=max(value,0.0);if x<=0.04045 {return divide(x,12.92);} return pow(divide(add(x,0.055),1.055),2.4);
}
fn to_srgb(value:f32)->f32 {
    let x=max(value,0.0);if x<=0.0031308 {return mul(12.92,x);} return add(mul(1.055,pow(x,1.0/2.4)),-0.055);
}
// Explicit fma(...,0) rounds each multiply; CPU apply.rs does not contract mul/add.
fn mul(a:f32,b:f32)->f32 {return fma(a,b,0.0);}
fn add(a:f32,b:f32)->f32 {return fma(1.0,a,b);}
fn divide(a:f32,b:f32)->f32 {let q=a/b;return add(q,fma(-q,b,a)/b);}
fn dot3(a:vec3<f32>,b:vec3<f32>)->f32 {return add(add(mul(a.x,b.x),mul(a.y,b.y)),mul(a.z,b.z));}
fn matrix(m:array<vec4<f32>,3>,v:vec3<f32>)->vec3<f32> {
    return vec3<f32>(dot3(m[0].xyz,v),dot3(m[1].xyz,v),dot3(m[2].xyz,v));
}
fn wrap(h:f32)->f32 {return h-floor(h/360.0)*360.0;}
fn entry(d:vec4<u32>,v:u32,h:u32,s:u32)->vec3<f32> {
    let i=d.w+((v*d.x+h)*d.y+s)*3u;return vec3<f32>(lut[i],lut[i+1u],lut[i+2u]);
}
fn interpolate(a:vec3<f32>,b:vec3<f32>,t:f32)->vec3<f32> {return fma(vec3<f32>(1.0),a,fma(b-a,vec3<f32>(t),vec3<f32>(0.0)));}
fn plane(d:vec4<u32>,v:u32,h:vec2<u32>,s:vec2<u32>,th:f32,ts:f32)->vec3<f32> {
    let lo=interpolate(entry(d,v,h.x,s.x),entry(d,v,h.x,s.y),ts);
    let hi=interpolate(entry(d,v,h.y,s.x),entry(d,v,h.y,s.y),ts);
    return interpolate(lo,hi,th);
}
fn axis(x:f32,n:u32)->vec3<f32> {
    if n<=1u {return vec3<f32>(0.0);}
    let f=clamp(x,0.0,1.0)*f32(n-1u);let lo=min(u32(f),n-2u);
    return vec3<f32>(f32(lo),f32(lo+1u),clamp(f-f32(lo),0.0,1.0));
}
fn lookup(d:vec4<u32>,h:f32,s:f32,v:f32)->vec3<f32> {
    let hf=clamp(mul(divide(wrap(h),360.0),f32(d.x)),0.0,f32(d.x));let h0=min(u32(hf),d.x-1u);
    let hs=vec2<u32>(h0,(h0+1u)%d.x);let th=clamp(hf-f32(h0),0.0,1.0);
    let sa=axis(s,d.y);let va=axis(v,d.z);let ss=vec2<u32>(sa.xy);let vv=vec2<u32>(va.xy);
    let lo=plane(d,vv.x,hs,ss,th,sa.z);
    if vv.x==vv.y {return lo;}
    return interpolate(lo,plane(d,vv.y,hs,ss,th,sa.z),va.z);
}
fn limited(x:f32,scale:f32)->f32 {
    if x<=1.0 {return min(x*scale,1.0);}return x*min(scale,1.0);
}
fn hsv_rgb(hue:f32,s:f32,v:f32)->vec3<f32> {
    let hp=divide(wrap(hue),60.0);let sector=clamp(i32(floor(hp)),0,5);let f=hp-f32(sector);
    let a=mul(v,1.0-s);let b=mul(v,add(1.0,-mul(s,f)));let c=mul(v,add(1.0,-mul(s,1.0-f)));
    switch sector {
        case 0: {return vec3<f32>(v,c,a);} case 1: {return vec3<f32>(b,v,a);}
        case 2: {return vec3<f32>(a,v,c);} case 3: {return vec3<f32>(a,b,v);}
        case 4: {return vec3<f32>(c,a,v);} default: {return vec3<f32>(v,a,b);}
    }
}
fn hsv_apply(rgb:vec3<f32>,d:vec4<u32>,encoding:u32)->vec3<f32> {
    let hi=max(max(rgb.x,rgb.y),rgb.z);if hi<=0.0 {return rgb;}
    let lo=min(min(rgb.x,rgb.y),rgb.z);let delta=hi-lo;var hue=0.0;
    if delta>0.0 {
        if hi==rgb.x {var r=divide(rgb.y-rgb.z,delta);if r<0.0 {r=add(r,6.0);}hue=mul(r,60.0);}
        else if hi==rgb.y {hue=mul(add(divide(rgb.z-rgb.x,delta),2.0),60.0);}
        else {hue=mul(add(divide(rgb.x-rgb.y,delta),4.0),60.0);}
    }
    let sat=divide(delta,hi);var vi=hi;if encoding==2u {vi=to_srgb(min(hi,1.0));}
    let e=lookup(d,hue,sat,vi);let s2=clamp(limited(sat,e.y),0.0,1.0);var v2=limited(hi,e.z);
    if encoding==2u {
        if hi<=1.0 {if abs(e.z-1.0)<1.0e-6 {v2=hi;}else {v2=to_linear(min(vi*e.z,1.0));}}
        else {v2=hi*min(to_linear(min(e.z,1.0)),1.0);}
    }
    return hsv_rgb(add(hue,e.x),s2,v2);
}
fn curve_sample(x:f32)->f32 {
    let off=p.flags.z-1u;if x<=0.0 {return lut[off];}
    if x>=1.0 {return lut[off+4095u]+(x-1.0);}
    let f=x*4095.0;let i=min(u32(f),4094u);let t=f-f32(i);
    return add(lut[off+i],mul(lut[off+i+1u]-lut[off+i],t));
}
fn curve_apply(rgb:vec3<f32>)->vec3<f32> {
    var order=vec3<u32>(0u,1u,2u);var tmp=0u;
    if rgb[order.x]>rgb[order.y] {tmp=order.x;order.x=order.y;order.y=tmp;}
    if rgb[order.y]>rgb[order.z] {tmp=order.y;order.y=order.z;order.z=tmp;}
    if rgb[order.x]>rgb[order.y] {tmp=order.x;order.x=order.y;order.y=tmp;}
    let lo=rgb[order.x];let mid=rgb[order.y];let hi=rgb[order.z];
    let lo2=curve_sample(lo);let hi2=curve_sample(hi);var mid2=lo2;
    if hi>lo+1.0e-7 {mid2=add(lo2,mul(hi2-lo2,divide(mid-lo,hi-lo)));}
    var out=vec3<f32>(0.0);out[order.x]=lo2;out[order.y]=mid2;out[order.z]=hi2;return out;
}
fn dcp_apply(pixel:vec4<f32>)->vec4<f32> {
    // CPU's early strength exit preserves the source exactly, including negative RGB.
    if p.scalars.y<=1.0e-5 {return pixel;}
    var orig=pixel.rgb;if p.flags.w==0u {orig=vec3<f32>(to_linear(orig.x),to_linear(orig.y),to_linear(orig.z));}
    var pp=matrix(p.input,orig);
    if p.flags.x!=0u {pp=hsv_apply(pp,p.hue,p.flags.x);}
    if abs(p.scalars.x-1.0)>1.0e-6 {pp*=p.scalars.x;}
    if p.flags.y!=0u {pp=hsv_apply(pp,p.look,p.flags.y);}
    if p.flags.z!=0u {pp=curve_apply(pp);}
    let transformed=matrix(p.output,pp);var out=max(fma(vec3<f32>(1.0),orig,fma(transformed-orig,vec3<f32>(p.scalars.y),vec3<f32>(0.0))),vec3<f32>(0.0));
    if p.flags.w==0u {out=clamp(vec3<f32>(to_srgb(out.x),to_srgb(out.y),to_srgb(out.z)),vec3<f32>(0.0),vec3<f32>(1.0));}
    return vec4<f32>(out,pixel.a);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=u32(p.scalars.z) {return;}pixels[id.x]=dcp_apply(pixels[id.x]);
}
