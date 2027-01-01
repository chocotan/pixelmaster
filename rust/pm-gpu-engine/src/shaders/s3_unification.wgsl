// Skin references, robust-median transfer and a combined highlight and tone correction.
struct U {size:vec4u, controls:vec4f, deltas:array<vec4f,51>, bank:vec4u}
@group(0) @binding(0) var current_rgb:texture_2d<u32>;
@group(0) @binding(1) var masks:texture_2d<u32>;
@group(0) @binding(2) var fine:texture_2d<u32>;
@group(0) @binding(3) var coarse:texture_2d<u32>;
@group(0) @binding(4) var regional:texture_2d<u32>;
@group(0) @binding(5) var wide:texture_2d<u32>;
@group(0) @binding(6) var dominant:texture_2d<f32>;
@group(0) @binding(7) var source_fields:texture_2d<f32>;
@group(0) @binding(8) var<storage,read> semantic_bank:array<u32>;
@group(0) @binding(9) var<uniform> p:U;
@group(0) @binding(10) var byte_out:texture_storage_2d<rgba8uint,write>;
// The byte pass samples the face plane here. The independent finish pass
// uses the same binding for its linear source.
@group(0) @binding(11) var source_or_face_guard:texture_2d<f32>;
@group(0) @binding(12) var linear_out:texture_storage_2d<rgba32float,write>;
@group(0) @binding(13) var rows:texture_2d<f32>;
@group(0) @binding(14) var rows_out:texture_storage_2d<rgba32float,write>;
@group(0) @binding(15) var dominant_out:texture_storage_2d<rgba32float,write>;
fn edge(q:vec2i)->vec2i {return clamp(q,vec2i(0),vec2i(p.size.xy)-1);}
fn divide(n:f32,d:f32)->f32 {let q=n/d;return q+fma(-q,d,n)/d;}
fn divide3(n:vec3f,d:f32)->vec3f {let q=n/d;return q+fma(-q,vec3f(d),n)/d;}
fn luma(v:vec3f)->f32 {return 0.299*v.r+0.587*v.g+0.114*v.b;}
fn weighted(a:vec3f,b:vec3f,t:f32)->vec3f {return fma(b,vec3f(t),a*(1.-t));}
fn scalar_mix(a:f32,b:f32,t:f32)->f32 {return fma(b,t,a*(1.-t));}
// Keep the positive-f32 log and exp coefficients and the exact FMA evaluation order.
fn positive_pow_approx(v:f32,power:f32)->f32 {
    let bits=bitcast<i32>(select(v,1.,v==0.));let mantissa=bits&0x007fffff;let bias=127-(mantissa>>22u);
    let exponent=(bits>>23u)-bias;let r=bitcast<f32>(mantissa|(bias<<23u))-1.;let r2=r*r;
    var even=fma(0.05111976432738144643,r2,0.14971993724699017569);
    var odd=fma(-0.11793923497136414580,r2,-0.16862004708254804686);
    even=fma(even,r2,0.19980668101718729313);odd=fma(odd,r2,-0.24991211576292837737);
    even=fma(even,r2,0.33333435275479328386);odd=fma(odd,r2,-0.50000106292873236491);
    even=fma(even,r2,1.);odd=odd*r2;
    let logarithm=fma(even,r,fma(f32(exponent),0.6931471805599453,odd));
    let full=logarithm*power;let k=floor(logarithm*(power*1.4426950408889634));
    let x=fma(-k,0.6931471805599453,full);let x2=x*x;
    even=fma(0.00031965933071842413,x2,0.00848988645943932717);
    odd=fma(0.00119156835564003744,x2,0.04160188091348320655);
    even=fma(even,x2,0.16667983794100929562);odd=fma(odd,x2,0.49999899033463041098);
    even=fma(even,x2,1.);odd=fma(odd,x2,1.);
    let scale=bitcast<f32>((i32(k)+127)<<23u);return select(fma(even,x,odd)*scale,0.,v==0.);
}
fn decode_channel(v:f32)->f32 {return select(positive_pow_approx(fma(v,1.f/1.055f,0.055f/1.055f),2.4),v*(1.f/12.92f),v<=0.04045);}
fn decode(v0:vec3f)->vec3f {let v=clamp(v0,vec3f(0.),vec3f(1.));return vec3f(decode_channel(v.r),decode_channel(v.g),decode_channel(v.b));}
fn encode_channel(v:f32)->f32 {return select(fma(1.055,positive_pow_approx(v,1.f/2.4f),-0.055),v*12.92,v<=0.0031308);}
fn encode(v0:vec3f)->vec3f {let v=max(v0,vec3f(0.));return vec3f(encode_channel(v.r),encode_channel(v.g),encode_channel(v.b));}
fn f_lab(t:f32)->f32 {let tp=max(t,0.);return select(fma(7.787,tp,16.f/116.f),positive_pow_approx(max(tp,1e-6),1.f/3.f),tp>0.008856);}
fn lab(srgb:vec3f)->vec3f {
    let v=decode(srgb);
    let fx=f_lab((0.412453*v.r+0.357580*v.g+0.180423*v.b)*(1./0.950456));
    let fy=f_lab(0.212671*v.r+0.715160*v.g+0.072169*v.b);
    let fz=f_lab((0.019334*v.r+0.119193*v.g+0.950227*v.b)*(1./1.088754));
    return vec3f(116.*fy-16.,500.*(fx-fy),200.*(fy-fz));
}
fn finv(u:f32)->f32 {return select((u-(16./116.))*(1./7.787),u*u*u,u>0.206893);}
fn from_lab(v:vec3f)->vec3f {
    let fy=(v.x+16.)*(1./116.);let fx=fy+v.y*(1./500.);let fz=fy-v.z*(1./200.);
    let x=finv(fx)*0.950456;let y=finv(fy);let z=finv(fz)*1.088754;
    let linear=vec3f(3.240479*x-1.537150*y-0.498535*z,-0.969256*x+1.875992*y+0.041556*z,0.055648*x-0.204043*y+1.057311*z);
    return encode(clamp(linear,vec3f(0.),vec3f(1.)));
}
fn dominant_sample(gx:u32,gy:u32,bank:u32)->vec4f {
    let sx=i32(floor(divide(f32(gx)+0.5,12.)*f32(p.size.x)));
    let sy=i32(floor(fma(f32(gy),1.f/12.f,0.5f/12.f)*f32(p.size.y)));let q=edge(vec2i(sx,sy));
    let rgb=vec3f(textureLoad(regional,q,0).rgb);
    let light=fma(rgb.b,0.114f*(1.f/255.f),fma(rgb.g,0.587f*(1.f/255.f),fma(rgb.r,0.299f*(1.f/255.f),-0.54)));
    let lum_w=1.-min(abs(light)*2.1,0.92);
    let rp=fma(max((rgb.r-rgb.g)*(1./255.),0.14),8.,-1.12);
    let w=divide(f32(textureLoad(masks,q,0)[bank])*lum_w,fma(rp,rp,1.));return vec4f(rgb,w);
}
fn dominant_product(a:vec4f)->vec4f {return vec4f(fma(a.rgb,vec3f(a.a),vec3f(0.)),a.a);}
fn dominant_pair(a:vec4f,b:vec4f)->vec4f {return vec4f(fma(a.rgb,vec3f(a.a),b.rgb*b.a),a.a+b.a);}
@compute @workgroup_size(1,1)
fn dominant_rows(@builtin(global_invocation_id) id:vec3u) {
    if id.x>=2u||id.y>=12u {return;}
    // Native gathered lanes 10,11,9..4 merge lanes 3,2,0,1 before reduction.
    let a=dominant_pair(dominant_sample(3u,id.y,id.x),dominant_sample(10u,id.y,id.x))+dominant_product(dominant_sample(7u,id.y,id.x));
    let b=dominant_pair(dominant_sample(2u,id.y,id.x),dominant_sample(11u,id.y,id.x))+dominant_product(dominant_sample(6u,id.y,id.x));
    let c=dominant_pair(dominant_sample(0u,id.y,id.x),dominant_sample(9u,id.y,id.x))+dominant_product(dominant_sample(5u,id.y,id.x));
    let d=dominant_pair(dominant_sample(1u,id.y,id.x),dominant_sample(8u,id.y,id.x))+dominant_product(dominant_sample(4u,id.y,id.x));
    let sum=(a+c)+(b+d);textureStore(rows_out,vec2i(id.xy),sum*vec4f(vec3f((1.f/255.f)*(1.f/255.f)),1.f/255.f));
}
@compute @workgroup_size(1,1)
fn dominant_finish(@builtin(global_invocation_id) id:vec3u) {
    if id.x>=2u {return;}let x=i32(id.x);
    var sum=textureLoad(rows,vec2i(x,10),0)+textureLoad(rows,vec2i(x,11),0);
    for(var gy=9;gy>=2;gy--) {sum+=textureLoad(rows,vec2i(x,gy),0);}
    sum+=textureLoad(rows,vec2i(x,0),0);sum+=textureLoad(rows,vec2i(x,1),0);
    textureStore(dominant_out,vec2i(x,0),vec4f(divide3(sum.rgb,max(sum.a,1e-4)),clamp(sum.a,0.,2.)*0.5));
}
fn bank_byte(q0:vec2i,channel:u32)->f32 {
    let q=vec2u(clamp(q0,vec2i(0),vec2i(p.bank.xy)-1));
    var index=(q.y*p.bank.x+q.x)*68u+channel;
    if p.bank.w>4u {
        // ROI1: four header words, then [x0,y0,x1,y1,byte_offset] per owner.
        let d=4u+5u*(channel/17u);
        let lo=vec2u(semantic_bank[d],semantic_bank[d+1u]);
        let hi=vec2u(semantic_bank[d+2u],semantic_bank[d+3u]);
        if any(q<lo) || any(q>=hi) {return 0.;}
        let local=q-lo;
        index=semantic_bank[d+4u]+(local.y*(hi.x-lo.x)+local.x)*17u+channel%17u;
    }
    return f32((semantic_bank[index/4u]>>((index%4u)*8u))&255u);
}
fn semantic(xy:vec2i,channel:u32)->f32 {
    let pos=textureLoad(source_fields,xy,0).rg*vec2f(p.bank.xy)-0.5;let q=vec2i(floor(pos));let t=fract(pos);
    let top=scalar_mix(bank_byte(q,channel),bank_byte(q+vec2i(1,0),channel),t.x);
    let bottom=scalar_mix(bank_byte(q+vec2i(0,1),channel),bank_byte(q+vec2i(1),channel),t.x);
    return clamp(scalar_mix(top,bottom,t.y)*(1./255.),0.,1.);
}
fn body_delta(xy:vec2i)->vec3f {
    var sum=vec3f(0.);var norm=0.;
    for(var person=0u;person<max(4u,p.bank.w);person++) {
        let w=max(semantic(xy,person*17u+4u),semantic(xy,person*17u+13u))*p.deltas[person].w;
        norm=norm+w;sum=sum+w*p.deltas[person].xyz;
    }
    if norm>1e-4 {return sum*(1./max(norm,1e-4));}
    if p.deltas[50].w>0.5 {return p.deltas[50].xyz;}
    let face_dom=textureLoad(dominant,vec2i(0,0),0);let body_dom=textureLoad(dominant,vec2i(1,0),0);
    let delta=lab(face_dom.rgb)-lab(body_dom.rgb);let conf=face_dom.a*body_dom.a;
    return clamp(delta*vec3f(0.72,0.85,0.85),vec3f(-14.12,-18.,-22.),vec3f(14.12,18.,22.))*conf;
}
fn deoil(cur:vec3f,xy:vec2i,mask:f32)->vec3f {
    if p.controls.w<=0.||mask<=0. {return cur;}
    let cr=vec3f(textureLoad(coarse,xy,0).rgb)*(1./255.);let wd=vec3f(textureLoad(wide,xy,0).rgb)*(1./255.);
    let linear=decode(cur);let baseline=decode(weighted(cr,wd,0.72));
    let cy=0.2126*linear.r+0.7152*linear.g+0.0722*linear.b;let by=0.2126*baseline.r+0.7152*baseline.g+0.0722*baseline.b;
    let t=clamp((cy-0.55)/0.35,0.,1.);let oil=(max(cy-by,0.)*0.8+t*t*(3.-2.*t)*0.10)*p.controls.w;
    let matte=clamp(encode(max(linear-oil,vec3f(0.))),vec3f(0.),vec3f(1.));
    // face_highlight::apply_sampled is strict float and has NO byte store here.
    let b=clamp(cur+(matte-cur),vec3f(0.),vec3f(1.));
    return fma(cur,vec3f(1.-mask),vec3f(0.))+fma(b,vec3f(mask),vec3f(0.));
}
fn guarded_face(xy:vec2i,skin:f32)->f32 {
    if skin<=0. || p.controls.x<=0. || p.controls.z==0. {return skin;}
    // The top atlas plane excludes neck, eyes, glasses, hands and lips.
    // Sample in source coordinates, including rotated and warped portraits.
    let extent=vec2i(textureDimensions(source_or_face_guard));
    let size=vec2i(extent.x,extent.y/i32(p.controls.z));
    let uv=textureLoad(source_fields,xy,0).rg;
    if any(uv<vec2f(0.)) || any(uv>vec2f(1.)) {return 0.;}
    let pos=uv*vec2f(size)-0.5;
    let cell=vec2i(floor(pos));
    let lo=clamp(cell,vec2i(0),size-1);
    let hi=clamp(cell+1,vec2i(0),size-1);
    let a=textureLoad(source_or_face_guard,lo,0).r;
    let b=textureLoad(source_or_face_guard,vec2i(hi.x,lo.y),0).r;
    let c=textureLoad(source_or_face_guard,vec2i(lo.x,hi.y),0).r;
    let d=textureLoad(source_or_face_guard,hi,0).r;
    let t=fract(pos);
    let coverage=min(skin,mix(mix(a,b,t.x),mix(c,d,t.x),t.y));
    return select(0.,coverage,coverage>64.f/255.f);
}
fn unify_colour(xy:vec2i,delta:vec3f,face_limit:f32)->vec3f {
    let m=vec2f(textureLoad(masks,xy,0).rg)*(1./255.);
    let cur=vec3f(textureLoad(current_rgb,xy,0).rgb)*(1./255.);let deoiled=deoil(cur,xy,m.x);
    let fi=vec3f(textureLoad(fine,xy,0).rgb)*(1./255.);let re=vec3f(textureLoad(regional,xy,0).rgb)*(1./255.);let wi=vec3f(textureLoad(wide,xy,0).rgb)*(1./255.);
    let fd=textureLoad(dominant,vec2i(0,0),0);let by=luma(fi);let wy=luma(wi);let fy=luma(fd.rgb);
    let fine_lab=lab(fi);let wide_lab=lab(wi);let ln=clamp(fine_lab.x*0.01,0.,1.);let lg=clamp(4.*ln*(1.-ln),0.25,1.);let cg=0.40+0.60*lg;
    let out_lab=vec3f(clamp(fine_lab.x+delta.x*lg,0.,100.),fine_lab.y+delta.y*cg+0.22*clamp(wide_lab.y-fine_lab.y,-12.,12.),fine_lab.z+delta.z*cg+0.22*clamp(wide_lab.z-fine_lab.z,-14.,14.));
    let body_low=from_lab(out_lab);let guard=clamp(1.-0.55*by*by,0.25,1.);
    let face_y=clamp(by+0.22*clamp(scalar_mix(luma(re),wy,0.5)-by,-0.08,0.10)*guard,0.,1.);
    // Native SSA folds the outer 0.5 into face_y after summing the three normals.
    let dom_w=0.45*fd.a;
    let normal=(divide3(fi,max(by,0.06))+divide3(wi*(1.-dom_w),max(wy,0.06)))+divide3(fd.rgb*dom_w,max(fy,0.08));
    let pore=deoiled-fi;let face_val=clamp(fma(vec3f(face_y*0.5),normal,pore),vec3f(0.),vec3f(1.));let body_val=clamp(body_low+pore,vec3f(0.),vec3f(1.));
    // Reject uncertain face coverage after organ protection. Body and
    // deoil retain their own masks, including the low-coverage tail.
    let fw=min(face_limit,m.x)*p.controls.x;let bw=m.y*p.controls.y;
    let after_face=select(deoiled,weighted(deoiled,face_val,fw),fw>0.);
    return select(after_face,weighted(after_face,body_val,bw),bw>0.);
}
fn unified(xy:vec2i,delta:vec3f)->vec3f {
    return unify_colour(xy,delta,1.);
}
fn store_unification(xy:vec2i,value:vec3f) {
    let previous=textureLoad(current_rgb,xy,0);
    let next=vec3u(round(clamp(value,vec3f(0.),vec3f(1.))*255.));
    // A pixel that did not change must bypass the final byte-to-linear
    // round trip, including protected features and body-only coverage.
    let changed=p.controls.x>0. && any(next!=previous.rgb);
    textureStore(byte_out,xy,vec4u(next,select(previous.a,255u,changed)));
}
fn write_guarded(xy:vec2i,delta:vec3f) {
    let face=guarded_face(xy,f32(textureLoad(masks,xy,0).r)*(1./255.));
    store_unification(xy,unify_colour(xy,delta,face));
}
@compute @workgroup_size(8,8)
fn unify(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);
    textureStore(byte_out,xy,vec4u(vec3u(round(clamp(unified(xy,body_delta(xy)),vec3f(0.),vec3f(1.))*255.)),0u));
}
@compute @workgroup_size(8,8)
fn unify_face(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);
    store_unification(xy,unified(xy,vec3f(0.)));
}
@compute @workgroup_size(8,8)
fn finish(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);let src=textureLoad(source_or_face_guard,xy,0);let m=textureLoad(masks,xy,0).rg;
    let value=decode(vec3f(textureLoad(current_rgb,xy,0).rgb)*(1./255.))+max(src.rgb-1.,vec3f(0.));
    textureStore(linear_out,xy,vec4f(select(src.rgb,value,max(m.x,m.y)>0u),src.a));
}
