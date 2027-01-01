// Estimate the skin target on a 12x12 grid and normalize glow by mask coverage.
struct U {size:vec4u,controls:vec4f}
@group(0) @binding(0) var current_rgb:texture_2d<u32>;
@group(0) @binding(1) var masks:texture_2d<u32>;
@group(0) @binding(2) var reference:texture_2d<u32>;
@group(0) @binding(3) var wide:texture_2d<u32>;
@group(0) @binding(4) var luma_h:texture_2d<u32>;
@group(0) @binding(5) var rows:texture_2d<f32>;
@group(0) @binding(6) var dominant:texture_2d<f32>;
@group(0) @binding(7) var original:texture_2d<f32>;
@group(0) @binding(8) var luma_out:texture_storage_2d<rgba8uint,write>;
@group(0) @binding(9) var rows_out:texture_storage_2d<rgba32float,write>;
@group(0) @binding(10) var dominant_out:texture_storage_2d<rgba32float,write>;
@group(0) @binding(11) var linear_out:texture_storage_2d<rgba16float,write>;
@group(0) @binding(12) var<uniform> p:U;
@group(0) @binding(13) var coarse:texture_2d<u32>;
fn edge(q:vec2i)->vec2i {return clamp(q,vec2i(0),vec2i(p.size.xy)-1);}
fn divide(n:f32,d:f32)->f32 {let q=n/d;return q+fma(-q,d,n)/d;}
fn divide3(n:vec3f,d:f32)->vec3f {let q=n/d;return q+fma(-q,vec3f(d),n)/d;}
fn luma(v:vec3f)->f32 {return 0.299*v.r+0.587*v.g+0.114*v.b;}
fn raw_luma(v:vec3u)->f32 {let f=vec3f(v);return fma(f.g,0.587f*(1.f/255.f),fma(f.r,0.299f*(1.f/255.f),f.b*(0.114f*(1.f/255.f))));}
fn coverage(q:vec2i)->f32 {let m=textureLoad(masks,q,0).rg;return f32(max(m.x,m.y))*(1./255.);}
fn step_size()->f32 {return clamp(sqrt(f32(p.size.x)*f32(p.size.y))*(1.85/1024.),1.1,3.6);}
fn weight(d:i32)->f32 {if d==1 {return 0.8825;}if d==2 {return 0.6065;}if d==3 {return 0.3247;}return 0.1353;}
fn scalar_mix(a:f32,b:f32,t:f32)->f32 {return fma(a,1.-t,0.)+fma(b,t,0.);}
fn weighted(a:vec3f,b:vec3f,t:f32)->vec3f {return fma(a,vec3f(1.-t),vec3f(0.))+fma(b,vec3f(t),vec3f(0.));}
fn unit(x:f32)->f32 {let t=clamp(x,0.,1.);return t*t*(3.-2.*t);}
fn smooth_step(e0:f32,e1:f32,x:f32)->f32 {return unit((x-e0)/(e1-e0));}
fn quant(v:vec3f)->vec3f {return round(clamp(v,vec3f(0.),vec3f(1.))*255.)*(1./255.);}
fn decode(v0:vec3f)->vec3f {let v=clamp(v0,vec3f(0.),vec3f(1.));return select(pow((v+0.055)/1.055,vec3f(2.4)),v/12.92,v<=vec3f(0.04045));}
fn encode(v0:vec3f)->vec3f {let v=max(v0,vec3f(0.));return select(1.055*pow(v,vec3f(1./2.4))-0.055,v*12.92,v<=vec3f(0.0031308));}
fn dominant_sample(gx:u32,gy:u32,bank:u32)->vec4f {
    /*@dominant-coordinates*/
    let sx=i32(floor(divide(f32(gx)+0.5,12.)*f32(p.size.x)));
    let sy=i32(floor(fma(f32(gy),1.f/12.f,0.5f/12.f)*f32(p.size.y)));let q=edge(vec2i(sx,sy));
    /*@end*/
    let rgb=vec3f(textureLoad(reference,q,0).rgb);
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
fn horizontal_pair(xy:vec2i,d:i32)->vec2f {
    let a=edge(vec2i(i32(round(f32(xy.x)-f32(d)*step_size())),xy.y));
    let b=edge(vec2i(i32(round(f32(xy.x)+f32(d)*step_size())),xy.y));
    let av=vec3f(textureLoad(current_rgb,a,0).rgb);let bv=vec3f(textureLoad(current_rgb,b,0).rgb);
    let ay=fma(av.b,0.114,0.)+(fma(av.r,0.299,0.)+fma(av.g,0.587,0.));
    let by=fma(bv.b,0.114,0.)+(fma(bv.r,0.299,0.)+fma(bv.g,0.587,0.));
    let am=textureLoad(masks,a,0).rg;let bm=textureLoad(masks,b,0).rg;
    let aw=f32(max(am.x,am.y));let bw=f32(max(bm.x,bm.y));
    return vec2f(fma(ay,aw,by*bw),aw+bw);
}
@compute @workgroup_size(8,8)
fn luma_horizontal(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);let m=coverage(xy);let v=vec3f(textureLoad(current_rgb,xy,0).rgb);
    let cy=raw_luma(textureLoad(current_rgb,xy,0).rgb);
    // Native LLVM/AVX pairs opposite taps before its two-lane numerator and four-lane norm reductions.
    let a=horizontal_pair(xy,1);let b=horizontal_pair(xy,2);let c=horizontal_pair(xy,3);let d=horizontal_pair(xy,4);
    let center=cy*max(m,1e-4);
    let sum=fma(c.x,0.3247f*(1.f/255.f)*(1.f/255.f),fma(d.x,0.1353f*(1.f/255.f)*(1.f/255.f),center))+(fma(a.x,0.8825f*(1.f/255.f)*(1.f/255.f),0.)+fma(b.x,0.6065f*(1.f/255.f)*(1.f/255.f),0.));
    let norm=max(m,1e-4)+((fma(a.y,0.8825f*(1.f/255.f),0.)+fma(c.y,0.3247f*(1.f/255.f),0.))+(fma(b.y,0.6065f*(1.f/255.f),0.)+fma(d.y,0.1353f*(1.f/255.f),0.)));
    textureStore(luma_out,xy,vec4u(u32(round(clamp(select(cy,divide(sum,max(norm,1e-4)),m>0.&&p.controls.x>0.),0.,1.)*255.)),0u,0u,0u));
}
fn vertical_pair(xy:vec2i,d:i32)->vec2f {
    let a=edge(vec2i(xy.x,i32(round(f32(xy.y)-f32(d)*step_size()))));
    let b=edge(vec2i(xy.x,i32(round(f32(xy.y)+f32(d)*step_size()))));
    let am=textureLoad(masks,a,0).rg;let bm=textureLoad(masks,b,0).rg;
    let aw=f32(max(am.x,am.y));let bw=f32(max(bm.x,bm.y));
    return vec2f(fma(f32(textureLoad(luma_h,a,0).r),aw,f32(textureLoad(luma_h,b,0).r)*bw),aw+bw);
}
fn smooth_pair(e0:f32,e1:f32,v:f32,f0:f32,f1:f32,w:f32,w_scale:f32)->f32 {
    let s=divide(1.,e1-e0);let t=divide(1.,f1-f0);let lo=e0*s;let low=f0*t;
    let a=clamp(v*s,lo,e1*s);let b=clamp(w*(t*w_scale),low,f1*t);let ab=(a-lo)*(b-low);
    return (ab*ab)*(fma(-2.,a,3.+2.*lo)*fma(-2.,b,3.+2.*low));
}
fn water(xy:vec2i,cur:vec3f,m:vec2u)->vec3f {
    let mask_byte=f32(max(m.x,m.y));let skin=mask_byte*(1./255.);if p.controls.x<=0.||skin<=0. {return cur;}
    let source_byte=vec3f(textureLoad(current_rgb,xy,0).rgb);
    let cy=fma(source_byte.b,0.114f*(1.f/255.f),fma(source_byte.g,0.587f*(1.f/255.f),source_byte.r*(0.299f*(1.f/255.f))));let w0=max(skin,1e-4);
    let a=vertical_pair(xy,1);let b=vertical_pair(xy,2);let c=vertical_pair(xy,3);let d=vertical_pair(xy,4);
    let center=f32(textureLoad(luma_h,xy,0).r)*(1./255.)*w0;
    let fy_sum=((d.x*(0.1353f*(1.f/255.f)*(1.f/255.f))+c.x*(0.3247f*(1.f/255.f)*(1.f/255.f)))+center)+b.x*(0.6065f*(1.f/255.f)*(1.f/255.f))+a.x*(0.8825f*(1.f/255.f)*(1.f/255.f));
    let fy_norm=w0+((d.y*(0.1353f*(1.f/255.f))+b.y*(0.6065f*(1.f/255.f)))+(c.y*(0.3247f*(1.f/255.f))+a.y*(0.8825f*(1.f/255.f))));
    let fine=divide(fy_sum,max(fy_norm,1e-4));let reference_byte=vec3f(textureLoad(reference,xy,0).rgb);let wd=vec3f(textureLoad(wide,xy,0).rgb);
    let ref_raw=fma(reference_byte.g,0.587,fma(reference_byte.r,0.299,reference_byte.b*0.114));let ref_y=ref_raw*(1./255.);
    let wide_raw=fma(wd.g,0.587,fma(wd.r,0.299,wd.b*0.114));let dom=textureLoad(dominant,vec2i(select(1,0,m.x>=m.y),0),0);
    let dom_y=fma(dom.g,0.587,fma(dom.r,0.299,dom.b*0.114));
    let env=fma(dom_y,dom.a*0.30,0.)+fma(wide_raw,fma(-dom.a,0.30f*(1.f/255.f),1.f/255.f),0.);
    let broad=smooth_pair(-0.005,0.105,ref_y-env,0.22,0.62,ref_raw,1.f/255.f);let spec=smooth_pair(0.025,0.135,fine-env,0.38,0.78,fine,1.);
    // Native fast-F32 SSA factors glow once after the shared specular/micro term.
    let y2=cy*cy;let broad_scale=fma(-min(0.52*y2,0.92),0.135,0.135);let sh2=1.-min(0.68*y2,0.95);
    let micro=fma(max(cy-fine,0.),fma(0.45,spec,0.18*broad),0.110*spec)*sh2;
    let total=(fma(broad_scale,broad,0.020*cy*(1.-cy))+micro)*p.controls.x;
    let ratio=clamp(divide(cy+total,max(cy,1e-3)),1.,1.45);let pearl_part=clamp(0.32*spec,-0.28,0.37);let pearl=0.28+pearl_part;
    let lit=fma(clamp(cur*ratio,vec3f(0.),vec3f(1.)),vec3f(0.72-pearl_part),vec3f(0.))+fma(clamp(cur+total,vec3f(0.),vec3f(1.)),vec3f(pearl),vec3f(0.));
    let base=vec3f(textureLoad(current_rgb,xy,0).rgb);
    return quant(fma(lit,vec3f(mask_byte),base*(1.-skin))*(1./255.));
}
fn deoil(cur:vec3f,xy:vec2i,mask:f32)->vec3f {
    if p.controls.y<=0.||mask<=0. {return cur;}let cr=vec3f(textureLoad(coarse,xy,0).rgb)*(1./255.);let wd=vec3f(textureLoad(wide,xy,0).rgb)*(1./255.);let linear=decode(cur);let baseline=decode(mix(cr,wd,0.72));
    let cy=linear.r*0.2126+linear.g*0.7152+linear.b*0.0722;let by=baseline.r*0.2126+baseline.g*0.7152+baseline.b*0.0722;let oil=(max(cy-by,0.)*0.8+unit((cy-0.55)/0.35)*0.10)*p.controls.y;
    let matte=clamp(encode(max(linear-oil,vec3f(0.))),vec3f(0.),vec3f(1.));return quant(weighted(cur,matte,mask));
}
@compute @workgroup_size(8,8)
fn finish(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);let m=textureLoad(masks,xy,0).rg;let original_value=textureLoad(original,xy,0);let cur=vec3f(textureLoad(current_rgb,xy,0).rgb)*(1./255.);let after=deoil(water(xy,cur,m),xy,f32(m.x)*(1./255.));
    let result=decode(after)+max(original_value.rgb-1.,vec3f(0.));textureStore(linear_out,xy,vec4f(select(original_value.rgb,result,max(m.x,m.y)>0u),original_value.a));
}
