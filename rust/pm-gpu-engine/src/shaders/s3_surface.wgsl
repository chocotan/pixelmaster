// S3 surface chain: original-byte references -> band-pass neutral-gray Dodge & Burn
// skin_smooth (pure FaceSkin) -> neutral-gray soft light -> linear-light deoil.
struct Params { size:vec4u, effects:vec4f, blur:vec4u, bank:vec4u/*@checkpoint-fields*//*@end*/ }
@group(0) @binding(0) var original:texture_2d<f32>;
@group(0) @binding(1) var face_mask:texture_2d<f32>;
@group(0) @binding(2) var source_fields:texture_2d<f32>;
@group(0) @binding(3) var previous:texture_2d<u32>;
@group(0) @binding(4) var source_byte:texture_2d<u32>;
@group(0) @binding(5) var masks:texture_2d<u32>;
@group(0) @binding(6) var fine_image:texture_2d<u32>;
@group(0) @binding(7) var coarse_image:texture_2d<u32>;
@group(0) @binding(8) var reference_image:texture_2d<u32>;
@group(0) @binding(9) var wide_image:texture_2d<u32>;
@group(0) @binding(10) var byte_out:texture_storage_2d<rgba8uint,write>;
@group(0) @binding(11) var mask_out:texture_storage_2d<rgba8uint,write>;
@group(0) @binding(12) var linear_out:texture_storage_2d<rgba16float,write>;
@group(0) @binding(13) var<uniform> p:Params;
@group(0) @binding(14) var<storage,read> semantic_bank:array<u32>;
fn edge(v:vec2i)->vec2i {return clamp(v,vec2i(0),vec2i(p.size.xy)-1);}
fn smooth_unit(x:f32)->f32 {let t=clamp(x,0.,1.);return t*t*(3.-2.*t);}
fn smoothstep_unit(e0:f32,e1:f32,x:f32)->f32 {let t=clamp((x-e0)/(e1-e0),0.,1.);return t*t*(3.-2.*t);}
fn encode(v0:vec3f)->vec3f {let v=max(v0,vec3f(0.));return select(1.055*pow(v,vec3f(1./2.4))-0.055,v*12.92,v<=vec3f(0.0031308));}
// Round each multiply and add separately, including the final encoding and scale by 255.
fn s3_source_mul(a:f32,b:f32)->f32 {return fma(a,b,0.);}
fn s3_source_add(a:f32,b:f32)->f32 {return fma(1.,a,b);}
fn s3_source_encode255(value:f32)->f32 {
    let v=max(value,0.);let bits=bitcast<u32>(select(v,1.,v==0.));let mantissa=bits&0x007fffffu;
    let bias=127u-(mantissa>>22u);let exponent=i32(bits>>23u)-i32(bias);
    let r=s3_source_add(bitcast<f32>(mantissa|(bias<<23u)),-1.);let r2=s3_source_mul(r,r);
    var even=s3_source_add(s3_source_mul(0.05111976432738144643,r2),0.14971993724699017569);
    even=s3_source_add(s3_source_mul(even,r2),0.19980668101718729313);
    even=s3_source_add(s3_source_mul(even,r2),0.33333435275479328386);
    even=s3_source_add(s3_source_mul(even,r2),1.);
    var odd=s3_source_add(-0.16862004708254804686,-s3_source_mul(0.11793923497136414580,r2));
    odd=s3_source_add(s3_source_mul(odd,r2),-0.24991211576292837737);
    odd=s3_source_add(s3_source_mul(odd,r2),-0.50000106292873236491);
    odd=s3_source_mul(odd,r2);
    let logarithm=s3_source_add(s3_source_add(odd,s3_source_mul(f32(exponent),0.6931471805599453)),s3_source_mul(even,r));
    let full=s3_source_mul(logarithm,1.f/2.4f);let k=floor(s3_source_mul(logarithm,(1.f/2.4f)*1.4426950408889634));
    let x=s3_source_add(full,-s3_source_mul(k,0.6931471805599453));let x2=s3_source_mul(x,x);
    even=s3_source_add(s3_source_mul(0.00031965933071842413,x2),0.00848988645943932717);
    even=s3_source_add(s3_source_mul(even,x2),0.16667983794100929562);
    even=s3_source_add(s3_source_mul(even,x2),1.);
    odd=s3_source_add(s3_source_mul(0.00119156835564003744,x2),0.04160188091348320655);
    odd=s3_source_add(s3_source_mul(odd,x2),0.49999899033463041098);
    odd=s3_source_add(s3_source_mul(odd,x2),1.);
    let power=s3_source_mul(s3_source_add(odd,s3_source_mul(even,x)),bitcast<f32>(u32(i32(k)+127)<<23u));
    let encoded=s3_source_add(s3_source_mul(1.055,power),-0.055);
    return s3_source_mul(select(encoded,s3_source_mul(v,12.92),v<=0.0031308),255.);
}
fn s3_source_bytes(v:vec3f)->vec3u {
    let scaled=vec3f(s3_source_encode255(v.r),s3_source_encode255(v.g),s3_source_encode255(v.b));
    return vec3u(clamp(round(scaled),vec3f(0.),vec3f(255.)));
}
fn decode(v0:vec3f)->vec3f {let v=clamp(v0,vec3f(0.),vec3f(1.));return select(pow((v+0.055)/1.055,vec3f(2.4)),v/12.92,v<=vec3f(0.04045));}
fn quant(v:vec3f)->vec3f {return round(clamp(v,vec3f(0.),vec3f(1.))*255.)*(1./255.);}
fn weighted(a:vec3f,b:vec3f,t:f32)->vec3f {return fma(a,vec3f(1.-t),vec3f(0.))+fma(b,vec3f(t),vec3f(0.));}
fn luma(v:vec3f)->f32 {return 0.299*v.r+0.587*v.g+0.114*v.b;}
fn mask_sample(xy:vec2i)->vec4f {
    let normalized=textureLoad(source_fields,xy,0).rg;let dims=vec2i(textureDimensions(face_mask));let pos=normalized*vec2f(dims)-0.5;
    let base=vec2i(floor(pos));let t=fract(pos);
    let a=textureLoad(face_mask,clamp(base,vec2i(0),dims-1),0);let b=textureLoad(face_mask,clamp(base+vec2i(1,0),vec2i(0),dims-1),0);
    let c=textureLoad(face_mask,clamp(base+vec2i(0,1),vec2i(0),dims-1),0);let d=textureLoad(face_mask,clamp(base+vec2i(1),vec2i(0),dims-1),0);
    return clamp(mix(mix(a,b,t.x),mix(c,d,t.x),t.y),vec4f(0.),vec4f(1.));
}
@compute @workgroup_size(8,8)
fn prepare(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);let source=textureLoad(original,xy,0);let m=mask_sample(xy);
    textureStore(byte_out,xy,vec4u(s3_source_bytes(source.rgb),0u));
    textureStore(mask_out,xy,vec4u(vec2u(round(vec2f(m.r,m.b)*(1.-m.g)*255.)),0u,0u));
}
/*@checkpoint-stages*/
@compute @workgroup_size(8,8)
fn triangular(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);let radius=i32(p.blur.x);let stride=i32(p.blur.y);
    let axis=select(vec2i(1,0),vec2i(0,1),p.blur.w!=0u);var sum=vec3u(0u);
    for(var k=-radius;k<=radius;k++) {sum+=u32(radius+1-abs(k))*textureLoad(previous,edge(xy+axis*k*stride),0).rgb;}
    textureStore(byte_out,xy,vec4u((sum+p.blur.z)/u32((radius+1)*(radius+1)),0u));
}
@compute @workgroup_size(8,8)
fn skin_reference(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);let step=clamp(i32(min(p.size.x,p.size.y))/320,4,16);
    var num=vec3u(0u);var den=0u;
    for(var y=-2;y<=2;y++) {for(var x=-2;x<=2;x++) {
        let q=edge(xy+vec2i(x,y)*step);let m=textureLoad(masks,q,0).rg;
        let w=u32((3-abs(x))*(3-abs(y)))*(1u+16u*max(m.x,m.y));num+=w*textureLoad(coarse_image,q,0).rgb;den+=w;
    }}textureStore(byte_out,xy,vec4u((num+(den>>1u))/max(den,1u),0u));
}
// Original SSE4.1 tap rounding; each mul/add is rounded before the next operation.
fn wide_mul(a:f32,b:f32)->f32 {return fma(a,b,0.);}
fn wide_add(a:f32,b:f32)->f32 {return fma(1.,a,b);}
fn wide_product(v:vec4f)->vec3f {return fma(v.rgb,vec3f(v.a),vec3f(0.));}
fn wide_tap(q:vec2i,is_face:bool,spatial:f32)->vec4f {
    let m=textureLoad(masks,q,0).rg;let raw=vec3f(textureLoad(reference_image,q,0).rgb);
    let gb=wide_add(wide_mul(raw.g,0x1.2db8fep-9f),wide_mul(raw.b,0x1.d4c672p-12f));
    let light=wide_add(wide_add(wide_mul(raw.r,0x1.33607p-10f),-0.54),gb);
    let red=wide_add(wide_mul(max(wide_mul(raw.r-raw.g,1./255.),0.14),7.),-0x1.f5c29p-1f);
    let base=wide_add(wide_mul(f32(select(m.y,m.x,is_face)),spatial*(1./255.)),spatial*0.04);
    let numerator=wide_mul(wide_add(1.,-min(wide_mul(abs(light),1.9),0.85)),base);
    let denominator=wide_add(wide_mul(red,red),1.);let quotient=numerator/denominator;
    return vec4f(raw,quotient+fma(-quotient,denominator,numerator)/denominator);
}
@compute @workgroup_size(8,8)
fn skin_wide(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);let center_mask=textureLoad(masks,xy,0).rg;let is_face=center_mask.x>=center_mask.y;
    let step=clamp(i32(min(p.size.x,p.size.y))/96,4,48);
    let t0=wide_tap(edge(xy+vec2i(1,2)*step),is_face,2.);
    let t1=wide_tap(edge(xy+vec2i(2,2)*step),is_face,1.);
    let t2=wide_tap(edge(xy+vec2i(0,2)*step),is_face,3.);
    let t3=wide_tap(edge(xy+vec2i(-1,2)*step),is_face,2.);
    let t4=wide_tap(edge(xy+vec2i(-2,2)*step),is_face,1.);
    let t5=wide_tap(edge(xy+vec2i(2,1)*step),is_face,2.);
    let t6=wide_tap(edge(xy+vec2i(1,1)*step),is_face,4.);
    let t7=wide_tap(edge(xy+vec2i(0,1)*step),is_face,6.);
    let t8=wide_tap(edge(xy+vec2i(-1,1)*step),is_face,4.);
    let t9=wide_tap(edge(xy+vec2i(-2,1)*step),is_face,2.);
    let t10=wide_tap(edge(xy+vec2i(2,0)*step),is_face,3.);
    let t11=wide_tap(edge(xy+vec2i(1,0)*step),is_face,6.);
    let t12=wide_tap(edge(xy+vec2i(0,0)*step),is_face,9.);
    let t13=wide_tap(edge(xy+vec2i(-1,0)*step),is_face,6.);
    let t14=wide_tap(edge(xy+vec2i(-2,0)*step),is_face,3.);
    let t15=wide_tap(edge(xy+vec2i(2,-1)*step),is_face,2.);
    let t16=wide_tap(edge(xy+vec2i(1,-1)*step),is_face,4.);
    let t17=wide_tap(edge(xy+vec2i(0,-1)*step),is_face,6.);
    let t18=wide_tap(edge(xy+vec2i(-1,-1)*step),is_face,4.);
    let t19=wide_tap(edge(xy+vec2i(-2,-1)*step),is_face,2.);
    let t20=wide_tap(edge(xy+vec2i(2,-2)*step),is_face,1.);
    let t21=wide_tap(edge(xy+vec2i(1,-2)*step),is_face,2.);
    let t22=wide_tap(edge(xy+vec2i(0,-2)*step),is_face,3.);
    let t23=wide_tap(edge(xy+vec2i(-2,-2)*step),is_face,1.);
    let t24=wide_tap(edge(xy+vec2i(-1,-2)*step),is_face,2.);
    // Original SSE reduction: two separately rounded chains, then one final add.
    var a=fma(vec3f(1.),wide_product(t0),wide_product(t1));var aw=wide_add(t0.a,t1.a);
    a=fma(vec3f(1.),a,wide_product(t4));aw=wide_add(aw,t4.a);
    a=fma(vec3f(1.),a,wide_product(t6));aw=wide_add(aw,t6.a);
    a=fma(vec3f(1.),a,wide_product(t8));aw=wide_add(aw,t8.a);
    a=fma(vec3f(1.),a,wide_product(t10));aw=wide_add(aw,t10.a);
    a=fma(vec3f(1.),a,wide_product(t12));aw=wide_add(aw,t12.a);
    a=fma(vec3f(1.),a,wide_product(t14));aw=wide_add(aw,t14.a);
    a=fma(vec3f(1.),a,wide_product(t16));aw=wide_add(aw,t16.a);
    a=fma(vec3f(1.),a,wide_product(t18));aw=wide_add(aw,t18.a);
    a=fma(vec3f(1.),a,wide_product(t20));aw=wide_add(aw,t20.a);
    a=fma(vec3f(1.),a,wide_product(t22));aw=wide_add(aw,t22.a);
    a=fma(vec3f(1.),a,wide_product(t24));aw=wide_add(aw,t24.a);
    var b=fma(vec3f(1.),wide_product(t3),wide_product(t2));var bw=wide_add(t3.a,t2.a);
    b=fma(vec3f(1.),b,wide_product(t5));bw=wide_add(bw,t5.a);
    b=fma(vec3f(1.),b,wide_product(t7));bw=wide_add(bw,t7.a);
    b=fma(vec3f(1.),b,wide_product(t9));bw=wide_add(bw,t9.a);
    b=fma(vec3f(1.),b,wide_product(t11));bw=wide_add(bw,t11.a);
    b=fma(vec3f(1.),b,wide_product(t13));bw=wide_add(bw,t13.a);
    b=fma(vec3f(1.),b,wide_product(t15));bw=wide_add(bw,t15.a);
    b=fma(vec3f(1.),b,wide_product(t17));bw=wide_add(bw,t17.a);
    b=fma(vec3f(1.),b,wide_product(t19));bw=wide_add(bw,t19.a);
    b=fma(vec3f(1.),b,wide_product(t21));bw=wide_add(bw,t21.a);
    b=fma(vec3f(1.),b,wide_product(t23));bw=wide_add(bw,t23.a);
    let sum=fma(vec3f(1.),a,b);let norm=max(wide_add(aw,bw),1e-4);
    let numerator=fma(sum,vec3f(1./255.),vec3f(0.));let quotient=numerator/norm;
    textureStore(byte_out,xy,vec4u(vec3u(round(clamp(quotient+fma(-quotient,vec3f(norm),numerator)/norm,vec3f(0.),vec3f(1.))*255.)),0u));
}
/*@end*/
fn skin_smooth(cur:vec3f,fine:vec3f,coarse:vec3f,regional:vec3f,_wide:vec3f,mask:f32)->vec3f {
    let s=clamp(p.effects.x,0.,1.);
    if s<=0. || mask<=0. {return cur;}
    // 1. Smooth perceptual curve: 30 -> 0.226, 60 -> 0.516, 100 -> 1.000
    let w_slider=0.65*s+0.35*s*s;
    let fy=luma(fine);
    let cy=luma(coarse);
    let ry=luma(regional);
    // 2. Triple edge/blush protection gate (lids, nostrils, lips, hair, blush)
    let edge_micro=luma(abs(cur-fine));
    let edge_meso=abs(cy-fy);
    let d_cf=coarse-fine;
    let chroma_jump=max(max(abs(d_cf.r-(cy-fy)),abs(d_cf.g-(cy-fy))),abs(d_cf.b-(cy-fy)));
    let wf=(1./(1.+(edge_micro/0.040)*(edge_micro/0.040)))
        *(1./(1.+(edge_meso/0.100)*(edge_meso/0.100)))
        *(1./(1.+(chroma_jump/0.035)*(chroma_jump/0.035)));
    // 3. Dodge-primary band-pass local unevenness target (preserves macro 3D light)
    let dy_meso=cy-fy;
    let dy_env_lift=clamp(ry-cy,0.,0.055);
    let border_safe=clamp((mask-0.15)/0.70,0.,1.);
    let raw_dy=(max(dy_meso,0.)*0.72+dy_env_lift*0.32+min(dy_meso,0.)*0.18)
        *(0.35+0.65*border_safe);
    // 4. Asymmetric rational soft-cap (reference-aligned ceiling after downstream tone curve)
    let cap=select(0.015,0.034,raw_dy>=0.);
    let dy_capped=(cap*raw_dy)/sqrt(cap*cap+raw_dy*raw_dy+1e-8);
    // 5. Tone protection (shadow anchor + bright-skin highlight roll-off)
    let shadow_guard=smoothstep_unit(0.08,0.22,fy);
    let hi_guard=select(smoothstep_unit(0.98,0.82,fy),smoothstep_unit(0.92,0.68,fy),dy_capped>=0.);
    let dy=dy_capped*wf*shadow_guard*hi_guard*w_slider;
    // 6. Pure additive luminance-proportional neutral-gray residual (clamped channel ratio protects blush)
    let ratio=min(cur/max(fy,0.08),vec3f(1.25));
    let delta=ratio*(dy*0.85)+vec3f(dy*0.15);
    return quant(clamp(cur+delta*mask,vec3f(0.),vec3f(1.)));
}
fn neutral_gray(cur:vec3f,fine:vec3f,coarse:vec3f,regional:vec3f,wide:vec3f,mask:f32)->vec3f {
    let stereo=p.effects.z;if stereo<=0.||mask<=0. {return cur;}
    let fy=luma(fine);let cy=luma(coarse);let ry=luma(regional);let wy=luma(wide);
    let hollow=clamp((ry-fy)*0.55,0.,0.11);let even=clamp((wy-cy)*0.22,-0.05,0.08);let relief=clamp((ry-wy)*0.75,-0.11,0.12);
    let guard=clamp(4.*fy*(1.-fy),0.22,1.);
    // Neutral gray must preserve a constant field with no low-frequency structure to correct.
    let delta=(hollow+even+relief*stereo)*guard;let desired_luma=clamp(fy+delta,0.,1.);let ratio=desired_luma/max(fy,1e-3);
    let soft_low=clamp(fine*mix(1.,ratio,0.86)+delta*0.14,vec3f(0.),vec3f(1.));
    let slider=clamp(stereo*0.78,0.,1.);let after=clamp((cur-fine)+weighted(fine,soft_low,slider*slider),vec3f(0.),vec3f(1.));
    return quant(mix(cur,after,mask));
}
fn deoil(cur:vec3f,coarse:vec3f,wide:vec3f,mask:f32)->vec3f {
    if p.effects.w<=0.||mask<=0. {return cur;}
    let linear=decode(cur);let baseline=decode(mix(coarse,wide,0.72));
    let cy=linear.r*0.2126+linear.g*0.7152+linear.b*0.0722;let by=baseline.r*0.2126+baseline.g*0.7152+baseline.b*0.0722;
    let oil=(max(cy-by,0.)*0.8+smooth_unit((cy-0.55)/0.35)*0.10)*p.effects.w;
    let matte=clamp(encode(max(linear-oil,vec3f(0.))),vec3f(0.),vec3f(1.));
    return quant(weighted(cur,matte,mask));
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
    let top=mix(bank_byte(q,channel),bank_byte(q+vec2i(1,0),channel),t.x);
    let bottom=mix(bank_byte(q+vec2i(0,1),channel),bank_byte(q+vec2i(1,1),channel),t.x);
    return clamp(mix(top,bottom,t.y)*(1./255.),0.,1.);
}
fn pure_face_skin_mask(xy:vec2i,face_and_neck_prot:f32)->f32 {
    if p.bank.z==0u || face_and_neck_prot<=0. {return face_and_neck_prot;}
    var face_only=0.;
    for(var slot=0u;slot<max(4u,p.bank.w);slot++) {
        // LocalToneSemantic::FaceSkin == 3, strictly excludes NeckSkin (13).
        face_only=max(face_only,semantic(xy,slot*17u+3u));
    }
    return min(face_and_neck_prot,face_only);
}
fn surface_colour(xy:vec2i)->vec3f {
    let m=textureLoad(masks,xy,0).rg;
    let fine=vec3f(textureLoad(fine_image,xy,0).rgb)*(1./255.);let coarse=vec3f(textureLoad(coarse_image,xy,0).rgb)*(1./255.);
    let regional=vec3f(textureLoad(reference_image,xy,0).rgb)*(1./255.);let wide=vec3f(textureLoad(wide_image,xy,0).rgb)*(1./255.);
    var cur=vec3f(textureLoad(source_byte,xy,0).rgb)*(1./255.);let face=f32(m.x)*(1./255.);
    let face_only=pure_face_skin_mask(xy,face);
    cur=skin_smooth(cur,fine,coarse,regional,wide,face_only);cur=neutral_gray(cur,fine,coarse,regional,wide,face_only);cur=deoil(cur,coarse,wide,face);
    return cur;
}
@compute @workgroup_size(8,8)
fn finish_byte(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);textureStore(byte_out,xy,vec4u(vec3u(round(surface_colour(xy)*255.)),0u));
}
@compute @workgroup_size(8,8)
fn finish(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);let original_value=textureLoad(original,xy,0);let m=textureLoad(masks,xy,0).rg;let cur=surface_colour(xy);
    let result=decode(cur)+max(original_value.rgb-1.,vec3f(0.));
    textureStore(linear_out,xy,vec4f(select(original_value.rgb,result,max(m.x,m.y)>0u),original_value.a));
}
