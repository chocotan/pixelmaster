// One native S3 exit: raw coverage gate, source HDR residual once, original alpha.
struct U {size:vec4u,controls:vec4f}
@group(0) @binding(0) var original:texture_2d<f32>;
@group(0) @binding(1) var face_mask:texture_2d<f32>;
@group(0) @binding(2) var fields:texture_2d<f32>;
@group(0) @binding(3) var current:texture_2d<u32>;
@group(0) @binding(4) var output_image:texture_storage_2d<rgba32float,write>;
@group(0) @binding(5) var<uniform> u:U;
fn sample_mask(xy:vec2i)->vec4f {
    let size=vec2i(textureDimensions(face_mask));let scaled=fma(textureLoad(fields,xy,0).rg,vec2f(size),vec2f(0.));let p=scaled-0.5;let b=vec2i(floor(p));let f=fract(p);
    let a=round(textureLoad(face_mask,clamp(b,vec2i(0),size-1),0)*255.);let c=round(textureLoad(face_mask,clamp(b+vec2i(1,0),vec2i(0),size-1),0)*255.);
    let d=round(textureLoad(face_mask,clamp(b+vec2i(0,1),vec2i(0),size-1),0)*255.);let e=round(textureLoad(face_mask,clamp(b+vec2i(1),vec2i(0),size-1),0)*255.);
    return clamp(mix(mix(a,c,f.x),mix(d,e,f.x),f.y)/255.,vec4f(0.),vec4f(1.));
}
fn decode(v:vec3f)->vec3f {
    let d=select(pow((v+0.055)/1.055,vec3f(2.4)),v/12.92,v<=vec3f(0.04045));
    return select(d,vec3f(1.),v>=vec3f(1.));
}
@compute @workgroup_size(8,8)
fn finish(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=u.size.xy) {return;}let xy=vec2i(id.xy);let src=textureLoad(original,xy,0);let m=sample_mask(xy);
    let cur=textureLoad(current,xy,0);
    let covered=(u.controls.z>0. && cur.a>0u) || select(max(m.r,m.b)*(1.-m.g)>0. || (u.controls.x>0. && m.r*m.a>0.),cur.a>0u,u.controls.y>0.);
    if u.controls.w>0. {
        if cur.a==0u { textureStore(output_image,xy,src); return; }
        // Resolve the standalone gloss layer once at source precision.
        let linear = saturate(src.rgb);
        let base = select(1.055*pow(linear,vec3f(1./2.4))-0.055,linear*12.92,linear<=vec3f(0.0031308));
        let next = mix(base,vec3f(cur.rgb)/255.,f32(cur.a)/255.);
        textureStore(output_image,xy,vec4f(decode(next)+max(src.rgb-1.,vec3f(0.)),src.a));
        return;
    }
    let result=decode(vec3f(cur.rgb)*(1./255.))+max(src.rgb-1.,vec3f(0.));
    textureStore(output_image,xy,vec4f(select(src.rgb,result,covered),src.a));
}
