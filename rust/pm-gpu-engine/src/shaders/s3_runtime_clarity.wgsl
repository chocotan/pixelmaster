// portraiture_water.h runtime clarity: grouped Gaussian, raw mask and lround.
struct U {size:vec4u,controls:vec4f}
@group(0) @binding(0) var current:texture_2d<u32>;
@group(0) @binding(1) var face_mask:texture_2d<f32>;
@group(0) @binding(3) var output_image:texture_storage_2d<rgba8uint,write>;
@group(0) @binding(4) var<uniform> u:U;
fn sample_rgb(pos0:vec2f)->vec3f {
    let pos=clamp(pos0,vec2f(0.),vec2f(u.size.xy-1u));let a=vec2i(floor(pos));let b=min(a+1,vec2i(u.size.xy)-1);let f=pos-vec2f(a);
    let p00=vec3f(textureLoad(current,a,0).rgb);let p10=vec3f(textureLoad(current,vec2i(b.x,a.y),0).rgb);
    let p01=vec3f(textureLoad(current,vec2i(a.x,b.y),0).rgb);let p11=vec3f(textureLoad(current,b,0).rgb);
    return ((p00*(1.-f.x)+p10*f.x)*(1.-f.y)+(p01*(1.-f.x)+p11*f.x)*f.y)*(1./255.);
}
fn native_divide(n:vec2f,d:vec2f)->vec2f {let q=n/d;return q+fma(-q,d,n)/d;}
fn mask_at(xy:vec2i)->f32 {
    let size=vec2i(textureDimensions(face_mask));let pos=native_divide(fma(vec2f(xy)+0.5,vec2f(size),vec2f(0.)),vec2f(u.size.xy))-0.5;
    let a=clamp(vec2i(floor(pos)),vec2i(0),size-1);let b=min(a+1,size-1);let f=clamp(fract(pos),vec2f(0.),vec2f(1.));
    let p00=round(textureLoad(face_mask,a,0)*255.);let p10=round(textureLoad(face_mask,vec2i(b.x,a.y),0)*255.);let p01=round(textureLoad(face_mask,vec2i(a.x,b.y),0)*255.);let p11=round(textureLoad(face_mask,b,0)*255.);
    let m=((p00*(1.-f.x)+p10*f.x)*(1.-f.y)+(p01*(1.-f.x)+p11*f.x)*f.y)*(1./255.);return max(m.r*(1.-m.g),m.b*(1.-m.g));
}
@compute @workgroup_size(8,8)
fn finish(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=u.size.xy) {return;}let xy=vec2i(id.xy);let raw=textureLoad(current,xy,0).rgb;let mask=mask_at(xy);
    if mask<=0.001 {textureStore(output_image,xy,vec4u(raw,0u));return;}
    let pos=vec2f(xy);let r=u.controls.y;let c=vec3f(raw)*(1./255.);
    let axial=((sample_rgb(pos+vec2f(-r,0.))+sample_rgb(pos+vec2f(r,0.)))+sample_rgb(pos+vec2f(0.,-r)))+sample_rgb(pos+vec2f(0.,r));
    let diagonal=((sample_rgb(pos+vec2f(-r,-r))+sample_rgb(pos+vec2f(r,-r)))+sample_rgb(pos+vec2f(-r,r)))+sample_rgb(pos+vec2f(r,r));
    let blur=(0.25*c+0.125*axial)+0.0625*diagonal;let amount=u.controls.x;var result=c;
    if amount>0. {let diff=c-blur;let positive=max(diff-0.0025,vec3f(0.));let negative=max(-diff-0.0025,vec3f(0.));let reference=clamp(c+4.68*(positive-negative),vec3f(0.),vec3f(1.));let a=amount*mask;result=c*(1.-a)+reference*a;}
    else {let a=(-amount)*mask;result=c*(1.-a)+blur*a;}
    textureStore(output_image,xy,vec4u(vec3u(clamp(floor(result*255.+0.5),vec3f(0.),vec3f(255.))),0u));
}
