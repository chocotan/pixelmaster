// portrait.h tex_sb_h/tex_soft/tex_hp_h/tex_sharp and tex_out, in byte sRGB.
struct Params {size:vec4u,controls:vec4f,reserved:array<vec4u,2>}
@group(0) @binding(0) var original:texture_2d<f32>;
@group(0) @binding(3) var horizontal_image:texture_2d<u32>;
@group(0) @binding(4) var source_byte:texture_2d<u32>;
@group(0) @binding(5) var masks:texture_2d<u32>;
@group(0) @binding(10) var byte_out:texture_storage_2d<rgba8uint,write>;
@group(0) @binding(12) var linear_out:texture_storage_2d<rgba16float,write>;
@group(0) @binding(13) var<uniform> p:Params;
fn edge(q:vec2i)->vec2i {return clamp(q,vec2i(0),vec2i(p.size.xy)-1);}
fn mask_at(q:vec2i)->f32 {let m=textureLoad(masks,edge(q),0).rg;return f32(max(m.x,m.y))*(1./255.);}
fn pixel(q:vec2i,vertical:bool)->vec3f {
    if vertical {return vec3f(textureLoad(horizontal_image,edge(q),0).rgb)*(1./255.);}
    return vec3f(textureLoad(source_byte,edge(q),0).rgb)*(1./255.);
}
fn weight(d:i32)->f32 {
    switch d {case 1:{return 0.9382;}case 2:{return 0.7748;}case 3:{return 0.5633;}case 4:{return 0.3605;}case 5:{return 0.2030;}default:{return 0.1007;}}
}
fn filtered(xy:vec2i,vertical:bool)->vec3f {
    let amount=p.controls.x;let step=p.controls.y;let center=pixel(xy,vertical);let skin=mask_at(xy);
    let axis=select(vec2f(1.,0.),vec2f(0.,1.),vertical);let soft=amount<0.;
    let initial=select(max(skin,1e-4),1.,soft);var sum=center*initial;var norm=vec3f(initial);
    let taps=select(6,4,soft);
    for(var d=1;d<=taps;d++) {for(var sign=-1;sign<=1;sign+=2) {
        let pos=vec2f(xy)+axis*f32(sign*d)*step;let base=vec2i(floor(pos));let t=select(fract(pos.x),fract(pos.y),vertical);
        let next=base+select(vec2i(1,0),vec2i(0,1),vertical);
        let neighbor=mix(pixel(base,vertical),pixel(next,vertical),t);let coverage=mix(mask_at(base),mask_at(next),t);
        var w=vec3f(weight(d)*coverage);
        if soft {w=coverage*max(vec3f(0.),1.-abs(center-neighbor)*10.45);}
        sum=sum+w*neighbor;norm=norm+w;
    }}return sum/max(norm,vec3f(1e-4));
}
fn quant(v:vec3f)->vec3f {return round(clamp(v,vec3f(0.),vec3f(1.))*255.)*(1./255.);}
fn decode(v:vec3f)->vec3f {return select(pow((v+0.055)/1.055,vec3f(2.4)),v/12.92,v<=vec3f(0.04045));}
@compute @workgroup_size(8,8)
fn horizontal(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);var result=pixel(xy,false);
    if mask_at(xy)>0. {result=filtered(xy,false);}
    textureStore(byte_out,xy,vec4u(vec3u(round(clamp(result,vec3f(0.),vec3f(1.))*255.)),0u));
}
@compute @workgroup_size(8,8)
fn finish(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);let original_value=textureLoad(original,xy,0);let skin=mask_at(xy);
    if skin==0. {textureStore(linear_out,xy,original_value);return;}
    let source=pixel(xy,false);let amount=p.controls.x;let blurred=filtered(xy,true);var result=source;
    if amount<0. {result=mix(source,quant(blurred),skin*(-amount)*0.56);} else {
        let delta=source-blurred;let lum=dot(source,vec3f(0.299,0.587,0.114));let difference_luma=dot(delta,vec3f(0.299,0.587,0.114));
        let difference=0.55*difference_luma+0.45*delta;
        let positive=max(difference-0.001,vec3f(0.));let negative=max(-difference-0.002,vec3f(0.));
        let guard=exp(-(difference_luma*difference_luma)*(1./(0.095*0.095)));let high_guard=1.-0.45*lum*lum;
        // Native rounds byte normalization before the strict final add; do not contract it into the lift.
        let lift=clamp(amount*skin*guard*high_guard*(1.30*positive-0.08*negative),vec3f(-0.025),vec3f(0.095));result=fma(vec3f(textureLoad(source_byte,xy,0).rgb),vec3f(1./255.),vec3f(0.))+lift;
    }
    textureStore(linear_out,xy,vec4f(decode(quant(result))+max(original_value.rgb-1.,vec3f(0.)),original_value.a));
}
