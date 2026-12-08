// portrait.h post_u8: skin_sharpness::simple_gauss + enhance, negative blur mix.
struct Params {size:vec4u,controls:vec4f,reserved:array<vec4u,2>}
@group(0) @binding(0) var original:texture_2d<f32>;
@group(0) @binding(4) var source_byte:texture_2d<u32>;
@group(0) @binding(5) var masks:texture_2d<u32>;
@group(0) @binding(12) var linear_out:texture_storage_2d<rgba16float,write>;
@group(0) @binding(13) var<uniform> p:Params;
fn edge(q:vec2i)->vec2i {return clamp(q,vec2i(0),vec2i(p.size.xy)-1);}
fn sample_byte(position:vec2f)->vec3f {
    let base=vec2i(floor(position));let t=fract(position);
    let a=vec3f(textureLoad(source_byte,edge(base),0).rgb);let b=vec3f(textureLoad(source_byte,edge(base+vec2i(1,0)),0).rgb);
    let c=vec3f(textureLoad(source_byte,edge(base+vec2i(0,1)),0).rgb);let d=vec3f(textureLoad(source_byte,edge(base+vec2i(1)),0).rgb);
    return mix(mix(a,b,t.x),mix(c,d,t.x),t.y)*(1./255.);
}
fn decode(v:vec3f)->vec3f {return select(pow((v+0.055)/1.055,vec3f(2.4)),v/12.92,v<=vec3f(0.04045));}
@compute @workgroup_size(8,8)
fn finish(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);let original_value=textureLoad(original,xy,0);let m=textureLoad(masks,xy,0).rg;
    if max(m.x,m.y)==0u {textureStore(linear_out,xy,original_value);return;}
    let mask=f32(max(m.x,m.y))*(1./255.);let amount=p.controls.x;let radius=p.controls.y;let pos=vec2f(xy);
    let center=vec3f(textureLoad(source_byte,xy,0).rgb)*(1./255.);
    var blur=center*0.25;
    blur=blur+sample_byte(pos+vec2f(-radius,0.))*0.125;
    blur=blur+sample_byte(pos+vec2f(radius,0.))*0.125;
    blur=blur+sample_byte(pos+vec2f(0.,-radius))*0.125;
    blur=blur+sample_byte(pos+vec2f(0.,radius))*0.125;
    blur=blur+sample_byte(pos+vec2f(radius,radius))*0.0625;
    blur=blur+sample_byte(pos+vec2f(-radius,-radius))*0.0625;
    blur=blur+sample_byte(pos+vec2f(-radius,radius))*0.0625;
    blur=blur+sample_byte(pos+vec2f(radius,-radius))*0.0625;
    var result=center;
    if amount>0. {
        let diff=center-blur;let negative=max(-diff-0.0025,vec3f(0.));let positive=max(diff-0.0025,vec3f(0.));
        let reference=clamp(center+4.68*(positive-negative),vec3f(0.),vec3f(1.));let degree=amount*mask;
        result=center*(1.-degree)+reference*degree;
    } else {result=mix(center,blur,clamp(-amount,0.,1.)*mask);}
    result=round(clamp(result,vec3f(0.),vec3f(1.))*255.)*(1./255.);
    textureStore(linear_out,xy,vec4f(decode(result)+max(original_value.rgb-1.,vec3f(0.)),original_value.a));
}
