struct Params {
    teeth:vec4f,eyes:vec4f,face:vec4f,eye:vec4f,lip:vec4f,
    face_mask:vec4u,semantic_mask:vec4u,flags:vec4u,pose:array<vec4f,8>,lut_offsets:array<vec4u,3>,
}
@group(0) @binding(0) var source:texture_2d<f32>;
@group(0) @binding(1) var output:texture_storage_2d<rgba16float,write>;
@group(0) @binding(2) var geometry:texture_2d<f32>;
@group(0) @binding(3) var<uniform> p:Params;
@group(0) @binding(4) var<storage,read> face_bytes:array<u32>;
@group(0) @binding(5) var<storage,read> semantic_bytes:array<u32>;
@group(0) @binding(6) var curves:texture_2d<f32>;
@group(0) @binding(7) var contour:texture_2d_array<f32>;
@group(0) @binding(8) var catchlight:texture_2d<u32>;
@group(0) @binding(10) var<storage,read> lut_bytes:array<u32>;
const teeth_white=0u;const teeth_bright=1u;const pupil_sat=2u;const brow=3u;
const eye_enhance=4u;const eye_sat=5u;const eye_luma=6u;
const lip_enhance=7u;const lip_sat=8u;const lip_luma=9u;
@group(0) @binding(20) var scratch_out:texture_storage_2d<rgba8uint,write>;
fn clean(v:vec3f)->vec3f {return select(vec3f(0.),v,abs(v)<=vec3f(65504.));}
fn gamma(v0:vec3f)->vec3f {
    let v=max(clean(v0),vec3f(0.));
    return clamp(select(1.055*pow(v,vec3f(1./2.4))-0.055,v*12.92,v<=vec3f(0.0031308)),vec3f(0.),vec3f(1.));
}
fn linear(v:vec3f)->vec3f {return select(pow((v+0.055)/1.055,vec3f(2.4)),v/12.92,v<=vec3f(0.04045));}
fn input_display(v:vec3f)->vec3f {return gamma(v);}
fn output_rgb(rgb:vec3f,original:vec3f)->vec3f {
    let value=linear(clamp(clean(rgb),vec3f(0.),vec3f(1.)))+max(original-1.,vec3f(0.));
    return max(clean(value),vec3f(0.));
}
fn mix_rgb(a:vec3f,b:vec3f,t:f32)->vec3f {return a*(1.-t)+b*t;}
fn lerp_rgb(a:vec3f,b:vec3f,t:f32)->vec3f {return a+(b-a)*t;}
fn smooth_unit(x:f32)->f32 {let v=clamp(x,0.,1.);return v*v*(3.-2.*v);}
fn pixel(xy:vec2i)->vec3f {return input_display(textureLoad(source,clamp(xy,vec2i(0),vec2i(textureDimensions(source))-1),0).rgb);}
fn pixel_bilinear(xy:vec2f)->vec3f {
    let b=vec2i(floor(xy));let f=xy-floor(xy);
    return lerp_rgb(lerp_rgb(pixel(b),pixel(b+vec2i(1,0)),f.x),lerp_rgb(pixel(b+vec2i(0,1)),pixel(b+1),f.x),f.y);
}
fn byte_at(xy:vec2i,ch:u32,semantic:bool)->f32 {
    let info=select(p.face_mask,p.semantic_mask,semantic);if ch>=info.z {return 0.;}
    let at=vec2u(clamp(xy,vec2i(0),vec2i(info.xy)-1));let index=(at.y*info.x+at.x)*info.z+ch;
    var word=0u;if semantic {word=semantic_bytes[index/4u];} else {word=face_bytes[index/4u];}
    return f32((word>>((index%4u)*8u))&255u);
}
fn mask(uv:vec2f,ch:u32,semantic:bool)->f32 {
    if semantic && p.semantic_mask.w==0u {return 0.;}
    let info=select(p.face_mask,p.semantic_mask,semantic);let pos=uv*vec2f(info.xy)-0.5;let b=vec2i(floor(pos));let f=pos-floor(pos);
    let a=byte_at(b,ch,semantic);let c=byte_at(b+vec2i(0,1),ch,semantic);
    let top=a+(byte_at(b+vec2i(1,0),ch,semantic)-a)*f.x;
    let bottom=c+(byte_at(b+1,ch,semantic)-c)*f.x;
    return clamp((top+(bottom-top)*f.y)/255.,0.,1.);
}
fn active_slot_mask()->u32 {
    return select(select(p.flags.z&PM_MAKEUP_SLOT_MASK_ALL_BITS,0u,p.flags.z==PM_MAKEUP_SLOT_MASK_NONE),PM_MAKEUP_SLOT_MASK_ALL_BITS,p.flags.z==PM_MAKEUP_SLOT_MASK_ALL);
}
fn slot_enabled(slot:u32)->bool {return (active_slot_mask()&(1u<<slot))!=0u;}
fn semantic(uv:vec2f,ch:u32)->f32 {
    let m=active_slot_mask();
    var out=0.;
    if (m&1u)!=0u {out=max(out,mask(uv,ch,true));}
    if (m&2u)!=0u {out=max(out,mask(uv,ch+PM_SEMANTICS_PER_SLOT,true));}
    if (m&4u)!=0u {out=max(out,mask(uv,ch+2u*PM_SEMANTICS_PER_SLOT,true));}
    if (m&8u)!=0u {out=max(out,mask(uv,ch+3u*PM_SEMANTICS_PER_SLOT,true));}
    return out;
}
fn lut_texel(table:u32,xy:vec2i)->vec3f {
    let cell=vec2u(clamp(xy,vec2i(0),vec2i(511)));
    let offset=p.lut_offsets[table/4u][table%4u]+(cell.y*512u+cell.x)*3u;var rgb=vec3f(0.);
    for(var c=0u;c<3u;c++) {let i=offset+c;rgb[c]=f32((lut_bytes[i/4u]>>((i%4u)*8u))&255u)*(1./255.);}return rgb;
}
fn lut_plane(rgb:vec3f,table:u32,slice:i32)->vec3f {
    let pos=clamp(vec2f(vec2i((slice%8)*64,(slice/8)*64))+rgb.rg*63.,vec2f(0.),vec2f(511.));
    let b=vec2i(floor(pos));let f=pos-floor(pos);
    return lerp_rgb(lerp_rgb(lut_texel(table,b),lut_texel(table,b+vec2i(1,0)),f.x),lerp_rgb(lut_texel(table,b+vec2i(0,1)),lut_texel(table,b+1),f.x),f.y);
}
fn sample_lut(rgb:vec3f,table:u32)->vec3f {
    // Native silkworm can exceed 1 before cosmetics. Preserve its atlas tile
    // crossing and global clamp; clamping RGB to a cube changes those colors.
    let z=rgb.b*63.;return lerp_rgb(lut_plane(rgb,table,i32(floor(z))),lut_plane(rgb,table,i32(ceil(z))),z-floor(z));
}
fn apply_lut(rgb:vec3f,table:u32,coverage:f32,degree:f32)->vec3f {
    let alpha=coverage*degree;if alpha<=0.001 {return rgb;}return lerp_rgb(rgb,sample_lut(rgb,table),alpha);
}
fn curve(v:vec3f,ch:u32)->vec3f {
    let pos=clamp(v*256.-0.5,vec3f(0.),vec3f(255.));let b=vec3i(floor(pos));var out=vec3f(0.);
    for(var i=0u;i<3u;i++) {let a=textureLoad(curves,vec2i(b[i],0),0)[ch];let c=textureLoad(curves,vec2i(min(b[i]+1,255),0),0)[ch];out[i]=a+(c-a)*(pos[i]-floor(pos[i]));}return out;
}
fn softlight(base:vec3f,s:f32)->vec3f {
    let b=clamp(base,vec3f(0.),vec3f(1.));let blend=clamp(s,0.,1.);
    return clamp(select(sqrt(b)*(2.*blend-1.)+2.*b*(1.-blend),2.*b*blend+b*b*(1.-2.*blend),blend<0.5),vec3f(0.),vec3f(1.));
}
fn byte_color(v:vec3f)->vec3f {return round(clamp(v,vec3f(0.),vec3f(1.))*255.);}
