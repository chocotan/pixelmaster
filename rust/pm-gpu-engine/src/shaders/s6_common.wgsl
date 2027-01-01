struct Params {
    teeth:vec4f,eyes:vec4f,face:vec4f,eye:vec4f,lip:vec4f,
    face_mask:vec4u,semantic_mask:vec4u,flags:vec4u,pose:array<vec4f,PM_PERSON_SLOTS*2u>,lut_offsets:array<vec4u,3>,
    eye_hl:vec4u,eye_rects:array<vec4f,PM_PERSON_SLOTS*2u>,eye_owners:array<vec4u,(PM_PERSON_SLOTS*2u+3u)/4u>,
}
@group(0) @binding(0) var source:texture_2d<f32>;
@group(0) @binding(2) var geometry:texture_2d<f32>;
@group(0) @binding(3) var<uniform> p:Params;
@group(0) @binding(4) var<storage,read> face_bytes:array<u32>;
@group(0) @binding(5) var<storage,read> semantic_bytes:array<u32>;
@group(0) @binding(6) var curves:texture_2d<f32>;
@group(0) @binding(7) var contour:texture_2d_array<f32>;
@group(0) @binding(9) var<storage,read> eye_hl_bytes:array<u32>;
@group(0) @binding(10) var<storage,read> lut_bytes:array<u32>;
const teeth_white=0u;const teeth_bright=1u;const pupil_sat=2u;const brow=3u;
const eye_enhance=4u;const eye_sat=5u;const eye_luma=6u;
const lip_enhance=7u;const lip_sat=8u;const lip_luma=9u;
fn clean(v:vec3f)->vec3f {return select(vec3f(0.),v,abs(v)<=vec3f(65504.));}
fn gamma(v0:vec3f)->vec3f {
    let v=max(clean(v0),vec3f(0.));
    return clamp(select(1.055*pow(v,vec3f(1./2.4))-0.055,v*12.92,v<=vec3f(0.0031308)),vec3f(0.),vec3f(1.));
}
fn linear(v:vec3f)->vec3f {return select(pow((v+0.055)/1.055,vec3f(2.4)),v/12.92,v<=vec3f(0.04045));}
/*@s6-domain*/
@group(0) @binding(1) var output:texture_storage_2d<rgba16float,write>;
fn input_display(v:vec3f)->vec3f {return gamma(v);}
fn output_rgb(rgb:vec3f,original:vec3f)->vec3f {
    let value=linear(clamp(clean(rgb),vec3f(0.),vec3f(1.)))+max(original-1.,vec3f(0.));
    return max(clean(value),vec3f(0.));
}
/*@end*/
/*@s6-addressing*/
fn canvas_size()->vec2u {return textureDimensions(source);}
fn canvas_xy(id:vec2u)->vec2i {return vec2i(id);}
fn source_xy(xy:vec2i)->vec2i {return clamp(xy,vec2i(0),vec2i(canvas_size())-1);}
/*@end*/
fn mix_rgb(a:vec3f,b:vec3f,t:f32)->vec3f {return a*(1.-t)+b*t;}
fn lerp_rgb(a:vec3f,b:vec3f,t:f32)->vec3f {return a+(b-a)*t;}
fn smooth_unit(x:f32)->f32 {let v=clamp(x,0.,1.);return v*v*(3.-2.*v);}
fn pixel(xy:vec2i)->vec3f {return input_display(textureLoad(source,source_xy(xy),0).rgb);}
fn pixel_bilinear(xy:vec2f)->vec3f {
    let b=vec2i(floor(xy));let f=xy-floor(xy);
    return lerp_rgb(lerp_rgb(pixel(b),pixel(b+vec2i(1,0)),f.x),lerp_rgb(pixel(b+vec2i(0,1)),pixel(b+1),f.x),f.y);
}
fn byte_at(xy:vec2i,ch:u32,semantic:bool)->f32 {
    let info=select(p.face_mask,p.semantic_mask,semantic);
    let at=vec2u(clamp(xy,vec2i(0),vec2i(info.xy)-1));
    if semantic && info.z==69u {return sparse_byte(at,ch);}
    if ch>=info.z {return 0.;}
    let index=(at.y*info.x+at.x)*info.z+ch;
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
fn slot_count()->u32 {
    if p.semantic_mask.z==69u {return semantic_bytes[1u];}
    return p.semantic_mask.z/PM_SEMANTICS_PER_SLOT;
}
fn slot_enabled(slot:u32)->bool {
    if slot>=slot_count() {return false;}
    let word=select(p.flags.z,p.flags.w,slot>=32u);
    return all(p.flags.zw==vec2u(0u)) || (word&(1u<<(slot%32u)))!=0u;
}
fn semantic(uv:vec2f,ch:u32)->f32 {
    var out=0.;
    for(var i=0u;i<slot_count();i++) {
        if slot_enabled(i) {out=max(out,mask(uv,i*PM_SEMANTICS_PER_SLOT+ch,true));}
    }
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
    // Manual bilinear texel coordinates already account for the half-texel center.
    let z=rgb.b*63.;return lerp_rgb(lut_plane(rgb,table,i32(floor(z))),lut_plane(rgb,table,i32(ceil(z))),z-floor(z));
}
fn makeup_lut(b:vec3f,table:u32,degree:f32,mask1:f32,mask2:f32)->vec3f {
    let coverage=mask1*mask2;
    if coverage==0. || degree==0. {return b;}
    let d=sample_lut(b,table);
    return mix(b,clamp(b+(d-b)*degree,vec3f(0.),vec3f(1.)),coverage);
}
// Retain the independent teeth pass threshold.
fn apply_lut(rgb:vec3f,table:u32,coverage:f32,degree:f32)->vec3f {
    let alpha=coverage*degree;if alpha<=0.001 {return rgb;}return lerp_rgb(rgb,sample_lut(rgb,table),alpha);
}
fn curve(v:vec3f,ch:u32)->vec3f {
    let pos=clamp(v*256.-0.5,vec3f(0.),vec3f(255.));let b=vec3i(floor(pos));var out=vec3f(0.);
    for(var i=0u;i<3u;i++) {let a=textureLoad(curves,vec2i(b[i],0),0)[ch];let c=textureLoad(curves,vec2i(min(b[i]+1,255),0),0)[ch];out[i]=a+(c-a)*(pos[i]-floor(pos[i]));}return out;
}
fn softlight(b:vec3f,s:vec3f,m:f32)->vec3f {
    if m<=0.01 || all(s==vec3f(0.5)) {return b;}
    let low=2.*b*s+b*b*(1.-2.*s);
    let high=sqrt(b)*(2.*s-1.)+2.*b*(1.-s);
    let blended=select(high,low,s<vec3f(0.5));
    return select(mix(b,blended,m),b,s==vec3f(0.5));
}
fn byte_color(v:vec3f)->vec3f {return round(clamp(v,vec3f(0.),vec3f(1.))*255.);}

// ROI1: header (magic, owner count, extent), five words per owner, background, ROI bytes.
fn sparse_byte(at:vec2u,ch:u32)->f32 {
    let owner=ch/17u;
    let count=semantic_bytes[1u];
    if owner>=count {return 0.;}
    var index=16u+count*20u+at.y*semantic_bytes[2u]+at.x;
    if ch!=11u {
        let d=4u+owner*5u;
        let lo=vec2u(semantic_bytes[d],semantic_bytes[d+1u]);
        let hi=vec2u(semantic_bytes[d+2u],semantic_bytes[d+3u]);
        if any(at<lo) || any(at>=hi) {return 0.;}
        index=semantic_bytes[d+4u]+((at.y-lo.y)*(hi.x-lo.x)+at.x-lo.x)*17u+ch%17u;
    }
    return f32((semantic_bytes[index/4u]>>((index%4u)*8u))&255u);
}
