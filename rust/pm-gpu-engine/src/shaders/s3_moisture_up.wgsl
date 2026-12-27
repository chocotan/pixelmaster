struct U {size:vec4u,ab:vec4u,cd:vec4u,canvas:vec4u,controls:vec4f}
struct Tables {luma:array<vec4i,14>,chroma:array<vec4i,14>,levels:array<vec4i,5>}
@group(0) @binding(12) var<storage,read> tables:Tables;
@group(0) @binding(0) var<storage,read> a:array<u32>;
@group(0) @binding(1) var<storage,read> b:array<u32>;
@group(0) @binding(2) var<storage,read> c:array<u32>;
@group(0) @binding(3) var<storage,read> d:array<u32>;
@group(0) @binding(4) var<storage,read> masks:array<u32>;
@group(0) @binding(6) var<storage,read_write> output_data:array<u32>;
@group(0) @binding(7) var<uniform> u:U;
@group(0) @binding(8) var original:texture_2d<f32>;
@group(0) @binding(9) var face_mask:texture_2d<f32>;
@group(0) @binding(10) var source_fields:texture_2d<f32>;
@group(0) @binding(11) var linear_out:texture_storage_2d<rgba16float,write>;
fn unpack(v:vec2u)->vec3i {return vec3i(bitcast<i32>(v.x<<16u)>>16,bitcast<i32>(v.x)>>16,bitcast<i32>(v.y<<16u)>>16);}
fn pack(v:vec3i)->vec2u {let p=bitcast<vec3u>(v)&vec3u(65535u);return vec2u(p.x|(p.y<<16u),p.z);}
fn low16(v:vec3i)->vec3i {return (v<<vec3u(16))>>vec3u(16);}
fn dims(which:u32)->vec2u {switch which {case 0u:{return u.ab.xy;}case 1u:{return u.ab.zw;}case 2u:{return u.cd.xy;}default:{return u.cd.zw;}}}
fn at(which:u32,q0:vec2i)->vec3i {let size=dims(which);let q=clamp(q0,vec2i(0),vec2i(size)-1);let i=(u32(q.y)*size.x+u32(q.x))*2u;
    switch which {case 0u:{return unpack(vec2u(a[i],a[i+1u]));}case 1u:{return unpack(vec2u(b[i],b[i+1u]));}case 2u:{return unpack(vec2u(c[i],c[i+1u]));}default:{return unpack(vec2u(d[i],d[i+1u]));}}
}
fn interpolate(which:u32,xy:vec2i)->vec3i {
    let q=xy>>vec2u(1);let size=vec2i(dims(which));let ox=(xy.x&1)!=0&&q.x+1<size.x;let oy=(xy.y&1)!=0&&q.y+1<size.y;
    var top=at(which,q);if ox {top=(top+at(which,q+vec2i(1,0))+vec3i(1))>>vec3u(1);}if !oy {return top;}
    var bottom=at(which,q+vec2i(0,1));if ox {bottom=(bottom+at(which,q+vec2i(1))+vec3i(1))>>vec3u(1);}return (top+bottom+vec3i(1))>>vec3u(1);
}
fn lookup(level:u32,bin:i32)->i32 {let i=level*11u+u32(clamp(bin,0,10));return tables.chroma[i/4u][i%4u];}
fn dh(v:i32,q:i32)->i32 {switch q {case 1:{return 0;}case 2:{return v>>3;}case 3:{return v>>2;}case 4:{return v>>1;}default:{return v;}}}
fn df(v:i32,q:i32)->i32 {switch q {case 1:{return v>>3;}case 2:{return v>>1;}case 3:{return v-(v>>2);}default:{return v;}}}
fn scale_step()->i32 {let s=i32(round(u.controls.w));if s>1 {return clamp(s,1,4);}let m=max(u.canvas.x,u.canvas.y);if m<=2560u {return 1;}return clamp(i32(round(f32(m)*(1./2048.))),2,4);}
fn reconstruct(source:vec3i,current:vec3i,next_original:vec3i,next_processed:vec3i,mask:vec3i,level:u32)->vec3i {
    let difference=next_processed-current;var delta=vec3i(df(difference.x,mask.x&7),dh(difference.y,mask.y),dh(difference.z,mask.z));
    if level+1u>=2u {let limit=lookup(level+1u,(current.x&65535)>>11);delta.y=clamp(delta.y,-limit,limit);delta.z=clamp(delta.z,-limit,limit);}
    var sy=tables.levels[level].x;
    let st=scale_step();
    if st>=3&&level>=1u {
        if level==1u {sy=20;} else if level==2u {sy=56;} else if level==3u {sy=80;}
    } else if st==2&&level>=1u {
        if level==1u {sy=28;} else if level==2u {sy=64;} else if level==3u {sy=84;}
    }
    if level<=1u {var shift=max((1-i32(level))-(next_processed.x>>11),0);if next_processed.x<0x800 {shift=6-i32(level);}sy=sy>>u32(shift);}
    let strength=vec3i(sy,tables.levels[level].z,tables.levels[level].z);
    let correction=((next_processed-(next_original+delta+current))+source)*(128-strength);
    var result=current+delta+((correction+vec3i(64))>>vec3u(7));result.x=max(result.x,0);return low16(result);
}
@compute @workgroup_size(8,8)
fn up(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=u.size.xy) {return;}let xy=vec2i(id.xy);let m=masks[id.y*u.size.x+id.x];let mask=vec3i(i32(m&255u),i32((m>>8u)&255u),i32((m>>16u)&255u));
    let value=reconstruct(at(0u,xy),at(1u,xy),interpolate(2u,xy),interpolate(3u,xy),mask,u.size.z);let p=pack(value);let index=(id.y*u.size.x+id.x)*2u;output_data[index]=p.x;output_data[index+1u]=p.y;
}
fn encode(v0:vec3f)->vec3f {let v=max(v0,vec3f(0.));return select(1.055*pow(v,vec3f(1./2.4))-0.055,v*12.92,v<=vec3f(0.0031308));}
fn decode(v:vec3f)->vec3f {return select(pow((v+0.055)/1.055,vec3f(2.4)),v/12.92,v<=vec3f(0.04045));}
// NVIDIA 615 crashes compiling a dynamic local const-array lookup here.
fn final_blend(bin:u32)->i32 {if bin==0u {return 64;}if bin==1u {return 80;}if bin==2u {return 96;}if bin==3u {return 112;}return 128;}
fn round17(v:i32)->i32 {return (v>>17)+((v>>16)&1);}
fn native_divide(n:vec2f,d:vec2f)->vec2f {let q=n/d;return q+fma(-q,d,n)/d;}
fn mask_at(xy:vec2i)->vec2f {
    var position=fma(textureLoad(source_fields,xy,0).rg,vec2f(textureDimensions(face_mask)),vec2f(0.))-0.5;
    let size=vec2i(textureDimensions(face_mask));
    // Only explicit OriginalCanvas projection (controls.z > 1.5) overrides source_fields.
    if u.controls.z>1.5 {position=native_divide(fma(vec2f(xy)+0.5,vec2f(size),vec2f(0.)),vec2f(u.canvas.xy))-0.5;}
    let base=clamp(vec2i(floor(position)),vec2i(0),size-1);let next=min(base+1,size-1);let f=clamp(fract(position),vec2f(0.),vec2f(1.));
    let p00=round(textureLoad(face_mask,base,0)*255.);let p10=round(textureLoad(face_mask,vec2i(next.x,base.y),0)*255.);let p01=round(textureLoad(face_mask,vec2i(base.x,next.y),0)*255.);let p11=round(textureLoad(face_mask,next,0)*255.);
    let m=((p00*(1.-f.x)+p10*f.x)*(1.-f.y)+(p01*(1.-f.x)+p11*f.x)*f.y)*(1./255.);return vec2f(m.r,m.b)*(1.-m.g);
}
@compute @workgroup_size(8,8)
fn finish(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=u.size.xy) {return;}let xy=vec2i(id.xy);let source=textureLoad(original,xy,0);let coverage=mask_at(xy);let degrees=u.controls.xy;
    let effective_mask=clamp(max(select(0.,coverage.x,degrees.x>0.),select(0.,coverage.y,degrees.y>0.)),0.,1.);
    var degree=0.;if effective_mask>1e-4 {let numerator=max(coverage.x*degrees.x,coverage.y*degrees.y);degree=clamp(native_divide(vec2f(numerator),vec2f(effective_mask)).x,0.,1.);}
    let mask_byte=i32(floor(effective_mask*255.+0.5));
    if degree<=0.0001||mask_byte<=0 {textureStore(linear_out,xy,source);return;}
    let original_ycc=at(0u,xy);let processed=reconstruct(original_ycc,original_ycc,interpolate(1u,xy),interpolate(2u,xy),vec3i(0),0u);
    let guide=at(1u,vec2i(xy.x>>1,xy.y>>1)).x;let bin=u32(clamp((guide&65535)>>11,0,10));
    let blend=final_blend(bin);var value=processed;
    if blend!=128 {value=original_ycc+(((processed-original_ycc)*blend+vec3i(64))>>vec3u(7));}
    let original_byte=vec3i(round(clamp(encode(source.rgb),vec3f(0.),vec3f(1.))*255.));
    // Preserve skin hue & chroma by applying the smoothed luminance delta proportionally to RGB.
    let dy=f32(value.x-original_ycc.x)*(1526./131072.);
    let orig_f=vec3f(original_byte);
    let y0=max(dot(orig_f,vec3f(0.299,0.587,0.114)),8.);
    let raw_r=clamp(orig_f/y0,vec3f(0.78),vec3f(1.26));
    let norm_r=max(dot(raw_r,vec3f(0.299,0.587,0.114)),1e-6);
    let rgb_f=clamp(orig_f+dy*(raw_r/norm_r),vec3f(0.),vec3f(255.));
    let inter=vec3i(clamp(round(mix(orig_f,rgb_f,degree)),vec3f(0.),vec3f(255.)));
    let mixed=((inter*mask_byte+original_byte*(255-mask_byte)+vec3i(127))/vec3i(255))&vec3i(255);
    textureStore(linear_out,xy,vec4f(decode(vec3f(mixed)*(1./255.))+max(source.rgb-1.,vec3f(0.)),source.a));
}
