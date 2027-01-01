struct U {size:vec4u,ab:vec4u,cd:vec4u,canvas:vec4u,controls:vec4f/*@window-fields*//*@end*/}
struct Tables {luma:array<vec4i,14>,chroma:array<vec4i,14>,levels:array<vec4i,5>}
@group(0) @binding(12) var<storage,read> tables:Tables;
@group(0) @binding(0) var<storage,read> a:array<u32>;
@group(0) @binding(1) var<storage,read> b:array<u32>;
@group(0) @binding(2) var<storage,read> c:array<u32>;
@group(0) @binding(3) var<storage,read> d:array<u32>;
@group(0) @binding(4) var<storage,read> masks:array<u32>;
@group(0) @binding(6) var<storage,read_write> output_data:array<u32>;
@group(0) @binding(7) var<uniform> u:U;
@group(0) @binding(8) /*@input-texture*/var original:texture_2d<f32>;/*@end*/
@group(0) @binding(9) var face_mask:texture_2d<f32>;
@group(0) @binding(13) var face_guard:texture_2d<f32>;
@group(0) @binding(10) var source_fields:texture_2d<f32>;
@group(0) @binding(11) /*@output-texture*/var linear_out:texture_storage_2d<rgba16float,write>;/*@end*/
/*@window-io*/
fn read_index(which:u32,q:vec2u,width:u32,words:u32)->u32 {return (q.y*width+q.x)*words;}
fn out_index(q:vec2u)->u32 {return q.y*u.size.x+q.x;}
/*@end*/
fn unpack(v:vec2u)->vec3i {return vec3i(bitcast<i32>(v.x<<16u)>>16,bitcast<i32>(v.x)>>16,bitcast<i32>(v.y<<16u)>>16);}
fn pack(v:vec3i)->vec2u {let p=bitcast<vec3u>(v)&vec3u(65535u);return vec2u(p.x|(p.y<<16u),p.z);}
fn low16(v:vec3i)->vec3i {return (v<<vec3u(16))>>vec3u(16);}
fn dims(which:u32)->vec2u {switch which {case 0u:{return u.ab.xy;}case 1u:{return u.ab.zw;}case 2u:{return u.cd.xy;}default:{return u.cd.zw;}}}
fn at(which:u32,q0:vec2i)->vec3i {let size=dims(which);let q=clamp(q0,vec2i(0),vec2i(size)-1);let i=read_index(which,vec2u(q),size.x,2u);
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
fn reconstruct(source:vec3i,current:vec3i,next_original:vec3i,next_processed:vec3i,mask:vec3i,level:u32)->vec3i {
    let difference=next_processed-current;var delta=vec3i(df(difference.x,mask.x&7),dh(difference.y,mask.y),dh(difference.z,mask.z));
    if level+1u>=2u {let limit=lookup(level+1u,(current.x&65535)>>11);delta.y=clamp(delta.y,-limit,limit);delta.z=clamp(delta.z,-limit,limit);}
    var sy=tables.levels[level].x;
    if level<=1u {var shift=max((1-i32(level))-(next_processed.x>>11),0);if next_processed.x<0x800 {shift=6-i32(level);}sy=sy>>u32(shift);}
    let strength=vec3i(sy,tables.levels[level].z,tables.levels[level].z);
    let correction=((next_processed-(next_original+delta+current))+source)*(128-strength);
    var result=current+delta+((correction+vec3i(64))>>vec3u(7));result.x=max(result.x,0);return low16(result);
}
@compute @workgroup_size(8,8)
fn up(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=u.size.xy) {return;}let xy=vec2i(id.xy);let m=masks[read_index(4u,id.xy,u.size.x,1u)];let mask=vec3i(i32(m&255u),i32((m>>8u)&255u),i32((m>>16u)&255u));
    let value=reconstruct(at(0u,xy),at(1u,xy),interpolate(2u,xy),interpolate(3u,xy),mask,u.size.z);let p=pack(value);let index=out_index(id.xy)*2u;output_data[index]=p.x;output_data[index+1u]=p.y;
}
fn encode(v0:vec3f)->vec3f {let v=max(v0,vec3f(0.));return select(1.055*pow(v,vec3f(1./2.4))-0.055,v*12.92,v<=vec3f(0.0031308));}
fn decode(v:vec3f)->vec3f {return select(pow((v+0.055)/1.055,vec3f(2.4)),v/12.92,v<=vec3f(0.04045));}
// NVIDIA 615 crashes compiling a dynamic local const-array lookup here.
fn final_blend(bin:u32)->i32 {if bin==0u {return 64;}if bin==1u {return 80;}if bin==2u {return 96;}if bin==3u {return 112;}return 128;}
fn round17(v:i32)->i32 {return (v>>17)+((v>>16)&1);}
fn native_divide(n:vec2f,d:vec2f)->vec2f {let q=n/d;return q+fma(-q,d,n)/d;}
// The face and body planes use the same proxy coordinates as the mask.
// Apply it before interpolation so a protected texel contributes no skin.
/*@mask-io*/
fn image_xy(xy:vec2i)->vec2i {return xy;}
fn mask_size()->vec2u {return textureDimensions(face_mask);}
fn guarded_mask(q:vec2i,xy:vec2i,tap:u32)->vec4f {
    var m=textureLoad(face_mask,q,0);
    // Keep the atlas's trusted interior (R >= 200) unchanged. Where the
    // atlas rejects skin, extend the parser's 1.2 exclusion into the soft
    // edge only. With no atlas both bindings alias and the margin is zero.
    let allowed=min(m.r,textureLoad(face_guard,q,0).r);
    let margin=min(m.r-allowed,max(200./255.-allowed,0.));
    m.r=max(allowed-0.2*margin,0.);
    // A secondary body plane removes hair, clothes and the traced face
    // outline. Cap only the uncertain fringe, preserving core strength.
    // The unused fourth lane retains the uncapped neck for face exclusion.
    // Raising the body slider must never enlarge the face mask.
    m.a=m.b;
    let h=textureDimensions(face_mask,0).y;
    if u.controls.y>0. && textureDimensions(face_guard).y==2u*h {
        let body=textureLoad(face_guard,q+vec2i(0,i32(h)),0);
        m.b=min(m.b,2.*body.r);
    }
    return m;
}
/*@end*/
fn mask_at(xy:vec2i)->vec2f {
    /*@mask-position*/
    var position=fma(textureLoad(source_fields,image_xy(xy),0).rg,vec2f(mask_size()),vec2f(0.))-0.5;
    let size=vec2i(mask_size());
    // Only explicit OriginalCanvas projection (controls.z > 1.5) overrides source_fields.
    if u.controls.z>1.5 {position=native_divide(fma(vec2f(xy)+0.5,vec2f(size),vec2f(0.)),vec2f(u.canvas.xy))-0.5;}
    let cell=vec2i(floor(position));let base=clamp(cell,vec2i(0),size-1);let next=clamp(cell+1,vec2i(0),size-1);let f=fract(position);
    /*@end*/
    let p00=round(guarded_mask(base,xy,0u)*255.);let p10=round(guarded_mask(vec2i(next.x,base.y),xy,1u)*255.);let p01=round(guarded_mask(vec2i(base.x,next.y),xy,2u)*255.);let p11=round(guarded_mask(next,xy,3u)*255.);
    let m=((p00*(1.-f.x)+p10*f.x)*(1.-f.y)+(p01*(1.-f.x)+p11*f.x)*f.y)*(1./255.);
    // Red includes the neck. Blue is the separately feathered body/neck mask.
    let face=max(m.r-max(1.2*m.g,m.a),0.);
    return vec2f(face,m.b*(1.-m.g));
}
fn moisture_rgb(original:vec3i,processed:vec3i,blend:i32)->vec3f {
    // Apply the shadow roll-off to all three signed planes before converting to RGB.
    let v=original+(((processed-original)*blend)>>vec3u(7));
    let y=0x5f6*v.x;
    let rgb=vec3i(round17(y+0x82c*v.y),round17(y-0x42a*v.y-0x204*v.z),round17(y+0xa54*v.z));
    return vec3f(clamp(rgb,vec3i(0),vec3i(255)));
}
@compute @workgroup_size(8,8)
fn finish(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=u.size.xy) {return;}
    // Masks and output remain in display coordinates. Only the signed
    // pyramid and its guide are indexed in the canonical source order.
    let transpose_grid=(u.size.w&4u)!=0u;
    let p=select(id.xy,id.yx,transpose_grid);
    let xy=vec2i(select(p,u.canvas.xy-1u-p,(vec2u(u.size.w)&vec2u(1,2))!=vec2u(0)));
    let phase=select(vec2u(0),u.canvas.zw,u.size.w!=0u);
    let grid=vec2i(id.xy+select(phase,phase.yx,transpose_grid));
    let source=textureLoad(original,image_xy(xy),0);let coverage=mask_at(xy);let degrees=u.controls.xy;
    let effective_mask=clamp(max(select(0.,coverage.x,degrees.x>0.),select(0.,coverage.y,degrees.y>0.)),0.,1.);
    var degree=0.;if effective_mask>1e-4 {let numerator=max(coverage.x*degrees.x,coverage.y*degrees.y);degree=clamp(native_divide(vec2f(numerator),vec2f(effective_mask)).x,0.,1.);}
    let mask_byte=i32(floor(effective_mask*255.+0.5));
    if degree<=0.0001||mask_byte<=0 {textureStore(linear_out,image_xy(xy),source);return;}
    let original_ycc=at(0u,grid);let processed=reconstruct(original_ycc,original_ycc,interpolate(1u,grid),interpolate(2u,grid),vec3i(0),0u);
    let guide=at(1u,vec2i(grid.x>>1,grid.y>>1)).x;let bin=u32(clamp((guide&65535)>>11,0,10));
    let blend=final_blend(bin);
    /*@original-byte*/let original_byte=vec3i(round(clamp(encode(source.rgb),vec3f(0.),vec3f(1.))*255.));/*@end*/
    let orig_f=vec3f(original_byte);
    // Both sliders use the same filtered Y/C1/C2 target. Their independent
    // coverages and strengths above keep the neck from being processed twice.
    let rgb_f=moisture_rgb(original_ycc,processed,blend);
    let inter=vec3i(clamp(round(mix(orig_f,rgb_f,degree)),vec3f(0.),vec3f(255.)));
    let mixed=((inter*mask_byte+original_byte*(255-mask_byte)+vec3i(127))/vec3i(255))&vec3i(255);
    /*@output-value*/textureStore(linear_out,image_xy(xy),vec4f(decode(vec3f(mixed)*(1./255.))+max(source.rgb-1.,vec3f(0.)),source.a));/*@end*/
}
