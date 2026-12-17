fn compare_swap(values:ptr<function,array<i32,8>>,a:u32,b:u32) {
    let va=(*values)[a];let vb=(*values)[b];(*values)[a]=min(va,vb);(*values)[b]=max(va,vb);
}
fn grayscale(xy:vec2i)->u32 {let v=vec3u(byte_color(pixel(xy)));return (v.r*9798u+v.g*19235u+v.b*3735u+16384u)>>15u;}
fn catchlight_raw(xy:vec2i)->f32 {
    let uv=textureLoad(geometry,xy,0).xy;
    if p.eyes.x<=0. || semantic(uv,PM_SEM_IRIS)*mask(uv,PM_FACE_MASK_PROTECTION,false)<=0.05 {return 0.;}
    let g=i32(grayscale(xy));let size=textureDimensions(source);
    let ms=i32(clamp(round(clamp(f32(min(size.x,size.y))/720.,1.,6.)),1.,5.));
    let offsets=array<vec2i,8>(vec2i(1,0),vec2i(-1,0),vec2i(0,1),vec2i(0,-1),vec2i(1,1),vec2i(-1,1),vec2i(1,-1),vec2i(-1,-1));
    let cardinal=array<i32,4>(2,4,7,11);let diagonal=array<i32,4>(1,3,5,8);var rays:array<i32,8>;
    for(var d=0u;d<8u;d++) {var value=g;for(var r=0u;r<4u;r++) {value=min(value,i32(grayscale(xy+offsets[d]*select(diagonal[r],cardinal[r],d<4u)*ms)));}rays[d]=value;}
    // Same compare/swap network and index 5 as the actual production helper.
    compare_swap(&rays,0u,1u);compare_swap(&rays,2u,3u);compare_swap(&rays,4u,5u);compare_swap(&rays,6u,7u);
    compare_swap(&rays,0u,2u);compare_swap(&rays,1u,3u);compare_swap(&rays,4u,6u);compare_swap(&rays,5u,7u);
    compare_swap(&rays,1u,2u);compare_swap(&rays,5u,6u);
    compare_swap(&rays,0u,4u);compare_swap(&rays,1u,5u);compare_swap(&rays,2u,6u);compare_swap(&rays,3u,7u);
    compare_swap(&rays,2u,4u);compare_swap(&rays,3u,5u);
    compare_swap(&rays,1u,2u);compare_swap(&rays,3u,4u);compare_swap(&rays,5u,6u);
    return clamp((f32(g-rays[5])-18.)/28.,0.,1.)*smooth_unit((dot(pixel(xy),PM_REC601_LUMA)-0.32)/0.18);
}
@compute @workgroup_size(8,8)
fn detect(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=textureDimensions(scratch_out)) {return;}
    textureStore(scratch_out,vec2i(id.xy),vec4u(u32(round(clamp(catchlight_raw(vec2i(id.xy)),0.,1.)*255.)),0u,0u,0u));
}
@compute @workgroup_size(8,8)
fn feather_h(@builtin(global_invocation_id) id:vec3u) {
    let size=textureDimensions(scratch_out);if any(id.xy>=size) {return;}
    let step=i32(clamp(round(f32(min(size.x,size.y))/1024.),1.,3.));
    var total=0.;
    for(var d=-3;d<=3;d++) {let value=textureLoad(catchlight,clamp(vec2i(id.xy)+vec2i(d*step,0),vec2i(0),vec2i(size)-1),0).r;total+=textureLoad(curves,vec2i(i32(value),1),0)[u32(3-abs(d))];}
    textureStore(scratch_out,vec2i(id.xy),vec4u(u32(round(clamp(total,0.,255.))),0u,0u,0u));
}
fn high_mask(xy:vec2i)->f32 {
    let size=textureDimensions(source);let step=i32(clamp(round(f32(min(size.x,size.y))/1024.),1.,3.));
    var total=0.;
    for(var d=-3;d<=3;d++) {let value=textureLoad(catchlight,clamp(xy+vec2i(0,d*step),vec2i(0),vec2i(size)-1),0).r;total+=textureLoad(curves,vec2i(i32(value),1),0)[u32(3-abs(d))];}
    return clamp(total/255.,0.,1.);
}
fn brighten(rgb:vec3f,xy:vec2i,uv:vec2f)->vec3f {
    if p.eyes.x<=0. {return rgb;}
    let selected=mask(uv,PM_FACE_MASK_PROTECTION,false);let pupil=clamp(semantic(uv,PM_SEM_IRIS)*selected,0.,1.);
    let eye=clamp(max(semantic(uv,PM_SEM_EYES),max(semantic(uv,PM_SEM_EYE_WHITE),semantic(uv,PM_SEM_IRIS)))*selected,0.,1.);
    if eye<=0.05 {return rgb;}
    let white=curve(rgb,0u);let other=curve(rgb,1u);let highlight=curve(rgb,2u);
    let radius=clamp(f32(min(textureDimensions(source).x,textureDimensions(source).y))/720.,1.,6.);
    let offsets=array<vec2f,8>(vec2f(-1,0),vec2f(1,0),vec2f(0,-1),vec2f(0,1),vec2f(1,1),vec2f(-1,-1),vec2f(-1,1),vec2f(1,-1));
    var blur=0.25*rgb;
    for(var i=0u;i<8u;i++) {blur+=select(0.0625,0.125,i<4u)*pixel_bilinear(vec2f(xy)+offsets[i]*radius);}
    let d=rgb-blur;let sharp=clamp(other+2.11*(max(d-13./255.,vec3f(0.))-max(-d-13./255.,vec3f(0.))),vec3f(0.),vec3f(1.));
    var other_color=other;if p.eyes.w>0. {other_color=mix_rgb(other,sharp,0.66*p.eyes.w);other_color=mix_rgb(rgb,other_color,0.85*p.eyes.w);}else {other_color=rgb;}
    let hi=select(0.,high_mask(xy),pupil>=0.5);var high_color=rgb;
    if hi>0. && p.eyes.z>0. {high_color=clamp(mix_rgb(rgb,highlight,1.79*p.eyes.z),vec3f(0.),vec3f(1.));}
    let before=mix_rgb(other_color,high_color,hi);let sat=sample_lut(before,pupil_sat);
    let sat_alpha=0.51*max(p.eyes.w,select(0.,0.5,p.eyes.z>0.));var pupil_color=mix_rgb(before,sat,sat_alpha);
    if pupil<=0. || (p.eyes.w<=0. && p.eyes.z<=0.) {pupil_color=rgb;}
    return mix_rgb(rgb,mix_rgb(mix_rgb(rgb,white,p.eyes.y),pupil_color,pupil),p.eyes.x*eye);
}
fn geometry_uv(xy:vec2i)->vec2f {return textureLoad(geometry,clamp(xy,vec2i(0),vec2i(textureDimensions(source))-1),0).xy;}
fn sclera_prob(uv:vec2f)->f32 {
    let iris=semantic(uv,PM_SEM_IRIS);
    if iris>=0.35 {return 0.;}
    return clamp(semantic(uv,PM_SEM_EYE_WHITE)*(1.-iris*(1./0.35))*mask(uv,PM_FACE_MASK_PROTECTION,false),0.,1.);
}
fn remove_red(rgb:vec3f,xy:vec2i,uv:vec2f)->vec3f {
    if p.face.x<=0. {return rgb;}
    let iris=semantic(uv,PM_SEM_IRIS);
    if iris>=0.35 {return rgb;}
    let sclera=sclera_prob(uv);
    if sclera<=0.001 {return rgb;}
    let size=textureDimensions(source);let rad=i32(clamp(round(f32(min(size.x,size.y))/240.),2.,12.));
    let r1=max(1,rad/2);
    var offsets=array<vec2i,8>(vec2i(-1,0),vec2i(1,0),vec2i(0,-1),vec2i(0,1),vec2i(-1,-1),vec2i(1,-1),vec2i(-1,1),vec2i(1,1));
    var clean_rgb=vec3f(0.);var clean_rg=0.;var clean_w=0.;
    for(var ring=0;ring<2;ring++) {
        let rr=select(rad,r1,ring==0);
        for(var i=0u;i<8u;i++) {
            let q=xy+offsets[i]*rr;let qs=sclera_prob(geometry_uv(q));
            if qs<=0.02 {continue;}
            let n=pixel(q);let nex=max((n.r-n.g)-0.48*max(n.g-n.b,0.),0.);
            let w=qs/(1.+(nex*18.)*(nex*18.));clean_rgb+=n*w;clean_rg+=max(n.r-n.g,0.)*w;clean_w+=w;
        }
    }
    let conf=clamp(clean_w*0.35,0.,1.);var c1=rgb;
    if conf>0.01 {
        let ref_rgb=clean_rgb/max(clean_w,1e-4);let ref_rg=max(ref_rgb.r-ref_rgb.g,0.);
        let vein_red=max((rgb.r-rgb.g)-ref_rg-0.012,0.);
        c1=clamp(rgb+vein_red*0.88*conf*vec3f(-0.701,0.299,0.299),vec3f(0.),vec3f(1.));
        let heal=smooth_unit((vein_red-0.02)/0.06)*smooth_unit((dot(ref_rgb-c1,PM_REC601_LUMA)-0.015)/0.06)*conf*0.55;
        c1=mix_rgb(c1,ref_rgb,heal);
    }
    let warm_allow=clamp(0.45*max(c1.g-c1.b,0.),0.,0.032)+0.005;
    let pink_ex=max((c1.r-c1.g)-warm_allow,0.);
    let c2=clamp(c1+pink_ex*0.72*vec3f(-0.701,0.299,0.299),vec3f(0.),vec3f(1.));
    return mix_rgb(rgb,c2,clamp(p.face.x*sclera,0.,1.));
}
