// `eye_bright` (亮眼): per-eye sclera/iris curve enhancement with unsharp mask and 3D saturation LUT.
// Per-eye 200x200 RGBA8 ROI masks (R=catchlight, G=aperture feather, B=radial pupil disc, A=gate)
// are sampled through source-normalized ROI rectangles so preview and tiled export match.
fn eye_roi_texel(layer:u32,xy:vec2i)->vec4f {
    let c=vec2u(clamp(xy,vec2i(0),vec2i(199)));
    return unpack4x8unorm(eye_hl_bytes[layer*40000u+c.y*200u+c.x]);
}
fn eye_roi(uv:vec2f)->vec4f {
    var best=vec4f(0.);
    for(var i=0u;i<min(p.eye_hl.x,PM_PERSON_SLOTS*2u);i++) {
        if !slot_enabled(p.eye_owners[i/4u][i%4u]) {continue;}
        let r=p.eye_rects[i];
        if uv.x<r.x || uv.y<r.y || uv.x>=r.z || uv.y>=r.w {continue;}
        let pos=(uv-r.xy)/(r.zw-r.xy)*200.-0.5;
        let b=vec2i(floor(pos));let f=pos-floor(pos);
        let top=mix(eye_roi_texel(i,b),eye_roi_texel(i,b+vec2i(1,0)),f.x);
        let bottom=mix(eye_roi_texel(i,b+vec2i(0,1)),eye_roi_texel(i,b+vec2i(1,1)),f.x);
        best=max(best,mix(top,bottom,f.y));
    }
    return best;
}
fn geometry_uv(xy:vec2i)->vec2f {return textureLoad(geometry,clamp(xy,vec2i(0),vec2i(textureDimensions(source))-1),0).xy;}
fn brighten(rgb:vec3f,xy:vec2i,uv:vec2f)->vec3f {
    if p.eyes.x<=0. {return rgb;}
    // Sclera and iris partition the eye aperture: their sum avoids a limbal-ring dip,
    // while the per-eye ROI supplies smooth aperture feathering, pupil disc, and catchlight.
    let sclera=semantic(uv,PM_SEM_EYE_WHITE);let iris=semantic(uv,PM_SEM_IRIS);
    let sem_eye=clamp(max(semantic(uv,PM_SEM_EYES),sclera+iris),0.,1.);
    var eye=sem_eye;var pupil=clamp(iris/max(sem_eye,1e-4),0.,1.);var hi_raw=0.;
    if p.eye_hl.x>0u {
        if sem_eye<=0. {return rgb;}
        let roi=eye_roi(uv);
        if roi.a<=0.05 {return rgb;}
        eye=sem_eye*roi.g;
        pupil=min(roi.b,clamp(iris*1.35,0.,1.));
        hi_raw=roi.r;
    } else if eye<=0.05 {return rgb;}
    let strength=p.eyes.x*eye;
    let hi=select(0.,hi_raw,pupil>=0.5 && p.eyes.z>0.);
    let has_pupil=pupil>0. && (p.eyes.w>0. || hi>0.);
    if strength<=0. || (!has_pupil && (p.eyes.y<=0. || pupil>=1.)) {return rgb;}
    let white=curve(rgb,0u);let other=curve(rgb,1u);let highlight=curve(rgb,2u);
    let dims=vec2i(textureDimensions(source));
    let du=length(geometry_uv(xy+select(vec2i(1,0),vec2i(-1,0),xy.x+1>=dims.x))-uv);
    let dv=length(geometry_uv(xy+select(vec2i(0,1),vec2i(0,-1),xy.y+1>=dims.y))-uv);
    let canvas_min=select(f32(min(dims.x,dims.y)),min(1./du,1./dv),du>1e-6 && dv>1e-6);
    let radius=clamp(canvas_min/360.,1.5,8.);
    let offsets=array<vec2f,8>(vec2f(-1,0),vec2f(1,0),vec2f(0,-1),vec2f(0,1),vec2f(1,1),vec2f(-1,-1),vec2f(-1,1),vec2f(1,-1));
    var blur=0.25*rgb;
    for(var i=0u;i<8u;i++) {blur+=select(0.0625,0.125,i<4u)*pixel_bilinear(vec2f(xy)+offsets[i]*radius);}
    let d=rgb-blur;let sharp=clamp(other+2.11*(max(d-13./255.,vec3f(0.))-max(-d-13./255.,vec3f(0.))),vec3f(0.),vec3f(1.));
    var other_color=rgb;
    if p.eyes.w>0. {other_color=mix_rgb(rgb,mix_rgb(other,sharp,0.66*p.eyes.w),p.eyes.w);}
    var pupil_color=rgb;
    if has_pupil {
        var high_color=rgb;
        if hi>0. {high_color=clamp(mix_rgb(rgb,highlight,1.79*p.eyes.z),vec3f(0.),vec3f(1.));}
        let before=mix_rgb(other_color,high_color,hi);let sat=sample_lut(before,pupil_sat);
        pupil_color=mix_rgb(before,sat,0.51);
    }
    return mix_rgb(rgb,mix_rgb(mix_rgb(rgb,white,p.eyes.y),pupil_color,pupil),strength);
}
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
