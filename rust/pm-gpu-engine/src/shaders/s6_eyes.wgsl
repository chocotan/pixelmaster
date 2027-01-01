// `eye_bright` (亮眼): per-eye sclera/iris curve enhancement with unsharp mask and 3D saturation LUT.
// Per-eye 200x200 RGBA8 ROI masks (R=catchlight, G=aperture feather, B=radial pupil disc, A=gate)
// are sampled through source-normalized ROI rectangles so preview and tiled export match.
fn eye_roi_texel(layer:u32,xy:vec2i)->vec4f {
    let edge=PM_EYE_HIGHLIGHT_ROI;
    let c=vec2u(clamp(xy,vec2i(0),vec2i(i32(edge)-1)));
    return unpack4x8unorm(eye_hl_bytes[(layer*edge+c.y)*edge+c.x]);
}
struct EyeWeights { aperture:f32, pupil:f32, catchlight:f32 }
fn eye_roi(uv:vec2f)->EyeWeights {
    var best=EyeWeights(0.,0.,0.);
    for(var i=0u;i<min(p.eye_hl.x,PM_PERSON_SLOTS*2u);i++) {
        let r=p.eye_rects[i];
        if uv.x<r.x || uv.y<r.y || uv.x>=r.z || uv.y>=r.w {continue;}
        let owner=p.eye_owners[i/4u][i%4u];
        if !slot_enabled(owner) {continue;}
        let pos=(uv-r.xy)/(r.zw-r.xy)*f32(PM_EYE_HIGHLIGHT_ROI)-0.5;
        let b=vec2i(floor(pos));let f=pos-floor(pos);
        let top=mix(eye_roi_texel(i,b),eye_roi_texel(i,b+vec2i(1,0)),f.x);
        let bottom=mix(eye_roi_texel(i,b+vec2i(0,1)),eye_roi_texel(i,b+vec2i(1,1)),f.x);
        let roi=mix(top,bottom,f.y);
        if roi.a<=0.05 || roi.g<=0. {continue;}
        // Never combine one owner's eyelids with another's iris or catchlight.
        let base=owner*PM_SEMANTICS_PER_SLOT;
        let iris=mask(uv,base+PM_SEM_IRIS,true);
        let sclera=mask(uv,base+PM_SEM_EYE_WHITE,true);
        let eye=clamp(max(mask(uv,base+PM_SEM_EYES,true),sclera+iris),0.,1.);
        // The proxy bank has already resampled the parser. Recover edge contrast on small eyes.
        let small=1.-smoothstep(18.,42.,(r.z-r.x)*f32(p.semantic_mask.x));
        let coverage=mix(eye,smoothstep(0.,1.,eye),small)*smoothstep(0.05,0.10,eye);
        let aperture=coverage*roi.g;
        if aperture>best.aperture {
            let disc=mix(iris,smoothstep(0.,1.,iris),small);
            best=EyeWeights(aperture,min(roi.b,disc*1.35),roi.r);
        }
    }
    return best;
}
fn geometry_uv(xy:vec2i)->vec2f {return textureLoad(geometry,source_xy(xy),0).xy;}
fn brighten(rgb:vec3f,xy:vec2i,uv:vec2f)->vec3f {
    if p.eyes.x<=0. {return rgb;}
    // Sclera and iris partition the eye aperture: their sum avoids a limbal-ring dip,
    // while the per-eye ROI supplies smooth aperture feathering, pupil disc, and catchlight.
    var weights=eye_roi(uv);
    if p.eye_hl.x==0u {
        let sclera=semantic(uv,PM_SEM_EYE_WHITE);let iris=semantic(uv,PM_SEM_IRIS);
        let eye=clamp(max(semantic(uv,PM_SEM_EYES),sclera+iris),0.,1.);
        if eye<=0.05 {return rgb;}
        weights=EyeWeights(eye,clamp(iris/eye,0.,1.),0.);
    }
    let pupil=weights.pupil;
    let strength=p.eyes.x*weights.aperture;
    // A zero highlight gain preserves the original reflection under iris sharpening.
    // Its spatial mask and the enable condition for the iris LUT are independent.
    let hi=select(0.,weights.catchlight,pupil>=0.5);
    let has_pupil=pupil>0. && (p.eyes.w>0. || p.eyes.z>0.);
    if strength<=0. || (!has_pupil && (p.eyes.y<=0. || pupil>=1.)) {return rgb;}
    var white_color=rgb;
    if p.eyes.y>0. && pupil<1. {white_color=mix_rgb(rgb,curve(rgb,0u),p.eyes.y);}
    var pupil_color=rgb;
    if has_pupil {
        var other_color=rgb;
        if p.eyes.w>0. {
            let other=curve(rgb,1u);
            let dims=vec2i(canvas_size());
            let du=length(geometry_uv(xy+select(vec2i(1,0),vec2i(-1,0),xy.x+1>=dims.x))-uv);
            let dv=length(geometry_uv(xy+select(vec2i(0,1),vec2i(0,-1),xy.y+1>=dims.y))-uv);
            let canvas_min=select(f32(min(dims.x,dims.y)),min(1./du,1./dv),du>1e-6 && dv>1e-6);
            let radius=clamp(canvas_min/PM_IRIS_SHARPEN_SCALE,PM_IRIS_SHARPEN_MIN_PX,PM_IRIS_SHARPEN_MAX_PX);
            // Function-local storage permits dynamic indexing on NVIDIA's tiled path.
            var offsets=array<vec2f,8>(vec2f(-1,0),vec2f(1,0),vec2f(0,-1),vec2f(0,1),vec2f(1,1),vec2f(-1,-1),vec2f(-1,1),vec2f(1,-1));
            var blur=0.25*rgb;
            for(var i=0u;i<8u;i++) {blur+=select(0.0625,0.125,i<4u)*pixel_bilinear(vec2f(xy)+offsets[i]*radius);}
            let d=rgb-blur;let sharp=clamp(other+2.11*(max(d-13./255.,vec3f(0.))-max(-d-13./255.,vec3f(0.))),vec3f(0.),vec3f(1.));
            other_color=mix_rgb(rgb,mix_rgb(other,sharp,0.66*p.eyes.w),p.eyes.w);
        }
        var high_color=rgb;
        if hi>0. && p.eyes.z>0. {
            // The upper slider range exceeds unity. Clamp after mixing.
            high_color=clamp(mix_rgb(rgb,curve(rgb,2u),1.79*p.eyes.z),vec3f(0.),vec3f(1.));
        }
        let before=mix_rgb(other_color,high_color,hi);let sat=sample_lut(before,pupil_sat);
        pupil_color=mix_rgb(before,sat,0.51);
    }
    return mix_rgb(rgb,mix_rgb(white_color,pupil_color,pupil),strength);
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
    let size=canvas_size();
    let rad=select(i32(clamp(round(f32(min(size.x,size.y))/240.),2.,12.)),i32(p.face_mask.w),p.face_mask.w>1u);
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
