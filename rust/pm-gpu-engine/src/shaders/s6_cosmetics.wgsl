fn atlas(uv:vec2f,ch:u32,exterior:f32)->f32 {
    if any(uv<vec2f(0.)) || any(uv>vec2f(1.)) {return exterior;}
    let pos=uv*127.;let b=vec2i(floor(pos));let hi=min(b+1,vec2i(127));let f=pos-floor(pos);let layer=i32(ch/4u);let c=ch%4u;
    let a=textureLoad(contour,b,layer,0)[c];let t=a+(textureLoad(contour,vec2i(hi.x,b.y),layer,0)[c]-a)*f.x;
    let d=textureLoad(contour,vec2i(b.x,hi.y),layer,0)[c];let bottom=d+(textureLoad(contour,hi,layer,0)[c]-d)*f.x;
    return t+(bottom-t)*f.y;
}
fn pose_at(uv:vec2f,id:u32)->vec2f {return vec2f(dot(p.pose[id*2u].xyz,vec3f(uv,1.)),dot(p.pose[id*2u+1u].xyz,vec3f(uv,1.)));}
fn face_contour(rgb:vec3f,uv:vec2f)->vec3f {
    if p.face.z==0. && p.face.w==0. {return rgb;}
    let sel_skin=min(semantic(uv,PM_SEM_FACE_SKIN),mask(uv,PM_FACE_MASK_SKIN_AND_NECK,false));
    let skin=clamp(sel_skin*(1.-mask(uv,PM_FACE_MASK_PROTECTION,false)),0.,1.);
    if skin==0. {return rgb;}
    var hl=0.;var sd=0.;var weights=0.;
    for(var i=0u;i<PM_PERSON_SLOTS;i++) {
        if !slot_enabled(i) || p.pose[2u*i].w<=0.5 {continue;}
        let xy=pose_at(uv,i);let coord=(xy-vec2f(95.,40.))/vec2f(901.,1081.);
        let w=max(mask(uv,i*PM_SEMANTICS_PER_SLOT+PM_SEM_FACE_SKIN,true),mask(uv,i*PM_SEMANTICS_PER_SLOT+PM_SEM_ALL_FACE,true));
        hl+=w*atlas(coord,0u,0.);sd+=w*atlas(coord,1u,0.);weights+=w;
    }
    if weights==0. {return rgb;}
    let shaded=softlight(rgb,vec3f(0.),(sd/weights)*p.face.w*skin);
    return softlight(shaded,vec3f(1.),(hl/weights)*p.face.z*skin);
}
struct MouthMesh {
    bounds:vec4f, metadata:vec4u,
    outer:array<vec2f,36>, inner:array<vec2f,36>, support:array<vec2f,36>,
}
@group(0) @binding(14) var<storage,read> mouth_meshes:array<MouthMesh>;

// Even-odd containment and minimum edge distance on the original proxy.
// For an open mouth, all feathering occurs on the lip side of the inner ring.
fn lip_segment(pos:vec2f,a:vec2f,b:vec2f,previous:vec2f)->vec2f {
    let e=b-a;
    let d=pos-a;
    var inside=previous.x;
    if (a.y>pos.y)!=(b.y>pos.y) {
        if d.x<e.x*d.y/e.y {inside=1.-inside;}
    }
    let n=d-e*clamp(dot(e,d)/max(1e-12,dot(e,e)),0.,1.);
    return vec2f(inside,min(previous.y,dot(n,n)));
}

// Return independent lip coverage and shadow alpha. The local material
// darkens the seam and outer rim, leaving the lip body and reflections alone.
fn lip_profile(uv:vec2f,slot:u32)->vec2f {
    let max_alpha=158./255.;
    for(var id=0u;id<arrayLength(&mouth_meshes);id++) {
        let info=mouth_meshes[id].metadata;
        if info.z==0u || info.x!=slot {continue;}
        let bounds=mouth_meshes[id].bounds;
        let pos=uv*vec2f(info.zw);
        if any(pos<bounds.xy) || any(pos>bounds.zw) {return vec2f(0.);}
        var inner=vec2f(0.,1e20);
        var outer=inner;
        var support=inner;
        var a=35u;
        for(var b=0u;b<36u;b++) {
            inner=lip_segment(pos,mouth_meshes[id].inner[a],mouth_meshes[id].inner[b],inner);
            outer=lip_segment(pos,mouth_meshes[id].outer[a],mouth_meshes[id].outer[b],outer);
            support=lip_segment(pos,mouth_meshes[id].support[a],mouth_meshes[id].support[b],support);
            a=b;
        }
        if (info.y!=0u && inner.x>0.) || (outer.x==0. && support.x==0.) {return vec2f(0.);}
        let di=sqrt(inner.y);
        let d_outer=sqrt(outer.y);
        let ds=sqrt(support.y);
        let t=select(1.,di/max(di+d_outer,1e-6),outer.x>0.);
        let edge=select(smooth_unit(ds/max(ds+d_outer,1e-6)),1.,outer.x>0.);
        let coverage=edge*select(1.,smoothstep(0.,0.12,t),info.y!=0u);
        let seam=1.-smoothstep(0.,0.5,t);
        let rim=0.5*smoothstep(0.65,1.,t);
        return vec2f(coverage,max_alpha*max(seam,rim));
    }
    // A semantic-only producer has no native ring. Keep the original semantic
    // fallback with the same upper bound on FT42 opacity.
    return vec2f(1.,max_alpha);
}

fn enhance(rgb:vec3f,uv:vec2f)->vec3f {
    let stereo=bitcast<f32>(p.flags.x)/100.;
    let eye_active=any(p.eye.yzw!=vec3f(0.)) || stereo>0.;
    let lip_active=any(p.lip!=vec4f(0.));
    if !eye_active && !lip_active && p.eye.x==0. {return rgb;}
    let selected=mask(uv,PM_FACE_MASK_PROTECTION,false);
    var lid=0.;var best_a=0.;var best_v=0.5;
    if eye_active {
        let person=clamp(mask(uv,PM_FACE_MASK_SKIN_AND_NECK,false)+selected,0.,1.);
        for(var i=0u;i<slot_count();i++) {
            if !slot_enabled(i) || person<=0. {continue;}
            let base=i*PM_SEMANTICS_PER_SLOT;
            let eyes=mask(uv,base+PM_SEM_EYES,true);
            let silhouette=min(mask(uv,base+PM_SEM_FACE_SKIN,true)+mask(uv,base+PM_SEM_BROWS,true)+eyes,person);
            if silhouette<=0. {continue;}
            // Sclera and iris partition the aperture. Taking only their maximum
            // makes a translucent stripe where the two labels meet.
            let aperture=max(eyes,mask(uv,base+PM_SEM_EYE_WHITE,true)+mask(uv,base+PM_SEM_IRIS,true));
            let visible=1.-smooth_unit(aperture);
            if visible<=0. {continue;}
            if p.pose[2u*i].w<=0.5 {
                let delta=1./vec2f(p.semantic_mask.xy);
                let sides=max(mask(uv+vec2f(-3.5,-2.5)*delta,base+PM_SEM_EYES,true),mask(uv+vec2f(3.5,-2.5)*delta,base+PM_SEM_EYES,true));
                let vertical=max(mask(uv+vec2f(0.,-5.)*delta,base+PM_SEM_EYES,true),mask(uv+vec2f(0.,3.)*delta,base+PM_SEM_EYES,true));
                lid=max(lid,max(eyes*selected,min(max(sides,vertical)*0.85,person))*visible);
                continue;
            }
            let xy=pose_at(uv,i);
            let left=(xy-vec2f(200.,400.))/300.;let right=(xy-vec2f(500.,400.))/300.;
            let eye_mask=silhouette*visible;
            lid=max(lid,max(atlas(left,2u,0.),atlas(right,3u,0.))*eye_mask);
            if stereo>0. {
                let al=atlas(left,5u,0.);let ar=atlas(right,7u,0.);
                // Convert the original PM atlas to a dark eye-socket material.
                // At A>10, PM luma averages 200.17 and the dark target is 34.
                let alpha=max(al,ar)*(155./166.)*eye_mask;
                if alpha>best_a {
                    best_a=alpha;
                    best_v=select(atlas(right,6u,0.5),atlas(left,4u,0.5),al>=ar)*(34./200.17);
                }
            }
        }
        if lid>0. || best_a>0. {
            for(var i=0u;i<p.eye_hl.y;i++) {
                let pos=uv*irises[i].scale.xy;
                if lid_mask(i,pos)>0. {lid=0.;best_a=0.;break;}
            }
        }
    }
    var lip=0.;var lip_shadow=0.;
    if lip_active && selected>0. {
        for(var i=0u;i<slot_count();i++) {
            if !slot_enabled(i) {continue;}
            let base=i*PM_SEMANTICS_PER_SLOT;
            let weight=mask(uv,base+PM_SEM_LIPS,true);
            if weight<=0. {continue;}
            let oral=mask(uv,base+PM_SEM_TEETH,true)+mask(uv,base+PM_SEM_ORAL_CAVITY,true);
            let mouth=weight*selected*(1.-smoothstep(0.,0.5,oral));
            if mouth<=0. {continue;}
            let profile=lip_profile(uv,i);
            lip=max(lip,mouth*profile.x);
            lip_shadow=max(lip_shadow,mouth*profile.x*profile.y);
        }
    }
    // E0..19. Rust chose the signed atlas and gated lip LUT cells before binding.
    var result=makeup_lut(rgb,eye_enhance,abs(p.eye.y)*0.70,lid,1.);
    result=makeup_lut(result,lip_enhance,abs(p.lip.x)*0.80,lip,1.);
    result=makeup_lut(result,eye_sat,abs(p.eye.z)*0.70,lid,1.);
    result=makeup_lut(result,eye_luma,abs(p.eye.w)*0.70,lid,1.);
    result=softlight(result,vec3f(best_v),best_a*stereo);
    result=makeup_lut(result,lip_sat,abs(p.lip.y)*0.80,lip,1.);
    result=makeup_lut(result,lip_luma,abs(p.lip.z)*0.80,lip,1.);
    result=softlight(result,vec3f(0.),lip_shadow*(p.lip.w*0.80));
    if p.eye.x!=0. {
        let opacity=select(1.,0.85,p.eye.x>0.);
        result=makeup_lut(result,brow,abs(p.eye.x)*opacity,semantic(uv,PM_SEM_BROWS),selected);
    }
    return result;
}
// The face parser partitions one softmax between teeth, lips, oral cavity
// and everything else. Guard each owner's teeth before adding coverage.
// At an ambiguous lip seam several other groups can tie for first. Never
// whiten their shared edge just because no single group exceeds one half.
fn tooth_coverage(uv:vec2f)->f32 {
    var coverage=0.;
    for(var i=0u;i<slot_count();i++) {
        if !slot_enabled(i) {continue;}
        let base=i*PM_SEMANTICS_PER_SLOT;
        let tooth=mask(uv,base+PM_SEM_TEETH,true);
        if tooth<=0. {continue;}
        let lip=mask(uv,base+PM_SEM_LIPS,true);
        let cavity=mask(uv,base+PM_SEM_ORAL_CAVITY,true);
        let competing=max(max(lip,cavity),1.-tooth-lip-cavity);
        // Fade in over one of the four probability shares. A clear tooth
        // uses its original coverage once, with no second soft face mask.
        coverage+=min(tooth,smoothstep(0.,0.25,tooth-competing));
    }
    return min(coverage,1.);
}

// Preserve existing speculars. Roll off only the new highlight after both
// LUTs, leaving half a code value for rounding at the 250/255 luma limit.
fn tooth_highlights(src:vec3f,adjusted:vec3f,y0:f32)->vec3f {
    let ceiling=249.5/255.;
    let knee=max(y0,2.*ceiling-1.);
    let y1=dot(adjusted,PM_REC601_LUMA);
    if y1<=knee {return adjusted;}
    let room=max(0.,ceiling-knee);
    let excess=y1-knee;
    let y=knee+excess*room*inverseSqrt(excess*excess+room*room);
    return mix(src,adjusted,clamp((y-y0)/(y1-y0),0.,1.));
}

// A cool tooth must not acquire an extra blue cast as it brightens.
// Linearizing the D65 b*=0 boundary near neutral gives B = 0.24346 R +
// 0.75654 G. Keep the original blue excess scaled by the inverse luma
// gain. This does not change the warm side of either LUT.
fn tooth_cool_limit(src:vec3f,adjusted:vec3f,y0:f32)->vec3f {
    if all(src==adjusted) {return src;}
    let weights=vec2f(0.24346,0.75654);
    let blue=max(0.,src.b-dot(src.rg,weights));
    let y1=dot(adjusted,PM_REC601_LUMA);
    let limit=dot(adjusted.rg,weights)+blue*min(1.,y0/max(y1,1e-6));
    return vec3f(adjusted.rg,min(adjusted.b,limit));
}

@group(0) @binding(21) var checkpoint:texture_storage_2d<rgba32float,write>;
fn before_eye_red(xy:vec2i,uv:vec2f)->vec3f {
    var rgb=pixel(xy);
    if p.teeth.x>0.001 && (p.teeth.y>0.001 || p.teeth.z>0.001) {
        let tooth = tooth_coverage(uv);
        if tooth>0. {
            let luma = dot(rgb, PM_REC601_LUMA);
            let hl_guard = 1.0 - 0.45 * smooth_unit((luma - 0.90) / (0.99 - 0.90));
            let white = apply_lut(rgb, teeth_white, tooth * p.teeth.y, p.teeth.x);
            let bright = apply_lut(white, teeth_bright, tooth * p.teeth.z * hl_guard, p.teeth.x);
            rgb = tooth_cool_limit(rgb,tooth_highlights(rgb,bright,luma),luma);
        }
    }
    return brighten(rgb,xy,uv);
}
@compute @workgroup_size(8,8)
fn probe_before_red(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=textureDimensions(checkpoint)) {return;}
    let xy=canvas_xy(id.xy);let uv=geometry_uv(xy);
    textureStore(checkpoint,vec2i(id.xy),vec4f(before_eye_red(xy,uv),1.));
}
@compute @workgroup_size(8,8)
fn probe_after_red(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=textureDimensions(checkpoint)) {return;}
    let xy=canvas_xy(id.xy);let uv=geometry_uv(xy);
    textureStore(checkpoint,vec2i(id.xy),vec4f(clamp(clean(remove_red(before_eye_red(xy,uv),xy,uv)),vec3f(0.),vec3f(1.)),1.));
}
// A curve belongs to one semantic owner. Never borrow another face's skin
// or the neck portion of the aggregate portrait mask under an occluded eye.
fn silkworm_skin(uv:vec2f,owner:u32,selected:f32)->f32 {
    let base=owner*PM_SEMANTICS_PER_SLOT;
    // A weak face proposal on a poster can have a nonzero skin tail.
    // Background is a single shared plane, not a per-owner label.
    if mask(uv,PM_SEM_BACKGROUND,true)>mask(uv,base+PM_SEM_WHOLE_PERSON,true) {return 0.;}
    var skin=mask(uv,base+PM_SEM_FACE_SKIN,true);
    // Legacy dense banks can supply only eye labels and a separate skin plane.
    if skin==0. && p.semantic_mask.z==PM_BANK_STRIDE && semantic(uv,PM_SEM_FACE_SKIN)==0.
        && semantic(uv,PM_SEM_ALL_FACE)==0. && semantic(uv,PM_SEM_NECK_SKIN)==0. {
        skin=selected;
    }
    let aperture=max(mask(uv,base+PM_SEM_EYES,true),
        mask(uv,base+PM_SEM_IRIS,true)+mask(uv,base+PM_SEM_EYE_WHITE,true));
    return min(skin,selected)*(1.-min(1.,aperture));
}
fn silkworm_bands(uv:vec2f,skin:f32)->vec2f {
    let sw_count=min(bitcast<u32>(p.teeth.w),PM_PERSON_SLOTS*2u);
    var hl=0.;var sd=0.;
    if sw_count>0u {
        let base=p.eye_hl.x*PM_EYE_HIGHLIGHT_ROI*PM_EYE_HIGHLIGHT_ROI;
        for(var i=0u;i<sw_count;i++) {
            let o=base+i*PM_SILKWORM_CURVE_WORDS;
            let owner=eye_hl_bytes[o+10u];
            if !slot_enabled(owner) {continue;}
            let c_uv=vec2f(bitcast<f32>(eye_hl_bytes[o]),bitcast<f32>(eye_hl_bytes[o+1u]));
            let ux_uv=vec2f(bitcast<f32>(eye_hl_bytes[o+2u]),bitcast<f32>(eye_hl_bytes[o+3u]));
            let uy_uv=vec2f(bitcast<f32>(eye_hl_bytes[o+4u]),bitcast<f32>(eye_hl_bytes[o+5u]));
            let duv=uv-c_uv;
            let u=dot(duv,ux_uv);
            if abs(u)>=0.45 {continue;}
            let v=dot(duv,uy_uv);
            let a0=bitcast<f32>(eye_hl_bytes[o+6u]);
            let a1=bitcast<f32>(eye_hl_bytes[o+7u]);
            let a2=bitcast<f32>(eye_hl_bytes[o+8u]);
            let aspect=bitcast<f32>(eye_hl_bytes[o+9u]);
            let v_lash=a0+u*(a1+a2*u);
            let slope=(a1+2.*a2*u)*aspect;
            let d=(v-v_lash)*inverseSqrt(1.+slope*slope);
            if d<=0.02 || d>=0.62 {continue;}
            let horiz=smooth_unit((0.45-abs(u))/0.14)*silkworm_skin(uv,owner,skin);
            hl=max(hl,smooth_unit(1.-abs(d-0.22)/0.20)*horiz);
            sd=max(sd,smooth_unit(1.-abs(d-0.48)/0.14)*horiz);
        }
    } else {
        for(var i=0u;i<PM_PERSON_SLOTS;i++) {
            if !slot_enabled(i) || p.pose[2u*i].w<=0.5 {continue;}
            let xy=pose_at(uv,i);
            for(var side=0u;side<2u;side++) {
                let ec=select(vec2f(656.34,542.63),vec2f(358.03,549.96),side==0u);
                let u=(xy.x-ec.x)/104.;
                if abs(u)>=0.45 {continue;}
                let v=(xy.y-ec.y)/34.;
                let v_lash=0.45-1.6*u*u;
                let slope=-3.2*u*(34./104.);
                let d=(v-v_lash)*inverseSqrt(1.+slope*slope);
                if d<=0.02 || d>=0.62 {continue;}
                let horiz=smooth_unit((0.45-abs(u))/0.14)*silkworm_skin(uv,i,skin);
                hl=max(hl,smooth_unit(1.-abs(d-0.22)/0.20)*horiz);
                sd=max(sd,smooth_unit(1.-abs(d-0.48)/0.14)*horiz);
            }
        }
    }
    return vec2f(hl,sd);
}
fn apply_silkworm(rgb:vec3f,uv:vec2f)->vec3f {
    if p.face.y<=0.01 {return rgb;}
    let skin=mask(uv,PM_FACE_MASK_SKIN_AND_NECK,false);
    if skin<=0. {return rgb;}
    let bands=silkworm_bands(uv,skin);
    if all(bands==vec2f(0.)) {return rgb;}
    for(var i=0u;i<p.eye_hl.y;i++) {
        if lid_mask(i,uv*irises[i].scale.xy)>0. {return rgb;}
    }
    // Multiply the crease before screening the upper band. Keep PM's effective
    // screen tint while separating opacity for the per-layer coverage cutoff.
    let protect=1.-mask(uv,PM_FACE_MASK_PROTECTION,false);
    let shadow=(bands.y*0.65)*p.face.y*protect;
    let light=bands.x*(0.70*p.face.y)*protect;
    var out=rgb;
    if shadow>0.01 {out=mix(out,out*vec3f(0.84,0.79,0.76),shadow);}
    if light>0.01 {
        let tint=vec3f(0.14,0.12,0.10)/0.70;
        let screened=vec3f(1.)-(vec3f(1.)-out)*(vec3f(1.)-tint);
        out=mix(out,screened,light);
    }
    return out;
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=textureDimensions(output)) {return;}let xy=canvas_xy(id.xy);
    let original=textureLoad(source,source_xy(xy),0);let uv=geometry_uv(xy);
    var lit = before_eye_red(xy,uv);
    if p.eye_hl.z>0u && p.eye_hl.y>0u { lit = eyelight(vec4f(lit,original.a),xy,uv).rgb; }
    var rgb=clamp(clean(remove_red(lit,xy,uv)),vec3f(0.),vec3f(1.));
    rgb=enhance(rgb,uv);
    rgb=apply_silkworm(rgb,uv);
    rgb=face_contour(rgb,uv);
    // Preserve the original pixel exactly when no cell contributed.
    if all(rgb==input_display(original.rgb)) {textureStore(output,vec2i(id.xy),original);return;}
    textureStore(output,vec2i(id.xy),vec4f(output_rgb(rgb,original.rgb),original.a));
}
