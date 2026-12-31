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
fn enhance(rgb:vec3f,uv:vec2f)->vec3f {
    let stereo=bitcast<f32>(p.flags.x)/100.;
    let eye_active=any(p.eye.yzw!=vec3f(0.)) || stereo>0.;
    let lip_active=any(p.lip!=vec4f(0.));
    if !eye_active && !lip_active && p.eye.x==0. {return rgb;}
    let selected=mask(uv,PM_FACE_MASK_PROTECTION,false);
    var lid=0.;var eye_mask=0.;var best_a=0.;var best_v=0.5;
    if eye_active {
        let person=clamp(mask(uv,PM_FACE_MASK_SKIN_AND_NECK,false)+selected,0.,1.);
        let silhouette=min(semantic(uv,PM_SEM_FACE_SKIN)+semantic(uv,PM_SEM_BROWS)+semantic(uv,PM_SEM_EYES),person);
        let visible=1.-max(semantic(uv,PM_SEM_EYE_WHITE),semantic(uv,PM_SEM_IRIS));
        eye_mask=silhouette*visible;
        var has_pose=false;
        for(var i=0u;i<PM_PERSON_SLOTS;i++) {
            if !slot_enabled(i) || p.pose[2u*i].w<=0.5 {continue;}
            has_pose=true;
            let xy=pose_at(uv,i);
            let left=(xy-vec2f(200.,400.))/300.;let right=(xy-vec2f(500.,400.))/300.;
            lid=max(lid,max(atlas(left,2u,0.),atlas(right,3u,0.)));
            if stereo>0. {
                let al=atlas(left,5u,0.);let ar=atlas(right,7u,0.);
                if max(al,ar)>best_a {
                    best_a=max(al,ar);
                    best_v=select(atlas(right,6u,0.5),atlas(left,4u,0.5),al>=ar);
                }
            }
        }
        if !has_pose {
            let delta=1./vec2f(p.semantic_mask.xy);
            let sides=max(semantic(uv+vec2f(-3.5,-2.5)*delta,PM_SEM_EYES),semantic(uv+vec2f(3.5,-2.5)*delta,PM_SEM_EYES));
            let vertical=max(semantic(uv+vec2f(0.,-5.)*delta,PM_SEM_EYES),semantic(uv+vec2f(0.,3.)*delta,PM_SEM_EYES));
            lid=max(semantic(uv,PM_SEM_EYES)*selected,min(max(sides,vertical)*0.85,person));
            eye_mask=visible;
        }
    }
    var lip=0.;var mouth=0.;
    if lip_active {
        // Use the semantic lip boundary until the warped 108v MouthMask is available.
        lip=semantic(uv,PM_SEM_LIPS);
        mouth=selected*(1.-max(semantic(uv,PM_SEM_TEETH),semantic(uv,PM_SEM_ORAL_CAVITY)));
    }
    // E0..19. Rust chose the signed atlas and gated lip LUT cells before binding.
    var result=makeup_lut(rgb,eye_enhance,abs(p.eye.y)*0.70,lid,eye_mask);
    result=makeup_lut(result,lip_enhance,abs(p.lip.x)*0.80,lip,mouth);
    result=makeup_lut(result,eye_sat,abs(p.eye.z)*0.70,lid,eye_mask);
    result=makeup_lut(result,eye_luma,abs(p.eye.w)*0.70,lid,eye_mask);
    result=softlight(result,vec3f(best_v),best_a*stereo*eye_mask);
    result=makeup_lut(result,lip_sat,abs(p.lip.y)*0.80,lip,mouth);
    result=makeup_lut(result,lip_luma,abs(p.lip.z)*0.80,lip,mouth);
    result=softlight(result,vec3f(0.),lip*(p.lip.w*0.80)*mouth);
    if p.eye.x!=0. {
        let opacity=select(1.,0.85,p.eye.x>0.);
        result=makeup_lut(result,brow,abs(p.eye.x)*opacity,semantic(uv,PM_SEM_BROWS),selected);
    }
    return result;
}
@group(0) @binding(21) var checkpoint:texture_storage_2d<rgba32float,write>;
fn before_eye_red(xy:vec2i,uv:vec2f)->vec3f {
    var rgb=input_display(textureLoad(source,xy,0).rgb);
    if p.teeth.x>0.001 && (p.teeth.y>0.001 || p.teeth.z>0.001) {
        let raw_tooth = semantic(uv, PM_SEM_TEETH);
        let oral_excl = semantic(uv, PM_SEM_ORAL_CAVITY);
        let lip_excl  = semantic(uv, PM_SEM_LIPS);
        let luma = dot(rgb, PM_REC601_LUMA);
        let dark_oral_guard = smooth_unit((luma - 0.12) / (0.24 - 0.12));
        let tooth = clamp(raw_tooth * (1.0 - 0.65 * lip_excl) * (1.0 - 0.80 * oral_excl * (1.0 - dark_oral_guard)), 0.0, 1.0);
        let hl_guard = 1.0 - 0.45 * smooth_unit((luma - 0.90) / (0.99 - 0.90));
        rgb = apply_lut(rgb, teeth_white, tooth * p.teeth.y, p.teeth.x);
        rgb = apply_lut(rgb, teeth_bright, tooth * p.teeth.z * hl_guard, p.teeth.x);
    }
    return brighten(rgb,xy,uv);
}
@compute @workgroup_size(8,8)
fn probe_before_red(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=textureDimensions(checkpoint)) {return;}let xy=vec2i(id.xy);let uv=textureLoad(geometry,xy,0).xy;
    textureStore(checkpoint,xy,vec4f(before_eye_red(xy,uv),1.));
}
@compute @workgroup_size(8,8)
fn probe_after_red(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=textureDimensions(checkpoint)) {return;}let xy=vec2i(id.xy);let uv=textureLoad(geometry,xy,0).xy;
    textureStore(checkpoint,xy,vec4f(clamp(clean(remove_red(before_eye_red(xy,uv),xy,uv)),vec3f(0.),vec3f(1.)),1.));
}
fn silkworm_bands(uv:vec2f)->vec2f {
    let sw_count=min(bitcast<u32>(p.teeth.w),PM_PERSON_SLOTS*2u);
    var hl=0.;var sd=0.;
    if sw_count>0u {
        let base=p.eye_hl.x*40000u;
        for(var i=0u;i<sw_count;i++) {
            let o=base+i*12u;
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
            let horiz=smooth_unit((0.45-abs(u))/0.14);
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
                let horiz=smooth_unit((0.45-abs(u))/0.14);
                hl=max(hl,smooth_unit(1.-abs(d-0.22)/0.20)*horiz);
                sd=max(sd,smooth_unit(1.-abs(d-0.48)/0.14)*horiz);
            }
        }
    }
    return vec2f(hl,sd);
}
fn apply_silkworm(rgb:vec3f,uv:vec2f)->vec3f {
    if p.face.y<=0.001 {return rgb;}
    let skin=mask(uv,PM_FACE_MASK_SKIN_AND_NECK,false);
    if skin<=0. {return rgb;}
    let gate=clamp(skin*(1.-mask(uv,PM_FACE_MASK_PROTECTION,false))*(1.-semantic(uv,PM_SEM_EYES)),0.,1.);
    if gate<=0.001 {return rgb;}
    let bands=silkworm_bands(uv);
    let hl=bands.x*gate;let sd=bands.y*gate;
    if hl<=0.001 && sd<=0.001 {return rgb;}
    var out=rgb;
    if hl>0.001 {out=mix(out,out+(vec3f(1.)-out)*vec3f(0.14,0.12,0.10),hl*p.face.y);}
    if sd>0.001 {out=mix(out,out*vec3f(0.84,0.79,0.76),sd*p.face.y*0.65);}
    return clamp(out,vec3f(0.),vec3f(1.));
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=textureDimensions(output)) {return;}let xy=vec2i(id.xy);
    let original=textureLoad(source,xy,0);let uv=textureLoad(geometry,xy,0).xy;
    var lit = before_eye_red(xy,uv);
    if p.eye_hl.y>0u { lit = eyelight(vec4f(lit,original.a),xy,uv).rgb; }
    var rgb=clamp(clean(remove_red(lit,xy,uv)),vec3f(0.),vec3f(1.));
    rgb=enhance(rgb,uv);
    rgb=apply_silkworm(rgb,uv);
    rgb=face_contour(rgb,uv);
    // Preserve the original pixel exactly when no cell contributed.
    if all(rgb==input_display(original.rgb)) {textureStore(output,xy,original);return;}
    textureStore(output,xy,vec4f(output_rgb(rgb,original.rgb),original.a));
}
