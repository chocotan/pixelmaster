fn atlas(uv:vec2f,ch:u32,exterior:f32)->f32 {
    if any(uv<vec2f(0.)) || any(uv>vec2f(1.)) {return exterior;}
    let pos=uv*127.;let b=vec2i(floor(pos));let hi=min(b+1,vec2i(127));let f=pos-floor(pos);let layer=i32(ch/4u);let c=ch%4u;
    let a=textureLoad(contour,b,layer,0)[c];let t=a+(textureLoad(contour,vec2i(hi.x,b.y),layer,0)[c]-a)*f.x;
    let d=textureLoad(contour,vec2i(b.x,hi.y),layer,0)[c];let bottom=d+(textureLoad(contour,hi,layer,0)[c]-d)*f.x;
    return t+(bottom-t)*f.y;
}
fn pose_at(uv:vec2f,id:u32)->vec2f {return vec2f(dot(p.pose[id*2u].xyz,vec3f(uv,1.)),dot(p.pose[id*2u+1u].xyz,vec3f(uv,1.)));}
fn face_contour(rgb:vec3f,uv:vec2f)->vec3f {
    if p.face.z<=0.001 && p.face.w<=0.001 {return rgb;}
    let sel_skin=min(semantic(uv,PM_SEM_FACE_SKIN),mask(uv,PM_FACE_MASK_SKIN_AND_NECK,false));
    let skin=clamp(sel_skin*(1.-mask(uv,PM_FACE_MASK_PROTECTION,false)),0.,1.);
    if skin<=0.001 {return rgb;}
    var hl=0.;var sd=0.;var weights=0.;
    for(var i=0u;i<PM_PERSON_SLOTS;i++) {
        if !slot_enabled(i) || p.pose[2u*i].w<=0.5 {continue;}
        let xy=pose_at(uv,i);let coord=(xy-vec2f(95.,40.))/vec2f(901.,1081.);
        let w=max(mask(uv,i*PM_SEMANTICS_PER_SLOT+PM_SEM_FACE_SKIN,true),mask(uv,i*PM_SEMANTICS_PER_SLOT+PM_SEM_ALL_FACE,true));
        hl+=w*atlas(coord,0u,0.5);sd+=w*atlas(coord,1u,0.5);weights+=w;
    }
    let highlight=clamp(select(0.5,hl/max(weights,1e-4),weights>1e-4)-(128./255.-0.5),0.,1.);
    let shadow=clamp(select(0.5,sd/max(weights,1e-4),weights>1e-4)-(128./255.-0.5),0.,1.);
    var result=rgb;let a=skin*p.face.z;let b=skin*p.face.w;
    if p.face.z>0.001 && a>0.001 {result=lerp_rgb(result,softlight(result,highlight),a);}
    if p.face.w>0.001 && b>0.001 {result=lerp_rgb(result,softlight(result,shadow),b);}return result;
}
fn eyelids(rgb:vec3f,uv:vec2f)->vec3f {
    var result=rgb;
    if p.eye.x>0.001 {
        let selected=mask(uv,PM_FACE_MASK_PROTECTION,false);
        result=apply_lut(rgb,brow,semantic(uv,PM_SEM_BROWS)*selected,p.eye.x);
    }
    let stereo=bitcast<f32>(p.flags.x)/100.;let enabled=p.eye.y>0.001 || abs(p.eye.z)>0.001 || abs(p.eye.w)>0.001 || stereo>0.001;
    if !enabled {return result;}
    let selected=mask(uv,PM_FACE_MASK_PROTECTION,false);
    let selected_person=clamp(mask(uv,PM_FACE_MASK_SKIN_AND_NECK,false)+selected,0.,1.);
    if selected_person<=0.001 {return result;}
    var any_pose=false;var warped=0.;var best_a=0.;var best_v=0.5;
    for(var i=0u;i<PM_PERSON_SLOTS;i++) {
        if !slot_enabled(i) || p.pose[2u*i].w<=0.5 {continue;}any_pose=true;
        let xy=pose_at(uv,i);let left=(xy-vec2f(200.,400.))/300.;let right=(xy-vec2f(500.,400.))/300.;
        warped=max(warped,max(atlas(left,2u,0.),atlas(right,3u,0.)));
        if stereo>0.001 {let al=atlas(left,5u,0.);let ar=atlas(right,7u,0.);let a=max(al,ar);
            if a>best_a {best_v=select(atlas(right,6u,0.5),atlas(left,4u,0.5),al>=ar);}best_a=max(best_a,a);}
    }
    let size=vec2f(p.semantic_mask.xy);let delta=vec2f(1.)/size;
    let dil=max(max(semantic(uv+vec2f(-3.5,-2.5)*delta,PM_SEM_EYES),semantic(uv+vec2f(3.5,-2.5)*delta,PM_SEM_EYES)),max(semantic(uv+vec2f(0.,-5.)*delta,PM_SEM_EYES),semantic(uv+vec2f(0.,3.)*delta,PM_SEM_EYES)));
    let silhouette=clamp(min(semantic(uv,PM_SEM_FACE_SKIN)+semantic(uv,PM_SEM_BROWS)+semantic(uv,PM_SEM_EYES),selected_person),0.,1.);
    let eyeball=clamp(max(semantic(uv,PM_SEM_EYE_WHITE),semantic(uv,PM_SEM_IRIS)),0.,1.);
    let raw=select(max(semantic(uv,PM_SEM_EYES)*selected,min(dil*0.85,selected_person)),warped*silhouette,any_pose);
    let coverage=clamp(raw*(1.-eyeball),0.,1.);
    result=apply_lut(result,eye_enhance,coverage,p.eye.y);
    result=apply_lut(result,eye_sat,coverage,abs(p.eye.z));
    result=apply_lut(result,eye_luma,coverage,abs(p.eye.w)*0.70);
    let alpha=clamp(best_a*silhouette*(1.-eyeball)*stereo,0.,1.);
    if stereo>0.001 && alpha>0.001 {result=lerp_rgb(result,softlight(result,best_v),alpha);}return clamp(clean(result),vec3f(0.),vec3f(1.));
}
fn lips(rgb:vec3f,uv:vec2f)->vec3f {
    if p.lip.x<=0.001 && abs(p.lip.y)<=0.001 && abs(p.lip.z)<=0.001 && p.lip.w<=0.001 {return rgb;}
    let delta=vec2f(1.2)/vec2f(p.semantic_mask.xy);
    let dil=max(max(semantic(uv+vec2f(-delta.x,0.),PM_SEM_LIPS),semantic(uv+vec2f(delta.x,0.),PM_SEM_LIPS)),max(semantic(uv+vec2f(0.,-delta.y),PM_SEM_LIPS),semantic(uv+vec2f(0.,delta.y),PM_SEM_LIPS)));
    let inner=clamp(max(semantic(uv,PM_SEM_TEETH),semantic(uv,PM_SEM_ORAL_CAVITY)),0.,1.);
    let coverage=clamp(max(semantic(uv,PM_SEM_LIPS),dil*0.65)*(1.-inner)*mask(uv,PM_FACE_MASK_PROTECTION,false),0.,1.);
    var result=apply_lut(rgb,lip_enhance,coverage,p.lip.x*0.65);
    result=apply_lut(result,lip_sat,coverage,abs(p.lip.y)*0.80);
    result=apply_lut(result,lip_luma,coverage,abs(p.lip.z)*0.80);
    let y=dot(result,PM_REC601_LUMA);let stereo=clamp(p.lip.w+p.lip.x*0.30,0.,1.)*coverage;
    if stereo>0.001 {
        let h=clamp((y-0.42)/0.38,0.,1.);let gloss=h*h*(3.-2.*h)*stereo*0.14;
        let depth=1.-clamp((0.40-y)/0.30,0.,1.)*stereo*0.18;
        result=clamp(result*depth+vec3f(gloss,gloss*0.88,gloss*0.85),vec3f(0.),vec3f(1.));
    }return result;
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
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=textureDimensions(output)) {return;}let xy=vec2i(id.xy);
    let original=textureLoad(source,xy,0);let uv=textureLoad(geometry,xy,0).xy;
    var lit = before_eye_red(xy,uv);
    if p.eye_hl.y>0u { lit = eyelight(vec4f(lit,original.a),xy,uv).rgb; }
    var rgb=clamp(clean(remove_red(lit,xy,uv)),vec3f(0.),vec3f(1.));
    if p.face.y>0.001 {
        let pouch=clamp(mask(uv,PM_FACE_MASK_UNDER_EYE_POUCH,false)*mask(uv,PM_FACE_MASK_SKIN_AND_NECK,false),0.,1.);
        if pouch>0. {
            let weight=pouch*p.face.y*0.75;
            var normal=rgb;
            if weight>0.01 {normal=rgb*(1.-weight)+rgb*1.14*weight;}
            if weight>0.01 {normal=normal*(1.-weight)+pow(rgb,vec3f(1.29))*weight;}
            rgb=normal;
        }
    }
    rgb=lips(eyelids(face_contour(rgb,uv),uv),uv);
    // Avoid a display round trip only when eye bright and all other makeup left the pixel unchanged.
    if (p.eyes.x>0. || p.eye_hl.z>0u) && all(rgb==input_display(original.rgb)) {textureStore(output,xy,original);return;}
    textureStore(output,xy,vec4f(output_rgb(rgb,original.rgb),original.a));
}
