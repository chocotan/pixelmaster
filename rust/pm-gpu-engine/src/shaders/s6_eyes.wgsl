fn compare_swap(values:ptr<function,array<i32,8>>,a:u32,b:u32) {
    let va=(*values)[a];let vb=(*values)[b];(*values)[a]=min(va,vb);(*values)[b]=max(va,vb);
}
fn grayscale(xy:vec2i)->u32 {let v=vec3u(byte_color(pixel(xy)));return (v.r*9798u+v.g*19235u+v.b*3735u+16384u)>>15u;}
fn catchlight_raw(xy:vec2i)->f32 {
    let uv=textureLoad(geometry,xy,0).xy;
    if p.eyes.x<=0. || semantic(uv,16u)*mask(uv,1u,false)<=0.05 {return 0.;}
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
    return clamp((f32(g-rays[5])-18.)/28.,0.,1.)*smooth_unit((dot(pixel(xy),vec3f(0.299,0.587,0.114))-0.32)/0.18);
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
    let selected=mask(uv,1u,false);let pupil=clamp(semantic(uv,16u)*selected,0.,1.);
    let eye=clamp(max(semantic(uv,7u),max(semantic(uv,15u),semantic(uv,16u)))*selected,0.,1.);
    if p.eyes.x<=0. || eye<=0.05 {return rgb;}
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
fn red_metric(v:vec3f)->f32 {return max(max(v.r-0.5*(v.g+v.b),0.),max(v.r-v.g,0.)*0.9);}
fn remove_red(rgb:vec3f,xy:vec2i,uv:vec2f)->vec3f {
    let sclera=clamp(semantic(uv,15u)*(1.-semantic(uv,16u))*mask(uv,1u,false),0.,1.);
    if p.face.x<=0. || sclera<=0.001 {return rgb;}
    let size=textureDimensions(source);let step=i32(clamp(round(f32(min(size.x,size.y))/240.),2.,12.));
    let offsets=array<vec2i,8>(vec2i(-1,0),vec2i(1,0),vec2i(0,-1),vec2i(0,1),vec2i(-1,-1),vec2i(1,-1),vec2i(-1,1),vec2i(1,1));
    var sum_y=0.;var sum_w=0.;
    for(var i=0u;i<8u;i++) {let n=pixel(xy+offsets[i]*step);let red=red_metric(n)*20.;let w=1./(1.+red*red)*smooth_unit((max(n.g,n.b)-0.30)/0.35);sum_y+=dot(n,vec3f(0.299,0.587,0.114))*w;sum_w+=w;}
    let conf=clamp(sum_w*0.65,0.,1.);let reference_y=select(dot(rgb,vec3f(0.299,0.587,0.114)),sum_y/max(sum_w,1e-4),sum_w>0.05);
    let gb=max(rgb.g,rgb.b);let metric=red_metric(rgb);let healthy=max(gb,gb+(reference_y-gb)*(0.88*conf));let has=conf>0.15;
    let t1=vec3f(select(min(rgb.r,0.5*(rgb.g+rgb.b)+0.005),rgb.r+(min(rgb.r,healthy)-rgb.r)*(0.92*conf),has),max(rgb.g,select(rgb.g+(gb-rgb.g)*0.55+metric*0.35,healthy,has)),max(rgb.b,select(rgb.b+(gb-rgb.b)*0.55+metric*0.40,healthy,has)));
    let y=min(max(healthy,rgb.r)+0.055,1.);let t2=vec3f(select(rgb.r,y,has),max(rgb.g,y),max(rgb.b,y));
    let m1=round(clamp((metric-0.006)*18.,0.,1.)*255.);let m2=round(sclera*0.58*255.);let gate=round(sclera*255.);
    let a=min(m1,gate);let b=min(m2,gate);let orig=byte_color(rgb);
    let v1=(byte_color(t1)*a+orig*(255.-a))*(1./255.);let intermediate=trunc(v1);
    let v2=(byte_color(t2)*b+intermediate*(255.-b))*(1./255.);
    let d1=(v1-orig)*p.face.x;let d2=(v2-intermediate)*(p.face.x*0.65);
    let corrected=round(clamp((orig+d1)+d2,vec3f(0.),vec3f(255.)));
    let field=exp(-((d1*d1)*(1./256.)));let residual=(orig-corrected)*field;
    return round(clamp(corrected+residual*0.12,vec3f(0.),vec3f(255.)))*(1./255.);
}
