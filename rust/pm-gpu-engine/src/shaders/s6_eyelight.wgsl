// Source-space coordinates are shared by the full and tiled S6 kernels.
struct IrisMesh {
    bounds:vec4f, scale:vec4f, transform:vec4f, mirror:vec4u,
    vertices:array<vec4f,49>, lid:array<vec2f,24>, triangles:array<u32,72>,
}
@group(0) @binding(11) var<storage,read> irises:array<IrisMesh>;
@group(0) @binding(12) var light_map:texture_2d<f32>;
@group(0) @binding(13) var light_sampler:sampler;

fn apply_eyelight(d:vec4f, v:vec4f, gain:f32, tint_alpha:f32, lid_r:f32, pupil_r:f32, blocked:bool)->vec4f {
    if blocked || gain <= 0.0 { return d; }
    let m = ((v.a * (tint_alpha * gain)) * lid_r) * pupil_r;
    if m <= 0.01 { return d; }
    return vec4f(mix(d.rgb, v.rgb, vec3f(m)), d.a);
}

// Even-odd containment gives a hard exterior zero. Feather only inside the actual fissure.
fn lid_mask(id:u32, pos:vec2f)->f32 {
    var inside = false;
    var d2 = 1e20;
    var a = irises[id].lid[23];
    for (var i=0u; i<24u; i++) {
        let b = irises[id].lid[i];
        let edge = b-a;
        let delta = pos-a;
        if (a.y>pos.y) != (b.y>pos.y) {
            if delta.x < edge.x*delta.y/edge.y { inside = !inside; }
        }
        let perp = delta-edge*clamp(dot(delta,edge)/max(dot(edge,edge),1e-12),0.,1.);
        d2 = min(d2,dot(perp,perp));
        a = b;
    }
    return select(0.,smoothstep(0.,1.5,sqrt(d2)*irises[id].scale.z),inside);
}

// Evaluate a texel of the rotated, optionally mirrored intermediate. No wrapping at edges.
fn rotated_texel(xy:vec2f, size:f32, lod:f32, cs:vec2f, mirror:bool)->vec4f {
    if any(xy<vec2f(0.)) || any(xy>=vec2f(size)) { return vec4f(0.); }
    var q = (xy+0.5)/size-0.5;
    if mirror { q.x = -q.x; }
    let uv = vec2f(cs.x*q.x-cs.y*q.y, cs.y*q.x+cs.x*q.y)+0.5;
    if any(uv<vec2f(0.)) || any(uv>vec2f(1.)) { return vec4f(0.); }
    return textureSampleLevel(light_map,light_sampler,uv,lod);
}
fn catchlight(uv:vec2f, lod:f32, transform:vec4f, mirror:bool)->vec4f {
    // Forward order: rotation, U mirror, translation. Reconstruct the four taps of
    // the intermediate on demand rather than allocate two full-size warp textures.
    let size = f32(textureDimensions(light_map,u32(lod)).x);
    let pos = (uv-transform.zw)*size-0.5;
    let cs = transform.xy;
    let base = floor(pos);
    let f = pos-base;
    let top = mix(rotated_texel(base,size,lod,cs,mirror),rotated_texel(base+vec2f(1,0),size,lod,cs,mirror),f.x);
    let bottom = mix(rotated_texel(base+vec2f(0,1),size,lod,cs,mirror),rotated_texel(base+1.,size,lod,cs,mirror),f.x);
    let v = mix(top,bottom,f.y);
    if v.a <= 0. { return vec4f(0.); }
    return vec4f(gamma(v.rgb/v.a),v.a);
}
fn det2(a:vec2f,b:vec2f)->f32 { return a.x*b.y-a.y*b.x; }
fn eyelight(d:vec4f, xy:vec2i, source_uv:vec2f)->vec4f {
    for (var id=0u; id<p.eye_hl.y; id++) {
        let scale = irises[id].scale;
        if scale.w<=0. { continue; }
        let pos = source_uv*scale.xy;
        let bounds = irises[id].bounds;
        if any(pos<bounds.xy) || any(pos>bounds.zw) { continue; }
        let lid = lid_mask(id,pos);
        if lid<=0. { continue; }
        for (var i=0u; i<72u; i++) {
            let t = irises[id].triangles[i];
            let a = irises[id].vertices[t&255u];
            let b = irises[id].vertices[(t>>8u)&255u]-a;
            let c = irises[id].vertices[t>>16u]-a;
            let area = det2(b.xy,c.xy);
            if abs(area)<1e-9 { continue; }
            let delta = pos-a.xy;
            let w = vec2f(det2(delta,c.xy),det2(b.xy,delta))/area;
            if any(w<vec2f(0.)) || w.x+w.y>1. { continue; }
            let uv = a.zw+w.x*b.zw+w.y*c.zw;
            let pupil = 1.-smoothstep(106.,110.,length((uv-0.5)*300.));
            if pupil<=0. { break; }
            let dx = length((geometry_uv(xy+vec2i(1,0))-source_uv)*scale.xy);
            let dy = length((geometry_uv(xy+vec2i(0,1))-source_uv)*scale.xy);
            let lod = clamp(round(log2(max(1.,max(dx,dy)*scale.z*1024./300.))),0.,10.);
            let color = catchlight(uv,lod,irises[id].transform,irises[id].mirror.x != 0u);
            return apply_eyelight(d,color,scale.w,1.,lid,pupil,false);
        }
    }
    return d;
}
