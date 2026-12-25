struct Record { v: array<vec4<f32>, 4>, }
struct Slot { bounds: vec4<u32>, controls: vec4<f32>, }
struct Params { source_proxy: vec4<u32>, semantics: vec4<u32>, }
@group(0) @binding(0) var<storage, read> records: array<Record>;
@group(0) @binding(1) var<storage, read> slots: array<Slot>;
@group(0) @binding(2) var<storage, read> semantic_bank: array<u32>;
@group(0) @binding(3) var<storage, read_write> bank: array<vec2<u32>>;
@group(0) @binding(4) var source: texture_2d<f32>;
@group(0) @binding(5) var<uniform> p: Params;
fn mask_smooth(t0: f32) -> f32 {
    let t = clamp(t0, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
fn falloff(distance: f32, feather: f32) -> f32 {
    if feather == 0.0 { return select(0.0, 1.0, distance <= 0.0); }
    return 1.0 - mask_smooth(distance / max(feather, 1e-12));
}
fn byte_at(x: i32, y: i32, channel: u32) -> f32 {
    let q = clamp(vec2<i32>(x, y), vec2<i32>(0), vec2<i32>(p.semantics.xy) - vec2<i32>(1));
    if p.semantics.z==69u {return sparse_byte(vec2u(q),channel);}
    if channel>=68u {return 0.;}
    let i = (u32(q.y) * p.semantics.x + u32(q.x)) * 68u + channel;
    return f32((semantic_bank[i / 4u] >> ((i % 4u) * 8u)) & 255u);
}
fn sample_semantic(q: vec2<f32>, channel: u32) -> f32 {
    let base = vec2<i32>(floor(q));
    let f = q - floor(q);
    let top = byte_at(base.x, base.y, channel) * (1.0 - f.x) + byte_at(base.x+1, base.y, channel) * f.x;
    let bottom = byte_at(base.x, base.y+1, channel) * (1.0 - f.x) + byte_at(base.x+1, base.y+1, channel) * f.x;
    return clamp((top * (1.0-f.y) + bottom*f.y) / 255.0, 0.0, 1.0);
}
fn semantic(q: vec2<f32>, mask: u32, channel: u32) -> f32 {
    if mask == 1u {
        if channel == 0u || channel == 11u { return sample_semantic(q, 11u); }
        return 0.0;
    }
    if mask == 0u {
        var count=4u;if p.semantics.z==69u {count=semantic_bank[1u];}
        var value=0.;
        for(var i=0u;i<count;i++) {value=max(value,sample_semantic(q,i*17u+channel));}
        return value;
    }
    return sample_semantic(q, (mask-2u)*17u+channel);
}
fn primitive(r: Record, s: vec2<f32>, rgb: vec3<f32>, ai: vec2<f32>) -> f32 {
    let kind = u32(r.v[0].x);
    let a = vec2<f32>(r.v[0].w, r.v[1].x) * vec2<f32>(p.source_proxy.xy);
    let b = r.v[1].yz * vec2<f32>(p.source_proxy.xy);
    let feather = r.v[2].x;
    let density = r.v[2].y;
    var value = 0.0;
    if kind == 0u || kind == 1u {
        let v = b-a;
        let projection = ((s.x-a.x)*v.x + (s.y-a.y)*v.y) / max(v.x*v.x+v.y*v.y, 1e-12);
        if kind == 0u {
            let delta = s-a-clamp(projection, 0.0, 1.0)*v;
            let radius = max(r.v[1].w*f32(min(p.source_proxy.x,p.source_proxy.y)), 0.5);
            let distance = sqrt(delta.x*delta.x+delta.y*delta.y)/radius;
            value = falloff(distance - (1.0-feather), feather);
        } else {
            if feather == 0.0 { value = select(0.0, 1.0, projection <= 0.5); }
            else { value = 1.0 - mask_smooth((projection-(0.5-feather*0.5))/max(feather,1e-12)); }
        }
    } else if kind == 2u || kind == 7u {
        // Rotate in source pixels before dividing by the two local radii.
        var local = s - a;
        if kind == 7u {
            let axis = r.v[2].zw;
            local = vec2<f32>(dot(local, axis), dot(local, vec2<f32>(-axis.y, axis.x)));
        }
        let delta = local/max(b, vec2<f32>(0.5));
        let distance = sqrt(delta.x*delta.x+delta.y*delta.y);
        value = falloff(distance-(1.0-feather), feather);
    } else if kind == 3u {
        let luma = rgb.x*0.2126 + rgb.y*0.7152 + rgb.z*0.0722;
        value = falloff(max(r.v[0].w-luma, luma-r.v[1].x), feather);
    } else if kind == 4u {
        let delta = rgb-vec3<f32>(r.v[0].w, r.v[1].xy);
        let distance = sqrt((delta.x*delta.x+delta.y*delta.y+delta.z*delta.z)/3.0)-r.v[1].w;
        value = falloff(distance, feather);
    } else if kind == 5u {
        value = semantic(ai, u32(r.v[0].w), u32(r.v[1].x));
    }
    return clamp(value*density, 0.0, 1.0);
}
@compute @workgroup_size(8,8,1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= p.source_proxy.zw) { return; }
    let s = (vec2<f32>(id.xy)+vec2<f32>(0.5))*vec2<f32>(p.source_proxy.xy)/vec2<f32>(p.source_proxy.zw);
    let ai = s*vec2<f32>(p.semantics.xy)/vec2<f32>(p.source_proxy.xy)-vec2<f32>(0.5);
    let sample_position = min(id.xy, textureDimensions(source)-vec2<u32>(1));
    let rgb = clamp(textureLoad(source, vec2<i32>(sample_position), 0).rgb, vec3<f32>(0.0), vec3<f32>(65504.0));
    var packed = vec2<u32>(0);
    for (var slot = 0u; slot < 8u; slot++) {
        let controls = slots[slot];
        var previous = 0.0;
        var component = 0.0;
        for (var i = controls.bounds.x; i < controls.bounds.x+controls.bounds.y; i++) {
            let r = records[i];
            component = max(component, primitive(r,s,rgb,ai));
            if r.v[0].z != 0.0 {
                let kind = u32(r.v[0].x);
                let op = u32(r.v[0].y);
                if kind == 6u { previous = 1.0-previous; }
                else if op == 0u { previous = max(previous, component); }
                else if op == 1u { previous = previous*(1.0-component); }
                else { previous = previous*component; }
                component = 0.0;
            }
        }
        let coverage = select(previous, 1.0-previous, controls.bounds.w != 0u);
        let result = u32(clamp(coverage*controls.controls.x*f32(controls.bounds.z),0.0,1.0)*255.0+0.5);
        packed[slot/4u] = packed[slot/4u] | (result << ((slot%4u)*8u));
    }
    bank[id.y*p.source_proxy.z+id.x] = packed;
}

// ROI1: header (magic, owner count, extent), five words per owner, background, ROI bytes.
fn sparse_byte(at:vec2u,ch:u32)->f32 {
    let owner=ch/17u;
    let count=semantic_bank[1u];
    if owner>=count {return 0.;}
    var index=16u+count*20u+at.y*semantic_bank[2u]+at.x;
    if ch!=11u {
        let d=4u+owner*5u;
        let lo=vec2u(semantic_bank[d],semantic_bank[d+1u]);
        let hi=vec2u(semantic_bank[d+2u],semantic_bank[d+3u]);
        if any(at<lo) || any(at>=hi) {return 0.;}
        index=semantic_bank[d+4u]+((at.y-lo.y)*(hi.x-lo.x)+at.x-lo.x)*17u+ch%17u;
    }
    return f32((semantic_bank[index/4u]>>((index%4u)*8u))&255u);
}
