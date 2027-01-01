// Normalize local adjustment coverage and accumulate control weights.
struct Params { ai: vec4<u32>, custom: vec4<u32>, output: vec4<u32> }
struct Record { mask: u32, semantic: u32, values: array<f32, 14> }
@group(0) @binding(0) var<storage, read> ai_bytes: array<u32>;
@group(0) @binding(1) var<storage, read> custom_bytes: array<u32>;
@group(0) @binding(2) var<storage, read> records: array<Record>;
@group(0) @binding(3) var<uniform> p: Params;
@group(0) @binding(4) var controls: texture_storage_2d_array<rgba32float, write>;
@group(0) @binding(5) var weight_image: texture_storage_2d<rgba32float, write>;

fn byte_at(index: u32, custom: bool) -> f32 {
    var word = 0u;
    if custom { word = custom_bytes[index / 4u]; }
    else { word = ai_bytes[index / 4u]; }
    return f32((word >> ((index % 4u) * 8u)) & 255u) / 255.0;
}
fn position(pixel: vec2<u32>, size: vec2<u32>) -> vec2<f32> {
    // Residual correction avoids approximate GPU division shifting pixel centers.
    let numerator = (vec2<f32>(pixel) + 0.5) * vec2<f32>(size);
    let divisor = vec2<f32>(p.output.xy);
    let q = numerator / divisor;
    let quotient = q + fma(-q, divisor, numerator) / divisor;
    return clamp(quotient - 0.5, vec2<f32>(0.0), vec2<f32>(size) - 1.0);
}
fn owner_sample(q:vec2u,size:vec3u,channel:u32,custom:bool)->f32 {
    if !custom && size.z==69u {return sparse_byte(q,channel)/255.;}
    return byte_at((q.y*size.x+q.x)*size.z+channel,custom);
}
fn sample_channel(pixel: vec2<u32>, channel: u32, custom: bool) -> f32 {
    var size = p.ai.xyz;
    if custom { size = p.custom.xyz; }
    if size.z!=69u && channel >= size.z { return 0.0; }
    let xy = position(pixel, size.xy);
    let lo = vec2<u32>(floor(xy));
    let hi = min(lo + vec2<u32>(1u), size.xy - vec2<u32>(1u));
    let t = xy - floor(xy);
    let a = owner_sample(vec2u(lo.x,lo.y),size,channel,custom);
    let b = owner_sample(vec2u(hi.x,lo.y),size,channel,custom);
    let c = owner_sample(vec2u(lo.x,hi.y),size,channel,custom);
    let d = owner_sample(vec2u(hi.x,hi.y),size,channel,custom);
    let top = a * (1.0 - t.x) + b * t.x;
    let bottom = c * (1.0 - t.x) + d * t.x;
    return top * (1.0 - t.y) + bottom * t.y;
}
fn all_people(pixel: vec2<u32>, semantic: u32) -> f32 {
    var coverage = 0.0;
    var count=4u;if p.ai.z==69u {count=ai_bytes[1u];}
    for (var person = 0u; person < count; person++) {
        coverage = max(coverage, sample_channel(pixel, person * p.ai.w + semantic, false));
    }
    return coverage;
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= p.output.xy) { return; }
    var values: array<f32, 14>;
    var weight = 0.0;
    for (var i = 0u; i < p.output.z; i++) {
        let record = records[i];
        // Every supplied record contributes coverage, even when its values are zero.
        var coverage = 0.0;
        if record.mask == 1u {
            coverage = all_people(id.xy, record.semantic);
        } else if record.mask == 2u && record.semantic == 0u {
            if p.ai.z >= 68u {
                coverage = sample_channel(id.xy, 11u, false);
            } else {
                coverage = 1.0 - all_people(id.xy, 0u);
            }
        } else if record.mask >= 3u && record.mask <= 6u {
            coverage = sample_channel(id.xy, (record.mask - 3u) * p.ai.w + record.semantic, false);
        } else if record.mask >= 7u && record.mask <= 38u && record.semantic == 0u && p.custom.w != 0u {
            coverage = sample_channel(id.xy, record.mask - 7u, true);
        }
        coverage = clamp(coverage, 0.0, 1.0);
        weight += coverage;
        for (var c = 0u; c < 14u; c++) { values[c] += record.values[c] * coverage; }
    }
    let denominator = max(1.0, weight);
    for (var layer = 0u; layer < 3u; layer++) {
        let c = layer * 4u;
        textureStore(controls, vec2<i32>(id.xy), i32(layer),
            vec4<f32>(values[c], values[c+1u], values[c+2u], values[c+3u]) / denominator);
    }
    textureStore(controls, vec2<i32>(id.xy), 3,
        vec4<f32>(values[12], values[13], 0.0, 0.0) / denominator);
    textureStore(weight_image, vec2<i32>(id.xy), vec4<f32>(min(weight, 1.0), 0.0, 0.0, 0.0));
}

// ROI1: header (magic, owner count, extent), five words per owner, background, ROI bytes.
fn sparse_byte(at:vec2u,ch:u32)->f32 {
    let owner=ch/17u;
    let count=ai_bytes[1u];
    if owner>=count {return 0.;}
    var index=16u+count*20u+at.y*ai_bytes[2u]+at.x;
    if ch!=11u {
        let d=4u+owner*5u;
        let lo=vec2u(ai_bytes[d],ai_bytes[d+1u]);
        let hi=vec2u(ai_bytes[d+2u],ai_bytes[d+3u]);
        if any(at<lo) || any(at>=hi) {return 0.;}
        index=ai_bytes[d+4u]+((at.y-lo.y)*(hi.x-lo.x)+at.x-lo.x)*17u+ch%17u;
    }
    return f32((ai_bytes[index/4u]>>((index%4u)*8u))&255u);
}
