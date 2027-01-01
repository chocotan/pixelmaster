// Byte-domain display resize: the source is the existing final RGBA8 quantization, never linear/FP16.
struct Span {
    lo: u32,
    hi: u32,
    first: f32,
    last: f32,
    inv: f32,
    fixed: u32,
}
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var horizontal: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var<storage, read> spans: array<Span>;
@group(0) @binding(4) var<uniform> dims: vec4<u32>;
@group(0) @binding(5) var intermediate: texture_2d<f32>;
@group(0) @binding(6) var reference: texture_2d<f32>;
@group(0) @binding(7) var display_source: texture_2d<f32>;

fn bytes_at(x: u32, y: u32) -> vec4<f32> {
    return floor(textureLoad(src, vec2<i32>(i32(x), i32(y)), 0) * 255.0 + 0.5);
}

// Same byte-domain area integral as the settled SDK display. Express each
// axis in units of 1/display_size so odd dimensions have exact cell edges.
@compute @workgroup_size(8, 8)
fn project_residual(@builtin(global_invocation_id) id: vec3u) {
    let display_size = textureDimensions(dst);
    if any(id.xy >= display_size) { return; }
    let size = textureDimensions(src);
    let start = id.xy * size;
    let end = start + size;
    let lo = start / display_size;
    let hi = (end + display_size - vec2u(1u)) / display_size;
    var sum = vec3f(0.0);
    for (var y = lo.y; y < hi.y; y++) {
        let wy = min(end.y, (y + 1u) * display_size.y) - max(start.y, y * display_size.y);
        for (var x = lo.x; x < hi.x; x++) {
            let wx = min(end.x, (x + 1u) * display_size.x) - max(start.x, x * display_size.x);
            let base = floor(textureLoad(reference, vec2i(i32(x), i32(y)), 0).rgb * 255.0 + 0.5);
            sum += (bytes_at(x, y).rgb - base) * f32(wx * wy);
        }
    }
    let live = textureLoad(display_source, vec2i(id.xy), 0);
    let rgb = floor(live.rgb * 255.0 + 0.5) + sum / f32(size.x * size.y);
    let rounded = clamp(floor(rgb + 0.5), vec3f(0.0), vec3f(255.0));
    textureStore(dst, vec2i(id.xy), vec4f(rounded / 255.0, live.a));
}

// Keep product rounding before addition: contraction into FMA changes CPU half-byte ties.
// Byte-domain values times axis weights stay below 256, so this bound changes no value.
fn weighted(value: vec4<f32>, weight: f32) -> vec4<f32> {
    return min(value * weight, vec4<f32>(65536.0));
}

@compute @workgroup_size(8, 8)
fn resize_horizontal(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= dims.z || id.y >= dims.y { return; }
    let s = spans[id.x];
    var v = weighted(bytes_at(s.lo, id.y), s.first);
    if dims.z < dims.x {
        if s.hi > s.lo {
            for (var x = s.lo + 1u; x < s.hi; x++) { v += bytes_at(x, id.y); }
            v += weighted(bytes_at(s.hi, id.y), s.last);
        }
        v *= s.inv;
    } else {
        v += weighted(bytes_at(s.hi, id.y), s.last);
    }
    textureStore(horizontal, vec2<i32>(id.xy), v);
}

@compute @workgroup_size(8, 8)
fn resize_vertical(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= dims.z || id.y >= dims.w { return; }
    let s = spans[dims.z + id.y];
    var v = weighted(textureLoad(intermediate, vec2<i32>(i32(id.x), i32(s.lo)), 0), s.first);
    if dims.w < dims.y {
        if s.hi > s.lo {
            for (var y = s.lo + 1u; y < s.hi; y++) {
                v += textureLoad(intermediate, vec2<i32>(i32(id.x), i32(y)), 0);
            }
            v += weighted(textureLoad(intermediate, vec2<i32>(i32(id.x), i32(s.hi)), 0), s.last);
        }
        v *= s.inv;
    } else {
        v += weighted(textureLoad(intermediate, vec2<i32>(i32(id.x), i32(s.hi)), 0), s.last);
    }
    // Rust f32::round rounds positive ties up; WGSL round uses ties-to-even.
    let rounded = floor(v) + select(vec4<f32>(0.0), vec4<f32>(1.0), v - floor(v) >= vec4<f32>(0.5));
    textureStore(dst, vec2<i32>(id.xy), clamp(rounded, vec4<f32>(0.0), vec4<f32>(255.0)) / 255.0);
}

@compute @workgroup_size(8, 8)
fn resize_upscale(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= dims.z || id.y >= dims.w { return; }
    let x = spans[id.x];
    let y = spans[dims.z + id.y];
    let top = vec4<u32>(bytes_at(x.lo, y.lo)) * (256u - x.fixed)
        + vec4<u32>(bytes_at(x.hi, y.lo)) * x.fixed;
    let bottom = vec4<u32>(bytes_at(x.lo, y.hi)) * (256u - x.fixed)
        + vec4<u32>(bytes_at(x.hi, y.hi)) * x.fixed;
    let value = (top * (256u - y.fixed) + bottom * y.fixed + vec4<u32>(32768u)) >> vec4<u32>(16u);
    textureStore(dst, vec2<i32>(id.xy), vec4<f32>(value) / 255.0);
}
