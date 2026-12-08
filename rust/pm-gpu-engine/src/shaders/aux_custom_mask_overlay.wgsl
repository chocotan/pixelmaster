struct Params { extent_slot: vec4<u32>, affine_x: vec4<f32>, affine_y: vec4<f32>, }
@group(0) @binding(0) var<storage, read> bank: array<vec2<u32>>;
@group(0) @binding(1) var<uniform> p: Params;
@group(0) @binding(2) var output: texture_storage_2d<rgba8unorm, write>;
fn at(q: vec2<u32>) -> f32 {
    let slot = p.extent_slot.z;
    return f32((bank[q.y*p.extent_slot.x+q.x][slot/4u] >> ((slot%4u)*8u)) & 255u);
}
@compute @workgroup_size(8,8,1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(output)) { return; }
    let center = vec2<f32>(id.xy)+vec2<f32>(0.5);
    let q = vec2<f32>(p.affine_x.x*center.x+p.affine_x.y*center.y+p.affine_x.z,
        p.affine_y.x*center.x+p.affine_y.y*center.y+p.affine_y.z)-vec2<f32>(0.5);
    // Native clamps floor(q) first, then obtains +1 neighbours from that clamped
    // index. Retain its fractional part even for coordinates outside the bank.
    let base = vec2<u32>(clamp(vec2<i32>(floor(q)),vec2<i32>(0),vec2<i32>(p.extent_slot.xy)-vec2<i32>(1)));
    let next = min(base+vec2<u32>(1),p.extent_slot.xy-vec2<u32>(1));
    let f = q-floor(q);
    let top = at(base)*(1.0-f.x)+at(vec2<u32>(next.x,base.y))*f.x;
    let bottom = at(vec2<u32>(base.x,next.y))*(1.0-f.x)+at(next)*f.x;
    let alpha = round(top*(1.0-f.y)+bottom*f.y);
    textureStore(output,vec2<i32>(id.xy),vec4<f32>(1.0,0.0,0.0,alpha/255.0));
}
