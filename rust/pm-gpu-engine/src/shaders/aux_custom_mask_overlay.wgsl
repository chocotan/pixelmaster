struct Params { extent_slot: vec4<u32>, affine_x: vec4<f32>, affine_y: vec4<f32>, }
@group(0) @binding(0) var<storage, read> bank: array<u32>;
@group(0) @binding(1) var<uniform> p: Params;
@group(0) @binding(2) var output: texture_storage_2d<rgba8unorm, write>;
fn at(q: vec2<u32>) -> f32 {
    let slot = p.extent_slot.z;
    let words = max(p.extent_slot.w, 1u);
    let word = bank[(q.y * p.extent_slot.x + q.x) * words + slot / 4u];
    return f32((word >> ((slot % 4u) * 8u)) & 255u);
}
@compute @workgroup_size(8,8,1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(output)) { return; }
    let center = vec2<f32>(id.xy)+vec2<f32>(0.5);
    let pos = vec2<f32>(p.affine_x.x*center.x+p.affine_x.y*center.y+p.affine_x.z,
        p.affine_y.x*center.x+p.affine_y.y*center.y+p.affine_y.z);
    let size = vec2<f32>(p.extent_slot.xy);
    if any(pos < vec2f(0.0)) || any(pos > size) {
        textureStore(output,vec2<i32>(id.xy),vec4f(1.0,0.0,0.0,0.0));
        return;
    }
    let q = clamp(pos-0.5,vec2f(0.0),size-1.0);
    let base = vec2<u32>(floor(q));
    let next = min(base+vec2<u32>(1),p.extent_slot.xy-vec2<u32>(1));
    let f = q-floor(q);
    let top = at(base)*(1.0-f.x)+at(vec2<u32>(next.x,base.y))*f.x;
    let bottom = at(vec2<u32>(base.x,next.y))*(1.0-f.x)+at(next)*f.x;
    let alpha = floor(top*(1.0-f.y)+bottom*f.y+0.5);
    textureStore(output,vec2<i32>(id.xy),vec4<f32>(1.0,0.0,0.0,alpha/255.0));
}
