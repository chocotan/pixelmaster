struct Params {
    source: vec4<u32>, tile: vec4<i32>, edges: vec4<u32>, region: vec4<u32>,
    output: vec4<u32>, cfa: vec4<u32>, levels: vec4<f32>, black: vec4<f32>,
    wb: vec4<f32>, camera: array<vec4<f32>,3>,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage,read> original: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> cleaned: array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> blended: array<vec4<f32>>;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3<u32>) {
    if any(id.xy>=p.output.zw) {return;}
    let i=id.y*p.output.z+id.x;let base=original[i];
    blended[i]=base+(cleaned[i]-base)*p.levels.z;
}
