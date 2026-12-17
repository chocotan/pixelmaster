struct Domain { output_origin: vec2u, input_origin: vec2u, full_input: vec2u, output_extent: vec2u }
@group(0) @binding(0) var input: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> domain: Domain;
fn at(global: vec2u) -> vec4f {
    let clamped=min(global,domain.full_input-1u);
    return textureLoad(input,vec2i(clamped-domain.input_origin),0);
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy>=domain.output_extent) { return; }
    let xy=(domain.output_origin+id.xy)*2u;
    let a=at(xy); let b=at(xy+vec2u(1,0));
    let c=at(xy+vec2u(0,1)); let d=at(xy+vec2u(1,1));
    // Same SourceMip left-associated F32 average; repeat odd global edges before window addressing.
    let sum=((a+b)+c)+d;
    textureStore(output,vec2i(id.xy),sum*0.25);
}
