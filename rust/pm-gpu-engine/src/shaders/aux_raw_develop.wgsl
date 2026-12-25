struct Params {
    source: vec4<u32>, tile: vec4<i32>, edges: vec4<u32>, region: vec4<u32>,
    output: vec4<u32>, cfa: vec4<u32>, levels: vec4<f32>, black: vec4<f32>,
    wb: vec4<f32>, camera: array<vec4<f32>,3>,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage,read> acc: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read_write> developed: array<vec4<f32>>;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3<u32>) {
    if any(id.xy>=p.output.zw) {return;}
    let o=id.xy+p.output.xy;var s=o;
    if (p.edges.z&4u)!=0u {s=o.yx;}
    if (p.edges.z&1u)!=0u {s.x=p.source.x-1u-s.x;}
    if (p.edges.z&2u)!=0u {s.y=p.source.y-1u-s.y;}
    s-=p.region.xy;let value=acc[s.y*p.region.z+s.x];let denom=max(value.w,1.0e-12);
    let second=select(p.wb.y,p.wb.w,p.wb.w>0.0);
    let minwb=min(min(p.wb.x,p.wb.y),min(p.wb.z,second));
    let red=value.x/denom*p.wb.x/minwb;let green=value.y/denom*p.wb.y/minwb;
    let blue=value.z/denom*p.wb.z/minwb;let second_green=value.y/denom*second/minwb;
    var rgb=vec3<f32>(0.0);
    for(var c=0u;c<3u;c++) {
        rgb[c]=((red*p.camera[c].x+green*p.camera[c].y)+blue*p.camera[c].z)+second_green*p.camera[c].w;
    }
    developed[id.y*p.output.z+id.x]=vec4<f32>(clamp(rgb,vec3<f32>(0.0),vec3<f32>(1.0)),1.0);
}
