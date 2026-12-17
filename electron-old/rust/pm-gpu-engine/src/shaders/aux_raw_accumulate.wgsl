struct Params {
    source: vec4<u32>, tile: vec4<i32>, edges: vec4<u32>, region: vec4<u32>,
    output: vec4<u32>, cfa: vec4<u32>, levels: vec4<f32>, black: vec4<f32>,
    wb: vec4<f32>, camera: array<vec4<f32>,3>,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage,read> tile: array<f32>;
@group(0) @binding(2) var<storage,read_write> acc: array<vec4<f32>>;
fn ramp(d:i32)->f32 {
    let t=min((f32(d)+0.5)/64.0,1.0);return max(t*t*(3.0-2.0*t),0.001);
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3<u32>) {
    if any(id.xy>=p.region.zw) {return;}
    let offset=vec2<i32>(i32(p.edges.w&1u),i32((p.edges.w>>1u)&1u));
    let t=vec2<i32>(id.xy+p.region.xy)-p.tile.xy*2+offset;
    if any(t<vec2<i32>(0)) || any(t>=vec2<i32>(1024)) {return;}
    let c=t/2;
    let wx=min(select(1.0,ramp(c.x),p.tile.z!=0),select(1.0,ramp(511-c.x),p.tile.w!=0));
    let wy=min(select(1.0,ramp(c.y),p.edges.x!=0u),select(1.0,ramp(511-c.y),p.edges.y!=0u));
    let q=u32(t.y)*1024u+u32(t.x);
    let value=vec4<f32>(tile[q],tile[1048576u+q],tile[2097152u+q],1.0);
    let i=id.y*p.region.z+id.x;acc[i]=acc[i]+value*(wx*wy);
}
