struct Params {
    source: vec4<u32>, tile: vec4<i32>, edges: vec4<u32>, region: vec4<u32>,
    output: vec4<u32>, cfa: vec4<u32>, levels: vec4<f32>, black: vec4<f32>,
    wb: vec4<f32>, camera: array<vec4<f32>,3>,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage,read> raw: array<u32>;
@group(0) @binding(2) var<storage,read> pattern: array<u32>;
@group(0) @binding(3) var<storage,read_write> prepared: array<f32>;
fn reflected(v:i32,n:u32)->u32 {
    let period=2u*(n-1u);let q=u32(abs(v))%period;
    return select(period-q,q,q<n);
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3<u32>) {
    if any(id.xy>=vec2<u32>(512)) {return;}
    for(var c=0u;c<4u;c++) {
        let rx=i32(p.edges.w&1u);let ry=i32((p.edges.w>>1u)&1u);
        let sx=reflected(2*(i32(id.x)+p.tile.x)-rx+i32(c%2u),p.source.x);
        let sy=reflected(2*(i32(id.y)+p.tile.y)-ry+i32(c/2u),p.source.y);
        let channel=p.cfa[(sy%2u)*2u+sx%2u];
        let black=p.levels.x+p.black[channel]+f32(pattern[(sy%p.source.w)*p.source.z+sx%p.source.z]);
        let local=(id.y*2u+c/2u)*1024u+id.x*2u+c%2u;
        let value=f32((raw[local/2u]>>((local%2u)*16u))&65535u);
        let numerator=max(value-black,0.0);let denominator=p.levels.y-p.levels.x;
        let q=numerator/denominator;
        // Correct reciprocal approximation: gain's 0.003 branch sees these exact f32 values.
        prepared[c*512u*512u+id.y*512u+id.x]=q+fma(-q,denominator,numerator)/denominator;
    }
}
