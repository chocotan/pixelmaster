struct Params {
    source: vec4<u32>, tile: vec4<i32>, edges: vec4<u32>, region: vec4<u32>,
    output: vec4<u32>, cfa: vec4<u32>, levels: vec4<f32>, black: vec4<f32>,
    wb: vec4<f32>, camera: array<vec4<f32>,3>,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage,read> prepared: array<f32>;
@group(0) @binding(2) var<storage,read> prediction: array<f32>;
@group(0) @binding(3) var<storage,read_write> partials: array<u32>;
@group(0) @binding(4) var<storage,read_write> gains: array<f32>;
// Float ratios use a balanced reduction; the dark threshold uses exact u64 pairs.
// Prepared U16 normalization/green averaging has no nonzero bits below 2^-40.
// Saturating at 1024 is safe: 0.003 * valid_cells is always less than 787.
var<workgroup> sums: array<vec3<f32>,256>;
var<workgroup> outs: array<vec3<f32>,256>;
var<workgroup> exact_lo: array<vec3<u32>,256>;
var<workgroup> exact_hi: array<vec3<u32>,256>;
fn fixed(value:f32)->vec2<u32> {
    if value==0.0 {return vec2<u32>(0u);}
    let bits=bitcast<u32>(min(value,1024.0));
    let significand=(bits&0x7fffffu)|0x800000u;
    let shift=((bits>>23u)&255u)-110u;
    if shift==0u {return vec2<u32>(significand,0u);}
    return vec2<u32>(significand<<shift,significand>>(32u-shift));
}
fn exact_add(lane:u32,other:u32) {
    let lo=exact_lo[lane]+exact_lo[other];
    let hi=exact_hi[lane]+exact_hi[other]+select(vec3<u32>(0u),vec3<u32>(1u),lo<exact_lo[lane]);
    exact_lo[lane]=select(lo,vec3<u32>(0u),hi>=vec3<u32>(262144u));
    exact_hi[lane]=min(hi,vec3<u32>(262144u));
}
fn reduce(lane:u32) {
    workgroupBarrier();
    for(var stride=128u;stride>0u;stride/=2u) {
        if lane<stride {sums[lane]+=sums[lane+stride];outs[lane]+=outs[lane+stride];exact_add(lane,lane+stride);}
        workgroupBarrier();
    }
}
@compute @workgroup_size(256)
fn partial(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let i=group.x*256u+lane;let x=i%512u;let y=i/512u;
    let valid=x>=u32(p.tile.z)*32u && x<512u-u32(p.tile.w)*32u
        && y>=p.edges.x*32u && y<512u-p.edges.y*32u;
    var a=vec3<f32>(0.0);var b=vec3<f32>(0.0);
    if valid {
        a=vec3<f32>(prepared[i],(prepared[262144u+i]+prepared[524288u+i])*0.5,prepared[786432u+i]);
        for(var c=0u;c<3u;c++) {
            let q=c*1048576u+2u*y*1024u+2u*x;
            b[c]=((prediction[q]+prediction[q+1u])+prediction[q+1024u])+prediction[q+1025u];
        }
        b*=0.25;
    }
    sums[lane]=a;outs[lane]=b;
    for(var c=0u;c<3u;c++) {let v=fixed(a[c]);exact_lo[lane][c]=v.x;exact_hi[lane][c]=v.y;}
    reduce(lane);
    if lane==0u {
        for(var c=0u;c<3u;c++) {
            partials[group.x*12u+c]=bitcast<u32>(sums[0][c]);partials[group.x*12u+c+3u]=bitcast<u32>(outs[0][c]);
            partials[group.x*12u+c+6u]=exact_lo[0][c];partials[group.x*12u+c+9u]=exact_hi[0][c];
        }
        if group.x==0u {partials[12288u]=(512u-u32(p.tile.z+p.tile.w)*32u)*(512u-(p.edges.x+p.edges.y)*32u);}
    }
}
fn multiply_count(a:u32,b:u32)->vec2<u32> {
    let a0=a&65535u;let a1=a>>16u;let b0=b&65535u;let b1=b>>16u;
    let low=a0*b0;let middle=a1*b0+(low>>16u);let middle_low=(middle&65535u)+a0*b1;
    return vec2<u32>((middle_low<<16u)|(low&65535u),a1*b1+(middle>>16u)+(middle_low>>16u));
}
@compute @workgroup_size(256)
fn finish_gain(@builtin(local_invocation_index) lane:u32) {
    var a=vec3<f32>(0.0);var b=vec3<f32>(0.0);var lo=vec3<u32>(0u);var hi=vec3<u32>(0u);
    for(var j=0u;j<4u;j++) {for(var c=0u;c<3u;c++) {
        let q=(lane+j*256u)*12u;
        a[c]+=bitcast<f32>(partials[q+c]);b[c]+=bitcast<f32>(partials[q+c+3u]);
        let next_lo=lo[c]+partials[q+c+6u];
        hi[c]+=partials[q+c+9u]+select(0u,1u,next_lo<lo[c]);lo[c]=next_lo;
        if hi[c]>=262144u {hi[c]=262144u;lo[c]=0u;}
    }}
    sums[lane]=a;outs[lane]=b;exact_lo[lane]=lo;exact_hi[lane]=hi;reduce(lane);
    if lane==0u {
        let threshold=multiply_count(fixed(0.003).x,partials[12288u]);
        for(var c=0u;c<3u;c++) {
            let valid=exact_hi[0][c]>threshold.y || (exact_hi[0][c]==threshold.y && exact_lo[0][c]>=threshold.x);
            var value=1000000.0;
            if valid && outs[0][c]>0.0 {value=outs[0][c]/sums[0][c];}
            gains[c]=clamp(value,950000.0,1050000.0);
        }
    }
}
