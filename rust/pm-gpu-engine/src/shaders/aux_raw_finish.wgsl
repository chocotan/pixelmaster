@group(0) @binding(0) var<storage,read> prepared: array<f32>;
@group(0) @binding(1) var<storage,read> prediction: array<f32>;
@group(0) @binding(2) var<storage,read> gains: array<f32>;
@group(0) @binding(3) var<storage,read_write> finished: array<f32>;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3<u32>) {
    if any(id.xy>=vec2<u32>(1024)) {return;}
    let ix=id.x/2u;let iy=id.y/2u;var maximum=0.0;
    for(var dy=-1;dy<=1;dy++) {for(var dx=-1;dx<=1;dx++) {
        let x=u32(clamp(i32(ix)+dx,0,511));let y=u32(clamp(i32(iy)+dy,0,511));
        let q=y*512u+x;
        maximum=max(maximum,max(max(prepared[q],prepared[262144u+q]),max(prepared[524288u+q],prepared[786432u+q])));
    }}
    // Clamp the affine result before evaluating the cubic to preserve f32 rounding.
    let scaled=clamp(maximum*0x1.0aaaacp+5f,32.0,33.0);
    let t=scaled-32.0;let square=t*t;let factor=67.0-(scaled+scaled);
    let q=iy*512u+ix;
    let plain=vec3<f32>(prepared[q],(prepared[262144u+q]+prepared[524288u+q])*0.5,prepared[786432u+q]);
    for(var c=0u;c<3u;c++) {
        let at=c*1048576u+id.y*1024u+id.x;let n=prediction[at];let d=gains[c];
        let quotient=n/d;let v=quotient+fma(-quotient,d,n)/d;
        let weighted=fma(plain[c]-v,factor,0.0);
        finished[at]=fma(weighted,square,0.0)+v;
    }
}
