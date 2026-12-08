// Approved v2 SSE4.1 AOT HLF surface reduction; Host/FMA keeps its original tree.
struct HlfSse41Sum {sum:vec3f,norm:vec3f}
fn hlf_sse41_mul(a:vec3f,b:vec3f)->vec3f {return fma(a,b,vec3f(0.));}
fn hlf_sse41_add(a:vec3f,b:vec3f)->vec3f {return fma(vec3f(1.),a,b);}
fn hlf_sse41_reduce(center:vec3f,values:array<vec3f,14>,weights:array<vec3f,14>)->HlfSse41Sum {
    // Constant parameter-array indices avoid the isolated NVIDIA by-value array bug.
    let products=array<vec3f,14>(
        hlf_sse41_mul(weights[0],values[0]), hlf_sse41_mul(weights[1],values[1]),
        hlf_sse41_mul(weights[2],values[2]), hlf_sse41_mul(weights[3],values[3]),
        hlf_sse41_mul(weights[4],values[4]), hlf_sse41_mul(weights[5],values[5]),
        hlf_sse41_mul(weights[6],values[6]), hlf_sse41_mul(weights[7],values[7]),
        hlf_sse41_mul(weights[8],values[8]), hlf_sse41_mul(weights[9],values[9]),
        hlf_sse41_mul(weights[10],values[10]), hlf_sse41_mul(weights[11],values[11]),
        hlf_sse41_mul(weights[12],values[12]), hlf_sse41_mul(weights[13],values[13]));
    // pm_u5_prepare_portraiture HLF H +0x328c..0x3665: separate multiply/add groups.
    let a=hlf_sse41_add(products[0],products[1]);
    let b=hlf_sse41_add(hlf_sse41_add(products[3],products[2]),products[5]);
    let c=hlf_sse41_add(hlf_sse41_add(hlf_sse41_add(products[7],products[6]),products[8]),products[9]);
    let d=hlf_sse41_add(hlf_sse41_add(hlf_sse41_add(products[11],products[10]),products[12]),products[13]);
    let sum=hlf_sse41_add(hlf_sse41_add(hlf_sse41_add(hlf_sse41_add(hlf_sse41_add(center,products[4]),a),b),c),d);
    // +0x3668..0x373d: denominator has a different reduction tree.
    let da=hlf_sse41_add(hlf_sse41_add(weights[3],weights[1]),hlf_sse41_add(weights[0],weights[4]));
    let db=hlf_sse41_add(hlf_sse41_add(hlf_sse41_add(weights[5],weights[2]),weights[6]),da);
    let dc=hlf_sse41_add(hlf_sse41_add(hlf_sse41_add(hlf_sse41_add(weights[8],weights[7]),weights[9]),weights[10]),db);
    let norm=hlf_sse41_add(hlf_sse41_add(hlf_sse41_add(hlf_sse41_add(weights[12],weights[11]),weights[13]),dc),vec3f(1.));
    return HlfSse41Sum(sum,norm);
}
