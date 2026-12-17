struct Params {
 source: vec4<u32>, output: vec4<u32>, params: vec4<u32>,
 row0: vec4<f32>, row1: vec4<f32>, letterbox: vec4<f32>,
}
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage,read> classes: array<u32>;
@group(0) @binding(2) var<storage,read> rgba: array<u32>;
@group(0) @binding(3) var<storage,read_write> reference: array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> small_mask: array<u32>;
@group(0) @binding(5) var<storage,read_write> output: array<u32>;
fn chroma(p:u32)->vec2<f32> {
 let r=f32(p&255u);let g=f32((p>>8u)&255u);let b=f32((p>>16u)&255u);
 return vec2<f32>(128.0-0.168736*r-0.331264*g+0.5*b,128.0+0.5*r-0.418688*g-0.081312*b);
}
// Match the native RDom reduction order and keep only two floats of metadata.
@compute @workgroup_size(1)
fn chroma_reference() {
 var sum=vec2<f32>(0.0); var count=0u;
 for(var y=0u;y<u.source.y;y++) {for(var x=0u;x<u.source.x;x++) {
  let i=y*u.source.x+x; if(classes[i]==11u) {sum+=chroma(rgba[i]);count++;}
 }}
 var value=vec2<f32>(0.42*255.0,0.60*255.0);
 if(count>0u) {value=sum/f32(count);}
 reference[0]=vec4<f32>(value,0.0,0.0);
}
@compute @workgroup_size(8,8)
fn morphology(@builtin(global_invocation_id) id:vec3<u32>) {
 if(id.x>=u.source.x || id.y>=u.source.y) {return;}
 let i=id.y*u.source.x+id.x; let c=classes[i]; var near=false;
 for(var dy=-14;dy<=14;dy++) {for(var dx=-14;dx<=14;dx++) {
  if(dx*dx+dy*dy>196) {continue;}
  let x=i32(id.x)+dx;let y=i32(id.y)+dy;
  if(x<0 || y<0 || x>=i32(u.source.x) || y>=i32(u.source.y)) {continue;}
  let cls=classes[u32(y)*u.source.x+u32(x)];near=near || (cls>=12u && cls<=15u);
 }}
 let delta=chroma(rgba[i])-reference[0].xy;
 let gated=near && sqrt(delta.x*delta.x+delta.y*delta.y)<=34.0;
 small_mask[i]=select(0u,255u,(c>=11u && c<=15u)||gated);
}
fn divide(n:f32,d:f32)->f32 {
 let q=n/d; return fma(fma(-q,d,n),1.0/d,q);
}
@compute @workgroup_size(8,8)
fn resample(@builtin(global_invocation_id) id:vec3<u32>) {
 if(id.x>=u.output.x || id.y>=u.output.y) {return;}
 let x=min(u32(divide(fma(f32(id.x)+0.5,f32(u.source.x),0.0),f32(u.output.x))),u.source.x-1u);
 let y=min(u32(divide(fma(f32(id.y)+0.5,f32(u.source.y),0.0),f32(u.output.y))),u.source.y-1u);
 output[id.y*u.output.x+id.x]=small_mask[y*u.source.x+x];
}
