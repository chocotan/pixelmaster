struct Params {
 source: vec4<u32>, output: vec4<u32>, params: vec4<u32>,
 row0: vec4<f32>, row1: vec4<f32>, letterbox: vec4<f32>,
}
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage,read> original: array<u32>;
@group(0) @binding(2) var<storage,read> prediction: array<f32>;
@group(0) @binding(3) var<storage,read> mask: array<u32>;
@group(0) @binding(4) var<storage,read_write> output: array<u32>;
fn finite(v:f32)->f32 {
 if((bitcast<u32>(v)&0x7fffffffu)>0x477fe000u) {return 0.0;} return v;
}
// Refine the GPU reciprocal quotient to native f32 division before floor.
fn divide(n:f32,d:f32)->f32 {
 let q=n/d; return fma(fma(-q,d,n),1.0/d,q);
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3<u32>) {
 if(id.x>=u.output.x || id.y>=u.output.y) {return;}
 let w=u.output.x;let h=u.output.y;let i=id.y*w+id.x;
 let scale=min(divide(f32(u.source.x),f32(w)),divide(f32(u.source.y),f32(h)));
 let sw=max(1u,u32(floor(fma(f32(w),scale,0.5))));let sh=max(1u,u32(floor(fma(f32(h),scale,0.5))));
 let ox=(u.source.x-sw)/2u;let oy=(u.source.y-sh)/2u;
 let px=min(u32(floor(fma(1.0,divide(fma(f32(id.x)+0.5,f32(sw),0.0),f32(w)),f32(ox)))),u.source.x-1u);
 let py=min(u32(floor(fma(1.0,divide(fma(f32(id.y)+0.5,f32(sh),0.0),f32(h)),f32(oy)))),u.source.y-1u);
 var coverage=0.0;
 for(var dy=-4;dy<=4;dy++) {for(var dx=-4;dx<=4;dx++) {
  let x=i32(id.x)+dx;let y=i32(id.y)+dy;
  if(x<0 || y<0 || x>=i32(w) || y>=i32(h)) {continue;}
  let weight=exp(-f32(dx*dx+dy*dy)/8.0);
  coverage+=weight*f32(mask[u32(y)*w+u32(x)])/255.0;
 }}
 let inside=mask[i]!=0u;let alpha=clamp(coverage/23.990704,0.0,1.0);let packed=original[i];
 var result=0u;
 for(var c=0u;c<3u;c++) {
  let src=f32((packed>>(c*8u))&255u);
  let pred=clamp(finite(prediction[c*u.source.x*u.source.y+py*u.source.x+px]),0.0,255.0);
  var value=src;if(inside) {value=src*(1.0-alpha)+pred*alpha;}
  result|=u32(clamp(value,0.0,255.0)+0.5)<<(c*8u);
 }
 let covered=(inside && alpha>0.0) || ((packed>>24u)!=0u);
 output[i]=result|select(0u,4278190080u,covered);
}
