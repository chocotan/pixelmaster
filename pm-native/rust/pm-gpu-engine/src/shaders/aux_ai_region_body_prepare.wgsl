struct Params {
 source: vec4<u32>, output: vec4<u32>, params: vec4<u32>,
 row0: vec4<f32>, row1: vec4<f32>, letterbox: vec4<f32>,
}
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage,read> rgba: array<u32>;
@group(0) @binding(2) var<storage,read_write> vertical: array<f32>;
@group(0) @binding(3) var<storage,read_write> tensor: array<f32>;
// image 0.25 Triangle: vertical float pass, then horizontal U8 round, RGB ImageNet.
fn divide(n:f32,d:f32)->f32 {
 let q=n/d;return fma(fma(-q,d,n),1.0/d,q);
}
fn weight(i:u32, center:f32, support:f32)->f32 {
 return max(0.0,1.0-abs(divide(f32(i)-center,support)));
}
fn bounds(position:u32, source:u32, dest:u32)->vec2<u32> {
 let ratio=divide(f32(source),f32(dest)); let support=max(ratio,1.0);
 let center=fma(f32(position)+0.5,ratio,0.0);
 let left=u32(clamp(floor(center-support),0.0,f32(source-1u)));
 let right=u32(clamp(ceil(center+support),f32(left+1u),f32(source)));
 return vec2<u32>(left,right);
}
@compute @workgroup_size(8,8)
fn vertical_sample(@builtin(global_invocation_id) id:vec3<u32>) {
 if(id.x>=u.source.x || id.y>=u.output.y) {return;}
 let ratio=divide(f32(u.source.y),f32(u.output.y)); let support=max(ratio,1.0);
 let center=fma(1.0,fma(f32(id.y)+0.5,ratio,0.0),-0.5);
 let b=bounds(id.y,u.source.y,u.output.y);
 var sum=0.0;
 for(var i=b.x;i<b.y;i++) {sum+=weight(i,center,support);}
 var value=vec3<f32>(0.0);
 for(var i=b.x;i<b.y;i++) {
  let p=rgba[i*u.source.x+id.x];
  let rgb=vec3<f32>(f32(p&255u),f32((p>>8u)&255u),f32((p>>16u)&255u));
  let product=fma(rgb,vec3<f32>(divide(weight(i,center,support),sum)),vec3<f32>(0.0));
  value=fma(vec3<f32>(1.0),value,product);
 }
 let index=(id.y*u.source.x+id.x)*3u;
 vertical[index]=value.x;vertical[index+1u]=value.y;vertical[index+2u]=value.z;
}
@compute @workgroup_size(8,8)
fn horizontal_sample(@builtin(global_invocation_id) id:vec3<u32>) {
 if(id.x>=u.output.x || id.y>=u.output.y) {return;}
 let ratio=divide(f32(u.source.x),f32(u.output.x)); let support=max(ratio,1.0);
 let center=fma(1.0,fma(f32(id.x)+0.5,ratio,0.0),-0.5);
 let b=bounds(id.x,u.source.x,u.output.x);
 var sum=0.0;
 for(var i=b.x;i<b.y;i++) {sum+=weight(i,center,support);}
 var value=vec3<f32>(0.0);
 for(var i=b.x;i<b.y;i++) {
  let index=(id.y*u.source.x+i)*3u;
  let rgb=vec3<f32>(vertical[index],vertical[index+1u],vertical[index+2u]);
  let product=fma(rgb,vec3<f32>(divide(weight(i,center,support),sum)),vec3<f32>(0.0));
  value=fma(vec3<f32>(1.0),value,product);
 }
 // Rust FloatNearest uses ties away from zero, unlike WGSL round's ties to even.
 value=floor(clamp(value,vec3<f32>(0.0),vec3<f32>(255.0))+0.5);
 let mean=vec3<f32>(0.485,0.456,0.406);let stddev=vec3<f32>(0.229,0.224,0.225);
 let unit=vec3<f32>(divide(value.x,255.0),divide(value.y,255.0),divide(value.z,255.0));
 let centered=unit-mean;
 let norm=vec3<f32>(divide(centered.x,stddev.x),divide(centered.y,stddev.y),divide(centered.z,stddev.z));
 let plane=u.output.x*u.output.y;let index=id.y*u.output.x+id.x;
 tensor[index]=norm.x;tensor[plane+index]=norm.y;tensor[2u*plane+index]=norm.z;
}
