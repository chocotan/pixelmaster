struct Params {
 source: vec4<u32>, output: vec4<u32>, params: vec4<u32>,
 row0: vec4<f32>, row1: vec4<f32>, letterbox: vec4<f32>,
}
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage,read> classes: array<u32>;
@group(0) @binding(2) var<storage,read> rgba: array<u32>;
@group(0) @binding(3) var<storage,read_write> reference: array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> hard_mask: array<u32>;
@group(0) @binding(5) var<storage,read_write> output: array<u32>;
@group(0) @binding(6) var<storage,read> logits: array<f32>;
fn chroma(p:u32)->vec2<f32> {
 let rgb=vec3<f32>(f32(p&255u),f32((p>>8u)&255u),f32((p>>16u)&255u))/255.0;
 let y=fma(1.0,fma(1.0,0.2126*rgb.x,0.7152*rgb.y),0.0722*rgb.z);
 return vec2<f32>((rgb.z-y)*0.5+0.5,(rgb.x-y)*0.5+0.5);
}
@compute @workgroup_size(1)
fn body_chroma() {
 var sum=vec2<f32>(0.0);var count=0u;
 for(var y=0u;y<u.source.y;y++) {for(var x=0u;x<u.source.x;x++) {
  if(classes[y*u.source.x+x]==3u) {
   let px=min(x*u.output.x/u.source.x,u.output.x-1u);
   let py=min(y*u.output.y/u.source.y,u.output.y-1u);
   sum+=chroma(rgba[py*u.output.x+px]);count++;
  }
 }}
 var value=vec2<f32>(0.0);
 if(count>8u) {value=sum/f32(count);}
 reference[0]=vec4<f32>(value,f32(count),0.0);
}
fn linear(a:f32,b:f32,t:f32)->f32 {
 return fma(1.0,fma(a,1.0-t,0.0),fma(b,t,0.0));
}
fn skin(c:u32)->bool {
 return c==5u || c==6u || c==7u || c==8u || c==11u || c==12u || c==14u
  || c==15u || c==16u || c==17u || c==20u || c==21u || c==22u;
}
@compute @workgroup_size(8,8)
fn body_semantic(@builtin(global_invocation_id) id:vec3<u32>) {
 if(id.x>=u.output.x || id.y>=u.output.y) {return;}
 // Preserve the real caller's +1.5 pixel convention and clamp before floor.
 let sx=clamp((f32(id.x)+1.5)*f32(u.source.x)/f32(u.output.x)-0.5,0.0,f32(u.source.x-1u));
 let sy=clamp((f32(id.y)+1.5)*f32(u.source.y)/f32(u.output.y)-0.5,0.0,f32(u.source.y-1u));
 let x0=u32(floor(sx));let y0=u32(floor(sy));
 let x1=min(x0+1u,u.source.x-1u);let y1=min(y0+1u,u.source.y-1u);
 let tx=sx-f32(x0);let ty=sy-f32(y0);let plane=u.source.x*u.source.y;
 var best=0u;var maximum=bitcast<f32>(0xff800000u);
 for(var c=0u;c<29u;c++) {
  let b=c*plane;
  let top=linear(logits[b+y0*u.source.x+x0],logits[b+y0*u.source.x+x1],tx);
  let bottom=linear(logits[b+y1*u.source.x+x0],logits[b+y1*u.source.x+x1],tx);
  let value=linear(top,bottom,ty);
  if(value>maximum) {maximum=value;best=c;}
 }
 hard_mask[id.y*u.output.x+id.x]=select(0u,255u,skin(best));
}
@compute @workgroup_size(8,8)
fn body_finish(@builtin(global_invocation_id) id:vec3<u32>) {
 if(id.x>=u.output.x || id.y>=u.output.y) {return;}
 let index=id.y*u.output.x+id.x;let inside=hard_mask[index]>=128u;
 let scale=f32(max(u.output.x,u.output.y))/1024.0;
 let outward=max(1u,u32(floor(2.0*scale+0.5)));
 let inward=max(1u,u32(floor(3.0*scale+0.5)));
 let limit=(outward+inward+2u)*4u;let radius=i32((limit+2u)/3u);
 var distance=limit;
 for(var dy=-radius;dy<=radius;dy++) {for(var dx=-radius;dx<=radius;dx++) {
  let x=i32(id.x)+dx;let y=i32(id.y)+dy;
  if(x<0 || y<0 || x>=i32(u.output.x) || y>=i32(u.output.y)) {continue;}
  if((hard_mask[u32(y)*u.output.x+u32(x)]>=128u)!=inside) {
   let ax=u32(abs(dx));let ay=u32(abs(dy));
   distance=min(distance,3u*max(ax,ay)+min(ax,ay));
  }
 }}
 var level=f32(outward*3u)+f32(distance);
 if(!inside) {level=f32(outward*3u)-f32(distance)+3.0;}
 var value=u32(clamp(floor(level/f32((outward+inward)*3u)*255.0+0.5),0.0,255.0));
 if(value>0u && reference[0].z>8.0) {
  let d=chroma(rgba[index])-reference[0].xy;
  let score=exp(-(d.x*d.x+d.y*d.y)/(2.0*0.09*0.09));
  if(score<0.5) {value=0u;}
 }
 output[index]=value;
}
