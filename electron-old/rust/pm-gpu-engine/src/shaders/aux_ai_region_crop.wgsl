struct Params {
 source: vec4<u32>, output: vec4<u32>, params: vec4<u32>,
 row0: vec4<f32>, row1: vec4<f32>, letterbox: vec4<f32>,
}
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage,read> source: array<vec4<f32>>;
@group(0) @binding(2) var<storage,read_write> output: array<u32>;
fn at(x:i32,y:i32)->vec3<f32> {
 return source[u32(clamp(y,0,i32(u.source.y)-1))*u.source.x+u32(clamp(x,0,i32(u.source.x)-1))].rgb;
}
fn linear(a:vec3<f32>,b:vec3<f32>,f:f32)->vec3<f32> {return a*(1.0-f)+b*f;}
fn quantize(v:f32)->u32 {
 var a=v;
 if((bitcast<u32>(v)&0x7fffffffu)>0x477fe000u) {a=0.0;}
 a=max(a,0.0);
 let gamma=select(1.055*pow(a,1.0/2.4)-0.055,a*12.92,a<=0.0031308);
 return u32(clamp(gamma,0.0,1.0)*255.0+0.5);
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3<u32>) {
 if(id.x>=u.output.x || id.y>=u.output.y) {return;}
 let x=f32(id.x)+0.5; let y=f32(id.y)+0.5;
 let sx=fma(1.0,fma(1.0,fma(u.row0.x,x,0.0),fma(u.row0.y,y,0.0)),u.row0.z);
 let sy=fma(1.0,fma(1.0,fma(u.row1.x,x,0.0),fma(u.row1.y,y,0.0)),u.row1.z);
 let ix=i32(floor(sx)); let iy=i32(floor(sy)); let fx=sx-floor(sx); let fy=sy-floor(sy);
 let v=linear(linear(at(ix,iy),at(ix+1,iy),fx),linear(at(ix,iy+1),at(ix+1,iy+1),fx),fy);
 output[id.y*u.output.x+id.x]=quantize(v.r)|(quantize(v.g)<<8u)|(quantize(v.b)<<16u)|0xff000000u;
}
