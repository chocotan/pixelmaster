struct Params {
 source: vec4<u32>, output: vec4<u32>, params: vec4<u32>,
 row0: vec4<f32>, row1: vec4<f32>, letterbox: vec4<f32>,
}
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage,read> rgba: array<u32>;
@group(0) @binding(2) var<storage,read> mask: array<u32>;
@group(0) @binding(3) var<storage,read_write> tensor: array<f32>;
fn finite(v:f32)->f32 {
 if ((bitcast<u32>(v)&0x7fffffffu)>0x477fe000u) {return 0.0;} return v;
}
fn at(x:i32,y:i32,c:u32)->f32 {
 if ((u.params.x==1u || u.params.x==2u) && (x<0 || y<0 || x>=i32(u.source.x) || y>=i32(u.source.y))) {return 0.0;}
 let xx=u32(clamp(x,0,i32(u.source.x)-1)); let yy=u32(clamp(y,0,i32(u.source.y)-1));
 return f32((rgba[yy*u.source.x+xx]>>(c*8u))&255u);
}
fn divide(n:f32,d:f32)->f32 {
 let q=n/d; return fma(fma(-q,d,n),1.0/d,q);
}
fn linear(a:f32,b:f32,f:f32)->f32 {return a*(1.0-f)+b*f;}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3<u32>) {
 let x=id.x; let y=id.y;
 if (x>=u.output.x || y>=u.output.y) {return;}
 let model=u.params.x; let plane=u.output.x*u.output.y;
 let scale=u.letterbox.x; let ox=i32(u.letterbox.y); let oy=i32(u.letterbox.z);
 let sw=max(1,i32(floor(f32(u.source.x)*scale+0.5)));
 let sh=max(1,i32(floor(f32(u.source.y)*scale+0.5)));
 let inside=i32(x)>=ox && i32(y)>=oy && i32(x)<ox+sw && i32(y)<oy+sh;
 var sx=clamp(i32(divide(f32(i32(x)-ox)+0.5,max(scale,0.000001))),0,i32(u.source.x)-1);
 var sy=clamp(i32(divide(f32(i32(y)-oy)+0.5,max(scale,0.000001))),0,i32(u.source.y)-1);
 if(model==4u) {
  sx=clamp(i32(floor(divide(fma(f32(x)+0.5,f32(u.source.x),0.0),f32(u.output.x)))),0,i32(u.source.x)-1);
  sy=clamp(i32(floor(divide(fma(f32(y)+0.5,f32(u.source.y),0.0),f32(u.output.y)))),0,i32(u.source.y)-1);
 }
 for(var c=0u;c<3u;c++) {
  var raw=at(sx,sy,c);
  if(u.params.y==1u) {
   let px=f32(x)+0.5; let py=f32(y)+0.5;
   let ax=fma(1.0,fma(1.0,fma(u.row0.x,px,0.0),fma(u.row0.y,py,0.0)),u.row0.z);
   let ay=fma(1.0,fma(1.0,fma(u.row1.x,px,0.0),fma(u.row1.y,py,0.0)),u.row1.z);
   let ix=i32(floor(ax)); let iy=i32(floor(ay)); let fx=ax-floor(ax); let fy=ay-floor(ay);
   raw=linear(linear(at(ix,iy,c),at(ix+1,iy,c),fx),linear(at(ix,iy+1,c),at(ix+1,iy+1,c),fx),fy);
  } else if(!inside && model!=4u && model!=5u) {
   raw=0.0;
  }
  var v=raw/255.0;
  let mean=vec3<f32>(0.485,0.456,0.406); let stddev=vec3<f32>(0.229,0.224,0.225);
  if(model==0u) {
   v=(raw-127.5)/128.0;
   if(u.params.y==0u && !inside) {v=0.0;}
  } else if(model==1u) {v=raw;}
  else if(model==2u) {v=(round(raw)-vec3f(123.675,116.28,103.53)[c])/vec3f(58.395,57.12,57.375)[c];}
  else if(model==3u) {v=(v-mean[c])/stddev[c];}
  else if(model==4u) {v=(v-mean[2u-c])/stddev[2u-c];}
  tensor[c*plane+y*u.output.x+x]=finite(v);
 }
 if(model==5u) {
  let mi=u32(sy)*u.source.x+u32(sx);
  tensor[3u*plane+y*u.output.x+x]=select(0.0,1.0,inside && mask[mi]>127u);
 }
}
