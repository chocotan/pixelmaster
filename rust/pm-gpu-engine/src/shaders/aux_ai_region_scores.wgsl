struct Params {
 source: vec4<u32>, output: vec4<u32>, params: vec4<u32>,
 row0: vec4<f32>, row1: vec4<f32>, letterbox: vec4<f32>,
}
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage,read> logits: array<f32>;
@group(0) @binding(2) var<storage,read_write> classes: array<u32>;
@group(0) @binding(3) var<storage,read_write> output: array<u32>;
fn finite(v:f32)->f32 {
 if((bitcast<u32>(v)&0x7fffffffu)>0x477fe000u) {return 0.0;} return v;
}
@compute @workgroup_size(64)
fn finite_copy(@builtin(global_invocation_id) id:vec3<u32>) {
 let i=id.x+id.y*u.params.w*64u;
 if(i<u.params.z) {output[i]=bitcast<u32>(finite(logits[i]));}
}
@compute @workgroup_size(8,8)
fn argmax(@builtin(global_invocation_id) id:vec3<u32>) {
 if(id.x>=u.source.x || id.y>=u.source.y) {return;}
 let i=id.y*u.source.x+id.x; let plane=u.source.x*u.source.y;
 var best=finite(logits[i]); var cls=0u;
 for(var c=1u;c<u.source.z;c++) {
  let v=finite(logits[c*plane+i]); if(v>best) {best=v;cls=c;}
 }
 classes[i]=min(cls,255u);
}
@compute @workgroup_size(8,8)
fn semantic(@builtin(global_invocation_id) id:vec3<u32>) {
 if(id.x>=u.source.x || id.y>=u.source.y) {return;}
 let i=id.y*u.source.x+id.x; let c=classes[i];
 let r=c==1u || c==2u || c==8u || c==9u;
 let g=c==10u || c==21u;
 let b=c==4u || c==5u || c==6u || c==7u || c==19u || c==20u;
 let a=c==11u || c==12u;
 output[i]=select(0u,255u,r)|select(0u,65280u,g)|select(0u,16711680u,b)|select(0u,4278190080u,a);
}
