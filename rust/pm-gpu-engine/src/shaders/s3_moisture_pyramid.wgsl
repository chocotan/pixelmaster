struct U {size:vec4u,ab:vec4u,cd:vec4u,canvas:vec4u,controls:vec4f/*@window-fields*//*@end*/}
@group(0) @binding(0) var<storage,read> a:array<u32>;
@group(0) @binding(6) var<storage,read_write> output_data:array<u32>;
@group(0) @binding(7) var<uniform> u:U;
@group(0) @binding(8) /*@input-texture*/var original:texture_2d<f32>;/*@end*/
/*@pyramid-io*/
fn original_xy(q:vec2u)->vec2i {return vec2i(q);}
fn out_index(q:vec2u)->u32 {return (q.y*u.size.x+q.x)*2u;}
fn read_index(q:vec2i)->u32 {return (u32(q.y)*u.ab.x+u32(q.x))*2u;}
/*@end*/
fn unpack(v:vec2u)->vec3i {return vec3i(bitcast<i32>(v.x<<16u)>>16,bitcast<i32>(v.x)>>16,bitcast<i32>(v.y<<16u)>>16);}
fn pack(v:vec3i)->vec2u {let b=bitcast<vec3u>(v)&vec3u(65535u);return vec2u(b.x|(b.y<<16u),b.z);}
fn store(q:vec2u,v:vec3i) {let i=out_index(q);let p=pack(v);output_data[i]=p.x;output_data[i+1u]=p.y;}
fn at(q0:vec2i)->vec3i {let q=clamp(q0,vec2i(0),vec2i(u.ab.xy)-1);let i=read_index(q);return unpack(vec2u(a[i],a[i+1u]));}
fn linear_at(q:vec2i)->vec3i {
    let row=q.y+i32(q.x>=i32(u.ab.x));let col=select(max(q.x,0),0,q.x>=i32(u.ab.x));
    if row>=i32(u.ab.y) {return at(vec2i(u.ab.xy)-1);}return at(vec2i(col,row));
}
fn round_q(q:vec3i)->vec3i {return (q+vec3i(2))>>vec3u(2);}
fn encode(v0:vec3f)->vec3f {let v=max(v0,vec3f(0.));return select(1.055*pow(v,vec3f(1./2.4))-0.055,v*12.92,v<=vec3f(0.0031308));}
@compute @workgroup_size(8,8)
fn build(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=u.size.xy) {return;}
    // Sample display bytes on a source-oriented pyramid, extending the
    // window edge over its leading phase and trailing 64px alignment.
    let p=select(id.xy,id.yx,(u.size.w&4u)!=0u);
    let within=min(max(p,u.canvas.zw)-u.canvas.zw,u.canvas.xy-1u);
    let q=select(within,u.canvas.xy-1u-within,(vec2u(u.size.w)&vec2u(1,2))!=vec2u(0));
    /*@input-byte*/let c=vec3i(round(clamp(encode(textureLoad(original,original_xy(q),0).rgb),vec3f(0.),vec3f(1.))*255.));/*@end*/
    store(id.xy,vec3i((0x66d*c.r+0xc9a*c.g+0x273*c.b)>>6,(0xafa*c.r-0x933*c.g-0x1c6*c.b)>>6,(-0x3b3*c.r-0x746*c.g+0xafa*c.b)>>6));
}
@compute @workgroup_size(8,8)
fn down(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=u.size.xy) {return;}let q=vec2i(id.xy);let xy=q*2;var sum=vec3i(0);var divisor=2295;
    if q.y==0&&q.x==0 {store(id.xy,round_q(linear_at(vec2i(0))+linear_at(vec2i(1,0))+linear_at(vec2i(0,1))+linear_at(vec2i(1))));return;}
    if q.y==0 {divisor=1530;for(var y=0;y<=1;y++) {for(var x=-1;x<=1;x++) {sum+=linear_at(vec2i(xy.x+x,y));}}}
    else if q.x==0 {divisor=1530;for(var y=-1;y<=1;y++) {for(var x=0;x<=1;x++) {sum+=linear_at(vec2i(x,xy.y+y));}}}
    else {for(var y=-1;y<=1;y++) {for(var x=-1;x<=1;x++) {sum+=linear_at(xy+vec2i(x,y));}}}
    store(id.xy,round_q((1020*sum)/divisor));
}
