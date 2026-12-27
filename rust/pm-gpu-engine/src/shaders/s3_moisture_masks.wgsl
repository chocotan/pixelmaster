struct U {size:vec4u,ab:vec4u,cd:vec4u,canvas:vec4u,controls:vec4f}
struct Tables {luma:array<vec4i,14>,chroma:array<vec4i,14>,levels:array<vec4i,5>}
@group(0) @binding(12) var<storage,read> tables:Tables;
@group(0) @binding(0) var<storage,read> a:array<u32>;
@group(0) @binding(1) var<storage,read> b:array<u32>;
@group(0) @binding(6) var<storage,read_write> output_data:array<u32>;
@group(0) @binding(7) var<uniform> u:U;
fn unpack(v:vec2u)->vec3i {return vec3i(bitcast<i32>(v.x<<16u)>>16,bitcast<i32>(v.x)>>16,bitcast<i32>(v.y<<16u)>>16);}
fn inside(q:vec2i)->bool {return all(q>=vec2i(0))&&all(q<vec2i(u.ab.xy));}
fn ca(q0:vec2i)->vec3i {let q=clamp(q0,vec2i(0),vec2i(u.ab.xy)-1);let i=(u32(q.y)*u.ab.x+u32(q.x))*2u;return unpack(vec2u(a[i],a[i+1u]));}
fn cb(q0:vec2i)->vec3i {let q=clamp(q0,vec2i(0),vec2i(u.ab.zw)-1);let i=(u32(q.y)*u.ab.z+u32(q.x))*2u;return unpack(vec2u(b[i],b[i+1u]));}
fn mask(q:vec2i)->vec3i {if !inside(q) {return vec3i(0);}let v=a[u32(q.y)*u.ab.x+u32(q.x)];return vec3i(i32(v&255u),i32((v>>8u)&255u),i32((v>>16u)&255u));}
fn store(q:vec2u,v:vec3i) {let b=bitcast<vec3u>(v)&vec3u(255u);output_data[q.y*u.size.x+q.x]=b.x|(b.y<<8u)|(b.z<<16u);}
fn scale_step()->i32 {let s=i32(round(u.controls.w));if s>1 {return clamp(s,1,4);}let m=max(u.canvas.x,u.canvas.y);if m<=2560u {return 1;}return clamp(i32(round(f32(m)*(1./2048.))),2,4);}
fn eff_level()->u32 {let oct=select(0u,1u,scale_step()>1);return u.size.z-min(u.size.z,oct);}
fn y_lut(bin:i32)->i32 {let index=eff_level()*11u+u32(clamp(bin,0,10));return tables.luma[index/4u][index%4u];}
fn c_lut(bin:i32)->i32 {let index=eff_level()*11u+u32(clamp(bin,0,10));return tables.chroma[index/4u][index%4u];}
@compute @workgroup_size(8,8)
fn init(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=u.size.xy) {return;}let xy=vec2i(id.xy);let lv=i32(u.size.z);let deepest=lv==4;
    let guide=cb(select(vec2i(xy.x>>1,xy.y>>1),xy,deepest));let bin=(guide.x&65535)>>11;
    var ty=y_lut(bin);if !deepest&&bin<=9 {let f=guide.x&0x7ff;ty=(f*y_lut(bin+1)+(2048-f)*y_lut(bin))>>11;}
    if lv==1&&guide.x<0x800 {ty=ty>>4;}
    let tc1=c_lut(bin);var tc2=tc1;if lv>1&&guide.z>0 {let texture=max(0,guide.z-abs(guide.y));let scale=select(64,16*lv,lv<4);tc2-=((abs(bin-5)+6)*scale*texture)>>(u.size.z+7u);}
    let center=ca(xy);let thresholds=vec3i(ty,tc1,tc2);var result=vec3i(0);
    let offsets=array<vec2i,8>(vec2i(-2,-2),vec2i(2,2),vec2i(-2,2),vec2i(2,-2),vec2i(0,3),vec2i(0,-3),vec2i(3,0),vec2i(-3,0));
    for(var k=0u;k<8u;k++) {let q=xy+offsets[k];if inside(q) {
        let z=thresholds-abs(center-ca(q));let value=select(select(vec3i(0),vec3i(4),z<(thresholds>>vec3u(2u,8u,8u))),vec3i(3),z<(thresholds>>vec3u(3u,10u,10u)));
        result=select(result,value,result==vec3i(0));
    }}store(id.xy,result);
}
@compute @workgroup_size(8,8)
fn refine(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=u.size.xy) {return;}let xy=vec2i(id.xy);let center=mask(xy);
    if any(xy<vec2i(2))||any(xy>=vec2i(u.size.xy)-2) {store(id.xy,center);return;}
    var count=vec3i(0);for(var y=-2;y<=2;y++) {for(var x=-2;x<=2;x++) {let n=mask(xy+vec2i(x,y));count.x+=i32(n.x>1);if abs(x)<=1&&abs(y)<=1 {count.y+=i32(n.y>0);count.z+=i32(n.z>0);}}}
    let changed=select(vec3i(0),(center-2)&vec3i(255),count>vec3i(2,1,1));store(id.xy,select(center,changed,center!=vec3i(0)));
}
@compute @workgroup_size(8,8)
fn clean(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=u.size.xy) {return;}let xy=vec2i(id.xy);var result=mask(xy);let end=8-i32(u.size.z);
    for(var r=2;r<max(end,4);r++) {var count=vec3i(0);for(var y=-r;y<=r;y++) {for(var x=-r;x<=r;x++) {if abs(x)==r||abs(y)==r {count+=vec3i(select(vec3i(0),vec3i(1),mask(xy+vec2i(x,y))!=vec3i(0)));}}}
        if u.size.z==1u&&r<4&&count.x==0 {result.x=0;}if r<end {result.y=select(0,result.y,count.y!=0);result.z=select(0,result.z,count.z!=0);}
    }store(id.xy,result);
}
