struct U {size:vec4u,ab:vec4u,cd:vec4u,canvas:vec4u,controls:vec4f/*@window-fields*//*@end*/}
struct Tables {luma:array<vec4i,14>,chroma:array<vec4i,14>,levels:array<vec4i,5>}
@group(0) @binding(12) var<storage,read> tables:Tables;
@group(0) @binding(0) var<storage,read> a:array<u32>;
@group(0) @binding(1) var<storage,read> b:array<u32>;
@group(0) @binding(2) var<storage,read> c:array<u32>;
@group(0) @binding(4) var<storage,read> masks:array<u32>;
@group(0) @binding(5) var<storage,read> directions:array<u32>;
@group(0) @binding(6) var<storage,read_write> output_data:array<u32>;
@group(0) @binding(7) var<uniform> u:U;
/*@window-io*/
fn read_index(which:u32,q:vec2u,width:u32,words:u32)->u32 {return (q.y*width+q.x)*words;}
fn out_index(q:vec2u)->u32 {return q.y*u.size.x+q.x;}
/*@end*/
fn unpack(v:vec2u)->vec3i {return vec3i(bitcast<i32>(v.x<<16u)>>16,bitcast<i32>(v.x)>>16,bitcast<i32>(v.y<<16u)>>16);}
fn pack(v:vec3i)->vec2u {let p=bitcast<vec3u>(v)&vec3u(65535u);return vec2u(p.x|(p.y<<16u),p.z);}
fn inside(q:vec2i)->bool {return all(q>=vec2i(0))&&all(q<vec2i(u.ab.xy));}
fn ca(q0:vec2i)->vec3i {let q=clamp(q0,vec2i(0),vec2i(u.ab.xy)-1);let i=read_index(0u,vec2u(q),u.ab.x,2u);return unpack(vec2u(a[i],a[i+1u]));}
fn cb(q0:vec2i)->vec3i {let q=clamp(q0,vec2i(0),vec2i(u.ab.zw)-1);let i=read_index(1u,vec2u(q),u.ab.z,2u);return unpack(vec2u(b[i],b[i+1u]));}
fn cc(q0:vec2i)->vec3i {let q=clamp(q0,vec2i(0),vec2i(u.cd.xy)-1);let i=read_index(2u,vec2u(q),u.cd.x,2u);return unpack(vec2u(c[i],c[i+1u]));}
fn mask_at(q:vec2i)->vec3i {let v=masks[read_index(4u,vec2u(q),u.size.x,1u)];return vec3i(i32(v&255u),i32((v>>8u)&255u),i32((v>>16u)&255u));}
fn label(q:vec2i)->i32 {if !inside(q) {return 0;}return i32(a[read_index(0u,vec2u(q),u.ab.x,1u)]);}
fn store(q:vec2u,v:vec3i) {let i=out_index(q)*2u;let p=pack(v);output_data[i]=p.x;output_data[i+1u]=p.y;}
fn lookup(bin:i32,chroma:bool)->i32 {let i=u.size.z*11u+u32(clamp(bin,0,10));if chroma {return tables.chroma[i/4u][i%4u];}return tables.luma[i/4u][i%4u];}
fn average(sum:i32,count:i32)->i32 {let q=(sum<<2)/count;return (q+2)>>2;}
fn offset(direction:i32,index:i32)->vec2i {
    let radius=index/2+1;let sign=select(1,-1,(index&1)!=0);let major=sign*radius;let minor=sign*(radius/2);
    switch direction {case 0:{return vec2i(major,major);}case 1:{return vec2i(major,-major);}case 2:{return vec2i(major,0);}case 3:{return vec2i(0,major);}case 4:{return vec2i(major,minor);}case 5:{return vec2i(major,-minor);}case 6:{return vec2i(minor,major);}default:{return vec2i(minor,-major);}}
}
fn chroma_pixel(xy:vec2i,channel:u32,guide:i32,plane_mask:i32,raw:i32,m0:i32,has_direction:bool,previous:i32)->i32 {
    if plane_mask==0 {return previous;}let center=ca(xy)[channel];let q=lookup((guide&65535)>>11,true);
    var start=0;var end=4;var cutoff=q>>3;
    if has_direction {let special=u.size.z>0u&&tables.levels[u.size.z].y==0&&m0!=0;if special {if (raw&0x10)!=0 {return previous;}start=(raw&15)-1;end=raw&15;}cutoff=q>>1;}
    let positions=array<vec2i,16>(vec2i(-1,-1),vec2i(1,1),vec2i(-1,1),vec2i(1,-1),vec2i(-1,0),vec2i(1,0),vec2i(0,-1),vec2i(0,1),vec2i(-1,-1),vec2i(1,0),vec2i(-1,0),vec2i(1,-1),vec2i(-1,-1),vec2i(0,1),vec2i(-1,1),vec2i(0,-1));
    var sum=center;var count=1;var stopped=false;
    for(var pair=max(0,start);pair<min(8,end);pair++) {for(var tap=0;tap<2;tap++) {
        if !stopped {let neighbor=ca(xy+positions[pair*2+tap])[channel];let weight=q-(abs(neighbor-center)>>6);if weight>0 {sum+=neighbor;count+=1;}if !(weight>=cutoff&&weight>0) {stopped=true;}}
    }}if count>=2 {return average(sum,count);}return previous;
}
@compute @workgroup_size(8,8)
fn top(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=u.size.xy) {return;}let xy=vec2i(id.xy);let center=ca(xy);let q=lookup((center.x&65535)>>11,false);let w0=q>>6;let cutoff=select(q>>8,q>>9,u.size.z==0u);
    var mean=center.x;
    var weight=w0;
    var sum=center.x*w0;
    for(var i=0;i<10;i++) {
        var position=xy;
        var valid=false;
        for(var d=0;d<4;d++) {
            let candidate=xy+offset(d,i);
            if inside(candidate) {
                position=candidate;
                valid=true;
                break;
            }
        }
        if !valid {continue;}
        let neighbor=ca(position).x;
        let w=w0-(abs(neighbor-center.x)>>6);
        if w<cutoff {break;}
        weight+=w;
        sum+=neighbor*w;
    }
    if weight!=0 {mean=average(sum,weight);}
    store(id.xy,vec3i(mean,chroma_pixel(xy,1u,center.x,1,0,0,false,center.y),chroma_pixel(xy,2u,center.x,1,0,0,false,center.z)));
}
@compute @workgroup_size(8,8)
fn direction(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=u.size.xy) {return;}let xy=vec2i(id.xy);var best=0;var cost_best=0x7fffffff;let enabled=mask_at(xy).x!=0;
    let count=select(4,8,tables.levels[u.size.z].y<2);let center=ca(xy).x;
    for(var d=0;d<count;d++) {var cost=0;let taps=select(2,3,d<4);for(var i=0;i<taps;i++) {let index=select(i+2,i,d<4);let q=xy+offset(d,index);if inside(q) {let delta=(ca(q).x-center)>>6;cost+=delta*delta;}}
        if cost<cost_best {cost_best=cost;best=d;}
    }output_data[out_index(id.xy)]=select(0u,u32(best+1),enabled);
}
@compute @workgroup_size(8,8)
fn majority(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=u.size.xy) {return;}let xy=vec2i(id.xy);let center=label(xy);var result=center;
    if all(xy>=vec2i(2))&&all(xy<vec2i(u.size.xy)-2)&&mask_at(xy).x!=0 {
        var winner=1;var best=-1;var center_count=0;
        for(var d=1;d<=8;d++) {var count=0;for(var y=-2;y<=2;y++) {for(var x=-2;x<=2;x++) {count+=i32(label(xy+vec2i(x,y))==d);}}
            if d==center {center_count=count;}if count>best {best=count;winner=d;}
        }if center_count<best {result=winner;}
    }output_data[out_index(id.xy)]=u32(result);
}
@compute @workgroup_size(8,8)
fn directed(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=u.size.xy) {return;}let xy=vec2i(id.xy);let center=ca(xy);let fallback=cc(xy);let m=mask_at(xy);let raw=i32(directions[read_index(5u,id.xy,u.size.x,1u)]);
    var guide=center.x;if u.size.w!=0u {guide=cb(vec2i(xy.x>>1,xy.y>>1)).x;}
    let q=lookup((guide&65535)>>11,false);let w0=q>>6;let cutoff=select(q>>8,q>>9,u.size.z==0u);let mode=tables.levels[u.size.z].y;
    let base=select(select(5,2+i32(u.size.z==0u),mode==1),2-i32(u.size.z==0u),mode==2);
    let count=min(10,select(base+5,base+3,(m.x&15)==3));var sum=center.x*w0;var weight=w0;var enabled=(m.x&15)!=0;
    for(var i=0;i<count;i++) {let qxy=xy+offset(clamp(raw&15,1,8)-1,i);if enabled&&inside(qxy) {let neighbor=ca(qxy).x;let w=w0-(abs(neighbor-center.x)>>6);if w>=cutoff {weight+=w;sum+=neighbor*w;} else {enabled=false;}}}
    var y=fallback.x;if (m.x&15)!=0 {y=center.x;if weight!=0 {y=average(sum,weight);}}
    store(id.xy,vec3i(y,chroma_pixel(xy,1u,guide,m.y&1,raw,m.x,true,fallback.y),chroma_pixel(xy,2u,guide,m.z&1,raw,m.x,true,fallback.z)));
}
