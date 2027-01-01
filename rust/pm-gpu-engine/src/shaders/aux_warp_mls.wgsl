fn border_weight(diff: f32) -> f32 { let r = diff*diff + 0.00001; return div_exact(1.0,r*r); }
fn rigid(d: vec2<f32>, v: vec2<f32>, a: vec2<f32>) -> vec2<f32> {
    let t = vec2<f32>(d.x*v.x+d.y*v.y, d.y*v.x-d.x*v.y);
    return vec2<f32>(t.x*a.x-t.y*a.y, t.x*a.y+t.y*a.x);
}
struct Control { dst: vec2<f32>, src: vec2<f32> }
fn control(row: u32, roi: vec2<f32>, scale: f32, max_move: f32) -> Control {
    let a = anchors[row];
    let s = vec2<f32>(p.source);
    let o = vec2<f32>(finite(a.x), finite(a.y))*s;
    let delta = vec2<f32>(finite(a.z-a.x), finite(a.w-a.y))*s;
    let factor = min(1.0, div_exact(max_move,max(length(delta), 0.0001)));
    return Control(div2(o-roi,vec2<f32>(scale)), div2(o+delta*factor-roi,vec2<f32>(scale)));
}
fn mode_a(face: u32, g: vec2<f32>) -> vec2<f32> {
    let s = vec2<f32>(p.source);
    let bb = faces[face].bounds * vec4<f32>(s, s);
    let span = max(bb.z-bb.x, bb.w-bb.y);
    let pad = max(min(span*0.35, min(s.x,s.y)*0.20), 8.0);
    let max_move = min(max(min(s.x,s.y)*0.0198, 1.0), pad*0.16);
    let roi = bb.xy-vec2<f32>(pad);
    let extent = max(bb.zw-bb.xy+vec2<f32>(2.0*pad), vec2<f32>(16.0));
    if any(g <= roi) || any(g >= roi+extent) { return vec2<f32>(0.0); }
    let scale = max(extent.x,extent.y);
    let uv = div2(extent,vec2<f32>(scale));
    let c = clamp(div2(g-roi,vec2<f32>(scale)), vec2<f32>(0.0),uv);
    let weights = vec4<f32>(border_weight(c.y),border_weight(c.x),border_weight(c.x-uv.x),border_weight(c.y-uv.y));
    let border_centroid = vec2<f32>(c.x*weights.x+uv.x*weights.z+c.x*weights.w,
                                   c.y*weights.y+c.y*weights.z+uv.y*weights.w);
    var src_sum = border_centroid;
    var dst_sum = border_centroid;
    var weight_sum = weights.x+weights.y+weights.z+weights.w;
    for (var i = 0u; i < ROWS_PER_FACE; i++) {
        let row = face*ROWS_PER_FACE+i;
        if row >= p.count { break; }
        if all(anchors[row] == vec4<f32>(0.0)) { continue; }
        let ctrl = control(row,roi,scale,max_move);
        let d = c-ctrl.dst;
        let r = d.x*d.x+d.y*d.y+0.0001;
        let w = div_exact(3.0,r*r);
        src_sum += ctrl.src*w;
        dst_sum += ctrl.dst*w;
        weight_sum += w;
    }
    let denom = weight_sum+0.00001;
    let src_star = div2(src_sum,vec2<f32>(denom));
    let dst_star = div2(dst_sum,vec2<f32>(denom));
    let d = c-dst_star;
    let top = vec2<f32>(c.x,0.0)-dst_star;
    let left = vec2<f32>(0.0,c.y)-dst_star;
    let right = vec2<f32>(uv.x,c.y)-dst_star;
    let bottom = vec2<f32>(c.x,uv.y)-dst_star;
    var trans = weights.x*rigid(d,top,top)+weights.y*rigid(d,left,left)+weights.z*rigid(d,right,right)+weights.w*rigid(d,bottom,bottom);
    for (var i = 0u; i < ROWS_PER_FACE; i++) {
        let row = face*ROWS_PER_FACE+i;
        if row >= p.count { break; }
        if all(anchors[row] == vec4<f32>(0.0)) { continue; }
        let ctrl = control(row,roi,scale,max_move);
        let delta = c-ctrl.dst;
        let r = delta.x*delta.x+delta.y*delta.y+0.0001;
        let w = div_exact(3.0,r*r);
        trans += w*rigid(d,ctrl.dst-dst_star,ctrl.src-dst_star);
    }
    let ratio = sqrt(div_exact(max(d.x*d.x+d.y*d.y,0.0),trans.x*trans.x+trans.y*trans.y+0.00001));
    let raw = (src_star+trans*ratio-c)*scale;
    let edge_uv = div2(g-roi,extent);
    let edge = smooth01(min(min(edge_uv.x,1.0-edge_uv.x),min(edge_uv.y,1.0-edge_uv.y))/0.15);
    let movement = vec2<f32>(finite(raw.x*edge),finite(raw.y*edge));
    let cap = min(1.0,div_exact(max_move,max(length(movement),0.0001)));
    return movement*cap;
}
