fn keep_weight(pos: vec2<f32>, face: u32, mask: u32, direction: vec2<f32>) -> f32 {
    let size = vec2<f32>(p.source);
    let minimum = min(size.x,size.y);
    var product = 1.0;
    for (var z = 0u; z + 1u < HEADER_ROWS; z++) {
        let a = anchor(face*ROWS_PER_FACE+1u+z);
        let radii = a.zw*minimum;
        if ((mask >> z) & 1u) != 0u && radii.x > 0.0001 && radii.y > 0.0001 {
            let delta = pos-a.xy*size;
            let local = vec2<f32>(delta.x*direction.x+delta.y*direction.y,-delta.x*direction.y+delta.y*direction.x);
            let inv_radius = vec2<f32>(1.0)/max(radii,vec2<f32>(0.001));
            let t = local*inv_radius;
            // WGSL folds this span before conversion to f32. Subtracting
            // two rounded f32 overrides would shift the feather by one ULP.
            product *= smooth01((t.x*t.x+t.y*t.y-0.8464)/(2.0164-0.8464));
        }
    }
    return 1.0-select(1.0, SOFT_STRENGTH, (mask & PROTECT_SOFT) != 0u)*(1.0-product);
}
fn mode_b(face: u32, initial: vec2<f32>) -> vec2<f32> {
    let base = face*ROWS_PER_FACE;
    let hdr = anchor(base);
    if base+HEADER_ROWS >= p.count || hdr.x >= SENTINEL_THRESHOLD { return initial; }
    let dir_length = length(hdr.zw);
    var direction = vec2<f32>(1.0,0.0);
    if dir_length > 0.0001 { direction = hdr.zw/dir_length; }
    let count = u32(clamp(round(hdr.y), 0.0, f32(MAX_OPS)));
    let size = vec2<f32>(p.source);
    let minimum = min(size.x,size.y);
    var pos = initial;
    for (var op = 0u; op < count; op++) {
        let row = base+HEADER_ROWS+ROWS_PER_OP*op;
        if row+1u >= p.count { break; }
        let a = anchor(row);
        let b = anchor(row+1u);
        let scale_op = abs(a.x-OP_SCALE)<0.25;
        let push_op = abs(a.x-OP_PUSH)<0.25;
        if !scale_op && !push_op { continue; }
        let delta = pos-a.yz*size;
        let local = vec2<f32>(delta.x*direction.x+delta.y*direction.y,-delta.x*direction.y+delta.y*direction.x);
        let radii = max(abs(b.xy)*minimum,vec2<f32>(0.001));
        let inv_radii = vec2<f32>(1.0)/radii;
        let uv = local*inv_radii;
        let r2 = uv.x*uv.x+uv.y*uv.y;
        if r2 >= 1.0 { continue; }
        let edge = max(1.0-r2,0.0);
        var movement = delta*(-clamp(b.z,-SCALE_CLAMP,SCALE_CLAMP)*edge*edge);
        if !scale_op {
            let push = b.zw*minimum;
            let local_push = vec2<f32>(push.x*direction.x+push.y*direction.y,-push.x*direction.y+push.y*direction.x);
            let duv = clamp(local_push*inv_radii,vec2<f32>(-PUSH_UV_CLAMP),vec2<f32>(PUSH_UV_CLAMP));
            let d = uv-duv;
            let factor = edge/(d.x*d.x+d.y*d.y+edge+0.000001);
            movement = -(factor*factor)*push;
        }
        // Historical four-bit saturation, not low-bit truncation.
        let mask = u32(clamp(round(a.w), 0.0, f32(PROTECT_ELLIPSES | PROTECT_SOFT)));
        var weight = 1.0;
        if (mask & PROTECT_ELLIPSES) != 0u {
            let dst = keep_weight(pos,face,mask,direction);
            let src = keep_weight(pos+movement*dst,face,mask,direction);
            weight = dst*src;
        }
        pos += vec2<f32>(finite(movement.x*weight),finite(movement.y*weight));
    }
    return pos;
}
