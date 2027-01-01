// S3 skin material. The byte chain carries coverage in A. Only face scratch uses real alpha.
struct SkinUniform {
    canvas_origin: vec4u,
    extent_work: vec4u,
    roi: vec4f,
    kernel: vec4f, // axis step, effective degree, global grid flag
    source_rect: vec4f,
    mask_step: vec4f,
    corners01: vec4f,
    corners23: vec4f,
}
struct SkinWindow {
    output_origin: vec2u,
    input_origin: vec2u,
    second_origin: vec2u,
    padding: vec2u,
}
@group(0) @binding(0) var first: texture_2d<u32>;
@group(0) @binding(1) var second: texture_2d<u32>;
@group(0) @binding(2) var blurred: texture_2d<u32>;
@group(0) @binding(3) var primary: texture_2d<f32>;
@group(0) @binding(4) var isolation: texture_2d<f32>;
@group(0) @binding(5) var material: texture_2d<f32>;
@group(0) @binding(6) var fields: texture_2d<f32>;
@group(0) @binding(7) var allowed: texture_2d<f32>;
@group(0) @binding(8) var dst: texture_storage_2d<rgba8uint,write>;
@group(0) @binding(9) var<uniform> p: SkinUniform;
@group(0) @binding(10) var original: texture_2d<f32>;
@group(0) @binding(12) var<uniform> skin_window: SkinWindow;

fn byte_sample(img: texture_2d<u32>, at: vec2f) -> vec4f {
    let hi = vec2i(textureDimensions(img)) - 1;
    let b = vec2i(floor(at));
    let f = fract(at);
    let l = clamp(b, vec2i(0), hi);
    let h = clamp(b+1, vec2i(0), hi);
    let a = mix(vec4f(textureLoad(img,l,0)),vec4f(textureLoad(img,vec2i(h.x,l.y),0)),f.x);
    let c = mix(vec4f(textureLoad(img,vec2i(l.x,h.y),0)),vec4f(textureLoad(img,h,0)),f.x);
    return mix(a,c,f.y)/255.;
}
fn sample_plane(img: texture_2d<f32>, uv: vec2f) -> f32 {
    let dims = vec2i(textureDimensions(img));
    let at = uv*vec2f(dims)-0.5;
    let b = vec2i(floor(at));
    let f = fract(at);
    let l = clamp(b,vec2i(0),dims-1);
    let h = clamp(b+1,vec2i(0),dims-1);
    let a = mix(textureLoad(img,l,0).r,textureLoad(img,vec2i(h.x,l.y),0).r,f.x);
    let c = mix(textureLoad(img,vec2i(l.x,h.y),0).r,textureLoad(img,h,0).r,f.x);
    return mix(a,c,f.y);
}
fn canvas_uv(q: vec2u) -> vec2f {
    return (vec2f(q+skin_window.output_origin+p.canvas_origin.zw)+0.5)/vec2f(p.canvas_origin.xy);
}
fn work_uv(q: vec2u) -> vec2f {
    return (vec2f(q+skin_window.output_origin)+0.5)/vec2f(p.extent_work.zw);
}
fn canvas_at(uv: vec2f) -> vec2f {
    return uv*vec2f(p.canvas_origin.xy)-0.5-vec2f(p.canvas_origin.zw+skin_window.input_origin);
}
fn source_at(q: vec2u) -> vec2i {
    return vec2i(q+skin_window.output_origin)-vec2i(skin_window.input_origin);
}
fn scratch_at(uv: vec2f) -> vec2f {
    return uv*vec2f(p.extent_work.zw)-0.5-vec2f(skin_window.second_origin);
}
fn quant(v: vec4f) -> vec4u {
    return vec4u(round(saturate(v)*255.));
}
fn store_cell(q: vec2u, prev: vec4u, rgb: vec3f) {
    let next = quant(vec4f(rgb,1.)).rgb;
    // Preserve HLF's tag, but introduce our own only on a real byte change.
    textureStore(dst,q,vec4u(next,select(prev.a,255u,any(next!=prev.rgb))));
}
fn face_uv(ck: vec2f) -> vec2f {
    return (ck-p.source_rect.xy)/p.source_rect.zw;
}
fn permitted(uv: vec2f) -> bool {
    if any(uv<vec2f(0.)) || any(uv>=vec2f(1.)) { return false; }
    return textureLoad(allowed,vec2i(uv*vec2f(textureDimensions(allowed))),0).r>0.;
}
@compute @workgroup_size(8,8)
fn gather_area(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy>=textureDimensions(dst)) { return; }
    textureStore(dst,id.xy,quant(byte_sample(first,canvas_at(work_uv(id.xy)))));
}
@compute @workgroup_size(8,8)
fn simple_gauss(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy>=textureDimensions(dst)) { return; }
    let at = vec2f(source_at(id.xy));
    let c = byte_sample(first,at);
    var sum = vec3f(0.);
    for (var y=-1; y<=1; y++) {
        for (var x=-1; x<=1; x++) {
            let w = f32((2-abs(x))*(2-abs(y)))/16.;
            sum += w*byte_sample(first,at+vec2f(f32(x),f32(y))*p.kernel.xy).rgb;
        }
    }
    textureStore(dst,id.xy,quant(vec4f(sum,c.a)));
}
@compute @workgroup_size(8,8)
fn skin_sharp(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy>=textureDimensions(dst)) { return; }
    let xy = source_at(id.xy);
    let prev = textureLoad(first,xy,0);
    let ck = textureLoad(fields,xy,0).rg;
    let uv = face_uv(ck);
    if !permitted(uv) { textureStore(dst,id.xy,prev); return; }
    let k = sample_plane(primary,select(uv,ck,p.kernel.w>0.));
    let at = scratch_at(canvas_uv(id.xy));
    let d = byte_sample(second,at).rgb-byte_sample(blurred,at).rgb;
    let s = vec3f(prev.rgb)/255.;
    store_cell(id.xy,prev,mix(s,saturate(s+4.68*d),p.kernel.z*k));
}
@compute @workgroup_size(8,8)
fn gray_curve(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy>=textureDimensions(dst)) { return; }
    let xy = source_at(id.xy);
    let prev = textureLoad(first,xy,0);
    let uv = face_uv(textureLoad(fields,xy,0).rg);
    if !permitted(uv) { textureStore(dst,id.xy,prev); return; }
    var s = vec3f(prev.rgb)/255.;
    // Standalone gloss is a straight-alpha layer. Reconstruct the first
    // curve's result before looking up the second curve, retaining the
    // original sub-byte colour under the soft edge of both masks.
    let opacity = f32(prev.a)/255.;
    if p.kernel.w>0. {
        let lin = saturate(textureLoad(original,xy,0).rgb);
        let base = select(1.055*pow(lin,vec3f(1./2.4))-0.055,lin*12.92,lin<=vec3f(0.0031308));
        s = mix(base,s,opacity);
    }
    let v = vec3f(sample_plane(material,vec2f(s.r,0.5)),sample_plane(material,vec2f(s.g,0.5)),sample_plane(material,vec2f(s.b,0.5)));
    let m = sample_plane(primary,uv)*sample_plane(isolation,uv);
    if p.kernel.w>0. {
        let a = m*p.kernel.z;
        if a<=0. { textureStore(dst,id.xy,prev); return; }
        let old = opacity*(1.-a);
        let layer = (vec3f(prev.rgb)*(old/255.)+v*a)/(old+a);
        textureStore(dst,id.xy,quant(vec4f(layer,old+a)));
        return;
    }
    store_cell(id.xy,prev,mix(s,saturate(s+(v-s)*p.kernel.z),m));
}
fn cross2(a: vec2f,b: vec2f) -> f32 { return a.x*b.y-a.y*b.x; }
// Both triangles have clip w=1 and share diagonal b<->c (wa == 0 in tri 1, wc2+wb == 1 in tri 2).
fn projected_uv(ck: vec2f) -> vec2f {
    let a = p.corners01.xy;
    let b = p.corners01.zw;
    let c = p.corners23.xy;
    let d = p.corners23.zw;
    let det = cross2(a-b,c-b);
    if abs(det)>1e-12 {
        let wa = cross2(ck-b,c-b)/det;
        let wc = cross2(a-b,ck-b)/det;
        if wa>=0. && wc>=0. && wa+wc<=1. {
            return vec2f(wc,wa+wc);
        }
    }
    let det2 = cross2(c-d,b-d);
    if abs(det2)>1e-12 {
        let wc2 = cross2(ck-d,b-d)/det2;
        let wb = cross2(c-d,ck-d)/det2;
        if wc2>=0. && wb>=0. && wc2+wb<=1.+1e-5 {
            return clamp(vec2f(1.-wb,wc2),vec2f(0.),vec2f(1.));
        }
    }
    return vec2f(-1.);
}
fn blur_plane(img: texture_2d<f32>, uv: vec2f, delta: vec2f) -> f32 {
    if all(delta==vec2f(0.)) { return sample_plane(img,uv); }
    var sum = 0.;
    for (var y=-1; y<=1; y++) {
        for (var x=-1; x<=1; x++) {
            let w = f32((2-abs(x))*(2-abs(y)))/16.;
            sum += w*sample_plane(img,uv+vec2f(f32(x),f32(y))*delta);
        }
    }
    return sum;
}
// Filter at material texel centres, then interpolate the four filtered bytes
// at the projected UV. Moving fractional taps to the UV changes pore contrast.
// The two lanes are the separable weights for adjacent output centres 0 and 1.
fn pore_weights(i: i32, radius: f32) -> vec2f {
    let x = vec2f(f32(i),f32(i-1));
    let middle = saturate(1.-abs(x));
    let sides = saturate(1.-abs(x-radius)) + saturate(1.-abs(x+radius));
    return 0.5*middle + 0.25*sides;
}
fn pore_sample(uv: vec2f, radius: f32) -> f32 {
    if radius==0. { return sample_plane(material,uv); }
    let dims = vec2i(textureDimensions(material));
    let at = clamp(uv*vec2f(dims)-0.5,vec2f(0.),vec2f(dims-1));
    let base = vec2i(floor(at));
    let f = fract(at);
    let r = i32(ceil(radius));
    var filtered = vec4f(0.);
    // The largest radius is 2.17. Share each source load between all four
    // texels instead of allocating an extra 2048-square image for every face.
    for (var y=-r; y<=r+1; y++) {
        var row = vec2f(0.);
        for (var x=-r; x<=r+1; x++) {
            let coord = clamp(base+vec2i(x,y),vec2i(0),dims-1);
            row += textureLoad(material,coord,0).r*pore_weights(x,radius);
        }
        filtered += row.xyxy*pore_weights(y,radius).xxyy;
    }
    let v = round(filtered*255.)/255.;
    let pair = mix(v.xy,v.zw,f.y);
    return mix(pair.x,pair.y,f.x);
}
@compute @workgroup_size(8,8)
fn project_overlay(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy>=textureDimensions(dst)) { return; }
    let xy = source_at(id.xy);
    let prev = textureLoad(first,xy,0);
    let ck = textureLoad(fields,xy,0).rg;
    let uv = face_uv(ck);
    let ip = projected_uv(ck);
    if !permitted(uv) || any(ip<vec2f(0.)) || any(ip>vec2f(1.)) { textureStore(dst,id.xy,prev); return; }
    let m = p.kernel.z*blur_plane(primary,uv,p.mask_step.xy)*sample_plane(isolation,uv);
    if m<=0.01 { textureStore(dst,id.xy,prev); return; }
    let v = pore_sample(ip,p.kernel.x);
    let s = vec3f(prev.rgb)/255.;
    let o = select(1.-2.*(1.-s)*(1.-v),2.*s*v,s<vec3f(0.5));
    store_cell(id.xy,prev,mix(s,o,m));
}
@compute @workgroup_size(8,8)
fn gather_face(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy>=textureDimensions(dst)) { return; }
    let at = canvas_at(p.roi.xy+work_uv(id.xy)*p.roi.zw);
    let hi = vec2i(textureDimensions(original))-1;
    let b = vec2i(floor(at));
    let f = fract(at);
    let l = clamp(b,vec2i(0),hi);
    let h = clamp(b+1,vec2i(0),hi);
    let a = mix(textureLoad(original,l,0).a,textureLoad(original,vec2i(h.x,l.y),0).a,f.x);
    let c = mix(textureLoad(original,vec2i(l.x,h.y),0).a,textureLoad(original,h,0).a,f.x);
    textureStore(dst,id.xy,quant(vec4f(byte_sample(first,at).rgb,mix(a,c,f.y))));
}
@compute @workgroup_size(8,8)
fn surface_axis(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy>=textureDimensions(dst)) { return; }
    let at = vec2f(source_at(id.xy));
    let c = byte_sample(first,at);
    var sum = c.rgb;
    var weight = 1.;
    for (var j=-4; j<=4; j++) {
        if j==0 { continue; }
        let b = byte_sample(first,at+f32(j)*p.kernel.xy).rgb;
        let t = saturate(length(b-c.rgb)/(10.449999809/255.));
        let w = 1.-t*t*(3.-2.*t);
        sum += w*b;
        weight += w;
    }
    textureStore(dst,id.xy,quant(vec4f(sum/weight,c.a)));
}
@compute @workgroup_size(8,8)
fn gauss9_axis(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy>=textureDimensions(dst)) { return; }
    let at = vec2f(source_at(id.xy));
    var weights = array<f32,5>(0.18,0.15,0.12,0.09,0.05);
    var sum = vec4f(0.);
    for (var j=-4; j<=4; j++) {
        sum += weights[abs(j)]*byte_sample(first,at+f32(j)*p.kernel.xy);
    }
    textureStore(dst,id.xy,quant(sum));
}
@compute @workgroup_size(8,8)
fn normal_face(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy>=textureDimensions(dst)) { return; }
    let xy = source_at(id.xy);
    let prev = textureLoad(first,xy,0);
    let uv = face_uv(textureLoad(fields,xy,0).rg);
    let pos = (canvas_uv(id.xy)-p.roi.xy)/p.roi.zw;
    if !permitted(uv) || any(pos<vec2f(0.)) || any(pos>vec2f(1.)) { textureStore(dst,id.xy,prev); return; }
    let v = byte_sample(second,scratch_at(pos));
    let m = v.a*p.kernel.z*sample_plane(primary,uv)*sample_plane(isolation,uv);
    if m<=0.01 { textureStore(dst,id.xy,prev); return; }
    store_cell(id.xy,prev,mix(vec3f(prev.rgb)/255.,v.rgb,m));
}
