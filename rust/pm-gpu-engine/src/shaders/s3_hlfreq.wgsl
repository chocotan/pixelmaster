// Production portrait.h::build_hlfreq_stage, including every byte attachment.
struct Params { size:vec4u, face:vec4f, body:vec4f, sampling:vec4f, offsets:array<vec4f,7> }
@group(0) @binding(0) var original:texture_2d<f32>;
@group(0) @binding(1) var face_mask:texture_2d<f32>;
@group(0) @binding(2) var source_fields:texture_2d<f32>;
@group(0) @binding(3) var previous:texture_2d<u32>;
@group(0) @binding(4) var source_byte:texture_2d<u32>;
@group(0) @binding(5) var masks:texture_2d<u32>;
@group(0) @binding(6) var decomposed:texture_2d<u32>;
@group(0) @binding(7) var surface:texture_2d<u32>;
@group(0) @binding(8) var byte_out:texture_storage_2d<rgba8uint,write>;
@group(0) @binding(9) var mask_out:texture_storage_2d<rgba8uint,write>;
@group(0) @binding(10) var linear_out:texture_storage_2d<rgba16float,write>;
@group(0) @binding(11) var<uniform> p:Params;
fn edge(v:vec2i)->vec2i {return clamp(v,vec2i(0),vec2i(p.size.xy)-1);}
fn clean(v:vec3f)->vec3f {return select(vec3f(0.),v,abs(v)<=vec3f(65504.));}
fn encode(v0:vec3f)->vec3f {
    let v=max(clean(v0),vec3f(0.));return select(1.055*pow(v,vec3f(1./2.4))-0.055,v*12.92,v<=vec3f(0.0031308));
}
fn decode(v:vec3f)->vec3f {return select(pow((v+0.055)/1.055,vec3f(2.4)),v/12.92,v<=vec3f(0.04045));}
fn byte(v:vec3f)->vec3u {return vec3u(round(clamp(v,vec3f(0.),vec3f(255.))));}
fn mask_at(xy:vec2i)->vec2u {
    let m=textureLoad(masks,edge(xy),0).rg;
    return select(vec2u(0),m,vec2f(p.face.x,p.body.x)>vec2f(0.));
}
fn amount(m:vec2u)->vec3f {return select(p.body.xyz,p.face.xyz,m.x>=m.y);}
fn mask_sample(xy:vec2i)->vec4f {
    let normalized=textureLoad(source_fields,xy,0).rg;
    let dims=vec2i(textureDimensions(face_mask));let pos=normalized*vec2f(dims)-0.5;
    let base=vec2i(floor(pos));let t=fract(pos);
    let a=textureLoad(face_mask,clamp(base,vec2i(0),dims-1),0);
    let b=textureLoad(face_mask,clamp(base+vec2i(1,0),vec2i(0),dims-1),0);
    let c=textureLoad(face_mask,clamp(base+vec2i(0,1),vec2i(0),dims-1),0);
    let d=textureLoad(face_mask,clamp(base+vec2i(1),vec2i(0),dims-1),0);
    return clamp(mix(mix(a,b,t.x),mix(c,d,t.x),t.y),vec4f(0.),vec4f(1.));
}
@compute @workgroup_size(8,8)
fn prepare(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);
    let source=textureLoad(original,xy,0);let m=mask_sample(xy);
    textureStore(byte_out,xy,vec4u(byte(encode(source.rgb)*255.),0u));
    let coverage=vec2f(m.r,m.b)*(1.-m.g);
    textureStore(mask_out,xy,vec4u(vec2u(floor(coverage*255.+0.5)),0u,0u));
}
fn decompose_pixel(xy:vec2i,axis:vec2i,is_vertical:bool)->vec3u {
    let m=mask_at(xy);
    if max(m.x,m.y)==0u {
        if is_vertical {return textureLoad(source_byte,xy,0).rgb;}
        return textureLoad(previous,xy,0).rgb;
    }
    let scale=clamp(f32(min(p.size.x,p.size.y))/1024.,0.75,4.);
    let step=clamp(scale,0.75,4.5);var sum=vec3f(0.);
    for(var k=-6;k<=6;k++) {
        let q=edge(vec2i(round(vec2f(xy)+vec2f(axis)*f32(k)*step)));
        let weight=f32(7-abs(k))*(1./49.);
        sum=sum+weight*vec3f(textureLoad(previous,q,0).rgb);
    }return byte(sum);
}
@compute @workgroup_size(8,8)
fn decompose_h(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}textureStore(byte_out,vec2i(id.xy),vec4u(decompose_pixel(vec2i(id.xy),vec2i(1,0),false),0u));
}
@compute @workgroup_size(8,8)
fn decompose_v(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}textureStore(byte_out,vec2i(id.xy),vec4u(decompose_pixel(vec2i(id.xy),vec2i(0,1),true),0u));
}
fn surface_pixel(xy:vec2i,axis:vec2i)->vec3u {
    let m=mask_at(xy);let center=vec3f(textureLoad(previous,xy,0).rgb);
    if max(m.x,m.y)==0u {return vec3u(center);}
    let low=amount(m).z;
    // production.s: SIMD 8+4 tap reductions, then the two innermost taps.
    let cutoff=1./fma(low,37.5,37.5);
    let order=array<i32,14>(-7,7,6,-6,5,-5,4,-4,3,-3,2,-2,1,-1);
    var values:array<vec3f,14>;var weights:array<vec3f,14>;
    for(var i=0u;i<14u;i++) {
        let tap=order[i];let taps=select(p.offsets[u32(abs(tap))-1u].zw,p.offsets[u32(abs(tap))-1u].xy,m.x>=m.y);
        let q=edge(vec2i(round(vec2f(xy)+vec2f(axis)*select(taps.x,taps.y,tap<0))));
        let neighbor=vec3f(textureLoad(previous,q,0).rgb);let nm=mask_at(q);
        let coverage=fma(f32(max(nm.x,nm.y)),0x1.ed7292p-9f,0.04);
        let distance=min(fma(abs(center-neighbor),vec3f(cutoff),vec3f(0.)),vec3f(1.));
        values[i]=neighbor;weights[i]=fma(-distance,vec3f(coverage),vec3f(coverage));
    }
    var nums:array<vec3f,4>;var dens:array<vec3f,4>;
    for(var i=0u;i<4u;i++) {
        nums[i]=fma(weights[i+8u],values[i+8u],fma(weights[i],values[i],vec3f(0.)))+fma(weights[i+4u],values[i+4u],vec3f(0.));
        dens[i]=(weights[i]+weights[i+8u])+weights[i+4u];
    }
    let sum=fma(weights[12],values[12],(nums[0]+nums[2])+(nums[1]+nums[3]))+fma(weights[13],values[13],center);
    let norm=((dens[0]+dens[2])+(dens[1]+dens[3])+(weights[12]+weights[13]))+1.;
    let quotient=sum/norm;
    return byte(quotient+fma(-quotient,norm,sum)/norm);
}
@compute @workgroup_size(8,8)
fn surface_h(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}textureStore(byte_out,vec2i(id.xy),vec4u(surface_pixel(vec2i(id.xy),vec2i(1,0)),0u));
}
@compute @workgroup_size(8,8)
fn surface_v(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}textureStore(byte_out,vec2i(id.xy),vec4u(surface_pixel(vec2i(id.xy),vec2i(0,1)),0u));
}
@compute @workgroup_size(8,8)
fn reconstruct(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);let m=mask_at(xy);
    let source=vec3f(textureLoad(source_byte,xy,0).rgb);let low=vec3f(textureLoad(surface,xy,0).rgb);
    let base=vec3f(textureLoad(decomposed,xy,0).rgb);let a=amount(m);
    let high=vec3f(byte(0.5*(source-base)+128.));
    let gain=1.+(2.*a.y-1.);let recon=clamp(low+2.*(high-128.)*gain,vec3f(0.),vec3f(255.));
    let blended=mix(source,recon,a.x);let coverage=f32(max(m.x,m.y))*(1./255.);
    textureStore(byte_out,xy,vec4u(byte(mix(source,blended,coverage)),0u));
}
@compute @workgroup_size(8,8)
fn finish(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);let source=textureLoad(original,xy,0);let m=mask_at(xy);
    let processed=vec3f(textureLoad(previous,xy,0).rgb)*(1./255.);
    let value=decode(processed)+max(source.rgb-1.,vec3f(0.));
    textureStore(linear_out,xy,vec4f(select(source.rgb,value,max(m.x,m.y)>0u),source.a));
}
