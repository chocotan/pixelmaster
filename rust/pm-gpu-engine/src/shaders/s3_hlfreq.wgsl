// Prepared RGB8 HLF. Project masks/ROI and /100 controls are integration contracts.
// Integer images preserve every byte boundary; global spline math is a CPU-built LOW8 LUT.
struct Params { size:vec4u, region:vec4u, controls:vec4f, flags:vec4u }
@group(0) @binding(0) var source:texture_2d<u32>;
@group(0) @binding(1) var masks:texture_2d<u32>;
@group(0) @binding(2) var low_image:texture_2d<u32>;
@group(0) @binding(3) var surface_image:texture_2d<u32>;
@group(0) @binding(4) var statistics:texture_2d<u32>;
@group(0) @binding(5) var hlf_mask:texture_2d<f32>;
@group(0) @binding(6) var source_fields:texture_2d<f32>;
@group(0) @binding(8) var byte_out:texture_storage_2d<rgba8uint,write>;
@group(0) @binding(9) var integer_out:texture_storage_2d<rgba32uint,write>;
@group(0) @binding(10) var mask_out:texture_storage_2d<rgba8uint,write>;
@group(0) @binding(11) var<uniform> p:Params;
@group(0) @binding(13) var<storage,read> resize_axes:array<vec4i>;
@group(0) @binding(14) var<storage,read> brightness:array<u32>;
const INV255:f32=0x1.010102p-8f;
// Runtime zero keeps the driver from folding the rounded multiply into a later add.
fn mul(a:f32,b:f32)->f32 {return fma(a,b,p.controls.w);}
fn add(a:f32,b:f32)->f32 {return fma(1.,a,b);}
fn degree(amount:f32)->f32 {
    if amount<=0.3 {return mul(amount/0.3,0.5);}
    return add(0.5,mul((amount-0.3)/(1.-0.3),0.5));
}
fn load(xy:vec2i)->vec3u {return textureLoad(source,clamp(xy,vec2i(0),vec2i(p.size.zw)-1),0).rgb;}
@compute @workgroup_size(8,8)
fn resize_byte(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}
    let xy=vec2i(id.xy);
    if all(p.size.zw==p.size.xy*2u) {
        let q=xy*2;let sum=load(q)+load(q+vec2i(1,0))+load(q+vec2i(0,1))+load(q+vec2i(1));
        textureStore(byte_out,xy,vec4u((sum+2u)>>vec3u(2u),0u));return;
    }
    let x=resize_axes[id.x];let y=resize_axes[p.size.x+id.y];
    let left=clamp(x.x,0,i32(p.size.z)-1);
    let h0=vec3i(load(vec2i(left,y.x)))*x.y+vec3i(load(vec2i(left+1,y.x)))*x.z;
    let h1=vec3i(load(vec2i(left,y.x+1)))*x.y+vec3i(load(vec2i(left+1,y.x+1)))*x.z;
    let v0=((h0>>vec3u(4u))*y.y)>>vec3u(16u);
    let v1=((h1>>vec3u(4u))*y.z)>>vec3u(16u);
    textureStore(byte_out,xy,vec4u(vec3u((v0+v1+2)>>vec3u(2u)),0u));
}
@compute @workgroup_size(8,8)
fn triangular(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}
    let xy=vec2i(id.xy);let r=i32(p.region.y);let axis=select(vec2i(1,0),vec2i(0,1),p.flags.x!=0u);
    var sum=vec3u(0u);
    for(var k=-r;k<=r;k++) {sum+=u32(r+1-abs(k))*load(xy+axis*k);}
    let denom=u32((r+1)*(r+1));
    textureStore(byte_out,xy,vec4u(sum/denom,0u));
}
// Each invocation owns an exact 32-pixel row segment; integer histogram restart is lossless.
@compute @workgroup_size(32,1)
fn surface(@builtin(global_invocation_id) segment_id:vec3u) {
    let id=segment_id;
    /*@histogram-window*/
    let segments=(p.size.x+31u)/32u;
    let y=i32(id.x/segments);if u32(y)>=p.size.y {return;}
    let first=i32((id.x%segments)*32u);let last=min(first+32,i32(p.size.x));
    /*@end*/
    let r=i32(p.region.z);let range=f32(p.region.w);let scale=255./mul(range,2.5);
    var histogram:array<vec3u,256>;
    for(var dy=-r;dy<=r;dy++) {for(var dx=-r;dx<=r;dx++) {
        let rgb=load(vec2i(first+dx,y+dy));histogram[rgb.r].r++;histogram[rgb.g].g++;histogram[rgb.b].b++;
    }}
    for(var x=first;x<last;x++) {
        let center=load(vec2i(x,y));var numerator=vec3f(0.);var denominator=vec3f(0.);
        let bound=i32(range*2.5);
        for(var c=0u;c<3u;c++) {
            let lo=max(0,i32(center[c])-bound);let hi=min(255,i32(center[c])+bound);
            for(var bin=lo;bin<=hi;bin++) {
                let count=histogram[bin][c];if count!=0u {
                    let diff=f32(abs(bin-i32(center[c])));
                    let weight=max(0.,add(mul(mul(diff,-INV255),scale),1.));
                    let weighted=mul(f32(count),weight);
                    numerator[c]=add(numerator[c],mul(f32(bin),weighted));denominator[c]=add(denominator[c],weighted);
                }
            }
        }
        var out=center;for(var c=0u;c<3u;c++) {if denominator[c]!=0. {out[c]=u32(clamp(numerator[c]/denominator[c],0.,255.));}}
        textureStore(byte_out,vec2i(x,y),vec4u(out,0u));
        if x+1<last {for(var dy=-r;dy<=r;dy++) {
            let a=load(vec2i(x-r,y+dy));let b=load(vec2i(x+r+1,y+dy));
            histogram[a.r].r--;histogram[a.g].g--;histogram[a.b].b--;
            histogram[b.r].r++;histogram[b.g].g++;histogram[b.b].b++;
        }}
    }
}
@compute @workgroup_size(8,1)
fn mean_rows(@builtin(global_invocation_id) id:vec3u) {
    if id.x>=p.size.y {return;}let y=i32(id.x);var before=vec4u(0u);var after=vec4u(0u);
    var bounds=vec4u(p.size.x,0u,p.size.y,0u);
    for(var x=0;x<i32(p.size.x);x++) {
        let xy=vec2i(x,y);let m=textureLoad(masks,xy,0);
        if m[p.region.x]>=200u {before+=vec4u(textureLoad(source,xy,0).rgb,1u);after+=vec4u(textureLoad(low_image,xy,0).rgb,1u);}
        // Project face-mask extent supplies area when original face-box metadata is unavailable.
        if m.r>0u {bounds=vec4u(min(bounds.x,u32(x)),max(bounds.y,u32(x)+1u),id.x,id.x+1u);}
    }
    textureStore(integer_out,vec2i(0,y),before);textureStore(integer_out,vec2i(1,y),after);textureStore(integer_out,vec2i(2,y),bounds);
}
fn mean64(lo:u32,hi:u32,count:u32)->vec2u {
    if count==0u {return vec2u(0u);}var remainder=0u;var quotient=0u;
    for(var i=63;i>=0;i--) {
        let word=select(lo,hi,i>=32);let bit=(word>>u32(i&31))&1u;
        remainder=remainder*2u+bit;quotient=quotient<<1u;
        if remainder>=count {remainder-=count;quotient|=1u;}
    }
    return vec2u(quotient,remainder);
}
@compute @workgroup_size(1,1)
fn mean_finish(@builtin(global_invocation_id) id:vec3u) {
    var lo0=vec3u(0u);var hi0=vec3u(0u);var lo1=vec3u(0u);var hi1=vec3u(0u);var count=0u;
    var bounds=vec4u(p.size.x,0u,p.size.y,0u);
    for(var y=0;y<i32(p.size.y);y++) {
        let a=textureLoad(statistics,vec2i(0,y),0);let b=textureLoad(statistics,vec2i(1,y),0);let box=textureLoad(statistics,vec2i(2,y),0);
        let next0=lo0+a.rgb;hi0+=select(vec3u(0u),vec3u(1u),next0<lo0);lo0=next0;
        let next1=lo1+b.rgb;hi1+=select(vec3u(0u),vec3u(1u),next1<lo1);lo1=next1;count+=a.a;
        if box.y>box.x {bounds=vec4u(min(bounds.x,box.x),max(bounds.y,box.y),min(bounds.z,box.z),max(bounds.w,box.w));}
    }
    var before=vec3u(0u);var after=vec3u(0u);
    var delta=vec3f(0.);
    for(var c=0u;c<3u;c++) {
        let a=mean64(lo0[c],hi0[c],count);let b=mean64(lo1[c],hi1[c],count);
        before[c]=a.x;after[c]=b.x;
        // Only the Body ROI needs a fractional luma shift.
        if count>0u && p.flags.w!=0u {
            delta[c]=(f32(a.x)-f32(b.x))+(f32(a.y)-f32(b.y))/f32(count);
        }
    }
    let body_dy=dot(delta,vec3f(0.299,0.587,0.114));
    var scale=1.;
    if bounds.y>bounds.x && bounds.w>bounds.z {
        let percent=mul(f32((bounds.y-bounds.x)*(bounds.w-bounds.z)),100.)/f32(p.size.x*p.size.y);
        scale=add(0.3,mul(clamp((percent-1.)/4.,0.,1.),0.4));
    }
    textureStore(integer_out,vec2i(0,0),vec4u(before,count));textureStore(integer_out,vec2i(1,0),vec4u(after,u32(any(before!=after))));
    textureStore(integer_out,vec2i(2,0),vec4u(bitcast<u32>(scale),bitcast<u32>(body_dy),0u,0u));
}
fn lut(mean:u32,old:u32,index:u32)->u32 {
    let address=(mean*256u+old)*256u+index;return (brightness[address/4u]>>((address%4u)*8u))&255u;
}
@compute @workgroup_size(8,8)
fn reconstruct_byte(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);let src=textureLoad(source,xy,0).rgb;
    let low=textureLoad(low_image,xy,0).rgb;var filtered=textureLoad(surface_image,xy,0).rgb;
    let before=textureLoad(statistics,vec2i(0,0),0).rgb;let after=textureLoad(statistics,vec2i(1,0),0);
    let surface=filtered;
    if after.a!=0u && p.region.z>0u {for(var c=0u;c<3u;c++) {filtered[c]=lut(after[c],before[c],filtered[c]);}}
    // Only the projected Face atlas has a separate state318 low-frequency
    // permission. The legacy full-canvas path applies coverage in combine_byte.
    let face=p.flags.y!=0u;
    var permission=1.;
    var scale=bitcast<f32>(textureLoad(statistics,vec2i(2,0),0).r);
    if face {
        // Statistics use the original face coverage. Exclude protected hair
        // only at reconstruction, so the brightness LUT stays unchanged elsewhere.
        let rm=textureLoad(masks,xy,0).rgb;
        if rm.r<=rm.b {textureStore(byte_out,xy,textureLoad(source,xy,0));return;}
        permission=mul(f32(rm.r-rm.b),INV255);
        // Apply the LUT's brightness correction without painting a different
        // per-channel DC offset onto a face when integer means straddle a bin.
        let lift=dot(vec3f(filtered)-vec3f(surface),vec3f(0.299,0.587,0.114));
        filtered=vec3u(round(clamp(vec3f(surface)+lift,vec3f(0.),vec3f(255.))));
        filtered=(filtered*rm.g+low*(255u-rm.g))/255u;
        scale=bitcast<f32>(p.flags.z);
    }
    var gain=add(mul(add(add(p.controls.y,p.controls.y),-1.),scale),1.);
    if face && gain>1. {
        let delta=abs(vec3f(src)-vec3f(low));
        let h=max(delta.r,max(delta.g,delta.b));
        // A full-strength boost must not sharpen a dark nostril into a bright halo.
        let rel=h/18.;
        gain=1.+(gain-1.)/(1.+rel*rel);
    }
    let d=degree(p.controls.x);
    var out=src;
    for(var c=0u;c<3u;c++) {
        let high=u32(clamp(add(mul(f32(src[c])-f32(low[c]),0.5),128.),0.,255.));
        let residual=f32(i32(high)-128);let reconstructed=trunc(clamp(add(mul(residual+residual,gain),f32(filtered[c])),0.,255.));
        let blend=add(mul(f32(src[c]),1.-d),mul(reconstructed,d));
        // Round once at the final ROI write. Two floors at partial strength
        // shift the measured 30/65 response and darken feathered boundaries.
        let result=add(mul(f32(src[c]),1.-permission),mul(blend,permission));
        out[c]=u32(select(blend,round(result),face));
    }
    textureStore(byte_out,xy,vec4u(out,select(0u,255u,face)));
}
@compute @workgroup_size(8,8)
fn combine_byte(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);let src=textureLoad(source,xy,0).rgb;
    let raw=textureLoad(masks,xy,0).rg;let m=select(vec2u(0u),raw,p.flags.xy!=vec2u(0u));
    if max(m.x,m.y)==0u {textureStore(byte_out,xy,vec4u(src,0u));return;}
    let face=textureLoad(low_image,xy,0).rgb;let body=textureLoad(surface_image,xy,0).rgb;
    var blended=face;
    if m.x==0u {blended=body;} else if m.y>0u {
        // Project overlap contract: normalize face/body once, then apply max coverage once.
        blended=(face*m.x+body*m.y)/(m.x+m.y);
    }
    let permission=mul(f32(max(m.x,m.y)),INV255);var out=vec3u(0u);
    for(var c=0u;c<3u;c++) {out[c]=u32(add(mul(f32(src[c]),1.-permission),mul(f32(blended[c]),permission)));}
    textureStore(byte_out,xy,vec4u(out,0u));
}
// Mask planes: 0 = legacy single-plane face mask, 1 = face plane of a Face+Body atlas (top half),
// 2 = body plane (bottom half). Atlas planes share one texture so no extra binding is needed.
fn plane_extent(plane:u32)->vec2i {
    let d=vec2i(textureDimensions(hlf_mask));
    return select(d,vec2i(d.x,d.y/2),plane!=0u);
}
fn plane_origin_y(plane:u32)->i32 {return select(0,plane_extent(plane).y,plane==2u);}
fn sample_hlf_tap(pos:vec2i,dims:vec2i,y0:i32,face_id:u32,plane:u32)->vec3f {
    let raw=textureLoad(hlf_mask,clamp(pos,vec2i(0),dims-1)+vec2i(0,y0),0);
    let owner=u32(round(raw.b*255.));
    let keep=face_id==0u || owner==0u || owner==face_id;
    let fallback_g=select(255.,0.,plane==2u);
    let removed=select(0.,round(raw.a*255.),keep && plane==1u);
    return vec3f(select(0.,round(raw.r*255.),keep)+removed,select(fallback_g,round(raw.g*255.),keep),removed);
}
fn sample_hlf_mask(global_xy:vec2i,face_id:u32,plane:u32)->vec3u {
    let dims=plane_extent(plane);
    let y0=plane_origin_y(plane);
    let uv=textureLoad(source_fields,global_xy,0).rg;
    if uv.x<0. || uv.x>1. || uv.y<0. || uv.y>1. {return vec3u(0u,select(255u,0u,plane==2u),0u);}
    let pos=uv*vec2f(dims)-0.5;
    let base=vec2i(floor(pos));
    let t=pos-floor(pos);
    let a=sample_hlf_tap(base,dims,y0,face_id,plane);
    let b=sample_hlf_tap(base+vec2i(1,0),dims,y0,face_id,plane);
    let c=sample_hlf_tap(base+vec2i(0,1),dims,y0,face_id,plane);
    let d=sample_hlf_tap(base+vec2i(1,1),dims,y0,face_id,plane);
    let m=mix(mix(a,b,t.x),mix(c,d,t.x),t.y);
    return vec3u(clamp(round(m),vec3f(0.),vec3f(255.)));
}
@compute @workgroup_size(8,8)
fn extract_face_roi(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}
    let xy=vec2i(id.xy);
    let global_xy=xy+vec2i(i32(p.region.y),i32(p.region.z));
    let rgba=textureLoad(source,global_xy,0);
    let rm=sample_hlf_mask(global_xy,p.region.x,p.region.w);
    textureStore(byte_out,xy,rgba);
    textureStore(mask_out,xy,vec4u(rm,0u));
}
// Keep the separable entry available to prepared-pass consumers. Per-person
// Face and Body schedules both select the two-dimensional surface histogram.
@compute @workgroup_size(8,8)
fn surface_joint_rgb_1d(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}
    let xy=vec2i(id.xy);
    let c_u=load(xy);
    let c_f=vec3f(c_u);
    let r=i32(p.region.z);
    let rng=f32(p.region.w);
    if r<=0 || rng<=0. {textureStore(byte_out,xy,vec4u(c_u,0u));return;}
    let axis=select(vec2i(1,0),vec2i(0,1),p.flags.x!=0u);
    let inv_span=1./(rng*2.05);
    let inv_r=1./f32(r+1);
    var num=vec3f(0.);
    var den=0.;
    for(var k=-r;k<=r;k++) {
        let q_f=vec3f(load(xy+axis*k));
        let dm=length(q_f-c_f)*0.57735027;
        let ws=1.-f32(abs(k))*inv_r;
        let w=max(0.,1.-dm*inv_span)*ws;
        if w>0. {
            num+=q_f*w;
            den+=w;
        }
    }
    var out=c_u;
    if den>0. {out=vec3u(clamp(round(num/den),vec3f(0.),vec3f(255.)));}
    textureStore(byte_out,xy,vec4u(out,0u));
}
// Quantizing the two low planes independently can imprint one-level steps
// on smooth skin. Filter only their difference, keeping the high band intact.
fn body_low_correction(xy:vec2i,dy:f32)->vec3f {
    var taps=array<f32,5>(1.,4.,6.,4.,1.);
    var delta=vec3f(0.);
    var weight=0.;
    for(var j=-2;j<=2;j++){
        for(var i=-2;i<=2;i++){
            let q=clamp(xy+vec2i(i,j)*i32(p.flags.x),vec2i(0),vec2i(p.size.xy)-1);
            let skin=textureLoad(masks,q,0).rg;
            let w=taps[i+2]*taps[j+2]*f32(min(skin.r,skin.g));
            let filtered=vec3f(textureLoad(surface_image,q,0).rgb);
            let low=vec3f(textureLoad(low_image,q,0).rgb);
            delta+=w*(clamp(filtered+dy,vec3f(0.),vec3f(255.))-low);
            weight+=w;
        }
    }
    return delta/max(1.,weight);
}
// Body ROI reconstruction keeps its eroded/blurred permission and float high residual.
@compute @workgroup_size(8,8)
fn reconstruct_face_roi(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}
    let xy=vec2i(id.xy);
    let src_rgba=textureLoad(source,xy,0);
    let src_u=src_rgba.rgb;
    let rm=textureLoad(masks,xy,0).rg;
    let amount=p.controls.x;
    if rm.r==0u || amount<=0. {textureStore(byte_out,xy,src_rgba);return;}
    let src_f=vec3f(src_u);
    let low_f=vec3f(textureLoad(low_image,xy,0).rgb);
    let before_stat=textureLoad(statistics,vec2i(0,0),0);
    var dy_mean=0.;
    if before_stat.a>0u && p.region.z>0u {
        let dy=bitcast<f32>(textureLoad(statistics,vec2i(2,0),0).g);
        dy_mean=clamp(dy,-6.,6.);
    }
    let state318_perm=f32(rm.g)*INV255;
    var low_delta=vec3f(0.);
    if rm.g!=0u {
        low_delta=body_low_correction(xy,dy_mean)*state318_perm;
    }
    let scale=bitcast<f32>(p.flags.z);
    // The same border permission protects necklaces and fabric at both ends
    // of the detail slider. Full skin keeps the person's calibrated gain.
    let high=src_f-low_f;
    let h_mag=max(abs(high.r),max(abs(high.g),abs(high.b)));
    // Use the nominal Body range and its 2.5x falloff width independently
    // of the low slider, so medium texture keeps the calibrated gain.
    let rel=max(0.,h_mag-10.)/25.;
    // Erosion is for the low band. A narrow forearm can have little low
    // permission while its surface coverage is still reliable.
    let core=smoothstep(11.,128.,f32(rm.r));
    let support=max(core,smoothstep(0.,0.5,state318_perm));
    let eff_gain=1.+(2.*p.controls.y-1.)*scale*support/(1.+rel*rel);
    let ring_excess=max(0.,h_mag-7.)*(1./12.);
    let ring_keep=select(1.,1./(1.+ring_excess*ring_excess),dot(high,low_delta)>0.);
    let safe_low=low_f+low_delta*ring_keep;
    let d=degree(clamp(amount,0.,1.));
    let rec=clamp(high*eff_gain+safe_low,vec3f(0.),vec3f(255.));
    let blend=mix(src_f,rec,d);
    let pure_mask=f32(rm.r)*INV255;
    let out=mix(src_f,blend,pure_mask);
    // A nonzero mask can still produce the same RGB byte. Preserve the
    // incoming marker in that case so a linear source avoids a quantized
    // round trip, including pixels already changed by an earlier ROI.
    let rgb=vec3u(clamp(round(out),vec3f(0.),vec3f(255.)));
    textureStore(byte_out,xy,vec4u(rgb,select(src_rgba.a,255u,any(rgb!=src_u))));
}
@compute @workgroup_size(8,8)
fn composite_face_roi(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}
    let xy=vec2i(id.xy);
    if id.x>=p.region.x && id.x<p.region.z && id.y>=p.region.y && id.y<p.region.w {
        let local=xy-vec2i(i32(p.region.x),i32(p.region.y));
        textureStore(byte_out,xy,textureLoad(low_image,local,0));
    } else {
        textureStore(byte_out,xy,textureLoad(source,xy,0));
    }
}
// Compose Body HLF onto Face-ROI output while shielding pure face skin from body-mask overlap.
@compute @workgroup_size(8,8)
fn combine_face_and_body(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}
    let xy=vec2i(id.xy);
    let base=textureLoad(source,xy,0).rgb;
    let body_raw=textureLoad(masks,xy,0).g;
    if body_raw==0u {textureStore(byte_out,xy,vec4u(base,0u));return;}
    let pure_face=sample_hlf_mask(xy,0u,0u).x;
    if pure_face>=250u {textureStore(byte_out,xy,vec4u(base,0u));return;}
    let body_m=(body_raw*(255u-pure_face)+127u)/255u;
    if body_m==0u {textureStore(byte_out,xy,vec4u(base,0u));return;}
    let body=textureLoad(surface_image,xy,0).rgb;
    let permission=mul(f32(body_m),INV255);
    var out=vec3u(0u);
    for(var c=0u;c<3u;c++) {out[c]=u32(add(mul(f32(base[c]),1.-permission),mul(f32(body[c]),permission)));}
    textureStore(byte_out,xy,vec4u(out,0u));
}
