struct PointColor { sample: vec4f, adjustment: vec4f, widths: vec4f }
struct Params {
    controls: vec4f, finish: vec4f, vignette: vec4f, vignette_extra: vec4f,
    grading: array<vec4f,4>, grade_control: vec4f, bw_mix: array<vec4f,2>,
    calibration_sat: vec4f, hsl: array<vec4f,8>, points: array<PointColor,8>,
    config: vec4u, canvas: vec4f, parametric: vec4f, parametric_splits: vec4f,
    guide_transform: vec4f, guide_options: vec4f,
}
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var guide: texture_2d<f32>;
@group(0) @binding(2) var output: texture_storage_2d<rgba8unorm,write>;
@group(0) @binding(3) var<storage,read> p: Params;
@group(0) @binding(4) var<storage,read> luts: array<f32>;
@group(0) @binding(5) var guide_coordinates: texture_2d<f32>;
struct LocalParams { ai:vec4u, custom:vec4u, config:vec4u }
@group(0) @binding(6) var<uniform> lp:LocalParams;
@group(0) @binding(7) var<storage,read> local_curves:array<vec4f>;
@group(0) @binding(8) var<storage,read> local_data:array<u32>;
@group(0) @binding(9) var<storage,read> local_ai:array<u32>;
@group(0) @binding(10) var<storage,read> local_custom:array<u32>;
@group(0) @binding(12) var s1_base_image: texture_2d<f32>;
fn clean(v: vec3f) -> vec3f { return select(vec3f(0.),v,abs(v)<=vec3f(65504.)); }
fn smooth_unit(v: f32) -> f32 { let t=clamp(v,0.,1.); return t*t*(3.-2.*t); }
fn wrap(v: f32) -> f32 { return v-floor(v); }
fn angle(v: f32) -> f32 { return v-floor((v+3.141592653589793)/6.283185307179586)*6.283185307179586; }
fn decode(v0: vec3f) -> vec3f {
    let v=clamp(clean(v0),vec3f(0.),vec3f(1.));
    return select(pow((v+0.055)/1.055,vec3f(2.4)),v/12.92,v<=vec3f(0.04045));
}
fn encode(v0: vec3f) -> vec3f {
    let v=max(clean(v0),vec3f(0.));
    return select(1.055*pow(v,vec3f(1./2.4))-0.055,v*12.92,v<=vec3f(0.0031308));
}
fn lut(v: f32, offset: u32) -> f32 {
    let pos=clamp(v,0.,1.)*256.; let i=min(u32(floor(pos)),255u);
    return mix(luts[offset+i],luts[offset+i+1u],pos-f32(i));
}
fn preserve(v: vec3f, offset: u32) -> vec3f {
    let hi=max(v.r,max(v.g,v.b)); let lo=min(v.r,min(v.g,v.b));
    let nh=lut(hi,offset); let nl=lut(lo,offset); let span=hi-lo;
    return clamp(select(vec3f(nh),vec3f(nl)+(v-lo)*((nh-nl)/max(span,1e-6)),span>1e-6),vec3f(0.),vec3f(1.));
}
fn hsv(v: vec3f) -> vec4f {
    let hi=max(v.r,max(v.g,v.b)); let lo=min(v.r,min(v.g,v.b)); let d=hi-lo;
    var h=0.;
    if d>1e-6 {
        if hi==v.r { h=(v.g-v.b)/d; } else if hi==v.g { h=2.+(v.b-v.r)/d; } else { h=4.+(v.r-v.g)/d; }
    }
    return vec4f(wrap(h/6.),select(0.,d/max(hi,1e-6),hi>1e-6),lo,hi);
}
fn vibrance(v: vec3f) -> vec3f {
    let vv=clamp(p.controls.y/100.,-1.,1.); if abs(p.controls.y)<=1e-4 { return v; }
    let stats=hsv(v); let mn=stats.z; let mx=stats.w; let sat=stats.y; let d=mx-mn;
    let t=clamp(mx*16.,0.,1.); let shadow=t*(2.-t); let mid=sat*(1.-sat); let wm=mid*(2.-mid);
    let skinh=wrap(stats.x+1./6.)*6.; let skin=clamp(min(skinh,1.-4.*(skinh-1.5)),0.,1.);
    let guard=(1.-sat*sat)*skin; let vs=vv*(1.-guard+guard*vv);
    let mxpos=mx*(1.+(1.-mx)*(0.25*wm*shadow*vs));
    let boost=(0.8333333-0.404762*guard)*shadow*vs;
    let den=max(1.-(1.-mn)*boost*(1.-sat),1e-4);
    let mnpos=mxpos*(1.-sat/den);
    let mxneg=mx*(1.+(1.-mx)*(wm*shadow*vv));
    let neg=(1.+0.25*vv)*sat*(1.+vv-vv*sat*0.5*(sat+1.)*shadow);
    let mnneg=mxneg*(1.-neg);
    let low=clamp(select(mnneg,mnpos,vv>0.),0.,1.); let high=clamp(select(mxneg,mxpos,vv>0.),0.,1.);
    return clamp(select(v,vec3f(low)+(v-mn)*((high-low)/max(d,1e-6)),d>1e-6),vec3f(0.),vec3f(1.));
}
fn hsl_settings(sector:u32, record:u32, local:bool)->vec3f {
    if !local { return p.hsl[sector].xyz; }
    let offset=record*24u+sector*3u;
    return vec3f(bitcast<f32>(local_data[offset]),bitcast<f32>(local_data[offset+1u]),bitcast<f32>(local_data[offset+2u]));
}
fn display_hsl(v: vec3f, record:u32, local:bool) -> vec3f {
    let stats=hsv(v); let hue=stats.x; let low=stats.z; let high=stats.w; let chroma=high-low;
    if chroma<=1e-6 { return v; }
    let centers=array<f32,8>(0.,30.,55.,95.,160.,230.,275.,330.);
    let left=array<f32,8>(30.,30.,25.,40.,65.,70.,45.,55.);
    let right=array<f32,8>(30.,25.,40.,65.,70.,45.,55.,30.);
    let neg=array<f32,8>(30.,30.,30.,36.,58.5,63.,40.5,49.5);
    let pos=array<f32,8>(30.,30.,36.,58.5,63.,40.5,49.5,30.);
    var shift=vec3f(0.);
    for(var i=0u;i<8u;i++) {
        let raw=hue-centers[i]/360.; let deg=(raw-round(raw))*360.;
        let weight=max(0.,1.-abs(deg)/select(right[i],left[i],deg<0.));
        let adj=clamp(hsl_settings(i,record,local),vec3f(-100.),vec3f(100.))/100.;
        shift+=weight*vec3f(adj.x*select(pos[i],neg[i],adj.x<0.),adj.y,adj.z);
    }
    let c2=chroma*(2.-chroma); let c4=c2*(2.-c2); let c8=c4*(2.-c4); let le=shift.z*c8;
    let lo1=low*(1.+le*(1.-low)); let hi1=high*(1.+le*(1.-high));
    let lo=select(low,clamp(lo1*(1.+le*(1.-lo1)),0.,1.),abs(le)>1e-6);
    let hi=select(high,clamp(hi1*(1.+le*(1.-hi1)),0.,1.),abs(le)>1e-6);
    let ch=hi-lo; let sat=select(0.,ch/max(hi,1e-6),hi>1e-6);
    let th=clamp(hi*16.,0.,1.); let sk=0.8333333*shift.y*th*(2.-th)*(1.-sat);
    let den=max(1.-(1.-lo)*sk,1e-4); let mid=0.5*(lo+hi);
    let outlo=clamp(select(lo-(mid-lo)*shift.y,hi-ch/den,shift.y>0.),0.,1.);
    let outhi=clamp(select(hi+(hi-mid)*shift.y,hi,shift.y>0.),0.,1.);
    let h6=wrap(hue+shift.x/360.)*6.; let raw=vec3f(h6)+vec3f(5.,3.,1.);
    let k=raw-floor(raw/6.)*6.; let ramp=vec3f(1.)-clamp(min(k,4.-k),vec3f(0.),vec3f(1.));
    return clamp(vec3f(outlo)+(outhi-outlo)*ramp,vec3f(0.),vec3f(1.));
}
fn global_hsl(v:vec3f)->vec3f {return display_hsl(v,0u,false);}
fn local_mask_value(point:vec2i,channel:u32,custom:bool)->f32 {
    var bank=lp.ai;if custom{bank=lp.custom;}
    if bank.w==0u{return 0.;}
    let xy=vec2u(clamp(point,vec2i(0),vec2i(bank.xy)-1));
    if !custom && bank.z==69u {return sparse_byte(xy,channel)/255.;}
    if channel>=bank.z {return 0.;}
    let index=(xy.y*bank.x+xy.x)*bank.z+channel;
    var word=0u;if custom{word=local_custom[index/4u];}else{word=local_ai[index/4u];}
    return f32((word>>((index%4u)*8u))&255u)/255.;
}
fn local_mask(uv:vec2f,channel:u32,custom:bool)->f32 {
    var size=lp.ai.xy;if custom{size=lp.custom.xy;}
    let pos=uv*vec2f(size)-0.5;let lo=vec2i(floor(pos));let t=pos-floor(pos);
    let top=mix(local_mask_value(lo,channel,custom),local_mask_value(lo+vec2i(1,0),channel,custom),t.x);
    let bottom=mix(local_mask_value(lo+vec2i(0,1),channel,custom),local_mask_value(lo+vec2i(1,1),channel,custom),t.x);
    return clamp(mix(top,bottom,t.y),0.,1.);
}
fn local_curve(value:f32,record:u32,channel:u32)->f32 {
    let position=clamp(value,0.,1.)*255.;let lo=u32(floor(position));let t=position-floor(position);
    let result=mix(local_curves[record*256u+lo][channel],local_curves[record*256u+min(lo+1u,255u)][channel],t);
    return select(0.,result,abs(result)<=65504.);
}
fn local_apply(base:vec3f,xy:vec2i)->vec3f {
    if lp.config.x==0u{return base;}
    let uv=textureLoad(guide_coordinates,xy,0).rg;var delta=vec3f(0.);var weight=0.;
    if any(uv<vec2f(0.)) || any(uv>vec2f(1.)) {return base;}
    for(var dense=0u;dense<lp.config.x;dense++){
        let offset=lp.config.z+dense*4u;
        if local_data[offset+3u]==0u {continue;}
        let mask=local_data[offset];let semantic=local_data[offset+1u];let record=local_data[offset+2u];
        var coverage=0.;
        if mask==1u {var count=4u;if lp.ai.z==69u {count=local_ai[1u];}for(var person=0u;person<count;person++){coverage=max(coverage,local_mask(uv,person*17u+semantic,false));}}
        else if mask==2u && semantic==0u{coverage=local_mask(uv,11u,false);}
        else if mask>=3u && mask<=6u{coverage=local_mask(uv,(mask-3u)*17u+semantic,false);}
        else if mask>=7u && mask<=14u && semantic==0u{coverage=local_mask(uv,mask-7u,true);}
        if coverage<=0. {continue;}
        let master=vec3f(local_curve(base.r,record,0u),local_curve(base.g,record,0u),local_curve(base.b,record,0u));
        let rgb=vec3f(local_curve(master.r,record,1u),local_curve(master.g,record,2u),local_curve(master.b,record,3u));
        let adjusted=display_hsl(rgb,record,true);
        weight+=coverage;delta+=coverage*(adjusted-base);
    }
    if weight==0. {return base;}
    return clamp(base+delta/max(1.,weight),vec3f(0.),vec3f(1.));
}
fn native(v: vec3f) -> vec3f {
    var hsl_enabled=false;
    for(var i=0u;i<8u;i++) { hsl_enabled=hsl_enabled || any(p.hsl[i].xyz!=vec3f(0.)); }
    let color_enabled=abs(p.controls.x)>1e-4 || abs(p.controls.y)>1e-4 || hsl_enabled;
    if !color_enabled { return v; }
    let lin=decode(v);
    var pp=clamp(vec3f(dot(lin,vec3f(0.52925831,0.33015621,0.14058548)),dot(lin,vec3f(0.098386407,0.87345207,0.028161526)),dot(lin,vec3f(0.016864598,0.11764175,0.86549366))),vec3f(0.),vec3f(1.));
    pp=vibrance(preserve(pp,0u));
    if hsl_enabled {pp=global_hsl(pp);}
    if abs(p.controls.x)>1e-4 {
        let y=pp.r*0.28808594+pp.g*0.71191406;
        pp=clamp(vec3f(y)+(pp-y)*(1.+clamp(p.controls.x/100.,-1.,1.)),vec3f(0.),vec3f(1.));
    }
    pp=preserve(pp,257u);
    let outlin=vec3f(pp.r*2.03448720-pp.g*0.72769541-pp.b*0.30679179,-pp.r*0.22889137+pp.g*1.23179183-pp.b*0.00290047,-pp.r*0.00853112-pp.g*0.15325110+pp.b*1.16178221);
    return encode(clamp(outlin,vec3f(0.),vec3f(1.)));
}
fn calibration(v: vec3f) -> vec3f {
    let cs=clamp(p.calibration_sat.xyz/100.,vec3f(-1.),vec3f(1.)); if all(abs(cs)<=vec3f(1e-4)) { return v; }
    let mx=max(v.r,max(v.g,v.b)); let mn=min(v.r,min(v.g,v.b)); let d=mx-mn;
    let sat=d/(mx+1e-10); var h=0.;
    if d>1e-10 {
        if mx==v.r {h=wrap((v.g-v.b)/(6.*d+1e-10));} else if mx==v.g {h=(v.b-v.r)/(6.*d+1e-10)+1./3.;} else {h=(v.r-v.g)/(6.*d+1e-10)+2./3.;}
    }
    h=abs(h); let r2=cs*select(vec3f(1.),vec3f(0.8),cs<vec3f(0.)); let sum=r2.x+r2.y+r2.z;
    let r1=clamp((sum+1.6)*(-2.5),0.,1.); let ry=clamp((sum+2.)*2.5,0.,1.);
    let adj=(-r2-1.)*r1+r2; let eff=select(sat,(sat-1.)*ry+1.,sum< -1.6);
    let tr=min(h*6.06061,1.); let r6=clamp(vec3f((h-0.839)*6.21118,(h-0.333)*(-5.95238),(h-0.165)*5.95238),vec3f(0.),vec3f(1.));
    let rw=max((h-0.165)*(-6.06061),0.);
    let r4=clamp(vec4f((h-0.498)*(-6.06061),(h-0.333)*6.06061,(h-0.498)*5.78035,(h-0.839)*(-5.95238)),vec4f(0.),vec4f(1.));
    let r3=clamp(vec3f((h-0.671)*(-5.78035),(h-0.671)*5.95238,(h-1.)*(-6.21118)),vec3f(0.),vec3f(1.));
    let ar=r6.x+rw; let am=r3.y*r3.z; let ary=tr*r6.y; let ayg=r4.x*r6.z; let agc=r4.y*r3.x; let acb=r4.w*r4.z;
    let r7=vec3f(ary+am+ar,ary+ayg+agc,acb+agc+am); let m=(1.-r7)*vec3f(0.52,0.10,0.38)+r7;
    let lum=vec3f(ar*0.543+ary*0.349+am*0.38,ayg*0.642+ary*0.349+agc*0.321,acb*0.55+agc*0.321+am*0.38)+(1.-sat)*0.165;
    let y=dot(v,lum); let k=adj*eff*m;
    let v1=v-k.x*(vec3f(y)-v); let v2=v1-k.y*(vec3f(y)-v1);
    return clamp(v2-k.z*(vec3f(y)-v2),vec3f(0.),vec3f(1.));
}
fn lab(v: vec3f) -> vec3f {
    let lms=vec3f(dot(v,vec3f(0.4121764600,0.5362739563,0.05144037306)),dot(v,vec3f(0.2119092047,0.6807178855,0.1073998436)),dot(v,vec3f(0.08834481239,0.2818539739,0.6302809119)));
    let c=sign(lms)*pow(abs(lms),vec3f(1./3.));
    return vec3f(dot(c,vec3f(0.2104542553,0.7936177850,-0.004072046839)),dot(c,vec3f(1.977998495,-2.428592205,0.4505937099)),dot(c,vec3f(0.02590403706,0.7827717662,-0.8086757660)));
}
fn rgb(v: vec3f) -> vec3f {
    let t=vec3f(v.x+0.3963377774*v.y+0.2158037573*v.z,v.x-0.1055613458*v.y-0.06385417283*v.z,v.x-0.08948418498*v.y-1.291485548*v.z); let c=t*t*t;
    return vec3f(dot(c,vec3f(4.077186584,-3.307622433,0.2308591902)),dot(c,vec3f(-1.268576503,2.609687090,-0.3411557376)),dot(c,vec3f(-0.004196542781,-0.7033996582,1.706796050)));
}
/// Hue- and lightness-preserving Oklab gamut compression into linear sRGB [0, 1]^3.
/// In-gamut colors pass through bit-for-bit unchanged.
fn oklab_to_srgb_gamut(ok: vec3f) -> vec3f {
    let raw = rgb(ok);
    if all(raw >= vec3f(0.0)) && all(raw <= vec3f(1.0)) {
        return raw;
    }
    let l = clamp(ok.x, 0.0, 1.0);
    if l <= 0.0 { return vec3f(0.0); }
    if l >= 1.0 { return vec3f(1.0); }
    var lo = 0.0;
    var hi = 1.0;
    for (var i = 0u; i < 7u; i++) {
        let mid = 0.5 * (lo + hi);
        let cand = rgb(vec3f(l, ok.y * mid, ok.z * mid));
        let inside = all(cand >= vec3f(0.0)) && all(cand <= vec3f(1.0));
        lo = select(lo, mid, inside);
        hi = select(mid, hi, inside);
    }
    return clamp(rgb(vec3f(l, ok.y * lo, ok.z * lo)), vec3f(0.0), vec3f(1.0));
}
fn fade_weight(width: f32, delta: f32) -> f32 { return 1.-smooth_unit((delta-width*0.5)/max(width*0.5,1e-6)); }
fn bw_band(h: f32, i: u32, next: u32, start: f32, end: f32, previous: f32) -> f32 {
    var span=angle(end-start);if span<0. {span+=6.283185307179586;}
    var dist=angle(h-start);if dist<0. {dist+=6.283185307179586;}
    let blend=0.5-0.5*cos(clamp(dist/span,0.,1.)*3.141592653589793);
    let value=mix(p.bw_mix[i/4u][i%4u],p.bw_mix[next/4u][next%4u],blend);
    return select(previous,value,dist<=span);
}
fn perceptual(v: vec3f) -> vec3f {
    let labs=lab(v); var l=labs.x; var c=length(labs.yz); var h=atan2(labs.z,labs.y);
    let bw=p.grade_control.w>0.5;
    if !bw {
        for(var i=0u;i<p.config.y;i++) {
            let sample_value=p.points[i].sample;let adjustment=p.points[i].adjustment;
            let widths=max(p.points[i].widths.xyz,vec3f(1e-6));
            let hw=select(fade_weight(widths.x,abs(angle(h-sample_value.z)))*smooth_unit((c-0.005)/0.02),1.,sample_value.y<0.02);
            let w=hw*fade_weight(widths.y,abs(c-sample_value.y))*fade_weight(widths.z,abs(l-sample_value.x));
            h+=w*(sample_value.w*angle(h-sample_value.z)+adjustment.x);
            c=max((c+w*sample_value.w*(c-sample_value.y))*(1.+w*adjustment.y),0.);
            l+=w*(sample_value.w*(l-sample_value.x)+adjustment.z);
        }
    }
    if p.finish.w>0.5 { c*=0.88; }
    if bw {
        // Explicit reverse band selection avoids NVIDIA 615's dynamic-array loop crash.
        var mixv=bw_band(h,7u,0u,-0.2840927839,0.5101099610,0.);
        mixv=bw_band(h,6u,7u,-1.155968547,-0.2840927839,mixv);
        mixv=bw_band(h,5u,6u,-1.678377032,-1.155968547,mixv);
        mixv=bw_band(h,4u,5u,-2.883094788,-1.678377032,mixv);
        mixv=bw_band(h,3u,4u,2.487289429,-2.883094788,mixv);
        mixv=bw_band(h,2u,3u,1.916153312,2.487289429,mixv);
        mixv=bw_band(h,1u,2u,0.9210542440,1.916153312,mixv);
        mixv=bw_band(h,0u,1u,0.5101099610,0.9210542440,mixv);
        l=max(l+mixv*min(c/0.2,1.)*0.25,0.); c=0.;
    }
    var result=vec3f(l,c*cos(h),c*sin(h));
    if p.grade_control.x>0.5 {
        let m=0.5-clamp(p.grade_control.z,-1.,1.)*0.25; let width=0.15+clamp(p.grade_control.y,0.,1.)*0.5;
        let ws=1.-smooth_unit((l-(m-width))/(width*1.25)); let wh=smooth_unit((l-(m-width*0.25))/(width*1.25));
        let weights=vec4f(ws,max(1.-ws-wh,0.),wh,1.);
        for(var i=0u;i<4u;i++) { result+=p.grading[i].zxy*weights[i]; }
    }
    return oklab_to_srgb_gamut(result);
}
fn vignette(v: vec3f, xy: vec2f) -> vec3f {
    let amount=clamp(p.vignette.x/100.,-1.,1.); if abs(amount)<=1e-4 {return v;}
    let mid=clamp(p.vignette.y/100.,0.,1.); let feather=clamp(p.vignette.z,0.,1.); let roundness=clamp(p.vignette.w,-1.,1.);
    let wh=max(p.canvas.xy,vec2f(1.)); let uv=clamp(xy/wh,vec2f(0.),vec2f(1.))*2.-1.; let landscape=wh.x>=wh.y;
    let aspect=max(wh.x/wh.y,wh.y/wh.x); let k=pow(aspect,-2.*roundness);
    let coef=select(vec2f(k,1.),vec2f(1.,k),landscape)/(1.+k); let dpos=dot(uv*uv,coef);
    let radius=0.5+0.45*roundness; let il=max(0.,0.5-radius*aspect); let ish=-0.45*roundness;
    let inset=select(vec2f(il,ish),vec2f(ish,il),landscape);
    let f=max(vec2f(0.),abs(uv)*0.5-inset)/max(0.5-inset,vec2f(1e-6));
    let d2=clamp(select(0.5*dot(f,f),dpos,roundness>=0.),0.,1.);
    let v15=(mid*0.25+0.75)*(2.*mid-1.)*0.25989318568658965+0.7071067811865476;
    let tau=(1.-v15*v15)/max(v15*v15,1e-9); let vf=1.5*feather/(0.5*feather+1.); let a=(1.-vf)/8.+vf;
    let power=1./(a*a); let dw=tau*d2/max((tau-1.)*d2+1.,1e-9); let t=2.*dw-1.;
    var raw=1.; if t<= -0.9999 {raw=0.;} else if t<=0. {raw=pow(max(1.+t,1e-9),power)*0.5;} else if t<1. {raw=1.-pow(max(1.-t,1e-9),power)*0.5;}
    let pos=1.-0.62*decode(vec3f(max(amount,0.))).x*decode(vec3f(raw)).x;
    let neg=1.-(1.-decode(vec3f(max(1.-raw,0.))).x)*(1.-decode(vec3f(max(amount+1.,0.))).x);
    let gain=select(neg,pos,amount>=0.);
    if p.vignette_extra.y>1.5 {
        let sr=encode(v); return decode(clamp(select(sr*gain,sr+(1.-sr)*(1.-gain),amount>=0.),vec3f(0.),vec3f(1.)));
    }
    if p.vignette_extra.y>0.5 {
        let cl=max(v,vec3f(0.));
        return select(cl*gain,cl+max(vec3f(1.)-cl,vec3f(0.))*(1.-gain),amount>=0.);
    }
    let cl=clamp(v,vec3f(0.),vec3f(1.));
    let pp=clamp(vec3f(dot(cl,vec3f(0.529360,0.330103,0.140661)),dot(cl,vec3f(0.098388,0.873463,0.028098)),dot(cl,vec3f(0.016851,0.117711,0.865681))),vec3f(0.),vec3f(1.));
    let sc=vec3f(lut(pp.x,0u),lut(pp.y,0u),lut(pp.z,0u));
    let th=clamp((max(sc.x,max(sc.y,sc.z))-0.18)/0.82,0.,1.);
    let ng=gain+clamp(p.vignette_extra.x,0.,1.)*th*(1.-gain);
    let outsc=clamp(select(sc*ng,1.-(1.-sc)*gain,amount>=0.),vec3f(0.),vec3f(1.));
    let op=vec3f(lut(outsc.x,257u),lut(outsc.y,257u),lut(outsc.z,257u));
    return max(vec3f(op.x*2.034030-op.y*0.727352-op.z*0.306893,-op.x*0.228844+op.y*1.231730-op.z*0.002795,-op.x*0.008475-op.y*0.153327+op.z*1.161514),vec3f(0.));
}
fn curve(v: f32, channel: u32) -> f32 {
    let pos=clamp(v,0.,1.)*f32(p.config.z-1u); let base=u32(floor(pos)); let frac=pos-floor(pos);
    return mix(luts[1538u+base*4u+channel],luts[1538u+min(base+1u,p.config.z-1u)*4u+channel],frac);
}
fn display_curve(v: vec3f) -> vec3f {
    // Halide gates both parametric and point curves with apply_curve.
    if p.config.x==0u {return v;}
    var c=v;
    if p.config.w!=0u {
        for(var i=0u;i<3u;i++) {let pos=clamp(c[i],0.,1.)*1023.;let lo=u32(floor(pos));c[i]=mix(luts[514u+lo],luts[514u+min(lo+1u,1023u)],pos-floor(pos));}
    }
    return clamp(vec3f(curve(curve(c.r,0u),1u),curve(curve(c.g,0u),2u),curve(curve(c.b,0u),3u)),vec3f(0.),vec3f(1.));
}
fn guide_pixel(xy: vec2i) -> f32 {
    return textureLoad(guide,clamp(xy,vec2i(0),vec2i(textureDimensions(guide))-1),0).g;
}
fn guide_position(xy: vec2i) -> vec2f {
    if p.guide_options.x>0.5 {
        let value=textureLoad(guide_coordinates,xy,0).rg;
        return select(value,value*vec2f(textureDimensions(guide))-0.5,p.guide_options.y>0.5);
    }
    return (vec2f(xy)+0.5)*p.guide_transform.xy+p.guide_transform.zw-0.5;
}
fn guide_luma(position: vec2f) -> f32 {
    let base=vec2i(floor(position));let t=fract(position);
    let top=mix(guide_pixel(base),guide_pixel(base+vec2i(1,0)),t.x);
    let bottom=mix(guide_pixel(base+vec2i(0,1)),guide_pixel(base+vec2i(1,1)),t.x);
    let value=mix(top,bottom,t.y);
    return sqrt(clamp(select(0.,value,abs(value)<=65504.),0.,1.));
}
fn glow_tap(position: vec2f) -> f32 {let g=guide_luma(position);return smooth_unit((g-0.35)/0.55)*g;}
fn grain_hash(xy: vec2i) -> f32 {
    var h=bitcast<u32>(xy.x)*0x9e3779b1u ^ bitcast<u32>(xy.y)*0x85ebca77u ^ 0x68bc21ebu;
    h=(h^(h>>16u))*0x7feb352du;h=(h^(h>>15u))*0x846ca68bu;h=h^(h>>16u);
    return f32(h&0x00ffffffu)/16777215.;
}
fn grain(xy: vec2f, lum: f32) -> f32 {
    let amount=clamp(p.finish.x/100.,0.,1.);if amount<=1e-6 {return 0.;}
    let size=clamp(p.finish.y,0.2,4.);let rough=clamp(p.finish.z,0.,1.);
    // Scale grain particles above 2048px so 4K/45MP exports match preview grain 1:1.
    let canvas_scale=max(max(p.canvas.x,p.canvas.y)/2048.,1.);
    let pixel=floor(xy);let cell=(0.65+size*0.75)*canvas_scale;let coarse=pixel/cell;let base=vec2i(floor(coarse));
    let frac=vec2f(smooth_unit(fract(coarse.x)),smooth_unit(fract(coarse.y)));
    let top=mix(grain_hash(base),grain_hash(base+vec2i(1,0)),frac.x);
    let bottom=mix(grain_hash(base+vec2i(0,1)),grain_hash(base+vec2i(1,1)),frac.x);
    let noise=mix(top,bottom,frac.y)-0.5;let fine=grain_hash(vec2i(floor(pixel/canvas_scale))+vec2i(17,31))-0.5;
    let n=mix(noise,noise*0.60+fine*0.65,rough)*(0.85+rough*0.30);
    let l=clamp(lum,0.,1.);let env=0.25+2.1*l*(1.-l)-0.35*l;
    return n*amount*0.42*max(env,0.08);
}
fn display_input(v: vec3f) -> vec3f { return clamp(encode(v),vec3f(0.),vec3f(1.)); }
fn write_finish(xy: vec2i, color: vec3f) {
    let input_alpha=textureLoad(s1_base_image,xy,0).a;
    let alpha=select(0.,clamp(input_alpha,0.,1.),abs(input_alpha)<=65504.);
    // Quantize explicitly: unorm texture conversion otherwise uses ties-to-even.
    textureStore(output,xy,floor(vec4f(color,alpha)*255.+0.5)/255.);
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let dims=textureDimensions(output);if any(id.xy>=dims) {return;}
    let xy=vec2i(id.xy);let input=textureLoad(source,xy,0);
    let base=display_input(input.rgb);
    var color=calibration(native(local_apply(base,xy)));
    let perceptual_enabled=p.finish.w>0.5 || p.grade_control.w>0.5 || p.grade_control.x>0.5 || p.config.y>0u;
    if perceptual_enabled || p.vignette.x!=0. {
        var lin=decode(color);if perceptual_enabled {lin=perceptual(lin);}
        color=clamp(encode(vignette(lin,vec2f(id.xy)+p.canvas.zw+0.5)),vec3f(0.),vec3f(1.));
    } else {
        let hi=max(color.x,max(color.y,color.z));let lo=min(color.x,min(color.y,color.z));
        if hi-lo<=1e-6 {color=vec3f((hi+lo)*0.5);}
    }
    color=display_curve(color);let fade=clamp(p.controls.z/100.,0.,1.);
    if fade>0.001 {color=mix(color,((-0.87*color+1.515)*color)*color+0.24,fade);}
    let glow=clamp(p.controls.w/100.,0.,1.);
    if glow>0.001 {
        let gxy=guide_position(xy);
        let bloom=(glow_tap(gxy)*4.+glow_tap(gxy+vec2f(-4.,-4.))+glow_tap(gxy+vec2f(4.,-4.))+glow_tap(gxy+vec2f(-4.,4.))+glow_tap(gxy+vec2f(4.,4.)))*0.125;
        let local=smooth_unit((guide_luma(gxy)-0.30)/0.55);let val=clamp((vec3f(bloom*0.72)+color*local*0.35)*glow,vec3f(0.),vec3f(1.));
        color=clamp(color+val-color*val,vec3f(0.),vec3f(1.));
    }
    let noise=grain(vec2f(id.xy)+p.canvas.zw+0.5,dot(color,vec3f(0.2126,0.7152,0.0722)));
    color=clamp(clean(color+noise),vec3f(0.),vec3f(1.));
    write_finish(xy,color);
}

// ROI1: header (magic, owner count, extent), five words per owner, background, ROI bytes.
fn sparse_byte(at:vec2u,ch:u32)->f32 {
    let owner=ch/17u;
    let count=local_ai[1u];
    if owner>=count {return 0.;}
    var index=16u+count*20u+at.y*local_ai[2u]+at.x;
    if ch!=11u {
        let d=4u+owner*5u;
        let lo=vec2u(local_ai[d],local_ai[d+1u]);
        let hi=vec2u(local_ai[d+2u],local_ai[d+3u]);
        if any(at<lo) || any(at>=hi) {return 0.;}
        index=local_ai[d+4u]+((at.y-lo.y)*(hi.x-lo.x)+at.x-lo.x)*17u+ch%17u;
    }
    return f32((local_ai[index/4u]>>((index%4u)*8u))&255u);
}
