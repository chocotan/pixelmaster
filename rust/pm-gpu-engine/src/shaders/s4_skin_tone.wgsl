struct Params {
    amounts: vec4f, finishing: vec4f, face_mask: vec4u, local_mask: vec4u,
    translucency_hsl: vec4f, preset_hsl: array<vec4f,8>, curve_rows: vec4u,
}
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba16float,write>;
@group(0) @binding(2) var geometry: texture_2d<f32>;
@group(0) @binding(3) var<uniform> p: Params;
@group(0) @binding(4) var<storage,read> face_bytes: array<u32>;
@group(0) @binding(5) var<storage,read> local_bytes: array<u32>;
@group(0) @binding(6) var lut_sampler: sampler;
@group(0) @binding(7) var whiten: texture_3d<f32>;
@group(0) @binding(8) var ruddy: texture_3d<f32>;
@group(0) @binding(9) var temperature: texture_3d<f32>;
@group(0) @binding(10) var tint: texture_3d<f32>;
@group(0) @binding(12) var preset: texture_3d<f32>;
@group(0) @binding(13) var<storage,read> curves: array<f32>;

fn clean(v: vec3f) -> vec3f { return select(vec3f(0.),v,abs(v)<=vec3f(65504.)); }
fn encode(v0: vec3f) -> vec3f {
    let v=max(v0,vec3f(0.));
    return select(1.055*pow(v,vec3f(1./2.4))-0.055,v*12.92,v<=vec3f(0.0031308));
}
fn decode(v0: vec3f) -> vec3f {
    let v=clamp(clean(v0),vec3f(0.),vec3f(1.));
    return select(pow((v+0.055)/1.055,vec3f(2.4)),v/12.92,v<=vec3f(0.04045));
}
fn byte_at(xy: vec2i, channel: u32, local: bool) -> f32 {
    let info=select(p.face_mask,p.local_mask,local);
    let at=vec2u(clamp(xy,vec2i(0),vec2i(info.xy)-1));
    if local && info.z==69u {return sparse_byte(at,channel);}
    if channel>=info.z {return 0.;}
    let index=(at.y*info.x+at.x)*info.z+channel;
    var word=0u;
    if local { word=local_bytes[index/4u]; } else { word=face_bytes[index/4u]; }
    return f32((word>>((index%4u)*8u))&255u);
}
fn mask(uv: vec2f, channel: u32, local: bool) -> f32 {
    if local && p.local_mask.w==0u { return 0.; }
    let info=select(p.face_mask,p.local_mask,local);
    let pos=uv*vec2f(info.xy)-0.5; let base=vec2i(floor(pos)); let f=pos-floor(pos);
    let top=mix(byte_at(base,channel,local),byte_at(base+vec2i(1,0),channel,local),f.x);
    let bottom=mix(byte_at(base+vec2i(0,1),channel,local),byte_at(base+vec2i(1,1),channel,local),f.x);
    return clamp(mix(top,bottom,f.y)/255.,0.,1.);
}
fn apply_lut(rgb: vec3f, table: texture_3d<f32>, coverage: f32, amount: f32) -> vec3f {
    let alpha=coverage*amount;
    if alpha<=0.001 { return rgb; }
    let edge=f32(textureDimensions(table).x);
    let uvw=(rgb*(edge-1.)+0.5)/edge;
    let mapped=textureSampleLevel(table,lut_sampler,uvw,0.).rgb;
    return mix(rgb,mapped,alpha);
}
fn scalar_curve(value: f32, channel: u32) -> f32 {
    let last=select(256.,255.,channel>=2u);
    let pos=clamp(value,0.,1.)*last; let lo=min(u32(floor(pos)),u32(last)-1u);
    var offset=channel*257u;
    if channel>=2u {offset=514u+p.curve_rows[channel-2u]*256u;}
    let sampled=mix(curves[offset+lo],curves[offset+lo+1u],pos-f32(lo));
    return select(sampled,sampled*(1./255.),channel>=2u);
}
fn preserve(v: vec3f, channel: u32) -> vec3f {
    let hi=max(v.r,max(v.g,v.b)); let lo=min(v.r,min(v.g,v.b)); let span=hi-lo;
    let nh=scalar_curve(hi,channel); let nl=scalar_curve(lo,channel);
    let scale=(nh-nl)/max(span,1e-6);
    return clamp(select(vec3f(nh),vec3f(nl)+(v-lo)*scale,span>1e-6),vec3f(0.),vec3f(1.));
}
fn hsl(v: vec3f, is_preset: bool) -> vec3f {
    let hi=max(v.r,max(v.g,v.b)); let lo=min(v.r,min(v.g,v.b)); let chroma=hi-lo;
    var hn=0.;
    if chroma>1e-6 {
        if hi==v.r {hn=(v.g-v.b)/chroma;} else if hi==v.g {hn=2.+(v.b-v.r)/chroma;} else {hn=4.+(v.r-v.g)/chroma;}
    }
    let hue=hn/6.-floor(hn/6.);
    let centers=array<f32,8>(0.,30.,55.,95.,160.,230.,275.,330.);
    let left=array<f32,8>(30.,30.,25.,40.,65.,70.,45.,55.);
    let right=array<f32,8>(30.,25.,40.,65.,70.,45.,55.,30.);
    let neg=array<f32,8>(30.,30.,30.,36.,58.5,63.,40.5,49.5);
    let pos=array<f32,8>(30.,30.,36.,58.5,63.,40.5,49.5,30.);
    var shift=vec3f(0.);
    for(var i=0u;i<8u;i++) {
        let raw=hue-centers[i]/360.; let deg=(raw-round(raw))*360.;
        let weight=max(0.,1.-abs(deg)/select(right[i],left[i],deg<0.));
        let control=select(p.translucency_hsl.xyz,p.preset_hsl[i].xyz,is_preset);
        let adj=clamp(control,vec3f(-100.),vec3f(100.))/100.;
        shift+=weight*vec3f(adj.x*select(pos[i],neg[i],adj.x<0.),adj.y,adj.z);
    }
    let c2=chroma*(2.-chroma); let c4=c2*(2.-c2); let c8=c4*(2.-c4); let le=shift.z*c8;
    let lo1=lo*(1.+le*(1.-lo)); let hi1=hi*(1.+le*(1.-hi));
    let lol=select(lo,clamp(lo1*(1.+le*(1.-lo1)),0.,1.),abs(le)>1e-6);
    let hil=select(hi,clamp(hi1*(1.+le*(1.-hi1)),0.,1.),abs(le)>1e-6);
    let chl=hil-lol; let sat=select(0.,chl/max(hil,1e-6),hil>1e-6);
    let th=clamp(hil*16.,0.,1.); let fade=th*(2.-th);
    let sk=0.8333333*shift.y*fade*(1.-sat); let den=max(1.-(1.-lol)*sk,1e-4);
    let mid=0.5*(lol+hil);
    let outlo=clamp(select(lol-(mid-lol)*shift.y,hil-chl/den,shift.y>0.),0.,1.);
    let outhi=clamp(select(hil+(hil-mid)*shift.y,hil,shift.y>0.),0.,1.);
    let hh=hue+shift.x/360.; let h6=(hh-floor(hh))*6.;
    let raw=vec3f(h6)+vec3f(5.,3.,1.); let k=raw-floor(raw/6.)*6.;
    let ramp=vec3f(1.)-clamp(min(k,4.-k),vec3f(0.),vec3f(1.));
    let result=clamp(vec3f(outlo)+(outhi-outlo)*ramp,vec3f(0.),vec3f(1.));
    return select(result,v,chroma<=1e-6);
}
fn prophoto(rgb: vec3f, coverage: f32, is_preset: bool) -> vec3f {
    let sr=clamp(rgb,vec3f(0.),vec3f(1.));
    let lin=decode(sr);
    let pp=clamp(vec3f(
        lin.r*0.5290189743+lin.g*0.3302165866+lin.b*0.1407644302,
        lin.r*0.0982636809+lin.g*0.8732445240+lin.b*0.0284917951,
        lin.r*0.0168586187+lin.g*0.1177721843+lin.b*0.8653692007),vec3f(0.),vec3f(1.));
    let tuned=hsl(preserve(pp,0u),is_preset);
    let ek=preserve(tuned,1u);
    let outlin=clamp(vec3f(
        2.0342894559*ek.r-0.7273081487*ek.g-0.3069813072*ek.b,
        -0.2289247533*ek.r+1.2317165835*ek.g-0.0027918302*ek.b,
        -0.0084694439*ek.r-0.1533260005*ek.g+1.1617954445*ek.b),vec3f(0.),vec3f(1.));
    return select(sr,mix(sr,clamp(encode(outlin),vec3f(0.),vec3f(1.)),clamp(coverage,0.,1.)),coverage>0.001);
}
fn translucency(rgb: vec3f, coverage: f32) -> vec3f {
    if p.finishing.y<=0.05 || coverage<=0.001 { return rgb; }
    let w=clamp(1.-(max(rgb.r,max(rgb.g,rgb.b))+min(rgb.r,min(rgb.g,rgb.b)))*0.5,0.,1.);
    let bright=vec3f(scalar_curve(rgb.r,2u),scalar_curve(rgb.g,2u),scalar_curve(rgb.b,2u));
    let contrast=vec3f(scalar_curve(bright.r,3u),scalar_curve(bright.g,3u),scalar_curve(bright.b,3u));
    // Preserve SkinRetuneBrightness's two separate source-based mixes.
    let inner=rgb*(1.-w)+contrast*w;
    let outer=rgb*(1.-coverage)+inner*coverage;
    return prophoto(outer,coverage,false);
}
fn cbrt_pos(x: f32) -> f32 {
    return select(0., pow(max(x, 1e-12), 1. / 3.), x > 1e-12);
}
fn linear_to_oklab(c: vec3f) -> vec3f {
    let l=cbrt_pos(0.4122214708*c.r+0.5363325363*c.g+0.0514459929*c.b);
    let m=cbrt_pos(0.2119034982*c.r+0.6806995451*c.g+0.1073969566*c.b);
    let s=cbrt_pos(0.0883024619*c.r+0.2817188376*c.g+0.6299787005*c.b);
    return vec3f(
        0.2104542553*l+0.7936177850*m-0.0040720468*s,
        1.9779984951*l-2.4285922050*m+0.4505937099*s,
        0.0259040371*l+0.7827717662*m-0.8086757660*s,
    );
}
fn oklab_to_linear(lab: vec3f) -> vec3f {
    let l_=lab.x+0.3963377774*lab.y+0.2158037573*lab.z;
    let m_=lab.x-0.1055613458*lab.y-0.0638541728*lab.z;
    let s_=lab.x-0.0894841775*lab.y-1.2914855480*lab.z;
    let l=l_*l_*l_; let m=m_*m_*m_; let s=s_*s_*s_;
    return vec3f(
         4.0767416621*l-3.3077115913*m+0.2309699292*s,
        -1.2684380046*l+2.6097574011*m-0.3413193965*s,
        -0.0041960863*l-0.7034186147*m+1.7076147010*s,
    );
}
// Analytic bidirectional Oklab skin lightness with soft highlight ceiling (<=251.7/255),
// black/white exact endpoint anchoring, and equal-hue chroma-protected gamut rolloff.
fn apply_skin_lightness(rgb: vec3f, coverage: f32, amount: f32) -> vec3f {
    if abs(amount)<=0.001 || coverage<=0.001 { return rgb; }
    let sr=clamp(rgb,vec3f(0.),vec3f(1.));
    let srgb_max=max(sr.r,max(sr.g,sr.b));
    let lin=decode(sr);
    let max_lin=max(lin.r,max(lin.g,lin.b));
    let ok=linear_to_oklab(lin);
    let l0=ok.x; let a0=ok.y; let b0=ok.z;
    var cand=lin;
    if amount>0. {
        let u=clamp(amount,0.,1.);
        let sh=smoothstep(0.,0.12,l0);
        let hl_end=1.-smoothstep(0.985,1.,srgb_max);
        let hl=max(1.-l0,0.);
        let lift=0.108*u*sh*hl_end*(hl/(hl+0.06));
        if lift<=1e-6 { return sr; }
        let lt=min(l0+lift,1.);
        let cap_v=vec3f(max(max_lin,decode(vec3f(0.987)).r));
        cand=oklab_to_linear(vec3f(lt,a0,b0));
        if any(cand<vec3f(0.)) || any(cand>cap_v) {
            let s_floor=0.85;
            let cand_fl=oklab_to_linear(vec3f(lt,a0*s_floor,b0*s_floor));
            if all(cand_fl>=vec3f(0.)) && all(cand_fl<=cap_v) {
                var lo_s=s_floor; var hi_s=1.;
                for(var i=0u;i<6u;i++) {
                    let mid=0.5*(lo_s+hi_s);
                    let cm=oklab_to_linear(vec3f(lt,a0*mid,b0*mid));
                    if all(cm>=vec3f(0.)) && all(cm<=cap_v) { lo_s=mid; } else { hi_s=mid; }
                }
                cand=clamp(oklab_to_linear(vec3f(lt,a0*lo_s,b0*lo_s)),vec3f(0.),cap_v);
            } else {
                var lo_t=0.; var hi_t=1.;
                for(var i=0u;i<7u;i++) {
                    let mid=0.5*(lo_t+hi_t);
                    let lm=mix(l0,lt,mid); let sm=mix(1.,s_floor,mid);
                    let cm=oklab_to_linear(vec3f(lm,a0*sm,b0*sm));
                    if all(cm>=vec3f(0.)) && all(cm<=cap_v) { lo_t=mid; } else { hi_t=mid; }
                }
                let lm=mix(l0,lt,lo_t); let sm=mix(1.,s_floor,lo_t);
                cand=clamp(oklab_to_linear(vec3f(lm,a0*sm,b0*sm)),vec3f(0.),cap_v);
            }
        }
    } else {
        let u=clamp(-amount,0.,1.);
        let hl_anchor=1.-smoothstep(0.96,1.,srgb_max);
        let sh_toe=smoothstep(0.,0.14,l0);
        let drop_l=0.092*u*sh_toe*hl_anchor*(l0/(l0+0.14));
        if drop_l<=1e-6 { return sr; }
        let lt=clamp(l0-drop_l,0.,1.);
        cand=oklab_to_linear(vec3f(lt,a0,b0));
        if any(cand<vec3f(0.)) || any(cand>vec3f(1.)) {
            var lo_s=0.; var hi_s=1.;
            for(var i=0u;i<7u;i++) {
                let mid=0.5*(lo_s+hi_s);
                let cm=oklab_to_linear(vec3f(lt,a0*mid,b0*mid));
                if all(cm>=vec3f(0.)) && all(cm<=vec3f(1.)) { lo_s=mid; } else { hi_s=mid; }
            }
            cand=clamp(oklab_to_linear(vec3f(lt,a0*lo_s,b0*lo_s)),vec3f(0.),vec3f(1.));
        }
    }
    let out_srgb=clamp(encode(clamp(cand,vec3f(0.),vec3f(1.))),vec3f(0.),vec3f(1.));
    return mix(sr,out_srgb,clamp(coverage,0.,1.));
}
// Reference SKIN_GREY monochrome protection: keep source HSL (H, S), replace only L.
fn skin_grey_l(src: vec3f, dst: vec3f) -> vec3f {
    let s_hi=max(src.r,max(src.g,src.b)); let s_lo=min(src.r,min(src.g,src.b));
    let d_hi=max(dst.r,max(dst.g,dst.b)); let d_lo=min(dst.r,min(dst.g,dst.b));
    let l_dst=0.5*(d_hi+d_lo);
    let span=s_hi-s_lo;
    if span<=1e-6 { return vec3f(l_dst); }
    var hn=0.;
    if s_hi==src.r { hn=(src.g-src.b)/span; }
    else if s_hi==src.g { hn=2.+(src.b-src.r)/span; }
    else { hn=4.+(src.r-src.g)/span; }
    let h=hn/6.-floor(hn/6.);
    let l_src=0.5*(s_hi+s_lo);
    let sat=span/max(1.-abs(2.*l_src-1.),1e-4);
    let f=h*6.;
    let m=clamp(vec3f(abs(f-3.)-1.,2.-abs(f-2.),2.-abs(f-4.)),vec3f(0.),vec3f(1.));
    let scale=(1.-abs(2.*l_dst-1.))*sat;
    return clamp((m-0.5)*scale+l_dst,vec3f(0.),vec3f(1.));
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let size=textureDimensions(output); if any(id.xy>=size) {return;}
    let xy=vec2i(id.xy); let original=textureLoad(source,xy,0);
    let uv=textureLoad(geometry,xy,0).xy;
    let protection=mask(uv,1u,false);
    let coverage=max(mask(uv,0u,false),mask(uv,2u,false))*(1.-protection);
    let enabled=any(coverage*p.amounts>vec4f(0.001)) || coverage*abs(p.finishing.x)>0.001 ||
        (p.finishing.y>0.05 && coverage>0.001) || coverage*p.finishing.z>0.001;
    if !enabled {textureStore(output,xy,vec4f(max(clean(original.rgb),vec3f(0.)),original.a));return;}
    var rgb=clamp(encode(original.rgb),vec3f(0.),vec3f(1.));
    let src_srgb=rgb;
    rgb=apply_lut(rgb,whiten,coverage,p.amounts.x);
    rgb=apply_lut(rgb,ruddy,coverage,p.amounts.y);
    rgb=apply_lut(rgb,temperature,coverage,p.amounts.z);
    rgb=apply_lut(rgb,tint,coverage,p.amounts.w);
    rgb=translucency(rgb,coverage);
    let pid=u32(p.finishing.w); var preset_mask=coverage;
    if pid>=1u && pid<=4u {
        var teeth=0.;var count=4u;
        if p.local_mask.z==69u {count=local_bytes[1u];}
        for(var i=0u;i<count;i++) {teeth=max(teeth,mask(uv,i*17u+9u,true));}
        preset_mask=clamp(coverage*(1.-clamp(teeth*protection,0.,1.)),0.,1.);
    }
    if p.finishing.z>0.001 {
        rgb=apply_lut(rgb,preset,preset_mask,p.finishing.z);
        if preset_mask>0.001 {rgb=prophoto(rgb,preset_mask,true);}
    }
    rgb=apply_skin_lightness(rgb,coverage,p.finishing.x);
    if (p.curve_rows.w & 4u)!=0u { rgb=skin_grey_l(src_srgb,rgb); }
    let linear=decode(rgb)+max(original.rgb-1.,vec3f(0.));
    textureStore(output,xy,vec4f(max(clean(linear),vec3f(0.)),original.a));
}

// This entry point has no texture/sampler LUT bindings in its pipeline layout.
@compute @workgroup_size(8,8)
fn curves_only(@builtin(global_invocation_id) id: vec3u) {
    let size=textureDimensions(output); if any(id.xy>=size) {return;}
    let xy=vec2i(id.xy); let original=textureLoad(source,xy,0);
    let uv=textureLoad(geometry,xy,0).xy;
    let protection=mask(uv,1u,false);
    let coverage=max(mask(uv,0u,false),mask(uv,2u,false))*(1.-protection);
    let has_tr=p.finishing.y>0.05 && coverage>0.001;
    let has_light=coverage*abs(p.finishing.x)>0.001;
    if !(has_tr || has_light) {
        textureStore(output,xy,vec4f(max(clean(original.rgb),vec3f(0.)),original.a));return;
    }
    var rgb=clamp(encode(original.rgb),vec3f(0.),vec3f(1.));
    let src_srgb=rgb;
    rgb=translucency(rgb,coverage);
    rgb=apply_skin_lightness(rgb,coverage,p.finishing.x);
    if (p.curve_rows.w & 4u)!=0u { rgb=skin_grey_l(src_srgb,rgb); }
    let linear=decode(rgb)+max(original.rgb-1.,vec3f(0.));
    textureStore(output,xy,vec4f(max(clean(linear),vec3f(0.)),original.a));
}

// ROI1: header (magic, owner count, extent), five words per owner, background, ROI bytes.
fn sparse_byte(at:vec2u,ch:u32)->f32 {
    let owner=ch/17u;
    let count=local_bytes[1u];
    if owner>=count {return 0.;}
    var index=16u+count*20u+at.y*local_bytes[2u]+at.x;
    if ch!=11u {
        let d=4u+owner*5u;
        let lo=vec2u(local_bytes[d],local_bytes[d+1u]);
        let hi=vec2u(local_bytes[d+2u],local_bytes[d+3u]);
        if any(at<lo) || any(at>=hi) {return 0.;}
        index=local_bytes[d+4u]+((at.y-lo.y)*(hi.x-lo.x)+at.x-lo.x)*17u+ch%17u;
    }
    return f32((local_bytes[index/4u]>>((index%4u)*8u))&255u);
}
