// Standalone S4 module. These lanes follow pm_render_contract::semantics.
const SEMANTICS_PER_SLOT = 17u;
const SPARSE_CHANNELS = 69u;
const FACE_SKIN = 3u;
const BODY_SKIN = 4u;
const NECK_SKIN = 13u;
const TEETH = 9u;
const USE_OWNER_LIGHTNESS = 32u;

struct Params {
    amounts: vec4f, finishing: vec4f, face_mask: vec4u, local_mask: vec4u,
    curve_rows: vec4u, light_palette: array<vec4f,74>, skin_palette: array<vec4f,74>,
    owner_lightness: array<vec4f,13>, // 50 semantic owners padded to vec4 alignment.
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
    if local && info.z==SPARSE_CHANNELS {return sparse_byte(at,channel);}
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
fn semantic_slot_count() -> u32 {
    if p.local_mask.w==0u {return 0u;}
    if p.local_mask.z==SPARSE_CHANNELS {return local_bytes[1u];}
    return p.local_mask.z/SEMANTICS_PER_SLOT;
}

// Keep the protected global skin coverage independent of ownership. Only
// the adaptive palette lightness changes, at the same S1 source position.
fn owner_lightness(uv: vec2f, fallback: f32) -> f32 {
    let count=semantic_slot_count();
    let extent=vec2f(p.local_mask.xy);
    let corner=vec2u(clamp(uv*extent-0.5,vec2f(0.),extent-1.));
    var best=0.;
    var runner_up=0.;
    var lightness=fallback;
    for (var i=0u; i<count; i++) {
        if p.local_mask.z==SPARSE_CHANNELS {
            // Skip an ROI only if all four bilinear taps lie outside.
            let d=4u+i*5u;
            let lo=vec2u(local_bytes[d],local_bytes[d+1u]);
            let hi=vec2u(local_bytes[d+2u],local_bytes[d+3u]);
            if any(corner+1u<lo) || any(corner>=hi) {continue;}
        }
        let base=i*SEMANTICS_PER_SLOT;
        let skin=max(mask(uv,base+FACE_SKIN,true),mask(uv,base+NECK_SKIN,true));
        let weight=max(skin,mask(uv,base+BODY_SKIN,true));
        if weight>best {
            runner_up=best;
            best=weight;
            lightness=p.owner_lightness[i/4u][i%4u];
        } else {
            runner_up=max(runner_up,weight);
        }
    }
    // Both sides of an ambiguous edge fade back to the original global L.
    // Under-sampled people participate in attribution with their fallback L.
    if best<=0.5 || runner_up>=0.5 || lightness==fallback {return fallback;}
    return mix(fallback,lightness,2.*min(best,1.-runner_up)-1.);
}

// Sub-texel rounding on a filtered UNORM cube can move the following
// nearest-sampled palette several bins. Keep both bilinear planes in f32.
fn lut_plane(table: texture_3d<f32>, lo: vec2i, hi: vec2i, z: i32, f: vec2f) -> vec3f {
    let a=mix(textureLoad(table,vec3i(lo,z),0).rgb,
              textureLoad(table,vec3i(hi.x,lo.y,z),0).rgb,f.x);
    let b=mix(textureLoad(table,vec3i(lo.x,hi.y,z),0).rgb,
              textureLoad(table,vec3i(hi,z),0).rgb,f.x);
    return mix(a,b,f.y);
}
fn apply_lut(rgb: vec3f, table: texture_3d<f32>, coverage: f32, amount: f32) -> vec3f {
    let alpha=coverage*amount;
    if alpha<=0.001 { return rgb; }
    let edge=f32(textureDimensions(table).x);
    let pos=rgb*(edge-1.);
    if (p.curve_rows.w & 16u)!=0u {
        let lo=vec3i(floor(pos));
        let hi=min(lo+1,vec3i(i32(edge)-1));
        let f=fract(pos);
        let a=lut_plane(table,lo.xy,hi.xy,lo.z,f.xy);
        let b=lut_plane(table,lo.xy,hi.xy,hi.z,f.xy);
        return mix(rgb,mix(a,b,f.z),alpha);
    }
    let uvw=(pos+0.5)/edge;
    let mapped=textureSampleLevel(table,lut_sampler,uvw,0.).rgb;
    return mix(rgb,mapped,alpha);
}
// The palette works on a nearest-filtered 4096-step grid. Transfer decode
// uses the left edge of each bin, while the other three curves span [0, 1].
fn palette_index(v: vec3f) -> vec3f {
    return min(floor(clamp(v,vec3f(0.),vec3f(1.))*4096.),vec3f(4095.));
}
fn scalar_curve(value: f32, channel: u32) -> f32 {
    let last=select(256.,255.,channel>=2u);
    var pos=clamp(value,0.,1.)*last;
    var offset=channel*257u;
    if channel>=2u {
        offset=514u+p.curve_rows[channel-2u]*256u;
    } else {
        // Reuse the project's measured inverse/forward contrast curves.
        pos=min(floor(pos*16.),4095.)*(256./4095.);
    }
    let lo=min(u32(floor(pos)),u32(last)-1u);
    let sampled=mix(curves[offset+lo],curves[offset+lo+1u],pos-f32(lo));
    return select(sampled,sampled*(1./255.),channel>=2u);
}
fn preserve(v: vec3f, channel: u32) -> vec3f {
    let hi=max(v.r,max(v.g,v.b)); let lo=min(v.r,min(v.g,v.b));
    let nh=scalar_curve(hi,channel); let nl=scalar_curve(lo,channel);
    if hi==lo {return vec3f(nh);}
    return clamp(vec3f(nl)+(v-lo)*((nh-nl)/(hi-lo)),vec3f(0.),vec3f(1.));
}
fn palette_sample(index: u32, is_preset: bool) -> vec3f {
    if is_preset {return p.skin_palette[index].xyz;}
    return p.light_palette[index].xyz;
}
fn hsl(v: vec3f, is_preset: bool, uv: vec2f) -> vec3f {
    let hi=max(v.r,max(v.g,v.b)); let lo=min(v.r,min(v.g,v.b)); let chroma=hi-lo;
    if chroma==0. {return v;}
    var hue=0.;
    if hi==v.r {hue=(v.g-v.b)/chroma;}
    else if hi==v.g {hue=2.+(v.b-v.r)/chroma;}
    else {hue=4.+(v.r-v.g)/chroma;}
    if hue<0. {hue+=6.;}
    let f=hue*12.; let j=u32(f);
    let a=palette_sample(j,is_preset);
    var shift=a+fract(f)*(palette_sample(j+1u,is_preset)-a);
    if !is_preset && (p.curve_rows.w & USE_OWNER_LIGHTNESS)!=0u {
        shift.z=owner_lightness(uv,shift.z);
    }
    let c2=chroma*(2.-chroma); let c4=c2*(2.-c2); let le=shift.z*c4*(2.-c4);
    let lo1=lo*(1.+le*(1.-lo)); let hi1=hi*(1.+le*(1.-hi));
    let lol=lo1*(1.+le*(1.-lo1)); let hil=hi1*(1.+le*(1.-hi1));
    let mid=0.5*(lol+hil);
    var outlo=lol+(lol-mid)*shift.y;
    var outhi=hil+(hil-mid)*shift.y;
    if shift.y>0. {
        let sat=(hil-lol)/hil;
        let th=min(hil*16.,1.);
        let den=1.-(1.-lol)*(shift.y*0.83333331)*((2.-th)*th)*(1.-sat);
        outlo=hil-sat/den*hil;
        outhi=hil;
    }
    let h6=shift.x-6.*floor(shift.x/6.);
    let ramp=clamp(vec3f(abs(h6-3.)-1.,2.-abs(h6-2.),2.-abs(h6-4.)),vec3f(0.),vec3f(1.));
    return clamp(vec3f(outlo)+(outhi-outlo)*ramp,vec3f(0.),vec3f(1.));
}
fn prophoto(rgb: vec3f, coverage: f32, is_preset: bool, uv: vec2f) -> vec3f {
    let sr=clamp(rgb,vec3f(0.),vec3f(1.));
    let lin=decode(palette_index(sr)/4096.);
    // D50-adapted sRGB/ProPhoto transforms generated in double precision.
    let pp=clamp(vec3f(
        dot(lin,vec3f(0.5293599963,0.3301033080,0.1406610608)),
        dot(lin,vec3f(0.0983882993,0.8734632134,0.0280981120)),
        dot(lin,vec3f(0.0168505274,0.1177112386,0.8656806946))),vec3f(0.),vec3f(1.));
    let tuned=hsl(preserve(pp,0u),is_preset,uv);
    let ek=preserve(tuned,1u);
    let outlin=vec3f(
        dot(ek,vec3f(2.0340301991,-0.7273520827,-0.3068933189)),
        dot(ek,vec3f(-0.2288437933,1.2317303419,-0.0027953559)),
        dot(ek,vec3f(-0.0084754070,-0.1533270180,1.1615141630)));
    let mapped=clamp(encode(palette_index(outlin)/4095.),vec3f(0.),vec3f(1.));
    return mix(sr,mapped,coverage);
}
fn translucency(rgb: vec3f, coverage: f32, uv: vec2f) -> vec3f {
    if p.finishing.y<=0.05 || coverage<=0.001 { return rgb; }
    let w=clamp(1.-(max(rgb.r,max(rgb.g,rgb.b))+min(rgb.r,min(rgb.g,rgb.b)))*0.5,0.,1.);
    let bright=vec3f(scalar_curve(rgb.r,2u),scalar_curve(rgb.g,2u),scalar_curve(rgb.b,2u));
    let contrast=vec3f(scalar_curve(bright.r,3u),scalar_curve(bright.g,3u),scalar_curve(bright.b,3u));
    // Preserve SkinRetuneBrightness's two separate source-based mixes.
    let inner=rgb*(1.-w)+contrast*w;
    let outer=rgb*(1.-coverage)+inner*coverage;
    return prophoto(outer,coverage,false,uv);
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
    let den=6.*span+0.001;
    var h=0.;
    if s_hi==src.r {
        h=(src.g-src.b)/den;
        if h<0. {h+=1.;}
    } else if s_hi==src.g {
        h=1./3.+(src.b-src.r)/den;
    } else {
        h=2./3.+(src.r-src.g)/den;
    }
    let l_src=0.5*(s_hi+s_lo);
    let sat=span/(1.-abs(2.*l_src-1.)+0.001);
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
    let has_palette=(p.curve_rows.w & 16u)!=0u && coverage>0.001;
    let enabled=has_palette || any(coverage*p.amounts>vec4f(0.001)) || coverage*abs(p.finishing.x)>0.001 ||
        (p.finishing.y>0.05 && coverage>0.001) || coverage*p.finishing.z>0.001;
    if !enabled {textureStore(output,xy,vec4f(max(clean(original.rgb),vec3f(0.)),original.a));return;}
    var rgb=clamp(encode(original.rgb),vec3f(0.),vec3f(1.));
    rgb=translucency(rgb,coverage,uv);
    let src_srgb=rgb;
    rgb=apply_lut(rgb,whiten,coverage,p.amounts.x);
    rgb=apply_lut(rgb,ruddy,coverage,p.amounts.y);
    rgb=apply_lut(rgb,temperature,coverage,p.amounts.z);
    rgb=apply_lut(rgb,tint,coverage,p.amounts.w);
    let pid=u32(p.finishing.w); var preset_mask=coverage;
    if p.finishing.z>0.001 && pid>=1u && pid<=4u {
        var teeth=0.;let count=semantic_slot_count();
        for(var i=0u;i<count;i++) {teeth=max(teeth,mask(uv,i*SEMANTICS_PER_SLOT+TEETH,true));}
        preset_mask=clamp(coverage*(1.-clamp(teeth*protection,0.,1.)),0.,1.);
    }
    rgb=apply_lut(rgb,preset,preset_mask,p.finishing.z);
    let grey=(p.curve_rows.w & 4u)!=0u;
    if grey {rgb=skin_grey_l(src_srgb,rgb);}
    // The second pass uses the original skin mask. Strength is already in
    // the palette, independent of the preceding LUT's alpha threshold.
    if has_palette {rgb=prophoto(rgb,coverage,true,uv);}
    rgb=apply_skin_lightness(rgb,coverage,p.finishing.x);
    if grey && (has_palette || abs(p.finishing.x)>0.001) {rgb=skin_grey_l(src_srgb,rgb);}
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
    rgb=translucency(rgb,coverage,uv);
    rgb=apply_skin_lightness(rgb,coverage,p.finishing.x);
    if (p.curve_rows.w & 4u)!=0u { rgb=skin_grey_l(src_srgb,rgb); }
    let linear=decode(rgb)+max(original.rgb-1.,vec3f(0.));
    textureStore(output,xy,vec4f(max(clean(linear),vec3f(0.)),original.a));
}

// ROI1: header (magic, owner count, extent), five words per owner, background, ROI bytes.
fn sparse_byte(at:vec2u,ch:u32)->f32 {
    let owner=ch/SEMANTICS_PER_SLOT;
    let count=local_bytes[1u];
    if owner>=count {return 0.;}
    var index=16u+count*20u+at.y*local_bytes[2u]+at.x;
    if ch!=11u {
        let d=4u+owner*5u;
        let lo=vec2u(local_bytes[d],local_bytes[d+1u]);
        let hi=vec2u(local_bytes[d+2u],local_bytes[d+3u]);
        if any(at<lo) || any(at>=hi) {return 0.;}
        index=local_bytes[d+4u]+((at.y-lo.y)*(hi.x-lo.x)+at.x-lo.x)*SEMANTICS_PER_SLOT+ch%SEMANTICS_PER_SLOT;
    }
    return f32((local_bytes[index/4u]>>((index%4u)*8u))&255u);
}
