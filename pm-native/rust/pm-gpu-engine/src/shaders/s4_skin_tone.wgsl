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
@group(0) @binding(11) var lightness: texture_3d<f32>;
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
    if channel>=info.z { return 0.; }
    let at=vec2u(clamp(xy,vec2i(0),vec2i(info.xy)-1));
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
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let size=textureDimensions(output); if any(id.xy>=size) {return;}
    let xy=vec2i(id.xy); let original=textureLoad(source,xy,0);
    let uv=textureLoad(geometry,xy,0).xy;
    let protection=mask(uv,1u,false);
    let coverage=max(mask(uv,0u,false)*(1.-protection),mask(uv,2u,false));
    let tr_amount=p.finishing.y*0.01;
    let enabled=any(coverage*p.amounts>vec4f(0.001)) || coverage*p.finishing.x>0.001 ||
        coverage*tr_amount>0.001 || coverage*p.finishing.z>0.001;
    if !enabled {textureStore(output,xy,vec4f(max(clean(original.rgb),vec3f(0.)),original.a));return;}
    var rgb=clamp(encode(original.rgb),vec3f(0.),vec3f(1.));
    rgb=apply_lut(rgb,whiten,coverage,p.amounts.x);
    rgb=apply_lut(rgb,ruddy,coverage,p.amounts.y);
    rgb=apply_lut(rgb,temperature,coverage,p.amounts.z);
    rgb=apply_lut(rgb,tint,coverage,p.amounts.w);
    rgb=apply_lut(rgb,lightness,coverage,p.finishing.x);
    rgb=translucency(rgb,coverage);
    let pid=u32(p.finishing.w); var preset_mask=coverage;
    if pid>=1u && pid<=4u {
        let teeth=max(max(mask(uv,9u,true),mask(uv,26u,true)),max(mask(uv,43u,true),mask(uv,60u,true)));
        preset_mask=clamp(coverage*(1.-clamp(teeth*protection,0.,1.)),0.,1.);
    }
    if p.finishing.z>0.001 {
        rgb=apply_lut(rgb,preset,preset_mask,p.finishing.z);
        if preset_mask>0.001 {rgb=prophoto(rgb,preset_mask,true);}
    }
    let linear=decode(rgb)+max(original.rgb-1.,vec3f(0.));
    textureStore(output,xy,vec4f(max(clean(linear),vec3f(0.)),original.a));
}

// This entry point has no texture/sampler LUT bindings in its pipeline layout.
@compute @workgroup_size(8,8)
fn curves_only(@builtin(global_invocation_id) id: vec3u) {
    let size=textureDimensions(output); if any(id.xy>=size) {return;}
    let xy=vec2i(id.xy); let original=textureLoad(source,xy,0);
    let uv=textureLoad(geometry,xy,0).xy;
    let coverage=max(mask(uv,0u,false)*(1.-mask(uv,1u,false)),mask(uv,2u,false));
    if coverage*(p.finishing.y*0.01)<=0.001 {
        textureStore(output,xy,vec4f(max(clean(original.rgb),vec3f(0.)),original.a));return;
    }
    let rgb=translucency(clamp(encode(original.rgb),vec3f(0.),vec3f(1.)),coverage);
    let linear=decode(rgb)+max(original.rgb-1.,vec3f(0.));
    textureStore(output,xy,vec4f(max(clean(linear),vec3f(0.)),original.a));
}
