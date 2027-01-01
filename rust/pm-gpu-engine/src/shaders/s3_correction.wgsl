// Process byte references in order through Hessian, spot and under-eye correction.
struct Params { size:vec4u, degrees:vec4f, blur:vec4u }
@group(0) @binding(0) var original:texture_2d<f32>;
@group(0) @binding(1) var face_mask:texture_2d<f32>;
@group(0) @binding(2) var source_fields:texture_2d<f32>;
@group(0) @binding(3) var inpaint_occupancy:texture_2d<u32>;
@group(0) @binding(4) var source_byte:texture_2d<u32>;
@group(0) @binding(5) var masks:texture_2d<u32>;
@group(0) @binding(6) var fine_image:texture_2d<u32>;
@group(0) @binding(7) var coarse_image:texture_2d<u32>;
@group(0) @binding(8) var hessian_image:texture_2d<u32>;
@group(0) @binding(9) var current:texture_2d<u32>;
@group(0) @binding(10) var pouch_reference:texture_2d<u32>;
@group(0) @binding(11) var byte_out:texture_storage_2d<rgba8uint,write>;
@group(0) @binding(12) var mask_out:texture_storage_2d<rgba8uint,write>;
@group(0) @binding(13) var linear16:texture_storage_2d<rgba16float,write>;
@group(0) @binding(14) var linear32:texture_storage_2d<rgba32float,write>;
@group(0) @binding(15) var<uniform> p:Params;
fn edge(xy:vec2i)->vec2i {return clamp(xy,vec2i(0),vec2i(p.size.xy)-1);}
fn encode(v:vec3f)->vec3f {let x=max(v,vec3f(0.));return select(1.055*pow(x,vec3f(1./2.4))-0.055,x*12.92,x<=vec3f(0.0031308));}
fn decode(v:vec3f)->vec3f {let value=select(pow((v+0.055)/1.055,vec3f(2.4)),v/12.92,v<=vec3f(0.04045));return select(value,vec3f(1.),v>=vec3f(1.));}
fn bytes(v:vec3f)->vec3u {return vec3u(round(clamp(v,vec3f(0.),vec3f(1.))*255.));}
// Round each multiply and add separately, including the final encoding and scale by 255.
fn s3_source_mul(a:f32,b:f32)->f32 {return fma(a,b,0.);}
fn s3_source_add(a:f32,b:f32)->f32 {return fma(1.,a,b);}
fn s3_source_encode255(value:f32)->f32 {
    let v=max(value,0.);let bits=bitcast<u32>(select(v,1.,v==0.));let mantissa=bits&0x007fffffu;
    let bias=127u-(mantissa>>22u);let exponent=i32(bits>>23u)-i32(bias);
    let r=s3_source_add(bitcast<f32>(mantissa|(bias<<23u)),-1.);let r2=s3_source_mul(r,r);
    var even=s3_source_add(s3_source_mul(0.05111976432738144643,r2),0.14971993724699017569);
    even=s3_source_add(s3_source_mul(even,r2),0.19980668101718729313);
    even=s3_source_add(s3_source_mul(even,r2),0.33333435275479328386);
    even=s3_source_add(s3_source_mul(even,r2),1.);
    var odd=s3_source_add(-0.16862004708254804686,-s3_source_mul(0.11793923497136414580,r2));
    odd=s3_source_add(s3_source_mul(odd,r2),-0.24991211576292837737);
    odd=s3_source_add(s3_source_mul(odd,r2),-0.50000106292873236491);
    odd=s3_source_mul(odd,r2);
    let logarithm=s3_source_add(s3_source_add(odd,s3_source_mul(f32(exponent),0.6931471805599453)),s3_source_mul(even,r));
    let full=s3_source_mul(logarithm,1.f/2.4f);let k=floor(s3_source_mul(logarithm,(1.f/2.4f)*1.4426950408889634));
    let x=s3_source_add(full,-s3_source_mul(k,0.6931471805599453));let x2=s3_source_mul(x,x);
    even=s3_source_add(s3_source_mul(0.00031965933071842413,x2),0.00848988645943932717);
    even=s3_source_add(s3_source_mul(even,x2),0.16667983794100929562);
    even=s3_source_add(s3_source_mul(even,x2),1.);
    odd=s3_source_add(s3_source_mul(0.00119156835564003744,x2),0.04160188091348320655);
    odd=s3_source_add(s3_source_mul(odd,x2),0.49999899033463041098);
    odd=s3_source_add(s3_source_mul(odd,x2),1.);
    let power=s3_source_mul(s3_source_add(odd,s3_source_mul(even,x)),bitcast<f32>(u32(i32(k)+127)<<23u));
    let encoded=s3_source_add(s3_source_mul(1.055,power),-0.055);
    return s3_source_mul(select(encoded,s3_source_mul(v,12.92),v<=0.0031308),255.);
}
fn s3_source_bytes(v:vec3f)->vec3u {
    let scaled=vec3f(s3_source_encode255(v.r),s3_source_encode255(v.g),s3_source_encode255(v.b));
    return vec3u(clamp(round(scaled),vec3f(0.),vec3f(255.)));
}
fn weighted(a:vec3f,b:vec3f,t:f32)->vec3f {return a*(1.-t)+b*t;}
// Original SSE4.1 rounds both interpolation products before adding them.
fn correction_weighted(a:vec3f,b:vec3f,t:f32)->vec3f {
    let left=fma(a,vec3f(1.-t),vec3f(0.));let right=fma(b,vec3f(t),vec3f(0.));
    return fma(vec3f(1.),left,right);
}
fn sample_mask(xy:vec2i)->vec4f {
    let dims=vec2i(textureDimensions(face_mask));let pos=textureLoad(source_fields,xy,0).rg*vec2f(dims)-0.5;
    let base=vec2i(floor(pos));let t=pos-floor(pos);
    let a=round(textureLoad(face_mask,clamp(base,vec2i(0),dims-1),0)*255.);
    let b=round(textureLoad(face_mask,clamp(base+vec2i(1,0),vec2i(0),dims-1),0)*255.);
    let c=round(textureLoad(face_mask,clamp(base+vec2i(0,1),vec2i(0),dims-1),0)*255.);
    let d=round(textureLoad(face_mask,clamp(base+vec2i(1),vec2i(0),dims-1),0)*255.);
    return clamp(mix(mix(a,b,t.x),mix(c,d,t.x),t.y)/255.,vec4f(0.),vec4f(1.));
}
fn prepare_pixel(xy:vec2i,patched:bool) {
    let source=textureLoad(original,xy,0);let m=sample_mask(xy);
    let face=m.r*(1.-m.g);let body=m.b*(1.-m.g);let pouch=m.a*m.r;
    textureStore(byte_out,xy,vec4u(s3_source_bytes(source.rgb),0u));
    textureStore(mask_out,xy,vec4u(round(vec4f(face,body,pouch,select(face,0.,patched))*255.)));
}
@compute @workgroup_size(8,8)
fn prepare(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);
    /*@occupancy-sample*/
    let dims=vec2i(textureDimensions(inpaint_occupancy));
    let coord=vec2i(floor(textureLoad(source_fields,xy,0).rg*vec2f(dims)));
    let covered=textureLoad(inpaint_occupancy,clamp(coord,vec2i(0),dims-1),0).r>0u;
    /*@end*/
    prepare_pixel(xy,covered);
}
@compute @workgroup_size(8,8)
fn triangular(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);let radius=i32(p.blur.x);let stride=i32(p.blur.y);
    let axis=select(vec2i(1,0),vec2i(0,1),p.blur.w!=0u);var sum=vec3u(0u);
    for(var k=-radius;k<=radius;k++) {sum+=u32(radius+1-abs(k))*textureLoad(source_byte,edge(xy+axis*k*stride),0).rgb;}
    textureStore(byte_out,xy,vec4u((sum+p.blur.z)/u32((radius+1)*(radius+1)),0u));
}
// Emitted from actual native_detail::make_hessian_params; see QA kernel hash.
const KERNEL=array<vec3f,49>(
vec3f(0.000621912186,0.0004767441424,0.0006219129427),
vec3f(0.001375938184,0.002508977661,0.003466753755),
vec3f(-9.408811457e-05,0.00433359528,0.01146216784),
vec3f(-0.002432980807,0.,0.01722007804),
vec3f(-9.408811457e-05,-0.00433359528,0.01146216784),
vec3f(0.001375938184,-0.002508977661,0.003466753755),
vec3f(0.000621912186,-0.0004767441424,0.0006219129427),
vec3f(0.003466753056,0.002508977661,0.001375938882),
vec3f(0.009419108741,0.01320408005,0.009419109672),
vec3f(-0.002185425255,0.02280655503,0.0320244059),
vec3f(-0.02064887807,0.,0.04830365255),
vec3f(-0.002185425255,-0.02280655503,0.0320244059),
vec3f(0.009419108741,-0.01320408005,0.009419109672),
vec3f(0.003466753056,-0.002508977661,0.001375938882),
vec3f(0.01146216691,0.00433359528,-9.408740152e-05),
vec3f(0.0320244059,0.02280655503,-0.002185424557),
vec3f(-0.008063120767,0.03939229622,-0.008063119836),
vec3f(-0.07184458524,0.,-0.012295953),
vec3f(-0.008063120767,-0.03939229622,-0.008063119836),
vec3f(0.0320244059,-0.02280655503,-0.002185424557),
vec3f(0.01146216691,-0.00433359528,-9.408740152e-05),
vec3f(0.01722007804,0.,-0.002432980109),
vec3f(0.04830365255,0.,-0.02064887807),
vec3f(-0.01229595393,0.,-0.07184458524),
vec3f(-0.1087132692,0.,-0.1087132692),
vec3f(-0.01229595393,0.,-0.07184458524),
vec3f(0.04830365255,0.,-0.02064887807),
vec3f(0.01722007804,0.,-0.002432980109),
vec3f(0.01146216691,-0.00433359528,-9.408740152e-05),
vec3f(0.0320244059,-0.02280655503,-0.002185424557),
vec3f(-0.008063120767,-0.03939229622,-0.008063119836),
vec3f(-0.07184458524,0.,-0.012295953),
vec3f(-0.008063120767,0.03939229622,-0.008063119836),
vec3f(0.0320244059,0.02280655503,-0.002185424557),
vec3f(0.01146216691,0.00433359528,-9.408740152e-05),
vec3f(0.003466753056,-0.002508977661,0.001375938882),
vec3f(0.009419108741,-0.01320408005,0.009419109672),
vec3f(-0.002185425255,-0.02280655503,0.0320244059),
vec3f(-0.02064887807,0.,0.04830365255),
vec3f(-0.002185425255,0.02280655503,0.0320244059),
vec3f(0.009419108741,0.01320408005,0.009419109672),
vec3f(0.003466753056,0.002508977661,0.001375938882),
vec3f(0.000621912186,-0.0004767441424,0.0006219129427),
vec3f(0.001375938184,-0.002508977661,0.003466753755),
vec3f(-9.408811457e-05,-0.00433359528,0.01146216784),
vec3f(-0.002432980807,0.,0.01722007804),
vec3f(-9.408811457e-05,0.00433359528,0.01146216784),
vec3f(0.001375938184,0.002508977661,0.003466753755),
vec3f(0.000621912186,0.0004767441424,0.0006219129427));
fn native_hessian_yy(g:array<f32,16>)->f32 {
    // Production LLVM folds 49 byte taps into 16 exact symmetry sums before its FMA reduction.
    let inv=1./1020.;
    let a=fma(vec4f(g[0],g[2],g[3],g[4]),vec4f(KERNEL[24].z,KERNEL[26].z,KERNEL[27].z,KERNEL[31].z)*inv,vec4f(0.));
    let b=fma(vec4f(g[5],g[6],g[7],g[8]),vec4f(KERNEL[32].z,KERNEL[33].z,KERNEL[34].z,KERNEL[38].z)*inv,vec4f(0.));
    let c=fma(vec4f(g[9],g[10],g[11],g[12]),vec4f(KERNEL[39].z,KERNEL[40].z,KERNEL[41].z,KERNEL[45].z)*inv,a)+b;
    let d=fma(vec4f(g[1],g[13],g[15],g[14]),vec4f(KERNEL[25].z,KERNEL[46].z,KERNEL[48].z,KERNEL[47].z)*inv,vec4f(0.));
    return ((c.x+c.z)+(c.y+c.w))+((d.x+d.z)+(d.y+d.w));
}
@compute @workgroup_size(8,8)
fn hessian(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2f(id.xy);let scale=clamp(f32(min(p.size.x,p.size.y))/1366.,1.,4.);
    var lo=1020.;var hi=0.;var h=vec3f(0.);var groups:array<f32,16>;
    for(var r=-3;r<=3;r++) {for(var c=-3;c<=3;c++) {
        let pos=vec2i(floor(xy+vec2f(f32(c),f32(r))*scale+0.5));let raw=vec3f(textureLoad(source_byte,edge(pos),0).rgb);let color=raw*(1./255.);
        let gray=((color.r+2.*color.g)+color.b)/4.;
        // Original SSE4.1 hoists normalization but rounds both products before subtraction.
        let raw_gray=(raw.r+2.*raw.g)+raw.b;groups[u32(abs(r)*4+abs(c))]+=raw_gray;
        if abs(r)<=1 && abs(c)<=1 {lo=min(lo,raw_gray);hi=max(hi,raw_gray);}
        h=h+gray*KERNEL[u32((r+3)*7+c+3)];
    }}
    let yy=native_hessian_yy(groups);h=(h*0.28)*255.;h.z=fma(yy,71.4,0.);let trace=h.x+h.z;
    let root=sqrt((trace*trace)/4.+h.y*h.y-h.x*h.z);
    let l1=trace/2.+root;let l2=trace/2.-root;let swap=abs(l1)>abs(l2);
    let small=select(l1,l2,swap);let big=select(l2,l1,swap);
    let beta=small/big;let strength=sqrt(small*small+big*big);
    let vessel=exp(-(beta*beta)*2.)*(1.-exp(-(strength*strength)/2.));
    let red=fma(yy,71.4,select(0.,vessel,l1*l2>1.));
    let range=s3_source_add(s3_source_mul(hi,1./1020.),-min(s3_source_mul(lo,1./1020.),1.));
    textureStore(byte_out,vec2i(id.xy),vec4u(bytes(vec3f(red,range,0.)),0u));
}
@compute @workgroup_size(8,8)
fn blemish(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);let orig=textureLoad(source_byte,xy,0).rgb;
    let m=f32(textureLoad(masks,xy,0).a)*(1./255.);
    if p.degrees.x<=0. || m<=0. {textureStore(byte_out,xy,vec4u(orig,0u));return;}
    let src=vec3f(orig)*(1./255.);let fine=vec3f(textureLoad(fine_image,xy,0).rgb)*(1./255.);
    let hess=vec2f(textureLoad(hessian_image,xy,0).rg)*(1./255.);
    let mm=min(hess.y,0.35)/0.35;let adjust=exp(-mm*mm*mm*mm);let vo=hess.x*1.35;
    var weight=adjust*exp(-(1.-vo)*(1.-vo)/(0.5+1.5*0.65));weight=(weight*m)*m;
    let detail=clamp(src-fine,vec3f(-2./255.),vec3f(2./255.));
    let retouched=correction_weighted(src,correction_weighted(src,fine,weight)-detail,p.degrees.x);
    let after=vec3f(bytes(select(src,retouched,m>0.001)))*(1./255.);
    let coarse=vec3f(textureLoad(coarse_image,xy,0).rgb)*(1./255.);
    let factor=clamp((m*m)*p.degrees.x,0.,1.);
    let up=max(coarse-after,vec3f(0.));let down=max(after-coarse,vec3f(0.));
    let dist=sqrt((up.r*up.r+up.g*up.g)+up.b*up.b)*3.2;
    let inv=sqrt((down.r*down.r+down.g*down.g)+down.b*down.b)*3.2;
    let dark=min(after+clamp(coarse-after,vec3f(0.),vec3f(0.28)),vec3f(1.));
    let white=coarse+(after-coarse)*0.35;
    let cleaned=select(select(after,correction_weighted(after,white,factor),inv>0.045),correction_weighted(after,dark,factor),dist>0.045);
    textureStore(byte_out,xy,vec4u(bytes(cleaned),0u));
}
@compute @workgroup_size(8,8)
fn pouch_box(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);let scale=clamp(f32(min(p.size.x,p.size.y))/1366.,1.,4.);
    let step=clamp(i32(round(2.*scale)),2,8);var sum=vec3f(0.);
    for(var y=-1;y<=1;y++) {for(var x=-1;x<=1;x++) {sum=sum+vec3f(textureLoad(coarse_image,edge(xy+vec2i(x,y)*step),0).rgb)*(1./255.);}}
    textureStore(byte_out,xy,vec4u(bytes(sum/9.),0u));
}
@compute @workgroup_size(8,8)
fn pouch(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);let orig=textureLoad(current,xy,0).rgb;let m=textureLoad(masks,xy,0);
    if p.degrees.y<=0. || m.b==0u {textureStore(byte_out,xy,vec4u(orig,0u));return;}
    let src=vec3f(orig)*(1./255.);let base=vec3f(textureLoad(fine_image,xy,0).rgb)*(1./255.);
    let new_base=vec3f(textureLoad(pouch_reference,xy,0).rgb)*(1./255.);
    var alpha=max(p.degrees.y*0.92*f32(m.b)*(1./255.),0.);alpha=alpha*f32(m.r)*(1./255.);
    let high=src-base;let diff=clamp((new_base-base)*0.88+new_base*0.03,vec3f(0.),vec3f(0.24));
    let threshold=weighted(new_base*0.95,new_base,0.65);let maximum=max(threshold,src-high);
    let reference=clamp(src+diff-high,vec3f(0.),maximum)+high;
    let result=src+clamp(weighted(src,reference,alpha)-src,vec3f(-0.04),vec3f(0.22));
    textureStore(byte_out,xy,vec4u(bytes(select(src,result,alpha>0.)),0u));
}
fn finish_value(xy:vec2i)->vec4f {
    let orig=textureLoad(original,xy,0);let m=sample_mask(xy);
    let covered=m.r*(1.-m.g)>0. || m.b*(1.-m.g)>0. || (p.degrees.y>0. && m.a*m.r>0.);
    let result=decode(vec3f(textureLoad(current,xy,0).rgb)*(1./255.))+max(orig.rgb-1.,vec3f(0.));
    return vec4f(select(orig.rgb,result,covered),orig.a);
}
@compute @workgroup_size(8,8)
fn finish16(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}textureStore(linear16,vec2i(id.xy),finish_value(vec2i(id.xy)));
}
@compute @workgroup_size(8,8)
fn finish32(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=p.size.xy) {return;}textureStore(linear32,vec2i(id.xy),finish_value(vec2i(id.xy)));
}
