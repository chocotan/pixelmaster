use pm_gpu_engine::{passes::s1_geometry::window::*, uniforms::geometry::GeometryParams};
#[derive(Clone)]
pub struct Case { pub name:String, pub domain:GeometryWindowDomain, pub flow:u32, pub mask:bool, pub half:bool }
pub fn cases()->Vec<Case> {
    let base=GeometryWindowDomain{geometry:GeometryParams{full_size:[195,149],canvas_size:[113,91],tile_origin:[19,17],..Default::default()},
        render_origin:[19,17],render_extent:[31,29],mip:WholeSourceMip{extent:[195,149],level:0}};
    let mut cases=vec![];
    let mut add=|name:&str, domain:GeometryWindowDomain,flow,mask|cases.push(Case{name:name.into(),domain,flow,mask,half:false});
    add("neutral-roi",base,0,false);
    let mut d=base;d.geometry.tile_origin=[0,0];d.render_origin=[-7,-5];d.render_extent=[43,37];add("signed-halo",d,0,false);
    let mut d=base;d.mip=WholeSourceMip{extent:[98,75],level:1};add("odd-mip1",d,0,false);
    let mut d=base;d.mip=WholeSourceMip{extent:[49,38],level:2};add("odd-mip2",d,0,false);
    let mut d=base;d.geometry.crop_affine=Some([85.,0.,32.,0.,67.,27.]);add("heavy-crop",d,0,false);
    let mut d=base;d.geometry.crop_affine=Some([0.,195.,0.,-149.,0.,149.]);add("rotation90",d,0,false);
    let mut d=base;d.geometry.crop_affine=Some([-195.,0.,195.,0.,149.,0.]);add("flip-x",d,0,false);
    let mut d=base;d.geometry.crop_affine=Some([171.,39.,-7.,-33.,153.,16.]);add("rotate-crop-pan",d,0,false);
    for strength in [-100.,100.] {let mut d=base;d.geometry.distortion=strength;add(&format!("distortion-{strength}"),d,0,false);}
    for strength in [-100.,100.] {let mut d=base;d.geometry.keystone_vertical=strength;d.geometry.keystone_horizontal=-strength;add(&format!("keystone-{strength}"),d,0,false);}
    for strength in [-100.,100.] {let mut d=base;d.geometry.long_legs=strength;add(&format!("cubic-stretch-{strength}"),d,0,false);}
    add("zero-grid-catmull",base,1,false);
    add("grid-interior-peak",base,2,false);
    for (name,pb,cd,ca,rb,mask) in [
        ("dispersion",0.,100.,0.,0.,false),("aberration-negative",0.,0.,-100.,0.,false),
        ("radial",0.,0.,0.,100.,false),("bokeh-fallback",100.,0.,0.,0.,false),
        ("bokeh-person-mask",100.,0.,0.,0.,true),("parallel-radial-bokeh",100.,0.,0.,100.,true),
        ("all-fx",93.,83.,-79.,97.,true),("all-fx-mip",93.,83.,-79.,97.,true),
        ("threshold-effects",0.1,0.004,0.01,0.1,true),("all-fx-warp",93.,83.,-79.,97.,true)] {
        let mut d=base;d.geometry.portrait_blur=pb;d.geometry.color_dispersion=cd;d.geometry.chromatic_aberration=ca;d.geometry.radial_blur=rb;
        let flow=if name=="all-fx-warp"{2}else{0};
        if name.starts_with("all-fx") {d.geometry.distortion=-57.;d.geometry.keystone_vertical=32.;d.geometry.keystone_horizontal=-71.;d.geometry.long_legs=85.;}
        if name=="all-fx-mip" {d.mip=WholeSourceMip{extent:[98,75],level:1};}
        add(name,d,flow,mask);
    }
    let mut d=base;d.geometry.full_size=[1,1];d.mip=WholeSourceMip{extent:[1,1],level:0};add("singleton",d,0,false);
    let mut d=base;d.geometry.tile_origin=[97,77];d.render_origin=[97,77];d.render_extent=[16,14];add("last-roi-edge",d,2,true);
    let mut extra=cases.iter().filter(|c|["neutral-roi","odd-mip1","zero-grid-catmull","all-fx-warp"].contains(&c.name.as_str())).cloned().collect::<Vec<_>>();
    for c in &mut extra{c.name.push_str("-f16-source");c.half=true;}cases.extend(extra);
    assert!(cases.len()>=24);cases
}
pub fn source(case:&Case)->Vec<f32> {
    let [w,h]=case.domain.mip.extent;
    (0..w*h).flat_map(|i|{
        let x=(i%w) as f32/w.max(2) as f32;let y=(i/w) as f32/h.max(2) as f32;
        [0.025+0.72*x,0.02+0.68*y,0.04+0.31*x+0.19*y,if i%13==0{0.}else{0.15+0.7*x}]
    }).map(|v|if case.half{half::f16::from_f32(v).to_f32()}else{v}).collect()
}
pub fn flow(case:&Case)->([u32;2],Vec<f32>) {
    if case.flow==0{return([1,1],vec![0.;2]);}
    let size=[7,7];
    (size,(0..49).flat_map(|i|{
        // Corners are all zero. The central lobe reaches outside their source rectangle.
        if case.flow==2 && i%7==2 && i/7==2 {[91.,-43.]}else{[0.,0.]}
    }).collect())
}
pub fn mask(case:&Case)->([u32;2],Vec<u8>) {
    if !case.mask{return([1,1],vec![0;4]);}
    ([5,3],(0..15).flat_map(|i|[match i%4{0=>0,1=>255,2=>128,_=>64},if i%3==0{255}else{0},0,255]).collect())
}
