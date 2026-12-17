use pm_gpu_engine::passes::warp_build::GeometryAnchors;

pub struct Case { pub name: String, pub anchors: GeometryAnchors, pub source: [u32;2], pub grid: [u32;2] }
fn mls(sign: f32) -> [[f32;4];64] {
    let mut face=[[0.;4];64];
    for (i,row) in face[..12].iter_mut().enumerate() {
        let t=i as f32*std::f32::consts::TAU/12.;
        let x=0.5+0.21*t.cos();let y=0.5+0.27*t.sin();
        *row=[x,y,x+sign*0.012*(i as f32/3.).sin(),y-sign*0.017];
    }
    face
}
fn analytical(scale: f32,push: f32,mask: f32,rotation: f32) -> [[f32;4];64] {
    let mut face=[[0.;4];64];
    face[0]=[-10.,3.,rotation.cos(),rotation.sin()];
    face[1]=[0.40,0.40,0.10,0.06];face[2]=[0.52,0.51,0.07,0.09];face[3]=[0.50,0.65,0.13,0.05];
    face[4]=[1.,0.42,0.44,mask];face[5]=[0.26,0.22,scale,0.];
    face[6]=[2.,0.54,0.55,mask];face[7]=[0.38,0.45,push,-push*0.35];
    face[8]=[1.,0.55,0.66,mask];face[9]=[0.18,0.15,-scale*0.4,0.];
    face
}
pub fn cases() -> Vec<Case> {
    let mut out=Vec::new();
    let mut add=|name: &str, rows: Vec<[f32;4]>| {
        let i=out.len();
        out.push(Case { name:name.into(),anchors:GeometryAnchors::from_rows(&rows).unwrap(),source:match i%3 {0=>[511,383],1=>[4031,3023],_=>[67,53]},grid:match i%3 {0=>[41,31],1=>[33,25],_=>[29,23]} });
    };
    add("empty",vec![]);add("singleton",vec![[0.5,0.5,0.52,0.48]]);
    add("two-points",mls(1.)[..2].to_vec());
    add("mls-identity",mls(0.).to_vec());add("mls-positive",mls(1.).to_vec());add("mls-negative",mls(-1.).to_vec());
    add("mls-capped",mls(20.).to_vec());
    let mut edge=mls(1.);for row in &mut edge[..12] { row[0]-=0.45;row[2]-=0.45; }
    add("mls-offscreen",edge.to_vec());
    let mut bad=mls(1.);bad[3]=[f32::NAN,f32::INFINITY,0.7,0.5];bad[4][2]=100000.;
    add("mls-nonfinite",bad.to_vec());
    add("mls-partial",mls(1.)[..7].to_vec());
    for (name,s,p) in [("scale-positive",0.22,0.),("scale-negative",-0.24,0.),("push-positive",0.,0.1),("push-negative",0.,-0.1),("analytic-capped",0.9,0.8),("analytic-neutral",0.,0.)] {
        add(name,analytical(s,p,0.,0.).to_vec());
    }
    for mask in [1.,2.,3.,4.,7.,8.,9.,15.] { add(&format!("protection-{mask}"),analytical(0.19,0.12,mask,0.41).to_vec()); }
    add("rotation",analytical(0.19,-0.09,15.,-1.21).to_vec());
    let mut b=analytical(0.2,0.1,15.,0.);b[0][2]=0.;b[0][3]=0.;add("zero-direction",b.to_vec());
    let mut b=analytical(0.2,0.1,0.,0.);b[0][0]=-5.;add("sentinel-mode-a",b.to_vec());
    let mut b=analytical(0.2,0.1,0.,0.);b[0][0]=-5.0001;add("sentinel-mode-b",b.to_vec());
    add("analytic-truncated",analytical(0.2,0.1,0.,0.)[..7].to_vec());
    let mut a=mls(1.).to_vec();a.extend(mls(-1.));add("overlapping-mls",a);
    let mut b=analytical(0.2,0.1,7.,0.).to_vec();b.extend(analytical(-0.2,-0.1,15.,0.7));add("sequential-analytic",b);
    let mut mix=mls(1.).to_vec();mix.extend(analytical(0.2,0.1,7.,0.));mix.extend(mls(-0.4));mix.extend(analytical(-0.15,0.04,15.,1.));add("four-mixed-faces",mix);
    let mut eight=Vec::new();for i in 0..8 {eight.extend(analytical(0.05,0.01,7.,i as f32*0.4));}add("eight-analytic-faces",eight);
    out
}
