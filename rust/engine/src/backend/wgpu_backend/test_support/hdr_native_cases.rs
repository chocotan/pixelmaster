use super::*;
#[derive(Clone)]
pub struct Case {
    pub name: String, pub raw: bool, pub p: AdjustParams, pub local: [f32;12],
    pub neutral: bool, pub sdr: bool, pub curved: bool,
}
pub fn cases() -> Vec<Case> {
    let base=Case { name: String::new(), raw:false, p:AdjustParams { hdr_enabled:true,
        hdr_max_ev:3., ..Default::default() }, local:[0.;12], neutral:false, sdr:false, curved:false };
    let mut cases=Vec::new();
    for raw in [false,true] {
        for ev in [0.,0.5,1.,3.,5.] {
            let mut c=base.clone();c.raw=raw;c.p.hdr_max_ev=ev;c.neutral=true;
            c.name=format!("{}-ev{ev}",if raw {"raw"} else {"raster"}); cases.push(c);
        }
    }
    for exposure in [-1.,0.5,1.,3.,5.] {
        let mut c=base.clone();c.name=format!("exposure-{exposure}");c.p.exposure=exposure;cases.push(c);
    }
    let mut add=|name:&str, raw:bool, p:AdjustParams, local:[f32;12], curved:bool| {
        let mut c=base.clone();c.name=name.into();c.raw=raw;c.p=p;c.local=local;c.curved=curved;cases.push(c);
    };
    let p=base.p;
    add("raw-kelvin-exposure",true,AdjustParams{kelvin:3200.,exposure:1.,..p},[0.;12],false);
    add("native-wb",false,AdjustParams{temperature:45.,tint:-20.,exposure:0.5,..p},[0.;12],false);
    add("wbc-highlights",false,AdjustParams{whites:65.,blacks:-25.,contrast:45.,..p},[0.;12],false);
    add("brightness-positive",false,AdjustParams{brightness:80.,..p},[0.;12],false);
    add("brightness-negative",true,AdjustParams{brightness:-80.,..p},[0.;12],false);
    add("highlights-shadows",false,AdjustParams{highlights:-70.,shadows:60.,..p},[0.;12],false);
    add("texture-clarity",true,AdjustParams{texture:35.,clarity:-30.,..p},[0.;12],false);
    add("sharpen-alpha",false,AdjustParams{sharpen:60.,sharpen_masking:25.,..p},[0.;12],false);
    add("local-exposure-wbc",false,p,[0.5,25.,15.,-25.,35.,20.,-15.,0.,0.,0.,0.,0.],false);
    add("local-structure",true,AdjustParams{clarity:25.,..p},[0.,0.,0.,0.,0.,0.,0.,20.,-15.,0.,15.,10.],false);
    add("rendition-hdr-ignored",false,AdjustParams{sdr_brightness:60.,sdr_contrast:40.,sdr_highlights:-50.,sdr_shadows:30.,sdr_whites:20.,sdr_clarity:25.,..p},[0.;12],false);
    add("curves",false,AdjustParams{apply_curve:1.,..p},[0.;12],true);
    let mut hsl=p;hsl.hsl[0]=[35.,25.,-15.];hsl.hsl[4]=[-20.,-25.,20.];
    add("hsl-saturated",false,hsl,[0.;12],false);
    add("vignette",true,AdjustParams{vignette:45.,vignette_mid:40.,vignette_style:2.,..p},[0.;12],false);
    add("film-grain-glow",false,AdjustParams{grain_amount:25.,fade:15.,soft_glow:20.,..p},[0.;12],false);
    add("raw-wbc-exposure-bright",true,AdjustParams{kelvin:4200.,exposure:1.,whites:-40.,contrast:30.,brightness:25.,..p},[0.;12],false);
    for raw in [false,true] {
        let mut c=base.clone();c.raw=raw;c.sdr=true;c.name=format!("sdr-rendition-{}",if raw {"raw"} else {"raster"});
        c.p.sdr_brightness=55.;c.p.sdr_contrast=25.;c.p.sdr_highlights=-35.;c.p.sdr_shadows=45.;c.p.sdr_whites=-20.;c.p.sdr_clarity=20.;cases.push(c);
    }
    for raw in [false,true] {
        let mut c=base.clone();c.raw=raw;c.sdr=true;c.neutral=true;
        c.name=format!("sdr-neutral-{}",if raw {"raw"} else {"raster"});cases.push(c);
    }
    cases
}
