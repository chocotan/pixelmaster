//! Process-level product cutover smoke for U7.
//!
//! Requires a feature-built Halide worker. Prefer:
//! `PM_HALIDE_WORKER=src-tauri/target/release/pm-halide-worker`
//! or the adjacent debug worker used by feature-on crates.

use pm_engine::{
    AdjustParams, DecodedImage, ExifInfo, ProductHalideEngine, SourceEncoding,
    PRODUCT_EXPORT_TILE_EDGE,
};
use pm_render_contract::{MAX_PREVIEW_PIXELS, MAX_SOURCE_PIXELS};
use pm_render_contract::{AiTransaction, AiTransform, RemoveOperation, TensorModel};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(1);

fn test_temp_root() -> PathBuf {
    let root = std::env::var_os("PM_BUILD_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    std::fs::create_dir_all(&root).expect("create product-smoke temp root");
    root
}

fn worker_path() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("PM_HALIDE_WORKER") {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Some(path);
        }
    }
    ProductHalideEngine::resolve_worker_path().ok()
}

fn synthetic_source(width: u32, height: u32) -> DecodedImage {
    let mut pixels = Vec::with_capacity((width * height * 8) as usize);
    for y in 0..height {
        for x in 0..width {
            let t = (x + y) as f32 / (width + height) as f32;
            let r = half::f16::from_f32(0.10 + 0.50 * t).to_bits().to_le_bytes();
            let g = half::f16::from_f32(0.20 + 0.30 * t).to_bits().to_le_bytes();
            let b = half::f16::from_f32(0.30 + 0.20 * t).to_bits().to_le_bytes();
            let a = half::f16::from_f32(1.0).to_bits().to_le_bytes();
            pixels.extend_from_slice(&r);
            pixels.extend_from_slice(&g);
            pixels.extend_from_slice(&b);
            pixels.extend_from_slice(&a);
        }
    }
    DecodedImage {
        width,
        height,
        pixels_f16: pixels,
        encoding: SourceEncoding::LinearSrgb,
        as_shot_wb: None,
        format: "test".into(),
        exif: ExifInfo::default(),
    }
}

#[test]
fn hdr_retains_highlight_headroom_and_sdr_rendition_matches_export() {
    let worker=worker_path().expect("HDR production smoke requires a worker");
    let engine=ProductHalideEngine::spawn(worker).unwrap();
    let (width,height)=(96u32,64u32);
    let mut source=synthetic_source(width,height);
    for y in 0..height {for x in 0..width {
        let value=if x<32 {0.18} else if x<64 {2.0} else {8.0};
        for (c,value) in [value,value*0.8,value*0.6,1.0].into_iter().enumerate() {
            let i=((y*width+x)*8) as usize+c*2;
            source.pixels_f16[i..i+2].copy_from_slice(&half::f16::from_f32(value).to_bits().to_le_bytes());
        }
    }}
    engine.load_source(&source).unwrap();
    let default=AdjustParams::default();
    let original=engine.render_rgba(width,height,&default).unwrap().rgba;
    let params=AdjustParams {hdr_enabled:true,hdr_max_ev:3.0,..default};
    assert_eq!(original,engine.render_rgba(width,height,&params).unwrap().rgba,
        "neutral SDR rendition retains the previous SDR preview exactly");
    let hdr=engine.export_hdr_rgba(&params).unwrap();
    assert!(hdr.rgba.chunks_exact(4).any(|p|p[0]>1.5),"HDR must retain actual values above SDR white");
    assert!(hdr.rgba.chunks_exact(4).flat_map(|p|&p[..3]).all(|v|v.is_finite() && (0.0..=8.0).contains(v)));
    let lower=engine.export_hdr_rgba(&AdjustParams {hdr_max_ev:1.0,..params}).unwrap();
    assert!(lower.rgba.chunks_exact(4).flat_map(|p|&p[..3]).all(|v|*v<=2.0));
    assert_ne!(hdr.rgba,lower.rgba,"headroom controls actual float pixels");
    let zero=engine.export_hdr_rgba(&AdjustParams {hdr_max_ev:0.0,..params}).unwrap();
    for (pixel,encoded) in zero.rgba.chunks_exact(4).zip(original.chunks_exact(4)) {
        for c in 0..3 {
            let value=if pixel[c]<=0.0031308 {pixel[c]*12.92} else {1.055*pixel[c].powf(1.0/2.4)-0.055};
            assert!(((value*255.0).round() as u8).abs_diff(encoded[c])<=1,"zero HDR headroom preserves the existing SDR tone/color rendition");
        }
    }
    let rendition=AdjustParams {sdr_brightness:70.0,sdr_contrast:30.0,..params};
    let sdr=engine.render_rgba(width,height,&rendition).unwrap().rgba;
    assert_ne!(sdr,original,"SDR rendition offsets affect preview pixels");
    assert_eq!(sdr,engine.export_rgba(&rendition).unwrap().rgba);
    assert_eq!(hdr.rgba,engine.export_hdr_rgba(&rendition).unwrap().rgba,
        "SDR rendition offsets never leak into the HDR export");
    assert_eq!(original,engine.render_rgba(width,height,&AdjustParams {hdr_enabled:false,..rendition}).unwrap().rgba,
        "stored rendition offsets are bypassed when HDR editing is off");
    let path=std::env::temp_dir().join(format!("pm-product-hdr-{}.exr",std::process::id()));
    hdr.write_exr(&path).unwrap();
    let encoded=exr::prelude::read_first_rgba_layer_from_file(&path,
        |resolution,_|vec![[0.0f32;4];resolution.area()],
        move |pixels,position,(r,g,b,a):(f32,f32,f32,f32)|pixels[position.y()*width as usize+position.x()]=[r,g,b,a]).unwrap();
    assert_eq!(encoded.layer_data.channel_data.pixels.into_iter().flatten().collect::<Vec<_>>(),hdr.rgba,
        "EXR stores production HDR pixels losslessly");
    std::fs::remove_file(path).unwrap();
    let cropped=AdjustParams {crop:pm_engine::crop::CropSettings {rect:pm_engine::crop::CropRect {x:0.5,y:0.0,width:0.5,height:1.0},quarter_turns:1,..Default::default()},..params};
    let cropped_hdr=engine.export_hdr_rgba(&cropped).unwrap();
    assert_eq!((cropped_hdr.width,cropped_hdr.height),(64,48));
    assert!(cropped_hdr.rgba.chunks_exact(4).any(|p|p[0]>1.0));
    assert!(engine.export_hdr_rgba(&default).is_err(),"HDR disabled export must fail explicitly");
}

#[test]
fn custom_mask_geometry_drives_local_pixels_composition_and_export() {
    use pm_render_contract::{CustomMaskComponent as Component,CustomMaskDocument as Document,
        CustomMaskGeometry as Geometry,CustomMaskOperation as Operation};
    let worker=worker_path().expect("custom mask smoke requires a production worker");
    let engine=ProductHalideEngine::spawn(&worker).unwrap();
    engine.load_source(&synthetic_source(96,64)).unwrap();
    let params=AdjustParams::default();
    let before=engine.render_rgba(96,64,&params).unwrap().rgba;
    let mut document=Document::default();
    document.slots[0].components.push(Component {operation:Operation::Add,geometry:Geometry::Radial {
        center:[0.5,0.5],radii:[0.3,0.3],feather:0.0,density:1.0}});
    let overlay=engine.set_custom_mask_document(document.clone(),Some(0)).unwrap().unwrap();
    let descriptor=overlay.descriptor();assert_eq!((descriptor.width,descriptor.height),(96,64));
    let center=((32*96+48)*4) as usize;
    assert_eq!(&overlay.as_slice()[center..center+4],&[255,0,0,255]);
    assert_eq!(overlay.as_slice()[3],0,"outside mask overlay is transparent");
    let crop=pm_engine::crop::CropSettings {rect:pm_engine::crop::CropRect {x:0.5,y:0.0,width:0.5,height:1.0},..Default::default()};
    let cropped=engine.set_custom_mask_document_for_crop(document.clone(),Some(0),Some(crop)).unwrap().unwrap();
    let d=cropped.descriptor();
    let pixel=|u:f32,v:f32| {
        let x=(u*d.width as f32) as u32;let y=(v*d.height as f32) as u32;
        cropped.as_slice()[((y*d.width+x)*4+3) as usize]
    };
    assert!(pixel(0.02,0.5)>240,"cropped overlay left edge maps to source mask center");
    assert_eq!(pixel(0.95,0.5),0,"crop mapping must not stretch full-source mask across cropped output");
    let mut local=params;local.lt_adjustment_bank[102*12]=1.0;
    let rendered=engine.render_rgba(96,64,&local).unwrap().rgba;
    assert!(rendered[center]>before[center]+10,"custom radial must drive actual local exposure");
    assert_eq!(&rendered[..4],&before[..4],"outside local mask source stays unchanged");
    assert_eq!(rendered,engine.export_rgba(&local).unwrap().rgba);
    document.slots[0].amount=0.5;
    engine.set_custom_mask_document(document.clone(),None).unwrap();
    let half=engine.render_rgba(96,64,&local).unwrap().rgba;
    assert!(half[center]>before[center] && half[center]<rendered[center],"Amount blends local coverage");
    document.slots[0].amount=1.0;
    document.slots[0].components.push(Component {operation:Operation::Subtract,geometry:Geometry::Brush {
        points:vec![[0.5,0.5]],radius:0.1,feather:0.0,density:1.0}});
    engine.set_custom_mask_document(document.clone(),None).unwrap();
    assert_eq!(engine.render_rgba(96,64,&local).unwrap().rgba[center],before[center],"subtraction restores pixels");
    document.slots[0].components.pop();
    document.slots[0].components.push(Component {operation:Operation::Intersect,geometry:Geometry::Linear {
        start:[0.0,0.5],end:[1.0,0.5],feather:0.0,density:1.0}});
    engine.set_custom_mask_document(document.clone(),None).unwrap();
    let intersection=engine.render_rgba(96,64,&local).unwrap().rgba;
    let left=((32*96+35)*4) as usize;
    assert_eq!(intersection[left],before[left]);assert!(intersection[center]>before[center]);
    document.slots[0].visible=false;engine.set_custom_mask_document(document,None).unwrap();
    assert_eq!(before,engine.render_rgba(96,64,&local).unwrap().rgba,"visibility disables local pixels");
    engine.set_custom_mask_document(Document::default(),None).unwrap();
    assert_eq!(before,engine.export_rgba(&local).unwrap().rgba,"clearing mask bank clears prior geometry");
}

#[test]
fn noise_detail_controls_have_distinct_effects_and_match_export() {
    let worker=worker_path().expect("noise detail pixel smoke requires production worker");
    let engine=ProductHalideEngine::spawn(&worker).unwrap();
    let (width,height)=(96u32,64u32);
    let mut source=synthetic_source(width,height);
    for y in 0..height {
        for x in 0..width {
            let center=if x<48 {0.18} else {0.55};
            let noise=((x*17+y*29)%13) as f32/12.0*0.08-0.04;
            let chroma=((x*31+y*11)%7) as f32/6.0*0.1-0.05;
            for (c,value) in [center+noise+chroma,center+noise,center+noise-chroma,1.0].into_iter().enumerate() {
                let i=((y*width+x)*8) as usize+c*2;
                source.pixels_f16[i..i+2].copy_from_slice(&half::f16::from_f32(value).to_bits().to_le_bytes());
            }
        }
    }
    engine.load_source(&source).unwrap();
    let neutral=AdjustParams::default();
    let original=engine.render_rgba(width,height,&neutral).unwrap().rgba;
    let unused=AdjustParams { noise_reduction_detail:0.0,noise_reduction_contrast:100.0,
        color_noise_detail:0.0,color_noise_smoothness:100.0,sharpen_masking:100.0,..neutral };
    assert_eq!(original,engine.render_rgba(width,height,&unused).unwrap().rgba,
        "noise subcontrols do not affect pixels while NR and sharpening amounts are zero");
    let base=AdjustParams { noise_reduction:85.0,color_noise:85.0,sharpen:80.0,..neutral };
    for (low,high) in [
        (AdjustParams { noise_reduction_detail:0.0,..base },AdjustParams { noise_reduction_detail:100.0,..base }),
        (AdjustParams { noise_reduction_contrast:0.0,..base },AdjustParams { noise_reduction_contrast:100.0,..base }),
        (AdjustParams { color_noise_detail:0.0,..base },AdjustParams { color_noise_detail:100.0,..base }),
        (AdjustParams { color_noise_smoothness:0.0,..base },AdjustParams { color_noise_smoothness:100.0,..base }),
        (AdjustParams { sharpen_masking:0.0,..base },AdjustParams { sharpen_masking:100.0,..base }),
    ] {
        let a=engine.render_rgba(width,height,&low).unwrap().rgba;
        let b=engine.render_rgba(width,height,&high).unwrap().rgba;
        assert_ne!(a,b,"every exposed NR detail/masking slider must affect production pixels");
        assert_eq!(a,engine.export_rgba(&low).unwrap().rgba);
        assert_eq!(b,engine.export_rgba(&high).unwrap().rgba);
    }
    let color=AdjustParams { color_noise:100.0,color_noise_detail:0.0,color_noise_smoothness:100.0,..neutral };
    let filtered=engine.render_rgba(width,height,&color).unwrap().rgba;
    let chroma_energy=|bytes:&[u8]| bytes.chunks_exact(4).map(|p| f64::from(p[0].abs_diff(p[2]))).sum::<f64>();
    assert!(chroma_energy(&filtered)<chroma_energy(&original)*0.7,"color NR must reduce red/blue noise in actual pixels");
}

#[test]
#[ignore = "requires PM_PREVIOUS_HALIDE_WORKER for pixel comparison against the previous graph"]
fn new_edit_defaults_preserve_previous_worker_pixels() {
    let worker=worker_path().expect("new production worker required");
    let previous=std::env::var_os("PM_PREVIOUS_HALIDE_WORKER").expect("PM_PREVIOUS_HALIDE_WORKER required");
    let current=ProductHalideEngine::spawn(&worker).unwrap();
    let old=ProductHalideEngine::spawn(PathBuf::from(previous)).unwrap();
    let source=synthetic_source(96,64);
    current.load_source(&source).unwrap();
    old.load_source(&source).unwrap();
    for params in [AdjustParams::default(),AdjustParams { noise_reduction:75.0,color_noise:60.0,sharpen:80.0,
        texture:15.0,clarity:10.0,exposure:0.6,..Default::default() }] {
        assert_eq!(old.render_rgba(96,64,&params).unwrap().rgba,current.render_rgba(96,64,&params).unwrap().rgba,
            "neutral new subcontrols must preserve the prior production pixels byte-for-byte");
    }
}

#[test]
fn parametric_curve_regions_split_points_and_point_curves_match_export() {
    let worker=worker_path().expect("parameter curve smoke requires a production worker");
    let engine=ProductHalideEngine::spawn(&worker).unwrap();
    let mut source=synthetic_source(256,32);
    for x in 0..256u32 {
        let encoded=x as f32/255.0;
        // The parameter curve follows tone mapping: scene value 1 is below
        // display white. A clipped scene highlight exercises its white endpoint.
        let linear=if x==255 {16.0} else if encoded<=0.04045 {encoded/12.92} else {((encoded+0.055)/1.055).powf(2.4)};
        for y in 0..32u32 {
            for (c,value) in [linear,linear,linear,1.0].into_iter().enumerate() {
                let i=((y*256+x)*8) as usize+c*2;
                source.pixels_f16[i..i+2].copy_from_slice(&half::f16::from_f32(value).to_bits().to_le_bytes());
            }
        }
    }
    engine.load_source(&source).unwrap();
    let before=engine.render_rgba(256,32,&Default::default()).unwrap().rgba;
    let neutral_splits=AdjustParams { parametric_splits:[15.0,40.0,85.0],..Default::default() };
    assert_eq!(before,engine.render_rgba(256,32,&neutral_splits).unwrap().rgba,"neutral parametric controls preserve old output exactly regardless of split positions");
    for region in 0..4 {
        let mut params=AdjustParams::default();
        params.parametric_regions[region]=80.0;
        let after=engine.render_rgba(256,32,&params).unwrap().rgba;
        assert_eq!(after,engine.export_rgba(&params).unwrap().rgba);
        assert!(after.chunks_exact(4).zip(before.chunks_exact(4)).any(|(a,b)|a[0]>b[0]+8),"each region must brighten actual pixels");
        for pixels in after[..256*4].chunks_exact(4).collect::<Vec<_>>().windows(2) {
            assert!(pixels[1][0]>=pixels[0][0],"region curve must remain monotone");
        }
        assert_eq!(&after[..4],&before[..4],"black endpoint stays fixed");
        assert!(after[255*4]>=before[255*4],"positive region amount cannot darken the tone-mapped highlight");
        params.apply_curve=0.0;
        assert_eq!(before,engine.render_rgba(256,32,&params).unwrap().rgba,"compare curve bypass includes parameter regions");
    }
    let first=AdjustParams { parametric_regions:[0.0,60.0,0.0,0.0],..Default::default() };
    let shifted=AdjustParams { parametric_splits:[15.0,35.0,85.0],..first };
    assert_ne!(engine.render_rgba(256,32,&first).unwrap().rgba,engine.render_rgba(256,32,&shifted).unwrap().rgba,
        "split points must alter the selected region's response");
    engine.set_curve_points(0,&[(0.0,0.0),(0.5,0.6),(1.0,1.0)]).unwrap();
    engine.set_curve_points(1,&[(0.0,0.0),(0.5,0.4),(1.0,1.0)]).unwrap();
    assert_eq!(engine.render_rgba(256,32,&shifted).unwrap().rgba,engine.export_rgba(&shifted).unwrap().rgba,
        "parameter/master/RGB point curves share preview/export composition");
    let invalid=AdjustParams { parametric_splits:[50.0,25.0,75.0],..Default::default() };
    assert!(engine.render_rgba(256,32,&invalid).is_err(),"invalid split order must be rejected");
}

#[test]
fn remove_diagnostics_detect_dust_respect_threshold_and_leave_exports_intact() {
    let worker=worker_path().expect("Remove diagnostic smoke requires a production worker");
    let engine=ProductHalideEngine::spawn(&worker).unwrap();
    let (width,height)=(128u32,96u32);
    let mut source=synthetic_source(width,height);
    for y in 0..height {
        for x in 0..width {
            let distance=(x as f32-64.0).powi(2)+(y as f32-48.0).powi(2);
            let encoded=0.65-0.15*(-distance/(2.0*0.8*0.8)).exp();
            let linear=((encoded+0.055)/1.055).powf(2.4);
            for (c,value) in [linear,linear,linear,1.0].into_iter().enumerate() {
                let i=((y*width+x)*8) as usize+c*2;
                source.pixels_f16[i..i+2].copy_from_slice(&half::f16::from_f32(value).to_bits().to_le_bytes());
            }
        }
    }
    engine.load_source(&source).unwrap();
    let params=AdjustParams::default();
    let before=engine.export_rgba(&params).unwrap().rgba;
    let revision=engine.repair_state().unwrap();
    let dust=engine.remove_diagnostics(width,height,80,None).unwrap();
    let center=((48*width+64)*4) as usize;
    assert_eq!(dust[center],255,"AOT must detect synthetic dark dust");
    assert!(dust[center+1]>0,"dust strength must be nonzero");
    assert_eq!(&dust[..4],&[0,0,0,255],"uniform background must be rejected");
    let mut display=vec![160u8;(width*height*4) as usize];
    for pixel in display.chunks_exact_mut(4) { pixel[3]=255; }
    for y in 47..50 { for x in 63..66 { let i=((y*width+x)*4) as usize; display[i..i+3].fill(130); } }
    let strict=engine.remove_diagnostics(width,height,0,Some(&display)).unwrap();
    let sensitive=engine.remove_diagnostics(width,height,100,Some(&display)).unwrap();
    assert_eq!(strict[center],0,"low sensitivity excludes a faint spot");
    assert_eq!(sensitive[center],255,"high sensitivity reveals the same spot");
    assert_eq!(&sensitive[..4],&[0,0,0,255],"visualization background stays black");
    assert_eq!(revision,engine.repair_state().unwrap(),"diagnostics cannot publish repairs");
    assert_eq!(before,engine.export_rgba(&params).unwrap().rgba,"diagnostics cannot alter export pixels");
    assert!(engine.remove_diagnostics(1025,96,80,None).is_err());
    assert!(engine.remove_diagnostics(width,height,101,None).is_err());
    assert!(engine.remove_diagnostics(width,height,80,Some(&[0;4])).is_err());
}

#[test]
fn eye_repairs_change_pupils_and_preserve_outside_pixels() {
    let Some(worker) = worker_path() else {
        eprintln!("skipping eye repair pixel smoke: worker binary not found");
        return;
    };
    let engine = ProductHalideEngine::spawn(&worker).expect("spawn eye repair worker");
    for mode in [3, 4] {
        let mut source = synthetic_source(64, 48);
        for y in 0..48i32 {
            for x in 0..64i32 {
                let pupil = (x-32).pow(2)+(y-24).pow(2) <= 25;
                let rgb = if pupil {
                    if mode == 3 { [0.8, 0.025, 0.02] } else { [0.7, 0.9, 0.7] }
                } else { [0.2, 0.2, 0.2] };
                for (c, value) in rgb.into_iter().chain([1.0]).enumerate() {
                    let i = ((y*64+x)*8) as usize+c*2;
                    source.pixels_f16[i..i+2].copy_from_slice(&half::f16::from_f32(value).to_bits().to_le_bytes());
                }
            }
        }
        engine.load_source(&source).unwrap();
        let params = AdjustParams::default();
        let before = engine.render_rgba(64, 48, &params).unwrap();
        let (source_id, source_revision, inpaint_revision) = engine.repair_state().unwrap();
        let op = RemoveOperation {
            source_id, source_revision, inpaint_revision,
            rect: [16, 8, 32, 32], points: vec![[32.5, 24.5]], mode,
            radius: 10.0, feather: 0.0, opacity: 1.0, offset: [0.0, 0.0],
            eye: Some(pm_render_contract::EyeRepair {
                radius_y: 8.0, pupil_size: 0.5, darken: 0.75, catchlight: None,
            }),
        };
        engine.apply_remove_operation(&op).expect("publish eye AOT repair");
        let after = engine.render_rgba(64, 48, &params).unwrap();
        assert_eq!(after.rgba, engine.export_rgba(&params).unwrap().rgba,
            "eye repair preview/export must match");
        let center = ((24*64+32)*4) as usize;
        assert!(after.rgba[center]+40 < before.rgba[center],
            "mode {mode} must visibly darken the synthetic pupil");
        for y in 0..48 {
            for x in 0..64 {
                if !(16..48).contains(&x) || !(8..40).contains(&y) {
                    let i = ((y*64+x)*4) as usize;
                    assert_eq!(&before.rgba[i..i+4], &after.rgba[i..i+4], "outside eye ROI changed");
                }
            }
        }
        if mode == 4 {
            engine.load_source(&source).unwrap();
            let (source_id, source_revision, inpaint_revision) = engine.repair_state().unwrap();
            let mut lit = op.clone();
            lit.source_id = source_id;
            lit.source_revision = source_revision;
            lit.inpaint_revision = inpaint_revision;
            lit.eye.as_mut().unwrap().catchlight = Some([0.0, 0.0]);
            engine.apply_remove_operation(&lit).expect("publish pet catchlight");
            let highlight = engine.render_rgba(64, 48, &params).unwrap();
            assert!(highlight.rgba[center] > after.rgba[center]+80, "catchlight control must change pixels");
        }
    }
}

#[test]
fn product_halide_loads_sidecars_and_renders_adjusted_preview() {
    let Some(worker) = worker_path() else {
        eprintln!("skipping product halide smoke: worker binary not found");
        return;
    };

    let engine = ProductHalideEngine::spawn(&worker).expect("spawn product halide engine");
    let source = synthetic_source(64, 48);
    engine
        .load_source(&source)
        .expect("product source load must succeed");
    assert_eq!(engine.source_size(), Some((64, 48)));

    engine
        .set_curve_points(0, &[(0.0, 0.0), (0.5, 0.45), (1.0, 1.0)])
        .expect("curve sidecar");
    engine
        .set_face_mask_rgba(64, 48, &vec![255, 0, 0, 0].repeat((64 * 48) as usize))
        .expect("face mask sidecar");
    engine
        .set_local_mask(64, 48, &vec![255u8; (64 * 48) as usize])
        .expect("local mask sidecar");
    // One face with a mild horizontal shift on the first few anchors.
    let mut face = [[0.0f32; 4]; 64];
    for i in 0..8 {
        let x = i as f32 / 64.0;
        face[i] = [x, 0.5, x + 0.01, 0.5];
    }
    engine
        .set_geometry_anchors(&[face])
        .expect("geometry sidecar");

    let mut params = AdjustParams::default();
    params.exposure = 0.35;
    params.contrast = 20.0;
    params.skin_smooth = 40.0;
    params.grain_amount = 15.0;
    params.vignette = -25.0;

    let frame = engine
        .render_rgba(64, 48, &params)
        .expect("product adjusted preview must succeed");
    assert_eq!(frame.width, 64);
    assert_eq!(frame.height, 48);
    assert_eq!(frame.rgba.len(), 64 * 48 * 4);
    assert!(
        frame.rgba.iter().any(|byte| *byte != 0),
        "product preview must produce non-zero pixels"
    );

    // Full-source export path should also succeed and preserve extent.
    let export = engine
        .export_rgba(&params)
        .expect("product export-sized render must succeed");
    assert_eq!(export.rgba.len(), frame.rgba.len());
    assert_eq!(export.width, 64);
    assert_eq!(export.height, 48);

    // Product-owned ROI readback no longer requires the legacy wgpu engine.
    let roi = engine
        .read_source_roi_rgb8(8, 6, 4, 3)
        .expect("product ROI readback must succeed");
    assert_eq!(roi.dimensions(), (4, 3));
    assert!(roi
        .pixels()
        .any(|pixel| pixel[0] > 0 || pixel[1] > 0 || pixel[2] > 0));
    assert!(engine.mip_count() >= 1);
    engine
        .set_curve(pm_engine::CurvePreset::SCurve)
        .expect("product curve preset");
    let points = engine.get_curve_points(0);
    assert!(points.len() >= 2);
}

#[test]
fn lama_repair_is_visible_at_default_blemish_and_matches_export() {
    let Some(worker) = worker_path() else {
        eprintln!("skipping LaMa repair pixel smoke: worker binary not found");
        return;
    };
    let engine = ProductHalideEngine::spawn(&worker).expect("spawn product Halide engine");
    engine.load_source(&synthetic_source(64, 48)).expect("load LaMa smoke source");
    let before = engine.render_rgba(64, 48, &AdjustParams::default()).expect("baseline preview");
    let (source_id, source_revision, inpaint_revision) = engine.repair_state().expect("repair identity");
    let (source_analysis_revision, tensor_revision, ai_revision) = engine.next_ai_revisions().expect("AI revisions");
    let rect = [20, 16, 12, 10];
    let transaction = AiTransaction {
        model: TensorModel::Lama,
        request_id: 1,
        source_id,
        source_revision,
        source_analysis_revision,
        tensor_revision,
        ai_revision,
        auxiliary_revision: ai_revision,
        transform: AiTransform {
            identity: ai_revision,
            output_width: rect[2],
            output_height: rect[3],
            source_from_output: [1.0, 0.0, rect[0] as f32, 0.0, 1.0, rect[1] as f32],
        },
    };
    let mut patch = vec![0u8; (rect[2] * rect[3] * 4) as usize];
    for pixel in patch.chunks_exact_mut(4) {
        pixel.copy_from_slice(&[245, 24, 32, 255]);
    }
    engine.append_ai_inpaint_patch(&transaction, inpaint_revision, rect, &patch)
        .expect("publish user-requested LaMa patch");

    let preview = engine.render_rgba(64, 48, &AdjustParams::default()).expect("default repaired preview");
    let export = engine.export_rgba(&AdjustParams::default()).expect("default repaired export");
    assert_eq!(preview.rgba, export.rgba, "default preview and export must render identical repaired pixels");
    let changed = (rect[1]..rect[1] + rect[3]).flat_map(|y| (rect[0]..rect[0] + rect[2]).map(move |x| (x, y)))
        .filter(|(x, y)| {
            let i = ((*y * 64 + *x) * 4) as usize;
            before.rgba[i..i + 3] != preview.rgba[i..i + 3]
        }).count();
    assert_eq!(changed, (rect[2] * rect[3]) as usize,
        "the repair must be visible when portrait blemish strength is zero");

    let (source_id, source_revision, ai_revision) = engine.repair_state().expect("AI repair identity");
    let manual_rect = [42, 30, 8, 8];
    let manual_revision = engine.apply_remove_operation(&RemoveOperation {
        source_id,
        source_revision,
        inpaint_revision: ai_revision,
        rect: manual_rect,
        points: vec![[46.0, 34.0]],
        mode: 1,
        radius: 2.0,
        feather: 0.0,
        opacity: 1.0,
        offset: [0.0, 0.0],
        eye: None,
    }).expect("accumulate a manual Heal patch after LaMa");
    assert!(manual_revision > ai_revision, "mixed repair accumulation advances revision");
    let mixed_preview = engine.render_rgba(64, 48, &AdjustParams::default()).expect("mixed preview");
    let mixed_export = engine.export_rgba(&AdjustParams::default()).expect("mixed export");
    assert_eq!(mixed_preview.rgba, mixed_export.rgba,
        "mixed AI and manual repairs must match in preview and export");
    let ai_pixel = ((20 * 64 + 25) * 4) as usize;
    assert_eq!(&mixed_preview.rgba[ai_pixel..ai_pixel + 4], &preview.rgba[ai_pixel..ai_pixel + 4],
        "adding a disjoint manual patch must preserve the accepted AI patch");

    let stale = transaction;
    engine.load_source(&synthetic_source(64, 48)).expect("switch active source");
    assert!(engine.append_ai_inpaint_patch(&stale, engine.repair_state().unwrap().2, rect, &patch).is_err(),
        "a result inferred for the previous source must not publish");
}

#[test]
fn product_restart_uses_the_sealed_worker_after_path_replacement() {
    let Some(worker) = worker_path() else {
        eprintln!("skipping sealed product worker smoke: worker binary not found");
        return;
    };
    let root = test_temp_root().join(format!(
        "pixelmaster-product-worker-pin-{}-{}",
        std::process::id(),
        TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir(&root).unwrap();
    let candidate = root.join("pm-halide-worker");
    std::fs::copy(&worker, &candidate).unwrap();
    std::fs::set_permissions(
        &candidate,
        std::fs::metadata(&worker).unwrap().permissions(),
    )
    .unwrap();

    let engine = ProductHalideEngine::spawn(&candidate).expect("spawn sealed product worker");
    let source = synthetic_source(16, 12);
    engine
        .load_source(&source)
        .expect("load pinned-worker source");
    let first_pid = engine.worker_pid().expect("pinned worker PID");

    let replacement = root.join("replacement");
    std::fs::write(&replacement, b"not the attested worker\n").unwrap();
    std::fs::rename(&replacement, &candidate).unwrap();
    unsafe {
        libc::kill(first_pid as libc::pid_t, libc::SIGKILL);
    }

    let frame = engine
        .render_rgba(16, 12, &AdjustParams::default())
        .expect("sealed worker restart must ignore the replaced pathname");
    assert_eq!(frame.rgba.len(), 16 * 12 * 4);
    assert_ne!(engine.worker_pid().unwrap(), first_pid);
    drop(engine);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn product_halide_handles_cpu_vector_tail_widths() {
    let Some(worker) = worker_path() else {
        eprintln!("skipping product halide tail smoke: worker binary not found");
        return;
    };
    for width in [2, 7, 63, 65] {
        let engine = ProductHalideEngine::spawn(&worker).expect("spawn product halide engine");
        let source = synthetic_source(width, 5);
        engine.load_source(&source).expect("tail source load");
        let mut params = AdjustParams::default();
        params.exposure = 0.15;
        params.contrast = 12.0;
        let preview = engine
            .render_rgba(width, 5, &params)
            .expect("tail preview render");
        let export = engine.export_rgba(&params).expect("tail export render");
        assert_eq!(preview.rgba.len(), (width * 5 * 4) as usize);
        assert_eq!(export.rgba.len(), preview.rgba.len());
        assert!(preview.rgba.iter().any(|byte| *byte != 0));
        assert!(export.rgba.iter().any(|byte| *byte != 0));
    }
}

#[test]
fn product_halide_tiled_export_matches_whole_and_plans_100mp() {
    let Some(worker) = worker_path() else {
        eprintln!("skipping product halide tiled export smoke: worker binary not found");
        return;
    };

    let engine = ProductHalideEngine::spawn(&worker).expect("spawn product halide engine");
    // Use a canvas that requires a multi-tile grid under a forced small edge.
    let source = synthetic_source(96, 64);
    engine
        .load_source(&source)
        .expect("product source load must succeed");

    let mut params = AdjustParams::default();
    params.exposure = 0.20;
    params.contrast = 15.0;
    params.grain_amount = 25.0;
    params.grain_size = 1.5;
    params.vignette = -40.0;
    params.vignette_mid = 40.0;

    let whole = engine
        .export_rgba_with_tile_edge(&params, 96)
        .expect("single-tile full-source export must succeed");
    assert_eq!((whole.width, whole.height), (96, 64));
    assert_eq!(whole.rgba.len(), 96 * 64 * 4);

    let tiled = engine
        .export_rgba_with_tile_edge(&params, 32)
        .expect("multi-tile full-source export must succeed");
    assert_eq!((tiled.width, tiled.height), (96, 64));
    assert_eq!(
        tiled.rgba, whole.rgba,
        "multi-tile product export must be byte-identical to a single full-canvas tile"
    );
    assert!(
        tiled.rgba.iter().any(|byte| *byte != 0),
        "tiled export must produce non-zero pixels"
    );

    // Public plan path on a compact multi-tile canvas.
    let plan = engine.export_tile_plan(32).expect("export tile plan");
    assert_eq!(plan.canvas_width, 96);
    assert_eq!(plan.canvas_height, 64);
    assert_eq!(plan.tile_width, 32);
    assert_eq!(plan.tile_height, 32);
    assert_eq!((plan.tiles_x, plan.tiles_y, plan.tile_count), (3, 2, 6));
    assert!(plan.max_tile_pixels <= MAX_PREVIEW_PIXELS);
    assert!(plan.max_tile_rgba_bytes <= MAX_PREVIEW_PIXELS * 4);

    // Static 100MP grid proof without allocating 100MP host pixels:
    // 10000x10000 = 100_000_000 and is the source upper bound.
    let mp100_w = 10_000u32;
    let mp100_h = 10_000u32;
    assert_eq!(u64::from(mp100_w) * u64::from(mp100_h), MAX_SOURCE_PIXELS);
    let edge = PRODUCT_EXPORT_TILE_EDGE;
    let tiles_x = mp100_w.div_ceil(edge);
    let tiles_y = mp100_h.div_ceil(edge);
    assert_eq!((tiles_x, tiles_y), (3, 3));
    assert!(u64::from(edge) * u64::from(edge) <= MAX_PREVIEW_PIXELS);
    // Peak retained product tile mapping is one tile (default 4096^2 RGBA8 = 64 MiB),
    // not a full-frame 100MP intermediate on the worker path.
    let peak_tile_rgba = u64::from(edge) * u64::from(edge) * 4;
    let full_canvas_rgba = MAX_SOURCE_PIXELS * 4;
    assert_eq!(peak_tile_rgba, 64 * 1024 * 1024);
    assert!(peak_tile_rgba < full_canvas_rgba);
    // Nine tiles cover the 100MP canvas, but only one tile mapping is live at a time.
    assert_eq!(tiles_x * tiles_y, 9);
    assert!(peak_tile_rgba * u64::from(tiles_x * tiles_y) > full_canvas_rgba);
}
