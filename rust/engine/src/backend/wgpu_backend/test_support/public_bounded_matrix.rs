//! Replay the unchanged reference-v2 input recipes; reference pixels are comparison-only.
use super::*;
use std::{fs,path::Path};
use serde_json::{json,Value};
const W:u32=64;const H:u32=32;
fn hash(b:&[u8])->String{digest(b).iter().map(|v|format!("{v:02x}")).collect()}
fn fbytes(v:&[f32])->Vec<u8>{v.iter().flat_map(|v|v.to_le_bytes()).collect()}
#[path="hdr_native_cases.rs"]mod native35;
#[path="hdr_product_matrix_cases.rs"]mod product;
fn source_at(path:&Path)->Result<DecodedImage>{
    let m:Value=serde_json::from_slice(&fs::read(path.join("source-metadata.json"))?)?;
    let wb=if m["asShotWb"].is_null(){None}else{Some(crate::AsShotWb {
        kelvin:m["asShotWb"]["kelvin"].as_f64().context("original WB kelvin")? as f32,
        tint:m["asShotWb"]["tint"].as_f64().context("original WB tint")? as f32,
    })};
    Ok(DecodedImage {width:m["extent"][0].as_u64().context("width")?as u32,height:m["extent"][1].as_u64().context("height")?as u32,
        pixels_f16:fs::read(path.join("source.f16"))?,encoding:serde_json::from_value(m["encoding"].clone())?,as_shot_wb:wb,
        exif:crate::ExifInfo {exposure_bias:m["exposureBias"].as_f64().context("source exposure")?as f32,..Default::default()},format:m["format"].as_str().unwrap().into(),optical:None})
}
fn setup(gpu:&WgpuBackend,name:&str)->Result<AdjustParams>{
    if let Some(name)=name.strip_prefix("native35-") {
        let mut c=native35::cases().into_iter().find(|c|c.name==name).context("original native35 recipe missing")?;
        if c.local.iter().any(|v|*v!=0.) {let mut b=[0u8;68];b[0]=255;gpu.set_local_mask_bank(1,1,68,&b)?;c.p.lt_mask=1.;
            [c.p.lt_exposure,c.p.lt_contrast,c.p.lt_brightness,c.p.lt_highlights,c.p.lt_shadows,c.p.lt_whites,c.p.lt_blacks,c.p.lt_texture,c.p.lt_clarity,c.p.lt_dehaze,c.p.lt_vibrance,c.p.lt_saturation]=c.local;}
        if c.curved {let points=(0..256).map(|i|{let x=i as f32/255.;(x,x.powf(0.85))}).collect::<Vec<_>>();for channel in 0..4 {gpu.set_curve_points(channel,&points)?;}}
        return Ok(c.p);
    }
    for kind in ["jpeg","raw-derived","transparency"] {for (mode,label) in product::NAMES.iter().enumerate(){if name==format!("product-{kind}-{label}"){return product::setup(gpu,mode);}}}
    anyhow::bail!("unknown original matrix row {name}")
}
fn native_metrics(actual:&[f32],reference:&[f32],peak:f32,gate:f64)->Result<Value>{
    ensure!(actual.len()==reference.len(),"Float reference layout");let(mut max,mut square,mut alpha)=(0u8,0u64,0usize);
    let mapped=|v:f32|{let x=(v/peak).clamp(0.,1.);let s=if x<=0.0031308{x*12.92}else{1.055*x.powf(1./2.4)-0.055};(s.clamp(0.,1.)*255.+0.5)as u8};
    for(i,(&a,&b))in actual.iter().zip(reference).enumerate(){ensure!(a.is_finite()&&b.is_finite(),"nonfinite comparison pixel");if i%4==3{alpha+=usize::from(a.to_bits()!=b.to_bits());}else{let d=mapped(a).abs_diff(mapped(b));max=max.max(d);square+=u64::from(d).pow(2);}}
    let psnr=if square==0{999.}else{10.*(255f64.powi(2)*(actual.len()/4*3)as f64/square as f64).log10()};
    Ok(json!({"max_lsb":max,"psnr_db":psnr,"gate_db":gate,"alpha_bits":alpha,"passed":max<=1&&psnr>=gate&&alpha==0}))
}
fn byte_metrics(actual:&[u8],reference:&[u8],gate:f64)->Result<Value>{
    ensure!(actual.len()==reference.len(),"byte reference layout");let(mut max,mut square,mut alpha)=(0u8,0u64,0usize);
    for(i,(&a,&b))in actual.iter().zip(reference).enumerate(){let d=a.abs_diff(b);if i%4==3{alpha+=usize::from(a!=b);}else{max=max.max(d);square+=u64::from(d).pow(2);}}
    let psnr=if square==0{999.}else{10.*(255f64.powi(2)*(actual.len()/4*3)as f64/square as f64).log10()};
    Ok(json!({"max_lsb":max,"psnr_db":psnr,"gate_db":gate,"alpha_bytes":alpha,"passed":max<=1&&psnr>=gate&&alpha==0}))
}
#[test]#[ignore="actual original 71 recipes / 36 real photography cases, two odd public grids"]
fn public_matrix_71_two_odd_grids()->Result<()> {
    let root=root()?;let reference=PathBuf::from(std::env::var_os("PM_NATIVE_HDR_FIXTURE_DIR")
        .context("set PM_NATIVE_HDR_FIXTURE_DIR to the frozen reference-v2 hdr71 fixture directory")?);
    ensure!(reference.is_dir(),"external Native HDR fixture directory is missing: {}",reference.display());
    let cases:Vec<Value>=serde_json::from_slice(&fs::read(reference.join("cases.json"))?)?;ensure!(cases.len()==71,"original 71-case manifest changed");
    let out=root.join("ml/qa/wgpu-phase3/bounded-export").join(format!("public-matrix71-{}-{}",std::process::id(),std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos()));fs::create_dir_all(&out)?;
    if let Some(meta)=std::env::var_os("PM_PUBLIC_QA_METADATA"){fs::write(PathBuf::from(meta).join("output-directory.txt"),out.to_string_lossy().as_bytes())?;}
    let gpu=WgpuBackend::new()?;let ledger=Ledger::new(1024<<20,1024<<20);let mut rows=vec![];
    for case in cases {
        let name=case["name"].as_str().context("matrix case name")?;let reference=reference.join(name);let source=source_at(&reference)?;
        gpu.load_source(&source)?;let p=setup(&gpu,name)?;let expected:AdjustParams=serde_json::from_slice(&fs::read(reference.join("params.json"))?)?;
        ensure!(serde_json::to_value(p)?==serde_json::to_value(expected)?,"original recipe changed: {name}");
        let has_float=reference.join("native.f32").is_file();let whole_hdr=has_float.then(||gpu.export_hdr_f32(&p)).transpose()?;let whole_sdr=gpu.export_rgba(&p)?;
        let before=gpu.revision_snapshot()?;let (mut snap,files)=snapshot(&gpu,&p,&source)?;
        if !crate::backend::wgpu_params::local_records(&p)?.is_empty(){snap.revisions.sidecars.local_tone=gpu.engine.revision_snapshot()?.unwrap().sidecars.ai_mask;}
        let current=FrozenCurrent {backend:before.clone().context("native witness")?,snapshot:snap.clone(),cancel:AtomicBool::new(false),publication:Mutex::new(()),files};
        let dir=out.join(name);fs::create_dir_all(&dir)?;let gate=case["metrics"]["gate_db"].as_f64().context("unchanged Native gate")?;
        for grid in [17,31] {for hdr in [true,false] {if hdr&&!has_float{continue;}
            let format=if hdr{BoundedFileFormat::OpenExr}else{BoundedFileFormat::Png};let target=dir.join(format!("grid{grid}.{}",if hdr{"exr"}else{"png"}));
            let attempt=(||->Result<Value>{
                let result=gpu.export_file_with_snapshot(BoundedExportRequest {params:&p,snapshot:&snap,current:&current,ledger:ledger.clone(),source_owner:None,
                    target:&target,spool_directory:&dir,format,tile_edge:grid,host_limit:1024<<20})?;
                ensure!(result.report.pixels_written==u64::from(whole_sdr.width)*u64::from(whole_sdr.height),"published pixel coverage");
                let (first,alpha,metric)=if hdr {
                    let width=whole_sdr.width as usize;let image=exr::prelude::read_first_rgba_layer_from_file(&target,|size,_|vec![[0f32;4];size.area()],move|data,pos,rgba:(f32,f32,f32,f32)|data[pos.y()*width+pos.x()]=[rgba.0,rgba.1,rgba.2,rgba.3])?;
                    let actual=image.layer_data.channel_data.pixels.into_iter().flatten().collect::<Vec<_>>();let whole=&whole_hdr.as_ref().unwrap().rgba;
                    let first=actual.iter().zip(whole).position(|(a,b)|a.to_bits()!=b.to_bits());let alpha=actual.iter().zip(whole).enumerate().filter(|(i,(a,b))|i%4==3&&a.to_bits()!=b.to_bits()).count();
                    let native=fs::read(reference.join("native.f32"))?.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect::<Vec<_>>();
                    (first,alpha,native_metrics(&actual,&native,p.hdr_max_ev.exp2(),gate)?)
                }else{let actual=image::open(&target)?.into_rgba8().into_raw();let first=actual.iter().zip(&whole_sdr.rgba).position(|(a,b)|a!=b);let alpha=actual.iter().zip(&whole_sdr.rgba).enumerate().filter(|(i,(a,b))|i%4==3&&a!=b).count();
                    let native=fs::read(reference.join(if has_float{"native-sdr.rgba8"}else{"native.rgba8"}))?;(first,alpha,byte_metrics(&actual,&native,gate)?)
                };
                drop(result);Ok(json!({"whole_exact":first.is_none(),"first":first,"alpha":alpha,"native":metric}))
            })();
            let mut row=match attempt {Ok(v)=>v,Err(e)=>json!({"whole_exact":false,"error":format!("{e:#}")})};row["name"]=json!(name);row["grid"]=json!(grid);row["hdr"]=json!(hdr);
            eprintln!("PUBLIC MATRIX {name} grid={grid} hdr={hdr}: {row}");rows.push(row);fs::write(out.join("cases.json"),serde_json::to_vec_pretty(&rows)?)?;
        }}
        ensure!(gpu.revision_snapshot()?==before,"public matrix job mutated accepted source/cache: {name}");
    }
    let passed=rows.len()==276&&rows.iter().all(|r|r["whole_exact"]==true&&r["native"]["passed"]==true);
    let u=ledger.usage.lock().unwrap();fs::write(out.join("report.json"),serde_json::to_vec_pretty(&json!({"passed":passed,"rows":rows.len(),"recipes":71,"real_photo_recipes":36,
        "same_gpu_whole_exact":true,"native_reference":reference,"native_pixels_are_comparison_only":true,"relaxed_scopes":false,"pool_peak":gpu.peak_gpu_bytes()?,"host_peak":u.2,"disk_peak":u.3}))?)?;
    ensure!(passed,"original product matrix failed; every row and first difference retained");Ok(())
}
