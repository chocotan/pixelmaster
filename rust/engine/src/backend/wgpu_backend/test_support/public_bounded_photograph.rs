use super::*;
use pm_render_contract::{ElementType,RenderExtent,SourceEncoding};
#[path="bounded_output_verify.rs"] mod output_verify;
use std::io::Read;
fn hash_file(path:&Path)->Result<[u8;32]> {let mut file=std::fs::File::open(path)?;let mut h=Sha256::new();let mut b=[0;65536];loop {let n=file.read(&mut b)?;if n==0{break;}h.update(&b[..n]);}Ok(h.finalize().into())}
fn parameters()->Result<AdjustParams> {
    let text=std::fs::read_to_string(root()?.join("ml/qa/wgpu-phase2/portrait/composition/oracle-v2/cases.tsv"))?;
    let row=text.lines().find(|s|s.starts_with("raw-photo-moist-positive-clarity\t")).context("actual complete S3 photo recipe")?;
    let v=row.split_whitespace().skip(6).map(str::parse::<f32>).collect::<std::result::Result<Vec<_>,_>>()?;ensure!(v.len()==24,"S3 recipe width");
    Ok(AdjustParams {face_hl_smooth:v[0],face_hl_high:v[1],face_hl_low:v[2],retouch_body_hlsmooth:v[4],body_hl_high:v[5],body_hl_low:v[6],
        skin_smooth:v[8],keep_texture:v[9],neutral_gray_stereoscopic:v[10],skin_glow:v[11],blemish:v[12],dark_circle:v[13],deoil:v[14],skin_texture:v[15],
        face_skin_uniform:v[16],body_skin_uniform:v[17],skin_clarity:v[18],face_moisturize:v[20],body_moisturize:v[21],
        hdr_enabled:true,hdr_max_ev:3.,skin_whiten:23.,skin_ruddy:11.,skin_temperature:7.,skin_tint:-5.,face_bright:13.,skin_translucency:19.,skin_tone_preset:2.,skin_tone_preset_amount:21.,
        teeth_white:35.,teeth_desaturation:31.,teeth_brightness:23.,eye_bright:37.,eye_bright_white:29.,eye_bright_highlight:31.,eye_bright_pupil:27.,eye_red:33.,
        silkworm:19.,stereo_highlight:21.,stereo_shadow:17.,brow_enhance:13.,eye_makeup_enhance:23.,eye_makeup_sat:11.,eye_makeup_luma:9.,eye_makeup_stereo:17.,
        lip_enhance:21.,lip_sat:15.,lip_luma:11.,lip_stereo:19.,exposure:0.25,contrast:17.,highlights:9.,shadows:31.,texture:13.,clarity:11.,dehaze:7.,
        noise_reduction:17.,color_noise:19.,grain_amount:17.,vignette:-17.,soft_glow:9.,portrait_blur:3.,distortion:3.,long_legs:9.,color_dispersion:1.,chromatic_aberration:2.,radial_blur:1.,
        lt_mask:1.,lt_semantic:3.,lt_exposure:0.1,lt_contrast:7.,lt_brightness:3.,lt_highlights:11.,lt_shadows:5.,lt_whites:3.,lt_blacks:-2.,lt_texture:9.,lt_clarity:7.,lt_dehaze:8.,lt_vibrance:3.,lt_saturation:4.,
        ..Default::default()})
}
fn run(edge:Option<u32>,grid:u32)->Result<()> {
    let root=root()?;std::env::set_var("PM_PORTRAIT_STREAM_ROOT",&root);
    let extent=edge.map(|e|RenderExtent {width:e,height:e}).unwrap_or(RenderExtent {width:83,height:113});
    let input=if let Some(edge)=edge{root.join(format!("ml/qa/wgpu-phase3/portrait-stream/actual-{edge}/s2-neutral-source.f32"))}
        else{root.join("ml/qa/wgpu-phase2/portrait/composition/oracle-v2/raw-photo-epoch-zero/source32.f32")};
    let base=root.join("ml/qa/wgpu-phase3/bounded-export");let out=base.join(format!("public-photo-{}x{}-grid{}-{}",extent.width,extent.height,grid,std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos()));
    std::fs::create_dir_all(&out)?;let private=out.join("private");std::fs::create_dir_all(&private)?;
    if let Some(meta)=std::env::var_os("PM_PUBLIC_QA_METADATA"){std::fs::write(PathBuf::from(meta).join("output-directory.txt"),out.to_string_lossy().as_bytes())?;}
    let ledger=Ledger::new(1024<<20,14u64<<30);let start=std::time::Instant::now();let source_hash=hash_file(&input)?;
    let descriptor=SourceDescriptor {extent,identity:(7,2),encoding:SourceEncoding::LinearSrgb,element_type:ElementType::F32};
    let pixels=RasterReader::open_original(&input,descriptor,ledger.clone())?;
    let gpu=WgpuBackend::new()?;
    let source_owner=gpu.load_bounded_source_reader(pixels,BoundedSourceMetadata {as_shot_wb:None,exposure_bias:0.})?;
    let banks=root.join("ml/qa/wgpu-phase3/hdr-product/run-20261207T203957Z-1000327/data/product-raw-derived-s2-s3-s4-s6");
    let face_path=banks.join("native-input-FaceMask.bin");let semantic_path=banks.join("native-input-LocalTone.bin");let face=std::fs::read(&face_path)?;let semantic=std::fs::read(&semantic_path)?;
    gpu.set_face_mask_rgba(64,48,&face)?;gpu.set_local_mask_bank(64,48,68,&semantic)?;
    let warp_path=banks.parent().unwrap().join("product-raw-derived-warp-crop-repair/native-input-Geometry.bin");let warp=std::fs::read(&warp_path)?;
    let xy=warp.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect::<Vec<_>>();gpu.set_warp_field(17,13,&xy)?;
    gpu.set_curve_points(0,&[(0.,0.),(0.25,0.27),(0.7,0.73),(1.,1.)])?;
    let mut p=parameters()?;p.crop.flip_h=true;
    gpu.replace_inpaint_patches(&[([extent.width/3,extent.height/3,3,5],vec![127u8;3*5*4],true)])?;
    gpu.engine.set_repair_strength(p.blemish)?;
    let reference=if edge.is_none(){Some((gpu.export_hdr_f32(&p)?,gpu.export_rgba(&p)?))}else{None};
    if let Some((hdr,sdr))=&reference {std::fs::write(out.join("whole-gpu.f32"),hdr.rgba.iter().flat_map(|v|v.to_le_bytes()).collect::<Vec<_>>())?;std::fs::write(out.join("whole-gpu.rgba8"),&sdr.rgba)?;}
    let before=gpu.revision_snapshot()?;let (mut snap,mut files)=snapshot_for_source(&gpu,&p,source_hash)?;
    snap.revisions.sidecars.local_tone=pm_gpu_engine::graph::node::fingerprint(&serde_json::to_vec(&p)?);
    for path in [face_path,semantic_path,warp_path]{files.push((path.clone(),hash_file(&path)?));}
    std::fs::write(out.join("params.json"),serde_json::to_vec_pretty(&p)?)?;
    std::fs::write(out.join("snapshot.txt"),format!("{snap:#?}"))?;
    let current=FrozenCurrent {backend:before.clone().context("actual backend witness missing")?,snapshot:snap.clone(),cancel:AtomicBool::new(false),publication:Mutex::new(()),files};
    let mut rows=vec![];let mut accepted_files=vec![];eprintln!("PUBLIC PHOTO start {extent:?} grid={grid} adapter={:?}",gpu.backend_identity());
    for (format,name) in [(BoundedFileFormat::OpenExr,"photograph.exr"),(BoundedFileFormat::Png,"photograph.png")] {
        if edge==Some(10000) {
            let free=std::process::Command::new("df").args(["--output=avail","-B1"]).arg(&out).output()?;
            ensure!(free.status.success(),"cannot inspect actual free export filesystem bytes");
            let free=std::str::from_utf8(&free.stdout)?.split_whitespace().last().context("df available bytes missing")?.parse::<u64>()?;
            let needed=extent.pixels()*80+(1u64<<30);
            std::fs::write(out.join(format!("disk-preflight-{name}.json")),format!("{{\"free_bytes\":{free},\"incremental_spool_cap\":{},\"safety_bytes\":{},\"required_free_bytes\":{needed}}}\n",extent.pixels()*80,1u64<<30))?;
            ensure!(free>=needed,"actual filesystem has {free} bytes free, full public job requires {needed}; retained outputs remain charged");
        }
        let target=out.join(name);std::fs::write(&target,b"old-target-sentinel")?;
        let result=gpu.export_file_with_snapshot(BoundedExportRequest {params:&p,snapshot:&snap,current:&current,ledger:ledger.clone(),source_owner:Some(&source_owner),
            target:&target,spool_directory:&private,format,tile_edge:grid,host_limit:1024<<20})?;
        let raw_hash=if format==BoundedFileFormat::OpenExr {output_verify::hdr(&target,extent,ledger.clone())?}else{String::new()};
        let comparison=if let Some((hdr,sdr))=&reference {
            if format==BoundedFileFormat::OpenExr {
                let image=exr::prelude::read_first_rgba_layer_from_file(&target,|size,_|vec![[0f32;4];size.area()],move |data,pos,rgba:(f32,f32,f32,f32)|data[pos.y()*extent.width as usize+pos.x()]=[rgba.0,rgba.1,rgba.2,rgba.3])?;
                let actual=image.layer_data.channel_data.pixels.into_iter().flatten().collect::<Vec<_>>();
                let first=actual.iter().zip(&hdr.rgba).position(|(a,b)|a.to_bits()!=b.to_bits());
                serde_json::json!({"whole_float_alpha_exact":first.is_none(),"first":first})
            }else {let actual=image::open(&target)?.into_rgba8();let first=actual.as_raw().iter().zip(&sdr.rgba).position(|(a,b)|a!=b);serde_json::json!({"whole_bytes_exact":first.is_none(),"first":first})}
        }else{serde_json::Value::Null};
        rows.push(serde_json::json!({"file":name,"bytes":result.bytes,"comparison":comparison,"raw_float_alpha_sha256":raw_hash,"coverage":result.report.pixels_written,"tiles":result.report.tiles_written,"sha256":hash_file(&target)?.iter().map(|b|format!("{b:02x}")).collect::<String>()}));
        eprintln!("PUBLIC PHOTO encoded {name} elapsed={:?}",start.elapsed());accepted_files.push(result);
    }
    let after=gpu.revision_snapshot()?;
    let u=ledger.usage.lock().unwrap();std::fs::write(out.join("execution.json"),serde_json::to_vec_pretty(&serde_json::json!({"public_backend":true,"all_s1_s7":true,"width":extent.width,"height":extent.height,
        "grid":grid,"pool_peak":gpu.peak_gpu_bytes()?,"host_peak":u.2,"disk_peak":u.3,"seconds":start.elapsed().as_secs_f64(),"accepted_witness_equal":before==after,
        "whole100mp_compared":false,"native100mp_compared":false,"outputs":rows}))?)?;
    std::fs::write(base.join(format!("latest-public-{}x{}-grid{grid}.txt",extent.width,extent.height)),out.to_string_lossy().as_bytes())?;
    ensure!(before==after,"public export mutated accepted source/stat/cache witness");
    if reference.is_some(){ensure!(rows.iter().all(|r|r["comparison"].get("whole_float_alpha_exact").or_else(||r["comparison"].get("whole_bytes_exact")).and_then(|v|v.as_bool())==Some(true)),"active photographic whole/tile exactness failed: {rows:?}");}
    Ok(())
}
#[test]#[ignore="actual public backend photograph all S1-S7 stages"]fn public_photograph_small()->Result<()>{run(None,31)}
#[test]#[ignore="actual public backend 4MP photograph all stages"]fn public_photograph_4mp_grid512()->Result<()>{run(Some(2053),512)}
#[test]#[ignore="actual public backend 4MP photograph odd grid"]fn public_photograph_4mp_grid257()->Result<()>{run(Some(2053),257)}
#[test]#[ignore="actual public backend 100MP photograph all stages"]fn public_photograph_100mp()->Result<()>{run(Some(10000),512)}
