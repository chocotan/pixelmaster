//! Public backend producer checks; production is linked through pm-engine, never path-copied.
use super::*;
use crate::{backend::{RenderBackend,WgpuBackend},AdjustParams,DecodedImage};
use pm_gpu_engine::export::product_renderer::ProducerPins;
use pm_gpu_engine::export::portrait_checkpoint::{CheckpointLedger,CheckpointMemory};
use sha2::{Digest,Sha256};
use std::{path::PathBuf,sync::{Arc,Mutex,atomic::{AtomicBool,Ordering}}};
struct Ledger {usage:Mutex<(u64,u64,u64,u64)>,host:u64,disk:u64}
impl Ledger {fn new(host:u64,disk:u64)->Arc<Self>{Arc::new(Self {usage:Mutex::new((0,0,0,0)),host,disk})}}
impl CheckpointLedger for Ledger {
    fn reserve(&self,m:&CheckpointMemory)->Result<()> {let mut u=self.usage.lock().unwrap();ensure!(m.host_bytes<=self.host.saturating_sub(u.0)&&m.spool_bytes<=self.disk.saturating_sub(u.1),"actual shared ledger capacity exceeded");u.0+=m.host_bytes;u.1+=m.spool_bytes;u.2=u.2.max(u.0);u.3=u.3.max(u.1);Ok(())}
    fn release(&self,m:&CheckpointMemory){let mut u=self.usage.lock().unwrap();u.0-=m.host_bytes;u.1-=m.spool_bytes;}
}
struct FrozenCurrent {backend:crate::backend::snapshot::BackendRevisionSnapshot,snapshot:JobSnapshot,cancel:AtomicBool,publication:Mutex<()>,files:Vec<(PathBuf,[u8;32])>}
fn digest(bytes:&[u8])->[u8;32] {Sha256::digest(bytes).into()}
impl JobSnapshotCurrent for FrozenCurrent {
    fn check(&self,s:&JobSnapshot,_:ExportPoint)->Result<()> {s.require(&self.snapshot)?;ensure!(!self.cancel.load(Ordering::Acquire),"cancelled");for (path,expected) in &self.files {ensure!(digest(&std::fs::read(path)?)==*expected,"actual pinned material changed: {}",path.display());}Ok(())}
    fn commit<T>(&self,s:&JobSnapshot,publish:impl FnOnce()->Result<T>)->Result<T>{let _p=self.publication.lock().unwrap();JobSnapshotCurrent::check(self,s,ExportPoint::BeforeCommit)?;publish()}
}
#[path="public_bounded_photograph.rs"] mod photograph;
#[path="public_bounded_matrix.rs"] mod matrix;
impl BoundedExportGuard for FrozenCurrent {
    fn validate_backend(&self,actual:&crate::backend::snapshot::BackendRevisionSnapshot)->Result<()> {ensure!(*actual==self.backend,"actual locked backend differs from captured source/material/cache witness");Ok(())}
    fn check(&self,s:&JobSnapshot,p:ExportPoint)->Result<()> {JobSnapshotCurrent::check(self,s,p)}
    fn commit(&self,s:&JobSnapshot,publish:&mut dyn FnMut()->Result<()>)->Result<()> {JobSnapshotCurrent::commit(self,s,publish)}
}
fn root()->Result<PathBuf>{Ok(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize()?)}
fn source()->DecodedImage {
    let pixels=(0..64*32).flat_map(|i|{let x=(i%64)as f32;let y=(i/64)as f32;[0.03+x/71.,0.02+y/37.,0.04+(x+y)/113.,((i*23)%251)as f32/250.]}).flat_map(|v|half::f16::from_f32(v).to_le_bytes()).collect();
    DecodedImage {width:64,height:32,pixels_f16:pixels,encoding:crate::SourceEncoding::LinearSrgb,as_shot_wb:None,format:"public-test-F16".into(),exif:Default::default(),optical:None}
}
fn snapshot(gpu:&WgpuBackend,p:&AdjustParams,source:&DecodedImage)->Result<(JobSnapshot,Vec<(PathBuf,[u8;32])>)> {
    snapshot_for_source(gpu,p,digest(&source.pixels_f16))
}
fn snapshot_for_source(gpu:&WgpuBackend,p:&AdjustParams,source_hash:[u8;32])->Result<(JobSnapshot,Vec<(PathBuf,[u8;32])>)> {
    let native=gpu.engine.revision_snapshot()?.context("native source witness")?;let n=&native.sidecars;
    let mut files=vec![];for name in ["rust/pm-gpu-engine/src/export/product_renderer/source_mip.wgsl","rust/pm-gpu-engine/src/passes/portrait_beauty/arithmetic.rs","rust/engine/src/dcp/mod.rs"] {
        let path=root()?.join(name);let hash=digest(&std::fs::read(&path)?);files.push((path,hash));
    }
    let encoded=serde_json::to_vec(p)?;let actual_materials=serde_json::to_vec(&gpu.revision_snapshot()?)?;
    let material=|label:&str|digest(&[label.as_bytes(),&encoded,&source_hash,&actual_materials].concat());
    let pins=ProducerPins {source:source_hash,analysis:material("original-analysis"),prepared:material("S2-prepared"),guide_mips:files[0].1,
        local_masks:material("published-local-mask-bank"),repair:material("accepted-repair"),warp:material("published-warp"),curves:material("published-curves"),dcp:files[2].1,
        ai_aux:material("actual-source-owned-ai"),tensor:material("actual-mask-tensor"),provider:material("native-wgpu-provider"),model:material("no-neural-model-in-render"),
        executable:digest(&std::fs::read(std::env::current_exe()?)?),shaders:files[1].1,assets:material("native-lut-assets"),device:digest(format!("{:?}",gpu.backend_identity()).as_bytes())};
    let mut revisions=pm_render_contract::RevisionSnapshot {source_id:native.source_content.0,source_revision:native.source_content.1,
        source_analysis_revision:native.source_content.2.max(native.source_content.1),params_revision:pm_gpu_engine::graph::node::fingerprint(&encoded),
        generation:native.source_content.1,schema_revision:pm_render_contract::RENDER_SCHEMA_REVISION,aot_revision:pm_render_contract::AOT_PIPELINE_REVISION,..Default::default()};
    revisions.sidecars.face_mask=n.portrait_mask;revisions.sidecars.ai_mask=n.ai_mask;revisions.sidecars.geometry=n.geometry;revisions.sidecars.inpaint=n.repair;
    revisions.geometry_revision=n.geometry;revisions.curve_revision=pm_gpu_engine::graph::node::fingerprint(&format!("{:?}",gpu.state()?.curves.channels));revisions.sidecars.curve=revisions.curve_revision;
    Ok((JobSnapshot {revisions,pins,cancellation_generation:0},files))
}
#[test]#[ignore="actual public GPU clear/inactive material revisions"]
fn public_clear_and_inactive_bank_keep_real_revisions_without_active_inputs()->Result<()> {
    let gpu=WgpuBackend::new()?;let source=source();gpu.load_source(&source)?;
    gpu.replace_inpaint_patches(&[([3,3,2,2],vec![127;2*2*4],true)])?;
    gpu.clear_inpaint_patches()?;
    let mut bank=[0u8;68];bank[0]=255;gpu.set_local_mask_bank(1,1,68,&bank)?;
    let params=AdjustParams::default();let whole=gpu.export_rgba(&params)?;
    let before=gpu.revision_snapshot()?;let (mut snap,files)=snapshot(&gpu,&params,&source)?;
    let native=gpu.engine.revision_snapshot()?.context("actual native witness")?;
    ensure!(native.sidecars.repair>0&&native.sidecars.mask_bank>0,"clear/bank must advance actual revisions");
    snap.revisions.sidecars.local_tone=native.sidecars.mask_bank;
    let current=FrozenCurrent {backend:before.clone().context("accepted backend witness")?,snapshot:snap.clone(),cancel:AtomicBool::new(false),publication:Mutex::new(()),files};
    let dir=root()?.join("ml/qa/wgpu-phase3/bounded-export").join(format!("cleared-materials-{}-{}",std::process::id(),std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos()));
    std::fs::create_dir_all(&dir)?;let ledger=Ledger::new(64<<20,64<<20);
    for grid in [17,31] {
        let target=dir.join(format!("grid{grid}.png"));
        let result=gpu.export_file_with_snapshot(BoundedExportRequest {params:&params,snapshot:&snap,current:&current,ledger:ledger.clone(),source_owner:None,target:&target,spool_directory:&dir,format:BoundedFileFormat::Png,tile_edge:grid,host_limit:64<<20})?;
        ensure!(image::open(&target)?.into_rgba8().as_raw()==&whole.rgba,"empty clear/inactive bank changed output");
        drop(result);ensure!(gpu.revision_snapshot()?==before,"export mutated accepted state");
    }
    Ok(())
}
#[test]#[ignore="real public GPU producer, four atomic file formats and whole Float reference"]
fn public_backend_full_job_four_formats_and_same_gpu_float_alpha()->Result<()> {
    let gpu=WgpuBackend::new()?;let source=source();gpu.load_source(&source)?;
    let p=AdjustParams {hdr_enabled:true,hdr_max_ev:3.,exposure:0.25,contrast:17.,highlights:9.,shadows:31.,
        texture:13.,clarity:11.,dehaze:7.,noise_reduction:17.,color_noise:19.,grain_amount:17.,..Default::default()};
    let reference=gpu.export_hdr_f32(&p)?;let reference_sdr=gpu.export_rgba(&p)?;
    let before=gpu.revision_snapshot()?;let (snap,files)=snapshot(&gpu,&p,&source)?;
    let current=FrozenCurrent {backend:before.clone().context("actual backend witness missing")?,snapshot:snap.clone(),cancel:AtomicBool::new(false),publication:Mutex::new(()),files};
    let out=root()?.join("ml/qa/wgpu-phase3/bounded-export").join(format!("public-backend-{}",std::process::id()));std::fs::create_dir_all(&out)?;
    let ledger=Ledger::new(256<<20,256<<20);let mut rows=vec![];
    for (format,name) in [(BoundedFileFormat::OpenExr,"output.exr"),(BoundedFileFormat::Png,"output.png"),(BoundedFileFormat::Jpeg {quality:95},"output.jpg"),(BoundedFileFormat::Tiff,"output.tiff")] {
        let target=out.join(name);std::fs::write(&target,b"old-target-sentinel")?;
        let result=gpu.export_file_with_snapshot(BoundedExportRequest {params:&p,snapshot:&snap,current:&current,ledger:ledger.clone(),source_owner:None,target:&target,spool_directory:&out,format,tile_edge:17,host_limit:256<<20})?;
        if format==BoundedFileFormat::OpenExr {
            let image=exr::prelude::read_first_rgba_layer_from_file(&target,|size,_|vec![[0f32;4];size.area()],|data,pos,rgba:(f32,f32,f32,f32)|data[pos.y()*64+pos.x()]=[rgba.0,rgba.1,rgba.2,rgba.3])?;
            let actual=image.layer_data.channel_data.pixels.into_iter().flatten().collect::<Vec<_>>();
            let first=actual.iter().zip(&reference.rgba).enumerate().find(|(_, (a,b))|a.to_bits()!=b.to_bits()).map(|(i,(a,b))|(i,a.to_bits(),b.to_bits()));
            rows.push(serde_json::json!({"format":"exr","whole_raw_float_alpha_exact":first.is_none(),"first":first}));
        }else {let actual=image::open(&target)?.into_rgba8();ensure!(actual.dimensions()==(64,32),"actual file coverage");
            if format!= (BoundedFileFormat::Jpeg {quality:95}) {rows.push(serde_json::json!({"format":name,"whole_bytes_exact":actual.as_raw()==&reference_sdr.rgba,"first":actual.as_raw().iter().zip(&reference_sdr.rgba).position(|(a,b)|a!=b)}));}}
        drop(result);
    }
    ensure!(gpu.revision_snapshot()?==before,"bounded job changed accepted source/graph/sidecar witness");
    let u=ledger.usage.lock().unwrap();ensure!(u.0==0&&u.1==0,"job retained an unowned scratch lease");
    std::fs::write(out.join("acceptance.json"),serde_json::to_vec_pretty(&serde_json::json!({"rows":rows,"host_peak":u.2,"disk_peak":u.3,"pool_peak":gpu.peak_gpu_bytes()?}))?)?;
    ensure!(rows.iter().all(|r|r.get("whole_raw_float_alpha_exact").or_else(||r.get("whole_bytes_exact")).and_then(|v|v.as_bool())==Some(true)),"whole/tile exactness failure: {rows:?}");Ok(())
}
#[test]#[ignore="real GPU SourceBuild F32 sanitizer and actual owner identity"]
fn public_original_reader_sanitizes_only_sourcebuild_and_keeps_last_fd_owner()->Result<()> {
    let dir=root()?.join(format!("ml/qa/wgpu-phase3/bounded-export/sourcebuild-{}",std::process::id()));std::fs::create_dir_all(&dir)?;
    let path=dir.join("original.f32");let values=[-1f32,0.2,70000.,1.5,f32::NAN,f32::NEG_INFINITY,f32::INFINITY,-1.];
    std::fs::write(&path,values.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>())?;
    let d=SourceDescriptor {extent:RenderExtent {width:2,height:1},identity:(91,7),encoding:pm_render_contract::SourceEncoding::LinearSrgb,element_type:ElementType::F32};
    let ledger=Ledger::new(1<<20,32);let pixels=RasterReader::open_original(&path,d,ledger.clone())?;let last=pixels.clone();
    let gpu=WgpuBackend::new()?;let owner=gpu.load_bounded_source_reader(pixels,BoundedSourceMetadata {as_shot_wb:None,exposure_bias:0.})?;
    let witness=gpu.engine.revision_snapshot()?.unwrap();let erased:Arc<dyn CheckpointLedger>=ledger.clone();owner.require(&witness,&erased)?;
    let other:Arc<dyn CheckpointLedger>=Ledger::new(1<<20,32);assert!(owner.require(&witness,&other).is_err());
    gpu.engine.with_export_resources(ledger.clone(),|r| {let mut reader=r.original_reader();let mut out=[0;32];reader.read_window(pm_gpu_engine::export::SourceWindow {origin:[0,0],extent:d.extent},&mut out)?;
        let actual=out.chunks_exact(4).map(|b|f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();assert_eq!(actual,[0.,0.2,70000.,1.,0.,0.,0.,0.]);Ok(())})?;
    drop(owner);drop(gpu);assert_eq!(ledger.usage.lock().unwrap().1,32);drop(last);assert_eq!(ledger.usage.lock().unwrap().1,0);assert!(path.is_file());Ok(())
}
#[test]#[ignore="real GPU resource accounting and post-commit device-loss boundary"]
fn public_resource_accounting_is_same_ledger_not_double_charged_and_commit_stays_done()->Result<()> {
    let gpu=WgpuBackend::new()?;let source=source();gpu.load_source(&source)?;
    let host=source.pixels_f16.len()as u64+20;
    let ledger=Ledger::new(host+128+1,1<<20);
    let unrelated=Reservation::new(ledger.clone(),CheckpointMemory {host_bytes:host+128,..Default::default()})?;
    assert!(gpu.engine.with_export_resources(ledger.clone(),|_|Ok(())).is_err(),"unrelated same-ledger runtime cannot cover source allocation");
    drop(unrelated);
    let runtime_owner=Reservation::new(ledger.clone(),CheckpointMemory {host_bytes:128,..Default::default()})?;
    let runtime=gpu.engine.with_export_resources(ledger.clone(),|r| {
        let _one=Reservation::new(r.ledger.clone(),CheckpointMemory {host_bytes:1,..Default::default()})?;
        assert!(Reservation::new(r.ledger.clone(),CheckpointMemory {host_bytes:1,..Default::default()}).is_err());
        r.pool.reserve_external(1024)
    })?;
    let p=AdjustParams {hdr_enabled:true,..Default::default()};let (snap,files)=snapshot(&gpu,&p,&source)?;
    struct LateDeviceLoss<'a>{expected:&'a JobSnapshot,device:&'a dyn Fn(),cancel:AtomicBool}
    impl JobSnapshotCurrent for LateDeviceLoss<'_> {
        fn check(&self,s:&JobSnapshot,_:ExportPoint)->Result<()>{s.require(self.expected)?;ensure!(!self.cancel.load(Ordering::Acquire),"late cancel");Ok(())}
        fn commit<T>(&self,s:&JobSnapshot,publish:impl FnOnce()->Result<T>)->Result<T>{JobSnapshotCurrent::check(self,s,ExportPoint::BeforeCommit)?;let value=publish()?;self.cancel.store(true,Ordering::Release);(self.device)();Ok(value)}
    }
    let target=root()?.join(format!("ml/qa/wgpu-phase3/bounded-export/late-device-{}.bin",std::process::id()));std::fs::write(&target,b"old-target-sentinel")?;
    let result=gpu.engine.with_export_resources(ledger.clone(),|r| {
        for (path,hash) in &files {ensure!(digest(&std::fs::read(path)?)==*hash,"material changed");}
        let destroy=||r.context.device.destroy();
        let current=LateDeviceLoss {expected:&snap,device:&destroy,cancel:AtomicBool::new(false)};
        let output=OutputContract::from_parameters(&crate::HalideParameterSnapshot::new(snap.revisions.params_revision,p,[])?.with_hdr_export()?.render_parameters())?;
        let mut file=PrivateOutput::create(&target,64,r.ledger.clone())?;use std::io::Write;file.write_all(b"committed-before-device-loss")?;
        file.commit(&snap,&current,ExportReport::default(),r.original_reader().descriptor(),output)
    })?;
    assert_eq!(std::fs::read(&target)?,b"committed-before-device-loss");drop(result);drop(runtime);drop(runtime_owner);
    assert_eq!(ledger.usage.lock().unwrap().0,0);Ok(())
}
