use super::*;
use crate::{
    aux::ai_region::SourceEpoch,
    export::{SourceDescriptor, SourceWindow},
};
use pm_render_contract::{AiTransform, ElementType, RenderExtent, SourceEncoding, TensorModel};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

struct CaseDir(PathBuf);
impl CaseDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::var_os("PM_SPOOL_QA_ROOT").map(PathBuf::from).unwrap_or_else(||
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase3/spool-race-safe"))
            .join("raw-cpu-files");
        let path = root.join(format!(
            "{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn path(&self) -> PathBuf {
        self.0.join("cleaned")
    }
}
impl Drop for CaseDir {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}
fn window() -> SourceWindow {
    SourceWindow {
        origin: [0, 0],
        extent: RenderExtent {
            width: 1,
            height: 1,
        },
    }
}
fn spool(path: &Path) -> F32Spool {
    let mut spool = F32Spool::create(
        path,
        SourceDescriptor {
            extent: window().extent,
            identity: (71, 9),
            encoding: SourceEncoding::LinearSrgb,
            element_type: ElementType::F32,
        },
        1,
    )
    .unwrap();
    spool.write_next(window(), &[0.25, 1.0, 4.0, 0.5]).unwrap();
    spool.seal().unwrap();
    spool
}
fn lease(spool: &F32Spool) -> (HostTensorBridge, JobLease) {
    let bridge = HostTensorBridge::new(SourceEpoch {
        source_id: 71,
        source_revision: 9,
        source_analysis_revision: 5,
    })
    .unwrap();
    let token = bridge
        .begin_private_job(AiTransaction {
            model: TensorModel::RawNindBayer,
            request_id: 100,
            source_id: 71,
            source_revision: 9,
            source_analysis_revision: 5,
            tensor_revision: 7,
            ai_revision: 11,
            auxiliary_revision: 13,
            transform: AiTransform {
                identity: 1,
                output_width: 1,
                output_height: 1,
                source_from_output: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            },
        })
        .unwrap();
    (
        bridge,
        JobLease {
            token,
            cleaned: spool.ownership.clone(),
        },
    )
}

use std::os::{fd::AsRawFd, unix::fs::MetadataExt};
use crate::passes::raw_publication::RawDiskQuota;
fn backing_metadata(s: &F32Spool) -> fs::Metadata { s.ownership.backing.file.metadata().unwrap() }
fn fd_open(original: &fs::Metadata) -> bool {
    fs::read_dir("/proc/self/fd").unwrap().any(|e| e.ok().and_then(|e|fs::metadata(e.path()).ok())
        .is_some_and(|m|m.dev()==original.dev() && m.ino()==original.ino() && m.created().ok()==original.created().ok()))
}
fn read(s: &mut F32Spool) -> Vec<u8> {
    let mut b=vec![0;16];s.read_window(window(),&mut b).unwrap();b
}
#[test]
fn name_cannot_be_reused_until_last_old_lease_drops() {
    let _fork=crate::private_spool::test_fork::no_fork();
    let dir=CaseDir::new();let path=dir.path();let old=spool(&path);
    let (_,old_lease)=lease(&old);let old_inode=backing_metadata(&old);let descriptor=old.descriptor();drop(old);
    assert!(fd_open(&old_inode));
    let error=F32Spool::create(&path,descriptor,1).err().unwrap();
    assert_eq!(error.downcast_ref::<std::io::Error>().unwrap().kind(),std::io::ErrorKind::AlreadyExists);
    let other=spool(&dir.0.join("different-name"));drop(other);
    drop(old_lease);assert!(!fd_open(&old_inode));
    let mut new=spool(&path);assert_eq!(read(&mut new),bytemuck::cast_slice::<f32,u8>(&[0.25,1.,4.,0.5]));
}
#[test]
fn replaced_reader_cannot_revive_even_when_guard_name_returns() {
    let _fork=crate::private_spool::test_fork::no_fork();
    let dir=CaseDir::new();let path=dir.path();let moved=dir.0.join("moved-owned");
    let mut cleaned=spool(&path);let (_,lease)=lease(&cleaned);let inode=backing_metadata(&cleaned);
    assert_eq!(inode.nlink(),0);assert!(fs::rename(&path,&moved).is_err());
    fs::write(&path,b"foreign sentinel").unwrap();assert!(cleaned.read_window(window(),&mut[0;16]).is_err());
    fs::rename(&path,&moved).unwrap();assert!(cleaned.read_window(window(),&mut[0;16]).is_err());
    fs::rename(&moved,&path).unwrap();lease.discard();
    assert!(cleaned.read_window(window(),&mut[0;16]).is_err());
    assert!(cleaned.write_next(window(),&[0.;4]).is_err());assert!(cleaned.seal().is_err());
    drop(cleaned);assert!(fd_open(&inode));drop(lease);assert!(!fd_open(&inode));
    assert_eq!(fs::read(&path).unwrap(),b"foreign sentinel");
}
#[test]
fn missing_guard_cannot_revive_a_discarded_reader() {
    let _fork=crate::private_spool::test_fork::no_fork();
    let dir=CaseDir::new();let path=dir.path();let mut cleaned=spool(&path);
    assert!(!path.exists());assert_eq!(read(&mut cleaned).len(),16);
    let (_,lease)=lease(&cleaned);lease.discard();
    assert!(cleaned.read_window(window(),&mut[0;16]).is_err());
    fs::write(&path,b"foreign").unwrap();fs::remove_file(&path).unwrap();
    assert!(cleaned.read_window(window(),&mut[0;16]).is_err());
}
#[test]
fn symlinks_hardlinks_and_foreign_files_never_address_or_delete_backing() {
    let _fork=crate::private_spool::test_fork::no_fork();
    let dir=CaseDir::new();let path=dir.path();let foreign=dir.0.join("external");fs::write(&foreign,b"external immutable").unwrap();
    let mut cleaned=spool(&path);let inode=backing_metadata(&cleaned);
    let proc=PathBuf::from(format!("/proc/self/fd/{}",cleaned.ownership.backing.file.as_raw_fd()));
    assert!(fs::hard_link(&path,dir.0.join("alias")).is_err());
    assert!(fs::hard_link(&proc,dir.0.join("proc-alias")).is_err());
    std::os::unix::fs::symlink(&foreign,&path).unwrap();
    assert!(cleaned.read_window(window(),&mut[0;16]).is_err());drop(cleaned);
    assert!(!fd_open(&inode));assert!(fs::symlink_metadata(&path).unwrap().is_symlink());
    assert_eq!(fs::read(&foreign).unwrap(),b"external immutable");
    fs::remove_file(&path).unwrap();fs::hard_link(&foreign,&path).unwrap();
    let d=SourceDescriptor{extent:window().extent,identity:(71,9),encoding:SourceEncoding::LinearSrgb,element_type:ElementType::F32};
    assert!(F32Spool::create(&path,d,1).is_err());assert_eq!(fs::read(&path).unwrap(),b"external immutable");
}
#[test]
fn lease_pins_anonymous_fd_until_last_ownership_disappears() {
    let _fork=crate::private_spool::test_fork::no_fork();
    let dir=CaseDir::new();let path=dir.path();let cleaned=spool(&path);let (_,lease)=lease(&cleaned);
    let lease=Arc::new(lease);let last=lease.clone();let original=backing_metadata(&cleaned);
    assert_eq!(original.nlink(),0);drop(cleaned);assert!(!path.exists()&&fd_open(&original));
    fs::write(&path,b"foreign sentinel").unwrap();let replacement=fs::metadata(&path).unwrap();
    assert_ne!((original.dev(),original.ino()),(replacement.dev(),replacement.ino()));
    drop(lease);assert!(fd_open(&original));drop(last);assert!(!fd_open(&original));
    assert_eq!(fs::read(&path).unwrap(),b"foreign sentinel");
}
#[test]
fn failed_create_never_takes_existing_file_ownership() {
    let _fork=crate::private_spool::test_fork::no_fork();
    let dir=CaseDir::new();let path=dir.path();let cleaned=spool(&path);let inode=backing_metadata(&cleaned);
    fs::write(&path,b"foreign sentinel").unwrap();
    assert!(F32Spool::create(&path,cleaned.descriptor(),1).is_err());
    drop(cleaned);assert!(!fd_open(&inode));assert_eq!(fs::read(&path).unwrap(),b"foreign sentinel");
}
#[test]
fn cleaned_drop_then_path_reuse_then_lease_drop_keeps_sentinel() {
    let _fork=crate::private_spool::test_fork::no_fork();
    let dir=CaseDir::new();let path=dir.path();let cleaned=spool(&path);let (_,lease)=lease(&cleaned);
    drop(cleaned);fs::write(&path,b"foreign sentinel").unwrap();drop(lease);
    assert_eq!(fs::read(&path).unwrap(),b"foreign sentinel");
}
#[test]
fn concurrent_rename_swap_drop_preserves_foreign_and_last_fd_credit() {
    let _fork=crate::private_spool::test_fork::no_fork();
    use std::sync::Barrier;
    let dir=CaseDir::new();let path=dir.path();let moved=dir.0.join("moved");let other=dir.0.join("other");let extracted=dir.0.join("extracted");
    let descriptor=spool(&dir.0.join("descriptor")).descriptor();
    let quota=RawDiskQuota::new(16);let disk=quota.reserve_spool(&path,16).unwrap();
    let mut cleaned=F32Spool::create_with_disk(&path,descriptor,1,Some(disk)).unwrap();
    cleaned.write_next(window(),&[0.25,1.,4.,0.5]).unwrap();cleaned.seal().unwrap();
    let inode=backing_metadata(&cleaned);let (_,lease)=lease(&cleaned);
    let barrier=Barrier::new(2);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            // The original backing cannot be renamed, even while the writer is live.
            let renamed = fs::rename(&path,&extracted).is_ok();
            fs::write(&path,b"first foreign").unwrap();fs::write(&other,b"second foreign").unwrap();
            barrier.wait();
            for _ in 0..128 {fs::rename(&path,&moved).unwrap();fs::rename(&other,&path).unwrap();fs::rename(&moved,&other).unwrap();}
            assert!(!renamed, "private backing escaped through its requested name");
        });
        barrier.wait();drop(cleaned);
    });
    let mut foreign=[fs::read(&path).unwrap(),fs::read(&other).unwrap()];foreign.sort();
    assert_eq!(foreign,[b"first foreign".to_vec(),b"second foreign".to_vec()]);
    assert_eq!(quota.used_bytes(),16);assert!(fd_open(&inode));drop(lease);
    assert!(!fd_open(&inode));assert_eq!(quota.used_bytes(),0);
}
#[test]
fn disk_credit_waits_for_last_old_job_fd_and_counts_accepted_replay() {
    let _fork=crate::private_spool::test_fork::no_fork();
    let dir=CaseDir::new();let path=dir.path();let d=spool(&dir.0.join("descriptor")).descriptor();let quota=RawDiskQuota::new(32);
    let disk=quota.reserve_spool(&path,16).unwrap();let mut old=F32Spool::create_with_disk(&path,d,1,Some(disk)).unwrap();
    old.write_next(window(),&[0.25,1.,4.,0.5]).unwrap();old.seal().unwrap();let inode=backing_metadata(&old);
    let (_,old_lease)=lease(&old);drop(old);assert_eq!(quota.used_bytes(),16);
    let path2=dir.0.join("accepted");let disk2=quota.reserve_spool(&path2,16).unwrap();
    let mut accepted=F32Spool::create_with_disk(&path2,d,1,Some(disk2)).unwrap();accepted.write_next(window(),&[0.25,1.,4.,0.5]).unwrap();accepted.seal().unwrap();
    assert!(quota.reserve_spool(&dir.0.join("third"),16).is_err());assert!(fd_open(&inode));
    drop(old_lease);assert!(!fd_open(&inode));assert_eq!(quota.used_bytes(),16);assert_eq!(read(&mut accepted).len(),16);
    drop(accepted);assert_eq!(quota.used_bytes(),0);
}
#[test]
fn unknown_named_file_is_never_refunded_as_backing_or_deleted() {
    let _fork=crate::private_spool::test_fork::no_fork();
    let dir=CaseDir::new();let path=dir.path();let d=spool(&dir.0.join("descriptor")).descriptor();let q=RawDiskQuota::new(16);
    let disk=q.reserve_spool(&path,16).unwrap();let mut s=F32Spool::create_with_disk(&path,d,1,Some(disk)).unwrap();
    s.write_next(window(),&[0.,0.,0.,1.]).unwrap();s.seal().unwrap();let inode=backing_metadata(&s);let (_,lease)=lease(&s);
    assert!(fs::rename(&path,dir.0.join("unknown-owned")).is_err());fs::write(&path,b"foreign sentinel").unwrap();drop(s);
    assert!(fd_open(&inode));assert_eq!(q.used_bytes(),16);drop(lease);assert!(!fd_open(&inode));assert_eq!(q.used_bytes(),0);
    assert_eq!(fs::read(path).unwrap(),b"foreign sentinel");
}
#[test]
fn partial_short_and_bind_failures_close_before_refund() {
    let _fork=crate::private_spool::test_fork::no_fork();
    let dir=CaseDir::new();let path=dir.path();let d=spool(&dir.0.join("descriptor")).descriptor();let q=RawDiskQuota::new(16);
    let disk=q.reserve_spool(&path,16).unwrap();let mut s=F32Spool::create_with_disk(&path,d,1,Some(disk)).unwrap();
    assert!(s.seal().is_err());assert_eq!(q.used_bytes(),16);s.write_next(window(),&[0.;4]).unwrap();s.seal().unwrap();
    s.ownership.backing.file.set_len(1).unwrap();assert!(s.read_window(window(),&mut[0;16]).is_err());
    s.ownership.backing.file.set_len(16).unwrap();assert!(s.read_window(window(),&mut[0;16]).is_err());
    let inode=backing_metadata(&s);drop(s);assert!(!fd_open(&inode));assert_eq!(q.used_bytes(),0);
    struct FailBind {bound:std::sync::Mutex<Option<fs::File>>,name:std::sync::Mutex<Option<Arc<dyn Send+Sync>>>}
    impl RawDiskLease for FailBind {
        fn bind_name_lease(&self,name:Arc<dyn Send+Sync>)->anyhow::Result<()> {*self.name.lock().unwrap()=Some(name);Ok(())}
        fn bind_file(&self,f:&fs::File)->anyhow::Result<()> {*self.bound.lock().unwrap()=Some(f.try_clone()?);anyhow::bail!("injected after dup")}
    }
    let lease=Arc::new(FailBind{bound:std::sync::Mutex::new(None),name:std::sync::Mutex::new(None)});
    assert!(F32Spool::create_with_disk(&path,d,1,Some(lease.clone())).is_err());
    let inode=lease.bound.lock().unwrap().as_ref().unwrap().metadata().unwrap();assert!(fd_open(&inode));
    assert!(F32Spool::create(&path,d,1).is_err());drop(lease);assert!(!fd_open(&inode));
    drop(F32Spool::create(&path,d,1).unwrap());
}
#[test]
fn bounded_and_full_width_windows_preserve_all_native_f32_bits() -> anyhow::Result<()> {
    let _fork=crate::private_spool::test_fork::no_fork();
    for width in [3u32,13] {
        let dir=CaseDir::new();let height=9;let edge=4;
        let descriptor=SourceDescriptor{extent:RenderExtent{width,height},identity:(71,9),
            encoding:SourceEncoding::LinearSrgb,element_type:ElementType::F32};
        let samples=[-0.0f32,f32::from_bits(1),0.1234567,70000.,-8.,1.,0.375];
        let value=|x:u32,y:u32,c:usize|samples[((y*width+x)as usize*4+c)%samples.len()];
        let quota=RawDiskQuota::new(descriptor.extent.pixels()*16);
        let disk=quota.reserve_spool(&dir.path(),descriptor.extent.pixels()*16)?;
        let mut spool=F32Spool::create_with_disk(&dir.path(),descriptor,edge,Some(disk))?;
        for y in (0..height).step_by(edge as usize) {
            for x in (0..width).step_by(edge as usize) {
                let w=SourceWindow{origin:[x,y],extent:RenderExtent{width:edge.min(width-x),height:edge.min(height-y)}};
                let values:Vec<f32>=(0..w.extent.height).flat_map(|dy|(0..w.extent.width)
                    .flat_map(move|dx|(0..4).map(move|c|value(x+dx,y+dy,c)))).collect();
                spool.write_next(w,&values)?;
            }
        }
        spool.seal()?;
        for w in [
            SourceWindow{origin:[0,0],extent:descriptor.extent},
            SourceWindow{origin:[0,1],extent:RenderExtent{width,height:3}},
            SourceWindow{origin:[1,2],extent:RenderExtent{width:width-2,height:3}},
            SourceWindow{origin:[width-1,height-1],extent:RenderExtent{width:1,height:1}},
        ] {
            let mut bytes=vec![0;w.byte_len(descriptor)?];spool.read_window(w,&mut bytes)?;
            let expected:Vec<u8>=(0..w.extent.height).flat_map(|dy|(0..w.extent.width)
                .flat_map(move|dx|(0..4).flat_map(move|c|value(w.origin[0]+dx,w.origin[1]+dy,c).to_ne_bytes()))).collect();
            assert_eq!(bytes,expected);
        }
        assert_eq!(quota.used_bytes(),descriptor.extent.pixels()*16);
        drop(spool);assert_eq!(quota.used_bytes(),0);
    }
    Ok(())
}

#[test]
fn cancelled_reader_stays_discarded_after_path_reuse() {
    let _fork=crate::private_spool::test_fork::no_fork();
    let dir=CaseDir::new();let path=dir.path();let mut s=spool(&path);let (bridge,lease)=lease(&s);
    lease.discard();assert!(bridge.check_private_job(&lease.token).is_err());assert!(s.read_window(window(),&mut[0;16]).is_err());
    fs::write(&path,b"foreign sentinel").unwrap();assert!(s.read_window(window(),&mut[0;16]).is_err());
    drop(s);drop(lease);assert_eq!(fs::read(path).unwrap(),b"foreign sentinel");
}
