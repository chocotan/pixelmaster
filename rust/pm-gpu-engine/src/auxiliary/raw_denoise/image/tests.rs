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
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../ml/qa/wgpu-phase3/raw-spool-ownership/cpu-files");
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

#[test]
fn guard_reuse_waits_for_last_old_lease() {
    let dir = CaseDir::new();
    let path = dir.path();
    let old = spool(&path);
    let (_bridge, old_lease) = lease(&old);
    let descriptor = old.descriptor();
    drop(old);
    assert!(F32Spool::create(&path, descriptor, 1).is_err());
    drop(old_lease);
    let mut new = spool(&path);
    let mut output = [0u8; 16];
    new.read_window(window(), &mut output).unwrap();
    assert_eq!(
        output.as_slice(),
        bytemuck::cast_slice::<f32, u8>(&[0.25f32, 1.0, 4.0, 0.5])
    );
    drop(new);
    assert!(!path.exists());
}

#[test]
fn occupied_guard_cannot_revive_after_foreign_file_is_removed() {
    let dir = CaseDir::new();
    let path = dir.path();
    let moved = dir.0.join("moved-owned");
    let mut cleaned = spool(&path);
    let (_bridge, lease) = lease(&cleaned);
    assert!(fs::rename(&path, &moved).is_err());
    fs::write(&path, b"foreign sentinel").unwrap();
    assert!(cleaned.read_window(window(), &mut [0; 16]).is_err());
    lease.discard();
    assert_eq!(fs::read(&path).unwrap(), b"foreign sentinel");
    fs::remove_file(&path).unwrap();
    assert!(cleaned.read_window(window(), &mut [0; 16]).is_err());
    assert!(cleaned.write_next(window(), &[0.0; 4]).is_err());
    assert!(cleaned.seal().is_err());
    drop(cleaned);
    drop(lease);
}

#[test]
fn short_reader_cannot_revive_when_original_length_returns() {
    let dir = CaseDir::new();
    let mut cleaned = spool(&dir.path());
    cleaned.ownership.backing.file.set_len(0).unwrap();
    assert!(cleaned.read_window(window(), &mut [0; 16]).is_err());
    cleaned.ownership.backing.file.set_len(16).unwrap();
    assert!(cleaned.read_window(window(), &mut [0; 16]).is_err());
}

#[cfg(unix)]
#[test]
fn symlink_at_guard_is_preserved_and_rejected() {
    let dir = CaseDir::new();
    let path = dir.path();
    let moved = dir.0.join("moved-owned");
    let mut cleaned = spool(&path);
    let (_bridge, lease) = lease(&cleaned);
    fs::write(&moved, b"foreign sentinel").unwrap();
    std::os::unix::fs::symlink(&moved, &path).unwrap();
    assert!(cleaned.read_window(window(), &mut [0; 16]).is_err());
    lease.discard();
    drop(cleaned);
    drop(lease);
    assert!(fs::symlink_metadata(&path).unwrap().is_symlink());
    assert_eq!(fs::read(&moved).unwrap(), b"foreign sentinel");
}

#[cfg(target_os = "linux")]
#[test]
fn lease_pins_unlinked_fd_until_last_ownership_disappears() {
    use std::os::unix::fs::MetadataExt;
    let dir = CaseDir::new();
    let path = dir.path();
    let cleaned = spool(&path);
    let (_bridge, lease) = lease(&cleaned);
    let lease = Arc::new(lease);
    let last = lease.clone();
    let original = fs::metadata(&path).unwrap();
    let fd_is_open = || {
        fs::read_dir("/proc/self/fd").unwrap().any(|entry| {
            entry
                .ok()
                .and_then(|e| fs::metadata(e.path()).ok())
                .is_some_and(|m| m.dev() == original.dev() && m.ino() == original.ino())
        })
    };
    drop(cleaned);
    assert!(!path.exists() && fd_is_open());
    fs::write(&path, b"foreign sentinel").unwrap();
    let replacement = fs::metadata(&path).unwrap();
    assert_ne!(
        (original.dev(), original.ino()),
        (replacement.dev(), replacement.ino())
    );
    drop(lease);
    assert!(fd_is_open());
    drop(last);
    assert!(!fd_is_open());
    assert_eq!(fs::read(&path).unwrap(), b"foreign sentinel");
}

#[test]
fn failed_create_never_takes_existing_file_ownership() {
    let dir = CaseDir::new();
    let path = dir.path();
    let cleaned = spool(&path);
    assert!(F32Spool::create(&path, cleaned.descriptor(), 1).is_err());
    assert!(!path.exists());
    assert_eq!(cleaned.ownership.backing.file.metadata().unwrap().len(), 16);
    drop(cleaned);
    fs::write(&path, b"foreign sentinel").unwrap();
    assert!(F32Spool::create(
        &path,
        SourceDescriptor {
            extent: window().extent,
            identity: (71, 9),
            encoding: SourceEncoding::LinearSrgb,
            element_type: ElementType::F32,
        },
        1
    )
    .is_err());
    assert_eq!(fs::read(&path).unwrap(), b"foreign sentinel");
}

#[test]
fn cleaned_drop_then_path_reuse_then_lease_drop_keeps_sentinel() {
    let dir = CaseDir::new();
    let path = dir.path();
    let cleaned = spool(&path);
    let (_bridge, lease) = lease(&cleaned);
    drop(cleaned);
    assert!(!path.exists());
    fs::write(&path, b"foreign sentinel").unwrap();
    drop(lease);
    assert_eq!(fs::read(&path).unwrap(), b"foreign sentinel");
}

#[test]
fn unreachable_spool_drop_keeps_replacement_path() {
    let dir = CaseDir::new();
    let path = dir.path();
    let cleaned = spool(&path);
    assert!(fs::rename(&path, dir.0.join("moved-owned")).is_err());
    fs::write(&path, b"foreign sentinel").unwrap();
    drop(cleaned);
    assert_eq!(fs::read(&path).unwrap(), b"foreign sentinel");
}

#[test]
fn disk_credit_waits_for_last_old_job_fd_and_counts_accepted_replay() {
    use crate::passes::raw_publication::RawDiskQuota;
    let dir=CaseDir::new();let path=dir.path();let d=spool(&dir.0.join("descriptor")).descriptor();
    let quota=RawDiskQuota::new(32);
    let disk=quota.reserve_spool(&path,16).unwrap();
    let mut old=F32Spool::create_with_disk(&path,d,1,Some(disk)).unwrap();
    old.write_next(window(),&[0.25,1.,4.,0.5]).unwrap();old.seal().unwrap();
    let (_bridge,old_lease)=lease(&old);drop(old);
    assert!(!path.exists());assert_eq!(quota.used_bytes(),16);
    let path2=dir.0.join("accepted");let disk2=quota.reserve_spool(&path2,16).unwrap();
    let mut accepted=F32Spool::create_with_disk(&path2,d,1,Some(disk2)).unwrap();
    accepted.write_next(window(),&[0.25,1.,4.,0.5]).unwrap();accepted.seal().unwrap();
    assert!(quota.reserve_spool(&dir.0.join("third"),16).is_err());
    drop(old_lease);assert_eq!(quota.used_bytes(),16);
    drop(accepted);assert_eq!(quota.used_bytes(),0);
}
#[test]
fn unreachable_spool_refunds_private_bytes_without_removing_guard_collision() {
    use crate::passes::raw_publication::RawDiskQuota;
    let dir=CaseDir::new();let path=dir.path();let d=spool(&dir.0.join("descriptor")).descriptor();
    let quota=RawDiskQuota::new(16);let disk=quota.reserve_spool(&path,16).unwrap();
    let mut owned=F32Spool::create_with_disk(&path,d,1,Some(disk)).unwrap();
    owned.write_next(window(),&[0.,0.,0.,1.]).unwrap();owned.seal().unwrap();
    let moved=dir.0.join("unknown-owned");assert!(fs::rename(&path,&moved).is_err());
    fs::write(&path,b"foreign sentinel").unwrap();drop(owned);
    assert_eq!(quota.used_bytes(),0);assert!(!moved.exists());
    assert_eq!(fs::read(path).unwrap(),b"foreign sentinel");
}

#[test]
fn cancelled_reader_stays_discarded_after_path_reuse() {
    let dir = CaseDir::new();
    let path = dir.path();
    let mut cleaned = spool(&path);
    let (bridge, lease) = lease(&cleaned);
    let mut output = [0u8; 16];
    cleaned.read_window(window(), &mut output).unwrap();
    lease.discard();
    assert!(bridge.check_private_job(&lease.token).is_err());
    assert!(!path.exists());
    assert!(cleaned.read_window(window(), &mut output).is_err());
    fs::write(&path, b"foreign sentinel").unwrap();
    assert!(cleaned.read_window(window(), &mut output).is_err());
    drop(cleaned);
    drop(lease);
    assert_eq!(fs::read(&path).unwrap(), b"foreign sentinel");
}
