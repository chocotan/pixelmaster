use super::*;
#[cfg(not(target_os = "linux"))]
fn case_path()->PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT:AtomicU64=AtomicU64::new(0);
    let dir=PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase3/raw-publication/unit");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(format!("parent-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)))
}
#[cfg(not(target_os = "linux"))]
fn descriptor()->SourceDescriptor {SourceDescriptor{extent:RenderExtent{width:1,height:1},identity:(71,9),
    encoding:pm_render_contract::SourceEncoding::LinearSrgb,element_type:ElementType::F32}}
#[cfg(not(target_os="linux"))]
#[test]
fn parent_guard_collision_is_irreversible_and_last_lease_holds_the_name()->Result<()> {
    let path=case_path();let q=RawDiskQuota::new(16);
    let last=q.reserve(&path,16)?;
    let mut spool=spool::ParentSpool::new(last.clone(),descriptor(),1)?;
    let w=SourceWindow{origin:[0,0],extent:descriptor().extent};spool.write(w,&[0.,0.,0.,1.])?;spool.seal()?;
    assert!(std::fs::OpenOptions::new().write(true).open(&path).is_err());
    std::fs::write(&path,b"short")?;
    assert!(spool.read_window(w,&mut [0;16]).is_err());
    std::fs::remove_file(&path)?;
    assert!(spool.read_window(w,&mut [0;16]).is_err());
    drop(spool);assert_eq!(q.used_bytes(),16);
    assert!(crate::private_spool::Backing::create(&path).is_err());
    drop(last);assert_eq!(q.used_bytes(),0);Ok(())
}
#[cfg(not(target_os="linux"))]
#[test]
fn parent_unreachable_backing_and_unbound_lease_leave_foreign_guard_intact()->Result<()> {
    let path=case_path();let moved=path.with_extension("renamed");let q=RawDiskQuota::new(16);
    let mut spool=spool::ParentSpool::new(q.reserve(&path,16)?,descriptor(),1)?;
    let w=SourceWindow{origin:[0,0],extent:descriptor().extent};spool.write(w,&[0.,0.,0.,1.])?;spool.seal()?;
    assert!(std::fs::rename(&path,&moved).is_err());
    std::fs::write(&path,b"foreign")?;assert!(spool.read_window(w,&mut[0;16]).is_err());
    std::fs::rename(&path,&moved)?;assert!(spool.read_window(w,&mut[0;16]).is_err());
    drop(spool);assert_eq!(q.used_bytes(),0);
    let unbound=q.reserve(&path,16)?;
    std::fs::rename(&moved,&path)?;
    assert!(spool::ParentSpool::new(unbound,descriptor(),1).is_err());
    assert_eq!(q.used_bytes(),0);assert_eq!(std::fs::read(&path)?,b"foreign");
    std::fs::remove_file(path)?;Ok(())
}
#[test]
fn host_handles_release_only_their_charge_and_keep_raw_session_residents() {
    let budget=RawHostBudget::new(100);
    let residents=budget.reserve(40).unwrap();let a=budget.reserve(30).unwrap();
    let b=budget.reserve(20).unwrap();assert!(budget.reserve(11).is_err());
    drop(a);assert_eq!(budget.used_bytes(),60);
    let c=budget.reserve(40).unwrap();drop(b);assert_eq!(budget.used_bytes(),80);
    drop(c);assert_eq!(budget.used_bytes(),40);drop(residents);assert_eq!(budget.used_bytes(),0);
    assert_eq!(budget.peak_bytes(),100);
}
