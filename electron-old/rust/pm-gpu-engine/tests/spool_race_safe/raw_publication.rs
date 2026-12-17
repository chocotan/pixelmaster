use super::*;
#[path="support.rs"] mod support;
use support::*;
use std::sync::{Arc,Barrier};
#[test]
fn parent_short_file_is_irreversible_and_dup_fd_holds_credit_through_swap_drop() {
 let _fork=crate::private_spool::test_fork::no_fork();
 let dir=directory("raw-parent");let path=dir.join("parent");let moved=dir.join("moved");let other=dir.join("other");
 let descriptor=crate::export::SourceDescriptor {extent:RenderExtent{width:1,height:1},identity:(71,9),encoding:pm_render_contract::SourceEncoding::LinearSrgb,element_type:ElementType::F32};
 let q=RawDiskQuota::new(16);let disk=q.reserve(&path,16).unwrap();let last=disk.clone();
 let mut spool=ParentSpool::new(disk,descriptor,1).unwrap();
 let id=inode(&spool.backing.as_ref().unwrap().file);let w=SourceWindow{origin:[0,0],extent:descriptor.extent};
 assert!(spool.seal().is_err());assert_eq!(q.used_bytes(),16);
 spool.write(w,&[0.,0.,0.,1.]).unwrap();spool.seal().unwrap();
 spool.backing.as_ref().unwrap().file.set_len(1).unwrap();assert!(spool.read_window(w,&mut[0;16]).is_err());
 spool.backing.as_ref().unwrap().file.set_len(16).unwrap();assert!(spool.read_window(w,&mut[0;16]).is_err());
 assert!(std::fs::rename(&path,dir.join("extracted")).is_err());
 let barrier=Barrier::new(2);
 std::thread::scope(|scope| {
  scope.spawn(|| {std::fs::write(&path,b"foreign A").unwrap();std::fs::write(&other,b"foreign B").unwrap();barrier.wait();
   for _ in 0..128 {std::fs::rename(&path,&moved).unwrap();std::fs::rename(&other,&path).unwrap();std::fs::rename(&moved,&other).unwrap();}
  });barrier.wait();drop(spool);
 });
 assert!(fd_open(id));assert_eq!(q.used_bytes(),16);drop(last);assert!(!fd_open(id));assert_eq!(q.used_bytes(),0);
 let mut bytes=[std::fs::read(&path).unwrap(),std::fs::read(&other).unwrap()];bytes.sort();assert_eq!(bytes,[b"foreign A".to_vec(),b"foreign B".to_vec()]);
 std::fs::remove_dir_all(dir).unwrap();
}
#[test]
fn parent_guard_replacement_is_irreversible_and_foreign_creation_never_owned() {
 let _fork=crate::private_spool::test_fork::no_fork();
 let dir=directory("raw-parent-stale");let path=dir.join("parent");let moved=dir.join("returned");
 let d=SourceDescriptor {extent:RenderExtent{width:1,height:1},identity:(71,9),encoding:pm_render_contract::SourceEncoding::LinearSrgb,element_type:ElementType::F32};
 let q=RawDiskQuota::new(16);let mut s=ParentSpool::new(q.reserve(&path,16).unwrap(),d,1).unwrap();
 let w=SourceWindow{origin:[0,0],extent:d.extent};s.write(w,&[0.;4]).unwrap();s.seal().unwrap();
 std::fs::write(&path,b"foreign").unwrap();assert!(s.read_window(w,&mut[0;16]).is_err());
 std::fs::rename(&path,&moved).unwrap();assert!(s.read_window(w,&mut[0;16]).is_err());
 std::fs::rename(&moved,&path).unwrap();drop(s);assert_eq!(q.used_bytes(),0);assert_eq!(std::fs::read(&path).unwrap(),b"foreign");
 assert!(q.reserve(&path,16).is_err());assert_eq!(q.used_bytes(),0);std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn same_quota_reuse_waits_for_the_last_duplicate_name_owner() {
 let _fork=crate::private_spool::test_fork::no_fork();
 let dir=directory("raw-name-quota");let path=dir.join("shared");
 let d=SourceDescriptor{extent:RenderExtent{width:1,height:1},identity:(71,9),encoding:pm_render_contract::SourceEncoding::LinearSrgb,element_type:ElementType::F32};
 let quota=RawDiskQuota::new(32);let disk=quota.reserve(&path,16).unwrap();
 let spool=ParentSpool::new(disk.clone(),d,1).unwrap();let id=inode(&spool.backing.as_ref().unwrap().file);
 drop(spool);assert!(fd_open(id));assert_eq!(quota.used_bytes(),16);
 assert!(ParentSpool::new(quota.reserve(&path,16).unwrap(),d,1).is_err());assert_eq!(quota.used_bytes(),16);
 let other=ParentSpool::new(quota.reserve(&dir.join("different"),16).unwrap(),d,1).unwrap();
 assert_eq!(quota.used_bytes(),32);drop(other);drop(disk);
 assert!(!fd_open(id));assert_eq!(quota.used_bytes(),0);
 let reused=ParentSpool::new(quota.reserve(&path,16).unwrap(),d,1).unwrap();
 assert_eq!(quota.used_bytes(),16);drop(reused);assert_eq!(quota.used_bytes(),0);
 assert_eq!(std::fs::read_dir(&dir).unwrap().count(),0);std::fs::remove_dir_all(dir).unwrap();
}
#[test]
fn actual_setlen_and_partial_write_errors_keep_last_duplicate_credit() {
 let _fork=crate::private_spool::test_fork::spawning();
 const CHILD:&str="PM_SPOOL_RACE_FSIZE_CHILD";
 if std::env::var_os(CHILD).is_none() {
  let status=std::process::Command::new(std::env::current_exe().unwrap())
   .args(["passes::raw_publication::spool::race_tests::actual_setlen_and_partial_write_errors_keep_last_duplicate_credit","--exact","--test-threads=1"])
   .env(CHILD,"1").status().unwrap();assert!(status.success());return;
 }
 use std::os::unix::fs::MetadataExt;
 let dir=directory("raw-real-errors");
 let descriptor=SourceDescriptor{extent:RenderExtent{width:1,height:1},identity:(71,9),encoding:pm_render_contract::SourceEncoding::LinearSrgb,element_type:ElementType::F32};
 let mut limit=libc::rlimit{rlim_cur:0,rlim_max:0};
 // Limits/signals apply only to this filtered child test process.
 unsafe {assert_eq!(libc::getrlimit(libc::RLIMIT_FSIZE,&mut limit),0);libc::signal(libc::SIGXFSZ,libc::SIG_IGN);}
 let zero=libc::rlimit{rlim_cur:0,rlim_max:limit.rlim_max};
 let q=RawDiskQuota::new(32);let path=dir.join("setlen");let disk=q.reserve(&path,16).unwrap();
 unsafe {assert_eq!(libc::setrlimit(libc::RLIMIT_FSIZE,&zero),0);}
 let result=ParentSpool::new(disk.clone(),descriptor,1);
 unsafe {assert_eq!(libc::setrlimit(libc::RLIMIT_FSIZE,&limit),0);}
 assert!(result.is_err());assert_eq!(q.used_bytes(),16);
 let held=std::fs::read_dir("/proc/self/fd").unwrap().filter_map(|e|e.ok()).find_map(|e| {
  let target=std::fs::read_link(e.path()).ok()?;
  let m=std::fs::metadata(e.path()).ok()?;
  (target.starts_with(dir.canonicalize().unwrap())&&m.is_file()&&m.nlink()==0).then_some((m.dev(),m.ino(),m.created().ok()))
 }).expect("failed set_len must still hold its real bound duplicate");
 assert_eq!(crate::private_spool::Backing::create(&path).err().unwrap().kind(),std::io::ErrorKind::AlreadyExists);
 drop(disk);assert!(!fd_open(held));assert_eq!(q.used_bytes(),0);
 drop(crate::private_spool::Backing::create(&path).unwrap());
 let path=dir.join("partial");let descriptor=SourceDescriptor{extent:RenderExtent{width:2,height:1},..descriptor};
 let disk=q.reserve(&path,32).unwrap();let mut spool=ParentSpool::new(disk.clone(),descriptor,2).unwrap();
 let id=inode(&spool.backing.as_ref().unwrap().file);let cap=libc::rlimit{rlim_cur:16,rlim_max:limit.rlim_max};
 unsafe {assert_eq!(libc::setrlimit(libc::RLIMIT_FSIZE,&cap),0);}
 let result=spool.write(SourceWindow{origin:[0,0],extent:descriptor.extent},&[1.;8]);
 unsafe {assert_eq!(libc::setrlimit(libc::RLIMIT_FSIZE,&limit),0);}
 assert!(result.is_err());assert_eq!(spool.next,0);assert!(spool.seal().is_err());
 assert_eq!(q.used_bytes(),32);drop(spool);assert!(fd_open(id));assert_eq!(q.used_bytes(),32);
 assert_eq!(crate::private_spool::Backing::create(&path).err().unwrap().kind(),std::io::ErrorKind::AlreadyExists);
 drop(disk);assert!(!fd_open(id));assert_eq!(q.used_bytes(),0);
 drop(crate::private_spool::Backing::create(&path).unwrap());assert_eq!(std::fs::read_dir(&dir).unwrap().count(),0);
 std::fs::remove_dir_all(dir).unwrap();
}
