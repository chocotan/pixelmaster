use super::*;
#[path="support.rs"] mod support;
use support::*;
use crate::export::portrait_checkpoint::{CheckpointLedger,CheckpointMemory};
use std::{fs,sync::{Arc,Barrier,atomic::Ordering}};
#[test]
fn actual_stage_partial_short_replacement_and_barrier_drop_are_safe() {
 let _fork=crate::private_spool::test_fork::no_fork();
 let dir=directory("portrait_checkpoint");let path=dir.join("private");let extent=pm_render_contract::RenderExtent{width:2,height:1};
 let ledger=Ledger::new();let memory=CheckpointMemory{spool_bytes:8,..Default::default()};ledger.reserve(&memory).unwrap();
 let lease=Arc::new(super::super::Reservation{ledger:ledger.clone(),memory,cleanup_failed:std::sync::atomic::AtomicBool::new(false)});
 let mut spool=ByteSpool::create(&path,crate::export::SourceDescriptor {extent,identity:(7,2),encoding:pm_render_contract::SourceEncoding::GammaSrgb,element_type:pm_render_contract::ElementType::U8},1,Some(lease.clone())).unwrap();
 let id=inode(&spool.backing.file);*ledger.inode.lock().unwrap()=Some(id);
 let mut w=crate::export::SourceWindow{origin:[0,0],extent:pm_render_contract::RenderExtent{width:1,height:1}};
 assert!(spool.seal().is_err());assert!(ledger.used.load(Ordering::SeqCst)>0);
 spool.write_next(w,&[1,2,3,0]).unwrap();assert!(spool.seal().is_err());w.origin=[1,0];spool.write_next(w,&[1,2,3,0]).unwrap();spool.seal().unwrap();
 let mut out=[0;4];spool.read_window(w,&mut out).unwrap();
 assert_eq!(out,[1,2,3,0]);
 assert!(fs::rename(&path,dir.join("extracted")).is_err());
 assert!(fs::hard_link(&path,dir.join("alias")).is_err());
 // Simulate a genuinely short backing, then repair its length: rejection must stick.
 spool.backing.file.set_len(1).unwrap();assert!(spool.read_window(w,&mut out).is_err());
 spool.backing.file.set_len(8).unwrap();assert!(spool.read_window(w,&mut out).is_err());
 let other=dir.join("other");let moved=dir.join("moved");let barrier=Barrier::new(2);
 std::thread::scope(|scope| {
  scope.spawn(|| {fs::write(&path,b"foreign A").unwrap();fs::write(&other,b"foreign B").unwrap();barrier.wait();
   for _ in 0..64 {fs::rename(&path,&moved).unwrap();fs::rename(&other,&path).unwrap();fs::rename(&moved,&other).unwrap();}
  });
  barrier.wait();drop(spool);
 });
 assert!(!fd_open(id));
 drop(lease);
 assert_eq!(ledger.used.load(Ordering::SeqCst),0);
 let mut bytes=[fs::read(&path).unwrap(),fs::read(&other).unwrap()];bytes.sort();assert_eq!(bytes,[b"foreign A".to_vec(),b"foreign B".to_vec()]);
 fs::remove_dir_all(dir).unwrap();
}
