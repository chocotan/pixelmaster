use super::*;
#[path="support.rs"] mod support;
use support::*;
use crate::export::portrait_checkpoint::{CheckpointLedger,CheckpointMemory};
use std::{fs,sync::{Arc,Barrier,atomic::Ordering}};
#[test]
fn actual_stage_partial_short_replacement_and_barrier_drop_are_safe() {
 let _fork=crate::private_spool::test_fork::no_fork();
 let dir=directory("moisture_pyramid");let path=dir.join("private");let extent=pm_render_contract::RenderExtent{width:2,height:1};
 let ledger=Ledger::new();let memory=CheckpointMemory{spool_bytes:16,..Default::default()};ledger.reserve(&memory).unwrap();
 let lease=Arc::new(super::super::Reservation{ledger:ledger.clone(),memory,cleanup_failed:std::sync::atomic::AtomicBool::new(false)});
 let mut spool=PackedSpool::create(&path,PackedDescriptor {epoch:crate::export::moisture_pyramid::PyramidEpoch {
 prepared:crate::export::portrait_checkpoint::CheckpointEpoch {
 key:crate::passes::portrait_beauty::correction::CorrectionKey{source_id:7,source_revision:2,mask_revision:3,geometry_revision:4,repair_revision:0,canvas:[2,1]},
 analysis_revision:1,prepared_revision:1,mip_level:0,mip_revision:1,mip_extent:extent},working_revision:2,upstream_params:[1;32],upstream_arithmetic:[2;32]},level:super::super::PyramidLevel::Level0,extent},1,lease.clone()).unwrap();
 let id=inode(&spool.backing.file);*ledger.inode.lock().unwrap()=Some(id);
 let mut w=crate::export::SourceWindow{origin:[0,0],extent:pm_render_contract::RenderExtent{width:1,height:1}};
 assert!(spool.seal().is_err());assert!(ledger.used.load(Ordering::SeqCst)>0);
 spool.write_next(w,&[NativeYuv {words:[0x0123_4567,0x89ab]}]).unwrap();assert!(spool.seal().is_err());w.origin=[1,0];spool.write_next(w,&[NativeYuv {words:[0x0123_4567,0x89ab]}]).unwrap();spool.seal().unwrap();
 let mut out=[NativeYuv::default();1];spool.read(w,&mut out).unwrap();
 assert_eq!(out,[NativeYuv {words:[0x0123_4567,0x89ab]}]);
 assert!(fs::rename(&path,dir.join("extracted")).is_err());
 assert!(fs::hard_link(&path,dir.join("alias")).is_err());
 // Simulate a genuinely short backing, then repair its length: rejection must stick.
 spool.backing.file.set_len(1).unwrap();assert!(spool.read(w,&mut out).is_err());
 spool.backing.file.set_len(16).unwrap();assert!(spool.read(w,&mut out).is_err());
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
