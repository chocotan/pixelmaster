use anyhow::Result;
use crate::export::portrait_checkpoint::{CheckpointLedger, CheckpointMemory};
use std::{fs, path::PathBuf, sync::{atomic::{AtomicU64, Ordering}, Mutex}};
use std::os::unix::fs::MetadataExt;
pub struct Ledger { pub used:AtomicU64, pub inode:Mutex<Option<(u64,u64,Option<std::time::SystemTime>)>> }
impl Ledger {pub fn new()->std::sync::Arc<Self>{std::sync::Arc::new(Self{used:AtomicU64::new(0),inode:Mutex::new(None)})}}
impl CheckpointLedger for Ledger {
 fn reserve(&self,m:&CheckpointMemory)->Result<()> {self.used.fetch_add(m.spool_bytes,Ordering::SeqCst);Ok(())}
 fn release(&self,m:&CheckpointMemory) {
  if let Some(inode)=*self.inode.lock().unwrap() {assert!(!fd_open(inode),"ledger released before its backing FD closed");}
  self.used.fetch_sub(m.spool_bytes,Ordering::SeqCst);
 }
}
pub fn inode(file:&fs::File)->(u64,u64,Option<std::time::SystemTime>){let m=file.metadata().unwrap();assert_eq!(m.nlink(),0);(m.dev(),m.ino(),m.created().ok())}
// Inodes can be reused immediately by another parallel test; birth time does not change on writes.
pub fn fd_open(inode:(u64,u64,Option<std::time::SystemTime>))->bool {fs::read_dir("/proc/self/fd").unwrap().any(|e|e.ok().and_then(|e|fs::metadata(e.path()).ok()).is_some_and(|m|(m.dev(),m.ino(),m.created().ok())==inode))}
pub fn directory(label:&str)->PathBuf {
 static NEXT:AtomicU64=AtomicU64::new(0);
 let root=std::env::var_os("PM_SPOOL_QA_ROOT").map(PathBuf::from).unwrap_or_else(||
  PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase3/spool-race-safe"));
 let p=root.join("six-cpu")
  .join(format!("{label}-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::SeqCst)));
 fs::create_dir_all(&p).unwrap();p
}
