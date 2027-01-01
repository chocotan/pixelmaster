#[path = "backing.rs"]
mod backing;
use crate::export::portrait_checkpoint::{CheckpointLedger, CheckpointMemory};
use anyhow::Result;
pub use backing::{directory, fd_open, inode};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Mutex,
};

pub struct Ledger {
    pub used: AtomicU64,
    pub inode: Mutex<Option<(u64, u64, Option<std::time::SystemTime>)>>,
}
impl Ledger {
    pub fn new() -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            used: AtomicU64::new(0),
            inode: Mutex::new(None),
        })
    }
}
impl CheckpointLedger for Ledger {
    fn reserve(&self, m: &CheckpointMemory) -> Result<()> {
        self.used.fetch_add(m.spool_bytes, Ordering::SeqCst);
        Ok(())
    }
    fn release(&self, m: &CheckpointMemory) {
        if let Some(inode) = *self.inode.lock().unwrap() {
            assert!(
                !fd_open(inode),
                "ledger released before its backing FD closed"
            );
        }
        self.used.fetch_sub(m.spool_bytes, Ordering::SeqCst);
    }
}
