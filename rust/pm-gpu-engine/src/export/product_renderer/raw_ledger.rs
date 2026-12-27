//! Forward bounded export allocations to the existing RAW session's host AND disk owners.
use super::raster::private_path;
use crate::{export::portrait_checkpoint::{CheckpointLedger,CheckpointMemory},
    raw_publication::{RawHostBudget,RawHostReservation,RawPublicationBudget},
    aux::raw_denoise::image::RawDiskLease};
use anyhow::Result;
use std::{path::{Path,PathBuf},sync::{Arc,Mutex}};
struct DiskOwner {backing:Option<crate::private_spool::Backing>,lease:Option<Arc<dyn RawDiskLease>>}
impl Drop for DiskOwner {
    fn drop(&mut self) {
        let released=self.backing.as_ref().is_some_and(|backing|backing.cleanup());
        drop(self.backing.take());
        if released {drop(self.lease.take());}else if let Some(lease)=self.lease.take(){std::mem::forget(lease);}
    }
}
struct Entry {memory:CheckpointMemory,_host:RawHostReservation,_disk:Option<DiskOwner>}
pub struct RawExportLedger {
    host:RawHostBudget,disk:crate::raw_publication::RawDiskQuota,directory:PathBuf,
    active:Mutex<Vec<Entry>>,_metadata:RawHostReservation,
}
impl RawExportLedger {
    /// `budget` is the actual SDK SourceScope budget, retained by the accepted RAW
    /// original/replay/NN owners. No new host limit or independent disk counter is made.
    pub fn new(budget:&RawPublicationBudget,directory:&Path)->Result<Arc<Self>> {
        let directory=directory.canonicalize()?;
        let metadata=budget.host.reserve(65536)?;
        Ok(Arc::new(Self {host:budget.host.clone(),disk:budget.disk.clone(),directory,
            active:Mutex::new(vec![]),_metadata:metadata}))
    }
    pub fn host_used_bytes(&self)->u64 {self.host.used_bytes()}
    pub fn host_peak_bytes(&self)->u64 {self.host.peak_bytes()}
    pub fn disk_used_bytes(&self)->u64 {self.disk.used_bytes()}
    pub fn disk_peak_bytes(&self)->u64 {self.disk.peak_bytes()}
}
impl CheckpointLedger for RawExportLedger {
    fn reserve(&self,m:&CheckpointMemory)->Result<()> {
        let mut active=self.active.lock().map_err(|_|anyhow::anyhow!("RAW export ledger poisoned"))?;
        let host=self.host.reserve(m.host_bytes)?;
        let disk=if m.spool_bytes>0 {
            let path=private_path(&self.directory,"quota");
            let lease=self.disk.reserve_spool(&path,m.spool_bytes)?;
            let backing=crate::private_spool::Backing::create(&path)?;
            let owner=DiskOwner {backing:Some(backing),lease:Some(lease)};
            #[cfg(any(target_os="linux", target_os="windows", target_os="macos"))]
            owner.lease.as_ref().unwrap().bind_name_lease(owner.backing.as_ref().unwrap().name_lease())?;
            owner.lease.as_ref().unwrap().bind_file(&owner.backing.as_ref().unwrap().file)?;Some(owner)
        }else{None};
        active.push(Entry {memory:m.clone(),_host:host,_disk:disk});Ok(())
    }
    fn release(&self,m:&CheckpointMemory) {
        let mut active=self.active.lock().unwrap_or_else(|p|p.into_inner());
        let index=active.iter().rposition(|e|e.memory==*m).expect("RAW export released a missing allocation");
        drop(active.swap_remove(index));
    }
}
impl Drop for RawExportLedger {
    fn drop(&mut self) {
        // Outstanding entries mean a private owner's cleanup failed; keep their original
        // RAW quota and host ownership charged instead of crediting an unknown live file.
        for entry in self.active.get_mut().unwrap_or_else(|p|p.into_inner()).drain(..){std::mem::forget(entry);}
    }
}
#[cfg(test)]mod tests {
    use super::*;
    use super::super::Reservation;
    #[test]fn unrelated_raw_runtime_and_export_use_one_actual_host_and_disk_budget()->Result<()> {
        let directory=std::env::current_dir()?.join(format!(".raw-export-ledger-{}",std::process::id()));std::fs::create_dir(&directory)?;
        let budget=RawPublicationBudget {host:RawHostBudget::new(65536+129),disk:crate::raw_publication::RawDiskQuota::new(128)};
        let runtime=budget.host.reserve(128)?;let ledger=RawExportLedger::new(&budget,&directory)?;
        let one=Reservation::new(ledger.clone(),CheckpointMemory {host_bytes:1,spool_bytes:128,..Default::default()})?;
        assert!(Reservation::new(ledger.clone(),CheckpointMemory {host_bytes:1,..Default::default()}).is_err());
        assert!(budget.disk.reserve_spool(&directory.join("unrelated"),1).is_err());
        drop(one);assert_eq!(budget.disk.used_bytes(),0);assert_eq!(budget.host.used_bytes(),65536+128);
        drop(ledger);drop(runtime);assert_eq!(budget.host.used_bytes(),0);assert_eq!(std::fs::read_dir(&directory)?.count(),0);std::fs::remove_dir(directory)?;Ok(())
    }
}
