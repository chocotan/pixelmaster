//! Parent-owned disk quota. Lease is retained by the LAST private spool FD owner.
use crate::aux::raw_denoise::image::RawDiskLease;
use anyhow::{ensure,Result};
use std::{fs::File,path::{Path,PathBuf},sync::{Arc,Mutex}};
#[derive(Clone)]
pub struct RawDiskQuota(Arc<Mutex<Usage>>);
struct Usage {
    limit: u64,
    used: u64,
    peak: u64,
    external: Option<Arc<dyn pm_render_contract::gpu_budget::ExternalDiskBudget>>,
}
pub(super) struct DiskReservation {
    quota: RawDiskQuota,
    bytes: u64,
    path: PathBuf,
    file: Mutex<Option<File>>,
    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
    name: Mutex<Option<Arc<dyn Send + Sync>>>,
    external_lease: Mutex<Option<Box<dyn Send + Sync>>>,
}
impl RawDiskQuota {
    pub fn new(limit: u64) -> Self {
        Self::new_with_external(limit, None)
    }
    pub fn new_with_external(
        limit: u64,
        external: Option<Arc<dyn pm_render_contract::gpu_budget::ExternalDiskBudget>>,
    ) -> Self {
        Self(Arc::new(Mutex::new(Usage {
            limit,
            used: 0,
            peak: 0,
            external,
        })))
    }
    pub fn attach_external(
        &self,
        external: Arc<dyn pm_render_contract::gpu_budget::ExternalDiskBudget>,
    ) {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).external = Some(external);
    }
    pub fn used_bytes(&self)->u64 {self.0.lock().unwrap_or_else(|p|p.into_inner()).used}
    pub fn peak_bytes(&self)->u64 {self.0.lock().unwrap_or_else(|p|p.into_inner()).peak}
    pub fn reserve_spool(&self,path:&Path,bytes:u64)->Result<Arc<dyn RawDiskLease>> {
        Ok(self.reserve(path,bytes)?)
    }
    pub(super) fn reserve(&self,path:&Path,bytes:u64)->Result<Arc<DiskReservation>> {
        ensure!(cfg!(any(unix, target_os = "windows")),"RAW disk quota requires verified file identity");
        let external = {
            let u = self.0.lock().unwrap_or_else(|p| p.into_inner());
            ensure!(bytes <= u.limit.saturating_sub(u.used), "RAW retained disk quota exceeded");
            u.external.clone()
        };
        let external_lease = if bytes > 0 {
            if let Some(ext) = external {
                Some(
                    ext.try_reserve_spool(bytes, &path.display().to_string())
                        .map_err(|reason| anyhow::anyhow!("RAW disk quota external global spool rejected: {reason}"))?,
                )
            } else {
                None
            }
        } else {
            None
        };
        let mut u=self.0.lock().unwrap_or_else(|p|p.into_inner());
        ensure!(bytes<=u.limit.saturating_sub(u.used),"RAW retained disk quota exceeded");
        ensure!(matches!(std::fs::symlink_metadata(path),Err(e) if e.kind()==std::io::ErrorKind::NotFound),"RAW spool path must be exclusive and unused");
        u.used+=bytes;u.peak=u.peak.max(u.used);
        Ok(Arc::new(DiskReservation{quota:self.clone(),bytes,path:path.to_owned(),file:Mutex::new(None),
            #[cfg(any(target_os="linux", target_os="windows", target_os="macos"))] name:Mutex::new(None),
            external_lease: Mutex::new(external_lease)}))
    }
}
impl DiskReservation {pub(super) fn path(&self)->&Path {&self.path}}
impl RawDiskLease for DiskReservation {
    #[cfg(any(target_os="linux", target_os="windows", target_os="macos"))]
    fn bind_name_lease(&self,name:Arc<dyn Send + Sync>)->Result<()> {
        let mut binding=self.name.lock().unwrap_or_else(|p|p.into_inner());
        ensure!(binding.is_none(),"RAW disk name lease already bound");
        *binding=Some(name);Ok(())
    }
    fn bind_file(&self,file:&File)->Result<()> {
        #[cfg(any(target_os="linux", target_os="windows", target_os="macos"))]
        ensure!(self.name.lock().unwrap_or_else(|p|p.into_inner()).is_some(),"RAW disk FD requires retained name lease");
        let mut binding=self.file.lock().unwrap_or_else(|p|p.into_inner());
        ensure!(binding.is_none(),"RAW disk lease already bound");
        *binding=Some(file.try_clone()?);
        #[cfg(unix)] {
            use std::os::unix::fs::MetadataExt;
            ensure!(file.metadata()?.nlink()==0,"RAW quota requires anonymous backing");
        }
        #[cfg(target_os="windows")] {
            crate::private_spool::windows_private_file(file)?;
        }
        Ok(())
    }
}
impl Drop for DiskReservation {
    fn drop(&mut self) {
        let file=self.file.get_mut().unwrap_or_else(|p|p.into_inner()).take();
        #[cfg(unix)] let released={
            use std::os::unix::fs::MetadataExt;
            match &file {
                Some(file)=>file.metadata().is_ok_and(|m|m.nlink()==0),
                // No bound FD means no allocated backing; foreign guard names are never ours.
                None=>true,
            }
        };
        #[cfg(target_os="windows")] let released={
            match &file {
                // Handle opened with FILE_FLAG_DELETE_ON_CLOSE releases disk when dropped below.
                Some(file)=>crate::private_spool::windows_private_file(file).is_ok(),
                // No bound handle means no allocated backing, regardless of a foreign collision.
                None=>true,
            }
        };
        #[cfg(not(any(unix, target_os="windows")))] let released=false;
        drop(file);
        #[cfg(any(target_os="linux", target_os="windows", target_os="macos"))]
        drop(self.name.get_mut().unwrap_or_else(|p|p.into_inner()).take());
        let ext_lease = self.external_lease.get_mut().unwrap_or_else(|p| p.into_inner()).take();
        if released {
            self.quota.0.lock().unwrap_or_else(|p| p.into_inner()).used -= self.bytes;
            drop(ext_lease);
        } else if let Some(leak) = ext_lease {
            std::mem::forget(leak);
        }
    }
}
#[cfg(test)] mod tests {
    use super::*;
    #[test] fn one_spool_refuses_replay_and_two_spools_retain_the_accepted_charge()->Result<()> {
        let p=std::env::current_dir()?.join(format!(".quota-test-{}",std::process::id()));
        let q=RawDiskQuota::new(32);let a=q.reserve(&p,16)?;
        let b=q.reserve(&p.with_extension("b"),16)?;
        assert!(q.reserve(&p.with_extension("c"),1).is_err());
        drop(b);assert_eq!(q.used_bytes(),16);drop(a);assert_eq!(q.used_bytes(),0);
        let q=RawDiskQuota::new(16);let a=q.reserve(&p,16)?;
        assert!(q.reserve(&p.with_extension("replay"),16).is_err());drop(a);Ok(())
    }
}
