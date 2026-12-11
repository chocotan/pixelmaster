use crate::export::{SourceDescriptor, SourceReader, SourceWindow};
use anyhow::{ensure, Context, Result};
use std::{
    fs::File,
    path::Path,
    sync::Arc,
    time::SystemTime,
};

#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom, Write};

/// Parent pre-reserves disk before run/replay. The ownership retains this lease
/// until its LAST real FD closes, including JobLease references after unlink.
pub trait RawDiskLease: Send + Sync {
    fn bind_file(&self, file:&File)->Result<()>;
    #[cfg(target_os="linux")]
    fn bind_name_lease(&self, name:Arc<dyn Send + Sync>)->Result<()>;
}
pub(super) struct SpoolOwnership {
    pub(super) backing: crate::private_spool::Backing,
    // Fields drop in order: close file before releasing retained disk credit.
    _disk: Option<Arc<dyn RawDiskLease>>,
}
impl SpoolOwnership {
    pub(super) fn discard(&self) {
        if self.backing.discard() { self.backing.cleanup(); }
    }
    fn check(&self) -> Result<()> {
        Ok(self.backing.check()?)
    }
}

/// Exclusive private spool. Only the bounded raster writer can mark it complete.
/// Reads use tight native F32 rows; the original reader may have arbitrary row stride.
pub struct F32Spool {
    // The lease keeps this fd alive after unlink, preventing old-inode reuse.
    pub(super) ownership: Arc<SpoolOwnership>,
    descriptor: SourceDescriptor,
    edge: u32,
    next: u64,
    complete: bool,
    modified: Option<SystemTime>,
}
impl F32Spool {
    #[cfg(test)]
    pub(super) fn create(path: &Path, descriptor: SourceDescriptor, edge: u32) -> Result<Self> {
        Self::create_with_disk(path,descriptor,edge,None)
    }
    pub(super) fn create_with_disk(path:&Path,descriptor:SourceDescriptor,edge:u32,disk:Option<Arc<dyn RawDiskLease>>)->Result<Self> {
        ensure!(
            cfg!(unix),
            "RAW private spool unsupported: no verified safe file identity/delete on this platform"
        );
        descriptor.validate()?;
        ensure!(
            descriptor.element_type == pm_render_contract::ElementType::F32
                && edge > 0
                && edge <= 1024,
            "spool requires bounded RGBA F32"
        );
        let backing = crate::private_spool::Backing::create(path)?;
        let spool = Self {
            ownership: Arc::new(SpoolOwnership {
                backing,
                _disk: disk,
            }),
            descriptor,
            edge,
            next: 0,
            complete: false,
            modified: None,
        };
        spool.ownership.check()?;
        if let Some(disk)=&spool.ownership._disk {
            #[cfg(target_os="linux")]
            disk.bind_name_lease(spool.ownership.backing.name_lease())?;
            disk.bind_file(&spool.ownership.backing.file)?;
        }
        spool.ownership.backing.file.set_len(
            descriptor
                .extent
                .pixels()
                .checked_mul(16)
                .context("spool size overflow")?,
        )?;
        Ok(spool)
    }
    /// Requested collision/guard name; on Linux the backing has no pathname.
    pub fn path(&self) -> &Path {
        self.ownership.backing.requested_path()
    }
    pub fn byte_len(&self) -> u64 {
        self.descriptor.extent.pixels() * 16
    }
    fn check_complete(&self) -> Result<()> {
        let valid = self.ownership.backing.file.metadata().is_ok_and(|m|
            m.len() == self.byte_len() && m.modified().ok() == self.modified);
        if !valid { self.ownership.discard(); }
        ensure!(valid, "RAW spool changed/short");
        Ok(())
    }
    pub(super) fn write_next(&mut self, window: SourceWindow, values: &[f32]) -> Result<()> {
        self.ownership.check()?;
        ensure!(!self.complete, "completed spool is immutable");
        let w = self.descriptor.extent.width;
        let h = self.descriptor.extent.height;
        let columns = u64::from(w.div_ceil(self.edge));
        let x = (self.next % columns) as u32 * self.edge;
        let y = (self.next / columns) as u32 * self.edge;
        ensure!(
            y < h
                && window.origin == [x, y]
                && window.extent.width == self.edge.min(w - x)
                && window.extent.height == self.edge.min(h - y),
            "spool ROI skipped/overlapping/out of order"
        );
        ensure!(
            values.len() * 4 == window.byte_len(self.descriptor)?
                && values.iter().all(|v| v.is_finite()),
            "spool ROI invalid F32 payload"
        );
        let bytes = bytemuck::cast_slice(values);
        // Only full-width windows are contiguous; narrow windows retain the source row stride.
        let row = if window.extent.width == w { bytes.len() } else { window.extent.width as usize * 16 };
        let file = &self.ownership.backing.file;
        for (dy, values) in bytes.chunks_exact(row).enumerate() {
            let offset = ((u64::from(y) + dy as u64) * u64::from(w) + u64::from(x)) * 16;
            #[cfg(unix)]
            file.write_all_at(values, offset)?;
            #[cfg(not(unix))]
            { let mut file = file; file.seek(SeekFrom::Start(offset))?; file.write_all(values)?; }
        }
        self.next += 1;
        self.ownership.check()
    }
    pub(super) fn seal(&mut self) -> Result<()> {
        self.ownership.check()?;
        ensure!(!self.complete, "completed spool is immutable");
        let e = self.descriptor.extent;
        ensure!(
            self.next
                == u64::from(e.width.div_ceil(self.edge)) * u64::from(e.height.div_ceil(self.edge)),
            "incomplete full-image spool coverage"
        );
        self.ownership.backing.file.sync_all()?;
        ensure!(
            self.ownership.backing.file.metadata()?.len() == self.byte_len(),
            "spool length changed"
        );
        self.modified = Some(self.ownership.backing.file.metadata()?.modified()?);
        self.complete = true;
        self.ownership.check()
    }
}
impl SourceReader for F32Spool {
    fn descriptor(&self) -> SourceDescriptor {
        self.descriptor
    }
    fn read_window(&mut self, window: SourceWindow, destination: &mut [u8]) -> Result<()> {
        self.ownership.check()?;
        ensure!(
            self.complete && destination.len() == window.byte_len(self.descriptor)?,
            "incomplete/discarded spool or bad read length"
        );
        self.check_complete()?;
        let row = if window.extent.width == self.descriptor.extent.width {
            destination.len()
        } else { window.extent.width as usize * 16 };
        let file = &self.ownership.backing.file;
        for (dy, output) in destination.chunks_exact_mut(row).enumerate() {
            let offset = ((u64::from(window.origin[1]) + dy as u64)
                * u64::from(self.descriptor.extent.width)
                + u64::from(window.origin[0]))
                * 16;
            #[cfg(unix)]
            file.read_exact_at(output, offset)?;
            #[cfg(not(unix))]
            { let mut file = file; file.seek(SeekFrom::Start(offset))?; file.read_exact(output)?; }
        }
        self.ownership.check()?;
        self.check_complete()
    }
}
impl Drop for F32Spool {
    fn drop(&mut self) {
        self.ownership.discard();
    }
}
