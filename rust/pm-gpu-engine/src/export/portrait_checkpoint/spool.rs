use super::input::byte_len;
use crate::export::{SourceDescriptor, SourceReader, SourceWindow};
use anyhow::{ensure, Result};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
    time::SystemTime,
};

/// Exclusive native RGBA8 spool; only this module can write/seal. It becomes a
/// SourceReader only after complete raster coverage and sync_all succeeded.
pub struct ByteSpool {
    backing: crate::private_spool::Backing,
    descriptor: SourceDescriptor,
    edge: u32,
    next: u64,
    sealed: bool,
    modified: Option<SystemTime>,
    reservation: Option<std::sync::Arc<super::Reservation>>,
}
impl ByteSpool {
    pub(super) fn create(
        path: &Path,
        descriptor: SourceDescriptor,
        edge: u32,
        reservation: Option<std::sync::Arc<super::Reservation>>,
    ) -> Result<Self> {
        ensure!(cfg!(unix), "checkpoint private spool unsupported: no verified safe file identity/delete on this platform");
        ensure!(edge > 0 && edge <= 1024, "invalid spool tile edge");
        let full = SourceWindow {
            origin: [0, 0],
            extent: descriptor.extent,
        };
        let len = byte_len(full, descriptor)? as u64;
        let backing = crate::private_spool::Backing::create(path)?;
        let spool = Self {
            backing,
            descriptor,
            edge,
            next: 0,
            sealed: false,
            modified: None,
            reservation,
        };
        spool.backing.file.set_len(len)?;
        Ok(spool)
    }
    /// Requested collision/guard name; on Linux this does not address the bytes.
    pub fn path(&self) -> &Path {
        self.backing.requested_path()
    }
    pub fn byte_len(&self) -> u64 {
        self.descriptor.extent.pixels() * 4
    }
    pub(super) fn write_next(&mut self, window: SourceWindow, bytes: &[u8]) -> Result<()> {
        self.backing.check()?;
        ensure!(!self.sealed, "sealed checkpoint is immutable");
        let e = self.descriptor.extent;
        let columns = u64::from(e.width.div_ceil(self.edge));
        let x = (self.next % columns) as u32 * self.edge;
        let y = (self.next / columns) as u32 * self.edge;
        ensure!(
            y < e.height
                && window.origin == [x, y]
                && window.extent.width == self.edge.min(e.width - x)
                && window.extent.height == self.edge.min(e.height - y),
            "checkpoint skipped/overlapping/out-of-order tile"
        );
        ensure!(
            bytes.len() == byte_len(window, self.descriptor)?
                && bytes.chunks_exact(4).all(|p| p[3] == 0),
            "checkpoint RGBA8 quantization/reserved lane failure"
        );
        let row = window.extent.width as usize * 4;
        for (dy, data) in bytes.chunks_exact(row).enumerate() {
            self.backing.file.seek(SeekFrom::Start(
                ((u64::from(y) + dy as u64) * u64::from(e.width) + u64::from(x)) * 4,
            ))?;
            self.backing.file.write_all(data)?;
        }
        self.next += 1;
        Ok(())
    }
    pub(super) fn seal(&mut self) -> Result<()> {
        self.backing.check()?;
        let e = self.descriptor.extent;
        ensure!(
            !self.sealed
                && self.next
                    == u64::from(e.width.div_ceil(self.edge))
                        * u64::from(e.height.div_ceil(self.edge)),
            "checkpoint incomplete/previously sealed"
        );
        self.backing.file.sync_all()?;
        ensure!(
            self.backing.file.metadata()?.len() == self.byte_len(),
            "checkpoint size changed"
        );
        self.modified = Some(self.backing.file.metadata()?.modified()?);
        self.sealed = true;
        self.check()
    }
    pub(super) fn check(&self) -> Result<()> {
        self.backing.check()?;
        ensure!(self.sealed, "private spool unsealed");
        let valid = self.backing.file.metadata().is_ok_and(|m|
            m.len() == self.byte_len() && m.modified().ok() == self.modified);
        if !valid { self.backing.discard(); }
        ensure!(valid, "private spool unsealed/changed/short");
        Ok(())
    }
}
impl SourceReader for ByteSpool {
    fn descriptor(&self) -> SourceDescriptor {
        self.descriptor
    }
    fn read_window(&mut self, window: SourceWindow, destination: &mut [u8]) -> Result<()> {
        self.check()?;
        ensure!(
            destination.len() == byte_len(window, self.descriptor)?,
            "checkpoint read size mismatch"
        );
        let row = window.extent.width as usize * 4;
        for (dy, out) in destination.chunks_exact_mut(row).enumerate() {
            self.backing.file.seek(SeekFrom::Start(
                ((u64::from(window.origin[1]) + dy as u64)
                    * u64::from(self.descriptor.extent.width)
                    + u64::from(window.origin[0]))
                    * 4,
            ))?;
            self.backing.file.read_exact(out)?;
        }
        self.check()
    }
}
impl Drop for ByteSpool {
    fn drop(&mut self) {
        if !self.backing.cleanup() {
            if let Some(reservation) = &self.reservation {
                reservation
                    .cleanup_failed
                    .store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
}
#[cfg(test)]
pub(super) fn unverified_cleanup(file: &File, path: &Path) -> bool {
    let _ = (file, path);
    false
}

#[cfg(all(test,target_os="linux"))]
#[path="../../../tests/spool_race_safe/portrait_checkpoint.rs"]
mod race_tests;
