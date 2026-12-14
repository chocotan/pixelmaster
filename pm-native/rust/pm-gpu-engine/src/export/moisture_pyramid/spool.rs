use super::{NativeYuv, PyramidEpoch, PyramidLevel, Reservation};
use crate::export::SourceWindow;
use anyhow::{ensure, Result};
use pm_render_contract::RenderExtent;
use std::{
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
    sync::{atomic::Ordering, Arc},
    time::SystemTime,
};

/// Packed two-u32 i16 YUV descriptor. Deliberately cannot become SourceDescriptor.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PackedDescriptor {
    pub epoch: PyramidEpoch,
    pub level: PyramidLevel,
    pub extent: RenderExtent,
}
pub(super) struct PackedSpool {
    backing: crate::private_spool::Backing,
    descriptor: PackedDescriptor,
    edge: u32,
    next: u64,
    modified: Option<SystemTime>,
    reservation: Arc<Reservation>,
}
impl PackedSpool {
    pub fn create(
        path: &Path,
        descriptor: PackedDescriptor,
        edge: u32,
        reservation: Arc<Reservation>,
    ) -> Result<Self> {
        ensure!(
            cfg!(unix),
            "packed private spool unsupported: no verified file ownership on this platform"
        );
        ensure!(edge > 0 && edge <= 1024, "invalid packed spool edge");
        let backing = crate::private_spool::Backing::create(path)?;
        let spool = Self {
            backing,
            descriptor,
            edge,
            next: 0,
            modified: None,
            reservation,
        };
        spool.backing.file.set_len(spool.byte_len())?;
        Ok(spool)
    }
    pub fn extent(&self) -> RenderExtent {
        self.descriptor.extent
    }
    fn byte_len(&self) -> u64 {
        self.descriptor.extent.pixels() * 8
    }
    pub fn write_next(&mut self, core: SourceWindow, data: &[NativeYuv]) -> Result<()> {
        self.backing.check()?;
        ensure!(self.modified.is_none(), "sealed packed level is immutable");
        let e = self.descriptor.extent;
        let cols = u64::from(e.width.div_ceil(self.edge));
        let x = (self.next % cols) as u32 * self.edge;
        let y = (self.next / cols) as u32 * self.edge;
        ensure!(
            y < e.height
                && core.origin == [x, y]
                && core.extent
                    == RenderExtent {
                        width: self.edge.min(e.width - x),
                        height: self.edge.min(e.height - y)
                    }
                && data.len() == core.extent.pixels() as usize
                && data.iter().all(|p| p.words[1] <= 65535),
            "packed tile coverage/length/reserved bits"
        );
        for (dy, row) in data.chunks_exact(core.extent.width as usize).enumerate() {
            self.backing.file.seek(SeekFrom::Start(
                ((u64::from(y) + dy as u64) * u64::from(e.width) + u64::from(x)) * 8,
            ))?;
            self.backing.file.write_all(bytemuck::cast_slice(row))?;
        }
        self.next += 1;
        Ok(())
    }
    pub fn seal(&mut self) -> Result<()> {
        self.backing.check()?;
        let e = self.descriptor.extent;
        ensure!(
            self.modified.is_none()
                && self.next
                    == u64::from(e.width.div_ceil(self.edge))
                        * u64::from(e.height.div_ceil(self.edge)),
            "incomplete packed level"
        );
        self.backing.file.sync_all()?;
        self.modified = Some(self.backing.file.metadata()?.modified()?);
        self.check()
    }
    pub fn check(&self) -> Result<()> {
        self.backing.check()?;
        ensure!(self.modified.is_some(), "private spool unsealed");
        let valid = self.backing.file.metadata().is_ok_and(|m|
            m.len() == self.byte_len() && m.modified().ok() == self.modified);
        if !valid { self.backing.discard(); }
        ensure!(valid, "private spool unsealed/changed/short");
        Ok(())
    }
    pub fn read(&mut self, window: SourceWindow, destination: &mut [NativeYuv]) -> Result<()> {
        self.check()?;
        window.validate_bounds(self.descriptor.extent)?;
        ensure!(
            destination.len() == window.extent.pixels() as usize,
            "packed window length mismatch"
        );
        for (dy, row) in destination
            .chunks_exact_mut(window.extent.width as usize)
            .enumerate()
        {
            self.backing.file.seek(SeekFrom::Start(
                ((u64::from(window.origin[1]) + dy as u64)
                    * u64::from(self.descriptor.extent.width)
                    + u64::from(window.origin[0]))
                    * 8,
            ))?;
            self.backing.file.read_exact(bytemuck::cast_slice_mut(row))?;
        }
        self.check()
    }
}
/// Borrowed readonly packed reader, available only after ALL five levels are sealed.
pub struct PackedLevelReader<'a> {
    pub(super) spool: &'a mut PackedSpool,
}
impl PackedLevelReader<'_> {
    pub fn descriptor(&self) -> &PackedDescriptor {
        &self.spool.descriptor
    }
    /// Requested collision/guard name; on Linux this does not address the bytes.
    pub fn path(&self) -> &Path {
        self.spool.backing.requested_path()
    }
    pub fn read_window(
        &mut self,
        window: SourceWindow,
        destination: &mut [NativeYuv],
    ) -> Result<()> {
        self.spool.read(window, destination)
    }
}
impl Drop for PackedSpool {
    fn drop(&mut self) {
        if !self.backing.cleanup() {
            self.reservation
                .cleanup_failed
                .store(true, Ordering::Relaxed);
        }
    }
}

#[cfg(all(test,target_os="linux"))]
#[path="../../../tests/spool_race_safe/moisture_pyramid.rs"]
mod race_tests;
