use super::{ConsumerEpoch, Reservation};
use crate::export::{SourceDescriptor, SourceReader, SourceWindow};
use anyhow::{ensure, Result};
use pm_render_contract::RenderExtent;
use std::{
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
    sync::{atomic::Ordering, Arc},
    time::SystemTime,
};
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlaneKind {
    PackedYuv,
    Codes,
    WorkingRgba8,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlaneDescriptor {
    pub image: usize,
    pub extent: RenderExtent,
    pub kind: PlaneKind,
}
impl PlaneDescriptor {
    pub fn words(&self) -> u32 {
        if self.kind == PlaneKind::PackedYuv {
            2
        } else {
            1
        }
    }
}
pub(super) struct PlaneSpool {
    backing: crate::private_spool::Backing,
    descriptor: PlaneDescriptor,
    edge: u32,
    next: u64,
    modified: Option<SystemTime>,
    reservation: Arc<Reservation>,
}
impl PlaneSpool {
    pub fn create(
        path: &Path,
        descriptor: PlaneDescriptor,
        edge: u32,
        reservation: Arc<Reservation>,
    ) -> Result<Self> {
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
    fn byte_len(&self) -> u64 {
        self.descriptor.extent.pixels() * u64::from(self.descriptor.words()) * 4
    }
    pub fn write_next(&mut self, core: SourceWindow, bytes: &[u8]) -> Result<()> {
        self.backing.check()?;
        ensure!(
            self.modified.is_none(),
            "sealed consumer plane is immutable"
        );
        let e = self.descriptor.extent;
        let cols = u64::from(e.width.div_ceil(self.edge));
        let [x, y] = [
            (self.next % cols) as u32 * self.edge,
            (self.next / cols) as u32 * self.edge,
        ];
        ensure!(
            y < e.height
                && core.origin == [x, y]
                && core.extent
                    == RenderExtent {
                        width: self.edge.min(e.width - x),
                        height: self.edge.min(e.height - y)
                    }
                && bytes.len() as u64
                    == core.extent.pixels() * u64::from(self.descriptor.words()) * 4,
            "consumer plane coverage/length failure"
        );
        match self.descriptor.kind {
            PlaneKind::PackedYuv => ensure!(
                bytes.chunks_exact(8).all(|p| p[6] == 0 && p[7] == 0),
                "packed reserved lane changed"
            ),
            PlaneKind::Codes => ensure!(
                bytes.chunks_exact(4).all(|p| p[3] == 0),
                "consumer reserved code lane changed"
            ),
            PlaneKind::WorkingRgba8 => ensure!(
                bytes.chunks_exact(4).all(|p| matches!(p[3], 0 | 255)),
                "invalid moisture working write marker"
            ),
        }
        let row = core.extent.width as usize * self.descriptor.words() as usize * 4;
        for (dy, data) in bytes.chunks_exact(row).enumerate() {
            self.backing.file.seek(SeekFrom::Start(
                ((u64::from(y) + dy as u64) * u64::from(e.width) + u64::from(x))
                    * u64::from(self.descriptor.words())
                    * 4,
            ))?;
            self.backing.file.write_all(data)?;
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
            "incomplete consumer plane"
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
    pub fn read(&mut self, w: SourceWindow, d: &mut [u8]) -> Result<()> {
        self.check()?;
        w.validate_bounds(self.descriptor.extent)?;
        let bpp = u64::from(self.descriptor.words()) * 4;
        ensure!(
            d.len() as u64 == w.extent.pixels() * bpp,
            "consumer plane read length"
        );
        for (dy, row) in d
            .chunks_exact_mut(w.extent.width as usize * bpp as usize)
            .enumerate()
        {
            self.backing.file.seek(SeekFrom::Start(
                ((u64::from(w.origin[1]) + dy as u64) * u64::from(self.descriptor.extent.width)
                    + u64::from(w.origin[0]))
                    * bpp,
            ))?;
            self.backing.file.read_exact(row)?;
        }
        self.check()
    }
    pub fn reader(&mut self) -> PlaneReader<'_> {
        PlaneReader { spool: self }
    }
    pub fn working(&mut self, epoch: &ConsumerEpoch) -> Result<WorkingReader<'_>> {
        self.check()?;
        ensure!(
            self.descriptor.kind == PlaneKind::WorkingRgba8,
            "not a finished moisture working plane"
        );
        Ok(WorkingReader {
            descriptor: epoch.output_descriptor(),
            spool: self,
        })
    }
}
pub struct PlaneReader<'a> {
    spool: &'a mut PlaneSpool,
}
impl PlaneReader<'_> {
    pub fn descriptor(&self) -> &PlaneDescriptor {
        &self.spool.descriptor
    }
    /// Requested collision/guard name; on Linux this does not address the bytes.
    pub fn path(&self) -> &Path {
        self.spool.backing.requested_path()
    }
    pub fn max_window_pixels(&self) -> u64 {
        u64::from(self.spool.edge).pow(2)
    }
    pub fn read_window(&mut self, w: SourceWindow, d: &mut [u8]) -> Result<()> {
        ensure!(
            w.extent.pixels() <= self.max_window_pixels(),
            "public consumer plane window exceeds retained host reservation"
        );
        self.spool.read(w, d)
    }
}
/// After sealing, public consumers get reserved zero. Ordered S3 retains its write marker.
pub struct WorkingReader<'a> {
    descriptor: SourceDescriptor,
    spool: &'a mut PlaneSpool,
}
impl WorkingReader<'_> {
    /// Requested collision/guard name; on Linux this does not address the bytes.
    pub fn path(&self) -> &Path {
        self.spool.backing.requested_path()
    }
    pub fn max_window_pixels(&self) -> u64 {
        u64::from(self.spool.edge).pow(2)
    }
}
impl SourceReader for WorkingReader<'_> {
    fn descriptor(&self) -> SourceDescriptor {
        self.descriptor
    }
    fn read_window(&mut self, w: SourceWindow, d: &mut [u8]) -> Result<()> {
        ensure!(
            w.extent.pixels() <= self.max_window_pixels(),
            "published working window exceeds retained host reservation"
        );
        self.spool.read(w, d)
    }
}
impl super::VerifiedReader for WorkingReader<'_> {
    fn verify(&self) -> Result<()> {
        self.spool.check()
    }
}
impl Drop for PlaneSpool {
    fn drop(&mut self) {
        if !self.backing.cleanup() {
            self.reservation
                .cleanup_failed
                .store(true, Ordering::Relaxed);
        }
    }
}

#[cfg(all(test,target_os="linux"))]
#[path="../../../tests/spool_race_safe/moisture_consumer.rs"]
mod race_tests;
