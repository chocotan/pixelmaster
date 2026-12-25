use super::{Lease, StreamEpoch};
use crate::export::{
    moisture_consumer::VerifiedReader, SourceDescriptor, SourceReader, SourceWindow,
};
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
    OriginalBytes,
    PreparedMasks,
    RgbBytes,
    /// Color plus the change marker, or real alpha in the surface scratch domain.
    SkinRgba,
    FloatRgba16,
    LinearRgba32,
    IntegerRgba32,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlaneDescriptor {
    pub image: usize,
    pub extent: RenderExtent,
    pub kind: PlaneKind,
}
impl PlaneDescriptor {
    pub fn bytes_per_pixel(&self) -> usize {
        match self.kind {
            PlaneKind::LinearRgba32 | PlaneKind::IntegerRgba32 => 16,
            PlaneKind::FloatRgba16 => 8,
            _ => 4,
        }
    }
}
/// Owned immutable private stage, with a separate last-reader disk lease.
pub(super) struct Spool {
    backing: crate::private_spool::Backing,
    pub descriptor: PlaneDescriptor,
    edge: u32,
    next: u64,
    modified: Option<SystemTime>,
    lease: Arc<Lease>,
}
impl Spool {
    pub fn create(
        path: &Path,
        descriptor: PlaneDescriptor,
        edge: u32,
        ledger: Arc<dyn super::CheckpointLedger>,
    ) -> Result<Self> {
        ensure!(
            cfg!(unix) && edge > 0,
            "private stage needs verified Unix ownership"
        );
        let lease = Lease::new(
            ledger,
            super::CheckpointMemory {
                spool_bytes: descriptor.extent.pixels() * descriptor.bytes_per_pixel() as u64,
                ..Default::default()
            },
        )?;
        let backing = crate::private_spool::Backing::create(path)?;
        let spool = Self {
            backing,
            descriptor,
            edge,
            next: 0,
            modified: None,
            lease,
        };
        spool.backing.file.set_len(spool.byte_len())?;
        Ok(spool)
    }
    fn byte_len(&self) -> u64 {
        self.descriptor.extent.pixels() * self.descriptor.bytes_per_pixel() as u64
    }
    pub fn write_next(&mut self, w: SourceWindow, bytes: &[u8]) -> Result<()> {
        self.backing.check()?;
        ensure!(self.modified.is_none(), "sealed stage is immutable");
        let e = self.descriptor.extent;
        let columns = u64::from(e.width.div_ceil(self.edge));
        let x = (self.next % columns) as u32 * self.edge;
        let y = (self.next / columns) as u32 * self.edge;
        ensure!(
            y < e.height
                && w.origin == [x, y]
                && w.extent
                    == RenderExtent {
                        width: self.edge.min(e.width - x),
                        height: self.edge.min(e.height - y)
                    }
                && bytes.len() as u64
                    == w.extent.pixels() * self.descriptor.bytes_per_pixel() as u64,
            "stage coverage/order/length mismatch"
        );
        if !matches!(
            self.descriptor.kind,
            PlaneKind::PreparedMasks | PlaneKind::SkinRgba | PlaneKind::FloatRgba16 | PlaneKind::LinearRgba32 | PlaneKind::IntegerRgba32
        ) {
            ensure!(
                bytes.chunks_exact(4).all(|p| p[3] == 0),
                "native byte reserved lane changed"
            );
        }
        let row = w.extent.width as usize * self.descriptor.bytes_per_pixel();
        for (dy, data) in bytes.chunks_exact(row).enumerate() {
            self.backing.file.seek(SeekFrom::Start(
                ((u64::from(y) + dy as u64) * u64::from(e.width) + u64::from(x))
                    * self.descriptor.bytes_per_pixel() as u64,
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
            "incomplete stage coverage"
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
        let bpp = self.descriptor.bytes_per_pixel();
        ensure!(
            d.len() == w.extent.pixels() as usize * bpp,
            "stage read length"
        );
        for (dy, row) in d
            .chunks_exact_mut(w.extent.width as usize * bpp)
            .enumerate()
        {
            self.backing.file.seek(SeekFrom::Start(
                ((u64::from(w.origin[1]) + dy as u64) * u64::from(self.descriptor.extent.width)
                    + u64::from(w.origin[0]))
                    * bpp as u64,
            ))?;
            self.backing.file.read_exact(row)?;
        }
        self.check()
    }
    pub fn bytes(&mut self, w: SourceWindow) -> Result<Vec<u8>> {
        let mut b = vec![0; w.extent.pixels() as usize * self.descriptor.bytes_per_pixel()];
        self.read(w, &mut b)?;
        Ok(b)
    }
    pub fn output(&mut self, epoch: &StreamEpoch) -> Result<OutputReader<'_>> {
        self.check()?;
        ensure!(
            self.descriptor.kind == PlaneKind::LinearRgba32,
            "not a complete linear stream output"
        );
        Ok(OutputReader {
            spool: self,
            descriptor: epoch.output_descriptor(),
        })
    }
}
impl Drop for Spool {
    fn drop(&mut self) {
        if !self.backing.cleanup() {
            self.lease.retain.store(true, Ordering::Release);
        }
    }
}

pub struct OutputReader<'a> {
    spool: &'a mut Spool,
    descriptor: SourceDescriptor,
}
impl OutputReader<'_> {
    /// Requested collision/guard name; on Linux this does not address the bytes.
    pub fn path(&self) -> &Path {
        self.spool.backing.requested_path()
    }
    pub fn max_window_pixels(&self) -> u64 {
        u64::from(self.spool.edge).pow(2)
    }
}
impl SourceReader for OutputReader<'_> {
    fn descriptor(&self) -> SourceDescriptor {
        self.descriptor
    }
    fn read_window(&mut self, w: SourceWindow, d: &mut [u8]) -> Result<()> {
        ensure!(
            w.extent.pixels() <= self.max_window_pixels(),
            "public output window exceeds owned host lease"
        );
        self.spool.read(w, d)
    }
}
impl VerifiedReader for OutputReader<'_> {
    fn verify(&self) -> Result<()> {
        self.spool.check()
    }
}

/// Private adapters only at the two genuine byte-source boundaries defined by 89/105/111.
pub(super) struct ByteBoundary<'a> {
    pub spool: &'a mut Spool,
    pub descriptor: SourceDescriptor,
}
impl SourceReader for ByteBoundary<'_> {
    fn descriptor(&self) -> SourceDescriptor {
        self.descriptor
    }
    fn read_window(&mut self, w: SourceWindow, d: &mut [u8]) -> Result<()> {
        ensure!(
            self.spool.descriptor.bytes_per_pixel() == 4,
            "not a byte source boundary"
        );
        self.spool.read(w, d)
    }
}
impl VerifiedReader for ByteBoundary<'_> {
    fn verify(&self) -> Result<()> {
        self.spool.check()
    }
}

#[cfg(all(test,target_os="linux"))]
#[path="../../../tests/spool_race_safe/portrait_stream.rs"]
mod race_tests;
