#[path = "planning.rs"]
mod planning;
use super::engine;
use anyhow::{ensure, Result};
use engine::export::{
    moisture_pyramid::PyramidEpoch,
    portrait_checkpoint::{CheckpointLedger, CheckpointMemory},
    SourceDescriptor, SourceReader, SourceWindow,
};
pub use planning::{epoch, plan};
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::Mutex,
};

pub fn root() -> PathBuf {
    std::env::var_os("PM_MOISTURE_PYRAMID_QA")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase3/moisture-pyramid")
        })
}
#[derive(Default)]
pub struct Ledger {
    pub state: Mutex<(u64, u64)>,
    pub limits: Mutex<(u64, u64)>,
}
impl Ledger {
    pub fn unlimited() -> Self {
        Self {
            state: Mutex::new((0, 0)),
            limits: Mutex::new((u64::MAX, u64::MAX)),
        }
    }
}
impl CheckpointLedger for Ledger {
    fn reserve(&self, m: &CheckpointMemory) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        let limits = *self.limits.lock().unwrap();
        ensure!(
            m.host_bytes <= limits.0.saturating_sub(state.0)
                && m.spool_bytes <= limits.1.saturating_sub(state.1),
            "injected shared ledger host/disk OOM"
        );
        state.0 += m.host_bytes;
        state.1 += m.spool_bytes;
        Ok(())
    }
    fn release(&self, m: &CheckpointMemory) {
        let mut state = self.state.lock().unwrap();
        state.0 -= m.host_bytes;
        state.1 -= m.spool_bytes;
    }
}
pub struct FileSource {
    pub file: File,
    pub descriptor: SourceDescriptor,
    pub reads: u64,
    pub max_pixels: u64,
    pub fail_after: Option<u64>,
    pub revise_after: Option<u64>,
}
impl FileSource {
    pub fn new(path: &Path, e: &PyramidEpoch) -> Self {
        Self {
            file: File::open(path).unwrap(),
            descriptor: e.working_descriptor(),
            reads: 0,
            max_pixels: 0,
            fail_after: None,
            revise_after: None,
        }
    }
}
impl SourceReader for FileSource {
    fn descriptor(&self) -> SourceDescriptor {
        self.descriptor
    }
    fn read_window(&mut self, w: SourceWindow, d: &mut [u8]) -> Result<()> {
        self.reads += 1;
        ensure!(
            self.fail_after != Some(self.reads),
            "injected working IO failure"
        );
        self.max_pixels = self.max_pixels.max(w.extent.pixels());
        w.validate(self.descriptor.extent)?;
        ensure!(
            d.len() == w.extent.pixels() as usize * 4,
            "test source size"
        );
        for (dy, row) in d.chunks_exact_mut(w.extent.width as usize * 4).enumerate() {
            self.file.seek(SeekFrom::Start(
                ((u64::from(w.origin[1]) + dy as u64) * u64::from(self.descriptor.extent.width)
                    + u64::from(w.origin[0]))
                    * 4,
            ))?;
            self.file.read_exact(row)?;
        }
        if self.revise_after == Some(self.reads) {
            self.descriptor.identity.1 += 1;
        }
        Ok(())
    }
}
pub fn directory(path: &Path) -> PathBuf {
    fs::create_dir_all(path).unwrap();
    assert!(
        fs::read_dir(path).unwrap().next().is_none(),
        "private test directory contains old files: {}",
        path.display()
    );
    path.to_owned()
}
