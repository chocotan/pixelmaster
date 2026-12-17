use super::{ExportPoint, JobSnapshot, JobSnapshotCurrent};
use crate::export::{SourceDescriptor, SourceReader, SourceWindow};
use anyhow::Result;
use std::{cell::RefCell, sync::atomic::{AtomicBool, Ordering}};

/// Legacy factory interop: descriptor() keeps its TRUE identity, while a failed full
/// current check latches the factory's existing pre-submit cancellation barrier.
/// This adds material guards to SourceWindowFactory without changing S1 math/API.
pub(super) struct CheckedReader<'a, C> {
    pub source: &'a mut dyn SourceReader,
    pub current: &'a C,
    pub snapshot: &'a JobSnapshot,
    pub stop: &'a AtomicBool,
    error: RefCell<Option<String>>,
}
impl<'a, C: JobSnapshotCurrent> CheckedReader<'a, C> {
    pub fn new(source: &'a mut dyn SourceReader, current: &'a C, snapshot: &'a JobSnapshot,
        stop: &'a AtomicBool) -> Self { Self { source, current, snapshot, stop, error: RefCell::new(None) } }
    pub fn finish(&self, result: Result<()>) -> Result<()> {
        if let Some(error) = self.error.borrow_mut().take() { anyhow::bail!("{error}"); }
        result
    }
}
impl<C: JobSnapshotCurrent> SourceReader for CheckedReader<'_, C> {
    fn descriptor(&self) -> SourceDescriptor {
        if let Err(error) = self.current.check(self.snapshot, ExportPoint::BeforeSubmit) {
            self.stop.store(true, Ordering::Release);
            if self.error.borrow().is_none() { *self.error.borrow_mut() = Some(format!("{error:#}")); }
        }
        self.source.descriptor()
    }
    fn read_window(&mut self, window: SourceWindow, destination: &mut [u8]) -> Result<()> {
        self.current.check(self.snapshot, ExportPoint::BeforeGather)?;
        self.source.read_window(window, destination)?;
        self.current.check(self.snapshot, ExportPoint::AfterGather)
    }
}
