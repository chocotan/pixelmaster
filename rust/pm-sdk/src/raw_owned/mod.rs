//! Owned RAW caller. SDK gathers immutable inputs; development/blending stays on GPU.
mod snapshot;
mod guard;
mod input;
mod publication;
use input::build_input;
pub(crate) use publication::ensure;
#[cfg(test)]
mod tests;

use crate::{AdjustParams, Backend, Session};
use anyhow::{anyhow, ensure, Context, Result};
use guard::{FilePin, Guard, Inputs};
use pm_ai::denoise::RawNindDenoise;
use pm_engine::{backend::raw_owned::*, DecodedImage};
use pm_render_contract::{
    AiTransaction, AiTransform, BayerMetadata, ElementType, MappingDescriptor, MappingRole,
    TensorModel,
};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

const HOST_LIMIT_BYTES: u64 = 3 * 1024 * 1024 * 1024;

pub(crate) struct State {
    budget: RawPublicationBudget,
    directory: Option<Arc<tempfile::TempDir>>,
    original: Option<Arc<DecodedImage>>,
    original_readers: Vec<(
        std::sync::Weak<DecodedImage>,
        std::sync::Weak<Mutex<Box<dyn SourceReader + Send>>>,
    )>,
    loaded_model: Option<Arc<LoadedModel>>,
    input: Option<Arc<Input>>,
    accepted: Option<Accepted>,
    replay: Vec<Accepted>,
    proxy_cache: Option<Box<dyn std::any::Any + Send + Sync>>,
    sequence: u64,
    next_request: u64,
    pub(super) xtrans_active: bool,
}
impl Default for State {
    fn default() -> Self {
        Self {
            // Caller-wide limits, not invented model memory or another GPU pool.
            budget: RawPublicationBudget {
                host: RawHostBudget::new(HOST_LIMIT_BYTES),
                disk: RawDiskQuota::new(16 * 1024 * 1024 * 1024),
            },
            directory: None,
            original: None,
            original_readers: Vec::new(),
            loaded_model: None,
            input: None,
            accepted: None,
            replay: Vec::new(),
            proxy_cache: None,
            sequence: 0,
            next_request: 1,
            xtrans_active: false,
        }
    }
}
impl State {
    pub(crate) fn attach_external_disk_budget(
        &self,
        external: Arc<dyn pm_render_contract::gpu_budget::ExternalDiskBudget>,
    ) {
        self.budget.disk.attach_external(external);
    }
    /// Truly unload any idle CUDA/CPU RawNIND ORT session before bounded export.
    /// Bounded export only reads sealed F32 spools and never runs NN; dropping the ORT session
    /// frees its real VRAM and releases its `RawSessionMemory` external reservation on the 384 MiB pool.
    pub(crate) fn unload_idle_model_for_export(&mut self) {
        if let Some(loaded) = self.loaded_model.take() {
            loaded.executor.lock().unwrap_or_else(|p| p.into_inner()).take();
            loaded.reservation.release_after_model_unload();
        }
        if let Some(input) = &self.input {
            input.owners.model.lock().unwrap_or_else(|p| p.into_inner()).take();
            input.owners._session.reservation.release_after_model_unload();
        }
        if let Some(accepted) = &self.accepted {
            accepted.input.owners.model.lock().unwrap_or_else(|p| p.into_inner()).take();
            accepted.input.owners._session.reservation.release_after_model_unload();
        }
        for r in &self.replay {
            r.input.owners.model.lock().unwrap_or_else(|p| p.into_inner()).take();
            r.input.owners._session.reservation.release_after_model_unload();
        }
    }
    pub(crate) fn export_budget(&self) -> RawPublicationBudget {
        self.budget.clone()
    }
    pub(crate) fn export_input_identity(&self) -> Option<String> {
        self.accepted.as_ref().map(|accepted| format!("{:?}:{:?}:{:?}", accepted.input.pins,
            accepted.input.owners._session.weights, accepted.input.owners._session.runtime_file))
    }
    pub(crate) fn check_export_inputs(&self) -> Result<()> {
        if let Some(accepted) = &self.accepted {
            accepted.input.pins.check()?;
            accepted.input.owners._session.weights.check()?;
            accepted.input.owners._session.runtime_file.check()?;
        }
        Ok(())
    }
    pub(crate) fn reserve_export_decoded(&self, sources: &[Arc<DecodedImage>]) -> Result<Vec<RawHostReservation>> {
        let mut seen = Vec::new();
        let mut charges = Vec::new();
        for source in sources.iter().chain(self.original.iter()) {
            let pointer = Arc::as_ptr(source);
            if seen.contains(&pointer) { continue; }
            seen.push(pointer);
            // Existing developed-original readers already retain this exact allocation's lease.
            let owned = self.original_readers.iter().any(|(image, reader)| {
                reader.strong_count() > 0 && image.upgrade().is_some_and(|image| Arc::ptr_eq(&image, source))
            });
            if !owned { charges.push(self.budget.host.reserve(source.pixels_f16.len() as u64)?); }
        }
        Ok(charges)
    }
    pub(crate) fn source_loaded(&mut self, original: Arc<DecodedImage>) {
        self.reset_for_photo();
        self.original = Some(original);
    }
    pub(crate) fn reset_for_photo(&mut self) {
        self.accepted = None;
        self.replay.clear();
        self.proxy_cache = None;
        self.input = None;
        self.original = None;
        self.xtrans_active = false;
        // Budgets outlive photo resets: old readers still own their actual leases.
    }
    pub(crate) fn close(&mut self) {
        self.reset_for_photo();
        self.loaded_model = None;
        self.original_readers.clear();
        self.directory = None;
    }
    pub(crate) fn has_source(&self) -> bool {
        self.input.is_some() || self.accepted.is_some() || self.xtrans_active
    }
    fn original_reader(
        &mut self,
        source: Arc<DecodedImage>,
        identity: (u64, u64),
    ) -> Result<SharedSourceReader> {
        self.original_readers
            .retain(|(image, reader)| image.strong_count() > 0 && reader.strong_count() > 0);
        let cached = self.original_readers.iter().find_map(|(image, reader)| {
            image
                .upgrade()
                .filter(|image| Arc::ptr_eq(image, &source))
                .and_then(|_| reader.upgrade())
        });
        let reader = match cached {
            Some(reader) => reader,
            None => {
                let reader =
                    developed_original_reader(source.clone(), identity, &self.budget.host)?;
                self.original_readers
                    .push((Arc::downgrade(&source), Arc::downgrade(&reader)));
                reader
            }
        };
        let mut descriptor = reader
            .lock()
            .map_err(|_| anyhow!("owned RAW original poisoned"))?
            .descriptor();
        descriptor.identity = identity;
        descriptor.validate()?;
        Ok(Arc::new(Mutex::new(Box::new(OriginalView {
            reader,
            descriptor,
        }))))
    }
    fn next(&mut self) -> Result<u64> {
        self.sequence = self
            .sequence
            .checked_add(1)
            .context("owned RAW revision exhausted")?;
        Ok(self.sequence)
    }
    fn requests(&mut self, count: u64) -> Result<u64> {
        let first = self.next_request;
        self.next_request = first
            .checked_add(count)
            .context("owned RAW request IDs exhausted")?;
        Ok(first)
    }
    fn path(&mut self) -> Result<PathBuf> {
        let sequence = self.next()?;
        Ok(self
            .directory
            .as_ref()
            .context("owned RAW storage missing")?
            .path()
            .join(format!("replay-{sequence}.f32")))
    }
}

struct OriginalView {
    reader: SharedSourceReader,
    descriptor: SourceDescriptor,
}
impl SourceReader for OriginalView {
    fn descriptor(&self) -> SourceDescriptor {
        self.descriptor
    }
    fn read_window(&mut self, window: SourceWindow, bytes: &mut [u8]) -> Result<()> {
        self.reader
            .lock()
            .map_err(|_| anyhow!("owned RAW original poisoned"))?
            .read_window(window, bytes)
    }
}
struct LoadedModel {
    executor: Arc<Mutex<Option<RawNindDenoise>>>,
    weights: FilePin,
    runtime_file: FilePin,
    identity: serde_json::Value,
    runtime: ModelRuntimeMemory,
    producer: RawRuntimeProducer,
    reservation: Arc<RawSessionMemory>,
}
struct SensorPlane {
    samples: Vec<u16>,
    width: u32,
    height: u32,
}

struct Owners {
    raw: SensorPlane,
    model: Arc<Mutex<Option<RawNindDenoise>>>,
    _session: Arc<LoadedModel>,
}
struct Input {
    pins: Inputs,
    epoch: ImageEpoch,
    original: SharedSourceReader,
    owners: Arc<Owners>,
    residents: Arc<RawResidentMemory>,
    bridge: HostTensorBridge,
    model_identity: serde_json::Value,
    runtime: ModelRuntimeMemory,
    producer: RawRuntimeProducer,
    profile: Option<Arc<PreparedDcp>>,
    stamp: RawSourceStamp,
}
#[derive(Clone)]
struct Accepted {
    input: Arc<Input>,
    lineage: SourceLineage,
    amount: f32,
}
/// Reader lifetime, raw/model lifetime and their one resident charge end together.
struct RetainedOriginal {
    reader: SharedSourceReader,
    _owners: Arc<Owners>,
    _residents: Arc<RawResidentMemory>,
    _directory: Arc<tempfile::TempDir>,
}
impl SourceReader for RetainedOriginal {
    fn descriptor(&self) -> SourceDescriptor {
        self.reader
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .descriptor()
    }
    fn read_window(&mut self, window: SourceWindow, bytes: &mut [u8]) -> Result<()> {
        self.reader
            .lock()
            .map_err(|_| anyhow!("owned RAW original poisoned"))?
            .read_window(window, bytes)
    }
}

fn plan(
    epoch: ImageEpoch,
    runtime: ModelRuntimeMemory,
    producer: &RawRuntimeProducer,
    profile: Option<Arc<PreparedDcp>>,
) -> Result<RawImagePlan> {
    let plan = RawImagePlan::new(epoch, 512, 64 * 1024 * 1024, runtime)?
        .with_runtime_producer(producer.clone())?;
    match profile {
        Some(profile) => plan.with_dcp(profile),
        None => Ok(plan),
    }
}
