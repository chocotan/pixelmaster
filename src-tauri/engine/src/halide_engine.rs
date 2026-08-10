use crate::HalideClient;
use anyhow::Result;
use pm_render_contract::{
    RendererState, RevisionSnapshot, SealedMemfd, SidecarKind, WireWorkerState,
};
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

pub struct HalideEngine {
    client: Mutex<HalideClient>,
}

impl HalideEngine {
    pub fn spawn(worker_path: impl AsRef<Path>) -> Result<Self> {
        Ok(Self {
            client: Mutex::new(HalideClient::spawn(worker_path)?),
        })
    }

    pub fn state(&self) -> Result<RendererState> {
        Ok(self.client()?.state())
    }

    pub fn active_snapshot(&self) -> Result<Option<RevisionSnapshot>> {
        Ok(self.client()?.active_snapshot())
    }

    pub fn worker_pid(&self) -> Result<u32> {
        Ok(self.client()?.worker_pid())
    }

    pub fn last_recovery_code(&self) -> Result<Option<pm_render_contract::ErrorCode>> {
        Ok(self.client()?.last_recovery_code())
    }

    pub fn load_source(&self, mapping: SealedMemfd, snapshot: RevisionSnapshot) -> Result<()> {
        self.client()?.load_source(mapping, snapshot)
    }

    pub fn load_sidecar(&self, kind: SidecarKind, mapping: SealedMemfd) -> Result<()> {
        self.client()?.load_sidecar(kind, mapping)
    }

    pub fn request_frame(
        &self,
        snapshot: RevisionSnapshot,
        extent: pm_render_contract::RenderExtent,
    ) -> Result<pm_render_contract::ReadOnlyMapping> {
        self.client()?.request_frame(snapshot, extent)
    }

    pub fn request_export_tile(
        &self,
        snapshot: RevisionSnapshot,
        extent: pm_render_contract::RenderExtent,
    ) -> Result<pm_render_contract::ReadOnlyMapping> {
        self.client()?.request_export_tile(snapshot, extent)
    }

    pub fn health(&self) -> Result<(WireWorkerState, Option<u64>)> {
        self.client()?.health()
    }

    pub fn automatic_restart_and_replay(&self) -> Result<pm_render_contract::FailureAction> {
        self.client()?.record_failure_and_restart()
    }

    pub fn explicit_retry(&self) -> Result<()> {
        self.client()?.explicit_retry()
    }

    fn client(&self) -> Result<MutexGuard<'_, HalideClient>> {
        self.client
            .lock()
            .map_err(|_| anyhow::anyhow!("Halide worker client lock is poisoned"))
    }
}
