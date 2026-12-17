//! Read-only evidence attached to the loaded RawNIND session. Observations are
//! deliberately not a reservation proof: none of the existing EPs caps all allocations.
use anyhow::{Context, Result};
use ort::{session::Session, AsPointer};
use serde::Serialize;
use std::{
    ffi::CStr,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT_SESSION: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Serialize)]
pub struct RawNindIdentity {
    load_session_id: u64,
    process_id: u32,
    weights_sha256: String,
    artifact_dependency_digest: String,
    runtime_library: PathBuf,
    runtime_library_verified: bool,
    runtime_version: Option<String>,
    runtime_build: String,
    registered_accelerator: Option<String>,
    selected_cuda_device_id: Option<i32>,
    gpu_uuid: Option<String>,
    acceleration_requested: bool,
    accelerator_failures: Vec<String>,
    graph_assignments: Vec<RawNindGraphAssignment>,
    graph_assignment_error: Option<String>,
    // An ORT ordinal is not a wgpu adapter index or a physical UUID.
    input_devices: Vec<RawNindInputDevice>,
    input_device_error: Option<String>,
    input_shape: [u32; 4],
    output_shape: [u32; 4],
    element_type: &'static str,
    declared_input: String,
    configuration: &'static str,
}

#[derive(Debug, Serialize)]
pub struct RawNindGraphAssignment {
    provider: String,
    nodes: usize,
}
impl RawNindGraphAssignment {
    pub fn provider(&self) -> &str {
        &self.provider
    }
    pub fn nodes(&self) -> usize {
        self.nodes
    }
}

#[derive(Debug, Serialize)]
pub struct RawNindInputDevice {
    allocator: String,
    device_id: i32,
    device_type: String,
}
impl RawNindInputDevice {
    pub fn allocator(&self) -> &str {
        &self.allocator
    }
    pub fn device_id(&self) -> i32 {
        self.device_id
    }
    pub fn device_type(&self) -> &str {
        &self.device_type
    }
}

impl RawNindIdentity {
    pub(super) fn loaded(
        session: &Session,
        selection: crate::session::SessionSelection,
        weights_sha256: String,
        artifact_dependency_digest: String,
    ) -> Result<Self> {
        use ort::value::{TensorElementType, ValueType};
        let tensor_matches = |dtype: &ValueType, expected: &[i64]| {
            matches!(dtype,
            ValueType::Tensor { ty:TensorElementType::Float32,shape,.. } if &shape[..] == expected)
        };
        anyhow::ensure!(
            session.inputs().len() == 1
                && session.outputs().len() == 1
                && tensor_matches(session.inputs()[0].dtype(), &[1, 4, 512, 512])
                && tensor_matches(session.outputs()[0].dtype(), &[1, 3, 1024, 1024]),
            "manifest RawNIND session has an unexpected fixed f32 input/output contract"
        );
        let load_session_id = NEXT_SESSION
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| anyhow::anyhow!("RawNIND session ID exhausted"))?;
        let (graph_assignments, graph_assignment_error) = observed(graph_assignments(session));
        let (input_devices, input_device_error) = observed(input_devices(session));
        let actual_library = super::observation::runtime_library();
        let runtime_library_verified = actual_library.is_some();
        let runtime_library = actual_library.unwrap_or(selection.runtime_library);
        let selected_cuda_device_id = (selection.registered_accelerator == Some(crate::session::AcceleratedProvider::Cuda))
            .then(crate::session::active_cuda_device_id).flatten();
        #[cfg(all(feature = "wgpu-backend", target_os = "linux"))]
        let gpu_uuid = selected_cuda_device_id.map(super::native_memory::cuda_uuid).transpose()?;
        #[cfg(not(all(feature = "wgpu-backend", target_os = "linux")))]
        let gpu_uuid = None;
        Ok(Self {
            load_session_id, process_id: std::process::id(), weights_sha256, artifact_dependency_digest,
            runtime_version: super::observation::runtime_version(&runtime_library),
            runtime_library, runtime_library_verified, runtime_build: ort::info().into(),
            selected_cuda_device_id, gpu_uuid,
            registered_accelerator: selection.registered_accelerator.map(|p| p.label().into()),
            acceleration_requested: selection.acceleration_requested,
            accelerator_failures: selection.accelerator_failures,
            graph_assignments, graph_assignment_error, input_devices, input_device_error,
            input_shape: [1,4,512,512], output_shape: [1,3,1024,1024], element_type: "f32",
            declared_input: format!("{:?}", session.inputs()[0].dtype()),
            configuration: "Level3; intra_threads=1 accelerated / cpu_intra_threads CPU; default CPU arena/memory-pattern; CUDA when registered: device_id=selected_cuda_device_id, arena=SameAsRequested, conv_max_workspace=0, conv_search=Default, TF32=ORT-default; no total allocation cap; graph-assignment recording=1",
        })
    }
    /// Unique within this process; use process_id as well when persisting QA records.
    pub fn load_session_id(&self) -> u64 {
        self.load_session_id
    }
    pub fn process_id(&self) -> u32 {
        self.process_id
    }
    pub fn weights_sha256(&self) -> &str {
        &self.weights_sha256
    }
    pub fn artifact_dependency_digest(&self) -> &str {
        &self.artifact_dependency_digest
    }
    pub fn runtime_library(&self) -> &std::path::Path {
        &self.runtime_library
    }
    pub fn runtime_library_verified(&self) -> bool {
        self.runtime_library_verified
    }
    /// Hash the verified live library for a caller's typed resident producer key.
    pub fn runtime_library_sha256(&self) -> Result<[u8; 32]> {
        use sha2::{Digest, Sha256};
        use std::io::Read;
        anyhow::ensure!(
            self.runtime_library_verified,
            "actual ORT library is not verified"
        );
        let mut file = std::fs::File::open(&self.runtime_library)?;
        let mut hash = Sha256::new();
        let mut buffer = vec![0u8; 1024 * 1024];
        loop {
            let count = file.read(&mut buffer)?;
            if count == 0 {
                break;
            }
            hash.update(&buffer[..count]);
        }
        Ok(hash.finalize().into())
    }
    pub fn runtime_version(&self) -> Option<&str> {
        self.runtime_version.as_deref()
    }
    pub fn runtime_build(&self) -> &str {
        &self.runtime_build
    }
    /// Successful explicit accelerator registration, not a claim that every node uses it.
    pub fn registered_accelerator(&self) -> Option<&str> {
        self.registered_accelerator.as_deref()
    }
    pub fn acceleration_requested(&self) -> bool {
        self.acceleration_requested
    }
    pub fn accelerator_failures(&self) -> &[String] {
        &self.accelerator_failures
    }
    /// Actual ORT graph partition providers, including CPU partitions/fallback.
    pub fn graph_assignments(&self) -> &[RawNindGraphAssignment] {
        &self.graph_assignments
    }
    pub fn graph_assignment_error(&self) -> Option<&str> {
        self.graph_assignment_error.as_deref()
    }
    pub fn selected_cuda_device_id(&self) -> Option<i32> {
        self.selected_cuda_device_id
    }
    pub fn gpu_uuid(&self) -> Option<&str> {
        self.gpu_uuid.as_deref()
    }
    pub fn input_devices(&self) -> &[RawNindInputDevice] {
        &self.input_devices
    }
    pub fn input_device_error(&self) -> Option<&str> {
        self.input_device_error.as_deref()
    }
    pub fn input_shape(&self) -> [u32; 4] {
        self.input_shape
    }
    pub fn output_shape(&self) -> [u32; 4] {
        self.output_shape
    }
    pub fn element_type(&self) -> &str {
        self.element_type
    }
    pub fn configuration(&self) -> &str {
        self.configuration
    }
}
fn observed<T: Default>(result: Result<T>) -> (T, Option<String>) {
    match result {
        Ok(v) => (v, None),
        Err(e) => (T::default(), Some(format!("{e:#}"))),
    }
}

pub(crate) fn graph_assignments(session: &Session) -> Result<Vec<RawNindGraphAssignment>> {
    let api = ort::api();
    let mut ptr = std::ptr::null();
    let mut count = 0;
    // ORT owns these pointers for the session's lifetime; copy only under this borrow.
    unsafe {
        ort::Error::result_from_status((api.Session_GetEpGraphAssignmentInfo)(
            session.ptr(),
            &mut ptr,
            &mut count,
        ))?;
    }
    anyhow::ensure!(
        count == 0 || !ptr.is_null(),
        "ORT returned null graph assignments"
    );
    let mut assignments = Vec::new();
    for i in 0..count {
        let mut name = std::ptr::null();
        let mut nodes = std::ptr::null();
        let mut node_count = 0;
        unsafe {
            let graph = *ptr.add(i);
            ort::Error::result_from_status((api.EpAssignedSubgraph_GetEpName)(graph, &mut name))?;
            ort::Error::result_from_status((api.EpAssignedSubgraph_GetNodes)(
                graph,
                &mut nodes,
                &mut node_count,
            ))?;
            anyhow::ensure!(!name.is_null(), "ORT returned null provider name");
            assignments.push(RawNindGraphAssignment {
                provider: CStr::from_ptr(name).to_str()?.into(),
                nodes: node_count,
            });
        }
    }
    anyhow::ensure!(
        !assignments.is_empty(),
        "ORT graph assignment evidence unavailable"
    );
    Ok(assignments)
}

fn input_devices(session: &Session) -> Result<Vec<RawNindInputDevice>> {
    let api = ort::api();
    let mut infos = vec![std::ptr::null(); session.inputs().len()];
    unsafe {
        ort::Error::result_from_status((api.SessionGetMemoryInfoForInputs)(
            session.ptr(),
            infos.as_mut_ptr(),
            infos.len(),
        ))?;
    }
    infos
        .into_iter()
        .map(|ptr| {
            anyhow::ensure!(!ptr.is_null(), "ORT returned null input memory info");
            let mut name = std::ptr::null();
            let mut id = 0;
            let mut ty = ort::sys::OrtMemoryInfoDeviceType::OrtMemoryInfoDeviceType_CPU;
            unsafe {
                ort::Error::result_from_status((api.MemoryInfoGetName)(ptr, &mut name))?;
                ort::Error::result_from_status((api.MemoryInfoGetId)(ptr, &mut id))?;
                (api.MemoryInfoGetDeviceType)(ptr, &mut ty);
                anyhow::ensure!(!name.is_null(), "ORT returned null allocator name");
                Ok(RawNindInputDevice {
                    allocator: CStr::from_ptr(name).to_str()?.into(),
                    device_id: id,
                    device_type: format!("{ty:?}"),
                })
            }
        })
        .collect()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct RawNindExecutionStats {
    attempts: u64,
    completed: u64,
}
impl RawNindExecutionStats {
    pub fn attempts(&self) -> u64 {
        self.attempts
    }
    pub fn completed(&self) -> u64 {
        self.completed
    }
    pub(super) fn begin(&mut self) -> Result<()> {
        self.attempts = self
            .attempts
            .checked_add(1)
            .context("RawNIND execution counter overflow")?;
        Ok(())
    }
    pub(super) fn complete(&mut self) {
        self.completed += 1;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawNindRuntimeBudgetError {
    /// Existing CPU/CUDA arena options do not cap runtime/library allocations outside arenas;
    /// ORT allocator statistics and RSS/NVML high-water observations cannot supply a bound.
    UnboundedSessionAllocations,
}
impl std::fmt::Display for RawNindRuntimeBudgetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RawNIND hard-bound runtime budget unsupported: existing ORT session has no proven total host/GPU allocation cap; allocator statistics/calibration are observations, not enforced bounds")
    }
}
impl std::error::Error for RawNindRuntimeBudgetError {}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn execution_statistics_are_monotonic_and_overflow_is_transactional() {
        let mut stats = RawNindExecutionStats::default();
        stats.begin().unwrap();
        stats.complete();
        stats.begin().unwrap();
        assert_eq!((stats.attempts(), stats.completed()), (2, 1));
        stats.attempts = u64::MAX;
        let old = stats;
        assert!(stats.begin().is_err());
        assert_eq!(stats, old);
    }
}
