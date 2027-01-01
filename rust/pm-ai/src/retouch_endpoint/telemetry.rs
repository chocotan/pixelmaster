//! Report session observations separately from estimated memory budgets.
use super::{RetouchEndpointModel, RetouchExecutionProvider, RetouchPreset, VerifiedRetouchModel};
use crate::session::CudaArenaStats;
use std::path::PathBuf;

/// Runtime telemetry snapshot for GPU pool budgeting and ExecutionContract reporting.
#[derive(Clone, Debug, PartialEq)]
pub struct RetouchModelTelemetry {
    pub preset: RetouchPreset,
    pub model_path: PathBuf,
    pub input_channels: usize,
    pub output_channels: usize,
    pub canonical_prewarm_shape: (usize, usize),
    pub model_weight_bytes: u64,
    pub estimated_workspace_bytes: u64,
    pub estimated_resident_bytes: u64,
    pub session_loaded: bool,
    pub prefers_cuda: bool,
    pub execution_provider: Option<RetouchExecutionProvider>,
    pub cuda_device_id: Option<i32>,
    pub cuda_fallback_reason: Option<String>,
    pub warmed_shape_count: usize,
    pub inference_ms: f64,
}

impl RetouchEndpointModel {
    pub fn warmed_shape_count(&self) -> usize {
        self.warmed_shapes.keys.len()
    }

    pub fn cuda_arena_stats(&self) -> Option<CudaArenaStats> {
        crate::session::session_cuda_arena_stats(
            self.session.as_ref()?,
            self.warmed_shapes.cuda_device_id?,
        )
        .ok()
    }

    pub fn post_load_arena_stats(&self) -> Option<CudaArenaStats> {
        self.warmed_shapes.post_load_arena
    }

    /// Actual successful input after padding, excluding speculative warmup and cache hits.
    pub fn last_inferred_shape(&self) -> Option<(usize, usize, usize)> {
        self.warmed_shapes.last_inferred_shape
    }

    /// Cumulative ORT run wall time, excluding loading, tensor packing and composition.
    pub fn inference_ms(&self) -> f64 {
        self.inference_ms
    }

    pub fn session_loaded(&self) -> bool {
        self.session.is_some()
    }

    /// None until a session is loaded for prewarm or inference.
    pub fn execution_provider(&self) -> Option<RetouchExecutionProvider> {
        self.execution_provider
    }

    /// True when CUDA acceleration is configured and CPU fallback has not been forced.
    pub fn prefers_cuda(&self) -> bool {
        self.prefer_cuda && self.execution_provider != Some(RetouchExecutionProvider::Cpu)
    }

    /// Active CUDA device ordinal when GPU execution is active or preferred; None for CPU baselines.
    pub fn cuda_device_id(&self) -> Option<i32> {
        match self.execution_provider {
            Some(RetouchExecutionProvider::Cuda) => self.warmed_shapes.cuda_device_id,
            Some(_) => None,
            None if self.prefer_cuda && !crate::session::pm_ai_cpu_enabled() => self
                .cuda_device_override
                .or_else(crate::session::active_cuda_device_id),
            None => None,
        }
    }

    /// Exact on-disk model weight size when verified/present, falling back to preset metadata.
    pub fn model_weight_bytes(&self) -> u64 {
        self.verified_model
            .as_ref()
            .map(VerifiedRetouchModel::total_bytes)
            .or_else(|| std::fs::metadata(&self.paths.model).ok().map(|m| m.len()))
            .unwrap_or_else(|| self.preset.model_bytes())
    }

    /// Estimated runtime workspace and activation VRAM needed for an image/tile of `(height, width)`.
    pub fn estimated_workspace_bytes(&self, height: usize, width: usize) -> u64 {
        const ALIGNMENT_PX: usize = 16;
        const ACTIVATION_CHANNELS: u64 = 64;
        let padded = |edge: usize| (edge.max(1).div_ceil(ALIGNMENT_PX) * ALIGNMENT_PX) as u64;
        let h_pad = padded(height);
        let w_pad = padded(width);
        let px = h_pad.saturating_mul(w_pad);
        let io_ch = (self.preset.input_channels() + self.preset.output_channels()) as u64;
        let activations = px
            .saturating_mul(ACTIVATION_CHANNELS + io_ch)
            .saturating_mul(std::mem::size_of::<f32>() as u64);
        let arena_floor = if self.prefers_cuda() {
            32 * 1024 * 1024
        } else {
            16 * 1024 * 1024
        };
        activations.max(arena_floor)
    }

    /// Estimated total resident footprint (weights + compiled ORT session + runtime workspace).
    pub fn estimated_resident_bytes(&self, height: usize, width: usize) -> u64 {
        self.model_weight_bytes()
            .saturating_mul(2)
            .saturating_add(self.estimated_workspace_bytes(height, width))
    }

    /// Snapshot of model weights, EP, CUDA ordinal, workspace budget, and warmup telemetry.
    pub fn telemetry(&self) -> RetouchModelTelemetry {
        let (h, w) = self.canonical_prewarm_shape();
        RetouchModelTelemetry {
            preset: self.preset,
            model_path: self.paths.model.clone(),
            input_channels: self.runtime_input_channels(),
            output_channels: if self.native_rgb_input().is_some() {
                4
            } else {
                self.preset.output_channels()
            },
            canonical_prewarm_shape: (h, w),
            model_weight_bytes: self.model_weight_bytes(),
            estimated_workspace_bytes: self.estimated_workspace_bytes(h, w),
            estimated_resident_bytes: self.estimated_resident_bytes(h, w),
            session_loaded: self.session_loaded(),
            prefers_cuda: self.prefers_cuda(),
            execution_provider: self.execution_provider,
            cuda_device_id: self.cuda_device_id(),
            cuda_fallback_reason: self.cuda_fallback_reason.clone(),
            warmed_shape_count: self.warmed_shape_count(),
            inference_ms: self.inference_ms,
        }
    }

    /// Registration/load error or explicit CPU override; None for the CPU baseline.
    pub fn cuda_fallback_reason(&self) -> Option<&str> {
        self.cuda_fallback_reason.as_deref()
    }
}
