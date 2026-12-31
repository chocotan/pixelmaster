//! Actual backend-scoped witnesses; no synthetic common epoch or AOT worker on wgpu.
use pm_render_contract::RevisionSnapshot;
use serde::Serialize;

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "backend", rename_all = "kebab-case")]
pub enum BackendRevisionSnapshot {
    Halide {
        accepted: RevisionSnapshot,
    },
    Wgpu {
        source_content: (u64, u64, u64),
        sidecars: WgpuSidecarSnapshot,
        accepted_graph: Vec<AcceptedGraphNode>,
        curves: [Vec<(f32, f32)>; 4],
        local_curves: Vec<[Vec<(f32, f32)>; 4]>,
        raw_amount: Option<f32>,
    },
}
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct WgpuSidecarSnapshot {
    pub source: (u64, u64),
    pub mask_bank: u64,
    pub ai_mask: u64,
    pub portrait_mask: u64,
    pub active_face: i32,
    pub geometry: u64,
    pub optical_lut: u64,
    pub relight: u64,
    pub local_curve: u64,
    pub repair: u64,
    pub repair_strength_bits: u32,
    pub analysis_key: Option<u64>,
    /// Exact native StatisticsKey: source, analysis, mask, semantic, selection, denoise bits.
    pub statistics_key: Option<(u64, u64, u64, u64, u64, i32, u32)>,
    /// Exact native MaskKey: source, mask, semantic and packed controls key.
    pub custom_key: Option<(u64, u64, u64, u64, u64)>,
    pub local_data_key: Option<u64>,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AcceptedGraphNode {
    pub node: u8,
    pub upstream: u64,
    pub parameters: u64,
    pub sidecars: u64,
    pub roi: [u32; 7],
}
