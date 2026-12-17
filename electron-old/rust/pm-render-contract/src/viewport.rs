use serde::{Deserialize, Serialize};

use crate::{
    ContractError, RenderExtent, MAX_PREVIEW_HEIGHT, MAX_PREVIEW_PIXELS, MAX_PREVIEW_WIDTH,
    MAX_RENDER_HALO, MAX_SOURCE_DIMENSION,
};

/// Default safe texture edge ceiling when hardware capabilities are unspecified.
pub const DEFAULT_VIEWPORT_MAX_TEXTURE_EDGE: u32 = 4_096;

/// Bounded interior tile edge used when a single viewport job exceeds texture limits.
pub const BOUNDED_INTERIOR_TILE_EDGE: u32 = 2_048;

/// Rectangular pixel bounds in immutable canvas or output coordinates.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ViewportRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl ViewportRect {
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub const fn from_bounds(x0: u32, y0: u32, x1: u32, y1: u32) -> Self {
        Self {
            x: x0,
            y: y0,
            width: x1.saturating_sub(x0),
            height: y1.saturating_sub(y0),
        }
    }

    pub const fn right(self) -> u32 {
        self.x.saturating_add(self.width)
    }

    pub const fn bottom(self) -> u32 {
        self.y.saturating_add(self.height)
    }

    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }

    pub const fn pixels(self) -> u64 {
        self.width as u64 * self.height as u64
    }

    pub const fn contains_rect(self, other: Self) -> bool {
        if other.is_empty() {
            return true;
        }
        !self.is_empty()
            && other.x >= self.x
            && other.y >= self.y
            && other.right() <= self.right()
            && other.bottom() <= self.bottom()
    }

    pub fn intersect(self, other: Self) -> Self {
        if self.is_empty() || other.is_empty() {
            return Self::default();
        }
        let x0 = self.x.max(other.x);
        let y0 = self.y.max(other.y);
        let x1 = self.right().min(other.right());
        let y1 = self.bottom().min(other.bottom());
        Self::from_bounds(x0, y0, x1, y1)
    }

    pub fn union(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        let x0 = self.x.min(other.x);
        let y0 = self.y.min(other.y);
        let x1 = self.right().max(other.right());
        let y1 = self.bottom().max(other.bottom());
        Self::from_bounds(x0, y0, x1, y1)
    }

    pub fn expand_clamped(self, pad_x: u32, pad_y: u32, canvas_w: u32, canvas_h: u32) -> Self {
        if self.is_empty() || canvas_w == 0 || canvas_h == 0 {
            return Self::default();
        }
        let x0 = self.x.saturating_sub(pad_x).min(canvas_w);
        let y0 = self.y.saturating_sub(pad_y).min(canvas_h);
        let x1 = self.right().saturating_add(pad_x).min(canvas_w);
        let y1 = self.bottom().saturating_add(pad_y).min(canvas_h);
        Self::from_bounds(x0, y0, x1, y1)
    }

    pub fn clamp_to_canvas(self, canvas_w: u32, canvas_h: u32) -> Self {
        self.intersect(Self::new(0, 0, canvas_w, canvas_h))
    }
}

/// Fidelity contract requested for a viewport job.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RenderFidelity {
    /// Fast interactive scrub/pan render: never strips AI retouching, may use GPU mip or
    /// cached upstream stage states, and MUST NOT write to persistent disk cache.
    InteractiveApprox,
    /// Settled high-precision viewport render eligible to persist into the canonical disk cache.
    #[default]
    ExactSettled,
    /// Full-fidelity export pass (no quality approximation; bounded interior tiling if oversized).
    NativeExport,
}

impl RenderFidelity {
    pub const fn allows_persistent_disk_cache(self) -> bool {
        matches!(self, Self::ExactSettled | Self::NativeExport)
    }

    pub const fn is_interactive(self) -> bool {
        matches!(self, Self::InteractiveApprox)
    }

    pub const fn requires_full_stage_completeness(self) -> bool {
        matches!(self, Self::ExactSettled | Self::NativeExport)
    }
}

/// Scoped coverage record for an individual retouch stage.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum StageCoverage {
    /// Stage holds complete canvas/region coverage for all active pixels.
    Complete,
    /// Stage covers only a bounded subset rectangle (e.g. partial pan window or tile slice).
    Partial { covered_rect: ViewportRect },
    /// Stage was proven empty/no-op ONLY inside `valid_rect` under `scope_digest`
    /// `(rect, halo, upstream_dep_digest, model_digest)`. Moving outside `valid_rect` or
    /// changing `scope_digest` MUST re-evaluate rather than treating it as globally empty.
    ProvenNoOp {
        valid_rect: ViewportRect,
        scope_digest: u64,
    },
}

impl StageCoverage {
    pub const fn is_complete(self) -> bool {
        matches!(self, Self::Complete)
    }

    pub const fn is_proven_noop(self) -> bool {
        matches!(self, Self::ProvenNoOp { .. })
    }

    pub const fn covers_rect(self, requested: ViewportRect, expected_scope: Option<u64>) -> bool {
        match self {
            Self::Complete => true,
            Self::Partial { covered_rect } => covered_rect.contains_rect(requested),
            Self::ProvenNoOp {
                valid_rect,
                scope_digest,
            } => {
                valid_rect.contains_rect(requested)
                    && match expected_scope {
                        Some(expected) => scope_digest == expected,
                        None => true,
                    }
            }
        }
    }
}

/// Per-stage execution provenance reported honestly inside `ExecutionContract`.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StageExecutionRecord {
    pub stage_id: String,
    pub execution_provider: String,
    pub cache_outcome: String,
    pub hit_miss_reason: String,
    pub coverage: Option<StageCoverage>,
    pub gpu_fallback: bool,
}

/// Honest execution contract describing how a `ViewportResult` was produced without masking
/// individual CPU fallbacks behind a global provider poison flag.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ExecutionContract {
    pub contract_version: u32,
    pub fidelity: RenderFidelity,
    pub viewport_backend: String,
    pub primary_device_uuid: Option<String>,
    pub disk_cache_eligible: bool,
    pub tiled_execution: bool,
    pub gpu_mip_pyramid_used: bool,
    pub transient_cpu_stage_fallbacks: u32,
    pub stage_providers: Vec<StageExecutionRecord>,
    pub contract_digest: String,
}

/// Request wall timings. Aggregate prepare/L1 timings contain their nested RAW/model stages;
/// they must not be added to their children. ORT run includes real calibration and production runs.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DetailedRenderTimings {
    #[serde(default)]
    pub raw_prepare: Vec<crate::raw_timing::RawProfileCounters>,
    pub lock_wait_ms: f64,
    pub prepare_ms: f64,
    #[serde(default)]
    pub cache_key_ms: f64,
    #[serde(default)]
    pub cache_restore_ms: f64,
    #[serde(default)]
    pub cache_persist_ms: f64,
    pub l1_ms: f64,
    pub mask_and_roi_ms: f64,
    pub ort_load_ms: f64,
    pub ort_run_ms: f64,
    pub cpu_resample_ms: f64,
    pub l2_compose_ms: f64,
    pub l3_transfer_ms: f64,
    pub wgpu_ms: f64,
    pub readback_ms: f64,
    pub histogram_ms: f64,
    pub total_native_ms: f64,
    pub stage_hits: u32,
    pub stage_misses: u32,
    pub stage_proven_noops: u32,
    pub stage_warp_carried: u32,
    /// Fine-grained directly measured backend sub-stage spans with explicit parent attribution.
    /// Never sum spans with their parent.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spans: Vec<crate::span_timing::PhaseSpan>,
}

/// Single unified viewport render job replacing split preview vs region orchestration.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ViewportJob {
    /// Portion currently visible in the UI viewport (in `canvas_size` coordinates).
    pub visible_rect: ViewportRect,
    /// Actual rendered rectangle including pan overscan, strictly excluding `algorithm_halo_px`.
    pub render_rect: ViewportRect,
    /// Optional explicit pan overscan pixels kept distinct from algorithm halo.
    pub pan_overscan_px: u32,
    /// Algorithm halo border required by spatial filters / tiled retouching (`<= MAX_RENDER_HALO`).
    pub algorithm_halo_px: u32,
    /// Requested raster output size corresponding to `render_rect`.
    pub output_extent: RenderExtent,
    /// Reference canvas dimensions (logical full image or mip canvas coordinates for rects).
    pub canvas_size: RenderExtent,
    /// Requested fidelity level (`InteractiveApprox | ExactSettled | NativeExport`).
    pub fidelity: RenderFidelity,
    /// Optional explicit mip level hint when sampling from GPU mip pyramid.
    pub mip_level: Option<u32>,
    /// Hardware/policy texture dimension limit governing bounded interior tiling.
    pub max_texture_edge: u32,
    /// When true, renders the neutral comparison baseline (retouch/color grading bypassed, crop/DCP preserved).
    #[serde(default)]
    pub neutral_compare: bool,
}

impl ViewportJob {
    /// Mark whether this job requests neutral-compare output (preserving crop/DCP while bypassing edits).
    pub fn with_neutral(mut self, neutral_compare: bool) -> Self {
        self.neutral_compare = neutral_compare;
        self
    }

    /// Construct a unified job covering an entire fit preview canvas without spawning duplicate
    /// precursor passes.
    pub fn for_full_canvas(
        canvas_size: RenderExtent,
        output_extent: RenderExtent,
        fidelity: RenderFidelity,
    ) -> Self {
        let full = ViewportRect::new(0, 0, canvas_size.width, canvas_size.height);
        Self {
            visible_rect: full,
            render_rect: full,
            pan_overscan_px: 0,
            algorithm_halo_px: 0,
            output_extent,
            canvas_size,
            fidelity,
            mip_level: None,
            max_texture_edge: DEFAULT_VIEWPORT_MAX_TEXTURE_EDGE,
            neutral_compare: false,
        }
    }

    /// Construct a unified zoomed/panned viewport job with explicit pan overscan separated from
    /// algorithmic halo.
    pub fn for_region(
        canvas_size: RenderExtent,
        visible_rect: ViewportRect,
        output_extent: RenderExtent,
        pan_overscan_px: u32,
        algorithm_halo_px: u32,
        fidelity: RenderFidelity,
    ) -> Self {
        let clamped_visible = visible_rect.clamp_to_canvas(canvas_size.width, canvas_size.height);
        let render_rect = clamped_visible.expand_clamped(
            pan_overscan_px,
            pan_overscan_px,
            canvas_size.width,
            canvas_size.height,
        );
        Self {
            visible_rect: clamped_visible,
            render_rect,
            pan_overscan_px,
            algorithm_halo_px,
            output_extent,
            canvas_size,
            fidelity,
            mip_level: None,
            max_texture_edge: DEFAULT_VIEWPORT_MAX_TEXTURE_EDGE,
            neutral_compare: false,
        }
    }

    /// Validate geometry bounds and produce an explicit execution/tiling plan.
    pub fn validate_and_plan(&self) -> Result<ViewportExecutionPlan, ContractError> {
        if self.canvas_size.width == 0
            || self.canvas_size.height == 0
            || self.canvas_size.width > MAX_SOURCE_DIMENSION
            || self.canvas_size.height > MAX_SOURCE_DIMENSION
        {
            return Err(ContractError::SourceEnvelope {
                width: self.canvas_size.width,
                height: self.canvas_size.height,
            });
        }
        if self.output_extent.width == 0 || self.output_extent.height == 0 {
            return Err(ContractError::ZeroExtent);
        }
        if self.algorithm_halo_px > MAX_RENDER_HALO {
            return Err(ContractError::RenderRegion {
                origin_x: self.render_rect.x,
                origin_y: self.render_rect.y,
                width: self.render_rect.width,
                height: self.render_rect.height,
                canvas_width: self.canvas_size.width,
                canvas_height: self.canvas_size.height,
                halo: self.algorithm_halo_px,
            });
        }

        let clamped_visible = self
            .visible_rect
            .clamp_to_canvas(self.canvas_size.width, self.canvas_size.height);
        let clamped_render = if self.render_rect.is_empty() {
            clamped_visible.expand_clamped(
                self.pan_overscan_px,
                self.pan_overscan_px,
                self.canvas_size.width,
                self.canvas_size.height,
            )
        } else {
            self.render_rect
                .clamp_to_canvas(self.canvas_size.width, self.canvas_size.height)
        };
        if clamped_render.is_empty() {
            return Err(ContractError::ZeroExtent);
        }

        let algo_padded_rect = clamped_render.expand_clamped(
            self.algorithm_halo_px,
            self.algorithm_halo_px,
            self.canvas_size.width,
            self.canvas_size.height,
        );

        let edge_limit = if self.max_texture_edge == 0 {
            DEFAULT_VIEWPORT_MAX_TEXTURE_EDGE
        } else {
            self.max_texture_edge.min(MAX_SOURCE_DIMENSION)
        };
        let exceeds_texture_or_preview_envelope = self.output_extent.width > edge_limit
            || self.output_extent.height > edge_limit
            || self.output_extent.width > MAX_PREVIEW_WIDTH
            || self.output_extent.height > MAX_PREVIEW_HEIGHT
            || self.output_extent.pixels() > MAX_PREVIEW_PIXELS;

        let tile_edge = edge_limit
            .min(BOUNDED_INTERIOR_TILE_EDGE)
            .max(16);
        let interior_tiles = if exceeds_texture_or_preview_envelope {
            build_interior_tiles(self.output_extent, clamped_render, tile_edge)
        } else {
            vec![ViewportInteriorTile {
                output_rect: ViewportRect::new(
                    0,
                    0,
                    self.output_extent.width,
                    self.output_extent.height,
                ),
                canvas_rect: clamped_render,
            }]
        };

        let is_full_canvas = clamped_render.x == 0
            && clamped_render.y == 0
            && clamped_render.width == self.canvas_size.width
            && clamped_render.height == self.canvas_size.height;
        let use_mip_pyramid = self.mip_level.is_some()
            || (is_full_canvas && self.output_extent.width < self.canvas_size.width);

        Ok(ViewportExecutionPlan {
            visible_rect: clamped_visible,
            render_rect: clamped_render,
            algorithm_padded_rect: algo_padded_rect,
            is_full_canvas,
            use_mip_pyramid,
            needs_interior_tiling: exceeds_texture_or_preview_envelope,
            interior_tiles,
        })
    }
}

/// Single tile within a bounded interior-tiling viewport execution.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ViewportInteriorTile {
    pub output_rect: ViewportRect,
    pub canvas_rect: ViewportRect,
}

/// Planned viewport geometry resolved from a `ViewportJob`.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ViewportExecutionPlan {
    pub visible_rect: ViewportRect,
    pub render_rect: ViewportRect,
    pub algorithm_padded_rect: ViewportRect,
    pub is_full_canvas: bool,
    pub use_mip_pyramid: bool,
    pub needs_interior_tiling: bool,
    pub interior_tiles: Vec<ViewportInteriorTile>,
}

fn build_interior_tiles(
    output_extent: RenderExtent,
    render_rect: ViewportRect,
    tile_edge: u32,
) -> Vec<ViewportInteriorTile> {
    let mut tiles = Vec::new();
    let step = tile_edge.max(1);
    let out_w = output_extent.width;
    let out_h = output_extent.height;
    let mut oy = 0u32;
    while oy < out_h {
        let th = step.min(out_h - oy);
        let mut ox = 0u32;
        while ox < out_w {
            let tw = step.min(out_w - ox);
            let output_rect = ViewportRect::new(ox, oy, tw, th);
            let cx0 = render_rect.x + ((ox as u64 * render_rect.width as u64) / out_w as u64) as u32;
            let cy0 =
                render_rect.y + ((oy as u64 * render_rect.height as u64) / out_h as u64) as u32;
            let cx1 = render_rect.x
                + (((ox + tw) as u64 * render_rect.width as u64).div_ceil(out_w as u64)) as u32;
            let cy1 = render_rect.y
                + (((oy + th) as u64 * render_rect.height as u64).div_ceil(out_h as u64)) as u32;
            let canvas_rect = ViewportRect::from_bounds(
                cx0.min(render_rect.right()),
                cy0.min(render_rect.bottom()),
                cx1.min(render_rect.right()),
                cy1.min(render_rect.bottom()),
            );
            tiles.push(ViewportInteriorTile {
                output_rect,
                canvas_rect,
            });
            ox = ox.saturating_add(tw);
        }
        oy = oy.saturating_add(th);
    }
    tiles
}

/// Evidence from the same dense warp uploaded for this render; absent for bitmap cache hits.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BodySupportReport {
    pub features: Vec<BodyFeatureSupport>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BodyFeatureSupport {
    pub feature_key: String,
    pub status: BodySupportStatus,
    pub applied: bool,
    pub reason: String,
    pub requested_value: f32,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum BodySupportStatus {
    Inactive,
    Applied,
    NotApplicable,
}

/// Output of `Session::render_viewport`.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ViewportResult {
    pub width: u32,
    pub height: u32,
    pub canvas_size: RenderExtent,
    pub visible_rect: ViewportRect,
    pub render_rect: ViewportRect,
    pub output_extent: RenderExtent,
    pub fidelity: RenderFidelity,
    pub revision: u64,
    pub execution_contract: ExecutionContract,
    pub timings: DetailedRenderTimings,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_support: Option<BodySupportReport>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pixels: Vec<u8>,
}

/// Dedicated global histogram output stamped with source, recipe, and geometry digests so local
/// region renders never wipe or fabricate global histograms.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GlobalHistogramResult {
    pub bins_r: Vec<u32>,
    pub bins_g: Vec<u32>,
    pub bins_b: Vec<u32>,
    pub bins_luma: Vec<u32>,
    pub source_digest: String,
    pub recipe_digest: String,
    pub geometry_digest: String,
    pub mip_level: u32,
    pub sample_width: u32,
    pub sample_height: u32,
    pub histogram_ms: f64,
}
