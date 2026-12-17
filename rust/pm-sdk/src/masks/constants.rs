//! Shared geometry, displacement-acceleration, and relative warp-grid constants.

/// Side length (in dense-field texels) of each cached displacement extrema block.
pub(crate) const DISP_BLOCK: usize = 16;

/// Maximum number of `Weak<DenseWarpBuild>` displacement-stats entries retained in cache.
pub(crate) const DISP_STATS_CACHE_LIMIT: usize = 8;

/// Full-quality dense warp field long-edge resolution (mirrors private
/// `pm_ai::warp::dense::MAX_FIELD_EDGE`). Kept distinct from the lower-resolution
/// interactive drag field (`DRAG_FIELD_EDGE_*`) and WebGL relative grid (`DRAG_GRID_EDGE_*`).
pub(crate) const CACHED_WARP_FIELD_EDGE: u32 = 768;

/// Tolerance below which crop affine deltas, lens coefficients, and dense displacements
/// are treated as identity.
pub(crate) const IDENTITY_EPS: f32 = pm_render_contract::geometry::lens_constants::IDENTITY_EPS;

/// Boundary tolerance when checking whether a normalized output UV lies inside `[0, 1]^2`.
pub(crate) const OUTPUT_UV_CONTAINS_EPS: f64 = 1e-6;

/// Minimum Jacobian determinant magnitude required to treat an inverse backmap as non-singular.
pub(crate) const SINGULAR_DET_EPS: f32 = 1e-6;

/// Convergence tolerance (normalized UV) for iterative block-based output-rect tightening.
pub(crate) const BOUND_TIGHTEN_TOL: f32 = 1e-3;

/// Sum-of-magnitudes threshold below which a relative displacement grid cell is treated as unmoved.
pub(crate) const ZERO_REL_DISP_EPS: f32 = 1e-6;

/// Slider divisor mapping signed `[-100, 100]` lens parameters into `[-1, 1]`.
pub(crate) const LENS_PARAM_DIVISOR: f32 = 100.0;

/// Perspective (vertical/horizontal keystone) gain converting normalized `[-1, 1]` sliders
/// into render-contract coefficients (`±0.35`). Radial distortion (`lens[0]`) is passed
/// normalized in `[-1, 1]` without this factor; `pm_render_contract::geometry` owns its radial gain.
pub(crate) const LENS_PERSPECTIVE_GAIN: f32 =
    pm_render_contract::geometry::lens_constants::PERSPECTIVE_GAIN;

/// Maximum damped Newton-Raphson iterations when inverting a dense backward displacement field.
pub(crate) const NEWTON_MAX_ITERS: usize = 32;

/// Target max-norm residual (in source pixels) for dense-field Newton inversion.
pub(crate) const NEWTON_RESIDUAL_TOL_PX: f32 = 0.01;

/// Finite-difference step (in source pixels) used to approximate the backmap Jacobian.
pub(crate) const NEWTON_FD_STEP_PX: f32 = 0.25;

/// Inverse squared central-difference denominator: `1 / (2 * NEWTON_FD_STEP_PX)^2 = 4.0`.
pub(crate) const NEWTON_FD_INV_SQ: f32 = 4.0;

/// Maximum line-search halving steps per Newton iteration.
pub(crate) const NEWTON_BACKTRACK_MAX: usize = 12;

/// Multiplicative step decay factor during Newton backtracking line search.
pub(crate) const NEWTON_BACKTRACK_DECAY: f32 = 0.5;

/// Dense-field texels per sampled edge interval when projecting nonlinear source ROIs.
pub(crate) const ROI_FIELD_SAMPLE_DENSITY: f64 = 0.5;

/// Minimum per-edge samples when projecting a nonlinear source ROI into output UV space.
pub(crate) const ROI_EDGE_SAMPLES_MIN: usize = 12;

/// Maximum per-edge samples when projecting a nonlinear source ROI into output UV space.
pub(crate) const ROI_EDGE_SAMPLES_MAX: usize = 48;

/// Per-side samples along the visible output frame perimeter to catch enclosing source ROIs.
pub(crate) const FRAME_EDGE_SAMPLES: usize = 48;

/// Conservative 1px source padding added to global max-displacement normalized bounds.
pub(crate) const BLOCK_BOUND_SOURCE_PAD_PX: f32 = 1.0;

/// Conservative dense-texel padding applied during iterative block-bound tightening.
pub(crate) const BLOCK_BOUND_PAD_PX: f32 = 1.5;

/// Number of fixed-point tightening passes over cached `16x16` displacement blocks.
pub(crate) const BLOCK_TIGHTEN_ITERS: usize = 2;

/// Extra dense-texel margin expanded on each side when querying candidate `16x16` blocks.
pub(crate) const BLOCK_TIGHTEN_TEXEL_PAD: isize = 1;

/// Minimum WebGL relative warp grid edge (`grid_w`, `grid_h`).
pub(crate) const DRAG_GRID_EDGE_MIN: u32 = 16;

/// Maximum WebGL relative warp grid edge (`grid_w`, `grid_h`).
pub(crate) const DRAG_GRID_EDGE_MAX: u32 = 256;

/// Minimum dense warp field edge built for interactive drag previews.
pub(crate) const DRAG_FIELD_EDGE_MIN: u32 = 192;

/// Maximum dense warp field edge built for interactive drag previews.
pub(crate) const DRAG_FIELD_EDGE_MAX: u32 = 256;

/// Maximum sub-cell relative displacement (in source pixels) tolerated before rejecting
/// a coarse relative grid in favor of an exact render.
pub(crate) const SUBCELL_UNDERSAMPLE_MAX_PX: f32 = 2.5;

/// Source-pixel tolerance for short-circuiting sub-cell probes where `live` and `base`
/// map the same probe point to the exact same source coordinate.
pub(crate) const SUBCELL_IDENTICAL_SRC_EPS: f64 = 1e-4;

/// 3x3 interior lattice coordinates probed inside zero-corner cells whose underlying
/// `16x16` displacement blocks exceed `SUBCELL_UNDERSAMPLE_MAX_PX`.
pub(crate) const SUBCELL_PROBE_LATTICE: [f64; 3] = [0.25, 0.50, 0.75];
