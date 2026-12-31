//! Profile-based optical lens correction (Sony/DNG embedded + pure-Rust Lensfun)
//! baked into the unified 256-tap radial `OpticalCorrectionLut`.

pub mod auto_ca;
pub mod baker;
pub mod embedded;
pub mod lensfun_provider;
pub mod meta;
pub mod nikon_lens_id;

pub use auto_ca::{estimate_auto_tca_curves, AutoTcaEstimate};

pub use baker::{
    bake_optical_lut, bake_optical_lut_with_source, OpticalBakeRequest, OpticalProfileSource,
    OpticalProfileSummary, ResolvedOpticalProfile,
};
pub use embedded::{
    eval_dng_vignette_gain, eval_dng_warp, eval_sony_distortion_scale, eval_sony_knot,
    eval_sony_tca_scale, eval_sony_vignette_gain, parse_dng_embedded_from_file, parse_dng_opcodes,
    parse_sony_embedded_from_file, parse_sony_embedded_from_reader,
};
pub use lensfun_provider::{
    database as lensfun_database, find_best_camera_and_lens, sample_lensfun_profile,
    search_lensfun_lenses, LensfunMatch, LensfunSampledProfile,
};
pub use meta::{
    DngEmbeddedCorrection, DngVignetteRadial, DngWarpRectilinear, RawOpticalMeta,
    SensorCropTransform, SonyEmbeddedCorrection,
};
pub use pm_render_contract::{
    optical_backmap, optical_inverse_backmap, solve_auto_crop_scale, OpticalCorrectionLut,
    OPTICAL_LUT_TAPS,
};
