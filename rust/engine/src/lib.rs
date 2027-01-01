//! PixelMaster rendering, decoding, and neutral data interfaces.
//! The default production renderer is the in-process wgpu backend.

#[cfg(feature = "native-capi")]
pub mod capi;
#[cfg(feature = "native-capi")]
pub mod edit_capi;
#[cfg(feature = "native-capi")]
pub mod crop_capi;

// Fixed 64-bit host layouts. The Rust PmAdjustments type carries the expanded
// banks. Unversioned C symbols still use the smaller v0.2.1 wire layout.
pub const PM_FRAME_SIZE: usize = 32;
pub const PM_BYTES_SIZE: usize = 16;
pub const PM_ADJUSTMENTS_SIZE: usize = 21124;
pub const PM_ADJUSTMENTS_LT_ADJUSTMENT_BANK_OFFSET: usize = 220;
pub const PM_ADJUSTMENTS_LT_HSL_BANK_OFFSET: usize = 7724;
pub const PM_ADJUSTMENTS_LT_CURVE_ACTIVE_OFFSET: usize = 20588;
pub const PM_ADJUSTMENTS_NEUTRAL_GRAY_STEREOSCOPIC_OFFSET: usize = 20808;

pub mod backend;
pub mod color_match;
pub mod crop;
pub mod cube_lut;
pub mod focus_point;
pub mod local_pro_grading;
#[cfg(any(feature = "wgpu-backend", test))]
mod curves;
pub mod dcp;
pub mod dng_stage2;
pub mod project;
pub mod presets;
mod parameter_document;
pub mod decode;
pub mod raw_decode_cache;
pub mod rawler_loader;
pub mod sensor_defects;
pub mod native_wb_tables;
pub mod hdr;
pub mod profiles;
pub mod point_color;
pub mod auto_geometry;
pub mod optical;
pub mod raw;
pub mod sony_look;
pub mod sony_sr2;
pub mod wb_ohno;
pub mod wb_presets;
pub mod visual_regression;


pub mod render_types;
pub mod render_params;
// Data-only compatibility path; no worker or IPC implementation is registered.
pub use render_params as halide_params;
pub use render_params::{HalideParameterSnapshot, HalideSidecarDescriptor, HALIDE_PARAMETER_SCHEMA_REVISION};
pub use render_types::*;
pub use backend::RenderBackend;
#[cfg(feature = "wgpu-backend")]
pub use backend::WgpuBackend;
#[cfg(feature = "wgpu-backend")]
pub use pm_gpu_engine::{default_gpu_cache_dir, DisplayRoiNotResident, PipelineCacheSlot};
mod color_math;
pub(crate) use color_math::calibration_matrix;
#[cfg(feature = "wgpu-backend")]
pub(crate) use color_math::calibration_matrix_v2;
mod encode;
mod exif_export;
pub use encode::{
    build_exif_tiff_from_info, encode_jpeg, encode_jpeg_with_metadata, encode_jpeg_with_options,
    encode_jxl, encode_jxl_with_metadata,
    encode_png_with_metadata, encode_tiff_with_metadata, icc_profile_for_color_space,
    read_source_exif_tiff_bytes, read_source_exif_tiff_bytes_with_options, ExifExportOptions,
    ExportColorSpace,
};
pub use exif_export::export_exif_tiff_bytes;
#[cfg(feature = "turbo")]
pub use encode::encode_jpeg_turbo;

pub use decode::{
    decode_file, decode_file_with_route, linear_to_srgb, read_source_orientation,
    source_decoder_route, srgb_to_linear, thumbnail, DecodedImage, ExifInfo, SourceEncoding,
    SOURCE_DECODER_REVISION,
};
pub use raw::AsShotWb;
