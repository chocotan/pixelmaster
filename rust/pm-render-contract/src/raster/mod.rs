//! CPU mask primitives over row-major slices. Callers own image formats,
//! semantic thresholds, work scheduling and the final effect strength.

mod blur;
mod component;
mod convolution;
mod distance;
mod morphology;
mod polygon;

pub use blur::{
    box_mean_clipped, clamped_mean_line, reflect101, reflected_mean_line, triangular_blur_u8,
};
pub use component::for_each_component;
pub use convolution::{gaussian_weights, Border, SeparableKernel};
pub use distance::{squared_distance_to_mask, DistanceLine};
pub use morphology::{dilate_disk, BoxWindow, Morphology};
pub use polygon::{integer_contour, polygon_mask_8, PolygonMask};
