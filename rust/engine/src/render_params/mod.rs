//! Validate editor parameters before rendering or applying presets.
use crate::{AdjustParams, LOCAL_ADJUSTMENT_RECORDS};
pub use crate::color_math::{grading_wheel, wb_linear_gains};

mod finite;
pub(crate) mod local;
mod validation;
pub use validation::validate_finite_params;
pub(crate) use validation::RecipeValidator;
#[cfg(test)]
mod tests;
