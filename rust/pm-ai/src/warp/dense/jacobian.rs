//! Jacobian fold-prevention relaxation and post-relaxation corner-fold guard
//! for dense backward displacement fields.

mod corner_guard;
mod metrics;
mod relax;
mod scratch;

pub(super) use corner_guard::{
    enforce_corner_fold_and_convergence_guard, enforce_corner_fold_and_convergence_guard_with_pin,
    enforce_corner_guard_for_lift,
};
#[cfg(test)]
pub(super) use relax::enforce_jacobian_safety;
pub(super) use relax::{enforce_jacobian_safety_in_bbox, enforce_jacobian_safety_in_bbox_with_pin};
