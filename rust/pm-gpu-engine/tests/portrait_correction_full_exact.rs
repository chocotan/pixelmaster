//! Reuse the existing strict assertions with evidence paths isolated for Task58.
#[path = "composition/contracts.rs"]
mod contracts;
#[path = "support/portrait_exact/hessian_exact_correction_cases.rs"]
mod correction;
#[path = "composition/diagnostics.rs"]
mod diagnostics;
#[path = "support/portrait_exact/hessian_exact_composition_cases.rs"]
mod native;
#[path = "unification/support.rs"]
mod support;
