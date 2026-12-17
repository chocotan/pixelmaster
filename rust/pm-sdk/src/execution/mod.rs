//! Shared execution materials. Facade wiring and legacy algorithms live outside this module.
mod artifact;
mod cache;
mod exchange;
mod model_output;
mod plan;
mod source;
mod stage;

pub use artifact::*;
pub use cache::*;
pub use exchange::*;
pub(crate) use model_output::*;
pub use plan::*;
pub use source::*;
pub use stage::*;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod model_output_tests;
