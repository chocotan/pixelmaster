//! Renderer state is part of the active in-process backend contract.
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RendererState {
    Starting,
    Ready,
    Rendering,
    Restarting,
    Unavailable,
}
