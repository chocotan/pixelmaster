//! Independent AI pixel processing and immutable in-process tensor transport.
//! The caller owns source selection, model sessions, budget reservations and publication.
//! No loader, registry, IPC, source cache or SDK integration is installed here.
mod bridge;
mod jobs;
mod crop;
mod owned;
mod pipeline;
mod postprocess;
mod preprocess;
mod resources;
mod transactions;
mod uniform;

pub use bridge::{HostTensorBridge, OwnedModelExecutor, OwnedPreparedAiInput};
pub use crop::{CropPlan, GpuImage};
pub use owned::{OwnedAiArtifact, OwnedArtifactPayload, OwnedTensorBundle, TensorValues};
pub use pipeline::{shader_sources, AiRegionPass, SHADER_COMPONENTS};
pub use postprocess::PostprocessPlan;
pub use preprocess::{PreparePlan, Sampling};
pub use resources::{GpuPreparedTensor, ResourcePlan};
pub use transactions::{AiTicket, PrivateAiJob, PrivateBatchReceipt, SourceEpoch};
