//! Bounded export orchestration. Product registration and pipeline adaptation are separate.
mod halo;
mod hdr;
mod memory;
pub mod moisture_consumer;
pub mod moisture_pyramid;
pub mod portrait_checkpoint;
pub mod portrait_dominant;
pub mod portrait_stream;
pub mod product_renderer;
mod render;
mod source_window;
mod tiles;

pub use halo::Halo;
pub use hdr::{ExportFormat, HdrColorMetadata, OutputContract, TilePixels};
pub use memory::{adaptive_export_gpu_limit, MemoryAudit, ResourceRequirements};
pub use render::{ExportJob, ExportReport, RenderedTile, TileRenderer, TileRequest, TileSink};
pub use source_window::{
    AffineSource, Sampling, SliceSource, SourceDescriptor, SourceReader, SourceWindow,
    SourceWindowData, SourceWindowPlanner,
};
pub use tiles::{
    adaptive_core_edge, step_down_core_edge, Tile, TilePlan, DEFAULT_CORE_EDGE,
};
