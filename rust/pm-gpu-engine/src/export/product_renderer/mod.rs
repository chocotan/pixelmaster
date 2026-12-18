//! Production export ownership and transaction primitives. Pixel algorithms stay in their passes.
mod raster;
mod export_resources;
mod materials;
mod product_job;
mod raw_ledger;
pub use raw_ledger::RawExportLedger;
pub use export_resources::{ExportResourceBorrow, BoundedSourceOwner, ExportWorkError};
pub use product_job::with_product_renderer;
mod transaction;
mod snapshot;
mod reservation;
mod gpu;
mod mips;
mod guide;
mod statistics;
mod pose;
mod keys;
pub use keys::{source_fields_producer, source_fields_producer_with_optical};
pub use pose::measure_original_poses;
pub use statistics::{measure_global_portrait_statistics, GlobalPortraitStatistics};
mod checked_reader;
mod prepare;
mod portrait;
mod windows;
mod source_windows;
mod renderer;
mod render_tile;

pub use windows::ProductWindows;
pub use source_windows::ProductSourceWindows;
pub use renderer::{ExportProductRenderer, ProductResources};

pub use guide::{measure_tone_statistics, prepare_detail_guide, GlobalDetailGuide, GlobalToneStatistics};
pub use prepare::{PreparedS2Canvas, RepairCanvas, S1S2Factory};

pub use gpu::WindowBytes;
pub(crate) use mips::OriginalLinear16Reader;
pub use mips::{source_mip_shader_source, OriginalLinearReader, SourceMipFactory, SourceMipSet};

pub use raster::{RasterReader, TypedRaster};
pub use reservation::Reservation;
pub use snapshot::{ExportPoint, JobSnapshot, JobSnapshotCurrent, ProducerPins};
pub use transaction::{execute_to_raster, ExportResult, PrivateOutput, TransactionalEncoder};
