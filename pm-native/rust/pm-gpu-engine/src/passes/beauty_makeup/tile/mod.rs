//! Global-coordinate S6 windows, derived from the unchanged production components.
mod factory;
mod pipeline;
mod plan;
mod source;
pub use factory::{
    MakeupTileCandidate, MakeupTileFactory, MakeupTileImages, MakeupTileInputs, MakeupTileNode,
    MakeupTileTexture,
};
pub use plan::{
    MakeupTileBudget, MakeupTileDomain, MakeupTilePlan, MakeupTileProducerKey,
    MakeupTileReservation, MakeupTileWindow,
};
pub use source::{tile_shader_from_components, tile_shader_source};
