pub mod makeup;
pub mod portrait;
pub mod relight;
pub mod color;
pub mod denoise;
pub mod geometry;
pub mod local;
pub mod raw_denoise;
pub mod local_color;
pub mod custom_mask;
pub mod skin;
pub mod beauty;
pub mod tone;
pub mod warp;

#[derive(Clone, Debug, Default)]
pub struct RenderParams {
    pub geometry: geometry::GeometryParams,
    pub denoise: denoise::DenoiseParams,
    pub tone: tone::ToneParams,
    pub color: color::ColorParams,
    pub relight: relight::RelightParams,
}
