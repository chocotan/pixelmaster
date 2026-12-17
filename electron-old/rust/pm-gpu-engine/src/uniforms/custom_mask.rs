//! Uniforms stay small; variable-size records/slot controls are readonly storage.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RasterParams {
    pub source_proxy: [u32; 4],
    pub semantics: [u32; 4],
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct OverlayParams {
    pub extent_slot: [u32; 4],
    pub affine_x: [f32; 4],
    pub affine_y: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Slot {
    pub bounds: [u32; 4],
    pub controls: [f32; 4],
}
// All members are plain four-element arrays, without implicit padding.
unsafe impl bytemuck::Zeroable for RasterParams {}
unsafe impl bytemuck::Pod for RasterParams {}
unsafe impl bytemuck::Zeroable for OverlayParams {}
unsafe impl bytemuck::Pod for OverlayParams {}
unsafe impl bytemuck::Zeroable for Slot {}
unsafe impl bytemuck::Pod for Slot {}
