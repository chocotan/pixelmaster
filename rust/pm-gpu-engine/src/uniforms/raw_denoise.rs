//! RAW denoise stays f32, including model tensors, statistics and camera RGB.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RawDenoiseUniform {
    pub source: [u32; 4],
    pub tile: [i32; 4],
    pub edges: [u32; 4],
    pub region: [u32; 4],
    pub output: [u32; 4],
    pub cfa: [u32; 4],
    pub levels: [f32; 4],
    pub black: [f32; 4],
    pub wb: [f32; 4],
    pub camera: [[f32; 4]; 3],
}
unsafe impl bytemuck::Zeroable for RawDenoiseUniform {}
unsafe impl bytemuck::Pod for RawDenoiseUniform {}
const _: () = assert!(std::mem::size_of::<RawDenoiseUniform>() == 192);
const _: () = assert!(std::mem::size_of::<RawDenoiseUniform>() <= 512);
