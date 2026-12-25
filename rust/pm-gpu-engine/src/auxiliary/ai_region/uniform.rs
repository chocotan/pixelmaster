#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Uniform {
    pub source: [u32; 4],
    pub output: [u32; 4],
    pub params: [u32; 4],
    pub row0: [f32; 4],
    pub row1: [f32; 4],
    pub letterbox: [f32; 4],
}
unsafe impl bytemuck::Zeroable for Uniform {}
unsafe impl bytemuck::Pod for Uniform {}
const _: () = assert!(std::mem::size_of::<Uniform>() == 96);
const _: () = assert!(std::mem::size_of::<Uniform>() <= 512);
