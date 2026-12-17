use bytemuck::{Pod, Zeroable};

/// All geometry remains f32/i32; never store coordinates in fp16 images.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct RepairParams {
    pub extent: [u32; 4],
    pub roi: [u32; 4],
    pub gather: [i32; 4],
    pub operation: [u32; 4],
    pub brush: [f32; 4],
    pub offset_eye: [f32; 4],
    pub eye: [f32; 4],
    pub flags: [u32; 4],
}
const _: () = assert!(std::mem::size_of::<RepairParams>() == 128);
const _: () = assert!(std::mem::size_of::<RepairParams>() <= 512);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct CompositionParams {
    pub source_atlas: [u32; 4],
    pub flags: [u32; 4],
    pub controls: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<CompositionParams>() == 48);
const _: () = assert!(std::mem::size_of::<CompositionParams>() <= 512);
