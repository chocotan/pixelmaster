use pm_gpu_engine::GpuContext;
use wgpu::util::DeviceExt;
pub fn upload<T: bytemuck::Pod>(ctx: &GpuContext, data: &[T]) -> wgpu::Buffer {
    ctx.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("AI caller-owned fixture"),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE,
        })
}
pub fn rgba(w: u32, h: u32, kind: u32) -> Vec<u8> {
    (0..w * h)
        .flat_map(|i| {
            let x = i % w;
            let y = i / w;
            if kind == 1 {
                [73, 73, 73, 0]
            } else {
                [
                    (x * 17 + y * 13) as u8,
                    (x * 53 + y * 7) as u8,
                    (x * 3 + y * 71) as u8,
                    if i % 5 == 0 { 255 } else { 0 },
                ]
            }
        })
        .collect()
}
pub fn mask(w: u32, h: u32) -> Vec<u8> {
    (0..w * h)
        .map(|i| match i % 7 {
            0 => 0,
            1 => 127,
            2 => 128,
            _ => 255,
        })
        .collect()
}
