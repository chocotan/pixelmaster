use pm_gpu_engine::{GpuContext,passes::{s1_geometry::{GeometryPass,GeometryTexture},s7_color_finish::ColorPass},uniforms::{geometry::GeometryParams,color::{ColorParams,ColorSidecars}}};
use half::f16;

pub fn texture(ctx: &GpuContext,size:[u32;2],format:wgpu::TextureFormat)->wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor { label:Some("warp contract"),size:wgpu::Extent3d {width:size[0],height:size[1],depth_or_array_layers:1},mip_level_count:1,sample_count:1,dimension:wgpu::TextureDimension::D2,format,usage:wgpu::TextureUsages::TEXTURE_BINDING|wgpu::TextureUsages::COPY_SRC|wgpu::TextureUsages::COPY_DST|if format==wgpu::TextureFormat::Rg32Float {wgpu::TextureUsages::empty()} else {wgpu::TextureUsages::STORAGE_BINDING},view_formats:&[] })
}
pub fn upload(ctx:&GpuContext,texture:&wgpu::Texture,bytes:&[u8],bpp:u32) {
    ctx.queue.write_texture(wgpu::TexelCopyTextureInfo {texture,mip_level:0,origin:wgpu::Origin3d::ZERO,aspect:wgpu::TextureAspect::All},bytes,wgpu::TexelCopyBufferLayout {offset:0,bytes_per_row:Some(texture.width()*bpp),rows_per_image:Some(texture.height())},texture.size());
    ctx.queue.submit([]);
}
pub fn read(ctx:&GpuContext,texture:&wgpu::Texture,bpp:u32)->Vec<u8> {
    let pitch=(texture.width()*bpp).div_ceil(256)*256;
    let buffer=ctx.device.create_buffer(&wgpu::BufferDescriptor {label:None,size:u64::from(pitch)*u64::from(texture.height()),usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false});
    let mut encoder=ctx.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(wgpu::TexelCopyTextureInfo {texture,mip_level:0,origin:wgpu::Origin3d::ZERO,aspect:wgpu::TextureAspect::All},wgpu::TexelCopyBufferInfo {buffer:&buffer,layout:wgpu::TexelCopyBufferLayout {offset:0,bytes_per_row:Some(pitch),rows_per_image:Some(texture.height())}},texture.size());
    ctx.queue.submit(Some(encoder.finish()));
    let (tx,rx)=std::sync::mpsc::channel();
    buffer.slice(..).map_async(wgpu::MapMode::Read,move |r|tx.send(r).unwrap());
    ctx.device.poll(wgpu::Maintain::Wait);rx.recv().unwrap().unwrap();
    let mapped=buffer.slice(..).get_mapped_range();
    let bytes=mapped.chunks_exact(pitch as usize).flat_map(|row|row[..texture.width() as usize*bpp as usize].iter().copied()).collect();
    drop(mapped);buffer.unmap();ctx.check().unwrap();bytes
}
pub fn source(ctx:&GpuContext,size:[u32;2])->(wgpu::Texture,Vec<f32>) {
    let values:Vec<f32>=(0..size[0]*size[1]).flat_map(|i| {
        let x=(i%size[0]) as f32/(size[0]-1) as f32;let y=(i/size[0]) as f32/(size[1]-1) as f32;
        [0.01+0.8*x,0.02+0.75*y,0.03+0.6*(0.7*x+0.3*y)+if i%13==0 {0.1}else{0.},0.2+0.8*x*y].map(|v|f16::from_f32(v).to_f32())
    }).collect();
    let tex=texture(ctx,size,wgpu::TextureFormat::Rgba16Float);
    let bytes:Vec<u8>=values.iter().flat_map(|v|f16::from_f32(*v).to_le_bytes()).collect();upload(ctx,&tex,&bytes,8);(tex,values)
}
pub fn sample(ctx:&GpuContext,geometry:&GeometryPass,color:&ColorPass,input:&wgpu::Texture,warp:&wgpu::Texture,source_size:[u32;2],size:[u32;2])->Vec<u8> {
    let linear=texture(ctx,size,wgpu::TextureFormat::Rgba16Float);let out=texture(ctx,size,wgpu::TextureFormat::Rgba8Unorm);
    let mut encoder=ctx.device.create_command_encoder(&Default::default());
    geometry.encode(&ctx.device,&mut encoder,input,&linear,&GeometryParams {full_size:source_size,canvas_size:size,..Default::default()},Some(GeometryTexture {texture:warp,revision:1}),None).unwrap();
    color.encode(&ctx.device,&mut encoder,&linear,input,&out,&ColorParams {canvas:[size[0] as f32,size[1] as f32,0.,0.],..Default::default()},&ColorSidecars::default()).unwrap();
    ctx.queue.submit(Some(encoder.finish()));read(ctx,&out,4)
}
pub fn floats(bytes:&[u8])->Vec<f32> {bytes.chunks_exact(4).map(|b|f32::from_le_bytes(b.try_into().unwrap())).collect()}
