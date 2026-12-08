use half::f16;
use pm_gpu_engine::{passes::s1_geometry::{window::*, SourceWindowFactory}, GpuContext};
use std::path::Path;
pub fn texture(ctx: &GpuContext, size: [u32;2], format: wgpu::TextureFormat) -> wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor { label:Some("source-window QA"),
        size:wgpu::Extent3d{width:size[0],height:size[1],depth_or_array_layers:1},mip_level_count:1,sample_count:1,
        dimension:wgpu::TextureDimension::D2,format,usage:wgpu::TextureUsages::TEXTURE_BINDING|wgpu::TextureUsages::COPY_DST|wgpu::TextureUsages::COPY_SRC
            |if matches!(format,wgpu::TextureFormat::Rgba16Float|wgpu::TextureFormat::Rgba32Float){wgpu::TextureUsages::STORAGE_BINDING}else{wgpu::TextureUsages::empty()},view_formats:&[]})
}
pub fn upload(ctx:&GpuContext,tex:&wgpu::Texture,bytes:&[u8],bpp:u32) {
    ctx.queue.write_texture(wgpu::TexelCopyTextureInfo{texture:tex,mip_level:0,origin:wgpu::Origin3d::ZERO,aspect:wgpu::TextureAspect::All},bytes,
        wgpu::TexelCopyBufferLayout{offset:0,bytes_per_row:Some(tex.width()*bpp),rows_per_image:Some(tex.height())},tex.size());
    ctx.queue.submit([]);ctx.device.poll(wgpu::Maintain::Wait);
}
pub fn read(ctx:&GpuContext,tex:&wgpu::Texture)->Vec<u8> {
    let bpp=if tex.format()==wgpu::TextureFormat::Rgba16Float{8}else{16};
    let row=tex.width()*bpp;let pitch=row.div_ceil(256)*256;
    let buffer=ctx.device.create_buffer(&wgpu::BufferDescriptor{label:None,size:u64::from(pitch)*u64::from(tex.height()),
        usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false});
    let mut encoder=ctx.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(wgpu::TexelCopyTextureInfo{texture:tex,mip_level:0,origin:wgpu::Origin3d::ZERO,aspect:wgpu::TextureAspect::All},
        wgpu::TexelCopyBufferInfo{buffer:&buffer,layout:wgpu::TexelCopyBufferLayout{offset:0,bytes_per_row:Some(pitch),rows_per_image:Some(tex.height())}},tex.size());
    ctx.queue.submit(Some(encoder.finish()));let(tx,rx)=std::sync::mpsc::channel();
    buffer.slice(..).map_async(wgpu::MapMode::Read,move|r|{let _=tx.send(r);});ctx.device.poll(wgpu::Maintain::Wait);rx.recv().unwrap().unwrap();
    let mapped=buffer.slice(..).get_mapped_range();let out=mapped.chunks_exact(pitch as usize).flat_map(|r|r[..row as usize].iter().copied()).collect();
    drop(mapped);buffer.unmap();ctx.check().unwrap();out
}
pub fn floats(bytes:&[u8],format:wgpu::TextureFormat)->Vec<f32> {
    if format==wgpu::TextureFormat::Rgba16Float {bytes.chunks_exact(2).map(|s|f16::from_le_bytes(s.try_into().unwrap()).to_f32()).collect()}
    else{bytes.chunks_exact(4).map(|s|f32::from_le_bytes(s.try_into().unwrap())).collect()}
}
pub fn write_f32(path:impl AsRef<Path>,values:&[f32]) {std::fs::write(path,bytemuck::cast_slice(values)).unwrap();}
pub fn load_f32(path:impl AsRef<Path>)->Vec<f32> {floats(&std::fs::read(path).unwrap(),wgpu::TextureFormat::Rgba32Float)}
pub fn render(ctx:&GpuContext,factory:&SourceWindowFactory,pool:&mut pm_gpu_engine::texture_pool::TexturePool,binding:&SourceWindowBinding,
    bytes:&[u8],warp:Option<GeometryWindowTexture<'_>>,mask:Option<GeometryWindowTexture<'_>>,format:wgpu::TextureFormat)->(Vec<u8>,Vec<u8>) {
    let output=texture(ctx,binding.domain().render_extent,format);let fields=texture(ctx,binding.domain().render_extent,wgpu::TextureFormat::Rgba32Float);
    let mut reader=pm_gpu_engine::export::SliceSource::new(binding.descriptor(),bytes,
        binding.descriptor().extent.width as usize*binding.descriptor().bytes_per_pixel().unwrap() as usize).unwrap();
    factory.render(ctx,pool,binding,&mut reader,GeometryWindowTexture::new(&ctx.device,&output,0),Some(GeometryWindowTexture::new(&ctx.device,&fields,0)),warp,mask,SourceWindowBudget::default(),&std::sync::atomic::AtomicBool::new(false)).unwrap();
    (read(ctx,&output),read(ctx,&fields))
}
