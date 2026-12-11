use pm_gpu_engine::{GpuContext, passes::portrait_beauty::{FrequencyPass, BeautyInputs, hlf_math::{self, Preset}, resource_plan::{BeautyResourcePlan, BeautyResources, MaskCoverage}}, texture_pool::TexturePool, uniforms::beauty::BeautyParams};

fn linear(byte: u8) -> f32 {
    let v = f32::from(byte) / 255.;
    if byte == 255 {1.} else if v <= 0.04045 {v / 12.92} else {((v+0.055)/1.055).powf(2.4)}
}
fn encoded_byte(linear: f32) -> u8 {
    let value = linear.clamp(0., 1.);
    let encoded = if value <= 0.0031308 { value * 12.92 } else { 1.055 * value.powf(1. / 2.4) - 0.055 };
    (encoded * 255.).round().clamp(0., 255.) as u8
}
fn texture(ctx: &GpuContext, size: [u32;2], format: wgpu::TextureFormat) -> wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor {
        label:Some("prepared HLF regression"), size:wgpu::Extent3d {width:size[0],height:size[1],depth_or_array_layers:1},
        mip_level_count:1,sample_count:1,dimension:wgpu::TextureDimension::D2,format,
        usage:wgpu::TextureUsages::TEXTURE_BINDING|wgpu::TextureUsages::STORAGE_BINDING|wgpu::TextureUsages::COPY_DST|wgpu::TextureUsages::COPY_SRC,view_formats:&[],
    })
}
fn upload(ctx: &GpuContext, image: &wgpu::Texture, bytes: &[u8], bpp: u32) {
    ctx.queue.write_texture(image.as_image_copy(),bytes,wgpu::TexelCopyBufferLayout {offset:0,bytes_per_row:Some(image.width()*bpp),rows_per_image:Some(image.height())},image.size());
}
#[test]
#[ignore = "GPU1 only: parent owns GPU numerical and performance regression"]
fn gpu_prepared_hlf_matches_scalar_preserves_f32_mask0_alpha_and_hdr() {
    assert_eq!(std::env::var("PM_GPU_INDEX").as_deref(),Ok("1"),"explicit parent-selected GPU1 is required");
    let ctx=GpuContext::new().unwrap();let size=[32u32,24];let n=(size[0]*size[1]) as usize;
    let mut source:Vec<[u8;3]>=(0..n).map(|i|[40+(i*37%180) as u8,50+(i*53%170) as u8,60+(i*23%160) as u8]).collect();
    let mut input:Vec<[f32;4]>=source.iter().enumerate().map(|(i,p)|[linear(p[0]),linear(p[1]),linear(p[2]),0.2+(i%7) as f32*0.1]).collect();
    for i in (n-96)..n {source[i]=[255;3];input[i][..3].copy_from_slice(&[1.25,2.,4.]);}
    let mut mask=vec![0u8;n*4];let mut face=vec![0u8;n];let mut body=vec![0u8;n];
    for y in 0..size[1] {for x in 0..size[0] {
        let i=(y*size[0]+x) as usize;
        if (4..28).contains(&x) && (3..23).contains(&y) {
            let m=if (14..18).contains(&x) {[128,0,128,0]} else if y<13 {[255,0,0,0]} else {[0,0,255,0]};
            mask[i*4..i*4+4].copy_from_slice(&m);face[i]=m[0];body[i]=m[2];
        }
    }}
    let controls=[[45.,72.,70.,0.],[70.,35.,80.,0.]];
    let params=BeautyParams {face_hl:controls[0],body_hl:controls[1],..Default::default()};
    let bound_area=24.*10.;let scale=hlf_math::area_gain(bound_area*100./(size[0]*size[1]) as f32);
    // Face coverage in the overlap columns extends down to row22, so use its actual project bounds.
    let positions:Vec<_>=face.iter().enumerate().filter(|(_,m)|**m>0).map(|(i,_)|[(i%size[0] as usize) as u32,(i/size[0] as usize) as u32]).collect();
    let widths=positions.iter().map(|p|p[0]).max().unwrap()-positions.iter().map(|p|p[0]).min().unwrap()+1;
    let heights=positions.iter().map(|p|p[1]).max().unwrap()-positions.iter().map(|p|p[1]).min().unwrap()+1;
    let scale_actual=hlf_math::area_gain((widths*heights) as f32*100./(size[0]*size[1]) as f32);assert_eq!(scale,scale_actual);
    let prepared:Vec<_>=[Preset::Face,Preset::Body].into_iter().enumerate().map(|(r,preset)|hlf_math::prepared(&source,if r==0 {&face} else {&body},None,size,hlf_math::resolve(size,size,preset,controls[r][2]/100.),controls[r][0]/100.,controls[r][1]/100.,scale_actual).unwrap()).collect();
    let expected:Vec<[u8;3]>=(0..n).map(|i|std::array::from_fn(|c| {
        let f=u32::from(face[i]);let b=u32::from(body[i]);if f.max(b)==0 {return source[i][c];}
        let value=|r:usize|u32::from(hlf_math::recombine(source[i][c],prepared[r].restored[i][c],prepared[r].high[i][c],255,controls[r][0]/100.,controls[r][1]/100.,scale_actual));
        let selected=if f==0 {value(1)} else if b==0 {value(0)} else {(value(0)*f+value(1)*b)/(f+b)};
        let p=f.max(b) as f32*hlf_math::INV255;
        (f32::from(source[i][c])*(1.-p)+selected as f32*p) as u8
    })).collect();
    let src=texture(&ctx,size,wgpu::TextureFormat::Rgba32Float);let out=texture(&ctx,size,wgpu::TextureFormat::Rgba32Float);
    let masks=texture(&ctx,size,wgpu::TextureFormat::Rgba8Unorm);let fields=texture(&ctx,size,wgpu::TextureFormat::Rgba32Float);
    let uv:Vec<[f32;4]>=(0..n).map(|i|[((i%size[0] as usize) as f32+0.5)/size[0] as f32,((i/size[0] as usize) as f32+0.5)/size[1] as f32,0.,0.]).collect();
    upload(&ctx,&src,bytemuck::cast_slice(&input),16);upload(&ctx,&masks,&mask,4);upload(&ctx,&fields,bytemuck::cast_slice(&uv),16);
    let plan=BeautyResourcePlan::new(size[0],size[1],&params,MaskCoverage::Present).unwrap();
    let mut pool=TexturePool::new(plan.reserved_bytes());pool.reserve_pipeline_assets(plan.reserved_bytes()-plan.temporary_bytes()).unwrap();
    let images:Vec<_>=plan.allocation_keys().iter().map(|k|pool.acquire(&ctx.device,*k).unwrap()).collect();
    let resources=BeautyResources {images:plan.images.iter().map(|i|&images[plan.allocation_slot(i.id)].texture).collect()};
    let pass=FrequencyPass::new(&ctx.device).unwrap();let inputs=BeautyInputs {face_mask:Some(&masks),source_fields:Some(&fields),coverage:MaskCoverage::Present,mask_revision:1,geometry_revision:1,canvas:size,tile_origin:[0,0]};
    let mut encoder=ctx.device.create_command_encoder(&Default::default());pass.encode(&ctx.device,&mut encoder,&src,&out,&params,&inputs,Some(&resources)).unwrap();
    let pitch=(size[0]*16).div_ceil(256)*256;
    let buffer=ctx.device.create_buffer(&wgpu::BufferDescriptor {label:Some("HLF F32 regression readback"),size:u64::from(pitch)*u64::from(size[1]),usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false});
    encoder.copy_texture_to_buffer(out.as_image_copy(),wgpu::TexelCopyBufferInfo {buffer:&buffer,layout:wgpu::TexelCopyBufferLayout {offset:0,bytes_per_row:Some(pitch),rows_per_image:Some(size[1])}},out.size());ctx.queue.submit([encoder.finish()]);
    let (tx,rx)=std::sync::mpsc::channel();buffer.slice(..).map_async(wgpu::MapMode::Read,move |r|tx.send(r).unwrap());ctx.device.poll(wgpu::Maintain::Wait);rx.recv().unwrap().unwrap();
    let mapped=buffer.slice(..).get_mapped_range();
    for y in 0..size[1] as usize {for x in 0..size[0] as usize {
        let i=y*size[0] as usize+x;let offset=y*pitch as usize+x*16;
        let actual:[f32;4]=std::array::from_fn(|c|f32::from_le_bytes(mapped[offset+c*4..offset+c*4+4].try_into().unwrap()));
        assert_eq!(actual[3].to_bits(),input[i][3].to_bits(),"alpha {i}");
        if face[i].max(body[i])==0 {for c in 0..3 {assert_eq!(actual[c].to_bits(),input[i][c].to_bits(),"mask0 {i}/{c}");}}
        else {for c in 0..3 {
            let wanted=linear(expected[i][c])+(input[i][c]-1.).max(0.);
            assert!((actual[c]-wanted).abs()<=2e-5,"prepared F32 {i}/{c}: {} vs {wanted}",actual[c]);
            let base = actual[c] - (input[i][c] - 1.).max(0.);
            assert_eq!(encoded_byte(base), expected[i][c], "prepared RGB8 maxLSB=0 {i}/{c}");
        }}
    }}
    println!("prepared RGB8: {} channels checked, maxLSB=0; mask0/alpha bits unchanged; HDR residual once", face.iter().zip(&body).filter(|(f,b)| **f>0 || **b>0).count()*3);
    drop(mapped);buffer.unmap();ctx.check().unwrap();
}
