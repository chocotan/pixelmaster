//! Synthetic tests for the real bounded HLF executor; no photo/model/private oracle.
use super::*;
use crate::{
    export::{SourceDescriptor, SourceReader, portrait_checkpoint::{CheckpointEpoch,CheckpointMemory,CheckpointLedger}},
    passes::portrait_beauty::{composition::{CompositionPlan,Operation,TextureRef},correction::CorrectionKey,resource_plan::MaskCoverage,statistics::{StatisticsKey,StatisticsOrigin}},
    uniforms::{beauty::BeautyParams,skin::ActiveFace},
};
use pm_render_contract::{ElementType,RenderExtent,SourceEncoding};
use std::sync::Mutex;

fn params()->BeautyParams {BeautyParams {face_hl:[57.,72.,73.,0.],body_hl:[68.,34.,38.,0.],..Default::default()}}
fn epoch(size:[u32;2],p:&BeautyParams)->StreamEpoch {
    let extent=RenderExtent {width:size[0],height:size[1]};
    let key=CorrectionKey {source_id:101,source_revision:3,mask_revision:7,geometry_revision:9,repair_revision:0,canvas:size};
    let descriptor=|extent,revision,element_type,encoding|SourceDescriptor {extent,identity:(101,revision),element_type,encoding};
    StreamEpoch {
        prepared:CheckpointEpoch {key,analysis_revision:13,prepared_revision:17,mip_level:0,mip_revision:19,mip_extent:extent},
        source:descriptor(extent,3,ElementType::F32,SourceEncoding::LinearSrgb),
        fields:descriptor(extent,9,ElementType::F32,SourceEncoding::LinearSrgb),
        face_body:descriptor(extent,7,ElementType::U8,SourceEncoding::GammaSrgb),
        hlf_mask:None,
        occupancy:descriptor(RenderExtent {width:1,height:1},1,ElementType::U8,SourceEncoding::GammaSrgb),
        semantics:None,statistics:StatisticsKey::new([101,3],13,7,1,ActiveFace::All,StatisticsOrigin::Original).unwrap(),
        pins:StreamPins {source:[1;32],provider:[2;32],model:[3;32],executable:[4;32],assets:[5;32],shader:[6;32],ai_aux:[7;32],tensor:[8;32],upstream_params:[9;32],rules8_current:[10;32],device_revision:1},
        params_bits:StreamEpoch::parameter_bits(p),output_revision:23,moisture:None,
    }
}
fn plan(size:[u32;2],edge:u32)->PortraitStreamPlan {
    let p=params();PortraitStreamPlan::new(CompositionPlan::new_for_canvas(size[0],size[1],2048,2048,&p,MaskCoverage::Present).unwrap(),epoch(size,&p),edge).unwrap()
}
#[test]
fn hlf_bounded_topology_tracks_each_domain_and_global_statistics() {
    for size in [[63,41],[62,42],[3,6]] {for edge in [1,7,31,512] {
        let plan=plan(size,edge);let readout=plan.pipeline_plan().unwrap();assert_eq!(readout.len(),plan.composition().dispatch_count());
        let mut resized=false;let mut reduced=0;
        for operation in plan.composition().operations() {let Operation::Compute(op)=operation else {continue};if op.module!="frequency" {continue;}
            assert_eq!(super::hlf::word(&op.uniform,44).unwrap(),0,"{} must keep the runtime-zero FMA barrier",op.entry);
            let output=plan.operation_extent(op).unwrap();
            if op.entry=="resize_byte" {resized|=output!=plan.epoch.source.extent;}
            if op.entry=="mean_rows" {assert_eq!([output.width,output.height],[3,size[1]]);continue;}
            if op.entry=="mean_finish" {reduced+=1;assert_eq!([output.width,output.height],[3,1]);}
            let tile_edge=if op.entry=="mean_finish" {edge.max(3)} else {edge};
            let windows:Vec<_>=plan.domain_windows(output,tile_edge).collect();
            assert_eq!(windows.iter().map(|w|w.extent.pixels()).sum::<u64>(),output.pixels());
            if op.entry=="mean_finish" {assert_eq!(windows.len(),1);}
            for core in windows {for (binding,r) in &op.textures {if let TextureRef::Image(id)=r {
                let input=plan.hlf_window(op,*binding,*id,core).unwrap();let k=plan.composition().images[*id].key;
                input.validate_bounds(RenderExtent {width:k.width,height:k.height}).unwrap();
                if matches!(op.entry,"mean_finish"|"reconstruct_byte") && *binding==4 {assert_eq!(input.origin,[0,0]);assert_eq!([input.extent.width,input.extent.height],[3,if op.entry=="mean_finish" {size[1]} else {1}]);}
                if op.entry=="resize_byte" {assert_resize_taps(op,core,input);}
            }}}
        }
        assert!(resized);assert_eq!(reduced,2);
    }}
}
fn assert_resize_taps(op:&crate::passes::portrait_beauty::composition::Compute,core:SourceWindow,input:SourceWindow) {
    let word=|b:&[u8],i|super::hlf::word(b,i).unwrap();let output=[word(&op.uniform,0),word(&op.uniform,4)];let source=[word(&op.uniform,8),word(&op.uniform,12)];
    for axis in 0..2 {let length=if axis==0 {core.extent.width} else {core.extent.height};
        for coordinate in core.origin[axis]..core.origin[axis]+length {
            let taps=if source==output.map(|v|v*2) {[coordinate*2,coordinate*2+1]} else {
                let offset=if axis==0 {0} else {output[0]};let base=word(&op.data,(offset+coordinate) as usize*16) as i32;let limit=source[axis] as i32-1;
                let first=base.clamp(0,limit);let second=if axis==0 {(first+1).min(limit)} else {(base+1).clamp(0,limit)};[first as u32,second as u32]
            };
            let length=if axis==0 {input.extent.width} else {input.extent.height};
            for tap in taps {assert!(tap>=input.origin[axis] && tap<input.origin[axis]+length,"resize omitted {tap} in {input:?}");}
        }
    }
}
#[test]
fn hlf_bounded_memory_stays_within_existing_limit_at_100mp_and_padded_edge() {
    for size in [[10000,10000],[16384,6],[129,81]] {for edge in [1,31,512] {
        let plan=plan(size,edge);let memory=plan.memory_plan().unwrap();
        assert!(memory.texture_bytes+memory.buffer_bytes<crate::texture_pool::DEFAULT_TEXTURE_BUDGET,"{size:?}/{edge}: {memory:?}");
        assert!(memory.buffer_bytes>=crate::passes::portrait_beauty::hlf_math::LUT_BYTES);
        assert!(memory.host_bytes>=crate::passes::portrait_beauty::hlf_math::LUT_BYTES);
        let graph=plan.pipeline_plan().unwrap();assert!(graph.iter().any(|s|s.module=="frequency" && s.entry=="mean_finish" && s.extent==[3,1]));
        if size[0]==16384 {assert!(plan.composition().images.iter().any(|i|i.key.width==16386));}
    }}
}
#[test]
fn hlf_bounded_empty_coverage_has_no_lut_residency() {
    let p=params();let size=[63,41];
    let native=CompositionPlan::new(size[0],size[1],&p,MaskCoverage::Empty).unwrap();
    let plan=PortraitStreamPlan::new(native,epoch(size,&p),13).unwrap();
    assert!(plan.composition().is_identity());assert!(!plan.has_hlf());
    assert!(plan.memory_plan().unwrap().buffer_bytes<crate::passes::portrait_beauty::hlf_math::LUT_BYTES);
}
#[test]
fn hlf_bounded_dispatch_grids_match_production_entry_workgroups() {
    assert_eq!(super::gpu::dispatch_grid("frequency","surface",[31,19]),[1,1]);
    assert_eq!(super::gpu::dispatch_grid("frequency","surface",[65,19]),[2,1]);
    assert_eq!(super::gpu::dispatch_grid("frequency","mean_finish",[3,1]),[1,1]);
    assert_eq!(super::gpu::dispatch_grid("frequency","triangular",[31,19]),[4,3]);
    assert_eq!(PlaneDescriptor {image:0,extent:RenderExtent {width:3,height:17},kind:PlaneKind::IntegerRgba32}.bytes_per_pixel(),16);
}

#[test]
fn hlf_bounded_uint_spool_preserves_nonzero_fourth_lane_and_padded_domain() {
    let directory=std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/portrait-hlf/bounded-cpu-spool");std::fs::create_dir_all(&directory).unwrap();
    for (size,edge) in [([3u32,4u32],1u32),([3,4],2),([16386,1],512)] {
        let counts=Arc::new(Ledger::default());let ledger:Arc<dyn CheckpointLedger>=counts.clone();
        let mut spool=super::spool::Spool::create(&directory.join(format!("{}-{}-{edge}",size[0],std::process::id())),PlaneDescriptor {image:0,extent:RenderExtent {width:size[0],height:size[1]},kind:PlaneKind::IntegerRgba32},edge,ledger).unwrap();
        for y in (0..size[1]).step_by(edge as usize) {for x in (0..size[0]).step_by(edge as usize) {
            let core=SourceWindow {origin:[x,y],extent:RenderExtent {width:edge.min(size[0]-x),height:edge.min(size[1]-y)}};
            let bytes:Vec<u8>=(0..core.extent.pixels()).flat_map(|i|[i as u32+x,0x12345678,y,100_000_000].into_iter().flat_map(u32::to_le_bytes)).collect();spool.write_next(core,&bytes).unwrap();
        }}
        spool.seal().unwrap();let bytes=spool.bytes(SourceWindow {origin:[size[0]-1,0],extent:RenderExtent {width:1,height:1}}).unwrap();assert_eq!(u32::from_le_bytes(bytes[12..16].try_into().unwrap()),100_000_000);drop(spool);assert_eq!(*counts.live.lock().unwrap(),CheckpointMemory::default());
    }
}

#[derive(Default)]
struct Ledger {live:Mutex<CheckpointMemory>}
impl CheckpointLedger for Ledger {
    fn reserve(&self,m:&CheckpointMemory)->anyhow::Result<()> {let mut v=self.live.lock().unwrap();v.texture_bytes+=m.texture_bytes;v.buffer_bytes+=m.buffer_bytes;v.host_bytes+=m.host_bytes;v.spool_bytes+=m.spool_bytes;Ok(())}
    fn release(&self,m:&CheckpointMemory) {let mut v=self.live.lock().unwrap();v.texture_bytes-=m.texture_bytes;v.buffer_bytes-=m.buffer_bytes;v.host_bytes-=m.host_bytes;v.spool_bytes-=m.spool_bytes;}
}
struct Reader {descriptor:SourceDescriptor,bytes:Vec<u8>,bpp:usize,max_pixels:u64}
impl SourceReader for Reader {
    fn descriptor(&self)->SourceDescriptor {self.descriptor}
    fn read_window(&mut self,w:SourceWindow,out:&mut[u8])->anyhow::Result<()> {
        w.validate(self.descriptor.extent)?;anyhow::ensure!(out.len()==w.extent.pixels() as usize*self.bpp,"synthetic reader length");self.max_pixels=self.max_pixels.max(w.extent.pixels());
        for (dy,row) in out.chunks_exact_mut(w.extent.width as usize*self.bpp).enumerate() {let start=((w.origin[1] as usize+dy)*self.descriptor.extent.width as usize+w.origin[0] as usize)*self.bpp;row.copy_from_slice(&self.bytes[start..start+row.len()]);}Ok(())
    }
}
impl crate::export::moisture_consumer::VerifiedReader for Reader {fn verify(&self)->anyhow::Result<()> {Ok(())}}
fn texture(ctx:&GpuContext,size:[u32;2],format:wgpu::TextureFormat)->wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor {label:Some("HLF full/stream exact"),size:wgpu::Extent3d {width:size[0],height:size[1],depth_or_array_layers:1},mip_level_count:1,sample_count:1,dimension:wgpu::TextureDimension::D2,format,usage:wgpu::TextureUsages::TEXTURE_BINDING|wgpu::TextureUsages::STORAGE_BINDING|wgpu::TextureUsages::COPY_DST|wgpu::TextureUsages::COPY_SRC,view_formats:&[]})
}
fn bpp(format:wgpu::TextureFormat)->u32 {match format {wgpu::TextureFormat::Rgba32Float|wgpu::TextureFormat::Rgba32Uint=>16,wgpu::TextureFormat::Rgba16Float=>8,_=>4}}
fn upload(ctx:&GpuContext,t:&wgpu::Texture,bytes:&[u8]) {ctx.queue.write_texture(t.as_image_copy(),bytes,wgpu::TexelCopyBufferLayout {offset:0,bytes_per_row:Some(t.width()*bpp(t.format())),rows_per_image:Some(t.height())},t.size());}
fn read(ctx:&GpuContext,t:&wgpu::Texture)->Vec<u8> {
    let row=t.width()*bpp(t.format());let pitch=row.div_ceil(256)*256;let buffer=ctx.device.create_buffer(&wgpu::BufferDescriptor {label:None,size:u64::from(pitch)*u64::from(t.height()),usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false});
    let mut encoder=ctx.device.create_command_encoder(&Default::default());encoder.copy_texture_to_buffer(t.as_image_copy(),wgpu::TexelCopyBufferInfo {buffer:&buffer,layout:wgpu::TexelCopyBufferLayout {offset:0,bytes_per_row:Some(pitch),rows_per_image:Some(t.height())}},t.size());ctx.queue.submit([encoder.finish()]);
    let (tx,rx)=std::sync::mpsc::channel();buffer.slice(..).map_async(wgpu::MapMode::Read,move |r|tx.send(r).unwrap());ctx.device.poll(wgpu::Maintain::Wait);rx.recv().unwrap().unwrap();let mapped=buffer.slice(..).get_mapped_range();let result=mapped.chunks_exact(pitch as usize).flat_map(|r|r[..row as usize].iter().copied()).collect();drop(mapped);buffer.unmap();ctx.check().unwrap();result
}
fn quantized_rgb8(bytes:&[u8])->Vec<u8> {
    bytes.chunks_exact(16).flat_map(|pixel|(0..3).map(move |c| {
        let v=f32::from_le_bytes(pixel[c*4..c*4+4].try_into().unwrap()).clamp(0.,1.);
        let encoded=if v<=0.0031308 {v*12.92} else {1.055*v.powf(1./2.4)-0.055};
        (encoded*255.).round().clamp(0.,255.) as u8
    })).collect()
}
fn compare(expected:&[u8],actual:&[u8],core:SourceWindow,width:u32,bpp:usize,label:&str) {
    assert_eq!(actual.len(),core.extent.pixels() as usize*bpp);
    for (dy,row) in actual.chunks_exact(core.extent.width as usize*bpp).enumerate() {
        let offset=((core.origin[1] as usize+dy)*width as usize+core.origin[0] as usize)*bpp;
        assert_eq!(row,&expected[offset..offset+row.len()],"full/stream exact {label} at {core:?}");
    }
}
#[test]
#[ignore="parent GPU1 only: global sums exceed u32 while no full image is allocated"]
fn hlf_bounded_gpu_global_integer_reduction_over_u32_zero_error() {
    assert_eq!(std::env::var("PM_GPU_INDEX").as_deref(),Ok("1"));let ctx=GpuContext::new().unwrap();
    let gpu=super::gpu::WindowGpu::new(&ctx,false).unwrap();let mut pool=TexturePool::new(crate::texture_pool::DEFAULT_TEXTURE_BUDGET);
    let height=10000u32;let width=10000u32;
    let words:Vec<[u32;4]>=(0..height).flat_map(|y|[[2_550_000,1_280_000,10_000,width],[2_540_000,1_280_000,20_000,width],[0,width,y,y+1]]).collect();
    let mut uniform=Vec::new();uniform.extend_from_slice(bytemuck::cast_slice(&[width,height,width,height]));uniform.extend_from_slice(bytemuck::cast_slice(&[0u32;4]));uniform.extend_from_slice(bytemuck::cast_slice(&[0f32;4]));uniform.extend_from_slice(bytemuck::cast_slice(&[0u32;4]));
    let core=SourceWindow {origin:[0,0],extent:RenderExtent {width:3,height:1}};let mut address=super::gpu::Address::new(core);address.input(4,[0,0],[3,height]);
    let uploads=[super::gpu::Upload {binding:4,extent:[3,height],format:wgpu::TextureFormat::Rgba32Uint,bytes:bytemuck::cast_slice(&words).to_vec()}];
    let mirror=texture(&ctx,[3,height],wgpu::TextureFormat::Rgba32Uint);upload(&ctx,&mirror,&uploads[0].bytes);
    assert_eq!(read(&ctx,&mirror),uploads[0].bytes,"u32 row upload/readback changed before reduction");mirror.destroy();drop(mirror);
    eprintln!("HLF global integer input row0={:?}",&words[..3]);
    if let Some(directory)=std::env::var_os("PM_HLF_STREAM_QA") {std::fs::create_dir_all(&directory).unwrap();let source=super::shader::actual_shader_sources().unwrap().into_iter().find(|(name,_)|*name=="frequency").unwrap().1;std::fs::write(std::path::Path::new(&directory).join("actual-frequency.wgsl"),source).unwrap();}
    let result=gpu.render(&ctx,&mut pool,"frequency","mean_finish",11,&uniform,&address,&uploads,&[],&[(9,wgpu::TextureFormat::Rgba32Uint)],&mut ||ctx.check()).unwrap();
    let actual:Vec<u32>=result[0].chunks_exact(4).map(|b|u32::from_le_bytes(b.try_into().unwrap())).collect();
    assert_eq!(actual,vec![255,128,1,100_000_000,254,128,2,1,crate::passes::portrait_beauty::hlf_math::area_gain(100.).to_bits(),0,0,0]);assert_eq!(pool.allocated_bytes(),0);
}

#[test]
#[ignore="parent GPU1 only: full vs bounded stream byte-exact at every stored HLF stage"]
fn hlf_bounded_gpu_full_vs_stream_every_stage_zero_error() {
    use crate::passes::portrait_beauty::{composition::*,BeautyInputs,NativeArithmetic,moisture::SourcePrecision,correction::InpaintProtection};
    assert_eq!(std::env::var("PM_GPU_INDEX").as_deref(),Ok("1"));
    let ctx=GpuContext::new().unwrap();let size=[63u32,41];let p=params();let epoch=epoch(size,&p);let n=(size[0]*size[1]) as usize;
    let pixels:Vec<[f32;4]>=(0..n).map(|i|[0.03+(i*37%180) as f32/255.,0.04+(i*53%170) as f32/255.,if i>n-126 {2.25} else {0.05+(i*23%160) as f32/255.},0.2+(i%7) as f32*0.1]).collect();
    let fields:Vec<[f32;4]>=(0..n).map(|i|[1.-((i%size[0] as usize) as f32+0.5)/size[0] as f32,((i/size[0] as usize) as f32+0.5)/size[1] as f32,0.,0.]).collect();
    let mask:Vec<u8>=(0..n).flat_map(|i| {let x=i%size[0] as usize;let y=i/size[0] as usize;if x<3 || y<2 {[0,255,0,0]} else if (25..38).contains(&x) {[128,0,220,0]} else if y<21 {[255,0,0,0]} else {[0,0,255,0]}}).collect();
    let input=texture(&ctx,size,wgpu::TextureFormat::Rgba32Float);let output=texture(&ctx,size,wgpu::TextureFormat::Rgba32Float);let masks=texture(&ctx,size,wgpu::TextureFormat::Rgba8Unorm);let coordinates=texture(&ctx,size,wgpu::TextureFormat::Rgba32Float);let occupancy=texture(&ctx,[1,1],wgpu::TextureFormat::Rgba8Uint);
    upload(&ctx,&input,bytemuck::cast_slice(&pixels));upload(&ctx,&masks,&mask);upload(&ctx,&coordinates,bytemuck::cast_slice(&fields));upload(&ctx,&occupancy,&[0;4]);
    let mut full=CompositionPlan::new_for_canvas(size[0],size[1],2048,2048,&p,MaskCoverage::Present).unwrap();
    // Preserve every logical output for raw intermediate comparison, rather than
    // reading an aliased texture after its last use.
    full.allocation_keys.clear();for image in &mut full.images {image.physical_slot=full.allocation_keys.len();full.allocation_keys.push(image.key);}
    let inputs=CompositionInputs {beauty:BeautyInputs {face_mask:Some(&masks),source_fields:Some(&coordinates),coverage:MaskCoverage::Present,mask_revision:7,geometry_revision:9,canvas:size,tile_origin:[0,0]},source_precision:SourcePrecision::LinearRgba32,key:epoch.prepared.key,inpaint:Some(InpaintProtection {occupancy:&occupancy,key:epoch.prepared.key}),statistics:None,statistics_key:epoch.statistics,semantics:None,hlf_mask:None};
    let mut pool=TexturePool::new(crate::texture_pool::DEFAULT_TEXTURE_BUDGET);
    let expected={let pass=CompositionPass::with_output_format_and_arithmetic(&ctx.device,wgpu::TextureFormat::Rgba32Float,NativeArithmetic::CanonicalSse41).unwrap();let caller=CallerReservation::for_inputs(&input,&output,&inputs,0).unwrap();let allocation=full.allocate(&ctx.device,&mut pool,epoch.prepared.key,caller).unwrap();let mut encoder=ctx.device.create_command_encoder(&Default::default());pass.encode(&ctx.device,&mut encoder,&input,&output,&full,&inputs,Some(&allocation)).unwrap();ctx.queue.submit([encoder.finish()]);ctx.device.poll(wgpu::Maintain::Wait);
        let mut expected=std::collections::HashMap::new();for (id,image) in full.images.iter().enumerate() {if image.first_dispatch!=usize::MAX {expected.insert(id,read(&ctx,allocation.image(&full,id)));}}expected.insert(full.images.len(),read(&ctx,&output));allocation.release(&mut pool).unwrap();assert_eq!(pool.working_set_bytes(),0,"full reference has a live resource lease after its fence");assert_eq!(pool.allocated_bytes(),pool.idle_cache_bytes(),"full reference retained a non-cache charge");pool.trim(true);expected};
    assert_eq!(pool.allocated_bytes(),0);
    for image in [input,output,masks,coordinates,occupancy] {image.destroy();}
    ctx.device.poll(wgpu::Maintain::Wait);
    let qa=std::env::var_os("PM_HLF_STREAM_QA").map(std::path::PathBuf::from).unwrap_or_else(||std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/portrait-hlf/bounded-stream"));std::fs::create_dir_all(&qa).unwrap();
    for edge in [13,29] {
        let plan=plan(size,edge);let counts=Arc::new(Ledger::default());let ledger:Arc<dyn CheckpointLedger>=counts.clone();let directory=qa.join(format!("edge-{edge}-{}",std::process::id()));std::fs::create_dir_all(&directory).unwrap();
        let mut source=Reader {descriptor:epoch.source,bytes:bytemuck::cast_slice(&pixels).to_vec(),bpp:16,max_pixels:0};let mut face_body=Reader {descriptor:epoch.face_body,bytes:mask.clone(),bpp:4,max_pixels:0};let mut fields=Reader {descriptor:epoch.fields,bytes:bytemuck::cast_slice(&fields).to_vec(),bpp:16,max_pixels:0};let mut occupancy=Reader {descriptor:epoch.occupancy,bytes:vec![0;4],bpp:4,max_pixels:0};
        let mut inputs=StreamInputs {source:&mut source,face_body:&mut face_body,hlf_mask:None,fields:&mut fields,occupancy:&mut occupancy,semantics:None,statistics:None};let final_id=full.images.len();let mut comparisons=0;
        let mut candidate=plan.run(&ctx,&mut pool,&mut inputs,&directory,ledger,|_,event| {
            if event.point==StreamPoint::AfterGpu {let id=event.image.unwrap();let (width,pixel_bytes)=if id==final_id {(size[0],16)} else {let k=full.images[id].key;(k.width,bpp(k.format) as usize)};
                compare(&expected[&id],event.bytes.unwrap(),event.window.unwrap(),width,pixel_bytes,event.entry);comparisons+=1;}
            Ok(())
        }).unwrap();
        assert!(comparisons>full.dispatch_count());assert_eq!(candidate.stats().stage_pixels.len(),full.dispatch_count());
        let mut rgb8_max=0u8;
        {let mut result=candidate.output().unwrap();for core in plan.windows() {
            let mut bytes=vec![0;core.extent.pixels() as usize*16];result.read_window(core,&mut bytes).unwrap();compare(&expected[&final_id],&bytes,core,size[0],16,"final F32");
            let mut original_tile=Vec::with_capacity(bytes.len());for dy in 0..core.extent.height {let start=(((core.origin[1]+dy)*size[0]+core.origin[0])*16) as usize;original_tile.extend_from_slice(&expected[&final_id][start..start+core.extent.width as usize*16]);}
            for (a,b) in quantized_rgb8(&bytes).into_iter().zip(quantized_rgb8(&original_tile)) {rgb8_max=rgb8_max.max(a.abs_diff(b));}
        }}
        assert_eq!(rgb8_max,0,"final quantized RGB8 maxLSB must be zero");
        eprintln!("HLF full/stream edge={edge}: zero-byte-error comparisons={comparisons}, RGB8 maxLSB={rgb8_max}, GPU pool peak={}, host lease={}",candidate.stats().pool_peak_bytes,candidate.stats().host_reserved_bytes);
        drop(candidate);drop(inputs);
        assert!(source.max_pixels<=u64::from(edge).pow(2));assert!(fields.max_pixels<=u64::from(edge).pow(2));
        assert_eq!(*counts.live.lock().unwrap(),CheckpointMemory::default());assert_eq!(pool.allocated_bytes(),0);assert_eq!(std::fs::read_dir(&directory).unwrap().count(),0);
    }
}
