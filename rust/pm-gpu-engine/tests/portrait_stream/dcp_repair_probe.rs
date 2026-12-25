//! Actual shared repair composition for the original DCP warped input; no Native feed.
use super::io;
use crate::{GpuContext,texture_pool::{TexturePool,DEFAULT_TEXTURE_BUDGET}};
use pm_gpu_engine::aux::repair::*;
use pm_render_contract::{MappingDescriptor,MappingRole,ElementType};
use std::{fs,path::Path};
pub fn compose(ctx:&GpuContext,prefix:&Path,scene_bytes:&[u8],field_bytes:&[u8])->Vec<u8> {
    let epoch=RepairEpoch {source_id:7,source_revision:1,inpaint_revision:1};
    let sizes=fs::read(format!("{}.patch-size",prefix.display())).unwrap();
    let sizes:Vec<u32>=sizes.chunks_exact(4).map(|b|u32::from_le_bytes(b.try_into().unwrap())).collect();
    let bytes=fs::read(format!("{}.patch",prefix.display())).unwrap();
    let descriptor=MappingDescriptor::tight(MappingRole::Sidecar,ElementType::U8,sizes[0],sizes[1],4,7,1).unwrap();
    let accepted=AcceptedRepairs::new(epoch,descriptor,&bytes).unwrap();
    let prepared=PreparedComposition::with_rgba_coverage(&accepted,[127,63],37.).unwrap();let plan=prepared.resource_plan();
    let mut pool=TexturePool::new(DEFAULT_TEXTURE_BUDGET);pool.reserve_sidecars(plan.total_bytes).unwrap();
    pool.reserve_staging(u64::from((127u32*16).div_ceil(256)*256)*63).unwrap();
    let scene=io::texture(&ctx.device,127,63,wgpu::TextureFormat::Rgba32Float);io::upload(ctx,&scene,scene_bytes);
    let fields=io::texture(&ctx.device,127,63,wgpu::TextureFormat::Rgba32Float);io::upload(ctx,&fields,field_bytes);
    let output=io::texture(&ctx.device,127,63,wgpu::TextureFormat::Rgba32Float);
    let coverage=io::texture(&ctx.device,127,63,wgpu::TextureFormat::Rgba32Float);
    let buffer=|size|ctx.device.create_buffer(&wgpu::BufferDescriptor {label:None,size,usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_DST,mapped_at_creation:false});
    let atlas=buffer(plan.atlas_bytes);let metadata=buffer(plan.metadata_bytes);
    let resources=CompositionResources {scene:&scene,geometry:SourceGeometry {epoch,texture:&fields},atlas:&atlas,metadata:&metadata,output:&output,coverage:&coverage};
    upload_composition(&ctx.queue,&prepared,&accepted,&resources,plan.total_bytes).unwrap();
    let pass=RepairCompositionPass::with_rgba_coverage(&ctx.device);let mut encoder=ctx.device.create_command_encoder(&Default::default());
    pass.encode(&ctx.device,&mut encoder,&prepared,epoch,&resources,plan.total_bytes).unwrap();
    let result=io::read(ctx,encoder,&output);ctx.check().unwrap();result
}
