use super::{CompositionInputs,CompositionPlan};
use crate::texture_pool::{TexturePool,DEFAULT_TEXTURE_BUDGET};
use anyhow::{ensure,Result};
use wgpu::util::DeviceExt;
/// External images/banks and the maximum live staging capacity.
/// Standalone callers charge all of them; Core may explicitly borrow existing pool reservations.
#[derive(Clone,Copy,Debug)]
pub struct CallerReservation {pub external_bytes:u64,pub staging_bytes:u64}
impl CallerReservation {
    pub fn for_inputs(original:&wgpu::Texture,output:&wgpu::Texture,inputs:&CompositionInputs<'_>,staging_bytes:u64)->Result<Self> {
        let mut textures=vec![original,output];
        textures.extend(inputs.beauty.face_mask);textures.extend(inputs.beauty.source_fields);textures.extend(inputs.inpaint.map(|p|p.occupancy));
        let mut unique=Vec::new();let mut external_bytes=0;
        for t in textures {if !unique.contains(&t) {external_bytes+=texture_bytes(t)?;unique.push(t);}}
        external_bytes+=inputs.semantics.map_or(0,|s|s.buffer.size());
        Ok(Self {external_bytes,staging_bytes})
    }
}
pub struct CompositionAllocation {
    pub(super) textures:Vec<wgpu::Texture>,
    pub(super) buffers:Vec<wgpu::Buffer>,
    pub(super) high_lut:Option<wgpu::Buffer>,
    pub(super) moisture_table:Option<wgpu::Buffer>,
    pub(super) key:super::super::correction::CorrectionKey,
    pub(super) params:crate::uniforms::beauty::BeautyParams,
    pub(super) caller:CallerReservation,
    reserved:u64,
    borrowed: CallerReservation,
}
impl CompositionPlan {
    /// Reserve the complete physical plan before the first GPU allocation.
    /// The returned images/buffers belong to the caller, never the node/cache.
    pub fn allocate(&self,device:&wgpu::Device,pool:&mut TexturePool,key:super::super::correction::CorrectionKey,caller:CallerReservation)->Result<CompositionAllocation> {
        self.allocate_borrowing(device, pool, key, caller, CallerReservation { external_bytes: 0, staging_bytes: 0 })
    }
    /// `borrowed` is the exact subset already charged by the caller's live texture,
    /// sidecar and staging reservations. Those leases must outlive GPU completion.
    pub fn allocate_borrowing(&self,device:&wgpu::Device,pool:&mut TexturePool,key:super::super::correction::CorrectionKey,caller:CallerReservation,borrowed:CallerReservation)->Result<CompositionAllocation> {
        ensure!(borrowed.external_bytes <= caller.external_bytes && borrowed.staging_bytes <= caller.staging_bytes, "S3 borrowed reservation exceeds caller resources");
        ensure!(borrowed.external_bytes.checked_add(borrowed.staging_bytes).is_some_and(|v| v <= pool.allocated_bytes()), "S3 borrowed resources are not covered by the live pool");
        let mut out=CompositionAllocation {textures:vec![],buffers:vec![],high_lut:None,moisture_table:None,key,params:self.params,caller,reserved:0,borrowed};
        if self.is_identity() {return Ok(out);}
        key.validate()?;ensure!(key.canvas==self.size,"S3 allocation key canvas mismatch");
        for k in &self.allocation_keys {ensure!(k.width.max(k.height)<=device.limits().max_texture_dimension_2d && k.width.div_ceil(8)<=device.limits().max_compute_workgroups_per_dimension && k.height.div_ceil(8)<=device.limits().max_compute_workgroups_per_dimension,"S3 allocation exceeds texture/dispatch device limits");}
        for s in &self.moisture.slots {ensure!(s.bytes<=u64::from(device.limits().max_storage_buffer_binding_size) && s.bytes<=device.limits().max_buffer_size,"S3 moisture nonlocal full-canvas buffer exceeds device limits; tiles unsupported");}
        let reserved=self.reserved_bytes().checked_add(caller.external_bytes-borrowed.external_bytes).and_then(|v|v.checked_add(caller.staging_bytes-borrowed.staging_bytes)).ok_or_else(||anyhow::anyhow!("S3 allocation reservation overflow"))?;
        ensure!(pool.allocated_bytes().checked_add(reserved).is_some_and(|v|v<=DEFAULT_TEXTURE_BUDGET),"S3 complete caller reservation exceeds global 384 MiB");
        pool.reserve_pipeline_assets(pool.pipeline_asset_bytes().checked_add(reserved).ok_or_else(||anyhow::anyhow!("S3 budget overflow"))?)?;
        out.reserved=reserved;
        for k in &self.allocation_keys {
            out.textures.push(device.create_texture(&wgpu::TextureDescriptor {label:Some("S3 caller physical lifetime slot"),size:wgpu::Extent3d {width:k.width,height:k.height,depth_or_array_layers:1},mip_level_count:1,sample_count:1,dimension:wgpu::TextureDimension::D2,format:k.format,usage:wgpu::TextureUsages::TEXTURE_BINDING|wgpu::TextureUsages::STORAGE_BINDING|wgpu::TextureUsages::COPY_SRC|wgpu::TextureUsages::COPY_DST,view_formats:&[]}));
        }
        for s in &self.moisture.slots {out.buffers.push(device.create_buffer(&wgpu::BufferDescriptor {label:Some("S3 caller packed lifetime slot"),size:s.bytes,usage:wgpu::BufferUsages::STORAGE,mapped_at_creation:false}));}
        if self.high_lut {out.high_lut=Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label:Some("S3 exact high-frequency LUT"),contents:super::super::surface_lut::high_frequency_codes(),usage:wgpu::BufferUsages::STORAGE}));}
        if !self.moisture.is_identity() {out.moisture_table=Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label:Some("S3 fixed integer moisture tables"),contents:&super::super::moisture::table_bytes(),usage:wgpu::BufferUsages::STORAGE}));}
        Ok(out)
    }
}
impl CompositionAllocation {
    pub fn image(&self,plan:&CompositionPlan,logical:usize)->&wgpu::Texture {&self.textures[plan.images[logical].physical_slot]}
    pub fn reserved_bytes(&self)->u64 {self.reserved}
    pub(super) fn covered_bytes(&self)->u64 {self.reserved+self.borrowed.external_bytes+self.borrowed.staging_bytes}
    /// After GPU completion, release owned resources and their shared reservation.
    pub fn release(self,pool:&mut TexturePool)->Result<()> {
        ensure!(pool.pipeline_asset_bytes()>=self.reserved,"S3 caller reservation was released prematurely");
        for t in &self.textures {t.destroy();}for b in &self.buffers {b.destroy();}if let Some(b)=&self.high_lut {b.destroy();}if let Some(b)=&self.moisture_table {b.destroy();}
        pool.reserve_pipeline_assets(pool.pipeline_asset_bytes()-self.reserved)
    }
}
pub(super) fn texture(device:&wgpu::Device,t:&wgpu::Texture)->Result<()> {
    ensure!(t.width()>0 && t.height()>0 && t.width().max(t.height())<=device.limits().max_texture_dimension_2d && t.dimension()==wgpu::TextureDimension::D2 && t.depth_or_array_layers()==1 && t.mip_level_count()==1 && t.sample_count()==1,"S3 full-canvas single-image texture contract");Ok(())
}
fn texture_bytes(t:&wgpu::Texture)->Result<u64> {
    ensure!(t.depth_or_array_layers()==1 && t.mip_level_count()==1 && t.sample_count()==1,"S3 external reservation requires single images");
    let bytes=match t.format() {wgpu::TextureFormat::Rgba32Float=>16,wgpu::TextureFormat::Rgba16Float|wgpu::TextureFormat::Rg32Float=>8,wgpu::TextureFormat::Rgba8Unorm|wgpu::TextureFormat::Rgba8Uint=>4,_=>anyhow::bail!("S3 unsupported external format")};
    Ok(u64::from(t.width())*u64::from(t.height())*bytes)
}
