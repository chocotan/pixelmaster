use super::{ExportResourceBorrow, Reservation};
use crate::{aux::local_controls::{upload_mask, MaskMetadata, PackedMask, UploadedMask},
    export::{moisture_consumer::VerifiedReader, portrait_checkpoint::CheckpointMemory,
        portrait_stream::{SemanticDescriptor, SemanticReader}, SourceDescriptor, SourceReader, SourceWindow},
    texture_pool::{ExternalReservation, TexturePool}, GpuContext};
use anyhow::{ensure, Result};
use pm_render_contract::{ElementType, RenderExtent, SourceEncoding};
use std::sync::Arc;

enum MaskGpu {
    Uploaded {
        mask: UploadedMask,
        _charge: ExternalReservation,
    },
    Shared(wgpu::Buffer, MaskMetadata, u64),
}

pub(super) struct MaskBank {
    pub metadata: MaskMetadata, pub bytes: Arc<[u8]>, pub revision: u64,
    gpu: Option<MaskGpu>, _host: Reservation,
}
impl MaskBank {
    pub fn new_host(r: &ExportResourceBorrow<'_>, metadata: MaskMetadata, bytes: Arc<[u8]>, revision: u64) -> Result<Self> {
        metadata.validate_bytes(&bytes)?;
        ensure!(revision > 0, "invalid actual export mask material");
        let host = Reservation::new(r.ledger.clone(), CheckpointMemory {buffer_bytes:bytes.len().div_ceil(4) as u64*4, ..Default::default()})?;
        Ok(Self {metadata,bytes,revision,gpu:None,_host:host})
    }
    pub fn prepare_gpu(&mut self, ctx: &GpuContext, pool: &mut TexturePool, real_gpu: bool, shared: Option<PackedMask<'_>>) -> Result<()> {
        if self.gpu.is_some() { return Ok(()); }
        if real_gpu {
            let expected = self.bytes.len() as u64;
            if let Some(s) = shared.filter(|s| s.metadata == self.metadata && s.byte_len == expected) {
                self.gpu = Some(MaskGpu::Shared(s.buffer.clone(), s.metadata, s.byte_len));
                return Ok(());
            }
            let packed = expected.div_ceil(4)*4;
            let charge = pool.reserve_external(packed)?;
            let gpu = upload_mask(&ctx.device, self.metadata, &self.bytes, packed)?;
            ctx.queue.submit([]); ctx.device.poll(wgpu::Maintain::Wait); pool.confirm_allocations(); ctx.check()?;
            self.gpu = Some(MaskGpu::Uploaded { mask: gpu, _charge: charge });
            return Ok(());
        }
        let channels = if self.metadata.is_semantic() {pm_render_contract::semantics::BANK_STRIDE as u32} else {self.metadata.channels};
        let ph_meta = MaskMetadata { width: 1, height: 1, channels };
        let ph_len = ph_meta.byte_len()? as usize;
        let ph_packed = ph_meta.packed_byte_len()?;
        let charge = pool.reserve_external(ph_packed)?;
        let zeros = vec![0u8; ph_len];
        let gpu = upload_mask(&ctx.device, ph_meta, &zeros, ph_packed)?;
        ctx.queue.submit([]); ctx.device.poll(wgpu::Maintain::Wait); pool.confirm_allocations(); ctx.check()?;
        self.gpu = Some(MaskGpu::Uploaded { mask: gpu, _charge: charge });
        Ok(())
    }
    pub fn packed(&self) -> PackedMask<'_> {
        match self.gpu.as_ref().expect("export mask GPU residency prepared") {
            MaskGpu::Uploaded { mask, .. } => mask.as_mask(),
            MaskGpu::Shared(buffer, metadata, byte_len) => PackedMask { buffer, metadata: *metadata, byte_len: *byte_len },
        }
    }
    pub fn reader(&self, source_id:u64) -> BankReader {
        BankReader {metadata:self.metadata,bytes:self.bytes.clone(),source_id,revision:self.revision,face_exclusion:None}
    }
}
pub(super) struct BankReader {
    pub metadata:MaskMetadata, pub bytes:Arc<[u8]>, pub source_id:u64, pub revision:u64,
    face_exclusion: Option<Arc<[u8]>>,
}
impl BankReader {
    pub fn with_face_exclusion(mut self, exclusion: Option<Arc<[u8]>>) -> Result<Self> {
        ensure!(self.metadata.channels == 4 && exclusion.as_ref().is_none_or(|m| m.len() == self.bytes.len() / 4),
            "invalid S3 export skin exclusion extent");
        self.face_exclusion = exclusion;
        Ok(self)
    }
    fn read(&self,w:SourceWindow,out:&mut[u8])->Result<()> {
        w.validate(RenderExtent {width:self.metadata.width,height:self.metadata.height})?;
        let stride=w.extent.width as usize*self.metadata.channels as usize;
        ensure!(out.len()==stride*w.extent.height as usize,"mask/semantic window layout differs");
        for (y,row) in out.chunks_exact_mut(stride).enumerate() {
            let start=((w.origin[1] as usize+y)*self.metadata.width as usize+w.origin[0] as usize)*self.metadata.channels as usize;
            row.copy_from_slice(&self.bytes[start..start+stride]);
            if let Some(mask) = &self.face_exclusion {
                pm_render_contract::semantics::attenuate_face_skin(row, &mask[start/4..(start+stride)/4]);
            }
        } Ok(())
    }
}
impl SourceReader for BankReader {
    fn descriptor(&self)->SourceDescriptor {SourceDescriptor {extent:RenderExtent {width:self.metadata.width,height:self.metadata.height},
        identity:(self.source_id,self.revision),encoding:SourceEncoding::GammaSrgb,element_type:ElementType::U8}}
    fn read_window(&mut self,w:SourceWindow,out:&mut[u8])->Result<()> {ensure!(self.metadata.channels==4,"RGBA reader requires actual four channels");self.read(w,out)}
}
impl VerifiedReader for BankReader {fn verify(&self)->Result<()> {ensure!(self.metadata.byte_len()?==self.bytes.len()as u64,"mask bytes differ");Ok(())}}
impl SemanticReader for BankReader {
    fn descriptor(&self)->SemanticDescriptor {SemanticDescriptor {extent:RenderExtent {width:self.metadata.width,height:self.metadata.height},source_id:self.source_id,revision:self.revision}}
    fn verify(&self)->Result<()> {
        ensure!(self.metadata.is_semantic(),"actual semantic bank required");
        self.metadata.validate_bytes(&self.bytes)?;
        Ok(())
    }
    fn read_window(&mut self,w:SourceWindow,out:&mut[u8])->Result<()> {
        ensure!(self.metadata.channels==pm_render_contract::semantics::BANK_STRIDE as u32,"ROI1 requires compact tap reads");
        self.read(w,out)
    }
    fn read_taps(&mut self,w:SourceWindow,out:&mut[u8])->Result<()> {
        let width=self.metadata.width;
        w.validate(RenderExtent {width,height:self.metadata.height})?;
        let bank=pm_render_contract::semantics::Bank::new(&self.bytes,width as usize,self.metadata.height as usize)
            .ok_or_else(||anyhow::anyhow!("invalid semantic bank"))?;
        crate::export::portrait_stream::pack_taps(bank,width,w,out)
    }
}
/// Address-only source occupancy view of the accepted repair rectangles. No canvas allocation.
pub(super) struct OccupancyReader {pub descriptor:SourceDescriptor,pub rectangles:Vec<[u32;4]>}
impl SourceReader for OccupancyReader {
    fn descriptor(&self)->SourceDescriptor {self.descriptor}
    fn read_window(&mut self,w:SourceWindow,out:&mut[u8])->Result<()> {
        w.validate(self.descriptor.extent)?;
        ensure!(out.len()==w.extent.pixels()as usize*4,"occupancy window layout differs");
        for (y,row) in out.chunks_exact_mut(w.extent.width as usize*4).enumerate() {
            for (x,p) in row.chunks_exact_mut(4).enumerate() {
                let at=[w.origin[0]+x as u32,w.origin[1]+y as u32];let mut selected=0;
                for (index,r) in self.rectangles.iter().enumerate() {if at[0]>=r[0]&&at[1]>=r[1]&&at[0]-r[0]<r[2]&&at[1]-r[1]<r[3] {selected=index as u8+1;}}
                p.copy_from_slice(&[selected,0,0,0]);
            }
        } Ok(())
    }
}
impl VerifiedReader for OccupancyReader {fn verify(&self)->Result<()> {
    ensure!(self.rectangles.len()<=16 && self.descriptor.element_type==ElementType::U8
        && self.descriptor.identity.0>0 && self.descriptor.identity.1>0,"invalid accepted byte occupancy");
    RenderExtent::source(self.descriptor.extent.width,self.descriptor.extent.height)?;Ok(())
}}
#[cfg(test)] mod tests {
    use super::*;
    #[test] fn occupancy_uses_last_covering_rectangle_even_for_zero_strength() ->Result<()> {
        let mut r=OccupancyReader {descriptor:SourceDescriptor {extent:RenderExtent {width:5,height:3},identity:(3,7),encoding:SourceEncoding::GammaSrgb,element_type:ElementType::U8},rectangles:vec![[1,0,3,3],[2,1,2,1]]};
        let mut b=[0;5*3*4];r.read_window(SourceWindow {origin:[0,0],extent:r.descriptor.extent},&mut b)?;
        assert_eq!(b.chunks_exact(4).map(|p|p[0]).collect::<Vec<_>>(),[0,1,1,1,0,0,1,2,2,0,0,1,1,1,0]);Ok(())
    }
}
