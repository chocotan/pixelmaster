use super::{ExportResourceBorrow, Reservation};
use crate::{aux::local_controls::{upload_mask, MaskMetadata, PackedMask, UploadedMask},
    export::{moisture_consumer::VerifiedReader, portrait_checkpoint::CheckpointMemory,
        portrait_stream::{SemanticDescriptor, SemanticReader}, SourceDescriptor, SourceReader, SourceWindow},
    texture_pool::ExternalReservation};
use anyhow::{ensure, Result};
use pm_render_contract::{ElementType, RenderExtent, SourceEncoding};
use std::sync::Arc;

pub(super) struct MaskBank {
    pub metadata: MaskMetadata, pub bytes: Arc<[u8]>, pub revision: u64,
    gpu: UploadedMask, _gpu: ExternalReservation, _host: Reservation,
}
impl MaskBank {
    pub fn new(r: &mut ExportResourceBorrow<'_>, metadata: MaskMetadata, bytes: Arc<[u8]>, revision: u64) -> Result<Self> {
        ensure!(metadata.byte_len()? == bytes.len() as u64 && revision > 0, "invalid actual export mask material");
        let charge = r.pool.reserve_external(metadata.packed_byte_len()?)?;
        let host = Reservation::new(r.ledger.clone(), CheckpointMemory {buffer_bytes:metadata.packed_byte_len()?, ..Default::default()})?;
        let gpu = upload_mask(&r.context.device, metadata, &bytes, metadata.packed_byte_len()?)?;
        r.context.queue.submit([]);r.context.device.poll(wgpu::Maintain::Wait);r.context.check()?;
        Ok(Self {metadata,bytes,revision,gpu,_gpu:charge,_host:host})
    }
    pub fn packed(&self) -> PackedMask<'_> {self.gpu.as_mask()}
    pub fn reader(&self, source_id:u64) -> BankReader {
        BankReader {metadata:self.metadata,bytes:self.bytes.clone(),source_id,revision:self.revision}
    }
}
pub(super) struct BankReader {pub metadata:MaskMetadata,pub bytes:Arc<[u8]>,pub source_id:u64,pub revision:u64}
impl BankReader {
    fn read(&self,w:SourceWindow,out:&mut[u8])->Result<()> {
        w.validate(RenderExtent {width:self.metadata.width,height:self.metadata.height})?;
        let stride=w.extent.width as usize*self.metadata.channels as usize;
        ensure!(out.len()==stride*w.extent.height as usize,"mask/semantic window layout differs");
        for (y,row) in out.chunks_exact_mut(stride).enumerate() {
            let start=((w.origin[1] as usize+y)*self.metadata.width as usize+w.origin[0] as usize)*self.metadata.channels as usize;
            row.copy_from_slice(&self.bytes[start..start+stride]);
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
    fn verify(&self)->Result<()> {ensure!(self.metadata.channels==68&&self.metadata.byte_len()?==self.bytes.len()as u64,"actual semantic bank requires 4x17 channels");Ok(())}
    fn read_window(&mut self,w:SourceWindow,out:&mut[u8])->Result<()> {self.read(w,out)}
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
