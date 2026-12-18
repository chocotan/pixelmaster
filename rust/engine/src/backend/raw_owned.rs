//! Typed owned RAW facade; SDK needs no direct GPU dependency or backend downcast.
pub use pm_gpu_engine::{
    aux::{ai_region::{HostTensorBridge,SourceEpoch,OwnedModelExecutor},
        raw_denoise::{image::{ImageEpoch,ModelIdentity,RawImagePlan,ImageStats,RawPublicationKey},job::ModelRuntimeMemory}},
    raw_publication::{PreparedRawSource,RawAmountRequest,RawPublicationRequest,RawReauthorizationRequest,
        RawSourceStamp,RawPublicationPaths,RawPublicationBudget,RawHostBudget,RawHostReservation,RawDiskQuota,
        RawResidentMemory,RawSessionMemory,RawOnlyResident,RawRuntimeProducer,SourceLineage,SharedSourceReader},
    export::{SourceDescriptor,SourceReader,SourceWindow},
};
pub use crate::dcp::gpu::{prepare_raw_dcp,DcpKey,DcpTable,PreparedDcp};
use anyhow::{ensure,Result};
use pm_render_contract::{ElementType,RenderExtent,SourceEncoding};
use std::sync::{Arc,Mutex};

/// Retains the EXACT caller-owned profiled original Arc, never doc.decoded by default.
/// Capture after successful DCP/source load and retain across amount publication.
/// This mirrors SourcePyramid's original F16 sanitation without a full F32 clone.
pub fn developed_original_reader(source:Arc<crate::DecodedImage>,identity:(u64,u64),host:&RawHostBudget)->Result<SharedSourceReader> {
    RenderExtent::source(source.width,source.height)?;
    ensure!(identity.0>0&&identity.1>0&&source.encoding==SourceEncoding::LinearSrgb,"RAW original must have an explicit identity and developed linear profile");
    let bytes=u64::from(source.width)*u64::from(source.height)*8;
    ensure!(source.pixels_f16.len()as u64==bytes,"RAW original F16 layout differs");
    let reservation=host.reserve(bytes)?;
    Ok(Arc::new(Mutex::new(Box::new(DevelopedOriginal{source,identity,_host:reservation}))))
}
struct DevelopedOriginal {source:Arc<crate::DecodedImage>,identity:(u64,u64),_host:RawHostReservation}
impl SourceReader for DevelopedOriginal {
    fn descriptor(&self)->SourceDescriptor {SourceDescriptor{extent:RenderExtent{width:self.source.width,height:self.source.height},identity:self.identity,encoding:SourceEncoding::LinearSrgb,element_type:ElementType::F32}}
    fn read_window(&mut self,w:SourceWindow,out:&mut[u8])->Result<()> {
        ensure!(out.len()==w.byte_len(self.descriptor())?,"RAW original destination layout differs");
        let row=w.extent.width as usize*16;
        for(y,dest)in out.chunks_exact_mut(row).enumerate() {
            let start=((w.origin[1]as usize+y)*self.source.width as usize+w.origin[0]as usize)*8;
            for(pixel,src)in dest.chunks_exact_mut(16).zip(self.source.pixels_f16[start..start+row/2].chunks_exact(8)) {
                for c in 0..4 {let v=half::f16::from_le_bytes([src[c*2],src[c*2+1]]).to_f32();
                    let v=if v.is_finite(){v}else{0.};let v=if c==3 {v.clamp(0.,1.)}else{v.max(0.)};
                    pixel[c*4..c*4+4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }Ok(())
    }
}
#[cfg(test)] mod tests {
    use super::*;
    #[test] fn profiled_original_arc_has_bounded_reads_and_owns_one_host_charge()->Result<()> {
        let bytes:Vec<u8>=[0.1234f32,70000.,-1.,0.375,2.,3.,4.,1.].into_iter().flat_map(|v|half::f16::from_f32(v).to_le_bytes()).collect();
        let source=Arc::new(crate::DecodedImage{width:2,height:1,pixels_f16:bytes,encoding:SourceEncoding::LinearSrgb,as_shot_wb:None,format:"profiled".into(),exif:Default::default(),optical:None});
        let host=RawHostBudget::new(16);let reader=developed_original_reader(source.clone(),(71,9),&host)?;
        assert_eq!(Arc::strong_count(&source),2);assert_eq!(host.used_bytes(),16);
        let clone=reader.clone();let mut bytes=[0u8;16];reader.lock().unwrap().read_window(SourceWindow{origin:[1,0],extent:RenderExtent{width:1,height:1}},&mut bytes)?;
        let expected:Vec<u8>=[2f32,3.,4.,1.].into_iter().flat_map(f32::to_le_bytes).collect();assert_eq!(bytes.as_slice(),expected);
        drop(reader);assert_eq!(host.used_bytes(),16);drop(clone);assert_eq!(host.used_bytes(),0);assert_eq!(Arc::strong_count(&source),1);Ok(())
    }
}
