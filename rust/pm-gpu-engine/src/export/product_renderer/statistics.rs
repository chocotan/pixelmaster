use super::{ExportPoint,JobSnapshot,JobSnapshotCurrent,RasterReader,Reservation};
use crate::{export::{portrait_checkpoint::{CheckpointLedger,CheckpointMemory},SourceReader,SourceWindow},
    passes::{portrait_beauty::statistics::{self,PortraitStatistics,StatisticsKey,StatisticsMask,StatisticsSource,StatisticsOrigin},
        skin_tone::{SkinMeanSource,SkinMeanPixels}}};
use anyhow::{ensure,Result};
use std::sync::Arc;

pub struct GlobalPortraitStatistics {pub statistics:Option<PortraitStatistics>,pub snapshot:JobSnapshot,pub mip_level:u32}
/// Same original <=512 SourceAnalysis mip and the same existing robust producer as Core.
/// No tile/warped/S2/S3 scene is ever measured here.
#[allow(clippy::too_many_arguments)]
pub fn measure_global_portrait_statistics(mip:&mut RasterReader,mip_level:u32,
    face:Option<StatisticsMask<'_>>,semantics:Option<StatisticsMask<'_>>,key:StatisticsKey,
    ledger:Arc<dyn CheckpointLedger>,snapshot:&JobSnapshot,current:&impl JobSnapshotCurrent)->Result<GlobalPortraitStatistics> {
    snapshot.validate()?;key.validate()?;
    let d=mip.descriptor();
    ensure!(Arc::ptr_eq(mip.ledger(),&ledger)&&d.extent.width.max(d.extent.height)<=512
        && d.element_type==pm_render_contract::ElementType::F32&&d.encoding==pm_render_contract::SourceEncoding::LinearSrgb
        && d.identity==(snapshot.revisions.source_id,snapshot.revisions.source_revision)
        && key.source_id==d.identity.0&&key.source_revision==d.identity.1&&key.source_analysis_revision==snapshot.revisions.source_analysis_revision
        && key.denoise_bits==0f32.to_bits(),"portrait statistics are not the actual original global analysis mip/key");
    let _host=Reservation::new(ledger,CheckpointMemory {host_bytes:d.extent.pixels()*160+65536,..Default::default()})?;
    current.check(snapshot,ExportPoint::BeforeGather)?;mip.verify()?;
    let mut bytes=vec![0;d.extent.pixels()as usize*16];mip.read_window(SourceWindow {origin:[0,0],extent:d.extent},&mut bytes)?;
    current.check(snapshot,ExportPoint::AfterGather)?;
    let pixels:Vec<[f32;4]>=bytes.chunks_exact(16).map(|p|std::array::from_fn(|c|f32::from_le_bytes(p[c*4..c*4+4].try_into().unwrap()))).collect();
    let statistics=statistics::measure_portrait_statistics(StatisticsSource {pixels:SkinMeanSource {extent:[d.extent.width,d.extent.height],pixels:SkinMeanPixels::LinearF32(&pixels)},origin:StatisticsOrigin::Original},face,semantics,key)?;
    mip.verify()?;current.check(snapshot,ExportPoint::AfterGather)?;
    Ok(GlobalPortraitStatistics {statistics,snapshot:snapshot.clone(),mip_level})
}
