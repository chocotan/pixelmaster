use super::{ExportPoint,JobSnapshotCurrent,PreparedS2Canvas};
use crate::{export::{moisture_consumer::VerifiedReader,portrait_checkpoint::CheckpointLedger,
    portrait_stream::{PortraitStreamPlan,SemanticReader,StreamCandidate,StreamInputs,StreamPoint}},
    passes::portrait_beauty::statistics::PortraitStatistics,texture_pool::TexturePool,GpuContext};
use anyhow::{ensure,Result};
use std::sync::Arc;
struct SemanticBorrow<'a>(&'a mut dyn SemanticReader);
impl SemanticReader for SemanticBorrow<'_> {
    fn read_taps(&mut self,w:crate::export::SourceWindow,d:&mut[u8])->Result<()> {self.0.read_taps(w,d)}
    fn descriptor(&self)->crate::export::portrait_stream::SemanticDescriptor {self.0.descriptor()}
    fn verify(&self)->Result<()> {self.0.verify()}
    fn read_window(&mut self,w:crate::export::SourceWindow,d:&mut[u8])->Result<()> {self.0.read_window(w,d)}
}
struct VerifiedBorrow<'a>(&'a mut dyn VerifiedReader);
impl crate::export::SourceReader for VerifiedBorrow<'_> {
    fn descriptor(&self)->crate::export::SourceDescriptor {self.0.descriptor()}
    fn read_window(&mut self,w:crate::export::SourceWindow,d:&mut[u8])->Result<()> {self.0.read_window(w,d)}
}
impl VerifiedReader for VerifiedBorrow<'_> {
    fn verify(&self)->Result<()> {self.0.verify()}
}

impl PreparedS2Canvas {
    /// Consumes S2's private scene/fields after S3's final use. Global checkpoints,
    /// dominant, Moisture OriginalCanvas and all 60 stages stay in the existing DAG.
    #[allow(clippy::too_many_arguments)]
    pub fn run_portrait<'ctx>(mut self,ctx:&'ctx GpuContext,pool:&mut TexturePool,plan:&PortraitStreamPlan,
        face_body:&mut dyn VerifiedReader,hlf_mask:Option<&mut dyn VerifiedReader>,occupancy:&mut dyn VerifiedReader,semantics:Option<&mut dyn SemanticReader>,
        statistics:Option<&PortraitStatistics>,directory:&std::path::Path,ledger:Arc<dyn CheckpointLedger>,
        current:&impl JobSnapshotCurrent)->Result<StreamCandidate<'ctx>> {
        let epoch=plan.epoch();epoch.validate()?;
        ensure!(Arc::ptr_eq(self.scene.ledger(),&ledger)&&Arc::ptr_eq(self.source_fields.ledger(),&ledger),"S2/S3 do not share the actual same ledger Arc");
        ensure!(crate::export::SourceReader::descriptor(&self.scene)==epoch.source&&crate::export::SourceReader::descriptor(&self.source_fields)==epoch.fields
            && self.geometry.canvas_size==epoch.prepared.key.canvas,
            "S3 epoch differs from actual prepared S2 scene/fields/global canvas");
        let pins=&self.snapshot.pins;
        ensure!(epoch.pins.source==pins.source&&epoch.pins.provider==pins.provider&&epoch.pins.model==pins.model
            && epoch.pins.executable==pins.executable&&epoch.pins.assets==pins.assets&&epoch.pins.shader==pins.shaders
            && epoch.pins.ai_aux==pins.ai_aux&&epoch.pins.tensor==pins.tensor,
            "S3 stream pins differ from the immutable product SourceSnapshot");
        current.check(&self.snapshot,ExportPoint::BeforeTile)?;
        let mut hlf = hlf_mask.map(VerifiedBorrow);
        let mut semantic = semantics.map(SemanticBorrow);
        let mut inputs=StreamInputs {source:&mut self.scene,fields:&mut self.source_fields,face_body,
            hlf_mask:hlf.as_mut().map(|r|r as &mut dyn VerifiedReader),occupancy,
            semantics:semantic.as_mut().map(|r|r as &mut dyn SemanticReader),statistics};
        let result=plan.run(ctx,pool,&mut inputs,directory,ledger,|_,event|current.check(&self.snapshot,match event.point {
            StreamPoint::BeforeStage=>ExportPoint::BeforeTile,StreamPoint::BeforeGather=>ExportPoint::BeforeGather,
            StreamPoint::GpuProgress=>ExportPoint::BeforeSubmit,StreamPoint::AfterGpu=>ExportPoint::AfterGpu,
            StreamPoint::AfterSeal=>ExportPoint::BeforeSink,StreamPoint::BeforePublish=>ExportPoint::BeforeCommit,
        }))?;
        current.check(&self.snapshot,ExportPoint::AfterGpu)?;Ok(result)
    }
}
