use super::*;

fn compatible(original:&ImageEpoch,current:&ImageEpoch)->Result<()> {
    current.transaction.validate()?;
    ensure!(current.raw==original.raw && current.metadata==original.metadata && current.model==original.model,
        "RAW reauthorization changed raw/DCP/metadata/crop/model/session");
    let (a,b)=(&original.transaction,&current.transaction);
    ensure!(a.model==b.model && a.source_id==b.source_id && a.source_revision==b.source_revision
        && a.source_analysis_revision==b.source_analysis_revision && a.transform==b.transform,
        "RAW reauthorization changed source/development/transform lineage");
    Ok(())
}
impl WgpuRenderEngine {
    /// Parent holds its publication lock and supplies its COMPLETE current epoch.
    /// Only sidecar/tensor/AI epochs may advance; source, development and model stay exact.
    /// Uses zero NN tickets: the existing eight-ticket table and v1 receipt stay retired.
    pub fn reauthorize_raw_source(&self,r:RawReauthorizationRequest<'_>)->Result<SourceLineage> {
        compatible(r.lineage.evidence.plan.epoch(),&r.epoch)?;
        let inner=self.inner.lock().map_err(|_|anyhow!("GPU state poisoned"))?;
        let accepted=stamp(&inner)?;
        ensure!(accepted.content==r.lineage.accepted.content,"RAW accepted source replaced before reauthorization");
        r.bridge.with_source_lineage(&r.epoch.transaction,|| {
            (r.guard)(&r.epoch)?;self.context.check()?;
            let mut clean=r.lineage.evidence.cleaned.lock().map_err(|_|anyhow!("RAW cleaned evidence poisoned"))?;
            let candidate=clean.candidate.as_mut().context("RAW cleaned evidence missing")?;
            ensure!(candidate.epoch()==r.lineage.evidence.plan.epoch(),"RAW cleaned evidence identity changed");
            let d=candidate.cleaned().descriptor();
            let mut pixel=[0u8;16];
            candidate.cleaned().read_window(SourceWindow{origin:[d.extent.width-1,d.extent.height-1],extent:RenderExtent{width:1,height:1}},&mut pixel)?;
            Ok(SourceLineage{evidence:r.lineage.evidence.clone(),accepted,epoch:r.epoch.clone(),
                source:r.lineage.source.clone(),reusable:r.lineage.reusable.clone(),proxy_cache:Mutex::new(None)})
        })
    }
}
#[cfg(test)] mod tests {
    use super::*;
    #[test] fn reauthorization_allows_complete_ai_epoch_but_rejects_development_model_and_source()->Result<()> {
        use crate::aux::raw_denoise::image::ModelIdentity;
        use pm_render_contract::{AiTransaction,AiTransform,BayerMetadata,MappingDescriptor,MappingRole,TensorModel};
        let raw=MappingDescriptor::tight(MappingRole::Sidecar,ElementType::U16,4,4,1,71,9)?;
        let original=ImageEpoch{raw,metadata:BayerMetadata{cfa_channels:[[0,1],[3,2]],red_offset:[0,0],black:0,channel_black:[0;4],
            black_pattern_width:0,black_pattern_height:0,black_pattern:vec![],white_level:4095,daylight_wb:[1.;4],rgb_cam:[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.]],orientation:0,crop:[0,0,4,4]},
            model:ModelIdentity{session:1,weights_sha256:[1;32]},transaction:AiTransaction{model:TensorModel::RawNindBayer,request_id:1,source_id:71,source_revision:9,
                source_analysis_revision:5,tensor_revision:7,ai_revision:11,auxiliary_revision:13,transform:AiTransform{identity:1,output_width:4,output_height:4,source_from_output:[1.,0.,0.,0.,1.,0.]}}};
        let mut current=original.clone();current.transaction.request_id+=1;current.transaction.ai_revision+=1;current.transaction.tensor_revision+=1;current.transaction.auxiliary_revision+=1;
        compatible(&original,&current)?;
        let mut invalid=current.clone();invalid.metadata.rgb_cam[0][0]=0.5;assert!(compatible(&original,&invalid).is_err());
        invalid=current.clone();invalid.model.session+=1;assert!(compatible(&original,&invalid).is_err());
        invalid=current.clone();invalid.transaction.source_analysis_revision+=1;assert!(compatible(&original,&invalid).is_err());
        invalid=current;invalid.raw.revision+=1;assert!(compatible(&original,&invalid).is_err());Ok(())
    }
}
