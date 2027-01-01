use super::{CompositionPass,CompositionPlan,CompositionInputs,CompositionAllocation};
use crate::graph::node::{RenderPassNode,NodeId,fingerprint};
use anyhow::{ensure,Result};
use super::super::{NativeArithmetic,correction::CorrectionKey,statistics::StatisticsKey,moisture::SourcePrecision};

/// Shared by graph nodes and Core's pre-allocation lookup; no image/input allocation.
pub fn sidecar_hash(key:CorrectionKey,statistics_key:StatisticsKey,precision:SourcePrecision,arithmetic:NativeArithmetic)->u64 {
    sidecar_hash_with_canvas(key,statistics_key,precision,arithmetic,key.canvas)
}
pub fn sidecar_hash_with_canvas(key:CorrectionKey,statistics_key:StatisticsKey,precision:SourcePrecision,arithmetic:NativeArithmetic,canvas:[u32;2])->u64 {
    fingerprint(&(key.source_id,key.source_revision,key.mask_revision,key.geometry_revision,key.repair_revision,key.canvas,statistics_key,precision,arithmetic,canvas,b"s3-moisture-hlf-prepared-rgb8-v7"))
}
pub fn sidecar_hash_with_hlf(key:CorrectionKey,statistics_key:StatisticsKey,precision:SourcePrecision,arithmetic:NativeArithmetic,canvas:[u32;2],face_hlf:&super::super::hlf_math::FaceHlfPlan)->u64 {
    let base = sidecar_hash_with_canvas(key,statistics_key,precision,arithmetic,canvas);
    match face_hlf {
        super::super::hlf_math::FaceHlfPlan::LegacyFullFrame => base,
        super::super::hlf_math::FaceHlfPlan::PerFaceRoi { regions, canvas_scale, revision, body_planned } => {
            let hlf_key: Vec<_> = regions.iter().map(|r| (r.rect, r.full_roi_side, r.face_area_pct.to_bits(), r.face_id, r.kind)).collect();
            fingerprint(&(base, *revision, canvas_scale.to_bits(), *body_planned, hlf_key))
        }
    }
}
/// Exactly one PortraitBeauty cache node; its plan exposes the ordered inner DAG.
pub struct CompositionNode<'a> {
    pass:&'a CompositionPass,plan:&'a CompositionPlan,inputs:CompositionInputs<'a>,allocation:Option<&'a CompositionAllocation>,
}
impl<'a> CompositionNode<'a> {
    pub fn new(pass:&'a CompositionPass,plan:&'a CompositionPlan,inputs:CompositionInputs<'a>,allocation:Option<&'a CompositionAllocation>)->Result<Self> {
        if !plan.is_identity() {ensure!(inputs.beauty.canvas==plan.size && inputs.beauty.tile_origin==[0,0],"S3 composition requires the complete original canvas; moisture guide/global reductions cannot be evaluated per tile");ensure!(allocation.is_some(),"S3 composition node missing caller physical plan");}
        Ok(Self {pass,plan,inputs,allocation})
    }
    /// Encode against graph-owned reference attachments without transferring their ownership.
    pub fn encode_cached(&self,device:&wgpu::Device,encoder:&mut wgpu::CommandEncoder,input:&wgpu::Texture,output:&wgpu::Texture,references:&[wgpu::Texture;8],ready:bool)->Result<super::super::BeautyDispatch<u32>> {
        self.pass.encode_cached(device,encoder,input,output,self.plan,&self.inputs,self.allocation,Some(references),ready)
    }
    pub fn plan(&self)->&CompositionPlan {self.plan}
}
impl RenderPassNode for CompositionNode<'_> {
    fn id(&self)->NodeId {NodeId::PortraitBeauty}
    fn parameters(&self)->&[u8] {bytemuck::bytes_of(&self.plan.params)}
    fn sidecar_hash(&self)->u64 {
        sidecar_hash_with_hlf(self.inputs.key,self.inputs.statistics_key,self.inputs.source_precision,self.pass.arithmetic(),self.plan.canvas,&self.plan.face_hlf) ^ self.plan.skin_revision
    }
    fn is_identity(&self)->bool {self.plan.is_identity()}
    fn output_format(&self)->wgpu::TextureFormat {self.pass.output_format()}
    fn encode(&self,device:&wgpu::Device,encoder:&mut wgpu::CommandEncoder,input:&wgpu::Texture,output:&wgpu::Texture)->Result<()> {self.pass.encode(device,encoder,input,output,self.plan,&self.inputs,self.allocation)?;Ok(())}
}
