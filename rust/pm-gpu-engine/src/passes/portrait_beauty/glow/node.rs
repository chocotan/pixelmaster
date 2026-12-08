use super::*;
use crate::graph::node::{NodeId,RenderPassNode,fingerprint};
use anyhow::{ensure,Result};
/// One outward S3 key for this ordered operator group, not multiple graph entries.
pub struct GlowNode<'a> {pass:&'a GlowPass,params:GlowParams,inputs:GlowInputs<'a>,resources:Option<GlowResources<'a>>,identity:bool}
impl<'a> GlowNode<'a> {
    pub fn new(pass:&'a GlowPass,params:GlowParams,inputs:GlowInputs<'a>,resources:Option<GlowResources<'a>>)->Result<Self> {
        let [w,h]=inputs.beauty.canvas;let p=GlowPlan::new(w,h,&params,inputs.beauty.coverage)?;let identity=p.is_identity();
        if !identity {inputs.beauty.validate(w,h)?;resources.as_ref().ok_or_else(||anyhow::anyhow!("S3 glow missing planned caller resources"))?.validate(&p)?;ensure!(params.glow[0]>0.||inputs.source_precision==SourcePrecision::LinearRgba16,"S3 glow surface-only RGBA32 path is not yet migrated");}
        Ok(Self {pass,params,inputs,resources,identity})
    }
}
impl RenderPassNode for GlowNode<'_> {
    fn id(&self)->NodeId {NodeId::PortraitBeauty}
    fn parameters(&self)->&[u8] {bytemuck::bytes_of(&self.params)}
    fn sidecar_hash(&self)->u64 {let b=self.inputs.beauty;fingerprint(&(b.mask_revision,b.geometry_revision,b.canvas,b.tile_origin,b.coverage as u8,self.inputs.source_precision,self.resources.as_ref().and_then(|r|r.high_lut).map_or(0,|(_,revision)|revision)))}
    fn is_identity(&self)->bool {self.identity}
    fn output_format(&self)->wgpu::TextureFormat {if self.identity {self.inputs.source_precision.format()} else {wgpu::TextureFormat::Rgba16Float}}
    fn encode(&self,device:&wgpu::Device,encoder:&mut wgpu::CommandEncoder,input:&wgpu::Texture,output:&wgpu::Texture)->Result<()> {self.pass.encode(device,encoder,input,output,&self.params,&self.inputs,self.resources.as_ref())?;Ok(())}
}
#[cfg(test)] mod tests {use super::*;use crate::passes::portrait_beauty::resource_plan::MaskCoverage;#[test] fn default_and_empty_mask_need_no_resources() {let p=GlowParams::default();assert!(GlowPlan::new(31,23,&p,MaskCoverage::Present).unwrap().is_identity());let active=GlowParams {glow:[100.,0.,0.,0.],..p};assert!(GlowPlan::new(31,23,&active,MaskCoverage::Empty).unwrap().is_identity());}}
