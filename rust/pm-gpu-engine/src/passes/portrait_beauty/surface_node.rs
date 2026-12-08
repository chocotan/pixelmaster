use super::{
    surface_plan::{SurfacePlan, SurfaceResources},
    BeautyInputs, SurfacePass,
};
use crate::{
    graph::node::{fingerprint, NodeId, RenderPassNode},
    uniforms::beauty::surface::SurfaceParams,
};
use anyhow::Result;
/// Early S3 node; ordered composition puts it before post-texture HLFreq.
pub struct SurfaceNode<'a> {
    pass: &'a SurfacePass,
    params: SurfaceParams,
    inputs: BeautyInputs<'a>,
    resources: Option<SurfaceResources<'a>>,
    identity: bool,
}
impl<'a> SurfaceNode<'a> {
    pub fn new(
        pass: &'a SurfacePass,
        params: SurfaceParams,
        inputs: BeautyInputs<'a>,
        resources: Option<SurfaceResources<'a>>,
    ) -> Result<Self> {
        let plan = SurfacePlan::new(inputs.canvas[0], inputs.canvas[1], &params, inputs.coverage)?;
        if !plan.is_identity() {
            inputs.validate(plan.width, plan.height)?;
            resources
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("S3 surface plugin missing planned resources"))?
                .validate(&plan)?;
        }
        Ok(Self {
            pass,
            params,
            inputs,
            resources,
            identity: plan.is_identity(),
        })
    }
}
impl RenderPassNode for SurfaceNode<'_> {
    fn id(&self) -> NodeId {
        NodeId::PortraitBeauty
    }
    fn parameters(&self) -> &[u8] {
        bytemuck::bytes_of(&self.params)
    }
    fn sidecar_hash(&self) -> u64 {
        fingerprint(&(
            self.inputs.mask_revision,
            self.inputs.geometry_revision,
            self.inputs.canvas,
            self.inputs.tile_origin,
            self.inputs.coverage as u8,
            self.resources.as_ref().map_or(0, |r| r.high_lut_revision),
        ))
    }
    fn is_identity(&self) -> bool {
        self.identity
    }
    fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
    ) -> Result<()> {
        self.pass.encode(
            device,
            encoder,
            input,
            output,
            &self.params,
            &self.inputs,
            self.resources.as_ref(),
        )?;
        Ok(())
    }
}
