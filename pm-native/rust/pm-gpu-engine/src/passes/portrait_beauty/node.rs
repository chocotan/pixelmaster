use super::{
    resource_plan::{BeautyResourcePlan, BeautyResources},
    BeautyInputs, FrequencyPass,
};
use crate::{
    graph::node::{fingerprint, NodeId, RenderPassNode},
    uniforms::beauty::BeautyParams,
};
use anyhow::Result;
/// Borrowed plugin adapter: the graph/pool owns all image leases and the factory
/// owns pipelines. No scratch allocation or hidden preprocessing is performed.
pub struct BeautyNode<'a> {
    pass: &'a FrequencyPass,
    params: BeautyParams,
    inputs: BeautyInputs<'a>,
    resources: Option<BeautyResources<'a>>,
    identity: bool,
}
impl<'a> BeautyNode<'a> {
    pub fn new(
        pass: &'a FrequencyPass,
        params: BeautyParams,
        inputs: BeautyInputs<'a>,
        resources: Option<BeautyResources<'a>>,
    ) -> Result<Self> {
        let plan =
            BeautyResourcePlan::new(inputs.canvas[0], inputs.canvas[1], &params, inputs.coverage)?;
        if !plan.is_identity() {
            inputs.validate(plan.width, plan.height)?;
            let images = resources
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("S3 plugin missing planned temporary images"))?;
            images.validate(&plan)?;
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
impl RenderPassNode for BeautyNode<'_> {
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
            b"hlf-prepared-rgb8-v3",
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
