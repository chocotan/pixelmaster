use super::{
    clarity::{ClarityParams, ClarityPass, ClarityPlan, ClarityResources},
    BeautyInputs,
};
use crate::graph::node::{fingerprint, NodeId, RenderPassNode};
use anyhow::Result;
pub struct ClarityNode<'a> {
    pass: &'a ClarityPass,
    params: ClarityParams,
    inputs: BeautyInputs<'a>,
    resources: Option<ClarityResources<'a>>,
    identity: bool,
}
impl<'a> ClarityNode<'a> {
    pub fn new(
        pass: &'a ClarityPass,
        params: ClarityParams,
        inputs: BeautyInputs<'a>,
        resources: Option<ClarityResources<'a>>,
    ) -> Result<Self> {
        let plan = ClarityPlan::new(inputs.canvas[0], inputs.canvas[1], &params, inputs.coverage)?;
        let identity = plan.keys.is_empty();
        if !identity {
            inputs.validate(inputs.canvas[0], inputs.canvas[1])?;
            anyhow::ensure!(
                resources.is_some(),
                "S3 clarity node missing planned images"
            );
        }
        Ok(Self {
            pass,
            params,
            inputs,
            resources,
            identity,
        })
    }
}
impl RenderPassNode for ClarityNode<'_> {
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
        )
    }
}
