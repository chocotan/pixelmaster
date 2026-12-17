use super::*;
use crate::graph::node::{fingerprint, NodeId, RenderPassNode};
pub struct MoistureNode<'a> {
    pass: &'a MoisturePass,
    params: MoistureParams,
    inputs: MoistureInputs<'a>,
    resources: Option<MoistureResources<'a>>,
    identity: bool,
}
impl<'a> MoistureNode<'a> {
    pub fn new(
        pass: &'a MoisturePass,
        params: MoistureParams,
        inputs: MoistureInputs<'a>,
        resources: Option<MoistureResources<'a>>,
    ) -> Result<Self> {
        let plan = MoisturePlan::new(
            inputs.beauty.canvas[0],
            inputs.beauty.canvas[1],
            &params,
            inputs.beauty.coverage,
        )?;
        let identity = plan.is_identity();
        if !identity {
            inputs.beauty.validate(plan.width, plan.height)?;
            resources
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("S3 moisture node missing packed buffers"))?
                .validate(&plan)?;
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
impl RenderPassNode for MoistureNode<'_> {
    fn id(&self) -> NodeId {
        NodeId::PortraitBeauty
    }
    fn parameters(&self) -> &[u8] {
        bytemuck::bytes_of(&self.params)
    }
    fn sidecar_hash(&self) -> u64 {
        let b = self.inputs.beauty;
        fingerprint(&(
            b.mask_revision,
            b.geometry_revision,
            b.canvas,
            b.tile_origin,
            b.coverage as u8,
            self.inputs.source_precision,
            self.resources.as_ref().map_or(0,|r|r.table_revision),
        ))
    }
    fn is_identity(&self) -> bool {
        self.identity
    }
    fn output_format(&self) -> wgpu::TextureFormat {
        if self.identity {
            self.inputs.source_precision.format()
        } else {
            wgpu::TextureFormat::Rgba16Float
        }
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
