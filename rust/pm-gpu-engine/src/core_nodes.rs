use crate::{
    graph::node::{fingerprint, NodeId, NodeKey, NodeRoi, RenderPassNode},
    passes::{
        s5_tone_local::{ToneAux, TonePass, hdr::{NativeHdrParams, NativeToneOutput}},
        s7_color_finish::{ColorPass, hdr::NativeColorInputs},
    },
    uniforms::{
        color::{ColorParams, ColorSidecars},
        tone::ToneParams,
    },
};
use anyhow::Result;

pub(crate) fn node_key(node: &dyn RenderPassNode, upstream: NodeKey, roi: NodeRoi) -> NodeKey {
    NodeKey {
        node: node.id(),
        upstream: upstream.fingerprint(),
        parameters: fingerprint(&node.parameters()),
        sidecars: node.sidecar_hash(),
        roi,
    }
}
pub(crate) struct ToneNode<'a> {
    pub pass: &'a TonePass,
    pub params: &'a ToneParams,
    pub detail: Option<&'a wgpu::Texture>,
    pub support: Option<&'a wgpu::Texture>,
    pub fields_version: u64,
    pub local_controls: Option<&'a wgpu::Texture>,
    pub local_coordinates: Option<&'a wgpu::Texture>,
    pub local_version: u64,
    pub native: Option<&'a NativeHdrParams>,
    pub headroom: Option<&'a wgpu::Texture>,
}
impl RenderPassNode for ToneNode<'_> {
    fn id(&self) -> NodeId {
        NodeId::ToneExposureLocal
    }
    fn parameters(&self) -> &[u8] {
        bytemuck::bytes_of(self.params)
    }
    fn sidecar_hash(&self) -> u64 {
        fingerprint(&(self.fields_version, self.local_version,
            self.native.map(bytemuck::bytes_of), "explicit-s5-boundary"))
    }
    // S5 still applies display-luma limiting and RAW defaults at zero sliders.
    fn is_identity(&self) -> bool {
        false
    }
    fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
    ) -> Result<()> {
        let aux = ToneAux {
            detail: self.detail, support: self.support,
            local_controls: self.local_controls, local_coordinates: self.local_coordinates,
        };
        if let Some(hdr) = self.native {
            self.pass.encode_native_hdr(device, encoder, input,
                NativeToneOutput { display_srgb: output,
                    headroom: self.headroom.ok_or_else(|| anyhow::anyhow!("missing S5 headroom output"))? },
                self.params, hdr, aux)
        } else {
            self.pass.encode_with_aux(device, encoder, input, output, self.params, aux)
        }
    }
}
pub(crate) struct ColorNode<'a> {
    pub pass: &'a ColorPass,
    pub params: &'a ColorParams,
    pub sidecars: &'a ColorSidecars,
    pub guide: &'a wgpu::Texture,
    pub coordinates: Option<&'a wgpu::Texture>,
    pub s1_alpha: Option<(&'a wgpu::Texture, NodeKey)>,
    pub local: Option<&'a crate::uniforms::local_color::LocalColorBindings>,
    pub native: Option<(&'a NativeHdrParams, &'a wgpu::Texture, NodeKey)>,
}
impl RenderPassNode for ColorNode<'_> {
    fn id(&self) -> NodeId {
        NodeId::ColorGradeFinish
    }
    fn parameters(&self) -> &[u8] {
        bytemuck::bytes_of(self.params)
    }
    fn sidecar_hash(&self) -> u64 {
        fingerprint(&(
            self.sidecars
                .curves
                .iter()
                .map(|v| v.map(f32::to_bits))
                .collect::<Vec<_>>(),
            self.sidecars.extra_fingerprint(),
            self.local.map(|local| local.version),
            self.s1_alpha.map(|(_, dependency)| dependency),
            self.native.map(|(hdr, _, producer)| (bytemuck::bytes_of(hdr), producer, "DisplaySrgbF32->LinearRgba32F")),
        ))
    }
    fn is_identity(&self) -> bool {
        false
    }
    fn output_format(&self) -> wgpu::TextureFormat {
        if self.native.is_some() { wgpu::TextureFormat::Rgba32Float } else { wgpu::TextureFormat::Rgba8Unorm }
    }
    fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
    ) -> Result<()> {
        if let Some((hdr, headroom, _)) = self.native {
            return self.pass.encode_native_hdr(device, encoder, NativeColorInputs {
                display_srgb: input, headroom,
                s1_base: self.s1_alpha.ok_or_else(|| anyhow::anyhow!("missing original S1 alpha producer"))?.0,
            }, self.guide, self.coordinates, output, self.params, self.sidecars, self.local, hdr);
        }
        self.pass.encode_with_alpha_source(
            device,
            encoder,
            input,
            self.guide,
            self.coordinates,
            output,
            self.params,
            self.sidecars,
            self.local,
            self.s1_alpha.map(|(source, _)| source),
        )
    }
}
