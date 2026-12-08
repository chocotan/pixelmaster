//! Explicit S7 native Float factory. Legacy S7 continues consuming display-linear.
use super::*;
use crate::passes::s5_tone_local::hdr::{validate_texture, NativeHdrParams};

/// Every input shares the output's render ROI. S6 must preserve display-sRGB F32
/// without encoding again. Alpha comes from the original straight S1 base sample.
#[derive(Clone, Copy)]
pub struct NativeColorInputs<'a> {
    pub display_srgb: &'a wgpu::Texture,
    pub headroom: &'a wgpu::Texture,
    pub s1_base: &'a wgpu::Texture,
}
pub const NATIVE_HDR_SHADER_COMPONENTS: &[&str] = &["s7_color_finish.wgsl", "s7_hdr_finish.wgsl"];
pub fn native_hdr_shader_source() -> String {
    native_hdr_shader_from_components(
        include_str!("../../shaders/s7_color_finish.wgsl"),
        include_str!("../../shaders/s7_hdr_finish.wgsl"),
    )
}
/// The registry must validate this exact variant, including storage params and the Float tail.
pub fn native_hdr_shader_from_components(base: &str, boundary: &str) -> String {
    let start = base.find("fn display_input(").unwrap();
    let end = base[start..].find("@compute").unwrap() + start;
    let mut source = base.to_owned();
    let boundary = format!(
        "{}{}",
        boundary,
        r#"@group(0) @binding(11) var headroom_image: texture_2d<f32>;
@group(0) @binding(13) var<uniform> hdr: NativeHdrParams;
fn display_input(v: vec3f) -> vec3f { return clamp(clean(v),vec3f(0.),vec3f(1.)); }
fn write_finish(xy: vec2i, color: vec3f) {
    let scale=textureLoad(headroom_image,xy,0).r;
    let alpha=textureLoad(s1_base_image,xy,0).a;
    textureStore(output,xy,native_finish(decode(color),scale,alpha,hdr));
}
"#
    );
    source.replace_range(start..end, &boundary);
    source.replace(
        "texture_storage_2d<rgba8unorm,write>",
        "texture_storage_2d<rgba32float,write>",
    )
}
impl ColorPass {
    pub fn new_native_hdr(device: &wgpu::Device) -> Result<Self> {
        Self::build(device, true)
    }
    pub fn encode_native_hdr(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        inputs: NativeColorInputs<'_>,
        guide: &wgpu::Texture,
        coordinates: Option<&wgpu::Texture>,
        output: &wgpu::Texture,
        params: &ColorParams,
        sidecars: &ColorSidecars,
        local: Option<&LocalColorBindings>,
        hdr: &NativeHdrParams,
    ) -> Result<()> {
        ensure!(
            self.native_hdr,
            "native Float encoding requires the explicit HDR factory"
        );
        hdr.validate()?;
        for (texture, format) in [
            (inputs.display_srgb, wgpu::TextureFormat::Rgba32Float),
            (inputs.headroom, wgpu::TextureFormat::R32Float),
            (inputs.s1_base, wgpu::TextureFormat::Rgba32Float),
        ] {
            validate_texture(
                texture,
                output,
                format,
                wgpu::TextureUsages::TEXTURE_BINDING,
            )?;
            ensure!(
                texture != output,
                "S7 native Float output must not alias a sampled input"
            );
        }
        validate_texture(
            output,
            output,
            wgpu::TextureFormat::Rgba32Float,
            wgpu::TextureUsages::STORAGE_BINDING,
        )?;
        self.encode_impl(
            device,
            encoder,
            inputs.display_srgb,
            guide,
            coordinates,
            output,
            params,
            sidecars,
            local,
            Some(inputs.s1_base),
            Some((inputs, hdr)),
        )
    }
}
