//! Explicit native Float controls and externally budgeted S5 outputs.
use super::*;
use anyhow::ensure;
use pm_render_contract::hdr::HdrColorMetadata;

/// Companion only: the legacy ToneParams HDR slot stays rejected.
/// Native HDR ignores every SDR rendition slider; the native SDR view applies them once.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct NativeHdrParams {
    mode: [f32; 4],
    rendition_a: [f32; 4],
    rendition_b: [f32; 4],
}
unsafe impl bytemuck::Zeroable for NativeHdrParams {}
unsafe impl bytemuck::Pod for NativeHdrParams {}
impl NativeHdrParams {
    pub fn new(enabled: bool, max_ev: f32, export_hdr: bool, rendition: [f32; 6]) -> Result<Self> {
        // Use the metadata's exact f32 ceiling for S5 and S7. GPU pow(2, EV)
        // can round above this value at fractional EV and invalidate the EXR.
        let peak = HdrColorMetadata::linear_srgb_d65(max_ev).peak_linear;
        let params = Self {
            mode: [u8::from(enabled) as f32, max_ev, u8::from(export_hdr) as f32, peak],
            rendition_a: rendition[..4].try_into().unwrap(),
            rendition_b: [rendition[4], rendition[5], 0.0, 0.0],
        };
        params.validate()?;
        Ok(params)
    }
    pub fn validate(&self) -> Result<()> {
        ensure!([0.,1.].contains(&self.mode[0]) && [0.,1.].contains(&self.mode[2])
            && self.rendition_b[2..]==[0.,0.], "invalid native HDR flags or reserved fields");
        ensure!(self.mode[1].is_finite() && (0.0..=5.0).contains(&self.mode[1]), "invalid native HDR EV");
        ensure!(self.mode[3] == HdrColorMetadata::linear_srgb_d65(self.mode[1]).peak_linear, "invalid native HDR peak");
        ensure!(self.mode[2]==0. || self.mode[0]==1., "Float HDR export requires HDR enabled");
        ensure!(self.rendition_a.iter().chain(&self.rendition_b[..2]).all(|v|v.is_finite() && (-100.0..=100.0).contains(v)), "invalid native SDR rendition");
        Ok(())
    }
    pub fn is_hdr(&self) -> bool { self.mode[0] > 0.5 && self.mode[2] > 0.5 }
    pub fn peak(&self) -> f32 { if self.is_hdr() { self.mode[3] } else { 1.0 } }
    pub(crate) fn tone(&self, params: &ToneParams) -> Result<ToneParams> {
        self.validate()?;
        params.validate()?;
        let mut p = *params;
        if self.mode[0] > 0.5 && !self.is_hdr() {
            p.basic[0] = (p.basic[0] + self.rendition_a[0] / 100.0).clamp(-5.0, 5.0);
            for c in 1..4 { p.basic[c] = (p.basic[c] + self.rendition_a[c]).clamp(-100.0, 100.0); }
            p.endpoints[0] = (p.endpoints[0] + self.rendition_b[0]).clamp(-100.0, 100.0);
            p.detail[1] += self.rendition_b[1];
        }
        Ok(p)
    }
}

/// The display texture is *display-sRGB*, never display-linear. Both images share
/// the render ROI and S5 producer revision; keep the headroom alive through S6/S7.
#[derive(Clone, Copy)]
pub struct NativeToneOutput<'a> {
    pub display_srgb: &'a wgpu::Texture,
    pub headroom: &'a wgpu::Texture,
}
impl NativeToneOutput<'_> {
    /// Logical new image bytes for S5 display + headroom + final Float tail.
    /// Input/S1 alpha, guides, local grids, staging and allocation alignment are additional.
    pub fn image_bytes(width: u32, height: u32) -> Result<u64> {
        ensure!(width > 0 && height > 0, "HDR extent must be nonzero");
        u64::from(width).checked_mul(u64::from(height)).and_then(|v| v.checked_mul(36))
            .ok_or_else(|| anyhow::anyhow!("HDR image budget overflow"))
    }
}

pub(crate) fn validate_texture(texture: &wgpu::Texture, output: &wgpu::Texture,
    format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> Result<()> {
    ensure!(texture.format() == format && texture.dimension() == wgpu::TextureDimension::D2
        && texture.depth_or_array_layers() == 1 && texture.sample_count() == 1
        && texture.mip_level_count() == 1 && texture.width() == output.width()
        && texture.height() == output.height() && texture.usage().contains(usage),
        "native HDR requires ROI-matched single-mip {format:?} with {usage:?}");
    Ok(())
}

pub const NATIVE_HDR_SHADER_COMPONENTS: &[&str] = &["s5_tone_local.wgsl", "s5_hdr_display.wgsl"];
pub fn native_hdr_shader_source() -> String {
    native_hdr_shader_from_components(include_str!("../../shaders/s5_tone_local.wgsl"), include_str!("../../shaders/s5_hdr_display.wgsl"))
}
/// The registry must validate this exact variant, including the production resource hooks.
pub fn native_hdr_shader_from_components(base: &str, boundary: &str) -> String {
    let start = base.find("fn native_hdr()").unwrap();
    let end = base.find("override STRUCTURE_ENABLED").unwrap();
    let mut source = base.to_owned();
    let boundary = format!("{}\n{}", boundary, r#"
@group(0) @binding(8) var headroom_image: texture_storage_2d<r32float, write>;
@group(0) @binding(9) var<uniform> hdr: NativeHdrParams;
fn native_hdr() -> bool { return hdr_enabled(hdr); }
fn write_display(xy: vec2<i32>, display: vec3<f32>, detailed: vec3<f32>, alpha: f32) {
    let normalized=hdr_display(detailed,display,p.source.x>0.5,p.endpoints.x,hdr);
    let encoded=clamp(vec3(srgb(normalized.r),srgb(normalized.g),srgb(normalized.b)),vec3(0.0),vec3(1.0));
    textureStore(output_image,xy,vec4(encoded,alpha));
    textureStore(headroom_image,xy,vec4(normalized.a,0.0,0.0,0.0));
}
"#);
    source.replace_range(start..end, &boundary);
    let from_start=source.find("fn wb_from_cone(").unwrap();
    let from_end=source[from_start..].find("fn raw_wb(").unwrap()+from_start;
    source.replace_range(from_start..from_end,"fn wb_from_cone(cone: vec3<f32>) -> vec3<f32> { return clean3(native_from_cat(cone)); }\n");
    source.replace("texture_storage_2d<rgba16float, write>", "texture_storage_2d<rgba32float, write>")
}

impl TonePass {
    /// Native scene-linear F32 -> native display-sRGB F32 + independent R32Float scale.
    pub fn new_native_hdr(device: &wgpu::Device) -> Self {
        Self::build(device, wgpu::TextureFormat::Rgba32Float, true)
    }
    pub fn encode_native_hdr(&self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture, output: NativeToneOutput<'_>, params: &ToneParams,
        hdr: &NativeHdrParams, aux: ToneAux<'_>) -> Result<()> {
        ensure!(self.native_hdr, "native HDR encoding requires the explicit HDR factory");
        ensure!(input != output.display_srgb, "S5 native display must not alias the sampled scene input");
        validate_texture(input, output.display_srgb, wgpu::TextureFormat::Rgba32Float, wgpu::TextureUsages::TEXTURE_BINDING)?;
        validate_texture(output.display_srgb, output.display_srgb, wgpu::TextureFormat::Rgba32Float, wgpu::TextureUsages::STORAGE_BINDING)?;
        validate_texture(output.headroom, output.display_srgb, wgpu::TextureFormat::R32Float,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING)?;
        self.encode_impl(device, encoder, input, output.display_srgb, &hdr.tone(params)?, aux, Some((hdr, output.headroom)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn companion_is_explicit_and_rendition_is_isolated() {
        assert_eq!(std::mem::size_of::<NativeHdrParams>(), 48);
        assert!(std::mem::size_of::<NativeHdrParams>() + std::mem::size_of::<ToneParams>() <= 512);
        assert!(NativeHdrParams::new(true, f32::NAN, true, [0.; 6]).is_err());
        assert!(NativeHdrParams::new(false, 1., true, [0.; 6]).is_err());
        assert!(NativeHdrParams::new(true, 6., true, [0.; 6]).is_err());
        assert!(NativeHdrParams::new(true, 1., true, [101.; 6]).is_err());
        let hdr = NativeHdrParams::new(true, 3., true, [30.; 6]).unwrap();
        let mut corrupted = hdr;
        corrupted.mode[0] = 0.5;
        assert!(corrupted.validate().is_err());
        corrupted.mode[0] = 1.;
        corrupted.mode[1] = f32::NAN;
        assert!(corrupted.validate().is_err());
        let mut p = ToneParams::default();
        assert_eq!(hdr.peak(), 8.);
        assert_eq!(hdr.tone(&p).unwrap().basic, p.basic);
        let sdr = NativeHdrParams::new(true, 3., false, [30.; 6]).unwrap();
        assert_eq!(sdr.tone(&p).unwrap().basic, [0.3, 30., 30., 30.]);
        assert_eq!(sdr.tone(&p).unwrap().endpoints[2], 0.);
        assert_eq!(sdr.tone(&p).unwrap().detail[1], 30.);
        p.source[2] = 1.;
        assert!(hdr.tone(&p).is_err());
        assert_eq!(NativeToneOutput::image_bytes(32, 24).unwrap(), 32 * 24 * 36);
        assert!(NativeToneOutput::image_bytes(u32::MAX, u32::MAX).is_err());
    }
}
