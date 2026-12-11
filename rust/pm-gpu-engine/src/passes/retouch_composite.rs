//! GPU ROI patch bilinear compositor (`RetouchCompositePass`) and linear-light L3 color transfer (`TransferL3Pass`).
use anyhow::{ensure, Result};
pub(crate) mod resize;
use half::f16;
use wgpu::util::DeviceExt;

const SHADER_SOURCE: &str = include_str!("../shaders/retouch_composite.wgsl");

#[repr(u32)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RetouchBlendMode {
    Standard = 0,
    BlemishMultiHead = 1,
    BodyMask080 = 2,
    BodyNeutralGraySat = 3,
    WocanKeep = 4,
    Sxb = 5,
    FlwLeftRight = 6,
    QhqProtect = 7,
    ClothesTopBottom = 8,
    LerpEndpoint = 9,
    /// Model RGB endpoint owns soft-mask magnitude; retain support and optional wocan protection.
    MaskSupportOnly = 10,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RetouchColorSpace {
    /// Working buffer is scene-linear RGB; shader converts linear<->sRGB around canonical [0,1] blends.
    LinearSrgb,
    /// Working buffer is already canonical [0,1] sRGB float (matches CPU `stages.rs` directly).
    CanonicalSrgb,
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
struct CompositeParams {
    roi_rect: [i32; 4],
    clip_rect: [i32; 4],
    tex_dims: [u32; 4],
    weights0: [f32; 4],
    weights1: [f32; 4],
}
unsafe impl bytemuck::Zeroable for CompositeParams {}
unsafe impl bytemuck::Pod for CompositeParams {}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
struct TransferParams {
    extent: [u32; 4],
    l1_extent: [u32; 4],
    thresholds: [f32; 4],
}
unsafe impl bytemuck::Zeroable for TransferParams {}
unsafe impl bytemuck::Pod for TransferParams {}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
struct ConvertParams {
    origin_xy: [u32; 2],
    linear_io: u32,
    pad: u32,
}
unsafe impl bytemuck::Zeroable for ConvertParams {}
unsafe impl bytemuck::Pod for ConvertParams {}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
struct KeepTextureParams {
    extent: [u32; 4],
    roi_rect: [i32; 4],
    mask_dims: [u32; 4],
    weights: [f32; 4],
}
unsafe impl bytemuck::Zeroable for KeepTextureParams {}
unsafe impl bytemuck::Pod for KeepTextureParams {}

/// Per-patch compositing descriptor using full-ROI working canvas pixel coordinates `[l, t, r, b]`.
#[derive(Clone, Copy, Debug)]
pub struct RetouchPatchDesc {
    pub roi_rect: [i32; 4],
    pub patch_extent: [u32; 2],
    pub mode: RetouchBlendMode,
    /// Stage master strength in `[0.0, 1.0]` (or effective scale).
    pub degree: f32,
    /// `[0.0, 1.0]` protection weight for `WocanKeep` / `MaskSupportOnly`.
    pub wocan_keep: f32,
    /// Mode-specific parameters (`[acne/left/top/sxb_master, spot/right/bot/sxb_cd, tex/huxu_protect/sxb_yy, reserved]`).
    pub sub_params: [f32; 4],
    pub do_feather: bool,
    pub mask_alpha_div_080: bool,
}

impl RetouchPatchDesc {
    pub fn standard(roi_rect: [i32; 4], patch_extent: [u32; 2], degree_0_100: f32) -> Self {
        Self {
            roi_rect,
            patch_extent,
            mode: RetouchBlendMode::Standard,
            degree: (degree_0_100 * 0.01).clamp(0.0, 1.0),
            wocan_keep: 0.0,
            sub_params: [0.0; 4],
            do_feather: false,
            mask_alpha_div_080: true,
        }
    }
}

/// GPU texture bundle for a single ROI patch (reusable across frames while ROI deltas stay cached).
pub struct RetouchDeltaAtlas {
    pub extent: [u32; 2],
    pub delta: wgpu::Texture,
    pub mask: Option<wgpu::Texture>,
    pub body_mask: Option<wgpu::Texture>,
    pub wocan_mask: Option<wgpu::Texture>,
    pub multihead_masks: Option<wgpu::Texture>,
    pub high_freq: Option<wgpu::Texture>,
}

/// Raw CPU host buffers used to upload a [`RetouchDeltaAtlas`] directly onto GPU (`Rgba16Float` / `R32Float`).
#[derive(Clone, Copy)]
pub struct RetouchAtlasHostSlices<'a> {
    pub extent: [u32; 2],
    /// Tight interleaved RGB (`len = w*h*3`) or RGBA (`len = w*h*4`) `f32` deltas.
    pub delta_f32: &'a [f32],
    pub mask_f32: Option<&'a [f32]>,
    pub mask_u8: Option<&'a [u8]>,
    pub body_mask_f32: Option<&'a [f32]>,
    pub wocan_mask_f32: Option<&'a [f32]>,
    /// Tight interleaved 3-ch (`len = w*h*3`) or 4-ch (`[bm, am, fm, _]`) `f32`.
    pub multihead_f32: Option<&'a [f32]>,
    /// Tight interleaved 3-ch or 4-ch `f32` high-frequency restore residual.
    pub high_freq_f32: Option<&'a [f32]>,
    pub use_f32_delta: bool,
}

fn upload_rgba_f16_or_f32(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    extent: [u32; 2],
    data: &[f32],
    f32_format: bool,
) -> Result<wgpu::Texture> {
    let [w, h] = extent;
    ensure!(w > 0 && h > 0, "{label}: empty texture extent");
    let pixels = usize::try_from(w)?.checked_mul(usize::try_from(h)?).unwrap();
    let channels = if data.len() == pixels * 3 {
        3usize
    } else if data.len() == pixels * 4 {
        4usize
    } else {
        anyhow::bail!(
            "{label}: expected {} or {} floats for {w}x{h}, got {}",
            pixels * 3,
            pixels * 4,
            data.len()
        );
    };
    let format = if f32_format {
        wgpu::TextureFormat::Rgba32Float
    } else {
        wgpu::TextureFormat::Rgba16Float
    };
    let texture = create_sampled_2d(device, label, extent, format);
    let bpp = if f32_format { 16u32 } else { 8u32 };
    let mut bytes = Vec::with_capacity(pixels * bpp as usize);
    for px in data.chunks_exact(channels) {
        let rgba = [px[0], px[1], px[2], if channels == 4 { px[3] } else { 1.0 }];
        if f32_format {
            bytes.extend_from_slice(bytemuck::cast_slice(&rgba));
        } else {
            for v in rgba {
                bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
        }
    }
    queue.write_texture(
        texture.as_image_copy(),
        &bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * bpp),
            rows_per_image: Some(h),
        },
        texture.size(),
    );
    Ok(texture)
}

fn upload_scalar_mask(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    extent: [u32; 2],
    f32_vals: Option<&[f32]>,
    u8_vals: Option<&[u8]>,
) -> Result<wgpu::Texture> {
    let [w, h] = extent;
    let pixels = usize::try_from(w)?.checked_mul(usize::try_from(h)?).unwrap();
    match (f32_vals, u8_vals) {
        (Some(floats), _) => {
            ensure!(floats.len() == pixels, "{label}: R32Float length mismatch");
            let tex = create_sampled_2d(device, label, extent, wgpu::TextureFormat::R32Float);
            queue.write_texture(
                tex.as_image_copy(),
                bytemuck::cast_slice(floats),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                tex.size(),
            );
            Ok(tex)
        }
        (None, Some(bytes)) => {
            ensure!(bytes.len() == pixels, "{label}: R8Unorm length mismatch");
            let tex = create_sampled_2d(device, label, extent, wgpu::TextureFormat::R8Unorm);
            queue.write_texture(
                tex.as_image_copy(),
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w),
                    rows_per_image: Some(h),
                },
                tex.size(),
            );
            Ok(tex)
        }
        (None, None) => anyhow::bail!("{label}: missing scalar mask payload"),
    }
}

fn create_sampled_2d(
    device: &wgpu::Device,
    label: &str,
    extent: [u32; 2],
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: extent[0],
            height: extent[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

impl RetouchDeltaAtlas {
    pub fn from_slices(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slices: &RetouchAtlasHostSlices<'_>,
    ) -> Result<Self> {
        let delta = upload_rgba_f16_or_f32(
            device,
            queue,
            "RetouchDeltaAtlas::delta",
            slices.extent,
            slices.delta_f32,
            slices.use_f32_delta,
        )?;
        let mask = if slices.mask_f32.is_some() || slices.mask_u8.is_some() {
            Some(upload_scalar_mask(
                device,
                queue,
                "RetouchDeltaAtlas::mask",
                slices.extent,
                slices.mask_f32,
                slices.mask_u8,
            )?)
        } else {
            None
        };
        let body_mask = if let Some(b) = slices.body_mask_f32 {
            Some(upload_scalar_mask(
                device,
                queue,
                "RetouchDeltaAtlas::body_mask",
                slices.extent,
                Some(b),
                None,
            )?)
        } else {
            None
        };
        let wocan_mask = if let Some(w) = slices.wocan_mask_f32 {
            Some(upload_scalar_mask(
                device,
                queue,
                "RetouchDeltaAtlas::wocan_mask",
                slices.extent,
                Some(w),
                None,
            )?)
        } else {
            None
        };
        let multihead_masks = if let Some(mm) = slices.multihead_f32 {
            Some(upload_rgba_f16_or_f32(
                device,
                queue,
                "RetouchDeltaAtlas::multihead",
                slices.extent,
                mm,
                slices.use_f32_delta,
            )?)
        } else {
            None
        };
        let high_freq = if let Some(hf) = slices.high_freq_f32 {
            Some(upload_rgba_f16_or_f32(
                device,
                queue,
                "RetouchDeltaAtlas::high_freq",
                slices.extent,
                hf,
                slices.use_f32_delta,
            )?)
        } else {
            None
        };
        Ok(Self {
            extent: slices.extent,
            delta,
            mask,
            body_mask,
            wocan_mask,
            multihead_masks,
            high_freq,
        })
    }

    pub fn gpu_bytes(&self) -> u64 {
        let tex_bytes = |tex: &wgpu::Texture| -> u64 {
            let bpp = tex
                .format()
                .block_copy_size(Some(wgpu::TextureAspect::All))
                .unwrap_or(4) as u64;
            u64::from(tex.width()) * u64::from(tex.height()) * bpp
        };
        tex_bytes(&self.delta)
            + self.mask.as_ref().map_or(0, tex_bytes)
            + self.body_mask.as_ref().map_or(0, tex_bytes)
            + self.wocan_mask.as_ref().map_or(0, tex_bytes)
            + self.multihead_masks.as_ref().map_or(0, tex_bytes)
            + self.high_freq.as_ref().map_or(0, tex_bytes)
    }
}

/// Typed error returned when an op references `host_slices: None` for an `atlas_key` absent from the GPU LRU cache.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RetouchAtlasCacheMissError {
    pub atlas_key: u64,
}

impl std::fmt::Display for RetouchAtlasCacheMissError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "retouch atlas cache miss: {}", self.atlas_key)
    }
}

impl std::error::Error for RetouchAtlasCacheMissError {}

#[derive(Clone, Copy)]
pub struct GpuRetouchOp<'a> {
    pub atlas_key: u64,
    pub desc: RetouchPatchDesc,
    /// Provided when cache misses or uncached (`Some`); `None` reuses GPU-resident atlas by `atlas_key`.
    pub host_slices: Option<RetouchAtlasHostSlices<'a>>,
}

pub struct RetouchCompositeOp<'a> {
    pub desc: RetouchPatchDesc,
    pub atlas: &'a RetouchDeltaAtlas,
}

fn format_shader(output_format: wgpu::TextureFormat) -> Result<String> {
    match output_format {
        wgpu::TextureFormat::Rgba16Float => Ok(SHADER_SOURCE.to_owned()),
        wgpu::TextureFormat::Rgba32Float => Ok(SHADER_SOURCE.replace("rgba16float", "rgba32float")),
        _ => anyhow::bail!(
            "RetouchComposite/TransferL3 output format must be Rgba16Float or Rgba32Float"
        ),
    }
}

pub struct RetouchCompositePass {
    pipeline: wgpu::ComputePipeline,
    format: wgpu::TextureFormat,
    dummy_scalar: wgpu::Texture,
    dummy_rgba: wgpu::Texture,
}

impl RetouchCompositePass {
    pub const IMMUTABLE_ASSET_BYTES: u64 = 12;

    pub fn new(device: &wgpu::Device) -> Result<Self> {
        Self::with_format_cached(device, wgpu::TextureFormat::Rgba16Float, None)
    }

    pub fn with_format_cached(
        device: &wgpu::Device,
        output_format: wgpu::TextureFormat,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Result<Self> {
        let src = format_shader(output_format)?;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("RetouchCompositePass"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("composite_patch"),
            layout: None,
            module: &module,
            entry_point: Some("composite_patch"),
            compilation_options: Default::default(),
            cache,
        });
        if let Some(err) = pollster::block_on(device.pop_error_scope()) {
            anyhow::bail!("RetouchCompositePass validation failed: {err}");
        }
        let dummy_scalar = create_sampled_2d(
            device,
            "RetouchCompositePass dummy R32Float",
            [1, 1],
            wgpu::TextureFormat::R32Float,
        );
        let dummy_rgba = create_sampled_2d(
            device,
            "RetouchCompositePass dummy Rgba16Float",
            [1, 1],
            wgpu::TextureFormat::Rgba16Float,
        );
        Ok(Self {
            pipeline,
            format: output_format,
            dummy_scalar,
            dummy_rgba,
        })
    }

    pub fn output_format(&self) -> wgpu::TextureFormat {
        self.format
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_patch(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::Texture,
        dst: &wgpu::Texture,
        desc: &RetouchPatchDesc,
        atlas: &RetouchDeltaAtlas,
        color_space: RetouchColorSpace,
    ) -> Result<()> {
        ensure!(src != dst, "RetouchCompositePass src and dst must not alias");
        let [w, h] = [src.width(), src.height()];
        ensure!(w > 0 && h > 0, "RetouchCompositePass empty working image");
        ensure!(
            (dst.width(), dst.height(), dst.format()) == (w, h, self.format),
            "RetouchCompositePass dst extent/format mismatch"
        );
        ensure!(
            src.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
                && dst.usage().contains(wgpu::TextureUsages::STORAGE_BINDING),
            "RetouchCompositePass src/dst texture usage mismatch"
        );
        ensure!(
            desc.patch_extent == atlas.extent
                && [atlas.delta.width(), atlas.delta.height()] == atlas.extent,
            "RetouchCompositePass patch/atlas extent mismatch: desc={:?} atlas={:?} delta=({}, {})",
            desc.patch_extent,
            atlas.extent,
            atlas.delta.width(),
            atlas.delta.height()
        );
        let [rl, rt, rr, rb] = desc.roi_rect;
        ensure!(rr > rl && rb > rt, "RetouchCompositePass empty ROI rect");
        let clip_rect = [
            rl.max(0).min(w as i32),
            rt.max(0).min(h as i32),
            rr.max(0).min(w as i32),
            rb.max(0).min(h as i32),
        ];

        let mut flags = 0u32;
        if atlas.mask.is_some() {
            flags |= 1 << 0;
        }
        if atlas.body_mask.is_some() {
            flags |= 1 << 1;
        }
        if atlas.wocan_mask.is_some() {
            flags |= 1 << 2;
        }
        if atlas.multihead_masks.is_some() {
            flags |= 1 << 3;
        }
        if atlas.high_freq.is_some() {
            flags |= 1 << 4;
        }
        if desc.do_feather {
            flags |= 1 << 5;
        }
        if desc.mask_alpha_div_080 {
            flags |= 1 << 6;
        }
        if color_space == RetouchColorSpace::LinearSrgb {
            flags |= 1 << 7;
        }
        if self.format == wgpu::TextureFormat::Rgba16Float {
            flags |= 1 << 8;
        }

        let params = CompositeParams {
            roi_rect: desc.roi_rect,
            clip_rect,
            tex_dims: [
                atlas.extent[0],
                atlas.extent[1],
                flags,
                desc.mode as u32,
            ],
            weights0: [
                desc.degree,
                desc.wocan_keep,
                desc.sub_params[0],
                desc.sub_params[1],
            ],
            weights1: [desc.sub_params[2], desc.sub_params[3], 0.0, 0.0],
        };
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("RetouchCompositeParams"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let mask_tex = atlas.mask.as_ref().unwrap_or(&self.dummy_scalar);
        let body_tex = atlas.body_mask.as_ref().unwrap_or(&self.dummy_scalar);
        let wocan_tex = atlas.wocan_mask.as_ref().unwrap_or(&self.dummy_scalar);
        let mh_tex = atlas.multihead_masks.as_ref().unwrap_or(&self.dummy_rgba);
        let hf_tex = atlas.high_freq.as_ref().unwrap_or(&self.dummy_rgba);

        let views = [
            src.create_view(&Default::default()),
            atlas.delta.create_view(&Default::default()),
            mask_tex.create_view(&Default::default()),
            body_tex.create_view(&Default::default()),
            wocan_tex.create_view(&Default::default()),
            mh_tex.create_view(&Default::default()),
            hf_tex.create_view(&Default::default()),
            dst.create_view(&Default::default()),
        ];
        let entries = [
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&views[0]),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&views[1]),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&views[2]),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&views[3]),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&views[4]),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(&views[5]),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(&views[6]),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(&views[7]),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: uniform.as_entire_binding(),
            },
        ];
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("RetouchCompositePass::bind"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("RetouchCompositePass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        Ok(())
    }

    /// Encode a dependent sequence of patches via ping-pong working textures; returns
    /// `true` if final output landed in `ping` (odd count or 0 ops -> input preserved in `ping`),
    /// `false` if it landed in `pong`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_sequence(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        ping: &wgpu::Texture,
        pong: &wgpu::Texture,
        ops: &[RetouchCompositeOp<'_>],
        color_space: RetouchColorSpace,
    ) -> Result<bool> {
        self.encode_sequence_inner(device, encoder, None, ping, pong, None, ops, color_space, None)
    }

    /// Encode a dependent sequence of patches and optional in-place GPU `NeutralGray`
    /// `keep_texture` pass (`RetouchKeepTexturePass`) immediately after `ops[after_op_index]`,
    /// snapshotting `pre_ng` right before `NeutralGray` when restoring texture (`keep_texture > 0.5`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_sequence_with_keep_texture(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        keep_pass: &RetouchKeepTexturePass,
        ping: &wgpu::Texture,
        pong: &wgpu::Texture,
        pre_ng_snapshot: Option<&wgpu::Texture>,
        ops: &[RetouchCompositeOp<'_>],
        color_space: RetouchColorSpace,
        keep_texture: Option<&RetouchKeepTextureStage<'_>>,
    ) -> Result<bool> {
        self.encode_sequence_inner(
            device,
            encoder,
            Some(keep_pass),
            ping,
            pong,
            pre_ng_snapshot,
            ops,
            color_space,
            keep_texture,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_sequence_inner(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        keep_pass: Option<&RetouchKeepTexturePass>,
        ping: &wgpu::Texture,
        pong: &wgpu::Texture,
        pre_ng_snapshot: Option<&wgpu::Texture>,
        ops: &[RetouchCompositeOp<'_>],
        color_space: RetouchColorSpace,
        keep_texture: Option<&RetouchKeepTextureStage<'_>>,
    ) -> Result<bool> {
        let active_kt = keep_texture.filter(|kt| kt.is_active());
        if let Some(kt) = active_kt {
            ensure!(
                kt.after_op_index < ops.len(),
                "RetouchKeepTextureStage after_op_index {} out of bounds (ops.len() = {})",
                kt.after_op_index,
                ops.len()
            );
            let kp = keep_pass.ok_or_else(|| {
                anyhow::anyhow!("RetouchKeepTexturePass required when keep_texture is active")
            })?;
            ensure!(
                kp.output_format() == self.format,
                "RetouchKeepTexturePass format mismatch with RetouchCompositePass"
            );
        }
        let mut in_ping = true;
        for (idx, op) in ops.iter().enumerate() {
            let (src, dst) = if in_ping { (ping, pong) } else { (pong, ping) };
            self.encode_patch(device, encoder, src, dst, &op.desc, op.atlas, color_space)?;
            if let Some(kt) = active_kt.filter(|k| k.after_op_index == idx) {
                let kp = keep_pass.unwrap();
                let owned_snap;
                let pre_tex: Option<&wgpu::Texture> = if kt.is_soften() {
                    None
                } else if let Some(snap) = pre_ng_snapshot {
                    ensure!(
                        snap != src && snap != dst,
                        "RetouchKeepTexture pre_ng_snapshot must not alias ping/pong"
                    );
                    ensure!(
                        (snap.width(), snap.height(), snap.format())
                            == (src.width(), src.height(), self.format),
                        "RetouchKeepTexture pre_ng_snapshot extent/format mismatch"
                    );
                    ensure!(
                        snap.usage().contains(wgpu::TextureUsages::COPY_DST)
                            && snap.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING),
                        "RetouchKeepTexture pre_ng_snapshot usage mismatch"
                    );
                    encoder.copy_texture_to_texture(
                        src.as_image_copy(),
                        snap.as_image_copy(),
                        src.size(),
                    );
                    Some(snap)
                } else {
                    owned_snap = device.create_texture(&wgpu::TextureDescriptor {
                        label: Some("RetouchKeepTexture::pre_ng_snapshot"),
                        size: src.size(),
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: self.format,
                        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    });
                    encoder.copy_texture_to_texture(
                        src.as_image_copy(),
                        owned_snap.as_image_copy(),
                        src.size(),
                    );
                    Some(&owned_snap)
                };
                let face_mask = kt.face_mask.or(op.atlas.mask.as_ref());
                let mask_roi_rect = if kt.face_mask.is_some() {
                    None
                } else {
                    Some(op.desc.roi_rect)
                };
                // Write keep_texture result back into `src` (the non-post buffer), keeping ping-pong invariant!
                kp.encode(
                    device,
                    encoder,
                    &RetouchKeepTextureInputs {
                        post_ng: dst,
                        pre_ng: pre_tex,
                        face_mask,
                        mask_roi_rect,
                        ng_degree: kt.ng_degree,
                        keep_texture: kt.keep_texture,
                        color_space,
                    },
                    src,
                )?;
                // `src` now holds the latest working state, so `in_ping` stays unchanged!
            } else {
                in_ping = !in_ping;
            }
        }
        Ok(in_ping)
    }
}

/// Compute `(gain, is_soften)` for `NeutralGray` `keep_texture` (`l3_transfer.rs:254-328`),
/// returning `None` when inactive (`ng_degree <= 1e-4` or `|keep_texture - 0.5| <= 1e-3`).
#[inline]
pub fn keep_texture_gain_and_soften(ng_degree: f32, keep_texture: f32) -> Option<(f32, bool)> {
    let ng_deg = ng_degree.clamp(0.0, 1.0);
    let delta_kt = keep_texture.clamp(0.0, 1.0) - 0.5;
    if ng_deg <= 1e-4 || delta_kt.abs() <= 1e-3 {
        return None;
    }
    if delta_kt > 0.0 {
        Some(((delta_kt * 2.0) * 0.72 * ng_deg, false))
    } else {
        Some(((-delta_kt * 2.0) * 0.35 * ng_deg, true))
    }
}

#[derive(Clone, Copy)]
pub struct RetouchKeepTextureInputs<'a> {
    pub post_ng: &'a wgpu::Texture,
    pub pre_ng: Option<&'a wgpu::Texture>,
    pub face_mask: Option<&'a wgpu::Texture>,
    pub mask_roi_rect: Option<[i32; 4]>,
    pub ng_degree: f32,
    pub keep_texture: f32,
    pub color_space: RetouchColorSpace,
}

#[derive(Clone, Copy)]
pub struct RetouchKeepTextureStage<'a> {
    /// Index in `ops` of the `NeutralGray` op immediately after which `keep_texture` executes.
    pub after_op_index: usize,
    /// Normalized `NeutralGray` strength in `[0.0, 1.0]` (`ng_strength / 100.0`).
    pub ng_degree: f32,
    /// Texture preservation amount in `[0.0, 1.0]` (neutral at `0.5`; `>0.5` restores, `<0.5` softens).
    pub keep_texture: f32,
    /// Optional explicit face skin mask texture; `None` reuses `ops[after_op_index].atlas.mask`.
    pub face_mask: Option<&'a wgpu::Texture>,
}

impl RetouchKeepTextureStage<'_> {
    #[inline]
    pub fn is_active(&self) -> bool {
        keep_texture_gain_and_soften(self.ng_degree, self.keep_texture).is_some()
    }

    #[inline]
    pub fn is_soften(&self) -> bool {
        self.keep_texture.clamp(0.0, 1.0) < 0.5
    }
}

#[derive(Clone, Copy)]
pub struct GpuRetouchKeepTexture<'a> {
    /// Index in `ops` of the `NeutralGray` op immediately after which `keep_texture` executes.
    pub after_op_index: usize,
    /// Normalized `NeutralGray` strength in `[0.0, 1.0]` (`ng_strength / 100.0`).
    pub ng_degree: f32,
    /// Texture preservation amount in `[0.0, 1.0]` (neutral at `0.5`; `>0.5` restores, `<0.5` softens).
    pub keep_texture: f32,
    /// Optional host face skin mask `[base_w, base_h]`; `None` reuses `ops[after_op_index]`'s GPU mask.
    pub face_mask_f32: Option<&'a [f32]>,
}

impl GpuRetouchKeepTexture<'_> {
    #[inline]
    pub fn is_active(&self) -> bool {
        keep_texture_gain_and_soften(self.ng_degree, self.keep_texture).is_some()
    }

    #[inline]
    pub fn is_soften(&self) -> bool {
        self.keep_texture.clamp(0.0, 1.0) < 0.5
    }
}

/// GPU compute pass performing `NeutralGray` high-frequency `keep_texture` restoration/softening
/// with a 5x5 (`radius = 2`) box-blur low-pass filter, gated by optional `face_mask`.
pub struct RetouchKeepTexturePass {
    pipeline: wgpu::ComputePipeline,
    format: wgpu::TextureFormat,
    dummy_scalar: wgpu::Texture,
}

impl RetouchKeepTexturePass {
    pub const IMMUTABLE_ASSET_BYTES: u64 = 4;

    pub fn new(device: &wgpu::Device) -> Result<Self> {
        Self::with_format_cached(device, wgpu::TextureFormat::Rgba16Float, None)
    }

    pub fn with_format_cached(
        device: &wgpu::Device,
        output_format: wgpu::TextureFormat,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Result<Self> {
        let src = format_shader(output_format)?;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("RetouchKeepTexturePass"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("keep_texture"),
            layout: None,
            module: &module,
            entry_point: Some("keep_texture"),
            compilation_options: Default::default(),
            cache,
        });
        if let Some(err) = pollster::block_on(device.pop_error_scope()) {
            anyhow::bail!("RetouchKeepTexturePass validation failed: {err}");
        }
        let dummy_scalar = create_sampled_2d(
            device,
            "RetouchKeepTexturePass dummy R32Float",
            [1, 1],
            wgpu::TextureFormat::R32Float,
        );
        Ok(Self {
            pipeline,
            format: output_format,
            dummy_scalar,
        })
    }

    pub fn output_format(&self) -> wgpu::TextureFormat {
        self.format
    }

    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &RetouchKeepTextureInputs<'_>,
        output: &wgpu::Texture,
    ) -> Result<()> {
        let [w, h] = [inputs.post_ng.width(), inputs.post_ng.height()];
        ensure!(w > 0 && h > 0, "RetouchKeepTexturePass empty extent");
        ensure!(
            output != inputs.post_ng && inputs.pre_ng != Some(output),
            "RetouchKeepTexturePass output cannot alias inputs"
        );
        ensure!(
            (output.width(), output.height(), output.format()) == (w, h, self.format),
            "RetouchKeepTexturePass output extent/format mismatch"
        );
        ensure!(
            inputs.post_ng.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
                && output.usage().contains(wgpu::TextureUsages::STORAGE_BINDING),
            "RetouchKeepTexturePass texture usage mismatch"
        );

        let (gain, is_soften) =
            keep_texture_gain_and_soften(inputs.ng_degree, inputs.keep_texture).unwrap_or((0.0, false));
        let src_tex = if is_soften {
            inputs.post_ng
        } else {
            inputs.pre_ng.unwrap_or(inputs.post_ng)
        };
        ensure!(
            (src_tex.width(), src_tex.height()) == (w, h)
                && src_tex.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING),
            "RetouchKeepTexturePass pre_ng extent/usage mismatch"
        );
        let mask_tex = inputs.face_mask.unwrap_or(&self.dummy_scalar);
        ensure!(
            mask_tex.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING),
            "RetouchKeepTexturePass mask texture missing TEXTURE_BINDING"
        );

        let mut flags = 0u32;
        if inputs.face_mask.is_some() {
            flags |= 1 << 0;
        }
        if is_soften {
            flags |= 1 << 1;
        }
        if inputs.color_space == RetouchColorSpace::LinearSrgb {
            flags |= 1 << 2;
        }
        if self.format == wgpu::TextureFormat::Rgba16Float {
            flags |= 1 << 3;
        }
        let roi_rect = inputs.mask_roi_rect.unwrap_or([0, 0, w as i32, h as i32]);
        let params = KeepTextureParams {
            extent: [w, h, flags, 0],
            roi_rect,
            mask_dims: [mask_tex.width(), mask_tex.height(), 0, 0],
            weights: [gain, 0.0, 0.0, 0.0],
        };
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("RetouchKeepTextureParams"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let views = [
            inputs.post_ng.create_view(&Default::default()),
            src_tex.create_view(&Default::default()),
            mask_tex.create_view(&Default::default()),
            output.create_view(&Default::default()),
        ];
        let entries = [
            wgpu::BindGroupEntry {
                binding: 19,
                resource: wgpu::BindingResource::TextureView(&views[0]),
            },
            wgpu::BindGroupEntry {
                binding: 20,
                resource: wgpu::BindingResource::TextureView(&views[1]),
            },
            wgpu::BindGroupEntry {
                binding: 21,
                resource: wgpu::BindingResource::TextureView(&views[2]),
            },
            wgpu::BindGroupEntry {
                binding: 22,
                resource: wgpu::BindingResource::TextureView(&views[3]),
            },
            wgpu::BindGroupEntry {
                binding: 23,
                resource: uniform.as_entire_binding(),
            },
        ];
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("RetouchKeepTexturePass::bind"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("RetouchKeepTexturePass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub struct RetouchL3TransferStage<'a> {
    pub l1_base: &'a wgpu::Texture,
    pub l2_retouched: &'a wgpu::Texture,
    pub l2_offset: [u32; 2],
    pub clean_neighborhood: bool,
    pub revision_fingerprint: u64,
}

#[derive(Clone, Copy)]
pub struct RetouchPipelineStage<'a> {
    pub ops: &'a [RetouchCompositeOp<'a>],
    pub color_space: RetouchColorSpace,
    pub l3_transfer: Option<RetouchL3TransferStage<'a>>,
    pub revision_fingerprint: u64,
}

#[derive(Clone, Copy)]
pub struct TransferL3Inputs<'a> {
    pub l1_base: &'a wgpu::Texture,
    pub l2_retouched: &'a wgpu::Texture,
    pub l3_live: &'a wgpu::Texture,
    pub l2_offset: [u32; 2],
    pub clean_neighborhood: bool,
    pub color_space: RetouchColorSpace,
}

pub struct TransferL3Pass {
    pipeline: wgpu::ComputePipeline,
    format: wgpu::TextureFormat,
}

impl TransferL3Pass {
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        Self::with_format_cached(device, wgpu::TextureFormat::Rgba16Float, None)
    }

    pub fn with_format_cached(
        device: &wgpu::Device,
        output_format: wgpu::TextureFormat,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Result<Self> {
        let src = format_shader(output_format)?;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("TransferL3Pass"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("transfer_l3"),
            layout: None,
            module: &module,
            entry_point: Some("transfer_l3"),
            compilation_options: Default::default(),
            cache,
        });
        if let Some(err) = pollster::block_on(device.pop_error_scope()) {
            anyhow::bail!("TransferL3Pass validation failed: {err}");
        }
        Ok(Self {
            pipeline,
            format: output_format,
        })
    }

    pub fn output_format(&self) -> wgpu::TextureFormat {
        self.format
    }

    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &TransferL3Inputs<'_>,
        output: &wgpu::Texture,
    ) -> Result<()> {
        let [out_w, out_h] = [inputs.l3_live.width(), inputs.l3_live.height()];
        let [base_w, base_h] = [inputs.l1_base.width(), inputs.l1_base.height()];
        ensure!(
            [inputs.l2_retouched.width(), inputs.l2_retouched.height()] == [base_w, base_h],
            "TransferL3Pass L1 and L2 extents must match"
        );
        ensure!(
            inputs.l2_offset[0] + out_w <= base_w && inputs.l2_offset[1] + out_h <= base_h,
            "TransferL3Pass L3 region exceeds L1/L2 extent"
        );
        ensure!(
            (output.width(), output.height(), output.format()) == (out_w, out_h, self.format),
            "TransferL3Pass output extent/format mismatch"
        );
        ensure!(
            output != inputs.l3_live && output != inputs.l1_base && output != inputs.l2_retouched,
            "TransferL3Pass output cannot alias inputs"
        );

        let flags = u32::from(inputs.clean_neighborhood)
            | (u32::from(self.format == wgpu::TextureFormat::Rgba16Float) << 1);
        let params = TransferParams {
            extent: [out_w, out_h, inputs.l2_offset[0], inputs.l2_offset[1]],
            l1_extent: [
                base_w,
                base_h,
                flags,
                u32::from(inputs.color_space == RetouchColorSpace::LinearSrgb),
            ],
            thresholds: [0.004, 0.025, 0.25, 16.0],
        };
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("TransferL3Params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let views = [
            inputs.l1_base.create_view(&Default::default()),
            inputs.l2_retouched.create_view(&Default::default()),
            inputs.l3_live.create_view(&Default::default()),
            output.create_view(&Default::default()),
        ];
        let entries = [
            wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::TextureView(&views[0]),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::TextureView(&views[1]),
            },
            wgpu::BindGroupEntry {
                binding: 11,
                resource: wgpu::BindingResource::TextureView(&views[2]),
            },
            wgpu::BindGroupEntry {
                binding: 12,
                resource: wgpu::BindingResource::TextureView(&views[3]),
            },
            wgpu::BindGroupEntry {
                binding: 13,
                resource: uniform.as_entire_binding(),
            },
        ];
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("TransferL3Pass::bind"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("TransferL3Pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(out_w.div_ceil(8), out_h.div_ceil(8), 1);
        Ok(())
    }
}

/// GPU compute pass converting between `Rgba8Unorm` host-transfer textures and float working textures (`Rgba16Float`/`Rgba32Float`).
pub struct RetouchRgba8Pass {
    u8_to_work: wgpu::ComputePipeline,
    work_to_u8: wgpu::ComputePipeline,
    work_format: wgpu::TextureFormat,
}

impl RetouchRgba8Pass {
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        Self::with_format_cached(device, wgpu::TextureFormat::Rgba16Float, None)
    }

    pub fn with_format_cached(
        device: &wgpu::Device,
        work_format: wgpu::TextureFormat,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Result<Self> {
        let src = format_shader(work_format)?;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("RetouchRgba8Pass"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let u8_to_work = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("u8_to_work"),
            layout: None,
            module: &module,
            entry_point: Some("u8_to_work"),
            compilation_options: Default::default(),
            cache,
        });
        let work_to_u8 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("work_to_u8"),
            layout: None,
            module: &module,
            entry_point: Some("work_to_u8"),
            compilation_options: Default::default(),
            cache,
        });
        if let Some(err) = pollster::block_on(device.pop_error_scope()) {
            anyhow::bail!("RetouchRgba8Pass validation failed: {err}");
        }
        Ok(Self {
            u8_to_work,
            work_to_u8,
            work_format,
        })
    }

    pub fn work_format(&self) -> wgpu::TextureFormat {
        self.work_format
    }

    pub fn encode_u8_to_work(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src_u8: &wgpu::Texture,
        dst_work: &wgpu::Texture,
        color_space: RetouchColorSpace,
    ) -> Result<()> {
        let [w, h] = [src_u8.width(), src_u8.height()];
        ensure!(w > 0 && h > 0, "RetouchRgba8Pass empty u8_to_work extent");
        ensure!(
            src_u8.format() == wgpu::TextureFormat::Rgba8Unorm,
            "RetouchRgba8Pass u8_to_work src must be Rgba8Unorm"
        );
        ensure!(
            (dst_work.width(), dst_work.height(), dst_work.format()) == (w, h, self.work_format),
            "RetouchRgba8Pass u8_to_work dst extent/format mismatch"
        );
        ensure!(
            src_u8.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
                && dst_work.usage().contains(wgpu::TextureUsages::STORAGE_BINDING),
            "RetouchRgba8Pass u8_to_work texture usage mismatch"
        );
        let params = ConvertParams {
            origin_xy: [0, 0],
            linear_io: u32::from(color_space == RetouchColorSpace::LinearSrgb),
            pad: 0,
        };
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("RetouchRgba8Params::u8_to_work"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let src_view = src_u8.create_view(&Default::default());
        let dst_view = dst_work.create_view(&Default::default());
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("RetouchRgba8Pass::u8_to_work::bind"),
            layout: &self.u8_to_work.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(&src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: wgpu::BindingResource::TextureView(&dst_view),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: uniform.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("RetouchRgba8Pass::u8_to_work"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.u8_to_work);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        Ok(())
    }

    pub fn encode_work_to_u8(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src_work: &wgpu::Texture,
        dst_u8: &wgpu::Texture,
        origin_xy: [u32; 2],
        color_space: RetouchColorSpace,
    ) -> Result<()> {
        let [out_w, out_h] = [dst_u8.width(), dst_u8.height()];
        ensure!(out_w > 0 && out_h > 0, "RetouchRgba8Pass empty work_to_u8 extent");
        ensure!(
            src_work.format() == self.work_format,
            "RetouchRgba8Pass work_to_u8 src format mismatch"
        );
        ensure!(
            dst_u8.format() == wgpu::TextureFormat::Rgba8Unorm,
            "RetouchRgba8Pass work_to_u8 dst must be Rgba8Unorm"
        );
        ensure!(
            origin_xy[0].checked_add(out_w).is_some_and(|r| r <= src_work.width())
                && origin_xy[1].checked_add(out_h).is_some_and(|b| b <= src_work.height()),
            "RetouchRgba8Pass work_to_u8 crop exceeds source working extent"
        );
        ensure!(
            src_work.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
                && dst_u8.usage().contains(wgpu::TextureUsages::STORAGE_BINDING),
            "RetouchRgba8Pass work_to_u8 texture usage mismatch"
        );
        let params = ConvertParams {
            origin_xy,
            linear_io: u32::from(color_space == RetouchColorSpace::LinearSrgb),
            pad: 0,
        };
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("RetouchRgba8Params::work_to_u8"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let src_view = src_work.create_view(&Default::default());
        let dst_view = dst_u8.create_view(&Default::default());
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("RetouchRgba8Pass::work_to_u8::bind"),
            layout: &self.work_to_u8.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 17,
                    resource: wgpu::BindingResource::TextureView(&src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 18,
                    resource: wgpu::BindingResource::TextureView(&dst_view),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: uniform.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("RetouchRgba8Pass::work_to_u8"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.work_to_u8);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(out_w.div_ceil(8), out_h.div_ceil(8), 1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        uniforms::{color::ColorSidecars, portrait::PortraitParams, RenderParams},
        GpuContext, SourceEncoding, WgpuRenderEngine,
    };

    fn create_rw_tex(device: &wgpu::Device, w: u32, h: u32, format: wgpu::TextureFormat) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("RetouchCompositeTest tex"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        })
    }

    fn upload_rgba_f32_tex(ctx: &GpuContext, t: &wgpu::Texture, data: &[f32]) {
        let is_f32 = t.format() == wgpu::TextureFormat::Rgba32Float;
        let bpp = if is_f32 { 16u32 } else { 8u32 };
        let bytes: Vec<u8> = if is_f32 {
            bytemuck::cast_slice(data).to_vec()
        } else {
            data.iter().flat_map(|v| f16::from_f32(*v).to_le_bytes()).collect()
        };
        ctx.queue.write_texture(
            t.as_image_copy(),
            &bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(t.width() * bpp), rows_per_image: Some(t.height()) },
            t.size(),
        );
    }

    fn read_rgba_tex(ctx: &GpuContext, mut enc: wgpu::CommandEncoder, t: &wgpu::Texture) -> Vec<f32> {
        let (w, h) = (t.width(), t.height());
        let is_f32 = t.format() == wgpu::TextureFormat::Rgba32Float;
        let bpp = if is_f32 { 16u32 } else { 8u32 };
        let pitch = (w * bpp).div_ceil(256) * 256;
        let b = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(pitch) * u64::from(h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        enc.copy_texture_to_buffer(
            t.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &b,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(pitch), rows_per_image: Some(h) },
            },
            t.size(),
        );
        ctx.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        b.slice(..).map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
        ctx.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let map = b.slice(..).get_mapped_range();
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for row in map.chunks_exact(pitch as usize) {
            let valid = &row[..(w * bpp) as usize];
            if is_f32 {
                for c in valid.chunks_exact(4) {
                    out.push(f32::from_le_bytes(c.try_into().unwrap()));
                }
            } else {
                for c in valid.chunks_exact(2) {
                    out.push(f16::from_le_bytes(c.try_into().unwrap()).to_f32());
                }
            }
        }
        drop(map);
        b.unmap();
        ctx.check().unwrap();
        out
    }

    fn srgb_u8(v: f32) -> u8 {
        (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8
    }

    fn srgb_to_lin(v: f32) -> f32 {
        let c = v.clamp(0.0, 1.0);
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    }

    fn lin_to_srgb(v: f32) -> f32 {
        let c = v.clamp(0.0, 1.0);
        if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
    }

    struct CpuPatch<'a> {
        desc: RetouchPatchDesc,
        delta: &'a [f32],
        mask: Option<&'a [f32]>,
        body_mask: Option<&'a [f32]>,
        wocan_mask: Option<&'a [f32]>,
        multihead: Option<&'a [f32]>,
        high_freq: Option<&'a [f32]>,
    }

    fn cpu_apply_patch(w: usize, h: usize, rgba: &mut [f32], p: &CpuPatch<'_>) {
        let [rl, rt, rr, rb] = p.desc.roi_rect;
        let [pw, ph] = [p.desc.patch_extent[0] as usize, p.desc.patch_extent[1] as usize];
        let full_rw = (rr - rl) as f64;
        let full_rh = (rb - rt) as f64;
        let bw = ((rr - rl) as f32 * 0.12).max(2.0);
        let bh = ((rb - rt) as f32 * 0.12).max(2.0);
        let cl = rl.max(0) as usize;
        let ct = rt.max(0) as usize;
        let cr = rr.min(w as i32) as usize;
        let cb = rb.min(h as i32) as usize;

        for y in ct..cb {
            let full_ly = (y as i32 - rt) as f64;
            let fy = ((full_ly + 0.5) * ph as f64 / full_rh - 0.5).clamp(0.0, (ph - 1) as f64);
            let iy0 = fy.floor() as usize;
            let iy1 = (iy0 + 1).min(ph - 1);
            let ty = (fy - iy0 as f64) as f32;
            let ity = 1.0 - ty;
            let wy = if p.desc.do_feather {
                let dy = (full_ly as f32 + 0.5).min((full_rh as f32 - full_ly as f32) - 0.5);
                let t = (dy / bh).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            } else {
                1.0
            };

            for x in cl..cr {
                let full_lx = (x as i32 - rl) as f64;
                let fx = ((full_lx + 0.5) * pw as f64 / full_rw - 0.5).clamp(0.0, (pw - 1) as f64);
                let ix0 = fx.floor() as usize;
                let ix1 = (ix0 + 1).min(pw - 1);
                let tx = (fx - ix0 as f64) as f32;
                let itx = 1.0 - tx;

                let sample1 = |buf: &[f32]| -> f32 {
                    let a = buf[iy0 * pw + ix0];
                    let b = buf[iy0 * pw + ix1];
                    let c = buf[iy1 * pw + ix0];
                    let d = buf[iy1 * pw + ix1];
                    (a * itx + b * tx) * ity + (c * itx + d * tx) * ty
                };
                let sample3 = |buf: &[f32]| -> [f32; 3] {
                    std::array::from_fn(|ch| {
                        let a = buf[(iy0 * pw + ix0) * 3 + ch];
                        let b = buf[(iy0 * pw + ix1) * 3 + ch];
                        let c = buf[(iy1 * pw + ix0) * 3 + ch];
                        let d = buf[(iy1 * pw + ix1) * 3 + ch];
                        (a * itx + b * tx) * ity + (c * itx + d * tx) * ty
                    })
                };

                let mask_val = if let Some(m) = p.mask {
                    let a = m[iy0 * pw + ix0];
                    let b = m[iy0 * pw + ix1];
                    let c = m[iy1 * pw + ix0];
                    let d = m[iy1 * pw + ix1];
                    if a <= 0.0 && b <= 0.0 && c <= 0.0 && d <= 0.0 {
                        continue;
                    }
                    let mv = (a * itx + b * tx) * ity + (c * itx + d * tx) * ty;
                    if mv <= 0.0 {
                        continue;
                    }
                    mv
                } else {
                    1.0
                };

                let feather = if p.desc.do_feather {
                    let dx = (full_lx as f32 + 0.5).min((full_rw as f32 - full_lx as f32) - 0.5);
                    let t = (dx / bw).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t) * wy
                } else {
                    1.0
                };

                let base_alpha = if matches!(p.desc.mode, RetouchBlendMode::QhqProtect | RetouchBlendMode::MaskSupportOnly) {
                    feather
                } else if p.mask.is_some() && p.desc.mask_alpha_div_080 {
                    (mask_val / 0.80).clamp(0.0, 1.0) * feather
                } else {
                    mask_val * feather
                };
                let d_raw = sample3(p.delta);
                let idx = (y * w + x) * 4;
                let deg = p.desc.degree;

                match p.desc.mode {
                    RetouchBlendMode::BlemishMultiHead => {
                        if let Some(mh) = p.multihead {
                            let mm = sample3(mh).map(|v| v.clamp(0.0, 1.0));
                            let (a_val, f_val, t_val) = (
                                p.desc.sub_params[0].clamp(0.0, 1.0),
                                p.desc.sub_params[1].clamp(0.0, 1.0),
                                p.desc.sub_params[2].clamp(0.0, 1.0),
                            );
                            let base_u = mm[1].max(mm[2]);
                            let rem = (mm[0] - base_u).max(0.0);
                            let alpha = (deg * ((mm[1] * a_val).max(mm[2] * f_val) + rem * (a_val * f_val))).clamp(0.0, 1.0) * feather;
                            if alpha > 1e-4 {
                                let hf = p.high_freq.filter(|_| t_val > 0.0).map(sample3).unwrap_or([0.0; 3]);
                                for c in 0..3 {
                                    rgba[idx + c] = (rgba[idx + c] + d_raw[c] * alpha + hf[c] * (0.45 * t_val * alpha)).clamp(0.0, 1.0);
                                }
                            }
                        }
                    }
                    RetouchBlendMode::BodyMask080 => {
                        let bm = p.body_mask.map(&sample1).unwrap_or(mask_val) * feather;
                        let ratio = (bm / 0.80).clamp(0.0, 1.0) * deg;
                        if ratio > 1e-4 {
                            for c in 0..3 {
                                rgba[idx + c] = (rgba[idx + c] + (d_raw[c] * feather) * ratio).clamp(0.0, 1.0);
                            }
                        }
                    }
                    RetouchBlendMode::BodyNeutralGraySat => {
                        let bm = p.body_mask.map(&sample1).unwrap_or(mask_val) * feather;
                        let twice_m = 2.0 * bm;
                        if twice_m > 1e-6 && deg > 0.0 {
                            let ratio = (twice_m * deg).clamp(0.0, 1.0) / twice_m.clamp(0.0, 1.0);
                            for c in 0..3 {
                                rgba[idx + c] = (rgba[idx + c] + (d_raw[c] * feather) * ratio).clamp(0.0, 1.0);
                            }
                        }
                    }
                    RetouchBlendMode::WocanKeep | RetouchBlendMode::MaskSupportOnly => {
                        let wk = p.desc.wocan_keep.clamp(0.0, 1.0);
                        let wm = p.wocan_mask.map(&sample1).map(|v| v.clamp(0.0, 1.0)).unwrap_or(0.0);
                        let eff = deg * (1.0 - wk * wm).clamp(0.0, 1.0);
                        if eff > 0.0 && d_raw != [0.0; 3] {
                            for c in 0..3 {
                                rgba[idx + c] = (rgba[idx + c] + (d_raw[c] * base_alpha) * eff).clamp(0.0, 1.0);
                            }
                        }
                    }
                    RetouchBlendMode::Sxb => {
                        if deg > 0.0 {
                            let has_body = p.body_mask.is_some();
                            let has_mask = p.mask.is_some();
                            let gate = if let Some(bm) = p.body_mask {
                                sample1(bm).clamp(0.0, 1.0)
                            } else if has_mask {
                                base_alpha.clamp(0.0, 1.0)
                            } else {
                                feather
                            };
                            if gate > 1e-4 {
                                let sxb_master = p.desc.sub_params[0];
                                let sxb_cd = p.desc.sub_params[1];
                                let sxb_yy = p.desc.sub_params[2].clamp(0.0, 1.0);
                                let rem = if sxb_master > 0.0 {
                                    sxb_master * (1.0 + 0.55 * sxb_cd)
                                } else {
                                    sxb_cd
                                };
                                let mut rgb = [rgba[idx], rgba[idx + 1], rgba[idx + 2]];
                                if rem > 0.0 && d_raw != [0.0; 3] {
                                    let rg = if has_body {
                                        rem * gate * base_alpha
                                    } else {
                                        rem * gate
                                    };
                                    for c in 0..3 {
                                        rgb[c] = (rgb[c] + d_raw[c] * rg).clamp(0.0, 1.0);
                                    }
                                }
                                if sxb_yy > 0.0 {
                                    if let Some(jm) = p.wocan_mask {
                                        let jv = sample1(jm).clamp(0.0, 1.0);
                                        let yy_mask = if has_body && has_mask {
                                            gate * base_alpha.clamp(0.0, 1.0)
                                        } else {
                                            gate
                                        };
                                        let sw = (sxb_yy * jv * yy_mask).clamp(0.0, 1.0);
                                        if sw > 1e-4 {
                                            let k = [0.22f32, 0.25, 0.27];
                                            for c in 0..3 {
                                                rgb[c] = (rgb[c] * (1.0 - k[c] * sw)).clamp(0.0, 1.0);
                                            }
                                        }
                                    }
                                }
                                rgba[idx..idx + 3].copy_from_slice(&rgb);
                            }
                        }
                    }
                    RetouchBlendMode::QhqProtect => {
                        let hp = p.desc.sub_params[1].clamp(0.0, 1.0);
                        let eff = if hp > 0.005 {
                            p.wocan_mask.map_or(deg, |m| deg * (1.0 - 0.88 * hp * sample1(m).clamp(0.0, 1.0)).clamp(0.0, 1.0))
                        } else { deg };
                        if eff > 1e-4 && d_raw != [0.0; 3] {
                            for c in 0..3 {
                                rgba[idx + c] = (rgba[idx + c] + d_raw[c] * base_alpha * eff).clamp(0.0, 1.0);
                            }
                        }
                    }
                    RetouchBlendMode::LerpEndpoint => {
                        let alpha = (deg * base_alpha).clamp(0.0, 1.0);
                        if alpha > 0.0 {
                            for c in 0..3 {
                                rgba[idx + c] = (rgba[idx + c] + (d_raw[c] - rgba[idx + c]) * alpha).clamp(0.0, 1.0);
                            }
                        }
                    }
                    _ => {
                        if d_raw != [0.0; 3] && deg > 0.0 {
                            for c in 0..3 {
                                rgba[idx + c] = (rgba[idx + c] + (d_raw[c] * base_alpha) * deg).clamp(0.0, 1.0);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn removal_compositor_shader_validates_all_working_formats_without_device() {
        for format in [wgpu::TextureFormat::Rgba16Float, wgpu::TextureFormat::Rgba32Float] {
            let source = format_shader(format).unwrap();
            let module = naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module).unwrap();
            assert_eq!(RetouchBlendMode::MaskSupportOnly as u32, 10);
            assert!(source.contains("const MODE_MASK_SUPPORT_ONLY: u32 = 10u;"));
        }
    }

    #[test]
    fn under_eye_endpoint_cpu_reference_keeps_signed_delta_support_and_wocan() {
        let delta: Vec<_> = (0..48).map(|i| [0.125, -0.0625, 0.03125][i % 3]).collect();
        let mask: Vec<_> = (0..16).map(|i| [0.0, 0.01, 0.25, 0.8, 1.0][i % 5]).collect();
        let wocan: Vec<_> = (0..16).map(|i| (i % 3) as f32 * 0.5).collect();
        for mode in [RetouchBlendMode::MaskSupportOnly, RetouchBlendMode::WocanKeep] {
            for degree in [0.0, 0.5, 1.0] {
                for keep in [0.0, 0.5, 1.0] {
                    for feather in [false, true] {
                        let mut rgba = [0.5, 0.5, 0.5, 0.3125].repeat(16);
                        let patch = CpuPatch {
                            desc: RetouchPatchDesc { roi_rect: [0, 0, 4, 4], patch_extent: [4, 4], mode, degree,
                                wocan_keep: keep, sub_params: [0.0; 4], do_feather: feather, mask_alpha_div_080: true },
                            delta: &delta, mask: Some(&mask), body_mask: None,
                            wocan_mask: Some(&wocan), multihead: None, high_freq: None,
                        };
                        cpu_apply_patch(4, 4, &mut rgba, &patch);
                        for (i, pixel) in rgba.chunks_exact(4).enumerate() {
                            let mut weight = if mask[i] == 0.0 { 0.0 } else if mode == RetouchBlendMode::MaskSupportOnly {
                                1.0
                            } else { (mask[i] / 0.8).clamp(0.0, 1.0) };
                            if feather {
                                let tx = ((i % 4) as f32 + 0.5).min(3.5 - (i % 4) as f32) / 2.0;
                                let ty = ((i / 4) as f32 + 0.5).min(3.5 - (i / 4) as f32) / 2.0;
                                weight *= tx * tx * (3.0 - 2.0 * tx) * ty * ty * (3.0 - 2.0 * ty);
                            }
                            for c in 0..3 {
                                let expected = 0.5 + delta[i * 3 + c] * weight * degree * (1.0 - keep * wocan[i]);
                                assert!((pixel[c] - expected).abs() < 1e-7, "{mode:?} pixel {i} channel {c}");
                            }
                            assert_eq!(pixel[3].to_bits(), 0.3125f32.to_bits());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn removal_endpoint_cpu_reference_keeps_zero_support_degrees_alpha_and_beard_protection() {
        let delta = [0.125; 4 * 4 * 3];
        let core = [1.0; 16];
        for mode in [RetouchBlendMode::MaskSupportOnly, RetouchBlendMode::QhqProtect, RetouchBlendMode::Standard] {
            for mask_value in [0.0, 0.01, 0.25, 0.8, 1.0] {
                let mask = [mask_value; 16];
                for degree in [0.0, 0.5, 1.0] {
                    for protection in [0.0, 1.0] {
                        let mut rgba = [0.5, 0.5, 0.5, 0.3125].repeat(16);
                        let patch = CpuPatch {
                            desc: RetouchPatchDesc { roi_rect: [0, 0, 4, 4], patch_extent: [4, 4], mode, degree,
                                wocan_keep: 0.0, sub_params: [0.0, protection, 0.0, 0.0],
                                do_feather: false, mask_alpha_div_080: true },
                            delta: &delta, mask: Some(&mask), body_mask: None,
                            wocan_mask: Some(&core), multihead: None, high_freq: None,
                        };
                        cpu_apply_patch(4, 4, &mut rgba, &patch);
                        let gate = if mask_value == 0.0 { 0.0 } else if mode == RetouchBlendMode::Standard {
                            (mask_value / 0.8_f32).clamp(0.0, 1.0)
                        } else { 1.0 };
                        let keep = if mode == RetouchBlendMode::QhqProtect { 1.0 - 0.88 * protection } else { 1.0 };
                        for pixel in rgba.chunks_exact(4) {
                            assert!((pixel[0] - (0.5 + 0.125 * gate * degree * keep)).abs() < 1e-7);
                            assert_eq!(pixel[3], 0.3125);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn gpu_retouch_composite_matches_cpu_f32_reference_sequential() {
        let ctx = GpuContext::new().unwrap();
        let (w, h) = (128u32, 96u32);
        let (pw, ph) = (48u32, 48u32);
        let n_canvas = (w * h) as usize;
        let n_patch = (pw * ph) as usize;

        let base_rgba: Vec<f32> = (0..n_canvas)
            .flat_map(|i| {
                let x = (i % w as usize) as f32 / w as f32;
                let y = (i / w as usize) as f32 / h as f32;
                [0.25 + 0.45 * x, 0.22 + 0.40 * y, 0.20 + 0.35 * (1.0 - x), 0.9]
            })
            .collect();

        let mk_patch = |scale: f32| -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
            let mut delta = vec![0.0f32; n_patch * 3];
            let mut mask = vec![0.0f32; n_patch];
            let mut wocan = vec![0.0f32; n_patch];
            let mut body = vec![0.0f32; n_patch];
            let mut mh = vec![0.0f32; n_patch * 3];
            let mut hf = vec![0.0f32; n_patch * 3];
            for y in 0..ph as usize {
                for x in 0..pw as usize {
                    let i = y * pw as usize + x;
                    let fx = x as f32 / pw as f32 - 0.5;
                    let fy = y as f32 / ph as f32 - 0.5;
                    let dist = (fx * fx + fy * fy).sqrt();
                    let m = (1.0 - dist * 2.2).clamp(0.0, 1.0);
                    mask[i] = m;
                    body[i] = m * 0.9;
                    wocan[i] = if fx > 0.0 { 0.8 * m } else { 0.1 * m };
                    delta[i * 3] = scale * (0.12 - 0.08 * fx);
                    delta[i * 3 + 1] = scale * (-0.06 + 0.09 * fy);
                    delta[i * 3 + 2] = scale * (0.04 * (fx + fy));
                    mh[i * 3] = m;
                    mh[i * 3 + 1] = (m * 0.85).clamp(0.0, 1.0);
                    mh[i * 3 + 2] = (m * 0.45).clamp(0.0, 1.0);
                    hf[i * 3] = 0.03 * fx;
                    hf[i * 3 + 1] = -0.02 * fy;
                    hf[i * 3 + 2] = 0.015 * (fx - fy);
                }
            }
            (delta, mask, body, wocan, mh, hf)
        };

        let p1 = mk_patch(1.0);
        let p2 = mk_patch(-0.8);
        let p3 = mk_patch(0.9);
        let p4 = mk_patch(-0.6);
        let p5 = mk_patch(1.1);
        let mut p6_ep = vec![0.0f32; n_patch * 3];
        for i in 0..n_patch {
            let fx = (i % pw as usize) as f32 / pw as f32;
            let fy = (i / pw as usize) as f32 / ph as f32;
            p6_ep[i * 3] = (0.15 + 0.70 * fx).clamp(0.0, 1.0);
            p6_ep[i * 3 + 1] = (0.20 + 0.65 * fy).clamp(0.0, 1.0);
            p6_ep[i * 3 + 2] = (0.80 - 0.55 * fx).clamp(0.0, 1.0);
        }
        let mask_u8: Vec<u8> = p2.1.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
        let mask_u8_f32: Vec<f32> = mask_u8.iter().map(|v| f32::from(*v) / 255.0).collect();

        let atlases = [
            RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
                extent: [pw, ph], delta_f32: &p1.0, mask_f32: Some(&p1.1), mask_u8: None,
                body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
            }).unwrap(),
            RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
                extent: [pw, ph], delta_f32: &p2.0, mask_f32: None, mask_u8: Some(&mask_u8),
                body_mask_f32: None, wocan_mask_f32: Some(&p2.3), multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
            }).unwrap(),
            RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
                extent: [pw, ph], delta_f32: &p3.0, mask_f32: Some(&p3.1), mask_u8: None,
                body_mask_f32: Some(&p3.2), wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
            }).unwrap(),
            RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
                extent: [pw, ph], delta_f32: &p4.0, mask_f32: Some(&p4.1), mask_u8: None,
                body_mask_f32: Some(&p4.2), wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
            }).unwrap(),
            RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
                extent: [pw, ph], delta_f32: &p5.0, mask_f32: Some(&p5.1), mask_u8: None,
                body_mask_f32: None, wocan_mask_f32: None, multihead_f32: Some(&p5.4), high_freq_f32: Some(&p5.5), use_f32_delta: true,
            }).unwrap(),
            RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
                extent: [pw, ph], delta_f32: &p6_ep, mask_f32: Some(&p1.1), mask_u8: None,
                body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
            }).unwrap(),
            RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
                extent: [pw, ph], delta_f32: &p3.0, mask_f32: None, mask_u8: None,
                body_mask_f32: Some(&p3.2), wocan_mask_f32: Some(&p2.3), multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
            }).unwrap(),
        ];

        let descs = [
            RetouchPatchDesc { do_feather: true, ..RetouchPatchDesc::standard([8, 6, 92, 74], [pw, ph], 82.0) },
            RetouchPatchDesc {
                roi_rect: [20, 12, 118, 86], patch_extent: [pw, ph], mode: RetouchBlendMode::WocanKeep,
                degree: 0.78, wocan_keep: 0.75, sub_params: [0.0; 4], do_feather: true, mask_alpha_div_080: true,
            },
            RetouchPatchDesc {
                roi_rect: [4, 16, 108, 90], patch_extent: [pw, ph], mode: RetouchBlendMode::BodyMask080,
                degree: 0.70, wocan_keep: 0.0, sub_params: [0.0; 4], do_feather: true, mask_alpha_div_080: false,
            },
            RetouchPatchDesc {
                roi_rect: [10, 10, 122, 92], patch_extent: [pw, ph], mode: RetouchBlendMode::BodyNeutralGraySat,
                degree: 0.60, wocan_keep: 0.0, sub_params: [0.0; 4], do_feather: true, mask_alpha_div_080: false,
            },
            RetouchPatchDesc {
                roi_rect: [16, 8, 112, 88], patch_extent: [pw, ph], mode: RetouchBlendMode::BlemishMultiHead,
                degree: 0.90, wocan_keep: 0.0, sub_params: [0.80, 0.55, 0.70, 0.0], do_feather: false, mask_alpha_div_080: false,
            },
            RetouchPatchDesc {
                roi_rect: [12, 10, 108, 84], patch_extent: [pw, ph], mode: RetouchBlendMode::LerpEndpoint,
                degree: 0.65, wocan_keep: 0.0, sub_params: [0.0; 4], do_feather: false, mask_alpha_div_080: false,
            },
            RetouchPatchDesc {
                roi_rect: [24, 14, 108, 86], patch_extent: [pw, ph], mode: RetouchBlendMode::Sxb,
                degree: 1.0, wocan_keep: 0.0, sub_params: [0.85, 0.60, 0.70, 0.0], do_feather: false, mask_alpha_div_080: false,
            },
        ];

        let mut cpu_ref = base_rgba.clone();
        let cpu_patches = [
            CpuPatch { desc: descs[0], delta: &p1.0, mask: Some(&p1.1), body_mask: None, wocan_mask: None, multihead: None, high_freq: None },
            CpuPatch { desc: descs[1], delta: &p2.0, mask: Some(&mask_u8_f32), body_mask: None, wocan_mask: Some(&p2.3), multihead: None, high_freq: None },
            CpuPatch { desc: descs[2], delta: &p3.0, mask: Some(&p3.1), body_mask: Some(&p3.2), wocan_mask: None, multihead: None, high_freq: None },
            CpuPatch { desc: descs[3], delta: &p4.0, mask: Some(&p4.1), body_mask: Some(&p4.2), wocan_mask: None, multihead: None, high_freq: None },
            CpuPatch { desc: descs[4], delta: &p5.0, mask: Some(&p5.1), body_mask: None, wocan_mask: None, multihead: Some(&p5.4), high_freq: Some(&p5.5) },
            CpuPatch { desc: descs[5], delta: &p6_ep, mask: Some(&p1.1), body_mask: None, wocan_mask: None, multihead: None, high_freq: None },
            CpuPatch { desc: descs[6], delta: &p3.0, mask: None, body_mask: Some(&p3.2), wocan_mask: Some(&p2.3), multihead: None, high_freq: None },
        ];
        for cp in &cpu_patches {
            cpu_apply_patch(w as usize, h as usize, &mut cpu_ref, cp);
        }

        let ops: Vec<_> = descs.iter().zip(&atlases).map(|(desc, atlas)| RetouchCompositeOp { desc: *desc, atlas }).collect();

        // Check exact Rgba32Float parity <= 1e-4
        let pass_f32 = RetouchCompositePass::with_format_cached(&ctx.device, wgpu::TextureFormat::Rgba32Float, None).unwrap();
        let ping_f32 = create_rw_tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
        let pong_f32 = create_rw_tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
        upload_rgba_f32_tex(&ctx, &ping_f32, &base_rgba);
        let mut enc_f32 = ctx.device.create_command_encoder(&Default::default());
        let in_ping = pass_f32.encode_sequence(&ctx.device, &mut enc_f32, &ping_f32, &pong_f32, &ops, RetouchColorSpace::CanonicalSrgb).unwrap();
        let gpu_f32 = read_rgba_tex(&ctx, enc_f32, if in_ping { &ping_f32 } else { &pong_f32 });

        let mut max_abs = 0.0f32;
        for (a, b) in gpu_f32.iter().zip(&cpu_ref) {
            max_abs = max_abs.max((a - b).abs());
        }
        assert!(max_abs <= 1e-4, "RetouchCompositePass F32 vs CPU parity exceeded 1e-4: max_abs={max_abs}");

        // Check Rgba16Float production F16 ping-pong parity <= 1 LSB after sRGB quantization
        let pass_f16 = RetouchCompositePass::new(&ctx.device).unwrap();
        let ping_f16 = create_rw_tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba16Float);
        let pong_f16 = create_rw_tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba16Float);
        upload_rgba_f32_tex(&ctx, &ping_f16, &base_rgba);
        let mut enc_f16 = ctx.device.create_command_encoder(&Default::default());
        let in_ping_16 = pass_f16.encode_sequence(&ctx.device, &mut enc_f16, &ping_f16, &pong_f16, &ops, RetouchColorSpace::CanonicalSrgb).unwrap();
        let gpu_f16 = read_rgba_tex(&ctx, enc_f16, if in_ping_16 { &ping_f16 } else { &pong_f16 });
        let max_lsb = gpu_f16.iter().zip(&cpu_ref).map(|(a, b)| srgb_u8(*a).abs_diff(srgb_u8(*b))).max().unwrap();
        assert!(max_lsb <= 1, "RetouchCompositePass F16 sRGB LSB parity failed: max_lsb={max_lsb}");
    }

    #[test]
    fn gpu_transfer_l3_matches_cpu_f32_reference() {
        let ctx = GpuContext::new().unwrap();
        let (bw, bh) = (96u32, 96u32);
        let (ow, oh) = (64u32, 64u32);
        let (ox, oy) = (16u32, 14u32);
        let nb = (bw * bh) as usize;
        let no = (ow * oh) as usize;

        let mut l1 = vec![0.0f32; nb * 4];
        let mut l2 = vec![0.0f32; nb * 4];
        let mut l3 = vec![0.0f32; no * 4];
        for y in 0..bh as usize {
            for x in 0..bw as usize {
                let i = (y * bw as usize + x) * 4;
                let r1 = 0.35 + 0.30 * (x as f32 / bw as f32);
                let g1 = 0.25 + 0.25 * (y as f32 / bh as f32);
                let b1 = 0.20 + 0.20 * ((x + y) as f32 / (bw + bh) as f32);
                l1[i] = r1; l1[i + 1] = g1; l1[i + 2] = b1; l1[i + 3] = 1.0;
                // Distinct retouch deltas triggering clean neighborhood ring (l2_diff > 0.025)
                let patch = ((x >= 32 && x < 64 && y >= 32 && y < 64) as i32) as f32;
                l2[i] = (r1 + 0.09 * patch).clamp(0.0, 1.0);
                l2[i + 1] = (g1 + 0.05 * patch).clamp(0.0, 1.0);
                l2[i + 2] = (b1 - 0.02 * patch).clamp(0.0, 1.0);
                l2[i + 3] = 1.0;
            }
        }
        for y in 0..oh as usize {
            for x in 0..ow as usize {
                let bi = ((oy as usize + y) * bw as usize + (ox as usize + x)) * 4;
                let oi = (y * ow as usize + x) * 4;
                // Grade shift + one row near monochromizing guard
                if y == 4 {
                    l3[oi] = l1[bi];
                    l3[oi + 1] = l1[bi + 1];
                    l3[oi + 2] = l1[bi + 2];
                } else if y == 10 {
                    let gray = 0.2126 * l1[bi] + 0.7152 * l1[bi + 1] + 0.0722 * l1[bi + 2];
                    l3[oi] = gray + 0.005;
                    l3[oi + 1] = gray;
                    l3[oi + 2] = gray;
                } else {
                    l3[oi] = (l1[bi] * 1.15).clamp(0.0, 1.0);
                    l3[oi + 1] = (l1[bi + 1] * 1.05).clamp(0.0, 1.0);
                    l3[oi + 2] = (l1[bi + 2] * 0.88).clamp(0.0, 1.0);
                }
                l3[oi + 3] = 0.85;
            }
        }

        // Exact CPU reference matching linear-light TransferL3
        const EPS: f32 = 0.004;
        const RING: [(isize, isize); 16] = [
            (-8, 0), (8, 0), (0, -8), (0, 8), (-6, -6), (6, -6), (-6, 6), (6, 6),
            (-16, 0), (16, 0), (0, -16), (0, 16), (-11, -11), (11, -11), (-11, 11), (11, 11),
        ];
        let mut cpu_out = l3.clone();
        for y in 0..oh as usize {
            for x in 0..ow as usize {
                let bi = ((oy as usize + y) * bw as usize + (ox as usize + x)) * 4;
                let oi = (y * ow as usize + x) * 4;
                let (l1r, l1g, l1b) = (l1[bi], l1[bi + 1], l1[bi + 2]);
                let (l2r, l2g, l2b) = (l2[bi], l2[bi + 1], l2[bi + 2]);
                let (l3r, l3g, l3b) = (l3[oi], l3[oi + 1], l3[oi + 2]);
                if (l2r - l1r).abs() < 1e-6 && (l2g - l1g).abs() < 1e-6 && (l2b - l1b).abs() < 1e-6 {
                    continue;
                }
                if (l3r - l1r).abs() < 1e-6 && (l3g - l1g).abs() < 1e-6 && (l3b - l1b).abs() < 1e-6 {
                    cpu_out[oi] = l2r;
                    cpu_out[oi + 1] = l2g;
                    cpu_out[oi + 2] = l2b;
                    continue;
                }
                let mut mr = ((l3r + EPS) / (l1r + EPS)).min(16.0);
                let mut mg = ((l3g + EPS) / (l1g + EPS)).min(16.0);
                let mut mb = ((l3b + EPS) / (l1b + EPS)).min(16.0);
                let (s1r, s1g, s1b) = (lin_to_srgb(l1r), lin_to_srgb(l1g), lin_to_srgb(l1b));
                let (s2r, s2g, s2b) = (lin_to_srgb(l2r), lin_to_srgb(l2g), lin_to_srgb(l2b));
                let l2_diff = (s2r - s1r).abs().max((s2g - s1g).abs()).max((s2b - s1b).abs());
                if l2_diff > 0.025 {
                    let (mut w_sum, mut smr, mut smg, mut smb) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    for &(dx, dy) in &RING {
                        let nx = (x as isize + dx).clamp(0, ow as isize - 1) as usize;
                        let ny = (y as isize + dy).clamp(0, oh as isize - 1) as usize;
                        let nbi = ((oy as usize + ny) * bw as usize + (ox as usize + nx)) * 4;
                        let noi = (ny * ow as usize + nx) * 4;
                        let (ns1r, ns1g, ns1b) = (lin_to_srgb(l1[nbi]), lin_to_srgb(l1[nbi + 1]), lin_to_srgb(l1[nbi + 2]));
                        let (ns2r, ns2g, ns2b) = (lin_to_srgb(l2[nbi]), lin_to_srgb(l2[nbi + 1]), lin_to_srgb(l2[nbi + 2]));
                        let nb_change = (ns2r - ns1r).abs().max((ns2g - ns1g).abs()).max((ns2b - ns1b).abs());
                        let nb_col = ((ns2r - s2r).abs() + (ns2g - s2g).abs() + (ns2b - s2b).abs()) / 3.0;
                        let w = (-nb_change * 32.0 - nb_col * 12.0).exp();
                        if w > 1e-3 {
                            smr += w * ((l3[noi] + EPS) / (l1[nbi] + EPS)).min(16.0);
                            smg += w * ((l3[noi + 1] + EPS) / (l1[nbi + 1] + EPS)).min(16.0);
                            smb += w * ((l3[noi + 2] + EPS) / (l1[nbi + 2] + EPS)).min(16.0);
                            w_sum += w;
                        }
                    }
                    if w_sum > 0.15 {
                        let t = ((l2_diff - 0.025) / 0.060).clamp(0.0, 1.0);
                        let smooth = t * t * (3.0 - 2.0 * t);
                        let conf = ((w_sum - 0.15) / 1.35).clamp(0.0, 1.0);
                        let blend = smooth * conf;
                        mr += (smr / w_sum - mr) * blend;
                        mg += (smg / w_sum - mg) * blend;
                        mb += (smb / w_sum - mb) * blend;
                    }
                }
                let (mut or, mut og, mut ob) = ((l2r + EPS) * mr - EPS, (l2g + EPS) * mg - EPS, (l2b + EPS) * mb - EPS);
                let c1 = l1r.max(l1g).max(l1b) - l1r.min(l1g).min(l1b);
                let c3 = l3r.max(l3g).max(l3b) - l3r.min(l3g).min(l3b);
                if c1 > EPS && c3 < c1 * 0.25 {
                    let sr = (c3 / (c1 * 0.25)).clamp(0.0, 1.0);
                    let y_out = 0.2126 * or + 0.7152 * og + 0.0722 * ob;
                    or = y_out + (or - y_out) * sr;
                    og = y_out + (og - y_out) * sr;
                    ob = y_out + (ob - y_out) * sr;
                }
                cpu_out[oi] = or.max(0.0);
                cpu_out[oi + 1] = og.max(0.0);
                cpu_out[oi + 2] = ob.max(0.0);
            }
        }

        let t_pass = TransferL3Pass::with_format_cached(&ctx.device, wgpu::TextureFormat::Rgba32Float, None).unwrap();
        let l1_t = create_rw_tex(&ctx.device, bw, bh, wgpu::TextureFormat::Rgba32Float);
        let l2_t = create_rw_tex(&ctx.device, bw, bh, wgpu::TextureFormat::Rgba32Float);
        let l3_t = create_rw_tex(&ctx.device, ow, oh, wgpu::TextureFormat::Rgba32Float);
        let out_t = create_rw_tex(&ctx.device, ow, oh, wgpu::TextureFormat::Rgba32Float);
        upload_rgba_f32_tex(&ctx, &l1_t, &l1);
        upload_rgba_f32_tex(&ctx, &l2_t, &l2);
        upload_rgba_f32_tex(&ctx, &l3_t, &l3);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        t_pass.encode(&ctx.device, &mut enc, &TransferL3Inputs {
            l1_base: &l1_t, l2_retouched: &l2_t, l3_live: &l3_t,
            l2_offset: [ox, oy], clean_neighborhood: true, color_space: RetouchColorSpace::LinearSrgb,
        }, &out_t).unwrap();
        let gpu_out = read_rgba_tex(&ctx, enc, &out_t);
        let max_abs = gpu_out.iter().zip(&cpu_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_abs <= 1e-4, "TransferL3Pass F32 vs CPU parity exceeded 1e-4: max_abs={max_abs}");
    }

    #[test]
    fn gpu_core_pipeline_retouch_hook_executes_before_s3_to_s7() {
        use crate::uniforms::{
            color::ColorParams, denoise::DenoiseParams, geometry::GeometryParams, tone::ToneParams,
        };
        let engine = WgpuRenderEngine::new().unwrap();
        let (w, h) = (64u32, 64u32);
        let f16_bytes: Vec<u8> = (0..w * h)
            .flat_map(|_| [srgb_to_lin(0.45), srgb_to_lin(0.45), srgb_to_lin(0.45), 1.0])
            .flat_map(|v| f16::from_f32(v).to_le_bytes())
            .collect();
        engine.load_source(w, h, &f16_bytes, SourceEncoding::LinearSrgb).unwrap();

        let (pw, ph) = (16u32, 16u32);
        let delta: Vec<f32> = (0..pw * ph).flat_map(|_| [0.25f32, -0.10, -0.10]).collect();
        let mask: Vec<f32> = vec![1.0f32; (pw * ph) as usize];
        let atlas = engine.create_retouch_delta_atlas(&RetouchAtlasHostSlices {
            extent: [pw, ph], delta_f32: &delta, mask_f32: Some(&mask), mask_u8: None,
            body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: false,
        }).unwrap();
        let ops = [RetouchCompositeOp {
            desc: RetouchPatchDesc::standard([16, 16, 48, 48], [pw, ph], 100.0),
            atlas: &atlas,
        }];
        let params = RenderParams {
            geometry: GeometryParams { full_size: [w, h], canvas_size: [w, h], ..Default::default() },
            denoise: DenoiseParams {
                luminance_amount: 0., chroma_amount: 0., luminance_detail: 50.,
                luminance_contrast: 0., color_detail: 50., color_smoothness: 50.,
                dehaze: 0., tone_high_ev: 0., input_origin: [0; 2], padding: [0; 2],
            },
            tone: ToneParams::default(),
            color: ColorParams::default(),
        };
        let base_frame = engine.render_adjusted_roi_rgba_with_retouch(
            &params, &ColorSidecars::default(), &[], &Default::default(), &PortraitParams::default(), None, None,
        ).unwrap();
        let retouch = RetouchPipelineStage {
            ops: &ops,
            color_space: RetouchColorSpace::LinearSrgb,
            l3_transfer: None,
            revision_fingerprint: 42,
        };
        let patched_frame = engine.render_adjusted_roi_rgba_with_retouch(
            &params, &ColorSidecars::default(), &[], &Default::default(), &PortraitParams::default(), None, Some(&retouch),
        ).unwrap();
        // Outside ROI (2,2): identical; inside ROI (32,32): brighter red, lower green/blue
        let out_px = (2 * w as usize + 2) * 4;
        assert_eq!(&base_frame.rgba[out_px..out_px + 4], &patched_frame.rgba[out_px..out_px + 4]);
        let in_px = (32 * w as usize + 32) * 4;
        assert!(patched_frame.rgba[in_px] > base_frame.rgba[in_px] + 40);
        assert!(patched_frame.rgba[in_px + 1] < base_frame.rgba[in_px + 1] - 15);
    }

    fn cpu_transfer_l3_rgba8_ref(
        base_rgba8: &[u8],
        base_w: usize,
        l2_rgba_f32: &[f32],
        l3_rgba8: &[u8],
        l3_w: usize,
        l3_h: usize,
        ox: usize,
        oy: usize,
        clean_nb: bool,
    ) -> Vec<u8> {
        const EPS: f32 = 0.004;
        const RING: [(isize, isize); 16] = [
            (-8, 0), (8, 0), (0, -8), (0, 8), (-6, -6), (6, -6), (-6, 6), (6, 6),
            (-16, 0), (16, 0), (0, -16), (0, 16), (-11, -11), (11, -11), (-11, 11), (11, 11),
        ];
        let l2_u8: Vec<u8> = l2_rgba_f32.iter().map(|&v| srgb_u8(v)).collect();
        let mut out = l3_rgba8.to_vec();
        for y in 0..l3_h {
            for x in 0..l3_w {
                let bi = ((oy + y) * base_w + (ox + x)) * 4;
                let oi = (y * l3_w + x) * 4;
                let (r1, g1, b1) = (base_rgba8[bi], base_rgba8[bi + 1], base_rgba8[bi + 2]);
                let (r2, g2, b2) = (l2_u8[bi], l2_u8[bi + 1], l2_u8[bi + 2]);
                if r2 == r1 && g2 == g1 && b2 == b1 {
                    continue;
                }
                let (r3, g3, b3) = (l3_rgba8[oi], l3_rgba8[oi + 1], l3_rgba8[oi + 2]);
                if r3 == r1 && g3 == g1 && b3 == b1 {
                    out[oi] = r2;
                    out[oi + 1] = g2;
                    out[oi + 2] = b2;
                    continue;
                }
                let (l1r, l1g, l1b) = (srgb_to_lin(r1 as f32 / 255.0), srgb_to_lin(g1 as f32 / 255.0), srgb_to_lin(b1 as f32 / 255.0));
                let (l2r, l2g, l2b) = (srgb_to_lin(r2 as f32 / 255.0), srgb_to_lin(g2 as f32 / 255.0), srgb_to_lin(b2 as f32 / 255.0));
                let (l3r, l3g, l3b) = (srgb_to_lin(r3 as f32 / 255.0), srgb_to_lin(g3 as f32 / 255.0), srgb_to_lin(b3 as f32 / 255.0));
                let mut mr = ((l3r + EPS) / (l1r + EPS)).min(16.0);
                let mut mg = ((l3g + EPS) / (l1g + EPS)).min(16.0);
                let mut mb = ((l3b + EPS) / (l1b + EPS)).min(16.0);
                if clean_nb && l3_w >= 8 && l3_h >= 8 {
                    let l2_diff = (r2 as i32 - r1 as i32).abs()
                        .max((g2 as i32 - g1 as i32).abs())
                        .max((b2 as i32 - b1 as i32).abs()) as f32 / 255.0;
                    if l2_diff > 0.025 {
                        let (mut w_sum, mut smr, mut smg, mut smb) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        for &(dx, dy) in &RING {
                            let nx = (x as isize + dx).clamp(0, l3_w as isize - 1) as usize;
                            let ny = (y as isize + dy).clamp(0, l3_h as isize - 1) as usize;
                            let nbi = ((oy + ny) * base_w + (ox + nx)) * 4;
                            let noi = (ny * l3_w + nx) * 4;
                            let (nr1, ng1, nb1) = (base_rgba8[nbi], base_rgba8[nbi + 1], base_rgba8[nbi + 2]);
                            let (nr2, ng2, nb2) = (l2_u8[nbi], l2_u8[nbi + 1], l2_u8[nbi + 2]);
                            let nb_change = (nr2 as i32 - nr1 as i32).abs()
                                .max((ng2 as i32 - ng1 as i32).abs())
                                .max((nb2 as i32 - nb1 as i32).abs()) as f32 / 255.0;
                            let nb_col = ((nr2 as i32 - r2 as i32).abs()
                                + (ng2 as i32 - g2 as i32).abs()
                                + (nb2 as i32 - b2 as i32).abs()) as f32 / (3.0 * 255.0);
                            let w = (-nb_change * 32.0 - nb_col * 12.0).exp();
                            if w > 1e-3 {
                                let (nl1r, nl1g, nl1b) = (srgb_to_lin(nr1 as f32 / 255.0), srgb_to_lin(ng1 as f32 / 255.0), srgb_to_lin(nb1 as f32 / 255.0));
                                let (nl3r, nl3g, nl3b) = (srgb_to_lin(l3_rgba8[noi] as f32 / 255.0), srgb_to_lin(l3_rgba8[noi + 1] as f32 / 255.0), srgb_to_lin(l3_rgba8[noi + 2] as f32 / 255.0));
                                smr += w * ((nl3r + EPS) / (nl1r + EPS)).min(16.0);
                                smg += w * ((nl3g + EPS) / (nl1g + EPS)).min(16.0);
                                smb += w * ((nl3b + EPS) / (nl1b + EPS)).min(16.0);
                                w_sum += w;
                            }
                        }
                        if w_sum > 0.15 {
                            let t = ((l2_diff - 0.025) / 0.060).clamp(0.0, 1.0);
                            let smooth = t * t * (3.0 - 2.0 * t);
                            let conf = ((w_sum - 0.15) / 1.35).clamp(0.0, 1.0);
                            let blend = smooth * conf;
                            mr += (smr / w_sum - mr) * blend;
                            mg += (smg / w_sum - mg) * blend;
                            mb += (smb / w_sum - mb) * blend;
                        }
                    }
                }
                let (mut or, mut og, mut ob) = ((l2r + EPS) * mr - EPS, (l2g + EPS) * mg - EPS, (l2b + EPS) * mb - EPS);
                let c1 = l1r.max(l1g).max(l1b) - l1r.min(l1g).min(l1b);
                let c3 = l3r.max(l3g).max(l3b) - l3r.min(l3g).min(l3b);
                if c1 > EPS && c3 < c1 * 0.25 {
                    let sr = (c3 / (c1 * 0.25)).clamp(0.0, 1.0);
                    let y_out = 0.2126 * or + 0.7152 * og + 0.0722 * ob;
                    or = y_out + (or - y_out) * sr;
                    og = y_out + (og - y_out) * sr;
                    ob = y_out + (ob - y_out) * sr;
                }
                out[oi] = srgb_u8(lin_to_srgb(or.max(0.0)));
                out[oi + 1] = srgb_u8(lin_to_srgb(og.max(0.0)));
                out[oi + 2] = srgb_u8(lin_to_srgb(ob.max(0.0)));
            }
        }
        out
    }

    #[test]
    fn gpu_composite_sequence_rgba8_lerp_and_sparse_with_atlas_lru_and_l3() {
        let engine = WgpuRenderEngine::new().unwrap();
        let (bw, bh) = (128u32, 96u32);
        let (pw, ph) = (48u32, 48u32);
        let n_base = (bw * bh) as usize;
        let n_patch = (pw * ph) as usize;

        let base_rgba8: Vec<u8> = (0..n_base)
            .flat_map(|i| {
                let x = (i % bw as usize) as f32 / bw as f32;
                let y = (i / bw as usize) as f32 / bh as f32;
                [
                    srgb_u8(0.24 + 0.44 * x),
                    srgb_u8(0.22 + 0.38 * y),
                    srgb_u8(0.20 + 0.34 * (1.0 - x)),
                    231,
                ]
            })
            .collect();
        let base_f32: Vec<f32> = base_rgba8.iter().map(|&v| f32::from(v) / 255.0).collect();

        // Full-frame LerpEndpoint (StageData::Full) + makeup_protect LerpEndpoint
        let mut full_ep = vec![0.0f32; n_base * 3];
        let mut full_skin_mask = vec![0.0f32; n_base];
        let mut makeup_base = vec![0.0f32; n_base * 3];
        let mut makeup_mask = vec![0.0f32; n_base];
        for y in 0..bh as usize {
            for x in 0..bw as usize {
                let i = y * bw as usize + x;
                let fx = x as f32 / bw as f32 - 0.5;
                let fy = y as f32 / bh as f32 - 0.5;
                let dist = (fx * fx + fy * fy).sqrt();
                full_skin_mask[i] = (1.0 - dist * 1.9).clamp(0.0, 1.0);
                full_ep[i * 3] = (base_f32[i * 4] + 0.14).clamp(0.0, 1.0);
                full_ep[i * 3 + 1] = (base_f32[i * 4 + 1] + 0.08).clamp(0.0, 1.0);
                full_ep[i * 3 + 2] = (base_f32[i * 4 + 2] - 0.04).clamp(0.0, 1.0);

                makeup_base[i * 3] = base_f32[i * 4];
                makeup_base[i * 3 + 1] = base_f32[i * 4 + 1];
                makeup_base[i * 3 + 2] = base_f32[i * 4 + 2];
                // Protect eye/lip-like band
                let mx = (x as f32 - 64.0) / 16.0;
                let my = (y as f32 - 42.0) / 8.0;
                makeup_mask[i] = if mx * mx + my * my <= 1.0 { 0.85 } else { 0.0 };
            }
        }

        // Sparse patches (Standard, BlemishMultiHead, Sxb)
        let mut std_delta = vec![0.0f32; n_patch * 3];
        let mut std_mask_u8 = vec![0u8; n_patch];
        let mut blemish_delta = vec![0.0f32; n_patch * 3];
        let mut blemish_mask = vec![0.0f32; n_patch];
        let mut blemish_mh = vec![0.0f32; n_patch * 3];
        let mut blemish_hf = vec![0.0f32; n_patch * 3];
        let mut sxb_delta = vec![0.0f32; n_patch * 3];
        let mut sxb_body = vec![0.0f32; n_patch];
        let mut sxb_jaw = vec![0.0f32; n_patch];
        for y in 0..ph as usize {
            for x in 0..pw as usize {
                let i = y * pw as usize + x;
                let fx = x as f32 / pw as f32 - 0.5;
                let fy = y as f32 / ph as f32 - 0.5;
                let m = (1.0 - (fx * fx + fy * fy).sqrt() * 2.1).clamp(0.0, 1.0);
                std_mask_u8[i] = (m * 255.0).round() as u8;
                std_delta[i * 3] = 0.08 * (0.5 - fx);
                std_delta[i * 3 + 1] = -0.05 * fy;
                std_delta[i * 3 + 2] = 0.03;

                blemish_mask[i] = m;
                blemish_delta[i * 3] = 0.11;
                blemish_delta[i * 3 + 1] = -0.04;
                blemish_delta[i * 3 + 2] = -0.02;
                blemish_mh[i * 3] = m;
                blemish_mh[i * 3 + 1] = (m * 0.85).clamp(0.0, 1.0);
                blemish_mh[i * 3 + 2] = (m * 0.45).clamp(0.0, 1.0);
                blemish_hf[i * 3] = 0.025 * fx;
                blemish_hf[i * 3 + 1] = -0.015 * fy;
                blemish_hf[i * 3 + 2] = 0.01;

                sxb_body[i] = (m * 0.9).clamp(0.0, 1.0);
                sxb_jaw[i] = (0.7 * m).clamp(0.0, 1.0);
                sxb_delta[i * 3] = 0.07;
                sxb_delta[i * 3 + 1] = 0.05;
                sxb_delta[i * 3 + 2] = 0.02;
            }
        }
        let std_mask_f32: Vec<f32> = std_mask_u8.iter().map(|&v| f32::from(v) / 255.0).collect();

        let descs = [
            RetouchPatchDesc {
                roi_rect: [0, 0, bw as i32, bh as i32],
                patch_extent: [bw, bh],
                mode: RetouchBlendMode::LerpEndpoint,
                degree: 0.75,
                wocan_keep: 0.0,
                sub_params: [0.0; 4],
                do_feather: false,
                mask_alpha_div_080: false,
            },
            RetouchPatchDesc {
                do_feather: true,
                ..RetouchPatchDesc::standard([8, 6, 92, 74], [pw, ph], 80.0)
            },
            RetouchPatchDesc {
                roi_rect: [16, 8, 112, 88],
                patch_extent: [pw, ph],
                mode: RetouchBlendMode::BlemishMultiHead,
                degree: 0.90,
                wocan_keep: 0.0,
                sub_params: [0.80, 0.55, 0.70, 0.0],
                do_feather: false,
                mask_alpha_div_080: false,
            },
            RetouchPatchDesc {
                roi_rect: [24, 14, 108, 86],
                patch_extent: [pw, ph],
                mode: RetouchBlendMode::Sxb,
                degree: 1.0,
                wocan_keep: 0.0,
                sub_params: [0.85, 0.60, 0.70, 0.0],
                do_feather: false,
                mask_alpha_div_080: false,
            },
            RetouchPatchDesc {
                roi_rect: [0, 0, bw as i32, bh as i32],
                patch_extent: [bw, bh],
                mode: RetouchBlendMode::LerpEndpoint,
                degree: 1.0,
                wocan_keep: 0.0,
                sub_params: [0.0; 4],
                do_feather: false,
                mask_alpha_div_080: false,
            },
        ];

        let mut cpu_l2 = base_f32.clone();
        let cpu_patches = [
            CpuPatch { desc: descs[0], delta: &full_ep, mask: Some(&full_skin_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None },
            CpuPatch { desc: descs[1], delta: &std_delta, mask: Some(&std_mask_f32), body_mask: None, wocan_mask: None, multihead: None, high_freq: None },
            CpuPatch { desc: descs[2], delta: &blemish_delta, mask: Some(&blemish_mask), body_mask: None, wocan_mask: None, multihead: Some(&blemish_mh), high_freq: Some(&blemish_hf) },
            CpuPatch { desc: descs[3], delta: &sxb_delta, mask: None, body_mask: Some(&sxb_body), wocan_mask: Some(&sxb_jaw), multihead: None, high_freq: None },
            CpuPatch { desc: descs[4], delta: &makeup_base, mask: Some(&makeup_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None },
        ];
        for cp in &cpu_patches {
            cpu_apply_patch(bw as usize, bh as usize, &mut cpu_l2, cp);
        }

        let keys = [101u64, 102, 103, 104, 105];
        let ops_with_slices = vec![
            GpuRetouchOp {
                atlas_key: keys[0],
                desc: descs[0],
                host_slices: Some(RetouchAtlasHostSlices {
                    extent: [bw, bh], delta_f32: &full_ep, mask_f32: Some(&full_skin_mask), mask_u8: None,
                    body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: false,
                }),
            },
            GpuRetouchOp {
                atlas_key: keys[1],
                desc: descs[1],
                host_slices: Some(RetouchAtlasHostSlices {
                    extent: [pw, ph], delta_f32: &std_delta, mask_f32: None, mask_u8: Some(&std_mask_u8),
                    body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: false,
                }),
            },
            GpuRetouchOp {
                atlas_key: keys[2],
                desc: descs[2],
                host_slices: Some(RetouchAtlasHostSlices {
                    extent: [pw, ph], delta_f32: &blemish_delta, mask_f32: Some(&blemish_mask), mask_u8: None,
                    body_mask_f32: None, wocan_mask_f32: None, multihead_f32: Some(&blemish_mh), high_freq_f32: Some(&blemish_hf), use_f32_delta: false,
                }),
            },
            GpuRetouchOp {
                atlas_key: keys[3],
                desc: descs[3],
                host_slices: Some(RetouchAtlasHostSlices {
                    extent: [pw, ph], delta_f32: &sxb_delta, mask_f32: None, mask_u8: None,
                    body_mask_f32: Some(&sxb_body), wocan_mask_f32: Some(&sxb_jaw), multihead_f32: None, high_freq_f32: None, use_f32_delta: false,
                }),
            },
            GpuRetouchOp {
                atlas_key: keys[4],
                desc: descs[4],
                host_slices: Some(RetouchAtlasHostSlices {
                    extent: [bw, bh], delta_f32: &makeup_base, mask_f32: Some(&makeup_mask), mask_u8: None,
                    body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: false,
                }),
            },
        ];

        // 1) First call uploads atlases into GPU LRU and crops L2 without TransferL3
        let crop = [12u32, 10, 96, 72];
        let gpu_crop_u8 = engine
            .composite_retouch_sequence_rgba8(
                [bw, bh],
                &base_rgba8,
                &ops_with_slices,
                RetouchColorSpace::CanonicalSrgb,
                None,
                crop,
            )
            .unwrap();
        assert_eq!(engine.retouch_atlas_count(), 5);
        assert_eq!(engine.has_retouch_atlases(&keys), vec![true; 5]);
        assert!(keys.iter().all(|&k| engine.has_retouch_atlas(k)));
        let mut max_crop_lsb = 0u8;
        for y in 0..crop[3] as usize {
            for x in 0..crop[2] as usize {
                let gi = (y * crop[2] as usize + x) * 4;
                let ci = ((crop[1] as usize + y) * bw as usize + (crop[0] as usize + x)) * 4;
                for c in 0..3 {
                    max_crop_lsb = max_crop_lsb.max(gpu_crop_u8[gi + c].abs_diff(srgb_u8(cpu_l2[ci + c])));
                }
                assert_eq!(gpu_crop_u8[gi + 3], base_rgba8[ci + 3]);
            }
        }
        assert!(max_crop_lsb <= 1, "crop L2 sRGB LSB diff exceeded 1: {max_crop_lsb}");

        // 2) Second call passes `host_slices: None` (GPU LRU cache hit!) + fused `TransferL3Pass`
        let (l3_w, l3_h) = (80u32, 64u32);
        let (ox, oy) = (16u32, 12u32);
        let mut l3_rgba8 = vec![0u8; (l3_w * l3_h * 4) as usize];
        for y in 0..l3_h as usize {
            for x in 0..l3_w as usize {
                let bi = ((oy as usize + y) * bw as usize + (ox as usize + x)) * 4;
                let oi = (y * l3_w as usize + x) * 4;
                if y == 4 {
                    l3_rgba8[oi] = base_rgba8[bi];
                    l3_rgba8[oi + 1] = base_rgba8[bi + 1];
                    l3_rgba8[oi + 2] = base_rgba8[bi + 2];
                } else if y == 10 {
                    let gray = ((0.2126 * base_f32[bi] + 0.7152 * base_f32[bi + 1] + 0.0722 * base_f32[bi + 2]) * 255.0).round() as u8;
                    l3_rgba8[oi] = gray.saturating_add(1);
                    l3_rgba8[oi + 1] = gray;
                    l3_rgba8[oi + 2] = gray;
                } else {
                    l3_rgba8[oi] = srgb_u8(lin_to_srgb((srgb_to_lin(base_f32[bi]) * 1.18).clamp(0.0, 1.0)));
                    l3_rgba8[oi + 1] = srgb_u8(lin_to_srgb((srgb_to_lin(base_f32[bi + 1]) * 1.04).clamp(0.0, 1.0)));
                    l3_rgba8[oi + 2] = srgb_u8(lin_to_srgb((srgb_to_lin(base_f32[bi + 2]) * 0.90).clamp(0.0, 1.0)));
                }
                l3_rgba8[oi + 3] = 201;
            }
        }
        let ops_cached: Vec<GpuRetouchOp<'_>> = descs
            .iter()
            .zip(keys)
            .map(|(&desc, atlas_key)| GpuRetouchOp {
                atlas_key,
                desc,
                host_slices: None,
            })
            .collect();
        let gpu_l3_u8 = engine
            .composite_retouch_sequence_rgba8(
                [bw, bh],
                &base_rgba8,
                &ops_cached,
                RetouchColorSpace::CanonicalSrgb,
                Some((&l3_rgba8, [l3_w, l3_h], [ox, oy], true)),
                [0, 0, bw, bh],
            )
            .unwrap();
        let cpu_l3_u8 = cpu_transfer_l3_rgba8_ref(
            &base_rgba8,
            bw as usize,
            &cpu_l2,
            &l3_rgba8,
            l3_w as usize,
            l3_h as usize,
            ox as usize,
            oy as usize,
            true,
        );
        let cpu_l3_from_f32 = {
            // Compute L3 reference directly from float cpu_l2 (without intermediate u8 quantization)
            let mut out = l3_rgba8.to_vec();
            const EPS: f32 = 0.004;
            const RING: [(isize, isize); 16] = [
                (-8, 0), (8, 0), (0, -8), (0, 8), (-6, -6), (6, -6), (-6, 6), (6, 6),
                (-16, 0), (16, 0), (0, -16), (0, 16), (-11, -11), (11, -11), (-11, 11), (11, 11),
            ];
            for y in 0..l3_h as usize {
                for x in 0..l3_w as usize {
                    let bi = ((oy as usize + y) * bw as usize + (ox as usize + x)) * 4;
                    let oi = (y * l3_w as usize + x) * 4;
                    let (l1r, l1g, l1b) = (srgb_to_lin(base_f32[bi]), srgb_to_lin(base_f32[bi + 1]), srgb_to_lin(base_f32[bi + 2]));
                    let (s2r, s2g, s2b) = (cpu_l2[bi], cpu_l2[bi + 1], cpu_l2[bi + 2]);
                    let (l2r, l2g, l2b) = (srgb_to_lin(s2r), srgb_to_lin(s2g), srgb_to_lin(s2b));
                    let (l3r, l3g, l3b) = (srgb_to_lin(l3_rgba8[oi] as f32 / 255.0), srgb_to_lin(l3_rgba8[oi + 1] as f32 / 255.0), srgb_to_lin(l3_rgba8[oi + 2] as f32 / 255.0));
                    if (l2r - l1r).abs() < 1e-6 && (l2g - l1g).abs() < 1e-6 && (l2b - l1b).abs() < 1e-6 {
                        continue;
                    }
                    if (l3r - l1r).abs() < 1e-6 && (l3g - l1g).abs() < 1e-6 && (l3b - l1b).abs() < 1e-6 {
                        out[oi] = srgb_u8(s2r);
                        out[oi + 1] = srgb_u8(s2g);
                        out[oi + 2] = srgb_u8(s2b);
                        continue;
                    }
                    let mut mr = ((l3r + EPS) / (l1r + EPS)).min(16.0);
                    let mut mg = ((l3g + EPS) / (l1g + EPS)).min(16.0);
                    let mut mb = ((l3b + EPS) / (l1b + EPS)).min(16.0);
                    let l2_diff = (s2r - base_f32[bi]).abs().max((s2g - base_f32[bi + 1]).abs()).max((s2b - base_f32[bi + 2]).abs());
                    if l2_diff > 0.025 {
                        let (mut w_sum, mut smr, mut smg, mut smb) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        for &(dx, dy) in &RING {
                            let nx = (x as isize + dx).clamp(0, l3_w as isize - 1) as usize;
                            let ny = (y as isize + dy).clamp(0, l3_h as isize - 1) as usize;
                            let nbi = ((oy as usize + ny) * bw as usize + (ox as usize + nx)) * 4;
                            let noi = (ny * l3_w as usize + nx) * 4;
                            let nb_change = (cpu_l2[nbi] - base_f32[nbi]).abs().max((cpu_l2[nbi + 1] - base_f32[nbi + 1]).abs()).max((cpu_l2[nbi + 2] - base_f32[nbi + 2]).abs());
                            let nb_col = ((cpu_l2[nbi] - s2r).abs() + (cpu_l2[nbi + 1] - s2g).abs() + (cpu_l2[nbi + 2] - s2b).abs()) / 3.0;
                            let w = (-nb_change * 32.0 - nb_col * 12.0).exp();
                            if w > 1e-3 {
                                let (nl1r, nl1g, nl1b) = (srgb_to_lin(base_f32[nbi]), srgb_to_lin(base_f32[nbi + 1]), srgb_to_lin(base_f32[nbi + 2]));
                                let (nl3r, nl3g, nl3b) = (srgb_to_lin(l3_rgba8[noi] as f32 / 255.0), srgb_to_lin(l3_rgba8[noi + 1] as f32 / 255.0), srgb_to_lin(l3_rgba8[noi + 2] as f32 / 255.0));
                                smr += w * ((nl3r + EPS) / (nl1r + EPS)).min(16.0);
                                smg += w * ((nl3g + EPS) / (nl1g + EPS)).min(16.0);
                                smb += w * ((nl3b + EPS) / (nl1b + EPS)).min(16.0);
                                w_sum += w;
                            }
                        }
                        if w_sum > 0.15 {
                            let t = ((l2_diff - 0.025) / 0.060).clamp(0.0, 1.0);
                            let smooth = t * t * (3.0 - 2.0 * t);
                            let conf = ((w_sum - 0.15) / 1.35).clamp(0.0, 1.0);
                            let blend = smooth * conf;
                            mr += (smr / w_sum - mr) * blend;
                            mg += (smg / w_sum - mg) * blend;
                            mb += (smb / w_sum - mb) * blend;
                        }
                    }
                    let (mut or, mut og, mut ob) = ((l2r + EPS) * mr - EPS, (l2g + EPS) * mg - EPS, (l2b + EPS) * mb - EPS);
                    let c1 = l1r.max(l1g).max(l1b) - l1r.min(l1g).min(l1b);
                    let c3 = l3r.max(l3g).max(l3b) - l3r.min(l3g).min(l3b);
                    if c1 > EPS && c3 < c1 * 0.25 {
                        let sr = (c3 / (c1 * 0.25)).clamp(0.0, 1.0);
                        let y_out = 0.2126 * or + 0.7152 * og + 0.0722 * ob;
                        or = y_out + (or - y_out) * sr;
                        og = y_out + (og - y_out) * sr;
                        ob = y_out + (ob - y_out) * sr;
                    }
                    out[oi] = srgb_u8(lin_to_srgb(or.max(0.0)));
                    out[oi + 1] = srgb_u8(lin_to_srgb(og.max(0.0)));
                    out[oi + 2] = srgb_u8(lin_to_srgb(ob.max(0.0)));
                }
            }
            out
        };
        let mut max_l3_lsb = 0u8;
        let mut max_l3_f32_lsb = 0u8;
        for (i, (&g, &c)) in gpu_l3_u8.iter().zip(&cpu_l3_u8).enumerate() {
            if i % 4 == 3 {
                assert_eq!(g, c, "alpha mismatch at byte {i}");
            } else {
                max_l3_lsb = max_l3_lsb.max(g.abs_diff(c));
                max_l3_f32_lsb = max_l3_f32_lsb.max(g.abs_diff(cpu_l3_from_f32[i]));
            }
        }
        assert!(max_l3_lsb <= 1, "fused composite + TransferL3Pass sRGB LSB diff vs u8 CPU ref exceeded 1: {max_l3_lsb}");
        assert!(max_l3_f32_lsb <= 1, "fused composite + TransferL3Pass sRGB LSB diff vs f32 CPU ref exceeded 1: {max_l3_f32_lsb}");

        // 3) Verify typed error on missing atlas key with host_slices: None
        let miss_err = engine
            .composite_retouch_sequence_rgba8(
                [bw, bh],
                &base_rgba8,
                &[GpuRetouchOp {
                    atlas_key: 999_999,
                    desc: descs[1],
                    host_slices: None,
                }],
                RetouchColorSpace::CanonicalSrgb,
                None,
                [0, 0, bw, bh],
            )
            .unwrap_err();
        assert_eq!(miss_err.to_string(), "retouch atlas cache miss: 999999");
        assert_eq!(
            miss_err.downcast_ref::<RetouchAtlasCacheMissError>(),
            Some(&RetouchAtlasCacheMissError { atlas_key: 999_999 })
        );

        // 4) Verify clear_retouch_atlases clears LRU cleanly
        engine.clear_retouch_atlases();
        assert_eq!(engine.retouch_atlas_count(), 0);
        assert!(!engine.has_retouch_atlas(keys[0]));
        assert!(engine
            .composite_retouch_sequence_rgba8(
                [bw, bh],
                &base_rgba8,
                &ops_cached,
                RetouchColorSpace::CanonicalSrgb,
                None,
                [0, 0, bw, bh],
            )
            .is_err());

        // 5) Verify load_source clears LRU automatically + bounded LRU evicts oldest beyond 96
        let tiny_delta = vec![0.05f32; 4 * 4 * 3];
        let tiny_base = vec![128u8; 8 * 8 * 4];
        let tiny_desc = RetouchPatchDesc::standard([0, 0, 8, 8], [4, 4], 50.0);
        for k in 1000u64..1100u64 {
            let op = GpuRetouchOp {
                atlas_key: k,
                desc: tiny_desc,
                host_slices: Some(RetouchAtlasHostSlices {
                    extent: [4, 4],
                    delta_f32: &tiny_delta,
                    mask_f32: None,
                    mask_u8: None,
                    body_mask_f32: None,
                    wocan_mask_f32: None,
                    multihead_f32: None,
                    high_freq_f32: None,
                    use_f32_delta: false,
                }),
            };
            engine
                .composite_retouch_sequence_rgba8(
                    [8, 8],
                    &tiny_base,
                    &[op],
                    RetouchColorSpace::CanonicalSrgb,
                    None,
                    [0, 0, 8, 8],
                )
                .unwrap();
        }
        assert_eq!(engine.retouch_atlas_count(), 96);
        assert!(!engine.has_retouch_atlas(1000));
        assert!(!engine.has_retouch_atlas(1003));
        assert!(engine.has_retouch_atlas(1004));
        assert!(engine.has_retouch_atlas(1099));

        let f16_src: Vec<u8> = (0..8 * 8 * 4)
            .flat_map(|_| f16::from_f32(0.5).to_le_bytes())
            .collect();
        engine
            .load_source(8, 8, &f16_src, SourceEncoding::LinearSrgb)
            .unwrap();
        assert_eq!(engine.retouch_atlas_count(), 0);
        assert!(!engine.has_retouch_atlas(1099));

        // 6) Verify empty ops fast paths, LinearSrgb sequence parity, and validation errors
        let empty_crop = engine
            .composite_retouch_sequence_rgba8(
                [bw, bh],
                &base_rgba8,
                &[],
                RetouchColorSpace::CanonicalSrgb,
                None,
                crop,
            )
            .unwrap();
        assert_eq!(empty_crop.len(), (crop[2] * crop[3] * 4) as usize);
        let empty_l3 = engine
            .composite_retouch_sequence_rgba8(
                [bw, bh],
                &base_rgba8,
                &[],
                RetouchColorSpace::CanonicalSrgb,
                Some((&l3_rgba8, [l3_w, l3_h], [ox, oy], true)),
                [0, 0, bw, bh],
            )
            .unwrap();
        assert_eq!(empty_l3, l3_rgba8);

        let linear_crop = engine
            .composite_retouch_sequence_rgba8(
                [bw, bh],
                &base_rgba8,
                &ops_with_slices,
                RetouchColorSpace::LinearSrgb,
                None,
                crop,
            )
            .unwrap();
        let lin_base: Vec<f32> = base_rgba8
            .chunks_exact(4)
            .flat_map(|px| [
                srgb_to_lin(f32::from(px[0]) / 255.0),
                srgb_to_lin(f32::from(px[1]) / 255.0),
                srgb_to_lin(f32::from(px[2]) / 255.0),
                f32::from(px[3]) / 255.0,
            ])
            .collect();
        let lin_atlases: Vec<_> = ops_with_slices
            .iter()
            .map(|op| engine.create_retouch_delta_atlas(&op.host_slices.unwrap()).unwrap())
            .collect();
        let lin_ops: Vec<_> = descs
            .iter()
            .zip(&lin_atlases)
            .map(|(&desc, atlas)| RetouchCompositeOp { desc, atlas })
            .collect();
        let lin_ref = engine
            .composite_retouch_patches_f32(bw, bh, &lin_base, RetouchColorSpace::LinearSrgb, &lin_ops, true)
            .unwrap();
        let mut max_lin_lsb = 0u8;
        for y in 0..crop[3] as usize {
            for x in 0..crop[2] as usize {
                let gi = (y * crop[2] as usize + x) * 4;
                let ri = ((crop[1] as usize + y) * bw as usize + (crop[0] as usize + x)) * 4;
                for c in 0..3 {
                    max_lin_lsb = max_lin_lsb.max(linear_crop[gi + c].abs_diff(srgb_u8(lin_to_srgb(lin_ref[ri + c]))));
                }
                assert_eq!(linear_crop[gi + 3], srgb_u8(lin_ref[ri + 3]));
            }
        }
        assert!(max_lin_lsb <= 1, "LinearSrgb sequence LSB diff exceeded 1: {max_lin_lsb}");

        assert!(engine
            .composite_retouch_sequence_rgba8(
                [bw, bh],
                &base_rgba8[..12],
                &[],
                RetouchColorSpace::CanonicalSrgb,
                None,
                crop,
            )
            .is_err());
        assert!(engine
            .composite_retouch_sequence_rgba8(
                [bw, bh],
                &base_rgba8,
                &[],
                RetouchColorSpace::CanonicalSrgb,
                None,
                [bw - 4, 0, 8, 8],
            )
            .is_err());
    }

    #[test]
    fn gpu_rgba8_codec_roundtrips_f16_and_f32_both_color_spaces() {
        let ctx = GpuContext::new().unwrap();
        let (w, h) = (32u32, 24u32);
        let src_bytes: Vec<u8> = (0..(w * h) as usize)
            .flat_map(|i| {
                [
                    ((i * 7) % 256) as u8,
                    ((i * 13 + 31) % 256) as u8,
                    ((i * 29 + 97) % 256) as u8,
                    ((i * 19 + 5) % 256) as u8,
                ]
            })
            .collect();

        for work_fmt in [wgpu::TextureFormat::Rgba16Float, wgpu::TextureFormat::Rgba32Float] {
            let pass = RetouchRgba8Pass::with_format_cached(&ctx.device, work_fmt, None).unwrap();
            assert_eq!(pass.work_format(), work_fmt);
            for cs in [RetouchColorSpace::CanonicalSrgb, RetouchColorSpace::LinearSrgb] {
                let u8_in = ctx.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("u8_in"),
                    size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                ctx.queue.write_texture(
                    u8_in.as_image_copy(),
                    &src_bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(w * 4),
                        rows_per_image: Some(h),
                    },
                    u8_in.size(),
                );
                let work = create_rw_tex(&ctx.device, w, h, work_fmt);
                let crop = [5u32, 4, 17, 13];
                let u8_out = ctx.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("u8_out"),
                    size: wgpu::Extent3d { width: crop[2], height: crop[3], depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                });

                let mut enc = ctx.device.create_command_encoder(&Default::default());
                pass.encode_u8_to_work(&ctx.device, &mut enc, &u8_in, &work, cs).unwrap();
                pass.encode_work_to_u8(&ctx.device, &mut enc, &work, &u8_out, [crop[0], crop[1]], cs).unwrap();

                let mut staging = crate::staging_ring::StagingRing::default();
                let readback = staging.read_rgba(&ctx.device, &ctx.queue, enc, &u8_out, crop[2], crop[3]).unwrap();
                for y in 0..crop[3] as usize {
                    for x in 0..crop[2] as usize {
                        let gi = (y * crop[2] as usize + x) * 4;
                        let si = ((crop[1] as usize + y) * w as usize + (crop[0] as usize + x)) * 4;
                        for c in 0..4 {
                            assert_eq!(readback[gi + c], src_bytes[si + c], "fmt={work_fmt:?} cs={cs:?} ({x},{y}) ch={c}");
                        }
                    }
                }
            }
        }
    }

    fn cpu_apply_keep_texture(
        post_rgba: &mut [f32],
        pre_rgba: Option<&[f32]>,
        face_mask: Option<&[f32]>,
        w: usize,
        h: usize,
        ng_degree: f32,
        keep_texture: f32,
    ) {
        let Some((gain, is_soften)) = keep_texture_gain_and_soften(ng_degree, keep_texture) else {
            return;
        };
        if w < 3 || h < 3 {
            return;
        }
        let n = w * h;
        let src_buf: Vec<f32> = if !is_soften {
            pre_rgba.unwrap_or(post_rgba).to_vec()
        } else {
            post_rgba.to_vec()
        };
        let mut tmp = vec![0.0f32; n * 4];
        let mut low = vec![0.0f32; n * 4];
        let r = 2usize;
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let x0 = x.saturating_sub(r);
                let x1 = (x + r).min(w - 1);
                let inv_cnt = 1.0 / (x1 - x0 + 1) as f32;
                let (mut sr, mut sg, mut sb) = (0.0f32, 0.0f32, 0.0f32);
                for nx in x0..=x1 {
                    let p = (row + nx) * 4;
                    sr += src_buf[p];
                    sg += src_buf[p + 1];
                    sb += src_buf[p + 2];
                }
                let d = (row + x) * 4;
                tmp[d] = sr * inv_cnt;
                tmp[d + 1] = sg * inv_cnt;
                tmp[d + 2] = sb * inv_cnt;
            }
        }
        for y in 0..h {
            let y0 = y.saturating_sub(r);
            let y1 = (y + r).min(h - 1);
            let inv_cnt = 1.0 / (y1 - y0 + 1) as f32;
            for x in 0..w {
                let (mut sr, mut sg, mut sb) = (0.0f32, 0.0f32, 0.0f32);
                for ny in y0..=y1 {
                    let p = (ny * w + x) * 4;
                    sr += tmp[p];
                    sg += tmp[p + 1];
                    sb += tmp[p + 2];
                }
                let d = (y * w + x) * 4;
                low[d] = sr * inv_cnt;
                low[d + 1] = sg * inv_cnt;
                low[d + 2] = sb * inv_cnt;
            }
        }
        for i in 0..n {
            let m = face_mask.map_or(1.0, |ms| ms[i]);
            if m <= 1e-4 {
                continue;
            }
            let w_px = (gain * m).clamp(0.0, 0.85);
            let p = i * 4;
            if !is_soften {
                for c in 0..3 {
                    let hf = (src_buf[p + c] - low[p + c]).clamp(-0.12, 0.12);
                    post_rgba[p + c] = (post_rgba[p + c] + hf * w_px).clamp(0.0, 1.0);
                }
            } else {
                for c in 0..3 {
                    post_rgba[p + c] =
                        (post_rgba[p + c] + (low[p + c] - post_rgba[p + c]) * w_px).clamp(0.0, 1.0);
                }
            }
        }
    }

    #[test]
    fn gpu_retouch_sxb_qsf_hair_strand_and_tiled_parity() {
        let ctx = GpuContext::new().unwrap();
        let (w, h) = (96u32, 80u32);
        let (pw, ph) = (40u32, 40u32);
        let n_canvas = (w * h) as usize;
        let n_patch = (pw * ph) as usize;

        let base_rgba: Vec<f32> = (0..n_canvas)
            .flat_map(|i| {
                let x = (i % w as usize) as f32 / w as f32;
                let y = (i / w as usize) as f32 / h as f32;
                [0.28 + 0.42 * x, 0.24 + 0.36 * y, 0.22 + 0.30 * (1.0 - y), 0.92]
            })
            .collect();

        // 1) TiledFullFrame (LerpEndpoint): Blemish -> NeutralGray (zero mask outside ellipse -> exact identity)
        let mut full_blemish = vec![0.0f32; n_canvas * 3];
        let mut full_ng = vec![0.0f32; n_canvas * 3];
        let mut all_skin = vec![0.0f32; n_canvas];
        let mut face_skin = vec![0.0f32; n_canvas];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let i = y * w as usize + x;
                let fx = (x as f32 - 48.0) / 30.0;
                let fy = (y as f32 - 40.0) / 26.0;
                let d2 = fx * fx + fy * fy;
                all_skin[i] = if d2 < 1.0 { (1.0 - d2).clamp(0.0, 1.0) } else { 0.0 };
                face_skin[i] = if d2 < 0.7 { (0.85 - d2).clamp(0.0, 1.0) } else { 0.0 };
                full_blemish[i * 3] = (base_rgba[i * 4] + 0.10).clamp(0.0, 1.0);
                full_blemish[i * 3 + 1] = (base_rgba[i * 4 + 1] + 0.06).clamp(0.0, 1.0);
                full_blemish[i * 3 + 2] = (base_rgba[i * 4 + 2] - 0.04).clamp(0.0, 1.0);
                full_ng[i * 3] = (base_rgba[i * 4] + 0.05).clamp(0.0, 1.0);
                full_ng[i * 3 + 1] = (base_rgba[i * 4 + 1] + 0.09).clamp(0.0, 1.0);
                full_ng[i * 3 + 2] = (base_rgba[i * 4 + 2] + 0.03).clamp(0.0, 1.0);
            }
        }

        // 2) Sxb variants: body_mask + wocan_mask, sxb_master=0 + sxb_cd>0, and mask_tex fallback with mask_alpha_div_080=false
        let mut sxb_delta = vec![0.0f32; n_patch * 3];
        let mut sxb_body = vec![0.0f32; n_patch];
        let mut sxb_wocan = vec![0.0f32; n_patch];
        // 3) Qsf (unmasked sparse) & HairStrand (hard-gated binary mask, mask_alpha_div_080=false)
        let mut qsf_delta = vec![0.0f32; n_patch * 3];
        let mut hair_delta = vec![0.0f32; n_patch * 3];
        let mut hair_mask = vec![0.0f32; n_patch];
        for y in 0..ph as usize {
            for x in 0..pw as usize {
                let i = y * pw as usize + x;
                let fx = x as f32 / pw as f32 - 0.5;
                let fy = y as f32 / ph as f32 - 0.5;
                let inside = (fx * fx + fy * fy).sqrt() < 0.42;
                sxb_body[i] = if inside && y > 4 { (0.9 - fx.abs()).clamp(0.0, 1.0) } else { 0.0 };
                sxb_wocan[i] = if inside && y > 8 { 0.75 } else { 0.0 };
                sxb_delta[i * 3] = 0.08 * (0.5 - fy);
                sxb_delta[i * 3 + 1] = 0.06;
                sxb_delta[i * 3 + 2] = 0.03 * fx;

                qsf_delta[i * 3] = if inside { -0.07 } else { 0.0 };
                qsf_delta[i * 3 + 1] = if inside { -0.05 } else { 0.0 };
                qsf_delta[i * 3 + 2] = if inside { 0.09 * fx } else { 0.0 };

                hair_mask[i] = if x >= 6 && x < 34 && y >= 6 && y < 34 { 1.0 } else { 0.0 };
                hair_delta[i * 3] = 0.11 * (0.5 + fx);
                hair_delta[i * 3 + 1] = -0.04;
                hair_delta[i * 3 + 2] = 0.06;
            }
        }

        let atlases = [
            RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
                extent: [w, h], delta_f32: &full_blemish, mask_f32: Some(&all_skin), mask_u8: None,
                body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
            }).unwrap(),
            RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
                extent: [w, h], delta_f32: &full_ng, mask_f32: Some(&face_skin), mask_u8: None,
                body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
            }).unwrap(),
            // Sxb with body_mask + wocan_mask
            RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
                extent: [pw, ph], delta_f32: &sxb_delta, mask_f32: None, mask_u8: None,
                body_mask_f32: Some(&sxb_body), wocan_mask_f32: Some(&sxb_wocan), multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
            }).unwrap(),
            // Sxb with mask_tex fallback (body_mask=None) and sxb_master=0, sxb_cd=0.7, sxb_yy=0.6
            RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
                extent: [pw, ph], delta_f32: &sxb_delta, mask_f32: Some(&sxb_body), mask_u8: None,
                body_mask_f32: None, wocan_mask_f32: Some(&sxb_wocan), multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
            }).unwrap(),
            // Qsf sparse unmasked
            RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
                extent: [pw, ph], delta_f32: &qsf_delta, mask_f32: None, mask_u8: None,
                body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
            }).unwrap(),
            // HairStrand binary-gated mask with mask_alpha_div_080=false
            RetouchDeltaAtlas::from_slices(&ctx.device, &ctx.queue, &RetouchAtlasHostSlices {
                extent: [pw, ph], delta_f32: &hair_delta, mask_f32: Some(&hair_mask), mask_u8: None,
                body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
            }).unwrap(),
        ];

        let descs = [
            RetouchPatchDesc {
                roi_rect: [0, 0, w as i32, h as i32], patch_extent: [w, h], mode: RetouchBlendMode::LerpEndpoint,
                degree: 0.72, wocan_keep: 0.0, sub_params: [0.0; 4], do_feather: false, mask_alpha_div_080: false,
            },
            RetouchPatchDesc {
                roi_rect: [0, 0, w as i32, h as i32], patch_extent: [w, h], mode: RetouchBlendMode::LerpEndpoint,
                degree: 0.85, wocan_keep: 0.0, sub_params: [0.0; 4], do_feather: false, mask_alpha_div_080: false,
            },
            RetouchPatchDesc {
                roi_rect: [12, 16, 68, 66], patch_extent: [pw, ph], mode: RetouchBlendMode::Sxb,
                degree: 1.0, wocan_keep: 0.0, sub_params: [0.85, 0.50, 0.70, 0.0], do_feather: false, mask_alpha_div_080: false,
            },
            RetouchPatchDesc {
                roi_rect: [28, 20, 84, 72], patch_extent: [pw, ph], mode: RetouchBlendMode::Sxb,
                degree: 0.70, wocan_keep: 0.0, sub_params: [0.0, 0.70, 0.60, 0.0], do_feather: false, mask_alpha_div_080: false,
            },
            RetouchPatchDesc {
                roi_rect: [8, 8, 56, 56], patch_extent: [pw, ph], mode: RetouchBlendMode::Standard,
                degree: 0.80, wocan_keep: 0.0, sub_params: [0.0; 4], do_feather: false, mask_alpha_div_080: false,
            },
            RetouchPatchDesc {
                roi_rect: [44, 10, 92, 62], patch_extent: [pw, ph], mode: RetouchBlendMode::Standard,
                degree: 0.65, wocan_keep: 0.0, sub_params: [0.0; 4], do_feather: false, mask_alpha_div_080: false,
            },
        ];

        let mut cpu_ref = base_rgba.clone();
        let cpu_patches = [
            CpuPatch { desc: descs[0], delta: &full_blemish, mask: Some(&all_skin), body_mask: None, wocan_mask: None, multihead: None, high_freq: None },
            CpuPatch { desc: descs[1], delta: &full_ng, mask: Some(&face_skin), body_mask: None, wocan_mask: None, multihead: None, high_freq: None },
            CpuPatch { desc: descs[2], delta: &sxb_delta, mask: None, body_mask: Some(&sxb_body), wocan_mask: Some(&sxb_wocan), multihead: None, high_freq: None },
            CpuPatch { desc: descs[3], delta: &sxb_delta, mask: Some(&sxb_body), body_mask: None, wocan_mask: Some(&sxb_wocan), multihead: None, high_freq: None },
            CpuPatch { desc: descs[4], delta: &qsf_delta, mask: None, body_mask: None, wocan_mask: None, multihead: None, high_freq: None },
            CpuPatch { desc: descs[5], delta: &hair_delta, mask: Some(&hair_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None },
        ];
        for cp in &cpu_patches {
            cpu_apply_patch(w as usize, h as usize, &mut cpu_ref, cp);
        }

        let ops: Vec<_> = descs.iter().zip(&atlases).map(|(&desc, atlas)| RetouchCompositeOp { desc, atlas }).collect();

        // F32 parity check (<= 1e-4)
        let pass_f32 = RetouchCompositePass::with_format_cached(&ctx.device, wgpu::TextureFormat::Rgba32Float, None).unwrap();
        let ping_f32 = create_rw_tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
        let pong_f32 = create_rw_tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
        upload_rgba_f32_tex(&ctx, &ping_f32, &base_rgba);
        let mut enc_f32 = ctx.device.create_command_encoder(&Default::default());
        let in_ping = pass_f32.encode_sequence(&ctx.device, &mut enc_f32, &ping_f32, &pong_f32, &ops, RetouchColorSpace::CanonicalSrgb).unwrap();
        let gpu_f32 = read_rgba_tex(&ctx, enc_f32, if in_ping { &ping_f32 } else { &pong_f32 });
        let max_abs = gpu_f32.iter().zip(&cpu_ref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_abs <= 1e-4, "Sxb/Qsf/HairStrand/Tiled F32 parity exceeded 1e-4: max_abs={max_abs}");

        // Exact zero-mask corner identity check (pixel (0, 0) is outside every mask/ROI)
        assert_eq!(&gpu_f32[0..4], &base_rgba[0..4], "zero-mask corner pixel mutated");

        // F16 parity check (<= 1 LSB)
        let pass_f16 = RetouchCompositePass::new(&ctx.device).unwrap();
        let ping_f16 = create_rw_tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba16Float);
        let pong_f16 = create_rw_tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba16Float);
        upload_rgba_f32_tex(&ctx, &ping_f16, &base_rgba);
        let mut enc_f16 = ctx.device.create_command_encoder(&Default::default());
        let in_ping_16 = pass_f16.encode_sequence(&ctx.device, &mut enc_f16, &ping_f16, &pong_f16, &ops, RetouchColorSpace::CanonicalSrgb).unwrap();
        let gpu_f16 = read_rgba_tex(&ctx, enc_f16, if in_ping_16 { &ping_f16 } else { &pong_f16 });
        let max_lsb = gpu_f16.iter().zip(&cpu_ref).map(|(a, b)| srgb_u8(*a).abs_diff(srgb_u8(*b))).max().unwrap();
        assert!(max_lsb <= 1, "Sxb/Qsf/HairStrand/Tiled F16 LSB parity failed: max_lsb={max_lsb}");
    }

    #[test]
    fn gpu_keep_texture_matches_cpu_reference_f32_and_f16() {
        let engine = WgpuRenderEngine::new().unwrap();
        let (w, h) = (64u32, 48u32);
        let n = (w * h) as usize;

        // Deterministic micro-textured portrait canvas (borders included to verify 5x5 edge normalization)
        let mut base_rgba8 = vec![0u8; n * 4];
        let mut base_f32 = vec![0.0f32; n * 4];
        let mut blemish_ep = vec![0.0f32; n * 3];
        let mut ng_ep = vec![0.0f32; n * 3];
        let mut skin_unify_ep = vec![0.0f32; n * 3];
        let mut face_mask = vec![0.0f32; n];
        let mut all_skin = vec![0.0f32; n];

        for y in 0..h as usize {
            for x in 0..w as usize {
                let i = y * w as usize + x;
                // High-frequency pore checkerboard + smooth skin gradient
                let pore = if ((x + y) % 2) == 0 { 0.045 } else { -0.045 };
                let r = (0.52 + 0.14 * (x as f32 / w as f32) + pore).clamp(0.0, 1.0);
                let g = (0.42 + 0.10 * (y as f32 / h as f32) + pore * 0.8).clamp(0.0, 1.0);
                let b = (0.36 + 0.08 * (1.0 - x as f32 / w as f32) + pore * 0.6).clamp(0.0, 1.0);
                base_rgba8[i * 4] = srgb_u8(r);
                base_rgba8[i * 4 + 1] = srgb_u8(g);
                base_rgba8[i * 4 + 2] = srgb_u8(b);
                base_rgba8[i * 4 + 3] = 240;

                for c in 0..3 {
                    base_f32[i * 4 + c] = f32::from(base_rgba8[i * 4 + c]) / 255.0;
                }
                base_f32[i * 4 + 3] = f32::from(base_rgba8[i * 4 + 3]) / 255.0;

                // Blemish alters skin slightly; NeutralGray smooths pores strongly; FaceSkinUnify shifts tone
                blemish_ep[i * 3] = (base_f32[i * 4] - 0.02).clamp(0.0, 1.0);
                blemish_ep[i * 3 + 1] = (base_f32[i * 4 + 1] + 0.015).clamp(0.0, 1.0);
                blemish_ep[i * 3 + 2] = (base_f32[i * 4 + 2] + 0.01).clamp(0.0, 1.0);

                ng_ep[i * 3] = 0.56;
                ng_ep[i * 3 + 1] = 0.45;
                ng_ep[i * 3 + 2] = 0.39;

                skin_unify_ep[i * 3] = (ng_ep[i * 3] + 0.04).clamp(0.0, 1.0);
                skin_unify_ep[i * 3 + 1] = (ng_ep[i * 3 + 1] + 0.02).clamp(0.0, 1.0);
                skin_unify_ep[i * 3 + 2] = (ng_ep[i * 3 + 2] - 0.03).clamp(0.0, 1.0);

                // Include borders (x=0, y=0) inside mask as well as a zero-mask quadrant (x >= 48 && y >= 32)
                if x >= 48 && y >= 32 {
                    face_mask[i] = 0.0;
                    all_skin[i] = 0.0;
                } else if x < 16 {
                    face_mask[i] = 0.45;
                    all_skin[i] = 0.65;
                } else {
                    face_mask[i] = 1.0;
                    all_skin[i] = 1.0;
                }
            }
        }

        let blemish_desc = RetouchPatchDesc {
            roi_rect: [0, 0, w as i32, h as i32], patch_extent: [w, h], mode: RetouchBlendMode::LerpEndpoint,
            degree: 0.70, wocan_keep: 0.0, sub_params: [0.0; 4], do_feather: false, mask_alpha_div_080: false,
        };
        let ng_desc = RetouchPatchDesc {
            roi_rect: [0, 0, w as i32, h as i32], patch_extent: [w, h], mode: RetouchBlendMode::LerpEndpoint,
            degree: 0.85, wocan_keep: 0.0, sub_params: [0.0; 4], do_feather: false, mask_alpha_div_080: false,
        };
        let unify_desc = RetouchPatchDesc {
            roi_rect: [0, 0, w as i32, h as i32], patch_extent: [w, h], mode: RetouchBlendMode::LerpEndpoint,
            degree: 0.50, wocan_keep: 0.0, sub_params: [0.0; 4], do_feather: false, mask_alpha_div_080: false,
        };

        let ctx = &engine.context;
        let blemish_atlas = engine.create_retouch_delta_atlas(&RetouchAtlasHostSlices {
            extent: [w, h], delta_f32: &blemish_ep, mask_f32: Some(&all_skin), mask_u8: None,
            body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
        }).unwrap();
        let ng_atlas = engine.create_retouch_delta_atlas(&RetouchAtlasHostSlices {
            extent: [w, h], delta_f32: &ng_ep, mask_f32: Some(&face_mask), mask_u8: None,
            body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
        }).unwrap();
        let unify_atlas = engine.create_retouch_delta_atlas(&RetouchAtlasHostSlices {
            extent: [w, h], delta_f32: &skin_unify_ep, mask_f32: Some(&face_mask), mask_u8: None,
            body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
        }).unwrap();

        let ops_f32 = [
            RetouchCompositeOp { desc: blemish_desc, atlas: &blemish_atlas },
            RetouchCompositeOp { desc: ng_desc, atlas: &ng_atlas },
            RetouchCompositeOp { desc: unify_desc, atlas: &unify_atlas },
        ];
        let ops_ng_first = [
            RetouchCompositeOp { desc: ng_desc, atlas: &ng_atlas },
            RetouchCompositeOp { desc: unify_desc, atlas: &unify_atlas },
        ];

        // 1) Direct RetouchKeepTexturePass parity: Rgba32Float <= 1e-4 and Rgba16Float <= 1e-3
        for &(kt_val, ng_deg) in &[(0.0f32, 0.85f32), (0.5, 0.85), (1.0, 0.85), (1.0, 0.0)] {
            let mut cpu_direct = ng_ep
                .chunks_exact(3)
                .enumerate()
                .flat_map(|(i, px)| [px[0], px[1], px[2], base_f32[i * 4 + 3]])
                .collect::<Vec<f32>>();
            let pre_direct = base_f32.clone();
            cpu_apply_keep_texture(
                &mut cpu_direct,
                Some(&pre_direct),
                Some(&face_mask),
                w as usize,
                h as usize,
                ng_deg,
                kt_val,
            );
            let mask_tex = upload_scalar_mask(
                &ctx.device,
                &ctx.queue,
                "KeepTextureTest::mask",
                [w, h],
                Some(&face_mask),
                None,
            )
            .unwrap();
            for (fmt, tol) in [
                (wgpu::TextureFormat::Rgba32Float, 1e-4f32),
                (wgpu::TextureFormat::Rgba16Float, 1e-3f32),
            ] {
                let pass = RetouchKeepTexturePass::with_format_cached(&ctx.device, fmt, None).unwrap();
                let post_t = create_rw_tex(&ctx.device, w, h, fmt);
                let pre_t = create_rw_tex(&ctx.device, w, h, fmt);
                let out_t = create_rw_tex(&ctx.device, w, h, fmt);
                let post_init: Vec<f32> = ng_ep
                    .chunks_exact(3)
                    .enumerate()
                    .flat_map(|(i, px)| [px[0], px[1], px[2], base_f32[i * 4 + 3]])
                    .collect();
                upload_rgba_f32_tex(ctx, &post_t, &post_init);
                upload_rgba_f32_tex(ctx, &pre_t, &pre_direct);
                let mut enc = ctx.device.create_command_encoder(&Default::default());
                pass.encode(
                    &ctx.device,
                    &mut enc,
                    &RetouchKeepTextureInputs {
                        post_ng: &post_t,
                        pre_ng: Some(&pre_t),
                        face_mask: Some(&mask_tex),
                        mask_roi_rect: None,
                        ng_degree: ng_deg,
                        keep_texture: kt_val,
                        color_space: RetouchColorSpace::CanonicalSrgb,
                    },
                    &out_t,
                )
                .unwrap();
                let gpu_out = read_rgba_tex(ctx, enc, &out_t);
                let max_abs = gpu_out
                    .iter()
                    .zip(&cpu_direct)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_abs <= tol,
                    "Direct RetouchKeepTexturePass parity failed (fmt={fmt:?}, kt={kt_val}, ng_deg={ng_deg}): max_abs={max_abs} > {tol}"
                );
            }
        }

        // 2) Multi-stage sequence: kt = 0.0 (soften), kt = 0.5 (neutral), kt = 1.0 (restore)
        // on Rgba32Float (<= 1e-4) and Rgba16Float (<= 1 LSB sRGB)
        for &kt_val in &[0.0f32, 0.5, 1.0] {
            for &(after_idx, use_ng_first) in &[(1usize, false), (0usize, true)] {
                let seq_ops = if use_ng_first { &ops_ng_first[..] } else { &ops_f32[..] };
                let mut cpu_ref = base_f32.clone();
                if use_ng_first {
                    let pre_ng = cpu_ref.clone();
                    cpu_apply_patch(w as usize, h as usize, &mut cpu_ref, &CpuPatch {
                        desc: ng_desc, delta: &ng_ep, mask: Some(&face_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
                    });
                    cpu_apply_keep_texture(&mut cpu_ref, Some(&pre_ng), Some(&face_mask), w as usize, h as usize, ng_desc.degree, kt_val);
                    cpu_apply_patch(w as usize, h as usize, &mut cpu_ref, &CpuPatch {
                        desc: unify_desc, delta: &skin_unify_ep, mask: Some(&face_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
                    });
                } else {
                    cpu_apply_patch(w as usize, h as usize, &mut cpu_ref, &CpuPatch {
                        desc: blemish_desc, delta: &blemish_ep, mask: Some(&all_skin), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
                    });
                    let pre_ng = cpu_ref.clone();
                    cpu_apply_patch(w as usize, h as usize, &mut cpu_ref, &CpuPatch {
                        desc: ng_desc, delta: &ng_ep, mask: Some(&face_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
                    });
                    cpu_apply_keep_texture(&mut cpu_ref, Some(&pre_ng), Some(&face_mask), w as usize, h as usize, ng_desc.degree, kt_val);
                    cpu_apply_patch(w as usize, h as usize, &mut cpu_ref, &CpuPatch {
                        desc: unify_desc, delta: &skin_unify_ep, mask: Some(&face_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
                    });
                }

                let kt_stage = RetouchKeepTextureStage {
                    after_op_index: after_idx,
                    ng_degree: ng_desc.degree,
                    keep_texture: kt_val,
                    face_mask: None,
                };
                let gpu_f32 = engine.composite_retouch_patches_f32_with_keep_texture(
                    w, h, &base_f32, RetouchColorSpace::CanonicalSrgb, seq_ops, Some(&kt_stage), true,
                ).unwrap();
                let max_abs_f32 = gpu_f32.iter().zip(&cpu_ref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(
                    max_abs_f32 <= 1e-4,
                    "KeepTexture F32 parity failed (kt={kt_val}, ng_first={use_ng_first}): max_abs={max_abs_f32}"
                );
                // Zero-mask quadrant check
                let z_idx = (36 * w as usize + 52) * 4;
                assert_eq!(&gpu_f32[z_idx..z_idx + 4], &base_f32[z_idx..z_idx + 4]);

                let gpu_f16 = engine.composite_retouch_patches_f32_with_keep_texture(
                    w, h, &base_f32, RetouchColorSpace::CanonicalSrgb, seq_ops, Some(&kt_stage), false,
                ).unwrap();
                let max_lsb_f16 = gpu_f16
                    .iter()
                    .zip(&cpu_ref)
                    .map(|(a, b)| srgb_u8(*a).abs_diff(srgb_u8(*b)))
                    .max()
                    .unwrap();
                assert!(
                    max_lsb_f16 <= 1,
                    "KeepTexture F16 sRGB LSB parity failed (kt={kt_val}, ng_first={use_ng_first}): max_lsb={max_lsb_f16}"
                );
            }
        }

        // 3) Full RGBA8 sequence (`composite_retouch_sequence_rgba8_with_keep_texture`) in Crop & L3 modes
        let mut cpu_l2 = base_f32.clone();
        cpu_apply_patch(w as usize, h as usize, &mut cpu_l2, &CpuPatch {
            desc: blemish_desc, delta: &blemish_ep, mask: Some(&all_skin), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
        });
        let pre_ng = cpu_l2.clone();
        cpu_apply_patch(w as usize, h as usize, &mut cpu_l2, &CpuPatch {
            desc: ng_desc, delta: &ng_ep, mask: Some(&face_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
        });
        cpu_apply_keep_texture(&mut cpu_l2, Some(&pre_ng), Some(&face_mask), w as usize, h as usize, ng_desc.degree, 1.0);
        cpu_apply_patch(w as usize, h as usize, &mut cpu_l2, &CpuPatch {
            desc: unify_desc, delta: &skin_unify_ep, mask: Some(&face_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
        });

        let gpu_ops = [
            GpuRetouchOp {
                atlas_key: 7001,
                desc: blemish_desc,
                host_slices: Some(RetouchAtlasHostSlices {
                    extent: [w, h], delta_f32: &blemish_ep, mask_f32: Some(&all_skin), mask_u8: None,
                    body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
                }),
            },
            GpuRetouchOp {
                atlas_key: 7002,
                desc: ng_desc,
                host_slices: Some(RetouchAtlasHostSlices {
                    extent: [w, h], delta_f32: &ng_ep, mask_f32: Some(&face_mask), mask_u8: None,
                    body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
                }),
            },
            GpuRetouchOp {
                atlas_key: 7003,
                desc: unify_desc,
                host_slices: Some(RetouchAtlasHostSlices {
                    extent: [w, h], delta_f32: &skin_unify_ep, mask_f32: Some(&face_mask), mask_u8: None,
                    body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None, high_freq_f32: None, use_f32_delta: true,
                }),
            },
        ];

        let gpu_crop = engine.composite_retouch_sequence_rgba8_with_keep_texture(
            [w, h],
            &base_rgba8,
            &gpu_ops,
            RetouchColorSpace::CanonicalSrgb,
            None,
            [0, 0, w, h],
            Some(&GpuRetouchKeepTexture {
                after_op_index: 1,
                ng_degree: ng_desc.degree,
                keep_texture: 1.0,
                face_mask_f32: None,
            }),
        ).unwrap();
        let max_crop_lsb = gpu_crop
            .chunks_exact(4)
            .zip(cpu_l2.chunks_exact(4))
            .map(|(g, c)| g[0].abs_diff(srgb_u8(c[0])).max(g[1].abs_diff(srgb_u8(c[1]))).max(g[2].abs_diff(srgb_u8(c[2]))))
            .max()
            .unwrap();
        assert!(max_crop_lsb <= 1, "sequence_rgba8_with_keep_texture Crop LSB diff exceeded 1: {max_crop_lsb}");

        // L3 mode with cached atlases (host_slices: None) + explicit kt=0.0 soften
        let mut l3_rgba8 = base_rgba8.clone();
        for px in l3_rgba8.chunks_exact_mut(4) {
            px[0] = px[0].saturating_add(12);
            px[1] = px[1].saturating_add(4);
            px[2] = px[2].saturating_sub(8);
        }
        let mut cpu_l2_soft = base_f32.clone();
        cpu_apply_patch(w as usize, h as usize, &mut cpu_l2_soft, &CpuPatch {
            desc: blemish_desc, delta: &blemish_ep, mask: Some(&all_skin), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
        });
        cpu_apply_patch(w as usize, h as usize, &mut cpu_l2_soft, &CpuPatch {
            desc: ng_desc, delta: &ng_ep, mask: Some(&face_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
        });
        cpu_apply_keep_texture(&mut cpu_l2_soft, None, Some(&face_mask), w as usize, h as usize, ng_desc.degree, 0.0);
        cpu_apply_patch(w as usize, h as usize, &mut cpu_l2_soft, &CpuPatch {
            desc: unify_desc, delta: &skin_unify_ep, mask: Some(&face_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
        });
        let cpu_l3_ref = cpu_transfer_l3_rgba8_ref(&base_rgba8, w as usize, &cpu_l2_soft, &l3_rgba8, w as usize, h as usize, 0, 0, true);
        let ops_cached: Vec<GpuRetouchOp<'_>> = gpu_ops
            .iter()
            .map(|o| GpuRetouchOp { atlas_key: o.atlas_key, desc: o.desc, host_slices: None })
            .collect();
        let gpu_l3 = engine.composite_retouch_sequence_rgba8_with_keep_texture(
            [w, h],
            &base_rgba8,
            &ops_cached,
            RetouchColorSpace::CanonicalSrgb,
            Some((&l3_rgba8, [w, h], [0, 0], true)),
            [0, 0, w, h],
            Some(&GpuRetouchKeepTexture {
                after_op_index: 1,
                ng_degree: ng_desc.degree,
                keep_texture: 0.0,
                face_mask_f32: Some(&face_mask),
            }),
        ).unwrap();
        let max_l3_lsb = gpu_l3
            .chunks_exact(4)
            .zip(cpu_l3_ref.chunks_exact(4))
            .map(|(g, c)| g[0].abs_diff(c[0]).max(g[1].abs_diff(c[1])).max(g[2].abs_diff(c[2])))
            .max()
            .unwrap();
        assert!(max_l3_lsb <= 1, "sequence_rgba8_with_keep_texture L3 soften LSB diff exceeded 1: {max_l3_lsb}");

        // 4) LinearSrgb KeepTexture pass parity check & CorePipeline keep_texture integration check
        let lin_base: Vec<f32> = base_f32.chunks_exact(4).flat_map(|px| [srgb_to_lin(px[0]), srgb_to_lin(px[1]), srgb_to_lin(px[2]), px[3]]).collect();
        let gpu_lin = engine.composite_retouch_patches_f32_with_keep_texture(
            w, h, &lin_base, RetouchColorSpace::LinearSrgb, &ops_ng_first,
            Some(&RetouchKeepTextureStage { after_op_index: 0, ng_degree: ng_desc.degree, keep_texture: 1.0, face_mask: None }),
            true,
        ).unwrap();
        let mut cpu_lin_ref = base_f32.clone();
        let pre_ng_lin = cpu_lin_ref.clone();
        cpu_apply_patch(w as usize, h as usize, &mut cpu_lin_ref, &CpuPatch {
            desc: ng_desc, delta: &ng_ep, mask: Some(&face_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
        });
        cpu_apply_keep_texture(&mut cpu_lin_ref, Some(&pre_ng_lin), Some(&face_mask), w as usize, h as usize, ng_desc.degree, 1.0);
        cpu_apply_patch(w as usize, h as usize, &mut cpu_lin_ref, &CpuPatch {
            desc: unify_desc, delta: &skin_unify_ep, mask: Some(&face_mask), body_mask: None, wocan_mask: None, multihead: None, high_freq: None,
        });
        let max_lin_abs = gpu_lin.chunks_exact(4).zip(cpu_lin_ref.chunks_exact(4))
            .map(|(g, c)| (lin_to_srgb(g[0]) - c[0]).abs().max((lin_to_srgb(g[1]) - c[1]).abs()).max((lin_to_srgb(g[2]) - c[2]).abs()))
            .fold(0.0f32, f32::max);
        assert!(max_lin_abs <= 1e-4, "LinearSrgb KeepTexture parity exceeded 1e-4: {max_lin_abs}");

        {
            use crate::uniforms::{
                color::ColorParams, denoise::DenoiseParams, geometry::GeometryParams, tone::ToneParams,
            };
            let f16_src: Vec<u8> = base_f32
                .chunks_exact(4)
                .flat_map(|px| [srgb_to_lin(px[0]), srgb_to_lin(px[1]), srgb_to_lin(px[2]), px[3]])
                .flat_map(|v| f16::from_f32(v).to_le_bytes())
                .collect();
            engine.load_source(w, h, &f16_src, SourceEncoding::LinearSrgb).unwrap();
            let params = RenderParams {
                geometry: GeometryParams { full_size: [w, h], canvas_size: [w, h], ..Default::default() },
                denoise: DenoiseParams {
                    luminance_amount: 0., chroma_amount: 0., luminance_detail: 50.,
                    luminance_contrast: 0., color_detail: 50., color_smoothness: 50.,
                    dehaze: 0., tone_high_ev: 0., input_origin: [0; 2], padding: [0; 2],
                },
                tone: ToneParams::default(),
                color: ColorParams::default(),
            };
            let retouch = RetouchPipelineStage {
                ops: &ops_f32,
                color_space: RetouchColorSpace::LinearSrgb,
                l3_transfer: None,
                revision_fingerprint: 99,
            };
            let neutral_frame = engine.render_adjusted_roi_rgba_with_retouch_and_keep_texture(
                &params, &ColorSidecars::default(), &[], &Default::default(), &PortraitParams::default(), None,
                Some(&retouch),
                Some(&RetouchKeepTextureStage { after_op_index: 1, ng_degree: ng_desc.degree, keep_texture: 0.5, face_mask: None }),
            ).unwrap();
            let restored_frame = engine.render_adjusted_roi_rgba_with_retouch_and_keep_texture(
                &params, &ColorSidecars::default(), &[], &Default::default(), &PortraitParams::default(), None,
                Some(&retouch),
                Some(&RetouchKeepTextureStage { after_op_index: 1, ng_degree: ng_desc.degree, keep_texture: 1.0, face_mask: None }),
            ).unwrap();
            // Inside textured face_skin region (24,24), keep_texture=1.0 differs from neutral 0.5;
            // inside zero-mask region (56,40), pixels remain identical!
            let in_idx = (24 * w as usize + 24) * 4;
            let z_idx = (40 * w as usize + 56) * 4;
            assert_eq!(&neutral_frame.rgba[z_idx..z_idx + 4], &restored_frame.rgba[z_idx..z_idx + 4]);
            let pore_delta = neutral_frame.rgba[in_idx].abs_diff(restored_frame.rgba[in_idx]);
            assert!(pore_delta >= 3, "CorePipeline keep_texture=1.0 should restore pore contrast inside face_mask, delta={pore_delta}");
        }

        let _ = ctx;
    }
}
