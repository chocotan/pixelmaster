use crate::passes::compute;
use super::atlas::create_sampled_2d;
use super::{
    format_shader, RetouchAtlasHostSlices, RetouchColorSpace, RetouchDeltaAtlas,
    RetouchKeepTextureInputs, RetouchKeepTexturePass, RetouchKeepTextureStage,
};
use anyhow::{ensure, Result};
use pm_render_contract::gpu_abi::{RetouchBlendModeCode, RetouchCompositeFlags};
use wgpu::util::DeviceExt;

#[repr(u32)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RetouchBlendMode {
    Standard = RetouchBlendModeCode::Standard as u32,
    BlemishMultiHead = RetouchBlendModeCode::BlemishMultiHead as u32,
    BodyMask080 = RetouchBlendModeCode::BodyMask080 as u32,
    BodyNeutralGraySat = RetouchBlendModeCode::BodyNeutralGraySat as u32,
    WocanKeep = RetouchBlendModeCode::WocanKeep as u32,
    Sxb = RetouchBlendModeCode::Sxb as u32,
    FlwLeftRight = RetouchBlendModeCode::FlwLeftRight as u32,
    QhqProtect = RetouchBlendModeCode::QhqProtect as u32,
    ClothesTopBottom = RetouchBlendModeCode::ClothesTopBottom as u32,
    LerpEndpoint = RetouchBlendModeCode::LerpEndpoint as u32,
    /// Model RGB endpoint owns soft-mask magnitude; retain support and optional wocan protection.
    MaskSupportOnly = RetouchBlendModeCode::MaskSupportOnly as u32,
    /// Sequence-only copy of an intermediate group entry, without changing the working image.
    MakeupSnapshot = RetouchBlendModeCode::MakeupSnapshot as u32,
    /// Byte-domain restore from the saved entry or the original base for the first group.
    MakeupRestore = RetouchBlendModeCode::MakeupRestore as u32,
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
    /// Protection opcodes share the existing two scalar atlas planes. The
    /// original slot remains zero for all existing callers.
    pub fn select_secondary_protection(&mut self) {
        debug_assert!(matches!(self.mode, RetouchBlendMode::MakeupSnapshot | RetouchBlendMode::MakeupRestore));
        self.sub_params[3] = 1.;
    }

    pub(crate) fn secondary_protection(&self) -> bool {
        matches!(self.mode, RetouchBlendMode::MakeupSnapshot | RetouchBlendMode::MakeupRestore)
            && self.sub_params[3] == 1.
    }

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
        let pipeline = compute::entry_pipeline(device, &module, "composite_patch", cache);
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
        self.encode_patch_inner(device, encoder, src, dst, desc, atlas, color_space, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_patch_inner(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::Texture,
        dst: &wgpu::Texture,
        desc: &RetouchPatchDesc,
        atlas: &RetouchDeltaAtlas,
        color_space: RetouchColorSpace,
        roi_dispatch: bool,
    ) -> Result<()> {
        ensure!(src != dst, "RetouchCompositePass src and dst must not alias");
        ensure!(desc.mode != RetouchBlendMode::MakeupSnapshot, "makeup snapshot requires an ordered sequence");
        if desc.mode == RetouchBlendMode::MakeupRestore {
            ensure!(atlas.mask.is_some() && color_space == RetouchColorSpace::CanonicalSrgb,
                "makeup restore requires an sRGB image and a protection mask");
        }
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

        let mut flags = RetouchCompositeFlags::EMPTY;
        flags.set(RetouchCompositeFlags::HAS_MASK, atlas.mask.is_some());
        flags.set(RetouchCompositeFlags::HAS_BODY_MASK, atlas.body_mask.is_some());
        flags.set(RetouchCompositeFlags::HAS_WOCAN_MASK, atlas.wocan_mask.is_some());
        flags.set(
            RetouchCompositeFlags::HAS_MULTIHEAD,
            atlas.multihead_masks.is_some(),
        );
        flags.set(RetouchCompositeFlags::HAS_HIGH_FREQ, atlas.high_freq.is_some());
        flags.set(RetouchCompositeFlags::DO_FEATHER, desc.do_feather);
        flags.set(RetouchCompositeFlags::MASK_DIV_080, desc.mask_alpha_div_080);
        flags.set(
            RetouchCompositeFlags::LINEAR_WORKING,
            color_space == RetouchColorSpace::LinearSrgb,
        );
        flags.set(
            RetouchCompositeFlags::QUANTIZE_F16,
            self.format == wgpu::TextureFormat::Rgba16Float,
        );
        flags.set(RetouchCompositeFlags::ROI_DISPATCH, roi_dispatch);

        let params = CompositeParams {
            roi_rect: desc.roi_rect,
            clip_rect,
            tex_dims: [
                atlas.extent[0],
                atlas.extent[1],
                flags.bits(),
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
        let bind = compute::bind_group(
            device, &self.pipeline, Some("RetouchCompositePass::bind"), &entries,
        );
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("RetouchCompositePass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        if roi_dispatch {
            let rw = (clip_rect[2] - clip_rect[0]).max(0) as u32;
            let rh = (clip_rect[3] - clip_rect[1]).max(0) as u32;
            if rw > 0 && rh > 0 {
                pass.dispatch_workgroups(rw.div_ceil(8), rh.div_ceil(8), 1);
            }
        } else {
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        Ok(())
    }

    /// Encode a dependent sequence of patches via ping-pong working textures; returns
    /// `true` if the final output resides in `ping`, or `false` if it resides in `pong`.
    /// Callers must always dispatch on the returned boolean (sparse in-place ROI updates and
    /// clipped-out empty ROIs do not toggle ping/pong).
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
        self.encode_sequence_inner(device, encoder, None, ping, pong, None, None, ops, color_space, None)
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
            None,
            ops,
            color_space,
            keep_texture,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_sequence_inner(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        keep_pass: Option<&RetouchKeepTexturePass>,
        ping: &wgpu::Texture,
        pong: &wgpu::Texture,
        pre_ng_snapshot: Option<&wgpu::Texture>,
        secondary_snapshot: Option<&wgpu::Texture>,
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
        if !ops.is_empty() {
            ensure!(ping != pong, "RetouchCompositePass ping and pong must not alias");
            ensure!(
                ping.width() == pong.width()
                    && ping.height() == pong.height()
                    && ping.format() == self.format
                    && pong.format() == self.format
                    && ping.sample_count() == 1
                    && pong.sample_count() == 1
                    && ping.dimension() == wgpu::TextureDimension::D2
                    && pong.dimension() == wgpu::TextureDimension::D2
                    && ping.depth_or_array_layers() == 1
                    && pong.depth_or_array_layers() == 1,
                "RetouchCompositePass ping/pong extent, format, dimension, or sample_count mismatch"
            );
            ensure!(
                ping.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING)
                    && pong.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING),
                "RetouchCompositePass ping/pong texture usage mismatch"
            );
        }
        let can_copy_roi = ping != pong
            && ping.width() == pong.width()
            && ping.height() == pong.height()
            && ping.format() == pong.format()
            && ping.sample_count() == 1
            && pong.sample_count() == 1
            && ping.usage().contains(wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST)
            && pong.usage().contains(wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST);
        let mut entries = [
            pre_ng_snapshot.filter(|_| active_kt.is_none()).cloned(),
            secondary_snapshot.cloned(),
        ];
        let mut pending = [false; 2];
        for (idx, op) in ops.iter().enumerate() {
            let (src, dst) = if in_ping { (ping, pong) } else { (pong, ping) };
            let kt_here = active_kt.filter(|k| k.after_op_index == idx);
            let slot = usize::from(op.desc.secondary_protection());
            if op.desc.mode == RetouchBlendMode::MakeupSnapshot {
                ensure!(!pending[slot] && kt_here.is_none(), "invalid nested protection snapshot");
                ensure!(src.usage().contains(wgpu::TextureUsages::COPY_SRC), "makeup source is not copyable");
                let entry = entries[slot].get_or_insert_with(|| device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("RetouchCompositePass::makeup_entry"),
                    size: src.size(),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: self.format,
                    usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                }));
                ensure!(*entry != *src && *entry != *dst && entry.size() == src.size()
                    && entry.format() == self.format
                    && entry.usage().contains(wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING),
                    "invalid makeup snapshot texture");
                encoder.copy_texture_to_texture(src.as_image_copy(), entry.as_image_copy(), src.size());
                pending[slot] = true;
                continue;
            }
            if op.desc.mode == RetouchBlendMode::MakeupRestore && (pending[slot] || slot != 0) {
                ensure!(kt_here.is_none(), "makeup restore and texture stages must be separate");
                let delta = if pending[slot] {
                    entries[slot].as_ref().unwrap()
                } else {
                    &op.atlas.delta
                };
                let entry = RetouchDeltaAtlas {
                    extent: op.atlas.extent,
                    delta: delta.clone(),
                    mask: if slot == 0 { op.atlas.mask.clone() } else { op.atlas.body_mask.clone() },
                    body_mask: None,
                    wocan_mask: None,
                    multihead_masks: None,
                    high_freq: None,
                };
                self.encode_patch(device, encoder, src, dst, &op.desc, &entry, color_space)?;
                in_ping = !in_ping;
                pending[slot] = false;
                continue;
            }
            if can_copy_roi && kt_here.is_none() {
                let [w, h] = [src.width(), src.height()];
                let [rl, rt, rr, rb] = op.desc.roi_rect;
                if rr > rl && rb > rt {
                    let cl = rl.max(0).min(w as i32);
                    let ct = rt.max(0).min(h as i32);
                    let cr = rr.max(0).min(w as i32);
                    let cb = rb.max(0).min(h as i32);
                    let rw = (cr - cl).max(0) as u32;
                    let rh = (cb - ct).max(0) as u32;
                    if rw == 0 || rh == 0 {
                        // Clipped ROI is completely outside the canvas; `src` is already exact.
                        continue;
                    }
                    if (rw as u64 * rh as u64) * 2 < (w as u64 * h as u64) {
                        // Sparse ROI in-place update: copy ONLY the small ROI from `src` -> `dst`,
                        // then dispatch compute ONLY over `[rw x rh]` writing back into `src`.
                        // Pixels outside `clip_rect` are untouched in `src`, saving ~5-10x VRAM BW.
                        let mut src_copy = src.as_image_copy();
                        src_copy.origin = wgpu::Origin3d { x: cl as u32, y: ct as u32, z: 0 };
                        let mut dst_copy = dst.as_image_copy();
                        dst_copy.origin = wgpu::Origin3d { x: cl as u32, y: ct as u32, z: 0 };
                        encoder.copy_texture_to_texture(
                            src_copy,
                            dst_copy,
                            wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
                        );
                        self.encode_patch_inner(
                            device, encoder, dst, src, &op.desc, op.atlas, color_space, true,
                        )?;
                        continue;
                    }
                }
            }
            self.encode_patch(device, encoder, src, dst, &op.desc, op.atlas, color_space)?;
            if let Some(kt) = kt_here {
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
        ensure!(!pending.contains(&true), "unmatched protection snapshot");
        Ok(in_ping)
    }
}
