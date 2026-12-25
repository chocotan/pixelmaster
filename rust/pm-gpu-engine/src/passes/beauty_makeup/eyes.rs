//! Bright-eye assets and the per-eye catchlight bank (eye-red needs no LUT).
use super::MakeupParams;
use crate::{lut_registry::LutId, uniforms::makeup::MakeupUniform};
use pm_render_contract::eye_highlight::{EyeHighlightBank, EYE_HIGHLIGHT_MASK_BYTES};
use wgpu::util::DeviceExt;
pub(super) fn saturation_lut(p: &MakeupParams) -> Option<LutId> {
    (p.eye_bright > 0.).then_some(LutId::EyePupilSat)
}
/// Catchlights come from the sidecar bank, so the former full-canvas scratch images are
/// 1x1 placeholders in every configuration (kept only so resource contracts stay stable).
pub(super) fn scratch_extent(_width: u32, _height: u32, _p: &MakeupParams, _covered: bool) -> [u32; 2] {
    [1, 1]
}
/// Preserve layer indices when an eye is missing or a face is not selected.
pub(crate) fn pack_highlight(packed: &mut MakeupUniform, bank: Option<&EyeHighlightBank>) {
    let Some(bank) = bank.filter(|_| packed.eyes[0] > 0.) else {
        return;
    };
    packed.eye_hl[0] = bank.len() as u32;
    packed.eye_rects[..bank.len()].copy_from_slice(bank.rects());
    for (i, &slot) in bank.owners().iter().enumerate() {
        packed.eye_owners[i / 4][i % 4] = u32::from(slot);
    }
}
/// Storage buffer holding the active `200x200` `RGBA8` planes (16 zero bytes when there is none).
pub(crate) fn highlight_buffer(device: &wgpu::Device, bank: Option<&EyeHighlightBank>) -> wgpu::Buffer {
    const EMPTY: [u8; 16] = [0; 16];
    let bank = bank.filter(|b| !b.is_empty());
    let bytes = bank.map_or(&EMPTY[..], |b| b.masks());
    debug_assert!(bank.is_none_or(|b| bytes.len() == b.len() * EYE_HIGHLIGHT_MASK_BYTES));
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("S6 eye catchlight bank"),
        contents: bytes,
        usage: wgpu::BufferUsages::STORAGE,
    })
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::{
        aux::local_controls::{upload_mask, MaskMetadata},
        lut_registry::LutRegistry,
        texture_pool::TexturePool,
        GpuContext,
    };

    fn tex(device: &wgpu::Device, w: u32, h: u32, format: wgpu::TextureFormat) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("eyeRed test"),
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

    fn read_f32(ctx: &GpuContext, mut enc: wgpu::CommandEncoder, t: &wgpu::Texture) -> Vec<[f32; 4]> {
        let (w, h) = (t.width(), t.height());
        let pitch = (w * 16).div_ceil(256) * 256;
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
        let mut out = Vec::with_capacity((w * h) as usize);
        for row in map.chunks_exact(pitch as usize) {
            for px in row[..w as usize * 16].chunks_exact(16) {
                out.push(std::array::from_fn(|c| f32::from_le_bytes(px[4 * c..4 * c + 4].try_into().unwrap())));
            }
        }
        drop(map);
        b.unmap();
        ctx.check().unwrap();
        out
    }

    #[test]
    fn gpu_eye_red_veins_pink_congestion_iris_guard_and_warm_white() {
        let ctx = GpuContext::new().unwrap();
        let pass = MakeupPass::new_native_display_srgb_f32(&ctx).unwrap();
        let (w, h) = (128u32, 128u32);
        let pixels: Vec<[f32; 4]> = (0..h)
            .flat_map(|y| {
                (0..w).map(move |x| {
                    // Black eyelash band above upper sclera (y in 20..25)
                    if (20..25).contains(&y) && (20..60).contains(&x) {
                        [0.05, 0.04, 0.04, 1.0]
                    } else if y == 28 && (24..54).contains(&x) {
                        // Capillary blood vessel near black eyelashes
                        [0.76, 0.42, 0.42, 1.0]
                    } else if (25..50).contains(&y) && (20..60).contains(&x) {
                        // Clean neutral sclera white around vessel
                        [0.86, 0.85, 0.84, 1.0]
                    } else if (25..55).contains(&y) && (70..105).contains(&x) {
                        // Uniform warm-pink sclera congestion across large region
                        [0.86, 0.70, 0.68, 1.0]
                    } else if (65..95).contains(&y) && (20..50).contains(&x) {
                        // Warm-white sclera (must NOT turn cyan or chalk-white)
                        [0.88, 0.84, 0.72, 1.0]
                    } else if (65..95).contains(&y) && (55..80).contains(&x) {
                        // Neutral pure white sclera (must stay neutral)
                        [0.85, 0.85, 0.85, 1.0]
                    } else if (65..95).contains(&y) && (85..115).contains(&x) {
                        // Iris core with warm brown/red pigment (zero change!)
                        [0.72, 0.38, 0.32, 1.0]
                    } else {
                        [0.55, 0.42, 0.36, 1.0]
                    }
                })
            })
            .collect();
        let coords: Vec<[f32; 4]> = (0..h)
            .flat_map(|y| (0..w).map(move |x| [(x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32, 0.0, 0.0]))
            .collect();
        let mut face_bytes = vec![0u8; (w * h * 4) as usize];
        let mut sem_bytes = vec![0u8; (w * h * 68) as usize];
        for y in 0..h {
            for x in 0..w {
                let fi = (y * w + x) as usize;
                face_bytes[fi * 4 + 1] = 255;
                let si = fi * 68;
                let is_eyelash = (20..25).contains(&y) && (20..60).contains(&x);
                let in_sclera = ((25..50).contains(&y) && (20..60).contains(&x))
                    || ((25..55).contains(&y) && (70..105).contains(&x))
                    || ((65..95).contains(&y) && (20..50).contains(&x))
                    || ((65..95).contains(&y) && (55..80).contains(&x));
                let in_iris = (65..95).contains(&y) && (85..115).contains(&x);
                if in_sclera && !is_eyelash {
                    sem_bytes[si + 15] = 255;
                }
                if in_iris {
                    // Test iris core protection even when soft sclera probability overlaps
                    sem_bytes[si + 15] = 200;
                    sem_bytes[si + 16] = 255;
                }
            }
        }

        let input = tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
        let output = tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
        let geom = tex(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
        ctx.queue.write_texture(
            input.as_image_copy(),
            bytemuck::cast_slice(&pixels),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 16), rows_per_image: Some(h) },
            input.size(),
        );
        ctx.queue.write_texture(
            geom.as_image_copy(),
            bytemuck::cast_slice(&coords),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 16), rows_per_image: Some(h) },
            geom.size(),
        );

        let face = upload_mask(&ctx.device, MaskMetadata { width: w, height: h, channels: 4 }, &face_bytes, u64::MAX).unwrap();
        let sem = upload_mask(&ctx.device, MaskMetadata { width: w, height: h, channels: 68 }, &sem_bytes, u64::MAX).unwrap();
        let params = MakeupParams { eye_red: 100.0, active_face: ActiveFace::Index(0), ..Default::default() };
        let mut pool = TexturePool::new(16 * 1024 * 1024);
        pool.reserve_sidecars(face.allocated_bytes() + sem.allocated_bytes()).unwrap();
        let plan = MakeupResourcePlan::for_boundary(w, h, &params, true, MakeupBoundary::NativeDisplaySrgbF32).unwrap();
        let contour_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: plan.keys[1].width, height: plan.keys[1].height, depth_or_array_layers: plan.layers[1] },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: plan.keys[1].format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let curves_tex = pool.acquire(&ctx.device, plan.keys[0]).unwrap();
        let cl_raw = pool.acquire(&ctx.device, plan.keys[2]).unwrap();
        let cl_h = pool.acquire(&ctx.device, plan.keys[3]).unwrap();
        let resources = MakeupResources {
            curves: &curves_tex.texture,
            contour: &contour_tex,
            catchlight_raw: &cl_raw.texture,
            catchlight_horizontal: &cl_h.texture,
        };
        resources.upload_assets(&ctx.queue).unwrap();
        let mut registry = LutRegistry::new(8 * 1024 * 1024).unwrap();
        let inputs = MakeupInputs {
            masks: Some(MakeupMasks {
                face: face.as_mask(),
                semantics: Some(sem.as_mask()),
                active_face: ActiveFace::Index(0),
                has_coverage: true,
            }),
            geometry: Some(&geom),
            poses: None,
            eye_highlight: None,
            statistics: MakeupStats,
            revision_hash: 1,
        };
        let node = pass
            .inner
            .prepare(&ctx, &mut pool, &mut registry, &params, inputs, Some(resources))
            .unwrap();
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        node.encode_checkpoint(&ctx.device, &mut enc, &input, &output, MakeupCheckpoint::AfterEyeRed)
            .unwrap();
        let actual = read_f32(&ctx, enc, &output);
        let at = |x: u32, y: u32| actual[(y * w + x) as usize];

        let vessel = at(36, 28);
        let orig_vein_rg = 0.76 - 0.42;
        let new_vein_rg = vessel[0] - vessel[1];
        assert!(
            new_vein_rg < orig_vein_rg * 0.45,
            "capillary blood vessel near eyelashes not reduced: before={orig_vein_rg}, after={new_vein_rg}, px={vessel:?}"
        );

        let pink = at(88, 40);
        assert!(
            (pink[0] - pink[1]) < 0.065 && pink[0] >= pink[1],
            "uniform warm-pink congestion check failed: {pink:?}"
        );
        let lum_in = 0.86 * 0.299 + 0.70 * 0.587 + 0.68 * 0.114;
        let lum_out = pink[0] * 0.299 + pink[1] * 0.587 + pink[2] * 0.114;
        assert!(
            (lum_out - lum_in).abs() < 0.015,
            "pink congestion luminance shifted: in={lum_in}, out={lum_out}"
        );

        for y in 68..92 {
            for x in 88..112 {
                let px = at(x, y);
                let orig = pixels[(y * w + x) as usize];
                for c in 0..3 {
                    assert_eq!(px[c], orig[c], "iris core leaked at ({x},{y}) ch={c}: {px:?} vs {orig:?}");
                }
            }
        }

        let nw = at(68, 80);
        for c in 0..3 {
            assert!((nw[c] - 0.85).abs() < 1e-3, "neutral white sclera shifted: {nw:?}");
        }

        let ww = at(35, 80);
        assert!(ww[0] >= ww[1] && (ww[1] - ww[2]) >= 0.10, "warm white turned cyan/neutral: {ww:?}");
        let ww_lum_in = 0.88 * 0.299 + 0.84 * 0.587 + 0.72 * 0.114;
        let ww_lum_out = ww[0] * 0.299 + ww[1] * 0.587 + ww[2] * 0.114;
        assert!((ww_lum_out - ww_lum_in).abs() < 0.005, "warm white turned chalky: in={ww_lum_in}, out={ww_lum_out}");

        drop(node);
        registry.clear(&mut pool).unwrap();
        pool.recycle(curves_tex);
        pool.recycle(cl_raw);
        pool.recycle(cl_h);
    }
}
