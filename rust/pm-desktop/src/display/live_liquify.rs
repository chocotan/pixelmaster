//! Persistent GPU base & output textures for 0-frame-latency interactive Liquify preview.
//!
//! Keeps pre-liquify base textures (overview + optional zoomed tile) in GPU VRAM across
//! consecutive strokes so every mouse-move frame only uploads the compact 512px displacement
//! field and dispatches `warp.wgsl` (~0.3 ms total).

use super::{texture_for_size, view, Warp};
use egui_wgpu::RenderState;
use pm_render_contract::RenderExtent;
use pm_sdk::{liquify::LiquifyState, ViewportRect};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiquifyBaseKey {
    pub source: u64,
    pub base_fingerprint: u64,
    pub region: Option<ViewportRect>,
    pub size: RenderExtent,
}

impl LiquifyBaseKey {
    pub fn region_uv(self) -> [f32; 4] {
        let Some(r) = self.region else {
            return [0.0, 0.0, 1.0, 1.0];
        };
        let fw = self.size.width.max(1) as f32;
        let fh = self.size.height.max(1) as f32;
        [
            r.x as f32 / fw,
            r.y as f32 / fh,
            (r.width.max(1) as f32) / fw,
            (r.height.max(1) as f32) / fh,
        ]
    }
}

struct BaseSlot {
    key: LiquifyBaseKey,
    generation: u64,
    texture: wgpu::Texture,
}

#[derive(Default)]
pub(super) struct LiveLiquify {
    next_gen: u64,
    overview: Option<BaseSlot>,
    tile: Option<BaseSlot>,
    output: Option<(wgpu::Texture, egui::TextureId)>,
    last_dispatched: Option<(u64, u64)>,
}

impl LiveLiquify {
    fn next_generation(&mut self) -> u64 {
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        self.next_gen
    }

    pub(super) fn clear(&mut self) {
        self.overview = None;
        self.tile = None;
        self.last_dispatched = None;
    }

    pub(super) fn clear_slot(&mut self, is_tile: bool) {
        *self.slot_mut(is_tile) = None;
        self.last_dispatched = None;
    }

    fn slot_mut(&mut self, is_tile: bool) -> &mut Option<BaseSlot> {
        if is_tile {
            &mut self.tile
        } else {
            &mut self.overview
        }
    }

    pub(super) fn has_exact(&self, key: &LiquifyBaseKey) -> bool {
        let slot = if key.region.is_some() {
            self.tile.as_ref()
        } else {
            self.overview.as_ref()
        };
        slot.is_some_and(|s| &s.key == key)
    }

    pub(super) fn has_any(&self, desired: &LiquifyBaseKey) -> bool {
        self.resolve_slot(desired).is_some()
    }

    /// Best available base slot matching `(source, base_fingerprint, size)`:
    /// prefers the exact zoomed tile when requested and cached, gracefully falling back
    /// to the full-canvas overview base while a newly-zoomed tile base is being prepared.
    fn resolve_slot(&self, desired: &LiquifyBaseKey) -> Option<&BaseSlot> {
        if desired.region.is_some() {
            if let Some(tile) = self.tile.as_ref().filter(|s| &s.key == desired) {
                return Some(tile);
            }
        }
        self.overview.as_ref().filter(|s| {
            s.key.source == desired.source
                && s.key.base_fingerprint == desired.base_fingerprint
                && s.key.size == desired.size
        })
    }

    pub(super) fn upload_rgba(&mut self, gpu: &RenderState, key: LiquifyBaseKey, img: &egui::ColorImage) {
        let width = img.size[0] as u32;
        let height = img.size[1] as u32;
        if width == 0 || height == 0 {
            return;
        }
        let gen = self.next_generation();
        let slot = self.slot_mut(key.region.is_some());
        let reuse = slot
            .as_ref()
            .is_some_and(|s| s.texture.width() == width && s.texture.height() == height);
        if reuse {
            let s = slot.as_mut().unwrap();
            s.key = key;
            s.generation = gen;
            write_rgba_texture(gpu, &s.texture, width, height, img.as_raw());
        } else {
            let texture = base_texture_for_size(&gpu.device, width, height);
            write_rgba_texture(gpu, &texture, width, height, img.as_raw());
            *slot = Some(BaseSlot {
                key,
                generation: gen,
                texture,
            });
        }
        self.last_dispatched = None;
    }

    pub(super) fn copy_from_texture(
        &mut self,
        gpu: &RenderState,
        key: LiquifyBaseKey,
        src: &wgpu::Texture,
    ) {
        let width = src.width();
        let height = src.height();
        if width == 0 || height == 0 {
            return;
        }
        let gen = self.next_generation();
        let slot = self.slot_mut(key.region.is_some());
        let reuse = slot
            .as_ref()
            .is_some_and(|s| s.texture.width() == width && s.texture.height() == height);
        let dst = if reuse {
            let s = slot.as_mut().unwrap();
            s.key = key;
            s.generation = gen;
            &s.texture
        } else {
            let texture = base_texture_for_size(&gpu.device, width, height);
            *slot = Some(BaseSlot {
                key,
                generation: gen,
                texture,
            });
            &slot.as_ref().unwrap().texture
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_texture(
            src.as_image_copy(),
            dst.as_image_copy(),
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        gpu.queue.submit([encoder.finish()]);
        self.last_dispatched = None;
    }

    /// Ensure the writable storage texture for the selected base slot exists and return
    /// its persistent `egui::TextureId` + covered region BEFORE `Canvas::paint` records draw calls.
    pub(super) fn prepare_output(
        &mut self,
        gpu: &RenderState,
        desired: &LiquifyBaseKey,
    ) -> Option<(egui::TextureId, Option<ViewportRect>)> {
        let slot = self.resolve_slot(desired)?;
        let (width, height) = (slot.texture.width(), slot.texture.height());
        let region = slot.key.region;
        let (texture, id) = self.output.get_or_insert_with(|| {
            let texture = texture_for_size(&gpu.device, width, height);
            let id = gpu.renderer.write().register_native_texture(
                &gpu.device,
                &view(&texture),
                wgpu::FilterMode::Linear,
            );
            (texture, id)
        });
        if (texture.width(), texture.height()) != (width, height) {
            let replacement = texture_for_size(&gpu.device, width, height);
            gpu.renderer
                .write()
                .update_egui_texture_from_wgpu_texture(
                    &gpu.device,
                    &view(&replacement),
                    wgpu::FilterMode::Linear,
                    *id,
                );
            *texture = replacement;
            self.last_dispatched = None;
        }
        Some((*id, region))
    }

    /// Dispatch `warp.wgsl` into the prepared output texture (called right after `Tools::canvas`
    /// mutates `LiquifyState`, BEFORE egui submits its render pass, giving 0-frame latency).
    pub(super) fn dispatch(
        &mut self,
        gpu: &RenderState,
        warp: &mut Option<Warp>,
        desired: &LiquifyBaseKey,
        field: &LiquifyState,
    ) -> bool {
        let Some(slot) = self.resolve_slot(desired) else {
            return false;
        };
        let (width, height) = (slot.texture.width(), slot.texture.height());
        let generation = slot.generation;
        let region_uv = slot.key.region_uv();
        let key_pair = (generation, field.revision());
        if self.last_dispatched == Some(key_pair)
            && self
                .output
                .as_ref()
                .is_some_and(|(t, _)| t.width() == width && t.height() == height)
        {
            return true;
        }
        let _ = self.prepare_output(gpu, desired);
        let Some(slot) = self.resolve_slot(desired) else {
            return false;
        };
        let Some((output, _)) = self.output.as_ref() else {
            return false;
        };
        let shader = warp.get_or_insert_with(|| Warp::new(&gpu.device, output));
        shader.submit_region(gpu, generation, region_uv, field, &slot.texture, output);
        self.last_dispatched = Some(key_pair);
        true
    }

    /// Allocate/reuse a base texture matching `(width, height)` for direct GPU pre-warp rendering.
    pub(super) fn target_for_direct(
        &mut self,
        gpu: &RenderState,
        key: LiquifyBaseKey,
        width: u32,
        height: u32,
    ) -> &wgpu::Texture {
        let gen = self.next_generation();
        let slot = self.slot_mut(key.region.is_some());
        let reuse = slot
            .as_ref()
            .is_some_and(|s| s.texture.width() == width && s.texture.height() == height);
        if reuse {
            let s = slot.as_mut().unwrap();
            s.key = key;
            s.generation = gen;
        } else {
            let texture = base_texture_for_size(&gpu.device, width, height);
            *slot = Some(BaseSlot {
                key,
                generation: gen,
                texture,
            });
        }
        self.last_dispatched = None;
        &self.slot_mut(key.region.is_some()).as_ref().unwrap().texture
    }
}

fn base_texture_for_size(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Live liquify base"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[wgpu::TextureFormat::Rgba8UnormSrgb],
    })
}

fn write_rgba_texture(
    gpu: &RenderState,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    rgba: &[u8],
) {
    gpu.queue.write_texture(
        texture.as_image_copy(),
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}
