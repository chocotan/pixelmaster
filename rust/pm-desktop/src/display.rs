mod live_liquify;
mod warp;
pub use live_liquify::LiquifyBaseKey;
pub(crate) use warp::Warp;

use crate::{
    canvas::HistogramBins,
    render::{Target, Worker},
};
use anyhow::Result;
use egui_wgpu::RenderState;
use pm_engine::project::PhotoEntry;
use pm_render_contract::RenderExtent;
use pm_sdk::{liquify::LiquifyState, ViewportRect};
use std::{sync::mpsc, time::Instant};

pub(crate) fn separate_device() -> bool {
    std::env::var_os("PM_DISPLAY_GPU_INDEX").is_some()
}

pub struct Display {
    gpu: RenderState,
    overview: Option<(wgpu::Texture, egui::TextureId)>,
    tile: Option<(wgpu::Texture, egui::TextureId)>,
    histogram: Option<Histogram>,
    warp: Option<Warp>,
    live_liquify: live_liquify::LiveLiquify,
    supports_live_liquify: bool,
    pub trace: bool,
    pub fallback_only: bool,
}

impl Display {
    pub fn new(gpu: RenderState) -> Self {
        let fallback_only = separate_device() || std::env::var_os("PM_DESKTOP_RGBA").is_some();
        let histogram = (!fallback_only).then(|| Histogram::new(&gpu.device));
        // A presentation-only device can have zero storage/compute limits even on a capable adapter.
        let limits = gpu.device.limits();
        // Warp rounds a 1024² two-float field plus its header up to the next power of two.
        let field_capacity = 16 * 1024 * 1024;
        let supports_live_liquify = limits.max_compute_workgroup_size_x >= 16
            && limits.max_compute_workgroup_size_y >= 16
            && limits.max_compute_invocations_per_workgroup >= 256
            && limits.max_compute_workgroups_per_dimension
                >= limits.max_texture_dimension_2d.div_ceil(16)
            && limits.max_storage_buffers_per_shader_stage >= 1
            && limits.max_storage_textures_per_shader_stage >= 1
            && limits.max_storage_buffer_binding_size >= field_capacity
            && limits.max_buffer_size >= u64::from(field_capacity)
            && gpu
                .adapter
                .get_downlevel_capabilities()
                .flags
                .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
            && gpu
                .adapter
                .get_texture_format_features(wgpu::TextureFormat::Rgba8Unorm)
                .allowed_usages
                .contains(wgpu::TextureUsages::STORAGE_BINDING);
        Self {
            gpu,
            supports_live_liquify,
            overview: None,
            tile: None,
            histogram,
            warp: None,
            live_liquify: live_liquify::LiveLiquify::default(),
            trace: std::env::var_os("PM_DESKTOP_TRACE").is_some(),
            fallback_only,
        }
    }

    pub fn supports_live_liquify(&self) -> bool {
        self.supports_live_liquify
    }

    pub fn has_liquify_base(&self, key: &LiquifyBaseKey) -> bool {
        self.live_liquify.has_exact(key)
    }

    pub fn has_any_liquify_base(&self, desired: &LiquifyBaseKey) -> bool {
        self.live_liquify.has_any(desired)
    }

    pub fn upload_liquify_base(&mut self, key: LiquifyBaseKey, img: &egui::ColorImage) {
        if self.supports_live_liquify {
            self.live_liquify.upload_rgba(&self.gpu, key, img);
        }
    }

    pub fn copy_direct_liquify_base(&mut self, key: LiquifyBaseKey) -> bool {
        let src = if key.region.is_some() {
            self.tile.as_ref()
        } else {
            self.overview.as_ref()
        };
        let Some((texture, _)) = src else {
            return false;
        };
        self.live_liquify.copy_from_texture(&self.gpu, key, texture);
        true
    }

    pub fn capture_direct_liquify_base(
        &mut self,
        worker: &Worker,
        photo: &PhotoEntry,
        key: LiquifyBaseKey,
        edge: u32,
    ) -> Result<bool> {
        if self.fallback_only {
            return Ok(false);
        }
        let target = Target {
            source: key.source,
            edit: 0,
            region: key.region,
            edge,
            original: false,
            liquify_compare: true,
            split: false,
            interactive: false,
        };
        let extent = target.extent(key.size)?;
        let texture =
            self.live_liquify
                .target_for_direct(&self.gpu, key, extent.width, extent.height);
        let ok = worker.render_liquify_base_direct(
            key.source,
            photo,
            key.region,
            key.size,
            texture,
        )?;
        if !ok {
            // Clear only the failed slot so we never treat unrendered memory as a valid base.
            self.live_liquify.clear_slot(key.region.is_some());
        }
        Ok(ok)
    }

    pub fn prepare_live_liquify(
        &mut self,
        desired: &LiquifyBaseKey,
    ) -> Option<(egui::TextureId, Option<ViewportRect>)> {
        if !self.supports_live_liquify {
            return None;
        }
        self.live_liquify.prepare_output(&self.gpu, desired)
    }

    pub fn dispatch_live_liquify(
        &mut self,
        desired: &LiquifyBaseKey,
        field: &LiquifyState,
    ) -> bool {
        self.supports_live_liquify
            && self
                .live_liquify
                .dispatch(&self.gpu, &mut self.warp, desired, field)
    }

    pub fn clear_live_liquify(&mut self) {
        self.live_liquify.clear();
    }

    pub fn trim_idle(&mut self, _aggressive: bool) {
        self.live_liquify.clear();
        self.warp = None;
    }

    pub fn grade(
        &mut self,
        worker: &Worker,
        photo: &PhotoEntry,
        cached_doc: Option<&pm_render_contract::CustomMaskDocument>,
        target: Target,
        size: RenderExtent,
    ) -> Result<Option<egui::TextureId>> {
        let extent = target.extent(size)?;
        let _intent = pm_sdk::runtime::display_intent(target.interactive);
        let (width, height) = (extent.width, extent.height);
        let surface = if target.region.is_none() {
            &mut self.overview
        } else {
            &mut self.tile
        };
        let (texture, id) = surface.get_or_insert_with(|| {
            let texture = texture_for_size(&self.gpu.device, width, height);
            let id = self.gpu.renderer.write().register_native_texture(
                &self.gpu.device,
                &view(&texture),
                wgpu::FilterMode::Linear,
            );
            (texture, id)
        });
        if (texture.width(), texture.height()) != (width, height) {
            let replacement = texture_for_size(&self.gpu.device, width, height);
            if !worker.grade(
                target,
                size,
                photo,
                cached_doc,
                &replacement,
                &self.gpu,
                &mut self.warp,
            )? {
                return Ok(None);
            }
            self.gpu
                .renderer
                .write()
                .update_egui_texture_from_wgpu_texture(
                    &self.gpu.device,
                    &view(&replacement),
                    wgpu::FilterMode::Linear,
                    *id,
                );
            *texture = replacement;
        } else if !worker.grade(
            target,
            size,
            photo,
            cached_doc,
            texture,
            &self.gpu,
            &mut self.warp,
        )? {
            return Ok(None);
        }
        if !target.original && target.region.is_none() {
            if let Some(histogram) = &mut self.histogram {
                histogram.schedule(target);
            }
        }
        Ok(Some(*id))
    }

    pub fn histogram(
        &mut self,
        ctx: &egui::Context,
        shown: Option<Target>,
        defer_interactive_dispatch: bool,
    ) -> Option<(Target, Box<HistogramBins>)> {
        let (texture, _) = self.overview.as_ref()?;
        self.histogram
            .as_mut()?
            .poll(ctx, &self.gpu, texture, shown, defer_interactive_dispatch)
    }
}

// Storage writes already encode sRGB bytes. Sampling the same allocation through its sRGB view
// matches egui's linear texture filter and subsequent display transfer.
fn texture_for_size(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("PixelMaster graded viewport"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[wgpu::TextureFormat::Rgba8UnormSrgb],
    })
}
fn view(texture: &wgpu::Texture) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        format: Some(wgpu::TextureFormat::Rgba8UnormSrgb),
        usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
        ..Default::default()
    })
}

const BYTES: u64 = 4 * 256 * 4;
const INTERACTIVE_HISTOGRAM_INTERVAL_MS: u64 = 100;
const INTERACTIVE_HISTOGRAM_DEFER_MS: u64 = 16;
struct Histogram {
    pipeline: wgpu::ComputePipeline,
    bins: wgpu::Buffer,
    staging: wgpu::Buffer,
    queued: Option<Target>,
    last_dispatched: Option<Instant>,
    pending: Option<(Target, mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>)>,
}
impl Histogram {
    fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("histogram.wgsl"));
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Viewport histogram"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Histogram bins"),
                size: BYTES,
                usage,
                mapped_at_creation: false,
            })
        };
        Self {
            pipeline,
            bins: buffer(
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            ),
            staging: buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
            queued: None,
            last_dispatched: None,
            pending: None,
        }
    }
    fn schedule(&mut self, target: Target) {
        self.queued = Some(target);
    }
    fn poll(
        &mut self,
        ctx: &egui::Context,
        gpu: &RenderState,
        texture: &wgpu::Texture,
        shown: Option<Target>,
        defer_interactive_dispatch: bool,
    ) -> Option<(Target, Box<HistogramBins>)> {
        use std::time::Duration;
        // egui subtracts predicted_dt. Do not turn deferred histogram work into a busy loop.
        let repaint_after = |delay: Duration| {
            let lead = ctx.input(|i| Duration::from_secs_f32(i.predicted_dt));
            ctx.request_repaint_after(delay + lead);
        };
        let mut result = None;
        if let Some((target, rx)) = self.pending.take() {
            gpu.device.poll(wgpu::Maintain::Poll);
            match rx.try_recv() {
                Ok(Ok(())) => {
                    if shown.is_some_and(|s| {
                        s.source == target.source && s.edit == target.edit && !s.original
                    }) {
                        let data = self.staging.slice(..).get_mapped_range();
                        let mut bins = Box::new([[0u32; 256]; 4]);
                        for (n, bytes) in bins.iter_mut().flatten().zip(data.chunks_exact(4)) {
                            *n = u32::from_le_bytes(bytes.try_into().unwrap());
                        }
                        result = Some((target, bins));
                    }
                    self.staging.unmap();
                }
                Err(mpsc::TryRecvError::Empty) => {
                    self.pending = Some((target, rx));
                    repaint_after(Duration::from_millis(8));
                    return None;
                }
                other => eprintln!("[histogram] {other:?}"),
            }
        }
        if let Some(target) = self.queued.take().filter(|t| {
            shown.is_some_and(|s| s.source == t.source && s.edit == t.edit && !s.original)
        }) {
            if target.interactive {
                let min_interval = Duration::from_millis(INTERACTIVE_HISTOGRAM_INTERVAL_MS);
                let interval_delay = self
                    .last_dispatched
                    .map(|last| min_interval.saturating_sub(last.elapsed()))
                    .unwrap_or(Duration::ZERO);
                let delay = if defer_interactive_dispatch {
                    interval_delay.max(Duration::from_millis(INTERACTIVE_HISTOGRAM_DEFER_MS))
                } else {
                    interval_delay
                };
                if !delay.is_zero() {
                    self.queued = Some(target);
                    repaint_after(delay);
                    return result;
                }
            }
            let source = texture.create_view(&Default::default());
            let bindings = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&source),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.bins.as_entire_binding(),
                    },
                ],
            });
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            encoder.clear_buffer(&self.bins, 0, None);
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bindings, &[]);
                let span = if texture.width().max(texture.height()) > 1024 {
                    64
                } else {
                    32
                };
                pass.dispatch_workgroups(
                    texture.width().div_ceil(span),
                    texture.height().div_ceil(span),
                    1,
                );
            }
            encoder.copy_buffer_to_buffer(&self.bins, 0, &self.staging, 0, BYTES);
            gpu.queue.submit([encoder.finish()]);
            let (tx, rx) = mpsc::channel();
            self.staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |done| {
                    let _ = tx.send(done);
                });
            self.last_dispatched = Some(Instant::now());
            self.pending = Some((target, rx));
            repaint_after(Duration::from_millis(8));
        }
        result
    }
}
