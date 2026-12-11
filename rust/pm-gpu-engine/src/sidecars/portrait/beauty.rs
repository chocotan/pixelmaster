//! Source-space S3 mask and repair occupancy; neither is a rendered canvas mask.
use super::*;
use crate::passes::s0_source_pyramid::write_f16;
use wgpu::util::DeviceExt;
#[derive(Default)]
pub(super) struct BeautyStore {
    face: Option<(u64, wgpu::Texture)>,
    lookup: Option<(u64, wgpu::Texture)>,
    lookup_pass: Option<wgpu::ComputePipeline>,
}
pub(crate) struct BeautyFrame {
    pub mask: wgpu::Texture,
    pub occupancy: wgpu::Texture,
    pub repair_revision: u64,
}
impl BeautyStore {
    pub(super) fn take_cache(&mut self) -> Self {
        Self { face: self.face.take(), lookup: self.lookup.take(), lookup_pass: None }
    }
    pub(super) fn restore_cache(&mut self, saved: Self) {
        self.face = saved.face;
        self.lookup = saved.lookup;
    }
    pub fn bytes(&self) -> u64 {
        [&self.face, &self.lookup].into_iter().flatten()
            .map(|(_, t)| u64::from(t.width()) * u64::from(t.height()) * 4).sum()
    }
    pub fn trim(&mut self) {
        self.face = None;
        self.lookup = None;
    }
}
impl SidecarStore {
    pub(crate) fn beauty_frame(&mut self, ctx: &GpuContext, pool: &mut TexturePool, source: &SourcePyramid) -> Result<BeautyFrame> {
        ensure!(self.source == Some(source.identity), "S3 sidecars belong to another source revision");
        let face = self.portrait.face.as_ref().ok_or_else(|| anyhow!("S3 requires a selected source face mask"))?;
        let epoch = self.repair_epoch()?;
        let need_face = self.portrait.beauty.face.as_ref().is_none_or(|(r, _)| *r != self.portrait.revision);
        let need_lookup = self.portrait.beauty.lookup.as_ref().is_none_or(|(r, _)| *r != epoch.inpaint_revision);
        if need_face || need_lookup {
            if need_lookup && self.portrait.beauty.lookup_pass.is_none() {
                self.portrait.beauty.lookup_pass = Some(ctx.with_validation_scope("S3 repair lookup", |device, _| {
                    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("native source repair occupancy"),
                        source: wgpu::ShaderSource::Wgsl(LOOKUP.into()),
                    });
                    Ok(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("S3 repair occupancy"),
                        layout: None,
                        module: &module,
                        entry_point: Some("lookup"),
                        compilation_options: Default::default(),
                        cache: ctx.pipeline_cache(),
                    }))
                })?);
                ctx.mark_pipeline_cache_dirty();
            }
            let patches = self.repair.host.as_ref().map(|b| b.header.patches.as_slice()).unwrap_or(&[]);
            let lookup_size = if patches.is_empty() { [1, 1] } else { [source.width, source.height] };
            let face_size = [face.metadata.width, face.metadata.height];
            for size in [face_size, lookup_size] {
                ensure!(size.iter().all(|v| *v > 0 && *v <= ctx.device.limits().max_texture_dimension_2d), "S3 source mask/occupancy exceeds adapter extent");
            }
            let bytes = |s: [u32; 2]| u64::from(s[0]) * u64::from(s[1]) * 4;
            let old = self.gpu_bytes();
            let growth = if need_face { bytes(face_size) } else { 0 } + if need_lookup { bytes(lookup_size) + 272 } else { 0 };
            pool.reserve_sidecars(old.checked_add(growth).ok_or_else(|| anyhow!("S3 sidecar budget overflow"))?)?;
            ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let create = |size: [u32; 2], format| ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("source-owned S3 sidecar"),
                size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
                mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let mask = need_face.then(|| {
                let t = create(face_size, wgpu::TextureFormat::Rgba8Unorm);
                write_f16(&ctx.queue, &t, face_size[0], face_size[1], &face.host, 4);
                t
            });
            let lookup = need_lookup.then(|| {
                let t = create(lookup_size, wgpu::TextureFormat::Rgba8Uint);
                let mut words = [[0u32; 4]; 17];
                words[0][0] = patches.len() as u32;
                for (out, patch) in words[1..].iter_mut().zip(patches) { *out = patch.source_rect; }
                let uniform = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("S3 source patch rectangles"), contents: bytemuck::cast_slice(&words), usage: wgpu::BufferUsages::UNIFORM });
                let pipeline = self.portrait.beauty.lookup_pass.as_ref().unwrap();
                let view = t.create_view(&Default::default());
                let bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                ] });
                let mut encoder = ctx.device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(pipeline); pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(lookup_size[0].div_ceil(8), lookup_size[1].div_ceil(8), 1);
                }
                ctx.queue.submit([encoder.finish()]);
                t
            });
            ctx.queue.submit([]);
            ctx.device.poll(wgpu::Maintain::Wait);
            let validation = pollster::block_on(ctx.device.pop_error_scope());
            let memory = pollster::block_on(ctx.device.pop_error_scope());
            let result = ctx.check().and_then(|_| {
                ensure!(validation.is_none() && memory.is_none(), "S3 sidecar upload failed: {validation:?} {memory:?}"); Ok(())
            });
            if let Err(error) = result {
                drop(mask); drop(lookup);
                pool.reserve_sidecars(old)?;
                return Err(error);
            }
            if let Some(mask) = mask { self.portrait.beauty.face = Some((self.portrait.revision, mask)); }
            if let Some(lookup) = lookup { self.portrait.beauty.lookup = Some((epoch.inpaint_revision, lookup)); }
            pool.reserve_sidecars(self.gpu_bytes())?;
        }
        Ok(BeautyFrame {
            mask: self.portrait.beauty.face.as_ref().unwrap().1.clone(),
            occupancy: self.portrait.beauty.lookup.as_ref().unwrap().1.clone(),
            repair_revision: epoch.inpaint_revision,
        })
    }
}
// Native InpaintLookup selects the last covering source rectangle, including at strength zero.
const LOOKUP: &str = r#"
struct Rects { header: vec4<u32>, rects: array<vec4<u32>, 16> }
@group(0) @binding(0) var<uniform> p: Rects;
@group(0) @binding(1) var output: texture_storage_2d<rgba8uint, write>;
@compute @workgroup_size(8, 8)
fn lookup(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(output)) { return; }
    var selected = 0u;
    for (var i = 0u; i < p.header.x; i++) {
        let r = p.rects[i];
        if all(id.xy >= r.xy) && all(id.xy - r.xy < r.zw) { selected = i + 1u; }
    }
    textureStore(output, vec2<i32>(id.xy), vec4<u32>(selected, 0u, 0u, 0u));
}
"#;
#[cfg(test)]
mod tests {
    #[test]
    fn occupancy_shader_validates_and_uniform_is_bounded() {
        let module = naga::front::wgsl::parse_str(super::LOOKUP).unwrap();
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap();
        assert!(std::mem::size_of::<[[u32; 4]; 17]>() <= 512);
    }
}
