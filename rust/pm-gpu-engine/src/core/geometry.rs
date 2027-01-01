use super::*;
use crate::{
    aux::repair::{
        AcceptedRepairs, CompositionResources, PreparedComposition, RepairCompositionPass,
        SourceGeometry,
    },
    passes::s1_geometry::{GeometryTexture, OpticalLutBinding, WarpKernel},
    sidecars::repair::RepairFrame,
    uniforms::geometry::GeometryParams,
};

/// Borrowed for one recording attempt. A retry replaces the batch and encoder.
pub(super) struct GeometryRecording<'a> {
    pub ctx: &'a GpuContext,
    pub pool: &'a mut TexturePool,
    pub graph: &'a mut RenderGraph,
    pub batch: &'a mut Batch,
    pub encoder: &'a mut wgpu::CommandEncoder,
    pub pending: &'a mut Vec<Pending>,
    pub stats: &'a mut GraphStats,
}

pub(super) struct GeometrySource<'a> {
    pub input: &'a wgpu::Texture,
    pub key: NodeKey,
    pub pyramid: &'a SourcePyramid,
}

pub(super) struct GeometryMaterials<'a> {
    pub geometry: &'a GeometryParams,
    pub warp: Option<GeometryTexture<'a>>,
    pub person: Option<GeometryTexture<'a>>,
    pub repair: Option<&'a RepairFrame>,
    pub repair_revision: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum GeometryTarget {
    DirectDisplay,
    Worker,
}

#[derive(Clone, Copy)]
pub(super) struct GeometryOutput {
    pub roi: NodeRoi,
    pub halo: u32,
    pub wide: bool,
    pub target: GeometryTarget,
}

impl GeometryOutput {
    fn expanded_size(self) -> [u32; 2] {
        [self.roi.width, self.roi.height].map(|v| v + 2 * self.halo)
    }
}

impl GeometrySource<'_> {
    fn node_key(
        &self,
        materials: &GeometryMaterials<'_>,
        output: GeometryOutput,
        optical_lut: Option<OpticalLutBinding<'_>>,
    ) -> NodeKey {
        NodeKey {
            node: NodeId::GeomWarp,
            upstream: self.key.fingerprint(),
            parameters: fingerprint(&(
                output.wide,
                GeometryPass::cache_key_with_fields_and_optical(
                    materials.geometry,
                    fingerprint(&self.pyramid.identity),
                    [self.input.width(), self.input.height()],
                    output.expanded_size(),
                    materials.warp,
                    materials.person,
                    optical_lut,
                    output.halo,
                    true,
                ),
            )),
            sidecars: fingerprint(&(
                materials.repair_revision,
                materials.repair.map(|r| r.strength.to_bits()),
                optical_lut.map(|o| (o.revision, o.content_hash)),
            )),
            roi: output.roi,
        }
    }
}

pub(super) struct GeometryFrame {
    pub core: wgpu::Texture,
    pub fields: wgpu::Texture,
    pub sampled: wgpu::Texture,
    pub key: NodeKey,
    pub coverage: Option<wgpu::Texture>,
}
impl CorePipeline {
    pub(super) fn geometry_frame(
        &mut self,
        recording: GeometryRecording<'_>,
        source: GeometrySource<'_>,
        materials: &GeometryMaterials<'_>,
        output: GeometryOutput,
    ) -> Result<GeometryFrame> {
        let GeometryRecording { ctx, pool, graph, batch, encoder, pending, stats } = recording;
        let GeometryMaterials { geometry, warp, person, repair, .. } = *materials;
        let GeometryOutput { roi, halo, wide, target } = output;
        let direct = target == GeometryTarget::DirectDisplay;
        let optical_lut = self.active_optical_lut.as_ref().map(|lut| lut.binding(&ctx.device));
        let kernel = WarpKernel::validate(warp, geometry.full_size)?;
        let size = [roi.width, roi.height];
        // Even a full output canvas can be a small native crop of a much larger
        // source. A placeholder must go through the bounded source-window reader.
        let windowed = source.key.roi.mip == 0
            && [source.input.width(), source.input.height()] != [source.key.roi.width, source.key.roi.height];
        let expanded = output.expanded_size();
        let key = source.node_key(materials, output, optical_lut);
        let GeometrySource { input, key: source_key, pyramid: source } = source;
        let cached = graph.cache.get(key);
        let fields = graph.cache.auxiliary(key, 0);
        let sampled = if halo > 0 {
            graph.cache.auxiliary(key, 1)
        } else {
            cached.clone()
        };
        let coverage =
            repair.and_then(|_| graph.cache.auxiliary(key, if halo > 0 { 2 } else { 1 }));
        if let (Some(core), Some(fields), Some(sampled)) = (cached, fields, sampled) {
            if repair.is_none() || coverage.is_some() {
                stats.hits += 1;
                return Ok(GeometryFrame {
                    core,
                    fields,
                    sampled,
                    key,
                    coverage,
                });
            }
        }
        // Only the worker may gather a large source window. A hit above needs no source reads.
        if direct
            && windowed
            && crate::core_resources::exceeds_direct_source_limit(
                source_key.roi.width,
                source_key.roi.height,
                ctx.device.limits().max_texture_dimension_2d,
            )
        {
            return Err(crate::DisplayRoiNotResident("display ROI geometry is not resident").into());
        }
        let windowed = windowed && !direct;
        let format = if wide {
            wgpu::TextureFormat::Rgba32Float
        } else {
            wgpu::TextureFormat::Rgba16Float
        };
        let pass = if wide {
            if self.geometry_f32.is_none() {
                pool.reserve_pipeline_asset_delta(GeometryPass::IMMUTABLE_ASSET_BYTES)?;
                let cache = ctx.pipeline_cache();
                let candidate = GeometryPass::new_for_format_cached(&ctx.device, format, cache);
                if let Err(e) = ctx.check() {
                    drop(candidate);
                    pool.rollback_pipeline_asset_delta(GeometryPass::IMMUTABLE_ASSET_BYTES);
                    return Err(e);
                }
                ctx.mark_pipeline_cache_dirty();
                self.geometry_f32 = Some(candidate);
            }
            self.geometry_f32.as_ref().unwrap()
        } else {
            &self.geometry
        };
        let protected = [NodeId::SourcePyramid];
        let scene = batch.acquire(ctx, pool, graph, expanded, format, &protected)?;
        let fields_all = batch.acquire(
            ctx,
            pool,
            graph,
            if repair.is_some() || windowed { expanded } else { size },
            wgpu::TextureFormat::Rgba32Float,
            &protected,
        )?;
        batch.reserve_buffers(pool, 44 * 4 + if repair.is_some() {
            std::mem::size_of::<crate::aux::repair::uniforms::CompositionParams>() as u64
        } else { 0 })?;
        if windowed {
            use crate::passes::s1_geometry::{source_bounds_gpu::{SourceBoundsGpu, SourceBoundsPipeline}, SourceWindowFactory, window::*};
            use crate::export::{SourceReader,product_renderer::{OriginalLinearReader,OriginalLinear16Reader}};
            let pass_owned = pass.clone();
            if self.window_bounds.is_none() {
                self.window_bounds = Some(ctx.with_validation_scope("S1 bounds", |device, _| {
                    SourceBoundsPipeline::new_cached(device, ctx.pipeline_cache())
                })?);
                ctx.mark_pipeline_cache_dirty();
            }
            let bounds = SourceBoundsGpu::from_pipeline(&ctx.device, self.window_bounds.as_ref().unwrap());
            let factory = SourceWindowFactory::from_cached(&ctx.device, pass_owned, bounds);
            let mut narrow=OriginalLinear16Reader::new(source);
            let mut wide=OriginalLinearReader::new(source);
            let reader:&mut dyn SourceReader=if input.format()==wgpu::TextureFormat::Rgba32Float {&mut wide} else {&mut narrow};
            let domain=GeometryWindowDomain { geometry:*geometry,
                render_origin:[roi.origin_x as i32-halo as i32,roi.origin_y as i32-halo as i32],
                render_extent:expanded,mip:WholeSourceMip {extent:[source.width,source.height],level:0} };
            let warp=warp.map(|r|GeometryWindowTexture::new(&ctx.device,r.texture,r.revision));
            let person=person.map(|r|GeometryWindowTexture::new(&ctx.device,r.texture,r.revision));
            let budget=SourceWindowBudget {resident_host_bytes:0,host_limit:u64::MAX};
            let stop=ctx.cancellation_flag();
            let mut trimmed = false;
            let binding=loop {
                match factory.preflight_pooled_with_optical(ctx,pool,domain,reader.descriptor(),warp,person,optical_lut,budget,&stop) {
                    Ok(binding)=>break binding,
                    Err(error)=> {
                        if !trimmed {
                            trimmed = true;
                            pool.trim(true);
                            continue;
                        }
                        if !graph.cache.evict_oldest(&protected, pool) {return Err(error);}
                    }
                }
            };
            loop {
                match factory.render_pooled_with_optical(ctx,pool,&binding,reader,
                    GeometryWindowTexture::new(&ctx.device,&scene,1),Some(GeometryWindowTexture::new(&ctx.device,&fields_all,1)),
                    warp,person,optical_lut,budget,&stop) {
                    Ok(())=>break,
                    Err(error)=> {
                        if !trimmed {
                            trimmed = true;
                            pool.trim(true);
                            continue;
                        }
                        if !graph.cache.evict_oldest(&protected, pool) {return Err(error);}
                    }
                }
            }
        } else if repair.is_some() {
            pass.encode_with_halo_fields_and_optical(
                &ctx.device,
                encoder,
                input,
                &scene,
                geometry,
                warp,
                person,
                optical_lut,
                halo,
                &fields_all,
            )?;
        } else {
            pass.encode_with_fields_and_optical(
                &ctx.device,
                encoder,
                input,
                &scene,
                geometry,
                warp,
                person,
                optical_lut,
                halo,
                Some(&fields_all),
            )?;
        }
        let (sampled, coverage) = if let Some(repair) = repair {
            let accepted = AcceptedRepairs::new(
                repair.epoch,
                repair
                    .bundle
                    .mapping_descriptor(repair.epoch.source_id, repair.epoch.inpaint_revision)?,
                &repair.bundle.bytes,
            )?;
            let prepared =
                PreparedComposition::with_rgba_coverage(&accepted, expanded, repair.strength)?;
            if self.repair.is_none() {
                pool.reserve_pipeline_asset_delta(48)?;
                let candidate =
                    RepairCompositionPass::with_rgba_coverage_cached(&ctx.device, ctx.pipeline_cache());
                if let Err(error) = ctx.check() {
                    drop(candidate);
                    pool.rollback_pipeline_asset_delta(48);
                    return Err(error);
                }
                ctx.mark_pipeline_cache_dirty();
                self.repair = Some(candidate);
            }
            let output = batch.acquire(
                ctx,
                pool,
                graph,
                expanded,
                wgpu::TextureFormat::Rgba32Float,
                &protected,
            )?;
            let coverage = batch.acquire(
                ctx,
                pool,
                graph,
                expanded,
                wgpu::TextureFormat::Rgba32Float,
                &protected,
            )?;
            self.repair.as_ref().unwrap().encode(
                &ctx.device,
                encoder,
                &prepared,
                repair.epoch,
                &CompositionResources {
                    scene: &scene,
                    geometry: SourceGeometry {
                        epoch: repair.epoch,
                        texture: &fields_all,
                    },
                    atlas: &repair.atlas,
                    metadata: &repair.metadata,
                    output: &output,
                    coverage: &coverage,
                },
                prepared.resource_plan().total_bytes,
            )?;
            stats.dispatches += 1;
            (
                output,
                Some(crop(
                    ctx, pool, graph, batch, encoder, &coverage, size, halo,
                )?),
            )
        } else {
            (scene, None)
        };
        // 222 must crop the already sampled halo rather than sample the group source twice.
        let core = if direct && halo != 0 && kernel == WarpKernel::Dense {
            // Preserve the full neighborhood for S2/S5, but emit the S1 core without a crop copy.
            let core = batch.acquire(ctx, pool, graph, size, format, &protected)?;
            batch.reserve_buffers(pool, 44 * 4)?;
            pass.encode_with_optical(
                &ctx.device,
                encoder,
                input,
                &core,
                geometry,
                warp,
                person,
                optical_lut,
            )?;
            stats.dispatches += 1;
            core
        } else {
            crop(ctx, pool, graph, batch, encoder, &sampled, size, halo)?
        };
        let fields = if repair.is_some() || windowed {
            crop(ctx, pool, graph, batch, encoder, &fields_all, size, halo)?
        } else {
            fields_all
        };
        let mut auxiliary = vec![fields.clone()];
        if halo > 0 {
            auxiliary.push(sampled.clone());
        }
        if let Some(c) = &coverage {
            auxiliary.push(c.clone());
        }
        pending.push(Pending {
            key,
            main: core.clone(),
            auxiliary,
        });
        stats.dispatches += 1;
        stats.dirty.insert(NodeId::GeomWarp);
        Ok(GeometryFrame {
            core,
            fields,
            sampled,
            key,
            coverage,
        })
    }
}
fn crop(
    ctx: &GpuContext,
    pool: &mut TexturePool,
    graph: &mut RenderGraph,
    batch: &mut Batch,
    encoder: &mut wgpu::CommandEncoder,
    input: &wgpu::Texture,
    size: [u32; 2],
    halo: u32,
) -> Result<wgpu::Texture> {
    if halo == 0 {
        return Ok(input.clone());
    }
    let output = batch.acquire(
        ctx,
        pool,
        graph,
        size,
        input.format(),
        &[NodeId::SourcePyramid],
    )?;
    encoder.copy_texture_to_texture(
        wgpu::TexelCopyTextureInfo {
            texture: input,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: halo,
                y: halo,
                z: 0,
            },
            aspect: wgpu::TextureAspect::All,
        },
        output.as_image_copy(),
        wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
    );
    Ok(output)
}
