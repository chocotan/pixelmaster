//! An exclusive borrow of the existing engine. No second pool, registry, source or graph.
use super::{Reservation, OriginalLinearReader, RasterReader};
use crate::{core_pipeline::CorePipeline, export::{SourceReader,portrait_checkpoint::{CheckpointLedger, CheckpointMemory}},
    lut_registry::LutRegistry, passes::s0_source_pyramid::SourcePyramid,
    revision_snapshot::GpuRevisionWitness, sidecars::SidecarStore, texture_pool::TexturePool,
    GpuContext, Inner, WgpuRenderEngine};
use anyhow::{anyhow, ensure, Context, Result};
use std::sync::Arc;

/// Only the real SourceBuild loader can create this proof. It owns a clone of the exact
/// sealed raster FD/reservation; an unrelated runtime reservation cannot become this token.
pub struct BoundedSourceOwner {content:(u64,u64,u64),reader:RasterReader}
impl BoundedSourceOwner {
    pub fn require(&self,witness:&GpuRevisionWitness,ledger:&Arc<dyn CheckpointLedger>)->Result<()> {
        ensure!(self.content==witness.source_content&&Arc::ptr_eq(self.reader.ledger(),ledger),
            "bounded original allocation/ledger differs from its actual owner");self.reader.verify()
    }
}
#[derive(Debug)]
pub struct ExportWorkError {
    /// Post-work state captured before releasing Inner; never a fresh external snapshot.
    pub witness: GpuRevisionWitness,
}
impl ExportWorkError {
    pub fn is_resource_failure(error: &anyhow::Error) -> bool {
        let root = error.root_cause().to_string();
        ["RAW global host budget exceeded", "RAW retained disk quota exceeded",
            "pyramid plus caller residents exceed 384MiB", "stream and caller residents exceed global 384MiB",
            "dominant plus caller residents exceed global 384 MiB", "consumer plus caller residents exceed 384MiB",
            "checkpoint + caller residents exceed global 384 MiB"].contains(&root.as_str())
            || pm_render_contract::gpu_budget::is_vram_budget_error_message(&root)
    }
    /// Called before releasing Inner; rejected failures never capture a replacement witness.
    pub fn capture(error: anyhow::Error, witness: impl FnOnce() -> GpuRevisionWitness) -> anyhow::Error {
        if Self::is_resource_failure(&error) { error.context(Self { witness: witness() }) }
        else { error }
    }
}
impl std::fmt::Display for ExportWorkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("bounded export post-work witness") }
}
pub struct ExportResourceBorrow<'a> {
    pub context: &'a GpuContext,
    pub pool: &'a mut TexturePool,
    pub registry: &'a mut LutRegistry,
    pub source: &'a SourcePyramid,
    pub assets: Option<[wgpu::Texture; 2]>,
    pub witness: GpuRevisionWitness,
    pub ledger: Arc<dyn CheckpointLedger>,
    pub(super) sidecars: &'a mut SidecarStore,
}
impl ExportResourceBorrow<'_> {
    pub fn original_reader(&self) -> OriginalLinearReader<'_> { OriginalLinearReader::new(self.source) }
    pub fn source_input_descriptor(&self,portrait:&crate::uniforms::portrait::PortraitParams,hdr:bool)->crate::export::SourceDescriptor {
        let active=crate::passes::portrait_beauty::composition::native_enabled(&portrait.beauty)||!portrait.skin.is_identity()||portrait.makeup.needs_wide_input();
        let coverage=self.sidecars.export_mask_banks().0.is_some_and(|(_,b)|b.iter().any(|v|*v>0));
        let repair=self.sidecars.repair_host().is_some_and(|b|!b.header.patches.is_empty());
        let wide=hdr||self.source.is_f32()||self.source.alpha_is_wide()||repair||(active&&coverage);
        let mut descriptor=self.original_reader().descriptor();
        if !wide {descriptor.element_type=pm_render_contract::ElementType::F16;}
        descriptor
    }
}
impl WgpuRenderEngine {
    /// A native F32 original stays in its actual quota-owned reader. The first export builds
    /// real GPU window mips. No CPU SourcePyramid proxy or full-source F32 host clone is made.
    pub fn load_bounded_source_reader(&self, pixels:RasterReader) -> Result<BoundedSourceOwner> {
        pixels.verify()?;pixels.descriptor().validate()?;
        let reader=Arc::new(std::sync::Mutex::new(Box::new(pixels.clone()) as Box<dyn SourceReader+Send>));
        let source=SourcePyramid::from_bounded_reader(reader)?;
        let owner=BoundedSourceOwner {content:source.content_identity(),reader:pixels};
        self.context.check()?;
        let mut inner=self.inner.try_lock().map_err(|e|anyhow!("GPU source resources unavailable: {e}"))?;
        let Inner {pool,sidecars,..}=&mut *inner;
        sidecars.reset(source.identity,pool)?;
        inner.before_gingiva = None;
        inner.replace_source(source);
        inner.trim_preview_cache(&self.context.device);
        Ok(owner)
    }
    /// Borrows SAME inner pool/Core LUT registry/sidecars. The caller finishes NN work first.
    /// Guards inside `render` use their captured witness + external publication/cancel token;
    /// calling an engine method that locks `inner` from this callback would deadlock.
    pub fn with_export_resources<R>(&self, ledger: Arc<dyn CheckpointLedger>,
        render: impl FnOnce(ExportResourceBorrow<'_>) -> Result<R>) -> Result<R> {
        self.context.check()?;
        let mut inner = self.inner.try_lock().map_err(|e| anyhow!("GPU export resources unavailable: {e}"))?;
        let Inner { source, pool, core, sidecars, graph, staging, retouch_atlases, .. } = &mut *inner;
        let source = source.as_mut().context("bounded export requires a loaded source")?;
        let _witness_host=Reservation::new(ledger.clone(),CheckpointMemory {host_bytes:graph.cache.len()as u64*std::mem::size_of::<crate::graph::node::NodeKey>()as u64,..Default::default()})?;
        let witness = GpuRevisionWitness {source_content:source.content_identity(),
            sidecars:sidecars.revision_witness(), graph_keys:graph.cache.accepted_keys()};
        graph.clear(pool);
        if let Some(core) = core.as_mut() {
            core.clear(pool);
        }
        // Preview-only source mips (84–168 MiB on 33MP RAW) and retouch atlases are unused by
        // bounded export, which reads full-res windows directly; release them before the 384 MiB check.
        source.release_mips(pool);
        retouch_atlases.clear();
        sidecars.trim(pool)?;
        staging.trim();
        pool.reserve_staging(0)?;
        pool.trim(true);
        self.context.device.poll(wgpu::Maintain::Wait);
        pool.confirm_allocations();
        let source: &SourcePyramid = &*source;
        if core.is_none() {
            let previous = pool.pipeline_asset_bytes();
            pool.reserve_pipeline_assets(previous + CorePipeline::IMMUTABLE_ASSET_BYTES)?;
            match CorePipeline::new_cached(&self.context.device, self.context.pipeline_cache()).and_then(|core| {self.context.check()?; Ok(core)}) {
                Ok(candidate) => *core = Some(candidate),
                Err(error) => {pool.reserve_pipeline_assets(previous)?; return Err(error);}
            }
        }
        let (face, (_, semantics)) = sidecars.export_mask_banks();
        let repair = sidecars.repair_host();
        // Native retained host is charged exactly here; SDK must not charge these same
        // allocations again. Independent decoded-original/runtime owners remain charged.
        // Installed F32 sources are either the no-proxy typed FD loader above, or RAW
        // publication's ReplayReader/AmountReader retaining its real source_host_bytes lease.
        // Their source host allocations are already owned; unrelated runtime bytes never offset
        // an F16 source, whose native allocation is charged once here.
        let source_host=if source.is_f32(){0}else{source.retained_host_bytes()};
        let _retained = Reservation::new(ledger.clone(), CheckpointMemory {
            host_bytes:source_host+semantics.len()as u64+sidecars.export_extra_host_bytes(source)
                +face.as_ref().map_or(0,|(_,b)|b.len()as u64)+repair.as_ref().map_or(0,|b|b.bytes.len()as u64),
            ..Default::default()
        })?;
        let (registry, assets) = core.as_mut().unwrap().export_registry();
        // No fallible work follows this callback: it may have atomically committed a file.
        let outcome = match render(ExportResourceBorrow {context:&self.context,pool,registry,source,assets,witness,ledger,sidecars}) {
            Ok(value) => Ok(value),
            Err(error) => Err(ExportWorkError::capture(error, || GpuRevisionWitness {
                source_content: source.content_identity(), sidecars: sidecars.revision_witness(),
                graph_keys: graph.cache.accepted_keys(),
            })),
        };
        // Retain only preview-sized idle resources, never at the expense of a tight export or retry.
        staging.trim();
        let _ = pool.reserve_staging(0);
        pool.trim(outcome.is_err() || pool.should_defer_preview_mips());
        self.context.device.poll(wgpu::Maintain::Wait);
        pool.confirm_allocations();
        outcome
    }
}
