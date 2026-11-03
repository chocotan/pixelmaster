//! Product-facing Halide renderer used by the Tauri app after the U7 cutover.
//!
//! This facade owns product source/sidecar loading and adjusted preview/export on the
//! sealed Halide worker. The retired wgpu/WGSL path has been deleted.

use crate::{
    backend_selection::{resolve_explicit_worker, resolve_product_worker},
    linear_to_srgb, AdjustParams, CurvePreset, DecodedImage, Frame, HalideAiArtifact,
    HalideBackend, HalideEngine, HalideParameterSnapshot, PreparedAiInput, ResolvedHalideWorker,
    SourceEncoding,
};
use anyhow::{bail, Context, Result};
use pm_render_contract::{
    build_inpaint_bundle, AiDiscardReason, AiTransform, ElementType, GpuIdentity, MappingDescriptor,
    MappingRole, RenderExtent, RenderRegion, RevisionSnapshot, SealedMemfd, SealedTensorBundle,
    SidecarKind, SidecarRevisions,
    AOT_PIPELINE_REVISION, MAX_INPAINT_PATCH_EDGE, MAX_INPAINT_PATCHES, MAX_PREVIEW_HEIGHT, MAX_PREVIEW_PIXELS, MAX_PREVIEW_WIDTH,
    RENDER_SCHEMA_REVISION,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

/// Default product export core-tile edge.
///
/// Each tile must fit the preview envelope because export tiles are validated through
/// `RenderExtent::preview`. 4096×4096 stays under `MAX_PREVIEW_PIXELS` and keeps the
/// worker device footprint bounded for 100MP canvases. CPU cores are capped at
/// 1024 by the shared chooser to keep each request within the export deadline.
pub const PRODUCT_EXPORT_TILE_EDGE: u32 = 4_096;

fn inpaint_tiles(source_width: u32, source_height: u32, patches: &[([u32; 4], &[u8])]) -> Result<Vec<([u32; 4], Vec<u8>)>> {
    let mut count = 0u64;
    for &(rect, rgba) in patches {
        let [x, y, width, height] = rect;
        anyhow::ensure!(width > 0 && height > 0 && u64::from(x) + u64::from(width) <= u64::from(source_width)
            && u64::from(y) + u64::from(height) <= u64::from(source_height), "repair patch is outside its source");
        anyhow::ensure!(u64::from(width) * u64::from(height) * 4 == rgba.len() as u64, "repair patch byte length mismatch");
        count += u64::from(width.div_ceil(MAX_INPAINT_PATCH_EDGE)) * u64::from(height.div_ceil(MAX_INPAINT_PATCH_EDGE));
    }
    anyhow::ensure!(count <= MAX_INPAINT_PATCHES as u64, "repair needs {count} tiles; maximum is {MAX_INPAINT_PATCHES}");
    let mut tiles = Vec::with_capacity(count as usize);
    for &([x, y, width, height], rgba) in patches {
        for top in (0..height).step_by(MAX_INPAINT_PATCH_EDGE as usize) {
            for left in (0..width).step_by(MAX_INPAINT_PATCH_EDGE as usize) {
                let w = (width - left).min(MAX_INPAINT_PATCH_EDGE);
                let h = (height - top).min(MAX_INPAINT_PATCH_EDGE);
                let mut bytes = Vec::with_capacity((w * h * 4) as usize);
                for row in top..top + h {
                    let start = ((row as usize * width as usize) + left as usize) * 4;
                    bytes.extend_from_slice(&rgba[start..start + w as usize * 4]);
                }
                tiles.push(([x + left, y + top, w, h], bytes));
            }
        }
    }
    Ok(tiles)
}

#[derive(Debug, Clone)]
struct CurveState {
    channels: [Vec<(f32, f32)>; 4],
}

impl Default for CurveState {
    fn default() -> Self {
        Self {
            channels: std::array::from_fn(|_| vec![(0.0, 0.0), (1.0, 1.0)]),
        }
    }
}

#[derive(Debug, Clone)]
struct ActiveSource {
    source_id: u64,
    source_revision: u64,
    width: u32,
    height: u32,
    /// Immutable host RGBA-f16, shared by render snapshots and AI ROI reads.
    /// Cloning a source must not copy the full RAW on every slider update.
    pixels_f16: Arc<[u8]>,
    encoding: SourceEncoding,
}

#[derive(Debug, Clone)]
struct PendingSource {
    source: ActiveSource,
    next_source_id: u64,
}

/// Product Halide owner for preview/export after U7.
pub struct ProductHalideEngine {
    engine: HalideEngine,
    backend: HalideBackend,
    backend_identity: GpuIdentity,
    source_transition: RwLock<()>,
    render_transaction: Mutex<()>,
    source: Mutex<Option<ActiveSource>>,
    pending_source: Mutex<Option<PendingSource>>,
    curves: Mutex<CurveState>,
    local_curves: Mutex<[CurveState; crate::LOCAL_ADJUSTMENT_RECORDS]>,
    local_hsl: Mutex<Option<[f32; crate::LOCAL_HSL_BANK_LEN]>>,
    face_mask: Mutex<Option<(u32, u32)>>,
    local_mask: Mutex<Option<(u32, u32, u16)>>,
    custom_mask: Mutex<Option<(u32, u32, u16)>>,
    geometry: Mutex<Option<(u32, Vec<u8>)>>,
    inpaint: Mutex<Option<(u64, Vec<u8>, MappingDescriptor)>>,
    automatic_inpaint: Mutex<Vec<([u32; 4], Vec<u8>, bool)>>,
    next_source_id: AtomicU64,
    next_generation: AtomicU64,
    next_params_revision: AtomicU64,
    next_curve_revision: AtomicU64,
    next_local_curve_revision: AtomicU64,
    next_local_hsl_revision: AtomicU64,
    next_custom_revision: AtomicU64,
    next_face_revision: AtomicU64,
    next_local_revision: AtomicU64,
    next_geometry_revision: AtomicU64,
    next_inpaint_revision: AtomicU64,
    next_ai_revision: AtomicU64,
    accepted_curve_revision: AtomicU64,
    accepted_local_curve_revision: AtomicU64,
    accepted_local_hsl_revision: AtomicU64,
    accepted_custom_revision: AtomicU64,
    accepted_face_revision: AtomicU64,
    accepted_local_revision: AtomicU64,
    accepted_geometry_revision: AtomicU64,
    accepted_inpaint_revision: AtomicU64,
}

impl ProductHalideEngine {
    pub fn spawn(worker_path: impl AsRef<Path>) -> Result<Self> {
        Self::spawn_resolved(resolve_explicit_worker(worker_path.as_ref(), None)?)
    }

    pub fn spawn_with_backend(
        worker_path: impl AsRef<Path>,
        backend: HalideBackend,
    ) -> Result<Self> {
        Self::spawn_resolved(resolve_explicit_worker(
            worker_path.as_ref(),
            Some(backend),
        )?)
    }

    pub fn spawn_resolved(worker: ResolvedHalideWorker) -> Result<Self> {
        let ResolvedHalideWorker {
            backend,
            identity,
            executable,
            ..
        } = worker;
        Ok(Self {
            engine: HalideEngine::spawn_pinned_for_backend(executable, backend)?,
            backend,
            backend_identity: identity,
            source_transition: RwLock::new(()),
            render_transaction: Mutex::new(()),
            source: Mutex::new(None),
            pending_source: Mutex::new(None),
            curves: Mutex::new(CurveState::default()),
            local_curves: Mutex::new(std::array::from_fn(|_| CurveState::default())),
            local_hsl: Mutex::new(None),
            face_mask: Mutex::new(None),
            local_mask: Mutex::new(None),
            custom_mask: Mutex::new(None),
            geometry: Mutex::new(None),
            inpaint: Mutex::new(None),
            automatic_inpaint: Mutex::new(Vec::new()),
            next_source_id: AtomicU64::new(1),
            next_generation: AtomicU64::new(1),
            next_params_revision: AtomicU64::new(1),
            next_curve_revision: AtomicU64::new(1),
            next_local_curve_revision: AtomicU64::new(1),
            next_local_hsl_revision: AtomicU64::new(1),
            next_custom_revision: AtomicU64::new(1),
            next_face_revision: AtomicU64::new(1),
            next_local_revision: AtomicU64::new(1),
            next_geometry_revision: AtomicU64::new(1),
            next_inpaint_revision: AtomicU64::new(1),
            next_ai_revision: AtomicU64::new(1),
            accepted_curve_revision: AtomicU64::new(0),
            accepted_local_curve_revision: AtomicU64::new(0),
            accepted_local_hsl_revision: AtomicU64::new(0),
            accepted_custom_revision: AtomicU64::new(0),
            accepted_face_revision: AtomicU64::new(0),
            accepted_local_revision: AtomicU64::new(0),
            accepted_geometry_revision: AtomicU64::new(0),
            accepted_inpaint_revision: AtomicU64::new(0),
        })
    }

    pub fn resolve_worker() -> Result<ResolvedHalideWorker> {
        resolve_product_worker()
    }

    pub fn resolve_worker_path() -> Result<PathBuf> {
        Ok(Self::resolve_worker()?.path)
    }

    pub const fn backend(&self) -> HalideBackend {
        self.backend
    }

    pub fn backend_identity(&self) -> &GpuIdentity {
        &self.backend_identity
    }

    pub fn load_source(&self, decoded: &DecodedImage) -> Result<()> {
        // Serialize photo replacement so source IDs cannot be published out of order
        // when multiple Tauri commands race to open a photo.
        let _transition = self
            .source_transition
            .write()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        if self
            .pending_source
            .lock()
            .map_err(|_| anyhow::anyhow!("product pending source lock is poisoned"))?
            .is_some()
        {
            bail!("pending initial source recovery requires explicit renderer retry");
        }
        let source_id = self.next_source_id.load(Ordering::Relaxed);
        let next_source_id = source_id
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("product source identity space exhausted"))?;
        let source_revision = 1;
        let baseline = RevisionSnapshot {
            source_id,
            source_revision,
            source_analysis_revision: 1,
            ai_revision: 0,
            geometry_revision: 0,
            curve_revision: 0,
            sidecars: SidecarRevisions::default(),
            schema_revision: RENDER_SCHEMA_REVISION,
            aot_revision: AOT_PIPELINE_REVISION,
            params_revision: 1,
            generation: 1,
        };
        let candidate = ActiveSource {
            source_id,
            source_revision,
            width: decoded.width,
            height: decoded.height,
            pixels_f16: Arc::from(decoded.pixels_f16.as_slice()),
            encoding: decoded.encoding,
        };
        if let Err(error) = self.engine.load_decoded_source(decoded, baseline) {
            let retained_pending = self
                .source
                .lock()
                .expect("product halide source lock")
                .is_none()
                && self.engine.state()? == pm_render_contract::RendererState::Unavailable
                && self.engine.active_snapshot()? == Some(baseline);
            if retained_pending {
                *self
                    .pending_source
                    .lock()
                    .map_err(|_| anyhow::anyhow!("product pending source lock is poisoned"))? =
                    Some(PendingSource {
                        source: candidate,
                        next_source_id,
                    });
            }
            return Err(error);
        }
        self.publish_source(candidate, next_source_id)?;
        Ok(())
    }

    /// Retry a terminal renderer failure and publish a retained initial source
    /// only after the lower replay contract becomes Ready.
    pub fn explicit_retry_renderer(&self) -> Result<()> {
        let _transition = self
            .source_transition
            .write()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        self.engine.explicit_retry()?;
        let mut pending_guard = self
            .pending_source
            .lock()
            .map_err(|_| anyhow::anyhow!("product pending source lock is poisoned"))?;
        if let Some(pending) = pending_guard.as_ref() {
            let active = self
                .engine
                .active_snapshot()?
                .context("explicit retry did not restore the pending source snapshot")?;
            if active.source_id != pending.source.source_id
                || active.source_revision != pending.source.source_revision
            {
                bail!("explicit retry restored a different source identity");
            }
        }
        let pending = pending_guard.take();
        drop(pending_guard);
        if let Some(pending) = pending {
            self.publish_source(pending.source, pending.next_source_id)?;
        }
        Ok(())
    }

    fn publish_source(&self, source: ActiveSource, next_source_id: u64) -> Result<()> {
        self.next_source_id.store(next_source_id, Ordering::Relaxed);
        *self.source.lock().expect("product halide source lock") = Some(source);
        *self.curves.lock().expect("product halide curve lock") = CurveState::default();
        *self
            .local_curves
            .lock()
            .expect("product halide local curve lock") =
            std::array::from_fn(|_| CurveState::default());
        *self
            .local_hsl
            .lock()
            .expect("product halide local HSL lock") = None;
        *self.face_mask.lock().expect("product halide face lock") = None;
        *self.local_mask.lock().expect("product halide local lock") = None;
        *self
            .custom_mask
            .lock()
            .expect("product halide custom mask lock") = None;
        *self.geometry.lock().expect("product halide geometry lock") = None;
        *self.inpaint.lock().expect("product halide inpaint lock") = None;
        self.automatic_inpaint.lock().expect("automatic inpaint lock").clear();
        self.next_generation.store(2, Ordering::Relaxed);
        self.next_params_revision.store(2, Ordering::Relaxed);
        self.next_curve_revision.store(1, Ordering::Relaxed);
        self.next_local_curve_revision.store(1, Ordering::Relaxed);
        self.next_local_hsl_revision.store(1, Ordering::Relaxed);
        self.next_custom_revision.store(1, Ordering::Relaxed);
        self.next_face_revision.store(1, Ordering::Relaxed);
        self.next_local_revision.store(1, Ordering::Relaxed);
        self.next_geometry_revision.store(1, Ordering::Relaxed);
        self.next_inpaint_revision.store(1, Ordering::Relaxed);
        self.accepted_curve_revision.store(0, Ordering::Relaxed);
        self.accepted_local_curve_revision
            .store(0, Ordering::Relaxed);
        self.accepted_local_hsl_revision.store(0, Ordering::Relaxed);
        self.accepted_custom_revision.store(0, Ordering::Relaxed);
        self.accepted_face_revision.store(0, Ordering::Relaxed);
        self.accepted_local_revision.store(0, Ordering::Relaxed);
        self.accepted_geometry_revision.store(0, Ordering::Relaxed);
        self.accepted_inpaint_revision.store(0, Ordering::Relaxed);
        // A missing Curve cache is the native identity LUT. The first explicit
        // curve edit publishes revision 1, so source replacement has no
        // fallible post-source sidecar step.
        Ok(())
    }

    pub fn source_size(&self) -> Option<(u32, u32)> {
        let _transition = self
            .source_transition
            .read()
            .expect("product source transition lock");
        self.source
            .lock()
            .expect("product halide source lock")
            .as_ref()
            .map(|source| (source.width, source.height))
    }

    /// Exact host-side source identity currently owned by the product facade.
    pub fn source_identity(&self) -> Option<(u64, u64)> {
        let _transition = self
            .source_transition
            .read()
            .expect("product source transition lock");
        self.source
            .lock()
            .expect("product halide source lock")
            .as_ref()
            .map(|source| (source.source_id, source.source_revision))
    }

    /// PID of the currently retained worker process.
    pub fn worker_pid(&self) -> Result<u32> {
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        self.engine.worker_pid()
    }

    /// Last frame/source snapshot accepted by the worker lifecycle.
    pub fn active_snapshot(&self) -> Result<Option<RevisionSnapshot>> {
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        self.engine.active_snapshot()
    }

    /// Current renderer lifecycle state.
    pub fn renderer_state(&self) -> Result<pm_render_contract::RendererState> {
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        self.engine.state()
    }

    /// Product path does not materialize GPU mips; report the full-resolution level count.
    pub fn mip_count(&self) -> u32 {
        let Some((width, height)) = self.source_size() else {
            return 0;
        };
        let mut levels = 1u32;
        let mut dim = width.max(height);
        while dim > 1 {
            dim >>= 1;
            levels = levels.saturating_add(1);
        }
        levels
    }

    pub fn set_curve(&self, preset: CurvePreset) -> Result<()> {
        let pts: &[(f32, f32)] = match preset {
            CurvePreset::Linear => &[(0.0, 0.0), (1.0, 1.0)],
            CurvePreset::SCurve => &[
                (0.0, 0.0),
                (0.25, 0.18),
                (0.5, 0.5),
                (0.75, 0.82),
                (1.0, 1.0),
            ],
            CurvePreset::Fade => &[(0.0, 0.06), (0.5, 0.52), (1.0, 0.94)],
        };
        self.set_curve_points(0, pts)
    }

    pub fn get_curve_points(&self, channel: u8) -> Vec<(f32, f32)> {
        let _transition = self
            .source_transition
            .read()
            .expect("product source transition lock");
        self.curves
            .lock()
            .expect("product halide curve lock")
            .channels[(channel as usize).min(3)]
        .clone()
    }
    pub fn local_curve_points_snapshot(&self)->Result<Vec<(u8,[Vec<(f32,f32)>;4])>> {
        let _transition=self.source_transition.read().map_err(|_|anyhow::anyhow!("product source transition lock poisoned"))?;
        let curves=self.local_curves.lock().map_err(|_|anyhow::anyhow!("product local curve lock poisoned"))?;
        Ok(curves.iter().enumerate().filter(|(_,state)|state.channels.iter().any(|points|points.as_slice()!=[(0.0,0.0),(1.0,1.0)]))
            .map(|(index,state)|(index as u8,state.channels.clone())).collect())
    }

    /// Read an unadjusted source ROI from the retained host RGBA-f16 buffer.
    /// Linear sources are encoded to display sRGB before RGB8 quantization so
    /// LaMa keeps its existing input contract without the legacy wgpu engine.
    pub fn read_source_roi_rgb8(
        &self,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<image::RgbImage> {
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        anyhow::ensure!(width > 0 && height > 0, "empty source ROI");
        anyhow::ensure!(
            x <= source.width
                && y <= source.height
                && width <= source.width - x
                && height <= source.height - y,
            "source ROI out of bounds"
        );
        let expected = usize::try_from(u64::from(source.width) * u64::from(source.height) * 8)
            .context("source byte length overflow")?;
        anyhow::ensure!(
            source.pixels_f16.len() == expected,
            "retained source buffer length does not match extent"
        );
        let linear = matches!(source.encoding, SourceEncoding::LinearSrgb);
        let mut output = image::RgbImage::new(width, height);
        let row_stride =
            usize::try_from(u64::from(source.width) * 8).context("source row stride overflow")?;
        for row in 0..height as usize {
            for column in 0..width as usize {
                let offset = (y as usize + row) * row_stride + (x as usize + column) * 8;
                let mut rgb = [0u8; 3];
                for (channel, output) in rgb.iter_mut().enumerate() {
                    let mut value = half::f16::from_le_bytes([
                        source.pixels_f16[offset + channel * 2],
                        source.pixels_f16[offset + channel * 2 + 1],
                    ])
                    .to_f32()
                    .clamp(0.0, 1.0);
                    if linear {
                        value = linear_to_srgb(value);
                    }
                    *output = (value * 255.0).round() as u8;
                }
                output.put_pixel(column as u32, row as u32, image::Rgb(rgb));
            }
        }
        Ok(output)
    }

    pub fn source_rgb_statistics(
        &self,
        region: pm_render_contract::SourceRgbStatisticsRegion,
    ) -> Result<pm_render_contract::SourceRgbStatistics> {
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render_transaction = self
            .render_transaction
            .lock()
            .map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        if let pm_render_contract::SourceRgbStatisticsRegion::SourceRoi {
            x,
            y,
            width,
            height,
        } = region
        {
            anyhow::ensure!(
                x <= source.width
                    && y <= source.height
                    && width <= source.width - x
                    && height <= source.height - y,
                "source RGB statistics ROI is outside the active source"
            );
        }
        let active = self
            .engine
            .active_snapshot()?
            .context("source RGB statistics require an active worker snapshot")?;
        anyhow::ensure!(
            active.source_id == source.source_id
                && active.source_revision == source.source_revision,
            "source RGB statistics active snapshot does not match the product source"
        );
        self.engine.source_rgb_statistics(active, region)
    }

    pub fn set_curve_points(&self, channel: u8, points: &[(f32, f32)]) -> Result<()> {
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render_transaction = self
            .render_transaction
            .lock()
            .map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let mut curves = self
            .curves
            .lock()
            .expect("product halide curve lock")
            .clone();
        let mut pts = points.to_vec();
        pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        if pts.len() < 2 {
            pts = vec![(0.0, 0.0), (1.0, 1.0)];
        }
        curves.channels[(channel as usize).min(3)] = pts;
        let revision = self.publish_curve_sidecar(&curves)?;
        *self.curves.lock().expect("product halide curve lock") = curves;
        self.accepted_curve_revision
            .store(revision, Ordering::Release);
        Ok(())
    }

    pub fn set_local_curve_points(
        &self,
        record: u8,
        channel: u8,
        points: &[(f32, f32)],
    ) -> Result<()> {
        if record as usize >= crate::LOCAL_ADJUSTMENT_RECORDS || channel >= 4 {
            bail!("local curve record or channel is outside its bounded contract");
        }
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render_transaction = self
            .render_transaction
            .lock()
            .map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let mut bank = self
            .local_curves
            .lock()
            .expect("product local curve lock")
            .clone();
        bank[record as usize].channels[channel as usize] = normalized_curve_points(points);
        let revision = self.publish_local_curve_sidecar(&bank)?;
        *self.local_curves.lock().expect("product local curve lock") = bank;
        self.accepted_local_curve_revision
            .store(revision, Ordering::Release);
        Ok(())
    }

    pub fn set_custom_mask_document(&self,document:pm_render_contract::CustomMaskDocument,diagnostic_slot:Option<u8>)->Result<Option<pm_render_contract::ReadOnlyMapping>> {
        self.set_custom_mask_document_for_crop(document,diagnostic_slot,None)
    }
    pub fn set_custom_mask_document_for_crop(&self,document:pm_render_contract::CustomMaskDocument,diagnostic_slot:Option<u8>,crop:Option<crate::crop::CropSettings>)->Result<Option<pm_render_contract::ReadOnlyMapping>> {
        let _transition=self.source_transition.read().map_err(|_|anyhow::anyhow!("product source transition lock poisoned"))?;
        let _render=self.render_transaction.lock().map_err(|_|anyhow::anyhow!("product render transaction lock poisoned"))?;
        let source=self.source.lock().map_err(|_|anyhow::anyhow!("product source lock poisoned"))?.clone().context("no Halide source loaded")?;
        let revision=self.next_custom_revision.fetch_add(1,Ordering::Relaxed);
        let diagnostic_transform=if let (Some(_),Some(crop))=(diagnostic_slot,crop) {
            let frame=crop.frame(crate::crop::SourceSize {width:source.width,height:source.height}).map_err(|e|anyhow::anyhow!(e))?;
            let (width,height)=frame.fit(1024,1024).map_err(|e|anyhow::anyhow!(e))?;
            let [a,b,c,d,e,f]=frame.halide_affine();
            Some(pm_render_contract::AiTransform {identity:revision,output_width:width,output_height:height,
                source_from_output:[a/width as f32,b/height as f32,c,d/width as f32,e/height as f32,f]})
        } else {None};
        let request=pm_render_contract::CustomMaskRequest {source_id:source.source_id,source_revision:source.source_revision,
            mask_revision:revision,source_width:source.width,source_height:source.height,diagnostic_slot,document,diagnostic_transform};
        request.validate()?;
        let extent=request.proxy_extent();let revision=request.mask_revision;
        let overlay=self.engine.set_custom_mask_document(request)?;
        *self.custom_mask.lock().map_err(|_|anyhow::anyhow!("product custom mask lock poisoned"))?=Some((extent.width,extent.height,8));
        self.accepted_custom_revision.store(revision,Ordering::Release);
        Ok(overlay)
    }

    pub fn set_custom_mask_bank(
        &self,
        width: u32,
        height: u32,
        channels: u16,
        data: &[u8],
    ) -> Result<()> {
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render_transaction = self
            .render_transaction
            .lock()
            .map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        anyhow::ensure!(
            (1..=8).contains(&channels),
            "custom mask channels must be 1..8"
        );
        let expected = usize::try_from(u64::from(width) * u64::from(height) * u64::from(channels))?;
        anyhow::ensure!(
            width > 0 && height > 0 && data.len() == expected,
            "custom mask bank does not match its extent"
        );
        let revision = self.next_custom_revision.fetch_add(1, Ordering::Relaxed);
        let descriptor = MappingDescriptor::tight(
            MappingRole::Sidecar,
            ElementType::U8,
            width,
            height,
            channels,
            source.source_id,
            revision,
        )?;
        let mapping = SealedMemfd::create("pm-product-custom-mask", descriptor, data)?;
        self.engine
            .load_sidecar(SidecarKind::CustomMask, mapping, source.source_revision)?;
        *self.custom_mask.lock().expect("product custom mask lock") =
            Some((width, height, channels));
        self.accepted_custom_revision
            .store(revision, Ordering::Release);
        Ok(())
    }

    pub fn set_face_mask_rgba(&self, width: u32, height: u32, rgba: &[u8]) -> Result<()> {
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render_transaction = self
            .render_transaction
            .lock()
            .map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        let expected = usize::try_from(u64::from(width) * u64::from(height) * 4)?;
        if rgba.len() != expected {
            bail!("face mask RGBA length does not match its extent");
        }
        let revision = self.next_face_revision.fetch_add(1, Ordering::Relaxed);
        let descriptor = MappingDescriptor::tight(
            MappingRole::Sidecar,
            ElementType::U8,
            width,
            height,
            4,
            source.source_id,
            revision,
        )?;
        let mapping = SealedMemfd::create("pm-product-face-mask", descriptor, rgba)?;
        self.engine
            .load_sidecar(SidecarKind::FaceMask, mapping, source.source_revision)?;
        *self.face_mask.lock().expect("product halide face lock") = Some((width, height));
        self.accepted_face_revision
            .store(revision, Ordering::Release);
        Ok(())
    }

    pub fn clear_face_mask(&self) -> Result<()> {
        // Empty 1x1 transparent mask is strict identity for portrait composition.
        self.set_face_mask_rgba(1, 1, &[0, 0, 0, 0])
    }

    pub fn set_geometry_anchors(&self, faces: &[[[f32; 4]; 64]]) -> Result<()> {
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render_transaction = self
            .render_transaction
            .lock()
            .map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        // Geometry sidecar is a flat F32 table of [ox,oy,tx,ty] anchors.
        // Product currently packs up to 8 faces * 64 anchors.
        let mut values =
            Vec::with_capacity(faces.len().saturating_mul(64).saturating_mul(4).max(4));
        if faces.is_empty() {
            // Keep a single identity anchor so the Geometry domain stays loadable.
            values.extend_from_slice(&[0.0f32, 0.0, 0.0, 0.0]);
        } else {
            for face in faces.iter().take(8) {
                for anchor in face.iter() {
                    values.extend_from_slice(anchor);
                }
            }
        }
        let width = u32::try_from(values.len() / 4).context("geometry anchor count overflow")?;
        if width == 0 {
            bail!("geometry sidecar must contain at least one anchor");
        }
        let bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let revision = self.next_geometry_revision.fetch_add(1, Ordering::Relaxed);
        let descriptor = MappingDescriptor::tight(
            MappingRole::Sidecar,
            ElementType::F32,
            width,
            1,
            4,
            source.source_id,
            revision,
        )?;
        let mapping = SealedMemfd::create("pm-product-geometry", descriptor, &bytes)?;
        self.engine
            .load_sidecar(SidecarKind::Geometry, mapping, source.source_revision)?;
        *self.geometry.lock().expect("product halide geometry lock") = Some((width, bytes));
        self.accepted_geometry_revision
            .store(revision, Ordering::Release);
        Ok(())
    }

    pub fn set_local_mask(&self, width: u32, height: u32, mask: &[u8]) -> Result<()> {
        self.set_local_mask_bank(width, height, 1, mask)
    }

    pub fn set_local_mask_bank(
        &self,
        width: u32,
        height: u32,
        channels: u16,
        mask: &[u8],
    ) -> Result<()> {
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render_transaction = self
            .render_transaction
            .lock()
            .map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        let expected = usize::try_from(u64::from(width) * u64::from(height) * u64::from(channels))?;
        if channels != 1 && channels != 20 && channels != 48 && channels != 68
            || mask.len() != expected
        {
            bail!("local mask bank layout does not match its extent");
        }
        let revision = self.next_local_revision.fetch_add(1, Ordering::Relaxed);
        let descriptor = MappingDescriptor::tight(
            MappingRole::Sidecar,
            ElementType::U8,
            width,
            height,
            channels,
            source.source_id,
            revision,
        )?;
        let mapping = SealedMemfd::create("pm-product-local-mask", descriptor, mask)?;
        self.engine
            .load_sidecar(SidecarKind::LocalTone, mapping, source.source_revision)?;
        *self.local_mask.lock().expect("product halide local lock") =
            Some((width, height, channels));
        self.accepted_local_revision
            .store(revision, Ordering::Release);
        Ok(())
    }

    /// Return a sealed, cumulative RGBA8 patch without publishing it.
    pub fn remove_patch(&self, operation: &pm_render_contract::RemoveOperation) -> Result<pm_render_contract::ReadOnlyMapping> {
        let _transition = self.source_transition.read().map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _transaction = self.render_transaction.lock().map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        self.validate_remove_source(operation)?;
        self.engine.remove_patch(operation)
    }

    pub fn repair_state(&self)->Result<(u64,u64,u64)>{
        let _transition=self.source_transition.read().map_err(|_|anyhow::anyhow!("source transition lock poisoned"))?;
        let(id,revision)=self.source_identity().context("no active source")?;
        Ok((id,revision,self.accepted_inpaint_revision.load(Ordering::Acquire)))
    }

    /// Reserve a monotonically increasing AI revision and return the active
    /// source analysis revision. The caller must use the returned revision for
    /// both the auxiliary mask and the AI transaction.
    pub fn next_ai_revisions(&self) -> Result<(u64, u64, u64)> {
        let _transition = self.source_transition.read().map_err(|_| anyhow::anyhow!("source transition lock poisoned"))?;
        let snapshot = self.engine.active_snapshot()?.context("AI transaction requires an active source")?;
        let revision = self.next_ai_revision.fetch_add(1, Ordering::Relaxed);
        Ok((snapshot.source_analysis_revision, revision, revision))
    }

    /// Attach unrotated integer Bayer to the exact developed linear source.
    pub fn load_bayer(&self, source_id: u64, source_revision: u64, raw: &crate::raw::BayerRaw, crop: [u32; 4]) -> Result<pm_render_contract::BayerMetadata> {
        let _transition = self.source_transition.read().map_err(|_| anyhow::anyhow!("source transition lock poisoned"))?;
        let _transaction = self.render_transaction.lock().map_err(|_| anyhow::anyhow!("render transaction lock poisoned"))?;
        let source = self.source.lock().map_err(|_| anyhow::anyhow!("product source lock poisoned"))?;
        let source = source.as_ref().context("Bayer requires a developed original")?;
        anyhow::ensure!((source.source_id, source.source_revision) == (source_id, source_revision), "Bayer acquisition belongs to a stale source");
        anyhow::ensure!(source.encoding == SourceEncoding::LinearSrgb, "Bayer requires a LibRaw linear original");
        anyhow::ensure!([source.width, source.height] == [crop[2], crop[3]], "Bayer crop must match the developed original");
        self.engine.load_bayer(source_id, source_revision, raw, crop)
    }

    /// Check source identity under the same transition lock used to prepare the tile.
    pub fn prepare_bayer_tile(&self, source_id: u64, source_revision: u64, source_analysis_revision: u64, tensor_revision: u64, ai_revision: u64, transform: AiTransform) -> Result<PreparedAiInput> {
        let _transition = self.source_transition.read().map_err(|_| anyhow::anyhow!("source transition lock poisoned"))?;
        let _transaction = self.render_transaction.lock().map_err(|_| anyhow::anyhow!("render transaction lock poisoned"))?;
        let source = self.source.lock().map_err(|_| anyhow::anyhow!("product source lock poisoned"))?;
        let source = source.as_ref().context("Bayer requires a developed original")?;
        anyhow::ensure!((source.source_id, source.source_revision) == (source_id, source_revision), "Bayer job belongs to a stale source");
        self.engine.prepare_ai_input(pm_render_contract::TensorModel::RawNindBayer, source_analysis_revision, tensor_revision, ai_revision, ai_revision, transform)
    }

    /// Load the single channel mask consumed by the worker's LaMa input
    /// preparation. It is a sidecar so the worker can reject stale masks
    /// before it renders the source ROI.
    pub fn load_ai_mask(&self, width: u32, height: u32, bytes: &[u8], revision: u64) -> Result<()> {
        let _transition = self.source_transition.read().map_err(|_| anyhow::anyhow!("source transition lock poisoned"))?;
        let source = self.source.lock().map_err(|_| anyhow::anyhow!("product source lock poisoned"))?.clone().context("AI mask requires an active source")?;
        anyhow::ensure!(revision != 0, "AI mask revision must be non-zero");
        anyhow::ensure!(width > 0 && height > 0, "AI mask extent must be non-zero");
        anyhow::ensure!(u64::from(width) * u64::from(height) == bytes.len() as u64, "AI mask byte length does not match its extent");
        let descriptor = MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U8, width, height, 1, source.source_id, revision)?;
        let mapping = SealedMemfd::create("pm-product-ai-mask", descriptor, bytes)?;
        self.engine.load_sidecar(SidecarKind::AiMask, mapping, source.source_revision)
    }

    pub fn prepare_ai_input(&self, model: pm_render_contract::TensorModel, source_analysis_revision: u64, tensor_revision: u64, ai_revision: u64, auxiliary_revision: u64, transform: AiTransform) -> Result<PreparedAiInput> {
        let _transition = self.source_transition.read().map_err(|_| anyhow::anyhow!("source transition lock poisoned"))?;
        let _transaction = self.render_transaction.lock().map_err(|_| anyhow::anyhow!("product render transaction lock poisoned"))?;
        self.engine.prepare_ai_input(model, source_analysis_revision, tensor_revision, ai_revision, auxiliary_revision, transform)
    }

    pub fn postprocess_ai_output(&self, transaction: pm_render_contract::AiTransaction, output: SealedTensorBundle) -> Result<HalideAiArtifact> {
        let _transition = self.source_transition.read().map_err(|_| anyhow::anyhow!("source transition lock poisoned"))?;
        self.engine.postprocess_ai_output(transaction, output)
    }

    pub fn cancel_ai_transaction(&self, transaction: pm_render_contract::AiTransaction, reason: AiDiscardReason) -> Result<()> {
        let _transition = self.source_transition.read().map_err(|_| anyhow::anyhow!("source transition lock poisoned"))?;
        self.engine.cancel_ai_transaction(transaction, reason)
    }

    /// Publish a user-requested LaMa repair independently of portrait retouch
    /// strength. Check the inference source and repair cache atomically with
    /// publication, even if the source changed after postprocessing.
    pub fn append_ai_inpaint_patch(&self, transaction: &pm_render_contract::AiTransaction, inpaint_revision: u64, rect: [u32; 4], rgba: &[u8]) -> Result<u64> {
        let _transition = self.source_transition.read().map_err(|_| anyhow::anyhow!("source transition lock poisoned"))?;
        let _transaction = self.render_transaction.lock().map_err(|_| anyhow::anyhow!("product render transaction lock poisoned"))?;
        let source = self.source.lock().map_err(|_| anyhow::anyhow!("product source lock poisoned"))?.clone().context("AI patch requires an active source")?;
        let snapshot = self.engine.active_snapshot()?.context("AI patch requires an active source")?;
        anyhow::ensure!(
            transaction.model == pm_render_contract::TensorModel::Lama
                && transaction.source_id == source.source_id
                && transaction.source_revision == source.source_revision
                && transaction.source_analysis_revision == snapshot.source_analysis_revision
                && inpaint_revision == self.accepted_inpaint_revision.load(Ordering::Acquire),
            "LaMa source or accepted repair cache is stale"
        );
        anyhow::ensure!(
            transaction.transform.output_width == rect[2]
                && transaction.transform.output_height == rect[3]
                && transaction.transform.source_from_output == [1.0, 0.0, rect[0] as f32, 0.0, 1.0, rect[1] as f32],
            "LaMa patch does not match its source ROI"
        );
        anyhow::ensure!(
            rect[2] > 0
                && rect[3] > 0
                && u64::from(rect[0]) + u64::from(rect[2]) <= u64::from(source.width)
                && u64::from(rect[1]) + u64::from(rect[3]) <= u64::from(source.height),
            "AI patch is outside its source"
        );
        anyhow::ensure!(u64::from(rect[2]) * u64::from(rect[3]) * 4 == rgba.len() as u64, "AI patch byte length does not match its extent");
        let old = self.inpaint.lock().map_err(|_| anyhow::anyhow!("product inpaint lock poisoned"))?.clone();
        let mut patches = Vec::new();
        let mut manual_flags = 0u16;
        if let Some((_, bytes, descriptor)) = old {
            anyhow::ensure!(
                descriptor.source_id == source.source_id,
                "AI patch cache does not match the active source"
            );
            let header = pm_render_contract::validate_inpaint_bundle(descriptor, &bytes)?;
            anyhow::ensure!(
                header.source_width == source.width
                    && header.source_height == source.height
                    && header.source_revision == source.source_revision,
                "AI patch cache does not match the active source"
            );
            for (index, patch) in header.patches.into_iter().enumerate() {
                for kept in subtract_repair_rect(patch.source_rect, rect) {
                    let [ax, ay, _, _] = patch.atlas_rect;
                    let mut kept_rgba = Vec::with_capacity(kept[2] as usize * kept[3] as usize * 4);
                    for row in 0..kept[3] {
                        let atlas_y = u64::from(ay)
                            + u64::from(kept[1] - patch.source_rect[1])
                            + u64::from(row);
                        let atlas_x = u64::from(ax) + u64::from(kept[0] - patch.source_rect[0]);
                        let offset = (atlas_y
                            .checked_mul(u64::from(descriptor.width))
                            .and_then(|value| value.checked_add(atlas_x))
                            .and_then(|value| value.checked_mul(4))
                            .and_then(|value| usize::try_from(value).ok()))
                            .context("invalid repair atlas row")?;
                        let row_bytes = usize::try_from(u64::from(kept[2]) * 4)
                            .context("invalid repair atlas row")?;
                        let end = offset.checked_add(row_bytes).context("invalid repair atlas row")?;
                        kept_rgba.extend_from_slice(bytes.get(offset..end).context("invalid repair atlas row")?);
                    }
                    anyhow::ensure!(patches.len() < 16, "Remove exceeds patch capacity");
                    if header.manual_flags & (1 << index) != 0 { manual_flags |= 1 << patches.len(); }
                    patches.push((kept, kept_rgba));
                }
            }
        }
        anyhow::ensure!(patches.len() < 16, "Remove exceeds patch capacity");
        manual_flags |= 1 << patches.len();
        patches.push((rect, rgba.to_vec()));
        let borrowed = patches.iter().map(|(patch_rect, patch_rgba)| (*patch_rect, patch_rgba.as_slice())).collect::<Vec<_>>();
        self.set_inpaint_patches_locked_with_flags(&source, &borrowed, manual_flags)?;
        Ok(self.accepted_inpaint_revision.load(Ordering::Acquire))
    }

    /// Scores use the same accepted repaired source as patch evaluation. The
    /// bridge ranks these 48 values and persists the selected source offset.
    pub fn remove_scores(&self, operation: &pm_render_contract::RemoveOperation) -> Result<[f32;48]> {
        let _transition = self.source_transition.read().map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _transaction = self.render_transaction.lock().map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        self.validate_remove_source(operation)?;
        self.engine.remove_scores(operation)
    }

    pub fn remove_diagnostics(&self, width: u32, height: u32, sensitivity: u8, input: Option<&[u8]>) -> Result<Vec<u8>> {
        let _transition=self.source_transition.read().map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _transaction=self.render_transaction.lock().map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source=self.source.lock().map_err(|_| anyhow::anyhow!("product source lock is poisoned"))?.clone().context("Remove diagnostics require a source")?;
        let operation=pm_render_contract::RemoveDiagnostic { source_id: source.source_id, source_revision: source.source_revision,
            inpaint_revision: self.accepted_inpaint_revision.load(Ordering::Acquire),width,height,sensitivity,visualize: input.is_some() };
        let result=self.engine.remove_diagnostics(&operation,input)?;
        Ok(result.as_slice().to_vec())
    }

    fn validate_remove_source(&self, operation: &pm_render_contract::RemoveOperation) -> Result<ActiveSource> {
        let source = self.source.lock().map_err(|_| anyhow::anyhow!("product source lock is poisoned"))?.clone().context("Remove requires a source")?;
        if (operation.source_id,operation.source_revision) != (source.source_id,source.source_revision)
            || operation.inpaint_revision != self.accepted_inpaint_revision.load(Ordering::Acquire) {
            bail!("Remove source or accepted repair cache is stale");
        }
        operation.validate_source(source.width,source.height)?;
        Ok(source)
    }

    /// Evaluate and publish once under the source/renderer transaction. Existing
    /// AI repairs survive; only rectangles covered by the cumulative new patch
    /// are trimmed. Any budget or worker failure leaves the accepted cache intact.
    pub fn apply_remove_operation(&self, operation: &pm_render_contract::RemoveOperation) -> Result<u64> {
        let _transition = self.source_transition.read().map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _transaction = self.render_transaction.lock().map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source = self.validate_remove_source(operation)?;
        let old = self.inpaint.lock().map_err(|_| anyhow::anyhow!("product inpaint lock is poisoned"))?.clone();
        let mut patches = Vec::new();
        let mut manual_flags=0u16;
        if let Some((_, bytes, descriptor)) = old {
            anyhow::ensure!(
                descriptor.source_id == source.source_id,
                "Remove patch cache does not match the active source"
            );
            let header = pm_render_contract::validate_inpaint_bundle(descriptor,&bytes)?;
            for (index,patch) in header.patches.into_iter().enumerate() {
                for rect in subtract_repair_rect(patch.source_rect,operation.rect) {
                    let [ax,ay,_,_] = patch.atlas_rect;
                    let mut rgba = Vec::with_capacity(rect[2] as usize*rect[3] as usize*4);
                    for row in 0..rect[3] {
                        let offset = ((ay+rect[1]-patch.source_rect[1]+row) as usize*descriptor.width as usize
                            +(ax+rect[0]-patch.source_rect[0]) as usize)*4;
                        rgba.extend_from_slice(bytes.get(offset..offset+rect[2] as usize*4).context("invalid repair atlas row")?);
                    }
                    if patches.len()>=16 {bail!("Remove exceeds patch capacity");}
                    if header.manual_flags&(1<<index)!=0{manual_flags|=1<<patches.len();}
                    patches.push((rect,rgba));
                }
            }
        }
        if patches.len() >= 16 { bail!("Remove exceeds the 16 patch cache budget"); }
        let mapping = self.engine.remove_patch(operation)?;
        manual_flags|=1<<patches.len();
        patches.push((operation.rect,mapping.as_slice().to_vec()));
        let borrowed = patches.iter().map(|(rect,rgba)| (*rect,rgba.as_slice())).collect::<Vec<_>>();
        self.set_inpaint_patches_locked_with_flags(&source,&borrowed,manual_flags)?;
        Ok(self.accepted_inpaint_revision.load(Ordering::Acquire))
    }

    /// Snapshot the accepted repair atlas as source-coordinate tiles, retaining
    /// the manual bit for each patch so a document replay can roll back losslessly.
    pub fn inpaint_patches_snapshot(&self) -> Result<Vec<([u32; 4], Vec<u8>, bool)>> {
        let _transition = self.source_transition.read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render_transaction = self.render_transaction.lock()
            .map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source = self.source.lock().map_err(|_| anyhow::anyhow!("product source lock is poisoned"))?
            .clone().context("no Halide source loaded")?;
        self.inpaint_snapshot_locked(&source)
    }

    fn inpaint_snapshot_locked(&self, source: &ActiveSource) -> Result<Vec<([u32; 4], Vec<u8>, bool)>> {
        let Some((_, bytes, descriptor)) = self.inpaint.lock()
            .map_err(|_| anyhow::anyhow!("product inpaint lock is poisoned"))?.clone() else {
            return Ok(Vec::new());
        };
        anyhow::ensure!(descriptor.source_id == source.source_id, "repair cache belongs to another source");
        let header = pm_render_contract::validate_inpaint_bundle(descriptor, &bytes)?;
        anyhow::ensure!(header.source_width == source.width && header.source_height == source.height
            && header.source_revision == source.source_revision, "repair cache source identity is stale");
        let mut patches = Vec::with_capacity(header.patches.len());
        for (index, patch) in header.patches.into_iter().enumerate() {
            let [ax, ay, _, _] = patch.atlas_rect;
            let mut rgba = Vec::with_capacity(patch.source_rect[2] as usize * patch.source_rect[3] as usize * 4);
            for row in 0..patch.source_rect[3] {
                let offset = (u64::from(ay + row) * u64::from(descriptor.width) + u64::from(ax)) * 4;
                let row_bytes = usize::try_from(u64::from(patch.source_rect[2]) * 4)?;
                let start = usize::try_from(offset)?;
                rgba.extend_from_slice(bytes.get(start..start + row_bytes).context("repair atlas row is truncated")?);
            }
            patches.push((patch.source_rect, rgba, header.manual_flags & (1 << index) != 0));
        }
        Ok(patches)
    }

    /// Keep the untrimmed automatic base independently of cumulative manual ROIs.
    pub fn replace_automatic_inpaint_patches(&self, patches: &[([u32;4], &[u8])]) -> Result<()> {
        let _transition=self.source_transition.read().map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render=self.render_transaction.lock().map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source=self.source.lock().map_err(|_| anyhow::anyhow!("product source lock is poisoned"))?.clone().context("no Halide source loaded")?;
        let automatic=patches.iter().map(|(rect,bytes)| (*rect,bytes.to_vec(),false)).collect::<Vec<_>>();
        let mut composed=automatic.clone();
        composed.extend(self.inpaint_snapshot_locked(&source)?.into_iter().filter(|(_,_,manual)| *manual));
        anyhow::ensure!(composed.len()<=16,"automatic/manual repair cache exceeds capacity");
        let borrowed=composed.iter().map(|(rect,bytes,_)| (*rect,bytes.as_slice())).collect::<Vec<_>>();
        let mut flags=0;
        for (index,(_,_,manual)) in composed.iter().enumerate() { if *manual { flags|=1<<index; } }
        let mut base=self.automatic_inpaint.lock().map_err(|_| anyhow::anyhow!("automatic inpaint lock poisoned"))?;
        self.set_inpaint_patches_locked_with_flags(&source,&borrowed,flags)?;
        *base=automatic;
        Ok(())
    }

    pub fn automatic_inpaint_patches_snapshot(&self) -> Result<Vec<([u32;4],Vec<u8>,bool)>> {
        let _transition=self.source_transition.read().map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        Ok(self.automatic_inpaint.lock().map_err(|_| anyhow::anyhow!("automatic inpaint lock poisoned"))?.clone())
    }

    /// Atomically replace the accepted repair cache with source-coordinate tiles.
    pub fn replace_inpaint_patches(&self, patches: &[([u32; 4], Vec<u8>, bool)]) -> Result<()> {
        let _transition = self.source_transition.read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render_transaction = self.render_transaction.lock()
            .map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source = self.source.lock().map_err(|_| anyhow::anyhow!("product source lock is poisoned"))?
            .clone().context("no Halide source loaded")?;
        anyhow::ensure!(patches.len() <= 16, "Remove exceeds the 16 patch cache budget");
        let borrowed = patches.iter().map(|(rect, rgba, _)| (*rect, rgba.as_slice())).collect::<Vec<_>>();
        let mut manual_flags = 0u16;
        for (index, (_, _, manual)) in patches.iter().enumerate() {
            if *manual { manual_flags |= 1 << index; }
        }
        self.set_inpaint_patches_locked_with_flags(&source, &borrowed, manual_flags)
    }

    pub fn set_inpaint_patches(&self, patches: &[([u32; 4], &[u8])]) -> Result<()> {
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render_transaction = self
            .render_transaction
            .lock()
            .map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        self.set_inpaint_patches_locked(&source,patches)
    }

    fn set_inpaint_patches_locked(&self, source: &ActiveSource, patches: &[([u32;4], &[u8])]) -> Result<()> {
        self.set_inpaint_patches_locked_with_flags(source,patches,0)
    }

    fn set_inpaint_patches_locked_with_flags(&self, source: &ActiveSource, patches: &[([u32;4], &[u8])],manual_flags:u16) -> Result<()> {
        let built = if patches.is_empty() {
            build_inpaint_bundle(source.width, source.height, source.source_revision, &[])?
        } else {
            let tiles = inpaint_tiles(source.width, source.height, patches)?;
            let owned = tiles
                .iter()
                .map(|(rect, rgba)| pm_render_contract::InpaintBundlePatch {
                    source_rect: *rect,
                    rgba,
                })
                .collect::<Vec<_>>();
            let mut tiled_flags = 0u16;
            let mut tile_index = 0usize;
            for (patch_index, (rect, _)) in patches.iter().enumerate() {
                let tile_count = usize::try_from(rect[2].div_ceil(MAX_INPAINT_PATCH_EDGE))?
                    .checked_mul(usize::try_from(rect[3].div_ceil(MAX_INPAINT_PATCH_EDGE))?)
                    .context("inpaint tile count overflow")?;
                if manual_flags & (1u16 << patch_index) != 0 {
                    for index in tile_index..tile_index + tile_count {
                        tiled_flags |= 1u16 << index;
                    }
                }
                tile_index = tile_index
                    .checked_add(tile_count)
                    .context("inpaint tile count overflow")?;
            }
            anyhow::ensure!(tile_index == tiles.len(), "inpaint tile ownership is inconsistent");
            pm_render_contract::build_inpaint_bundle_with_flags(
                source.width,
                source.height,
                source.source_revision,
                &owned,
                tiled_flags,
            )?
        };
        let revision = self.next_inpaint_revision.fetch_add(1, Ordering::Relaxed);
        let descriptor = built.mapping_descriptor(source.source_id, revision)?;
        let mapping = SealedMemfd::create("pm-product-inpaint", descriptor, &built.bytes)?;
        self.engine
            .load_sidecar(SidecarKind::Inpaint, mapping, source.source_revision)?;
        *self.inpaint.lock().expect("product halide inpaint lock") =
            Some((revision, built.bytes, descriptor));
        self.accepted_inpaint_revision
            .store(revision, Ordering::Release);
        Ok(())
    }

    pub fn render_rgba(&self, out_w: u32, out_h: u32, params: &AdjustParams) -> Result<Frame> {
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render_transaction = self
            .render_transaction
            .lock()
            .map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        // Full-source requests always go through the tiled export owner so 100MP
        // canvases never attempt a single preview-envelope-sized export region.
        if out_w == source.width && out_h == source.height {
            return self.export_rgba_with_tile_edge_locked(params, PRODUCT_EXPORT_TILE_EDGE);
        }
        let extent = RenderExtent::preview(out_w, out_h)
            .context("requested preview extent exceeds product envelope")?;
        self.ensure_local_hsl_sidecar(params)?;
        let snapshot = self.next_snapshot(&source)?;
        let sidecars = self.current_sidecars(&source, &snapshot)?;
        let parameters = HalideParameterSnapshot::new(snapshot.params_revision, *params, sidecars)?
            .with_crop_source(source.width, source.height)?;
        let started = std::time::Instant::now();
        let mapping = self
            .engine
            .request_adjusted_frame(snapshot, extent, parameters)?;
        let rgba = mapping.as_slice().to_vec();
        Ok(Frame {
            rgba,
            width: out_w,
            height: out_h,
            gpu_ms: started.elapsed().as_secs_f64() * 1000.0,
            mip: 0,
        })
    }

    pub fn output_size(&self, params: &AdjustParams) -> Result<(u32, u32)> {
        let (width, height) = self.source_size().context("no source loaded")?;
        Ok(params.crop.frame(crate::crop::SourceSize { width, height })
            .map_err(anyhow::Error::msg)?.native_size())
    }

    /// Adjusted render of an output-space region at native resolution (1:1).
    /// Used for the zoomed canvas overlay; the rect must fit the preview envelope.
    pub fn render_region_rgba(
        &self,
        origin_x: u32,
        origin_y: u32,
        out_w: u32,
        out_h: u32,
        params: &AdjustParams,
    ) -> Result<Frame> {
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render_transaction = self
            .render_transaction
            .lock()
            .map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        let extent = RenderExtent::preview(out_w, out_h)
            .context("requested region extent exceeds product envelope")?;
        let (canvas_w, canvas_h) = params.crop
            .frame(crate::crop::SourceSize { width: source.width, height: source.height })
            .map_err(anyhow::Error::msg)?.native_size();
        let region = RenderRegion::export_tile(
            extent,
            origin_x,
            origin_y,
            canvas_w,
            canvas_h,
            0,
        )
        .context("requested region outside source canvas")?;
        self.ensure_local_hsl_sidecar(params)?;
        let params_revision = self.next_params_revision.fetch_add(1, Ordering::Relaxed);
        let generation = self.next_generation.fetch_add(1, Ordering::Relaxed);
        let snapshot = self.snapshot_template(&source, params_revision, generation)?;
        let sidecars = self.current_sidecars(&source, &snapshot)?;
        let parameters = HalideParameterSnapshot::new(params_revision, *params, sidecars)?
            .with_crop_source(source.width, source.height)?;
        let started = std::time::Instant::now();
        let mapping = if origin_x == 0 && origin_y == 0 && out_w == canvas_w && out_h == canvas_h {
            self.engine.request_adjusted_frame(snapshot, extent, parameters)?
        } else {
            self.engine
                .request_adjusted_export_region(snapshot, region, parameters)?
        };
        let rgba = mapping.as_slice().to_vec();
        Ok(Frame {
            rgba,
            width: out_w,
            height: out_h,
            gpu_ms: started.elapsed().as_secs_f64() * 1000.0,
            mip: 0,
        })
    }

    /// Full-source adjusted export using bounded export tiles.
    pub fn export_rgba(&self, params: &AdjustParams) -> Result<Frame> {
        self.export_rgba_with_tile_edge(params, PRODUCT_EXPORT_TILE_EDGE)
    }
    pub fn export_hdr_rgba(&self,params:&AdjustParams)->Result<crate::hdr::HdrFrame> {
        anyhow::ensure!(params.hdr_enabled,"HDR export requires HDR enabled");
        let _transition=self.source_transition.read().map_err(|_|anyhow::anyhow!("product source transition lock poisoned"))?;
        let _render=self.render_transaction.lock().map_err(|_|anyhow::anyhow!("product render transaction lock poisoned"))?;
        let frame=self.export_bytes_with_tile_edge_locked(params,1024,true)?;
        crate::hdr::HdrFrame::from_render_bytes(frame.width,frame.height,&frame.rgba,params.hdr_max_ev)
    }

    /// Full-source adjusted export with an explicit core-tile edge (test/product).
    pub fn export_rgba_with_tile_edge(
        &self,
        params: &AdjustParams,
        tile_edge: u32,
    ) -> Result<Frame> {
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let _render_transaction = self
            .render_transaction
            .lock()
            .map_err(|_| anyhow::anyhow!("product render transaction lock is poisoned"))?;
        self.export_rgba_with_tile_edge_locked(params, tile_edge)
    }

    fn export_rgba_with_tile_edge_locked(
        &self,
        params: &AdjustParams,
        tile_edge: u32,
    ) -> Result<Frame> {
        self.export_bytes_with_tile_edge_locked(params,tile_edge,false)
    }
    fn export_bytes_with_tile_edge_locked(&self,params:&AdjustParams,tile_edge:u32,hdr:bool)->Result<Frame> {
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        let (canvas_w, canvas_h) = params.crop
            .frame(crate::crop::SourceSize { width: source.width, height: source.height })
            .map_err(anyhow::Error::msg)?.native_size();
        let (tile_w, tile_h) = choose_export_tile_size(canvas_w, canvas_h, tile_edge, self.backend)?;
        let bytes_per_pixel=if hdr {16u64} else {4};
        let byte_len = usize::try_from(u64::from(canvas_w) * u64::from(canvas_h) * bytes_per_pixel)
            .context("export RGBA byte length overflow")?;
        let mut rgba = vec![0u8; byte_len];
        let row_stride =
            usize::try_from(u64::from(canvas_w) * bytes_per_pixel).context("export row stride overflow")?;

        // One parameter block identity for the whole export. Each tile advances only
        // generation so equal-revision content stays byte-identical.
        let params_revision = self.next_params_revision.fetch_add(1, Ordering::Relaxed);
        self.ensure_local_hsl_sidecar(params)?;
        let base_snapshot = self.snapshot_template(&source, params_revision, 0)?;
        let sidecars = self.current_sidecars(&source, &base_snapshot)?;
        let parameters = HalideParameterSnapshot::new(params_revision, *params, sidecars)?
            .with_crop_source(source.width, source.height)?;
        let parameters=if hdr {parameters.with_hdr_export()?} else {parameters};

        let started = std::time::Instant::now();
        let mut origin_y = 0u32;
        while origin_y < canvas_h {
            let core_h = tile_h.min(canvas_h - origin_y);
            let mut origin_x = 0u32;
            while origin_x < canvas_w {
                let core_w = tile_w.min(canvas_w - origin_x);
                let extent = RenderExtent::preview(core_w, core_h).with_context(|| {
                    format!(
                        "export tile {core_w}x{core_h} exceeds preview envelope at origin ({origin_x},{origin_y})"
                    )
                })?;
                let region =
                    RenderRegion::export_tile(extent, origin_x, origin_y, canvas_w, canvas_h, 0)?;
                let generation = self.next_generation.fetch_add(1, Ordering::Relaxed);
                let snapshot = self.snapshot_template(&source, params_revision, generation)?;
                let mapping = self
                    .engine
                    .request_adjusted_export_region(snapshot, region, parameters)?;
                let tile = mapping.as_slice();
                let expected = usize::try_from(u64::from(core_w) * u64::from(core_h) * bytes_per_pixel)
                    .context("export tile byte length overflow")?;
                if tile.len() != expected {
                    bail!(
                        "export tile mapping length mismatch: got {} want {expected}",
                        tile.len()
                    );
                }
                let tile_row_bytes = usize::try_from(u64::from(core_w) * bytes_per_pixel)
                    .context("export tile row bytes overflow")?;
                for row in 0..core_h as usize {
                    let src_off = row * tile_row_bytes;
                    let dst_off = (origin_y as usize + row) * row_stride + origin_x as usize * bytes_per_pixel as usize;
                    rgba[dst_off..dst_off + tile_row_bytes]
                        .copy_from_slice(&tile[src_off..src_off + tile_row_bytes]);
                }
                origin_x = origin_x
                    .checked_add(core_w)
                    .context("export tile origin_x overflow")?;
            }
            origin_y = origin_y
                .checked_add(core_h)
                .context("export tile origin_y overflow")?;
        }

        Ok(Frame {
            rgba,
            width: canvas_w,
            height: canvas_h,
            gpu_ms: started.elapsed().as_secs_f64() * 1000.0,
            mip: 0,
        })
    }

    /// Describe the product export tile grid without rendering.
    pub fn export_tile_plan(&self, tile_edge: u32) -> Result<ProductExportTilePlan> {
        let _transition = self
            .source_transition
            .read()
            .map_err(|_| anyhow::anyhow!("product source transition lock is poisoned"))?;
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        let (tile_w, tile_h) = choose_export_tile_size(source.width, source.height, tile_edge, self.backend)?;
        let tiles_x = source.width.div_ceil(tile_w);
        let tiles_y = source.height.div_ceil(tile_h);
        let tile_count = u64::from(tiles_x)
            .checked_mul(u64::from(tiles_y))
            .context("export tile count overflow")?;
        let max_tile_pixels = u64::from(tile_w) * u64::from(tile_h);
        let max_tile_rgba_bytes = max_tile_pixels
            .checked_mul(4)
            .context("export tile rgba bytes overflow")?;
        Ok(ProductExportTilePlan {
            canvas_width: source.width,
            canvas_height: source.height,
            canvas_pixels: u64::from(source.width) * u64::from(source.height),
            tile_width: tile_w,
            tile_height: tile_h,
            tiles_x,
            tiles_y,
            tile_count,
            max_tile_pixels,
            max_tile_rgba_bytes,
        })
    }

    fn publish_local_curve_sidecar(
        &self,
        curves: &[CurveState; crate::LOCAL_ADJUSTMENT_RECORDS],
    ) -> Result<u64> {
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        let mut values = Vec::with_capacity(crate::LOCAL_CURVE_FLOATS);
        for curve in curves {
            values.extend(curve_lut(curve, crate::LOCAL_CURVE_SAMPLES));
        }
        let bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let revision = self
            .next_local_curve_revision
            .fetch_add(1, Ordering::Relaxed);
        let descriptor = MappingDescriptor::tight(
            MappingRole::Sidecar,
            ElementType::F32,
            crate::LOCAL_CURVE_SAMPLES as u32,
            crate::LOCAL_ADJUSTMENT_RECORDS as u32,
            4,
            source.source_id,
            revision,
        )?;
        let mapping = SealedMemfd::create("pm-product-local-curve", descriptor, &bytes)?;
        self.engine
            .load_sidecar(SidecarKind::LocalCurve, mapping, source.source_revision)?;
        Ok(revision)
    }

    fn ensure_local_hsl_sidecar(&self, params: &AdjustParams) -> Result<()> {
        let mut current = self.local_hsl.lock().expect("product local HSL lock");
        let unchanged = current.as_ref().is_some_and(|old| {
            old.iter()
                .zip(params.lt_hsl_bank.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        });
        if unchanged {
            return Ok(());
        }
        if current.is_none()
            && params
                .lt_hsl_bank
                .iter()
                .all(|value| value.abs() <= f32::EPSILON)
        {
            *current = Some(params.lt_hsl_bank);
            return Ok(());
        }
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        let bytes = params
            .lt_hsl_bank
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let revision = self.next_local_hsl_revision.fetch_add(1, Ordering::Relaxed);
        let descriptor = MappingDescriptor::tight(
            MappingRole::Sidecar,
            ElementType::F32,
            24,
            crate::LOCAL_ADJUSTMENT_RECORDS as u32,
            1,
            source.source_id,
            revision,
        )?;
        let mapping = SealedMemfd::create("pm-product-local-hsl", descriptor, &bytes)?;
        self.engine
            .load_sidecar(SidecarKind::LocalHsl, mapping, source.source_revision)?;
        *current = Some(params.lt_hsl_bank);
        self.accepted_local_hsl_revision
            .store(revision, Ordering::Release);
        Ok(())
    }
    fn publish_curve_sidecar(&self, curves: &CurveState) -> Result<u64> {
        let source = self
            .source
            .lock()
            .expect("product halide source lock")
            .clone()
            .context("no Halide source loaded")?;
        let values = curve_lut(curves, 256);
        let bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let revision = self.next_curve_revision.fetch_add(1, Ordering::Relaxed);
        let descriptor = MappingDescriptor::tight(
            MappingRole::Sidecar,
            ElementType::F32,
            256,
            1,
            4,
            source.source_id,
            revision,
        )?;
        let mapping = SealedMemfd::create("pm-product-curve", descriptor, &bytes)?;
        self.engine
            .load_sidecar(SidecarKind::Curve, mapping, source.source_revision)?;
        Ok(revision)
    }

    fn current_sidecars(
        &self,
        source: &ActiveSource,
        snapshot: &RevisionSnapshot,
    ) -> Result<Vec<(SidecarKind, MappingDescriptor)>> {
        let mut sidecars = Vec::new();
        if snapshot.sidecars.geometry != 0 {
            if let Some((width, _)) = self
                .geometry
                .lock()
                .expect("product halide geometry lock")
                .clone()
            {
                sidecars.push((
                    SidecarKind::Geometry,
                    MappingDescriptor::tight(
                        MappingRole::Sidecar,
                        ElementType::F32,
                        width,
                        1,
                        4,
                        source.source_id,
                        snapshot.sidecars.geometry,
                    )?,
                ));
            }
        }
        if snapshot.sidecars.curve != 0 {
            sidecars.push((
                SidecarKind::Curve,
                MappingDescriptor::tight(
                    MappingRole::Sidecar,
                    ElementType::F32,
                    256,
                    1,
                    4,
                    source.source_id,
                    snapshot.sidecars.curve,
                )?,
            ));
        }
        let local_curve_revision = self.accepted_local_curve_revision.load(Ordering::Acquire);
        if local_curve_revision != 0 {
            sidecars.push((
                SidecarKind::LocalCurve,
                MappingDescriptor::tight(
                    MappingRole::Sidecar,
                    ElementType::F32,
                    crate::LOCAL_CURVE_SAMPLES as u32,
                    crate::LOCAL_ADJUSTMENT_RECORDS as u32,
                    4,
                    source.source_id,
                    local_curve_revision,
                )?,
            ));
        }
        let local_hsl_revision = self.accepted_local_hsl_revision.load(Ordering::Acquire);
        if local_hsl_revision != 0 {
            sidecars.push((
                SidecarKind::LocalHsl,
                MappingDescriptor::tight(
                    MappingRole::Sidecar,
                    ElementType::F32,
                    24,
                    crate::LOCAL_ADJUSTMENT_RECORDS as u32,
                    1,
                    source.source_id,
                    local_hsl_revision,
                )?,
            ));
        }
        let custom_revision = self.accepted_custom_revision.load(Ordering::Acquire);
        if custom_revision != 0 {
            if let Some((width, height, channels)) =
                *self.custom_mask.lock().expect("product custom mask lock")
            {
                sidecars.push((
                    SidecarKind::CustomMask,
                    MappingDescriptor::tight(
                        MappingRole::Sidecar,
                        ElementType::U8,
                        width,
                        height,
                        channels,
                        source.source_id,
                        custom_revision,
                    )?,
                ));
            }
        }
        if snapshot.sidecars.face_mask != 0 {
            if let Some((width, height)) = *self.face_mask.lock().expect("product halide face lock")
            {
                sidecars.push((
                    SidecarKind::FaceMask,
                    MappingDescriptor::tight(
                        MappingRole::Sidecar,
                        ElementType::U8,
                        width,
                        height,
                        4,
                        source.source_id,
                        snapshot.sidecars.face_mask,
                    )?,
                ));
            }
        }
        if snapshot.sidecars.local_tone != 0 {
            if let Some((width, height, channels)) =
                *self.local_mask.lock().expect("product halide local lock")
            {
                sidecars.push((
                    SidecarKind::LocalTone,
                    MappingDescriptor::tight(
                        MappingRole::Sidecar,
                        ElementType::U8,
                        width,
                        height,
                        channels,
                        source.source_id,
                        snapshot.sidecars.local_tone,
                    )?,
                ));
            }
        }
        if snapshot.sidecars.inpaint != 0 {
            if let Some((_, _, descriptor)) = self
                .inpaint
                .lock()
                .expect("product halide inpaint lock")
                .clone()
            {
                sidecars.push((SidecarKind::Inpaint, descriptor));
            }
        }
        Ok(sidecars)
    }

    fn next_snapshot(&self, source: &ActiveSource) -> Result<RevisionSnapshot> {
        let params_revision = self.next_params_revision.fetch_add(1, Ordering::Relaxed);
        let generation = self.next_generation.fetch_add(1, Ordering::Relaxed);
        self.snapshot_template(source, params_revision, generation)
    }

    fn snapshot_template(
        &self,
        source: &ActiveSource,
        params_revision: u64,
        generation: u64,
    ) -> Result<RevisionSnapshot> {
        let local_curve_revision = self.accepted_local_curve_revision.load(Ordering::Acquire);
        let local_hsl_revision = self.accepted_local_hsl_revision.load(Ordering::Acquire);
        let global_curve_revision = self.accepted_curve_revision.load(Ordering::Acquire);
        let curve_revision = global_curve_revision
            .max(local_curve_revision)
            .max(local_hsl_revision);
        let face_revision = self.accepted_face_revision.load(Ordering::Acquire);
        let local_revision = self.accepted_local_revision.load(Ordering::Acquire);
        let geometry_revision = self.accepted_geometry_revision.load(Ordering::Acquire);
        let inpaint_revision = self.accepted_inpaint_revision.load(Ordering::Acquire);
        let custom_revision = self.accepted_custom_revision.load(Ordering::Acquire);
        let ai_revision = face_revision
            .max(local_revision)
            .max(custom_revision)
            .max(inpaint_revision);
        Ok(RevisionSnapshot {
            source_id: source.source_id,
            source_revision: source.source_revision,
            source_analysis_revision: 1,
            ai_revision,
            geometry_revision,
            curve_revision,
            sidecars: SidecarRevisions {
                geometry: geometry_revision,
                face_mask: face_revision,
                local_tone: local_revision,
                local_curve: local_curve_revision,
                local_hsl: local_hsl_revision,
                custom_mask: custom_revision,
                curve: global_curve_revision,
                inpaint: inpaint_revision,
                ..SidecarRevisions::default()
            },
            schema_revision: RENDER_SCHEMA_REVISION,
            aot_revision: AOT_PIPELINE_REVISION,
            params_revision,
            generation,
        })
    }
}

/// Machine-readable product export tiling plan.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProductExportTilePlan {
    pub canvas_width: u32,
    pub canvas_height: u32,
    pub canvas_pixels: u64,
    pub tile_width: u32,
    pub tile_height: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub tile_count: u64,
    pub max_tile_pixels: u64,
    pub max_tile_rgba_bytes: u64,
}

fn choose_export_tile_size(
    canvas_width: u32,
    canvas_height: u32,
    requested_edge: u32,
    backend: HalideBackend,
) -> Result<(u32, u32)> {
    // A 4096² CPU tile took 7.4s on four cores, exceeding the unchanged 5s deadline.
    let requested_edge = if backend == HalideBackend::Cpu {
        requested_edge.min(1024)
    } else {
        requested_edge
    };
    if requested_edge == 0 {
        bail!("export tile edge must be non-zero");
    }
    // Clamp the requested edge into the preview envelope first, then shrink the
    // trailing edge so the final tile never exceeds the remaining canvas.
    let max_edge_w = requested_edge.min(MAX_PREVIEW_WIDTH).min(canvas_width);
    let max_edge_h = requested_edge.min(MAX_PREVIEW_HEIGHT).min(canvas_height);
    if max_edge_w == 0 || max_edge_h == 0 {
        bail!("export tile size collapses to zero for canvas {canvas_width}x{canvas_height}");
    }
    // Keep the tile under the preview pixel ceiling even when both edges are large.
    let mut tile_w = max_edge_w;
    let mut tile_h = max_edge_h;
    while u64::from(tile_w) * u64::from(tile_h) > MAX_PREVIEW_PIXELS {
        if tile_w >= tile_h && tile_w > 1 {
            tile_w /= 2;
        } else if tile_h > 1 {
            tile_h /= 2;
        } else {
            bail!(
                "unable to choose export tile under preview envelope for canvas {canvas_width}x{canvas_height}"
            );
        }
    }
    // Final validation through the same contract the worker uses.
    RenderExtent::preview(tile_w, tile_h).with_context(|| {
        format!("chosen export tile {tile_w}x{tile_h} is outside the preview envelope")
    })?;
    Ok((tile_w, tile_h))
}

/// Monotone cubic Hermite (Fritsch-Carlson). Smooth through the control
/// points and never overshoots between them, so the LUT stays monotone when
/// the points are monotone. Evaluated identically by the Qt curve editor.
fn natural_cubic_eval(points: &[(f32, f32)], x: f32) -> f32 {
    if points.is_empty() {
        return x;
    }
    if points.len() == 1 {
        return points[0].1;
    }
    let n = points.len();
    let x = x.clamp(points[0].0, points[n - 1].0);
    // Secants.
    let mut d = Vec::with_capacity(n - 1);
    for k in 0..n - 1 {
        let h = (points[k + 1].0 - points[k].0).max(1e-6);
        d.push((points[k + 1].1 - points[k].1) / h);
    }
    // Fritsch-Carlson tangents.
    let mut m = vec![0.0f32; n];
    m[0] = d[0];
    m[n - 1] = d[n - 2];
    for k in 1..n - 1 {
        m[k] = if d[k - 1] * d[k] <= 0.0 {
            0.0
        } else {
            (d[k - 1] + d[k]) * 0.5
        };
    }
    for k in 0..n - 1 {
        if d[k].abs() > 1e-12 {
            let a = m[k] / d[k];
            let b = m[k + 1] / d[k];
            let s = a * a + b * b;
            if s > 9.0 {
                let scale = 3.0 / s.sqrt();
                m[k] = scale * a * d[k];
                m[k + 1] = scale * b * d[k];
            }
        }
    }
    let mut i = 0;
    while i + 1 < n && !(points[i].0 <= x && x <= points[i + 1].0) {
        i += 1;
    }
    let (x0, y0) = points[i];
    let (x1, y1) = points[(i + 1).min(n - 1)];
    let h = (x1 - x0).max(1e-6);
    let t = ((x - x0) / h).clamp(0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    (2.0 * t3 - 3.0 * t2 + 1.0) * y0
        + (t3 - 2.0 * t2 + t) * h * m[i]
        + (-2.0 * t3 + 3.0 * t2) * y1
        + (t3 - t2) * h * m[i + 1]
}

/// Keep only old geometry outside the cumulative replacement rectangle.
fn subtract_repair_rect(old: [u32;4], new: [u32;4]) -> Vec<[u32;4]> {
    let [x,y,w,h] = old;
    let left = x.max(new[0]);
    let top = y.max(new[1]);
    let right = (x+w).min(new[0]+new[2]);
    let bottom = (y+h).min(new[1]+new[3]);
    if left >= right || top >= bottom { return vec![old]; }
    [[x,y,w,top-y], [x,bottom,w,y+h-bottom],
     [x,top,left-x,bottom-top], [right,top,x+w-right,bottom-top]]
        .into_iter().filter(|r| r[2] != 0 && r[3] != 0).collect()
}

#[cfg(test)]
mod patch_tests {
    use super::*;

    #[test]
    fn replacement_trims_only_overlap_and_preserves_old_repair_area() {
        let old = [2,3,8,7];
        let pieces = subtract_repair_rect(old,[4,5,3,2]);
        assert_eq!(pieces.iter().map(|r| r[2]*r[3]).sum::<u32>(),8*7-3*2);
        for y in 3..10 { for x in 2..10 {
            let retained = pieces.iter().filter(|r| x>=r[0] && y>=r[1] && x<r[0]+r[2] && y<r[1]+r[3]).count();
            assert_eq!(retained,usize::from(!(4..7).contains(&x) || !(5..7).contains(&y)));
        }}
        assert!(subtract_repair_rect(old,[0,0,100,100]).is_empty());
        assert_eq!(subtract_repair_rect(old,[10,10,2,2]),vec![old]);
    }

    #[test]
    fn cpu_export_tiles_fit_the_existing_deadline_work_budget() {
        assert_eq!(choose_export_tile_size(4688, 7028, 4096, HalideBackend::Cpu).unwrap(), (1024, 1024));
        for backend in [HalideBackend::Cuda, HalideBackend::Opencl] {
            assert_eq!(choose_export_tile_size(4688, 7028, 4096, backend).unwrap(), (4096, 4096));
        }
        assert_eq!(choose_export_tile_size(127, 95, 4096, HalideBackend::Cpu).unwrap(), (127, 95));
        assert_eq!(choose_export_tile_size(4688, 7028, 512, HalideBackend::Cpu).unwrap(), (512, 512));
        assert_eq!(choose_export_tile_size(4688, 7028, 1024, HalideBackend::Cpu).unwrap(), (1024, 1024));
        assert!(choose_export_tile_size(4688, 7028, 0, HalideBackend::Cpu).is_err());
        assert!(choose_export_tile_size(0, 7028, 4096, HalideBackend::Cpu).is_err());
    }

    #[test]
    fn active_source_snapshots_share_the_immutable_pixel_buffer() {
        let source = ActiveSource {
            source_id: 1,
            source_revision: 1,
            width: 1,
            height: 1,
            pixels_f16: Arc::from([0u8; 8]),
            encoding: SourceEncoding::LinearSrgb,
        };
        let snapshot = source.clone();
        assert!(Arc::ptr_eq(&source.pixels_f16, &snapshot.pixels_f16));
        assert_eq!(Arc::strong_count(&source.pixels_f16), 2);
        drop(source);
        assert_eq!(&*snapshot.pixels_f16, &[0u8; 8]);
    }

    #[test]
    fn large_repair_patches_are_tiled_without_resampling() {
        let rgba: Vec<u8> = (0..1025 * 2 * 4).map(|i| (i % 251) as u8).collect();
        let tiles = inpaint_tiles(2048, 100, &[([5, 6, 1025, 2], &rgba)]).unwrap();
        assert_eq!(tiles.len(), 2);
        assert_eq!(tiles[0].0, [5, 6, 1024, 2]);
        assert_eq!(tiles[1].0, [1029, 6, 1, 2]);
        for row in 0..2 {
            assert_eq!(&tiles[0].1[row*4096..(row+1)*4096], &rgba[row*4100..row*4100+4096]);
            assert_eq!(&tiles[1].1[row*4..(row+1)*4], &rgba[row*4100+4096..(row+1)*4100]);
        }
        assert!(inpaint_tiles(10, 10, &[([0, 0, 2, 2], &[0; 4])]).is_err());
    }
}

fn normalized_curve_points(points: &[(f32, f32)]) -> Vec<(f32, f32)> {
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    if pts.len() < 2 {
        vec![(0.0, 0.0), (1.0, 1.0)]
    } else {
        pts
    }
}
fn curve_lut(curves: &CurveState, samples: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(samples * 4);
    for sample in 0..samples {
        let x = sample as f32 / (samples.saturating_sub(1).max(1)) as f32;
        for channel in 0..4 {
            values.push(natural_cubic_eval(&curves.channels[channel], x).clamp(0.0, 1.0));
        }
    }
    values
}
