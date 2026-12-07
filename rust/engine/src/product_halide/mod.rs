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
    geometry: Mutex<Option<(u32, u32, u16, Vec<u8>)>>,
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

}

mod render;
mod sidecars;
pub use sidecars::ProductExportTilePlan;
use sidecars::*;
