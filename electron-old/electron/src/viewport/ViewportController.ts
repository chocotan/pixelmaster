import { sameViewportVersion, type RenderVersion } from '../../shared/renderProtocol';
import type { AdjustParams, BackendInfo, BodySupportReport, CropSettings, CurveBank, LoadedPhotoInfo,
  LocalOverlayFrame, RenderFrame, RenderStageTimings, RenderViewportFrame } from '../types/editor';
import { createRenderScheduler } from '../state/renderScheduler';
import { comparisonFrameKey, createComparisonFrameCache } from '../state/comparisonFrame';
import { geometryChanged } from '../state/liveGpuPreview';
import { hasAiRetouchParams } from '../schema/retouchCapabilities';
import { computePhotoExtent, isSdkCancellationError, renderIpcOverheadMs, toPreviewParams } from '../state/renderHelpers';
import { editorEventBus } from '../state/eventBus';
import { photoPreviewCache } from '../state/photoPreviewCache';
import { finishTraceOutcome, forkRenderTrace, invalidateTraceEpoch, isInteractionActive, markInteraction,
  markViewportExact, traceIpc } from '../state/interactionTrace';
import { AtomicPresenter, type PresenterTarget, type TextureSlotState, type VersionBarrier } from './AtomicPresenter';
import { clampDpr, computeScreenMatchedEdge, computeViewportGeometry, rectCovers,
  type PixelRect, type PixelSize, type ViewportGeometry } from './viewMath';
import { requestGlobalHistogram, requestViewportRender } from './viewportTransport';

export interface GlobalHistogramData {
  photoEpoch: number; recipeRevision: number; geometryRevision: number;
  histR: number[]; histG: number[]; histB: number[]; histLuma: number[];
}
export type ViewportOverlayFrame = LocalOverlayFrame;
export interface ViewportControllerCallbacks {
  onRenderFrameChange?: (frame: RenderFrame | null, crop: CropSettings | null) => void;
  onBeforeFrameChange?: (frame: RenderFrame | null) => void;
  onGlobalHistChange?: (hist: GlobalHistogramData | null) => void;
  onOriginalHistChange?: (hist: GlobalHistogramData | null) => void;
  onRenderingChange?: (rendering: boolean) => void;
  onPhotoLoadingChange?: (loading: boolean) => void;
  onBasePreviewReady?: () => void;
  onOriginalPreviewReady?: () => void;
  onExactPreviewReady?: () => void;
  onBodySupportChange?: (support: BodySupportReport | null) => void;
  onCompareModeChange?: (mode: 'none' | 'before' | 'split') => void;
  onError?: (message: string) => void;
  getDcpProfilePath?: () => string | null;
  getDcpEvidence?: (dcpPath: string) => string | null;
  getSourceIdentity?: () => string | null;
  getCacheEpoch?: () => number;
  getAnalysisKey?: () => string;
}
export interface ViewportCameraInput {
  viewportSize: PixelSize; dpr: number; zoom: number; pan: { x: number; y: number }; cropEditing: boolean;
}
type CachedFrame = RenderFrame & { recipeKey: string; fullSize: PixelSize; validRect: PixelRect };

function viewportCrop(params: AdjustParams, cropEditing: boolean): CropSettings {
  const crop = toPreviewParams(params, cropEditing).crop;
  return cropEditing ? { ...crop, straighten: params.crop.straighten } : crop;
}

function renderFrame(slot: TextureSlotState | null, hist: GlobalHistogramData | null): RenderFrame | null {
  if (!slot) return null;
  return { traceId: slot.traceId, photoEpoch: slot.version.photoEpoch, recipeRevision: slot.version.intentSeq,
    geometryRevision: slot.version.geometryRevision, width: slot.width, height: slot.height, rgba: slot.rgba,
    gpuMs: slot.gpuMs ?? 0, timings: slot.timings, histR: hist?.histR ?? [], histG: hist?.histG ?? [],
    histB: hist?.histB ?? [], histLuma: hist?.histLuma ?? [] };
}
function matchesVersion(frame: RenderViewportFrame, version: VersionBarrier): boolean {
  return frame.photoEpoch === version.photoEpoch && frame.intentSeq === version.intentSeq &&
    frame.recipeRevision === version.intentSeq && frame.geometryRevision === version.geometryRevision &&
    frame.viewportSeq === version.viewportSeq;
}
function sameInput(a: unknown, b: unknown): boolean {
  return a === b || JSON.stringify(a) === JSON.stringify(b);
}
function slotInput(frame: RenderViewportFrame, version: VersionBarrier, crop: CropSettings) {
  return { role: frame.role, width: frame.pixelWidth, height: frame.pixelHeight, rgba: frame.rgba,
    validRect: { x: frame.originX, y: frame.originY, width: frame.width, height: frame.height },
    fullSize: { width: frame.fullWidth, height: frame.fullHeight }, quality: frame.quality, version, crop,
    timings: frame.timings as RenderStageTimings | undefined, gpuMs: frame.gpuMs,
    traceId: frame.traceId, contentDigest: frame.contentDigest };
}

/** Requests complete native scenes; only the presenter publishes their image and camera. */
export class ViewportController {
  readonly presenter = new AtomicPresenter();
  readonly comparisonFrames = createComparisonFrameCache<RenderViewportFrame>();
  readonly renderQueue: ReturnType<typeof createRenderScheduler>;
  photoEpoch = 0; nativeReadyEpoch = -1; intentSeq = 0; geometryRevision = 0; viewportSeq = 0;
  compareMode: 'none' | 'before' | 'split' = 'none';
  rendering = false;
  activePhotoPath: string | null = null;
  activeMeta: LoadedPhotoInfo | null = null;
  backend: BackendInfo | null = null;
  params: AdjustParams | null = null;
  curves: CurveBank | null = null;
  localCurves: Record<string, CurveBank> = {};
  camera: ViewportCameraInput = { viewportSize: { width: 1280, height: 800 }, dpr: 1,
    zoom: 1, pan: { x: 0, y: 0 }, cropEditing: false };
  globalHist: GlobalHistogramData | null = null;
  originalHist: GlobalHistogramData | null = null;
  private lastGeometryParams: AdjustParams | null = null;
  private afterDirty = true;
  private activeHairDraft?: { params: AdjustParams; curves: CurveBank; localCurves: Record<string, CurveBank> };
  private openedEpoch = -1;
  private editedCacheEligible = true;
  private cameraTimer: ReturnType<typeof setTimeout> | null = null;
  private histogramTimer: ReturnType<typeof setTimeout> | null = null;
  private overviewTimer: ReturnType<typeof setTimeout> | null = null;
  private lastHistogramKey: string | null = null;
  private pendingOnSettled: (() => void) | undefined;
  private completedVersion = '';
  private paints = new Map<string, { version: VersionBarrier; kind: TextureSlotState['kind']; complete: () => void }>();

  constructor(private readonly callbacks: ViewportControllerCallbacks = {}) {
    this.renderQueue = createRenderScheduler(() => this.photoEpoch, () => this.setRendering(false), () => {
      if (typeof window !== 'undefined') return window.pixelmaster?.cancelRender?.();
    });
    this.presenter.subscribe(() => this.publishPainted());
  }
  private version(): VersionBarrier {
    return { photoEpoch: this.photoEpoch, intentSeq: this.intentSeq,
      geometryRevision: this.geometryRevision, viewportSeq: this.viewportSeq };
  }
  private current(version: VersionBarrier): boolean {
    return this.nativeReadyEpoch === this.photoEpoch && sameViewportVersion(this, version);
  }
  private setRendering(value: boolean): void {
    if (this.rendering === value) return;
    this.rendering = value; this.callbacks.onRenderingChange?.(value);
  }
  getTargetVersion(): RenderVersion {
    return { photoEpoch: this.photoEpoch, recipeRevision: this.intentSeq, geometryRevision: this.geometryRevision };
  }
  getAfterFrame(): RenderFrame | null {
    const current = this.presenter.getPresented();
    return renderFrame(current.view?.cropEditing ? current.uncroppedOverview : current.afterViewport, this.globalHist);
  }
  getBeforeFrame(): RenderFrame | null { return renderFrame(this.presenter.getPresented().neutralBefore, this.originalHist); }
  getDraftMaxEdge(params: AdjustParams | null = this.params): number {
    if (!params) return computeScreenMatchedEdge(this.camera.viewportSize, this.camera.dpr, false);
    const size = this.geometry(params).outputSize;
    return Math.max(size.width, size.height);
  }
  getSettledMaxEdge(params: AdjustParams | null = this.params): number { return this.getDraftMaxEdge(params); }
  private geometry(params: AdjustParams, cropEditing = this.camera.cropEditing): ViewportGeometry {
    const size = this.activeMeta ?? computePhotoExtent(this.activeMeta, params) ?? { width: 1920, height: 1280 };
    return computeViewportGeometry({ sourceSize: size, crop: params.crop, viewportCss: this.camera.viewportSize,
      dpr: this.camera.dpr, zoom: this.camera.zoom, pan: this.camera.pan,
      hasAiRetouch: hasAiRetouchParams(params), cropEditing });
  }
  private buildTarget(): { geom: ViewportGeometry; target: PresenterTarget } | null {
    if (!this.params) return null;
    const geom = this.geometry(this.params);
    return {
      geom,
      target: {
        version: this.version(),
        canvasSize: geom.canvasSize,
        visibleRect: geom.visibleRect,
        targetDensity: geom.targetDensity,
        cropEditing: this.camera.cropEditing,
        crop: this.params.crop,
        needsNeutral: this.compareMode !== 'none',
        view: {
          viewportSize: { ...this.camera.viewportSize },
          dpr: this.camera.dpr,
          imageRect: {
            left: geom.imgRect.left,
            top: geom.imgRect.top,
            width: geom.imgRect.width,
            height: geom.imgRect.height,
          },
          zoom: this.camera.zoom,
          cropEditing: this.camera.cropEditing,
          compareMode: this.compareMode,
          crop: this.params.crop,
        },
      },
    };
  }
  private syncTarget(): ViewportGeometry | null {
    const built = this.buildTarget();
    if (!built) return null;
    this.presenter.setTarget(built.target);
    return built.geom;
  }
  invalidatePhoto(path: string | null = null, editedCacheEligible = true): number {
    this.editedCacheEligible = editedCacheEligible;
    this.photoEpoch++; this.activePhotoPath = path; this.activeMeta = null; this.nativeReadyEpoch = -1;
    this.intentSeq = 0; this.geometryRevision++; this.viewportSeq++;
    this.camera = { ...this.camera, zoom: 1, pan: { x: 0, y: 0 } };
    this.lastGeometryParams = null; this.afterDirty = true; this.activeHairDraft = undefined; this.openedEpoch = -1;
    this.pendingOnSettled = undefined; this.paints.clear(); this.completedVersion = '';
    this.globalHist = null; this.originalHist = null; this.lastHistogramKey = null;
    if (this.cameraTimer !== null) clearTimeout(this.cameraTimer);
    if (this.histogramTimer !== null) clearTimeout(this.histogramTimer);
    if (this.overviewTimer !== null) clearTimeout(this.overviewTimer);
    this.cameraTimer = null; this.histogramTimer = null; this.overviewTimer = null;
    this.renderQueue.clear(); invalidateTraceEpoch(this.photoEpoch); this.comparisonFrames.clear();
    this.presenter.reset(this.photoEpoch); this.setRendering(false);
    this.callbacks.onPhotoLoadingChange?.(Boolean(path)); this.callbacks.onBodySupportChange?.(null);
    this.callbacks.onRenderFrameChange?.(null, null); this.callbacks.onBeforeFrameChange?.(null);
    this.callbacks.onGlobalHistChange?.(null); this.callbacks.onOriginalHistChange?.(null);
    editorEventBus.emit({ type: 'render:invalidated', epoch: this.photoEpoch });
    return this.photoEpoch;
  }
  invalidateRecipeCaches(bumpGeometry = true): void {
    this.intentSeq++;
    if (bumpGeometry) this.geometryRevision++;
    this.afterDirty = true;
    this.pendingOnSettled = undefined; this.paints.clear(); this.lastHistogramKey = null;
    if (this.activePhotoPath) photoPreviewCache.delete(this.activePhotoPath);
    if (bumpGeometry) this.callbacks.onBodySupportChange?.(null);
    this.syncTarget();
  }
  markNativeReady(epoch: number, meta: LoadedPhotoInfo): void {
    if (epoch !== this.photoEpoch) return;
    this.nativeReadyEpoch = epoch; this.activeMeta = meta; this.syncTarget();
  }
  updateCamera(next: Partial<ViewportCameraInput>): void {
    const camera = { ...this.camera, ...next, dpr: clampDpr(next.dpr ?? this.camera.dpr) };
    const prev = this.camera;
    if (camera.dpr === prev.dpr && camera.zoom === prev.zoom && camera.cropEditing === prev.cropEditing &&
      camera.viewportSize.width === prev.viewportSize.width && camera.viewportSize.height === prev.viewportSize.height &&
      camera.pan.x === prev.pan.x && camera.pan.y === prev.pan.y) return;
    this.camera = camera; this.viewportSeq++;
    if (this.cameraTimer !== null) {
      clearTimeout(this.cameraTimer);
      this.cameraTimer = null;
    }
    const built = this.buildTarget();
    if (
      !this.afterDirty &&
      this.params &&
      this.nativeReadyEpoch === this.photoEpoch &&
      built &&
      this.presenter.syncCameraIfCovered(built.target)
    ) {
      return;
    }
    if (built) this.presenter.setTarget(built.target);
    if (!this.params || this.nativeReadyEpoch !== this.photoEpoch) return;
    const version = this.version();
    const refresh = () => {
      this.cameraTimer = null;
      if (!this.current(version) || !this.params || !this.curves) return;
      if (isInteractionActive()) { this.cameraTimer = setTimeout(refresh, 75); return; }
      this.enqueue(this.params, this.curves, this.localCurves, true, false, built?.geom);
    };
    this.cameraTimer = setTimeout(refresh, 75);
  }
  scheduleRender(params: AdjustParams, curves: CurveBank, mode: 'none' | 'before' | 'split',
    localCurves: Record<string, CurveBank> = this.localCurves, settled = true, onSettled?: () => void,
    cropEditing = this.camera.cropEditing): void {
    const modeChanged = this.camera.cropEditing !== cropEditing;
    if (modeChanged) {
      this.camera = { ...this.camera, cropEditing };
      this.viewportSeq++;
    }
    // The last hair strength may still be queued. Compare the release to the actual native consumer.
    const previous = settled && this.activeHairDraft &&
      this.activeHairDraft.params.retouchHairStrand !== this.params?.retouchHairStrand ? this.activeHairDraft : this;
    const sameRecipe = !modeChanged && sameInput(previous.params, params) && sameInput(previous.curves, curves) &&
      sameInput(previous.localCurves, localCurves);
    if (this.lastGeometryParams && geometryChanged(this.lastGeometryParams, params)) this.geometryRevision++;
    this.lastGeometryParams = params; this.params = params; this.curves = curves; this.localCurves = localCurves;
    this.compareMode = mode;
    if (this.nativeReadyEpoch !== this.photoEpoch) return;
    this.intentSeq++; this.afterDirty = true; this.pendingOnSettled = onSettled;
    if (this.cameraTimer !== null) clearTimeout(this.cameraTimer);
    this.cameraTimer = null; this.renderQueue.cancelSettled();
    this.enqueue(params, curves, localCurves, sameRecipe ? false : settled ? true : undefined, !settled);
  }
  private enqueue(params: AdjustParams, curves: CurveBank, localCurves: Record<string, CurveBank>,
    preemptInFlight: boolean | undefined, interactiveRender = false, geom = this.syncTarget()!): void {
    const version = this.version();
    const targetEpoch = this.callbacks.getCacheEpoch?.() ?? 1;
    const effectiveCrop = viewportCrop(params, this.camera.cropEditing);
    const role = this.camera.cropEditing ? 'uncropped' : 'after';
    const traceId = forkRenderTrace(geom.mode === 'roi' ? 'viewport_roi' : undefined, version.photoEpoch);
    markInteraction(traceId, { renderMode: 'viewport_exact', viewportRole: role, viewportSeq: version.viewportSeq,
      photoEpoch: version.photoEpoch, recipeRevision: version.intentSeq, geometryRevision: version.geometryRevision });
    this.setRendering(true);
    markInteraction(traceId, { tViewportQueuedMs: performance.now() });
    this.renderQueue.enqueue({ kind: this.compareMode === 'before' ? 'compare' : 'preview', epoch: version.photoEpoch,
      onDrop: () => {
        markInteraction(traceId, { tViewportDequeuedMs: performance.now() });
        finishTraceOutcome(traceId, 'stale_discarded', 'dropped in viewport queue');
      },
      preemptible: hasAiRetouchParams(params) || this.camera.zoom > 1.05, preemptInFlight,
      isCurrent: () => this.current(version), onError: (error) => {
        if (this.current(version)) {
          this.presenter.failTarget(version);
          this.callbacks.onPhotoLoadingChange?.(false);
          if (!isSdkCancellationError(error)) this.callbacks.onError?.(String(error));
        }
      }, run: async () => {
        markInteraction(traceId, { tViewportDequeuedMs: performance.now() });
        if (!this.current(version)) { finishTraceOutcome(traceId, 'stale_discarded', 'superseded before run'); return; }
        try {
          await this.prepareOpening(params, curves, localCurves, version, geom, role);
          if (!this.current(version)) { finishTraceOutcome(traceId, 'stale_discarded', 'superseded during opening'); return; }
          if (this.compareMode !== 'none') {
            await this.prepareNeutralBefore(params, version.photoEpoch, geom, version.viewportSeq, true);
            if (!this.current(version)) { finishTraceOutcome(traceId, 'stale_discarded', 'superseded during neutral before'); return; }
          }
          const started = performance.now();
          // Other active stages may not have a producer independent of UI cancellation.
          if (interactiveRender && role === 'after' && params.retouchHairStrand > 0 &&
              !hasAiRetouchParams({ ...params, retouchHairStrand: 0 })) {
            this.activeHairDraft = { params, curves, localCurves };
          }
          const frame = await traceIpc(traceId, () => requestViewportRender({ traceId, targetEpoch, photoEpoch: version.photoEpoch,
            recipeRevision: version.intentSeq, intentSeq: version.intentSeq, geometryRevision: version.geometryRevision,
            viewportSeq: version.viewportSeq, paramsJson: JSON.stringify(params), curvesJson: JSON.stringify(curves),
            localCurvesJson: Object.keys(localCurves).length ? JSON.stringify(localCurves) : null,
            role, neutralCompare: false, uncropped: role === 'uncropped', interactive: interactiveRender && role === 'after',
            quality: interactiveRender && role === 'after' ? 'interactive' : 'exact', roi: this.roi(geom),
            outputWidth: geom.outputSize.width, outputHeight: geom.outputSize.height,
            fullWidth: geom.canvasSize.width, fullHeight: geom.canvasSize.height }));
          if (!this.current(version)) { finishTraceOutcome(traceId, 'stale_discarded', 'superseded during ipc'); return; }
          const slot = this.accept(frame, version, effectiveCrop, role, interactiveRender);
          const isExact = frame.quality === 'exact';
          editorEventBus.emit({ type: 'render:completed', kind: slot && isExact ? 'preview_settled' : 'preview_draft',
            strategy: slot ? 'viewport_native' : 'viewport_unpresentable', size: `${frame.pixelWidth}x${frame.pixelHeight}`,
            wallMs: performance.now() - started, backendWallMs: Number(frame.timings?.backendWallMs ?? frame.gpuMs),
            nativeMs: Number(frame.timings?.totalNativeMs ?? frame.gpuMs),
            ipcMs: renderIpcOverheadMs({ gpuMs: frame.gpuMs, timings: frame.timings as RenderStageTimings }, performance.now() - started),
            retouch: hasAiRetouchParams(params) });
          if (!slot) { finishTraceOutcome(traceId, 'stale_discarded', 'version or coverage rejected by presenter'); return; }
          if (role === 'after' && isExact) this.callbacks.onBodySupportChange?.(frame.bodySupport ?? null);
          this.callbacks.onRenderFrameChange?.(renderFrame(slot, this.globalHist), effectiveCrop);
          this.afterDirty = !isExact;
          const onSettled = isExact ? this.pendingOnSettled : undefined;
          if (isExact) {
            this.pendingOnSettled = undefined; this.renderQueue.cancelSettled();
          }
          this.whenPainted(slot, () => {
            if (!isExact) return;
            this.editedPainted(slot.version);
            markViewportExact(traceId); onSettled?.();
            // The session's comparison prewarm claims the opening pixels synchronously.
            this.comparisonFrames.releaseTemporary();
            if (role === 'after' && geom.mode === 'full' && this.activePhotoPath && this.editedCacheEligible) this.cache(slot, params, curves, localCurves);
            if (role === 'after' && geom.mode === 'roi' && !this.presenter.getCameraOverview()) {
              this.scheduleCameraOverview(version, geom.canvasSize, params, curves, localCurves);
            }
            this.scheduleGlobalHistogram(version.photoEpoch, version.intentSeq, version.geometryRevision, params, curves, localCurves);
          });
        } catch (error) {
          if (role === 'after' && this.current(version)) this.callbacks.onBodySupportChange?.(null);
          throw error;
        } finally {
          this.activeHairDraft = undefined;
        }
      } });
  }
  private scheduleCameraOverview(version: VersionBarrier, size: PixelSize, params: AdjustParams,
    curves: CurveBank, localCurves: Record<string, CurveBank>): void {
    if (this.overviewTimer !== null) clearTimeout(this.overviewTimer);
    this.overviewTimer = setTimeout(() => {
      this.overviewTimer = null;
      if (this.presenter.getCameraOverview() || this.camera.cropEditing || this.nativeReadyEpoch !== version.photoEpoch ||
          this.intentSeq !== version.intentSeq || this.geometryRevision !== version.geometryRevision) return;
      const edge = computeScreenMatchedEdge(this.camera.viewportSize, this.camera.dpr, hasAiRetouchParams(params), size);
      const scale = Math.min(1, edge / Math.max(size.width, size.height));
      void requestViewportRender({ ...version, recipeRevision: version.intentSeq, cameraOverview: true,
        paramsJson: JSON.stringify(params), curvesJson: JSON.stringify(curves),
        localCurvesJson: Object.keys(localCurves).length ? JSON.stringify(localCurves) : null,
        role: 'after', neutralCompare: false, uncropped: false, interactive: false, quality: 'exact', roi: null,
        fullWidth: size.width, fullHeight: size.height, outputWidth: Math.max(1, Math.round(size.width * scale)),
        outputHeight: Math.max(1, Math.round(size.height * scale)),
      }).then(frame => {
        if (matchesVersion(frame, version)) this.presenter.setCameraOverview(slotInput(frame, version, params.crop));
      }).catch(error => {
        if (!isSdkCancellationError(error)) console.warn('Camera overview unavailable', error);
      });
    }, 100);
  }
  private roi(geom: ViewportGeometry) {
    return geom.mode === 'roi' ? { originX: geom.renderRect.x, originY: geom.renderRect.y,
      width: geom.renderRect.width, height: geom.renderRect.height } : null;
  }
  private accept(frame: RenderViewportFrame, version: VersionBarrier, crop: CropSettings,
    role: 'after' | 'neutral' | 'uncropped', allowInteractive = false): TextureSlotState | null {
    const qualityOk = frame.quality === 'exact' || (allowInteractive && frame.quality === 'interactive');
    if (!qualityOk || frame.role !== role || !matchesVersion(frame, version)) return null;
    const decision = this.presenter.stageTexture(slotInput(frame, version, crop));
    return decision.accept && decision.slot.visibleRectCovered && decision.slot.targetDensityMet ? decision.slot : null;
  }
  private buildCacheKey(
    params: AdjustParams,
    curves: CurveBank,
    localCurves: Record<string, CurveBank>,
  ): string | null {
    // Verify opaque source content identity from SDK before reading or writing exact preview cache.
    let sourceIdentity: string;
    if (this.callbacks.getSourceIdentity) {
      const id = this.callbacks.getSourceIdentity();
      if (!id) return null;
      sourceIdentity = id;
    } else if (this.activeMeta && 'sourceSha256' in this.activeMeta) {
      const id = this.activeMeta.sourceSha256;
      if (!id) return null;
      sourceIdentity = id;
    } else {
      sourceIdentity = 'legacy-compat';
    }

    const dcpPath = this.callbacks.getDcpProfilePath?.() ?? null;
    let dcpEvidence: string | null = null;
    if (dcpPath !== null && this.callbacks.getDcpEvidence) {
      dcpEvidence = this.callbacks.getDcpEvidence(dcpPath);
      if (!dcpEvidence) return null;
    }

    const analysisKey = this.callbacks.getAnalysisKey?.() ?? 'none';
    if (hasAiRetouchParams(params) && this.callbacks.getAnalysisKey && analysisKey === 'none') {
      return null;
    }

    return JSON.stringify([
      this.activePhotoPath,
      sourceIdentity,
      this.activeMeta?.width,
      this.activeMeta?.height,
      params,
      curves,
      localCurves,
      dcpPath,
      dcpEvidence,
      analysisKey,
      this.callbacks.getCacheEpoch?.() ?? 1,
    ]);
  }
  private cache(slot: TextureSlotState, params: AdjustParams, curves: CurveBank, localCurves: Record<string, CurveBank>): void {
    const key = this.buildCacheKey(params, curves, localCurves);
    if (!key) return;
    const frame: CachedFrame = { ...renderFrame(slot, this.globalHist)!, recipeKey: key,
      fullSize: slot.fullSize, validRect: slot.validRect };
    photoPreviewCache.set(this.activePhotoPath!, { frame, crop: slot.crop! });
  }
  private async prepareOpening(params: AdjustParams, curves: CurveBank, localCurves: Record<string, CurveBank>,
    version: VersionBarrier, geom: ViewportGeometry, role: 'after' | 'uncropped'): Promise<void> {
    if (this.openedEpoch === version.photoEpoch) return;
    const expectedKey = this.editedCacheEligible ? this.buildCacheKey(params, curves, localCurves) : null;
    const cached = expectedKey && this.activePhotoPath ? photoPreviewCache.get(this.activePhotoPath) : null;
    const frame = cached?.frame as CachedFrame | undefined;
    if (role === 'after' && expectedKey && frame && frame.recipeKey === expectedKey) {
      const decision = this.presenter.stageTexture({ role, width: frame.width, height: frame.height, rgba: frame.rgba,
        fullSize: frame.fullSize, validRect: frame.validRect, version, quality: 'exact', crop: cached!.crop });
      this.openedEpoch = version.photoEpoch;
      if (decision.accept && decision.slot.visibleRectCovered && decision.slot.targetDensityMet) {
        // Bitmap caches do not carry exact warp evidence.
        this.callbacks.onBodySupportChange?.(null);
        this.callbacks.onRenderFrameChange?.(renderFrame(decision.slot, this.globalHist), cached!.crop);
        this.whenPainted(decision.slot, () => this.editedPainted(version));
      }
      return;
    }
    const api = typeof window !== 'undefined' ? window.pixelmaster : undefined;
    if (this.editedCacheEligible && api?.loadEffectPyramidPreview && this.activePhotoPath) {
      try {
        const material = await api.loadEffectPyramidPreview({ photoPath: this.activePhotoPath,
          paramsJson: JSON.stringify(params), curvesJson: JSON.stringify(curves), localCurvesJson: JSON.stringify(localCurves),
          dcpProfilePath: this.callbacks.getDcpProfilePath?.() ?? null,
          targetEpoch: this.callbacks.getCacheEpoch?.() ?? 1, maxEdge: Math.max(geom.outputSize.width, geom.outputSize.height) });
        if (!this.current(version)) return;
        if (material) {
          this.openedEpoch = version.photoEpoch;
          if (role === 'after' && geom.mode === 'full') {
            const decision = this.presenter.stageTexture({ role, width: material.width, height: material.height, rgba: material.rgba,
              fullSize: geom.canvasSize, validRect: { x: 0, y: 0, ...geom.canvasSize }, version,
              quality: 'exact', crop: params.crop });
            if (decision.accept && decision.slot.visibleRectCovered && decision.slot.targetDensityMet) {
              this.callbacks.onBodySupportChange?.(null);
              this.callbacks.onRenderFrameChange?.(renderFrame(decision.slot, this.globalHist), params.crop);
              this.whenPainted(decision.slot, () => this.editedPainted(version));
            }
          }
          return; // A bitmap miss/undersized level never means the edited material is absent.
        }
      } catch (error) { this.callbacks.onError?.(String(error)); return; }
    }
    if (!this.current(version)) return;
    const key = this.neutralKey(version.photoEpoch, params, geom);
    const original = await this.loadNeutral(key, params, version, geom, true, true);
    if (this.comparisonFrames.peek(key) !== original) return;
    if (!this.current(version) || !matchesVersion(original, version) || this.neutralKey(version.photoEpoch, params, geom) !== key) {
      this.comparisonFrames.releaseTemporary();
      return;
    }
    const effectiveCrop = viewportCrop(params, this.camera.cropEditing);
    const decision = this.presenter.stageTexture({ ...slotInput(original, version, effectiveCrop), role, kind: 'original' });
    if (!decision.accept || !decision.slot.visibleRectCovered || !decision.slot.targetDensityMet) return;
    this.openedEpoch = version.photoEpoch;
    this.callbacks.onRenderFrameChange?.(renderFrame(decision.slot, null), effectiveCrop);
    this.whenPainted(decision.slot, () => this.callbacks.onOriginalPreviewReady?.());
  }
  private editedPainted(version: VersionBarrier): void {
    const key = JSON.stringify(version);
    if (this.completedVersion === key) return;
    this.completedVersion = key;
    this.callbacks.onPhotoLoadingChange?.(false);
    this.callbacks.onBasePreviewReady?.(); this.callbacks.onExactPreviewReady?.();
    const onSettled = this.pendingOnSettled; this.pendingOnSettled = undefined; onSettled?.();
  }
  private whenPainted(slot: TextureSlotState, complete: () => void): void {
    this.paints.set(slot.contentDigest, { version: slot.version, kind: slot.kind, complete }); this.publishPainted();
  }
  private publishPainted(): void {
    const current = this.presenter.getPresented();
    for (const [digest, entry] of this.paints) {
      if (!this.current(entry.version)) { this.paints.delete(digest); continue; }
      if ([current.afterViewport, current.uncroppedOverview].some((slot) => slot?.contentDigest === digest &&
        slot.kind === entry.kind && slot.uploadedToGl && sameViewportVersion(slot.version, entry.version))) {
        this.paints.delete(digest); entry.complete();
      }
    }
  }

  switchCompare(mode: 'none' | 'before' | 'split'): void {
    if (this.compareMode !== mode) { this.compareMode = mode; this.callbacks.onCompareModeChange?.(mode);
      editorEventBus.emit({ type: 'compare:changed', mode }); }
    const geom = this.syncTarget();
    if (!this.params || !geom || this.nativeReadyEpoch !== this.photoEpoch) return;
    if (mode !== 'none') void this.prepareNeutralBefore(this.params,
      this.photoEpoch, geom, this.viewportSeq, true).catch((error) => {
      if (!isSdkCancellationError(error)) this.callbacks.onError?.(String(error));
    });
    const presentedAfter = this.presenter.getPresented().afterViewport;
    const afterStaleForCamera =
      !presentedAfter ||
      !presentedAfter.visibleRectCovered ||
      !presentedAfter.targetDensityMet ||
      presentedAfter.version.viewportSeq !== this.viewportSeq;
    if (mode !== 'before' && this.curves && (this.afterDirty || afterStaleForCamera)) {
      this.enqueue(this.params, this.curves, this.localCurves, false, false, geom);
    }
  }
  private neutralKey(epoch: number, params: AdjustParams, geom: ViewportGeometry): string {
    const source = comparisonFrameKey(epoch, params, Math.max(geom.outputSize.width, geom.outputSize.height),
      this.callbacks.getDcpProfilePath?.() ?? null);
    return `${source}:${JSON.stringify([this.camera.cropEditing, geom.mode, geom.canvasSize, geom.renderRect, geom.outputSize])}`;
  }
  private loadNeutral(key: string, params: AdjustParams, version: VersionBarrier, geom: ViewportGeometry,
    urgent: boolean, temporary = false): Promise<RenderViewportFrame> {
    const uncropped = this.camera.cropEditing;
    return this.comparisonFrames.prepare(key, () => requestViewportRender({
      ...version, recipeRevision: version.intentSeq, paramsJson: JSON.stringify(params), curvesJson: null, localCurvesJson: null,
      role: 'neutral', neutralCompare: true, uncropped, interactive: false, quality: 'exact', roi: this.roi(geom),
      outputWidth: geom.outputSize.width, outputHeight: geom.outputSize.height,
      fullWidth: geom.canvasSize.width, fullHeight: geom.canvasSize.height }), urgent, {
      temporary,
      // Validate the producer's identity before color-independent pixels can be rebound to a new intent.
      accept: (frame) => frame.role === 'neutral' && frame.quality === 'exact' && matchesVersion(frame, version) &&
        Number.isSafeInteger(frame.pixelWidth) && Number.isSafeInteger(frame.pixelHeight) &&
        frame.pixelWidth > 0 && frame.pixelHeight > 0 && frame.rgba.byteLength === frame.pixelWidth * frame.pixelHeight * 4 &&
        Math.abs(frame.fullWidth - geom.canvasSize.width) <= 2 && Math.abs(frame.fullHeight - geom.canvasSize.height) <= 2 &&
        rectCovers({ x: frame.originX, y: frame.originY, width: frame.width, height: frame.height },
          uncropped ? geom.renderRect : geom.visibleRect, uncropped ? 0 : 2) &&
        frame.pixelWidth + 1 >= frame.width * geom.targetDensity && frame.pixelHeight + 1 >= frame.height * geom.targetDensity,
    });
  }
  prepareBeforeFrame(params: AdjustParams, epoch: number, interactive = false): Promise<RenderViewportFrame> {
    return this.prepareNeutralBefore(params, epoch, this.geometry(params), this.viewportSeq, interactive);
  }
  async prepareNeutralBefore(params: AdjustParams, epoch: number, geom: ViewportGeometry, vpSeq: number, interactive = false): Promise<RenderViewportFrame> {
    const version = { ...this.version(), photoEpoch: epoch, viewportSeq: vpSeq };
    const key = this.neutralKey(epoch, params, geom);
    const frame = await this.loadNeutral(key, params, version, geom, interactive);
    if (!this.current(version) || this.comparisonFrames.peek(key) !== frame || this.neutralKey(epoch, params, geom) !== key ||
      this.compareMode === 'none') return frame;
    const neutral = this.presenter.getStaged().neutral ?? this.presenter.getPresented().neutralBefore;
    if (neutral?.rgba === frame.rgba && sameViewportVersion(neutral.version, version) &&
      neutral.visibleRectCovered && neutral.targetDensityMet) return frame;
    const decision = this.presenter.stageTexture(slotInput(frame, version, viewportCrop(params, this.camera.cropEditing)));
    if (decision.accept && decision.slot.visibleRectCovered && decision.slot.targetDensityMet)
      this.callbacks.onBeforeFrameChange?.(renderFrame(decision.slot, this.originalHist));
    return frame;
  }
  setOverlayMask(overlay: ViewportOverlayFrame | null, epoch = this.photoEpoch): void {
    if (epoch !== this.photoEpoch) return;
    if (!overlay) { this.presenter.clearOverlay(); return; }
    if (overlay.photoEpoch !== undefined && overlay.photoEpoch !== epoch) return;
    if (!this.params || !this.activeMeta) return;
    const projection = overlay.paramsGeometry ?? this.params;
    if (geometryChanged(projection, this.params)) return;
    if (overlay.geometryRevision !== undefined && overlay.geometryRevision !== this.geometryRevision) return;
    const fullSize = this.geometry(projection, false).canvasSize;
    this.presenter.stageTexture({ role: 'overlay', width: overlay.width, height: overlay.height, rgba: overlay.rgba,
      fullSize, validRect: { x: 0, y: 0, ...fullSize }, quality: 'exact', crop: projection.crop,
      version: { ...this.version(), intentSeq: overlay.recipeRevision ?? this.intentSeq,
        geometryRevision: overlay.geometryRevision ?? this.geometryRevision } });
  }
  scheduleGlobalHistogram(epoch: number, recipeRevision: number, geometryRevision: number,
    params: AdjustParams, curves: CurveBank, localCurves: Record<string, CurveBank>): void {
    if (this.histogramTimer !== null) clearTimeout(this.histogramTimer);
    this.histogramTimer = setTimeout(() => {
      this.histogramTimer = null;
      if (epoch !== this.photoEpoch || recipeRevision !== this.intentSeq || geometryRevision !== this.geometryRevision) return;
      const paramsJson = JSON.stringify(toPreviewParams(params, false));
      const curvesJson = JSON.stringify(curves); const localCurvesJson = JSON.stringify(localCurves);
      const key = JSON.stringify([epoch, paramsJson, curvesJson, localCurvesJson, this.callbacks.getDcpProfilePath?.()]);
      if (key === this.lastHistogramKey && this.globalHist) return;
      void requestGlobalHistogram({ photoEpoch: epoch, recipeRevision, intentSeq: recipeRevision, geometryRevision,
        paramsJson, curvesJson, localCurvesJson, neutralCompare: false, maxEdge: 512 }).then((result) => {
        if (epoch !== this.photoEpoch || recipeRevision !== this.intentSeq || geometryRevision !== this.geometryRevision ||
          !result.histR.length || !result.histG.length || !result.histB.length || !result.histLuma.length) return;
        this.lastHistogramKey = key; this.globalHist = { photoEpoch: epoch, recipeRevision, geometryRevision,
          histR: result.histR, histG: result.histG, histB: result.histB, histLuma: result.histLuma };
        this.callbacks.onGlobalHistChange?.(this.globalHist);
      }).catch(() => {});
    }, 160);
  }
  dispose(): void { this.invalidatePhoto(null); }
}
