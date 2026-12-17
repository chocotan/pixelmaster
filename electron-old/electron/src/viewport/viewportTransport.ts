import type { GlobalHistogramRequest, GlobalHistogramResult, RenderViewportFrame, RenderViewportRequest } from '../types/editor';

interface ViewportTransferEventPayload {
  __pmViewportFrame?: boolean;
  requestId?: number;
  ok?: boolean;
  meta?: Omit<RenderViewportFrame, 'rgba'>;
  buffer?: ArrayBuffer;
  error?: string;
}

type PendingTransfer = {
  resolve: (frame: RenderViewportFrame) => void;
  reject: (err: Error) => void;
};

let nextTransferId = 1;
const pendingTransfers = new Map<number, PendingTransfer>();
let listenerAttached = false;

function ensureTransferListener(): void {
  if (listenerAttached || typeof window === 'undefined' || typeof window.addEventListener !== 'function') {
    return;
  }
  listenerAttached = true;
  window.addEventListener('message', (event: MessageEvent<ViewportTransferEventPayload>) => {
    if (event.source !== window) return;
    const data = event.data;
    if (!data || data.__pmViewportFrame !== true || typeof data.requestId !== 'number') return;
    const pending = pendingTransfers.get(data.requestId);
    if (!pending) return;
    pendingTransfers.delete(data.requestId);
    if (!data.ok || !data.meta) {
      pending.reject(new Error(data.error ?? 'Viewport transfer render failed'));
      return;
    }
    const rgba = data.buffer instanceof ArrayBuffer ? new Uint8Array(data.buffer) : new Uint8Array(0);
    pending.resolve({ ...data.meta, rgba });
  });
}

/**
 * MessagePort viewport transport. Main → preload clones the payload; preload → main world
 * transfers its ArrayBuffer. Falls back to `window.pixelmaster.renderViewport`
 * or legacy `renderRegion`/`renderPreview` in older test mocks.
 */
export async function requestViewportRender(req: RenderViewportRequest): Promise<RenderViewportFrame> {
  const api = typeof window !== 'undefined' ? window.pixelmaster : undefined;
  if (!api) {
    throw new Error('window.pixelmaster is unavailable');
  }

  if (typeof api.requestViewportTransfer === 'function' && typeof window.addEventListener === 'function') {
    ensureTransferListener();
    const requestId = nextTransferId++;
    const transferPromise = new Promise<RenderViewportFrame>((resolve, reject) => {
      pendingTransfers.set(requestId, { resolve, reject });
    });
    if (api.requestViewportTransfer(requestId, req)) {
      return transferPromise;
    }
    pendingTransfers.delete(requestId);
  }

  if (typeof api.renderViewport === 'function') {
    return api.renderViewport(req);
  }

  // Fallback for unit-test mocks that only stub `renderPreview` / `renderRegion`.
  const role = req.role ?? (req.neutralCompare ? 'neutral' : req.uncropped ? 'uncropped' : 'after');
  const quality = req.quality ?? (req.interactive ? 'interactive' : 'exact');
  const roi = req.roi ?? null;
  const fullW = req.fullWidth && req.fullWidth > 0 ? req.fullWidth : (roi?.width ?? req.outputWidth);
  const fullH = req.fullHeight && req.fullHeight > 0 ? req.fullHeight : (roi?.height ?? req.outputHeight);
  const isSubRegion = Boolean(
    roi &&
      fullW > 0 &&
      fullH > 0 &&
      (roi.originX > 0 || roi.originY > 0 || roi.width < fullW || roi.height < fullH),
  );

  if (isSubRegion && roi && typeof api.renderRegion === 'function') {
    const out = await api.renderRegion({
      traceId: req.traceId,
      photoEpoch: req.photoEpoch,
      recipeRevision: req.recipeRevision ?? req.intentSeq,
      geometryRevision: req.geometryRevision,
      paramsJson: req.paramsJson,
      curvesJson: req.curvesJson,
      localCurvesJson: req.localCurvesJson,
      originX: roi.originX,
      originY: roi.originY,
      width: roi.width,
      height: roi.height,
      outputWidth: req.outputWidth,
      outputHeight: req.outputHeight,
      neutralCompare: req.neutralCompare,
      interactive: req.interactive,
    });
    return {
      traceId: req.traceId,
      photoEpoch: out.photoEpoch ?? req.photoEpoch,
      recipeRevision: out.recipeRevision ?? req.recipeRevision ?? req.intentSeq,
      intentSeq: req.intentSeq,
      geometryRevision: out.geometryRevision ?? req.geometryRevision,
      viewportSeq: req.viewportSeq,
      role,
      quality,
      originX: out.originX,
      originY: out.originY,
      width: out.width,
      height: out.height,
      pixelWidth: out.pixelWidth ?? out.width,
      pixelHeight: out.pixelHeight ?? out.height,
      fullWidth: out.fullWidth,
      fullHeight: out.fullHeight,
      rgba: out.rgba,
      gpuMs: out.gpuMs,
      timings: out.timings,
    };
  }

  const out = await api.renderPreview({
    traceId: req.traceId,
    photoEpoch: req.photoEpoch,
    recipeRevision: req.recipeRevision ?? req.intentSeq,
    geometryRevision: req.geometryRevision,
    paramsJson: req.paramsJson,
    curvesJson: req.curvesJson,
    localCurvesJson: req.localCurvesJson,
    maxWidth: req.outputWidth,
    maxHeight: req.outputHeight,
    neutralCompare: req.neutralCompare,
    interactive: req.interactive,
    skipHistogram: true,
  });
  const resolvedFullW = req.fullWidth && req.fullWidth > 0 ? req.fullWidth : out.width;
  const resolvedFullH = req.fullHeight && req.fullHeight > 0 ? req.fullHeight : out.height;
  return {
    traceId: req.traceId,
    photoEpoch: out.photoEpoch ?? req.photoEpoch,
    recipeRevision: out.recipeRevision ?? req.recipeRevision ?? req.intentSeq,
    intentSeq: req.intentSeq,
    geometryRevision: out.geometryRevision ?? req.geometryRevision,
    viewportSeq: req.viewportSeq,
    role,
    quality,
    originX: 0,
    originY: 0,
    width: resolvedFullW,
    height: resolvedFullH,
    pixelWidth: out.width,
    pixelHeight: out.height,
    fullWidth: resolvedFullW,
    fullHeight: resolvedFullH,
    rgba: out.rgba,
    gpuMs: out.gpuMs,
    timings: out.timings,
  };
}

export async function requestGlobalHistogram(req: GlobalHistogramRequest): Promise<GlobalHistogramResult> {
  const api = typeof window !== 'undefined' ? window.pixelmaster : undefined;
  if (!api) {
    throw new Error('window.pixelmaster is unavailable');
  }
  if (typeof api.computeGlobalHistogram === 'function') {
    return api.computeGlobalHistogram(req);
  }
  const edge = req.maxEdge ?? 512;
  const out = await api.renderPreview({
    traceId: req.traceId,
    photoEpoch: req.photoEpoch,
    recipeRevision: req.recipeRevision,
    geometryRevision: req.geometryRevision,
    paramsJson: req.paramsJson,
    curvesJson: req.curvesJson,
    localCurvesJson: req.localCurvesJson,
    maxWidth: edge,
    maxHeight: edge,
    neutralCompare: req.neutralCompare ?? false,
    interactive: false,
    skipHistogram: false,
  });
  return {
    traceId: req.traceId,
    photoEpoch: req.photoEpoch,
    recipeRevision: req.recipeRevision,
    intentSeq: req.intentSeq,
    geometryRevision: req.geometryRevision,
    viewportSeq: req.viewportSeq,
    histR: out.histR,
    histG: out.histG,
    histB: out.histB,
    histLuma: out.histLuma,
    gpuMs: out.gpuMs,
    timings: out.timings,
  };
}
