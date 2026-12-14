import { bufferToUint8Array } from '../nativeBridge';
import {
  viewportVersion,
  type GlobalHistogramRequest,
  type GlobalHistogramResult,
  type RenderPreviewRequest,
  type RenderRegionRequest,
  type RenderViewportFrame,
  type RenderViewportRequest,
  type ViewportQuality,
  type ViewportTextureRole,
} from '../../shared/renderProtocol';
import type { NativeBridge } from './ControllerPorts';

export type RenderBridge = Pick<NativeBridge,
  | 'renderViewport'
  | 'renderCropPreview'
  | 'renderRegion'
  | 'renderPreview'
  | 'computeGlobalHistogram'
  | 'cancel'
  | 'renderViewportRequest'
  | 'computeGlobalHistogramRequest'
  | 'renderPreviewRequest'
  | 'renderRegionRequest'>;

export type { RenderPreviewRequest, RenderRegionRequest };

export function regionFrame(out: Awaited<ReturnType<RenderBridge['renderRegion']>>) {
  return {
    originX: out.originX,
    originY: out.originY,
    width: out.width,
    height: out.height,
    pixelWidth: out.pixelWidth ?? out.width,
    pixelHeight: out.pixelHeight ?? out.height,
    fullWidth: out.fullWidth,
    fullHeight: out.fullHeight,
    rgba: bufferToUint8Array(out.rgba),
    gpuMs: out.gpuMs,
    timings: out.timings,
    bodySupport: out.bodySupport ?? null,
  };
}

export function previewFrame(out: Awaited<ReturnType<RenderBridge['renderPreview']>>) {
  return {
    width: out.width,
    height: out.height,
    rgba: bufferToUint8Array(out.rgba),
    gpuMs: out.gpuMs,
    timings: out.timings,
    histR: out.histR,
    histG: out.histG,
    histB: out.histB,
    histLuma: out.histLuma,
  };
}

/** Compatibility adaptation only; nativeBridge remains the single render scheduler. */
export async function executeNativeViewportRender(
  b: RenderBridge,
  req: RenderViewportRequest,
): Promise<RenderViewportFrame> {
  const interactive = req.interactive ?? false;
  const version = viewportVersion(req);
  if (req.targetEpoch !== undefined && (!Number.isInteger(req.targetEpoch) || req.targetEpoch < 1 || req.targetEpoch > 0xffff_ffff)) {
    throw new Error('invalid render targetEpoch');
  }
  const role: ViewportTextureRole =
    req.role ?? (req.neutralCompare ? 'neutral' : req.uncropped ? 'uncropped' : 'after');
  const quality: ViewportQuality = req.quality ?? (interactive ? 'interactive' : 'exact');
  const roi = req.roi ?? null;
  const fullW = req.fullWidth && req.fullWidth > 0 ? req.fullWidth : (roi?.width ?? req.outputWidth);
  const fullH = req.fullHeight && req.fullHeight > 0 ? req.fullHeight : (roi?.height ?? req.outputHeight);

  if (typeof b.renderViewportRequest === 'function') {
    const dispatched = await b.renderViewportRequest(req);
    if (dispatched.kind === 'region') {
      return { ...version, role, quality: req.uncropped ? 'exact' : quality, ...regionFrame(dispatched.out) };
    }
    const out = dispatched.out;
    const resolvedFullW = req.fullWidth && req.fullWidth > 0 ? req.fullWidth : out.width;
    const resolvedFullH = req.fullHeight && req.fullHeight > 0 ? req.fullHeight : out.height;
    return {
      ...version,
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
      rgba: bufferToUint8Array(out.rgba),
      gpuMs: out.gpuMs,
      timings: out.timings,
    };
  }

  if (req.uncropped) {
    if (roi) throw new Error('Crop preview requires a complete uncropped source');
    if (!b.renderCropPreview) throw new Error('Native crop preview renderer is unavailable');
    const out = await b.renderCropPreview(req.paramsJson, req.curvesJson, req.localCurvesJson,
      req.outputWidth, req.outputHeight, req.neutralCompare);
    return { ...version, role, quality: 'exact', ...regionFrame(out) };
  }

  if (typeof b.renderViewport === 'function') {
    const out = await b.renderViewport(
      req.paramsJson,
      req.curvesJson,
      req.localCurvesJson,
      roi ? roi.originX : 0,
      roi ? roi.originY : 0,
      roi ? roi.width : fullW,
      roi ? roi.height : fullH,
      req.outputWidth,
      req.outputHeight,
      req.neutralCompare,
      interactive,
      req.targetEpoch,
    );
    return { ...version, role, quality, ...regionFrame(out) };
  }

  const isSubRegion = Boolean(
    roi &&
      fullW > 0 &&
      fullH > 0 &&
      (roi.originX > 0 || roi.originY > 0 || roi.width < fullW || roi.height < fullH),
  );
  if (isSubRegion && roi) {
    const out = await b.renderRegion(
      req.paramsJson,
      req.curvesJson,
      req.localCurvesJson,
      roi.originX,
      roi.originY,
      roi.width,
      roi.height,
      req.neutralCompare,
      interactive,
      req.outputWidth,
      req.outputHeight,
    );
    return { ...version, role, quality, ...regionFrame(out) };
  }

  const out = await b.renderPreview(
    req.paramsJson,
    req.curvesJson,
    req.localCurvesJson,
    req.outputWidth,
    req.outputHeight,
    req.neutralCompare,
    interactive,
    true,
  );
  const resolvedFullW = req.fullWidth && req.fullWidth > 0 ? req.fullWidth : out.width;
  const resolvedFullH = req.fullHeight && req.fullHeight > 0 ? req.fullHeight : out.height;
  return {
    ...version,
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
    rgba: bufferToUint8Array(out.rgba),
    gpuMs: out.gpuMs,
    timings: out.timings,
  };
}

export async function executeNativeGlobalHistogram(
  b: RenderBridge,
  req: GlobalHistogramRequest,
): Promise<GlobalHistogramResult> {
  const version = viewportVersion(req);
  const maxEdge = req.maxEdge ?? 512;
  const out = typeof b.computeGlobalHistogramRequest === 'function'
    ? await b.computeGlobalHistogramRequest(req)
    : typeof b.computeGlobalHistogram === 'function'
      ? await b.computeGlobalHistogram(req.paramsJson, req.curvesJson, req.localCurvesJson, maxEdge)
      : await b.renderPreview(
        req.paramsJson,
        req.curvesJson,
        req.localCurvesJson,
        maxEdge,
        maxEdge,
        req.neutralCompare ?? false,
        false,
        false,
      );
  return {
    ...version,
    histR: out.histR,
    histG: out.histG,
    histB: out.histB,
    histLuma: out.histLuma,
    gpuMs: out.gpuMs,
    timings: out.timings,
  };
}
