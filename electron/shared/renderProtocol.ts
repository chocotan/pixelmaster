/** Support from the exact dense warp used by the accepted native frame. */
export interface BodyFeatureSupport {
  featureKey: string;
  status: 'inactive' | 'applied' | 'notApplicable';
  applied: boolean;
  reason: string;
  requestedValue: number;
}

export interface BodySupportReport {
  features: BodyFeatureSupport[];
}

export interface WarpGridOutput {
  width: number;
  height: number;
  data: Uint8Array;
  bodySupport?: BodySupportReport | null;
}

/** Request identity survives IPC independently of native cache/content identity. */
export interface RenderVersion {
  traceId?: number;
  photoEpoch?: number;
  recipeRevision?: number;
  geometryRevision?: number;
}

/** Explicit source and projection captured before an overlay enters the native queue. */
export interface LocalOverlayRequest extends RenderVersion {
  paramsJson: string;
  sourcePath: string;
}

/** Extended version tuple used by the single-viewport presenter and IPC transport. */
export interface ViewportVersion extends RenderVersion {
  intentSeq?: number;
  viewportSeq?: number;
}

export type ViewportTextureRole = 'after' | 'neutral' | 'uncropped' | 'overlay';
export type ViewportQuality = 'proxy' | 'interactive' | 'exact';

export interface ViewportRoi {
  originX: number;
  originY: number;
  width: number;
  height: number;
}

export interface RenderPreviewRequest extends RenderVersion {
  paramsJson: string;
  curvesJson: string | null;
  localCurvesJson: string | null;
  maxWidth: number;
  maxHeight: number;
  neutralCompare: boolean;
  interactive?: boolean;
  skipHistogram?: boolean;
}

export interface RenderRegionRequest extends RenderVersion {
  paramsJson: string;
  curvesJson: string | null;
  localCurvesJson: string | null;
  originX: number;
  originY: number;
  width: number;
  height: number;
  outputWidth?: number;
  outputHeight?: number;
  neutralCompare: boolean;
  interactive?: boolean;
}

export interface RenderViewportRequest extends ViewportVersion {
  /** Full-frame material for camera motion only, preemptible by foreground work. */
  cameraOverview?: boolean;
  /** Cache publication epoch, not part of the display version. */
  targetEpoch?: number;
  paramsJson: string;
  curvesJson: string | null;
  localCurvesJson: string | null;
  role?: ViewportTextureRole;
  neutralCompare: boolean;
  uncropped?: boolean;
  interactive?: boolean;
  quality?: ViewportQuality;
  roi?: ViewportRoi | null;
  outputWidth: number;
  outputHeight: number;
  fullWidth?: number;
  fullHeight?: number;
}

export interface MainProcessTiming {
  requestId: number;
  wallMs: number;
}

export interface RenderViewportFrame extends ViewportVersion {
  /** Absent on older backends and bitmap caches; consumers must clear previous evidence. */
  bodySupport?: BodySupportReport | null;
  /** Main-process MessagePort handler duration (main clock domain, never subtracted from renderer timestamps). */
  mainProcess?: MainProcessTiming;
  role: ViewportTextureRole;
  quality: ViewportQuality;
  originX: number;
  originY: number;
  width: number;
  height: number;
  pixelWidth: number;
  pixelHeight: number;
  fullWidth: number;
  fullHeight: number;
  rgba: Uint8Array;
  gpuMs: number;
  timings?: Record<string, unknown>;
  contentDigest?: string;
}

export interface GlobalHistogramRequest extends ViewportVersion {
  paramsJson: string;
  curvesJson: string | null;
  localCurvesJson: string | null;
  neutralCompare?: boolean;
  maxEdge?: number;
}

export interface GlobalHistogramResult extends ViewportVersion {
  histR: number[];
  histG: number[];
  histB: number[];
  histLuma: number[];
  gpuMs?: number;
  timings?: Record<string, unknown>;
}

/** Trace IDs do not affect content publication; all three document revisions must match. */
export function sameRenderVersion(
  expected: Required<Omit<RenderVersion, 'traceId'>>,
  actual: Required<Omit<RenderVersion, 'traceId'>>,
): boolean {
  return (
    expected.photoEpoch === actual.photoEpoch &&
    expected.recipeRevision === actual.recipeRevision &&
    expected.geometryRevision === actual.geometryRevision
  );
}

/** Strict 4-tuple comparison for viewport frames. */
export function sameViewportVersion(
  expected: Required<Pick<ViewportVersion, 'photoEpoch' | 'intentSeq' | 'geometryRevision' | 'viewportSeq'>>,
  actual: Required<Pick<ViewportVersion, 'photoEpoch' | 'intentSeq' | 'geometryRevision' | 'viewportSeq'>>,
): boolean {
  return (
    expected.photoEpoch === actual.photoEpoch &&
    expected.intentSeq === actual.intentSeq &&
    expected.geometryRevision === actual.geometryRevision &&
    expected.viewportSeq === actual.viewportSeq
  );
}

/** Validate optional identities at the process boundary before native work starts. */
export function renderVersion(request: RenderVersion): RenderVersion {
  const version: RenderVersion = {};
  for (const key of ['traceId', 'photoEpoch', 'recipeRevision', 'geometryRevision'] as const) {
    const value = request[key];
    if (value === undefined) continue;
    if (!Number.isSafeInteger(value) || value < 0) throw new Error(`invalid render ${key}`);
    version[key] = value;
  }
  return version;
}

/** Validate viewport request identities including intentSeq and viewportSeq. */
export function viewportVersion(request: ViewportVersion): ViewportVersion {
  const version: ViewportVersion = renderVersion(request);
  for (const key of ['intentSeq', 'viewportSeq'] as const) {
    const value = request[key];
    if (value === undefined) continue;
    if (!Number.isSafeInteger(value) || value < 0) throw new Error(`invalid render ${key}`);
    version[key] = value;
  }
  return version;
}

export interface WarpGridRequest {
  baseParamsJson: string;
  liveParamsJson: string;
  gridW?: number;
  gridH?: number;
}

/**
 * Explicit named native operation intent passed from `nativeBridge` to `renderScheduler`.
 * Keeps scheduling priority and preemption independent of positional N-API argument indices.
 */
export type NativeOperationIntent =
  | { kind: 'independent'; method: string }
  | { kind: 'analyze' }
  | { kind: 'loadPhoto' }
  | { kind: 'close' }
  | { kind: 'renderViewport'; neutralCompare: boolean; interactive: boolean; cameraOverview?: boolean }
  | { kind: 'renderCropPreview'; neutralCompare: boolean }
  | { kind: 'renderPreview'; neutralCompare: boolean; interactive: boolean; skipHistogram: boolean; blendKey?: string }
  | { kind: 'renderRegion'; interactive: boolean }
  | { kind: 'computeGlobalHistogram' }
  | { kind: 'localOverlay' }
  | { kind: 'liquifyOverlay' }
  | { kind: 'manualCommand'; action: string | null }
  | { kind: 'applyDocumentState' }
  | { kind: 'planSyncPrebake' }
  | { kind: 'prebakeTargetPhoto' }
  | { kind: 'prewarmStartupModels' }
  | { kind: 'trimIdleResources' }
  | { kind: 'serialDefault' };
