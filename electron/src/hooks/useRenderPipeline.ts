import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import type { RenderVersion } from '../../shared/renderProtocol';
import type {
  AdjustParams,
  BackendInfo,
  CurveBank,
  InspectorTab,
  LoadedPhotoInfo,
  PhotoRecord,
} from '../types/editor';
import { croppedCanvasSize, uncroppedCanvasSize } from '../viewport/viewMath';

import { editorActions, editorStore, useEditorStore } from '../store/editorStore';
import {
  ViewportController,
  type GlobalHistogramData,
  type ViewportControllerCallbacks,
} from '../viewport/ViewportController';

export interface OriginalHist {
  histR: number[];
  histG: number[];
  histB: number[];
  histLuma: number[];
}

export interface UseRenderPipelineOptions {
  activePhoto: PhotoRecord | null;
  activeMeta: LoadedPhotoInfo | null;
  params: AdjustParams | null;
  curves: CurveBank;
  localCurves: Record<string, CurveBank>;
  backend: BackendInfo | null;
  tab: InspectorTab;
  viewportSize: { width: number; height: number };
  dcpProfilePathRef?: React.MutableRefObject<string | null>;
  localCurvesRef?: React.MutableRefObject<Record<string, CurveBank>>;
  setPhotoLoading: React.Dispatch<React.SetStateAction<boolean>>;
  setErrorMsg: React.Dispatch<React.SetStateAction<string | null>>;
}

function makePropRef<T>(getter: () => T, setter: (v: T) => void): React.MutableRefObject<T> {
  return {
    get current() {
      return getter();
    },
    set current(value: T) {
      setter(value);
    },
  };
}

/**
 * Concise React adapter over `ViewportController` + `AtomicPresenter`.
 * Owns zero duplicate preview/tile state; bridges React UI props and native hooks cleanly.
 */
export function useRenderPipeline({
  activePhoto,
  activeMeta,
  params,
  curves,
  localCurves,
  backend,
  tab,
  viewportSize,
  dcpProfilePathRef,
  localCurvesRef,
  setPhotoLoading,
  setErrorMsg,
}: UseRenderPipelineOptions) {
  const [globalHist, setGlobalHist] = useState<OriginalHist | null>(null);
  const [originalHist, setOriginalHist] = useState<OriginalHist | null>(null);
  const [rendering, setRendering] = useState(false);
  const [basePaintEpoch, setBasePaintEpoch] = useState(0);
  const [compareMode, setCompareMode] = useState<'none' | 'before' | 'split'>('none');
  const [dpr, setDpr] = useState(() => typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1);

  const overlayFrame = useEditorStore((s) => s.overlayFrame);

  const callbackProxyRef = useRef<ViewportControllerCallbacks>({});
  const controllerRef = useRef<ViewportController | null>(null);
  if (!controllerRef.current) {
    controllerRef.current = new ViewportController({
      onGlobalHistChange: (h) => callbackProxyRef.current.onGlobalHistChange?.(h),
      onOriginalHistChange: (h) => callbackProxyRef.current.onOriginalHistChange?.(h),
      onRenderingChange: (r) => callbackProxyRef.current.onRenderingChange?.(r),
      onPhotoLoadingChange: (l) => callbackProxyRef.current.onPhotoLoadingChange?.(l),
      onBasePreviewReady: () => callbackProxyRef.current.onBasePreviewReady?.(),
      onOriginalPreviewReady: () => callbackProxyRef.current.onOriginalPreviewReady?.(),
      getCacheEpoch: () => callbackProxyRef.current.getCacheEpoch?.() ?? 1,
      onExactPreviewReady: () => callbackProxyRef.current.onExactPreviewReady?.(),
      onBodySupportChange: (s) => callbackProxyRef.current.onBodySupportChange?.(s),
      onCompareModeChange: (m) => callbackProxyRef.current.onCompareModeChange?.(m),
      onError: (msg) => callbackProxyRef.current.onError?.(msg),
      getAnalysisKey: () => callbackProxyRef.current.getAnalysisKey?.() ?? 'none',
      getDcpProfilePath: () => callbackProxyRef.current.getDcpProfilePath?.() ?? null,
      getDcpEvidence: (p) => callbackProxyRef.current.getDcpEvidence?.(p) ?? null,
      getSourceIdentity: () => callbackProxyRef.current.getSourceIdentity?.() ?? null,
    });
    // Seed once; subsequent edit targets belong to explicit controller commands.
    controllerRef.current.params = params;
    controllerRef.current.curves = curves;
    controllerRef.current.localCurves = localCurvesRef?.current ?? localCurves;
  }
  const ctrl = controllerRef.current;
  // A covered camera move updates viewportSeq but keeps the same image buffer.
  const afterPixels = useSyncExternalStore(ctrl.presenter.subscribe, () => {
    const scene = ctrl.presenter.getPresented();
    return (scene.view?.cropEditing ? scene.uncroppedOverview : scene.afterViewport)?.rgba;
  });
  const beforePixels = useSyncExternalStore(ctrl.presenter.subscribe, () => ctrl.presenter.getPresented().neutralBefore?.rgba);
  const afterFrame = useMemo(() => ctrl.getAfterFrame(), [ctrl, afterPixels]);
  const beforeFrame = useMemo(() => ctrl.getBeforeFrame(), [ctrl, beforePixels]);

  const photoEpoch = useMemo(() => makePropRef(() => ctrl.photoEpoch, (v) => { ctrl.photoEpoch = v; }), [ctrl]);
  const nativeReadyEpoch = useMemo(
    () => makePropRef(() => ctrl.nativeReadyEpoch, (v) => { ctrl.nativeReadyEpoch = v; }),
    [ctrl],
  );
  const compareModeRef = useMemo(
    () => makePropRef(() => ctrl.compareMode, (v) => { ctrl.compareMode = v; }),
    [ctrl],
  );
  const recipeRevisionRef = useMemo(
    () => makePropRef(() => ctrl.intentSeq, (v) => { ctrl.intentSeq = v; }),
    [ctrl],
  );
  const paramsRef = useMemo(() => makePropRef(() => ctrl.params, (v) => { ctrl.params = v; }), [ctrl]);
  const curvesRef = useMemo(() => makePropRef(() => ctrl.curves, (v) => { ctrl.curves = v; }), [ctrl]);
  const activeMetaRef = useMemo(
    () => makePropRef(() => ctrl.activeMeta, (v) => { ctrl.activeMeta = v; }),
    [ctrl],
  );

  const getDraftMaxEdge = useCallback(
    (nextParams?: AdjustParams | null) => ctrl.getDraftMaxEdge(nextParams),
    [ctrl],
  );
  const getSettledMaxEdge = useCallback(
    (nextParams?: AdjustParams | null) => ctrl.getSettledMaxEdge(nextParams),
    [ctrl],
  );

  callbackProxyRef.current = {
    onGlobalHistChange: (hist: GlobalHistogramData | null) => {
      setGlobalHist(
        hist
          ? { histR: hist.histR, histG: hist.histG, histB: hist.histB, histLuma: hist.histLuma }
          : null,
      );
    },
    onOriginalHistChange: (hist: GlobalHistogramData | null) => {
      setOriginalHist(
        hist
          ? { histR: hist.histR, histG: hist.histG, histB: hist.histB, histLuma: hist.histLuma }
          : null,
      );
    },
    onRenderingChange: setRendering,
    onPhotoLoadingChange: setPhotoLoading,
    onBasePreviewReady: () => setBasePaintEpoch(ctrl.photoEpoch),
    onOriginalPreviewReady: () => {
      setBasePaintEpoch(ctrl.photoEpoch);
      editorActions.setPhotoStage('source_ready');
    },
    getCacheEpoch: () => editorStore.getState().targetEpochByPhoto[ctrl.activePhotoPath ?? ''] ?? 1,
    onExactPreviewReady: () => {
      setBasePaintEpoch(ctrl.photoEpoch);
      editorActions.setPhotoStage('exact_preview_ready');
    },
    onBodySupportChange: (support) => editorActions.setBodySupport(support),
    onCompareModeChange: setCompareMode,
    onError: setErrorMsg,
    getAnalysisKey: () => {
      const a = editorStore.getState().aiSummary;
      return a ? `${a.facesCount}:${a.posesCount}:${a.hasMasks}` : 'none';
    },
    getDcpProfilePath: () => dcpProfilePathRef?.current ?? editorStore.getState().dcpProfilePath,
    getDcpEvidence: (dcpPath: string) => editorStore.getState().dcpEvidenceByPath[dcpPath] ?? null,
    getSourceIdentity: () => ctrl.activeMeta?.sourceSha256 ?? null,
  };

  ctrl.activePhotoPath = activePhoto?.path ?? null;
  ctrl.backend = backend;
  ctrl.activeMeta = activeMeta;

  useEffect(() => {
    const updateDpr = () => setDpr(window.devicePixelRatio || 1);
    const resolution = window.matchMedia?.(`(resolution: ${dpr}dppx)`);
    resolution?.addEventListener('change', updateDpr);
    window.addEventListener('resize', updateDpr);
    return () => {
      resolution?.removeEventListener('change', updateDpr);
      window.removeEventListener('resize', updateDpr);
    };
  }, [dpr]);

  const cropEditing = tab === 'crop';
  const cameraInputsRef = useRef({ viewportSize, dpr, cropEditing });
  cameraInputsRef.current = { viewportSize, dpr, cropEditing };

  useEffect(() => {
    const { zoom, pan } = editorStore.getState();
    ctrl.updateCamera({
      viewportSize,
      dpr,
      zoom,
      pan,
      cropEditing,
    });
  }, [ctrl, viewportSize, dpr, cropEditing]);

  useEffect(() => {
    let prevZoom = editorStore.getState().zoom;
    let prevPan = editorStore.getState().pan;
    return editorStore.subscribe(() => {
      const { zoom, pan } = editorStore.getState();
      if (zoom !== prevZoom || pan !== prevPan) {
        prevZoom = zoom;
        prevPan = pan;
        ctrl.updateCamera({
          ...cameraInputsRef.current,
          zoom,
          pan,
        });
      }
    });
  }, [ctrl]);

  useEffect(() => {
    ctrl.setOverlayMask(overlayFrame, overlayFrame?.photoEpoch ?? ctrl.photoEpoch);
  }, [ctrl, overlayFrame]);

  useEffect(() => () => ctrl.dispose(), [ctrl]);

  const invalidateRecipeCaches = useCallback((bumpGeometry = true) => {
    ctrl.invalidateRecipeCaches(bumpGeometry);
  }, [ctrl]);

  const invalidateRenderPipeline = useCallback((nextPhotoPath?: string | null, editedCacheEligible = true) => {
    setBasePaintEpoch(0);
    const fallbackPath = editorStore.getState().photos[editorStore.getState().activeIndex]?.path ?? null;
    return ctrl.invalidatePhoto(nextPhotoPath !== undefined ? nextPhotoPath : fallbackPath, editedCacheEligible);
  }, [ctrl]);

  const markNativeReady = useCallback(
    (epoch: number, meta: LoadedPhotoInfo) => ctrl.markNativeReady(epoch, meta),
    [ctrl],
  );

  const prepareBeforeFrame = useCallback(
    (nextParams: AdjustParams, epoch: number, _edge: number, interactive = false) =>
      ctrl.prepareBeforeFrame(nextParams, epoch, interactive),
    [ctrl],
  );

  const scheduleRender = useCallback(
    (
      nextParams: AdjustParams,
      nextCurves: CurveBank,
      mode: 'none' | 'before' | 'split',
      nextLocalCurves: Record<string, CurveBank> = localCurvesRef?.current ?? editorStore.getState().localCurves,
      settled = true,
      onSettled?: () => void,
    ) => {
      // A tab command can schedule its frame before React runs the camera effect.
      ctrl.scheduleRender(nextParams, nextCurves, mode, nextLocalCurves, settled, onSettled,
        editorStore.getState().tab === 'crop');
    },
    [ctrl, localCurvesRef],
  );

  const switchCompare = useCallback(
    (mode: 'none' | 'before' | 'split') => ctrl.switchCompare(mode),
    [ctrl],
  );

  const getOverlayVersion = useCallback(() => ctrl.getTargetVersion(), [ctrl]);

  const targetVersion = useMemo<RenderVersion>(() => ctrl.getTargetVersion(),
    [ctrl, ctrl.photoEpoch, ctrl.intentSeq, ctrl.geometryRevision]);
  const crop = params?.crop;
  const photoExtent = useMemo(() => activeMeta && crop
    ? (cropEditing ? uncroppedCanvasSize : croppedCanvasSize)(activeMeta, crop)
    : null, [activeMeta, crop, cropEditing]);

  return {
    presenter: ctrl.presenter,
    afterFrame,
    beforeFrame,
    targetVersion,
    getOverlayVersion,
    invalidateRecipeCaches,
    globalHist,
    originalHist,
    setOriginalHist,
    rendering,
    basePaintEpoch,
    compareMode,
    compareModeRef,
    setCompareMode,
    photoEpoch,
    nativeReadyEpoch,
    recipeRevisionRef,
    paramsRef,
    curvesRef,
    activeMetaRef,
    photoExtent,
    renderQueue: ctrl.renderQueue,
    comparisonFrames: ctrl.comparisonFrames,
    markNativeReady,
    invalidateRenderPipeline,
    prepareBeforeFrame,
    scheduleRender,
    switchCompare,
    getSettledMaxEdge,
    getDraftMaxEdge,
  };
}
