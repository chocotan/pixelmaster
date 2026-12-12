import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import type { RenderVersion } from '../../electron-src/renderProtocol';
import type {
  AdjustParams,
  BackendInfo,
  CurveBank,
  InspectorTab,
  LoadedPhotoInfo,
  PhotoRecord,
} from '../types/editor';
import { computePhotoExtent, toPreviewParams } from '../state/renderHelpers';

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
  dcpProfilePathRef: React.MutableRefObject<string | null>;
  localCurvesRef: React.MutableRefObject<Record<string, CurveBank>>;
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
      onRenderFrameChange: (f, crop) => callbackProxyRef.current.onRenderFrameChange?.(f, crop),
      onBeforeFrameChange: (f) => callbackProxyRef.current.onBeforeFrameChange?.(f),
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
    });
    // Seed once; subsequent edit targets belong to explicit controller commands.
    controllerRef.current.params = params;
    controllerRef.current.curves = curves;
    controllerRef.current.localCurves = localCurvesRef.current ?? localCurves;
  }
  const ctrl = controllerRef.current;
  const snapshot = useSyncExternalStore(ctrl.presenter.subscribe, ctrl.presenter.getPresented);
  const afterFrame = useMemo(() => ctrl.getAfterFrame(), [ctrl, snapshot, globalHist]);
  const beforeFrame = useMemo(() => ctrl.getBeforeFrame(), [ctrl, snapshot, originalHist]);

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
    getDcpProfilePath: () => dcpProfilePathRef.current,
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

  const cameraInputsRef = useRef({ viewportSize, dpr, cropEditing: tab === 'crop' });
  cameraInputsRef.current = { viewportSize, dpr, cropEditing: tab === 'crop' };

  useEffect(() => {
    const { zoom, pan } = editorStore.getState();
    ctrl.updateCamera({
      viewportSize,
      dpr,
      zoom,
      pan,
      cropEditing: tab === 'crop',
    });
  }, [ctrl, viewportSize, dpr, tab]);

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
      nextLocalCurves: Record<string, CurveBank> = localCurvesRef.current,
      settled = true,
      onSettled?: () => void,
    ) => {
      ctrl.scheduleRender(nextParams, nextCurves, mode, nextLocalCurves, settled, onSettled);
    },
    [ctrl, localCurvesRef],
  );

  const switchCompare = useCallback(
    (mode: 'none' | 'before' | 'split') => ctrl.switchCompare(mode),
    [ctrl],
  );

  const getOverlayVersion = useCallback(() => ctrl.getTargetVersion(), [ctrl]);

  const targetVersion: RenderVersion = {
    photoEpoch: ctrl.photoEpoch,
    recipeRevision: ctrl.intentSeq,
    geometryRevision: ctrl.geometryRevision,
  };
  const photoExtent = computePhotoExtent(
    activeMeta,
    params ? toPreviewParams(params, tab === 'crop') : null,
  );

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
