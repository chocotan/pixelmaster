import { useCallback, useRef, useState } from 'react';
import type {
  AdjustParams,
  BackendInfo,
  CropSettings,
  CurveBank,
  InspectorTab,
  LoadedPhotoInfo,
  PhotoRecord,
  RegionFrame,
  RenderFrame,
} from '../types/editor';
import type { LiveGpuPreview } from '../components/CanvasViewport';
import { editorStore } from '../store/editorStore';
import { createRenderScheduler } from '../state/renderScheduler';
import { comparisonFrameKey, createComparisonFrameCache } from '../state/comparisonFrame';
import { classifyLiveDelta } from '../state/liveGpuPreview';
import { selectPreviewStrategy } from '../state/previewStrategies';
import { editorEventBus } from '../state/eventBus';
import {
  computeAdaptiveDraftEdge,
  computePhotoExtent,
  computeRegionViewport,
  hasAiRetouchParams,
  retouchModelSig,
  toPreviewParams,
} from '../state/renderHelpers';
import { useRegionTilePump } from './useRegionTilePump';
import { useLiveWarpGrid } from './render/useLiveWarpGrid';
import { useRetouchBlend } from './render/useRetouchBlend';
import { photoPreviewCache } from '../state/photoPreviewCache';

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
  zoom: number;
  pan: { x: number; y: number };
  viewportSize: { width: number; height: number };
  dcpProfilePathRef: React.MutableRefObject<string | null>;
  localCurvesRef: React.MutableRefObject<Record<string, CurveBank>>;
  setPhotoLoading: React.Dispatch<React.SetStateAction<boolean>>;
  setErrorMsg: React.Dispatch<React.SetStateAction<string | null>>;
}

export function useRenderPipeline({
  activePhoto,
  activeMeta,
  params,
  curves,
  localCurves,
  backend,
  tab,
  zoom,
  pan,
  viewportSize,
  dcpProfilePathRef,
  localCurvesRef,
  setPhotoLoading,
  setErrorMsg,
}: UseRenderPipelineOptions) {
  const [afterFrame, setAfterFrame] = useState<RenderFrame | null>(null);
  const [afterFrameCrop, setAfterFrameCrop] = useState<CropSettings | null>(null);
  const [beforeFrame, setBeforeFrame] = useState<RenderFrame | null>(null);
  const [regionTiles, setRegionTiles] = useState<RegionFrame[]>([]);
  const [beforeRegionFrame, setBeforeRegionFrame] = useState<RegionFrame | null>(null);
  const [regionLoading, setRegionLoading] = useState(false);
  const [liveGpuPreview, setLiveGpuPreview] = useState<LiveGpuPreview | null>(null);
  const [originalHist, setOriginalHist] = useState<OriginalHist | null>(null);
  const [rendering, setRendering] = useState(false);

  const [compareMode, setCompareModeState] = useState<'none' | 'before' | 'split'>('none');
  const compareModeRef = useRef<'none' | 'before' | 'split'>('none');
  const setCompareMode = useCallback((mode: 'none' | 'before' | 'split') => {
    compareModeRef.current = mode;
    setCompareModeState(mode);
  }, []);

  // Latest-value refs for async callbacks
  const tabRef = useRef(tab);
  tabRef.current = tab;
  const zoomRef = useRef(zoom);
  zoomRef.current = zoom;
  const panRef = useRef(pan);
  panRef.current = pan;
  const viewportSizeRef = useRef(viewportSize);
  viewportSizeRef.current = viewportSize;
  const backendRef = useRef(backend);
  backendRef.current = backend;
  const activeMetaRef = useRef(activeMeta);
  activeMetaRef.current = activeMeta;
  const activePhotoPathRef = useRef(activePhoto?.path ?? null);
  activePhotoPathRef.current = activePhoto?.path ?? null;
  const afterFrameRef = useRef(afterFrame);
  afterFrameRef.current = afterFrame;
  const beforeFrameRef = useRef(beforeFrame);
  beforeFrameRef.current = beforeFrame;
  const regionTilesRef = useRef<RegionFrame[]>(regionTiles);
  regionTilesRef.current = regionTiles;
  const beforeRegionFrameRef = useRef<RegionFrame | null>(beforeRegionFrame);
  beforeRegionFrameRef.current = beforeRegionFrame;
  const paramsRef = useRef(params);
  paramsRef.current = params;
  const curvesRef = useRef(curves);
  curvesRef.current = curves;

  // Render epoch & caching refs
  const photoEpoch = useRef(0);
  const regionSeq = useRef(0);
  const regionRecipeSeq = useRef(0);
  const regionTilesSeqRef = useRef(0);
  const regionTileCacheRef = useRef<Map<string, RegionFrame>>(new Map());
  const regionTileSeqsRef = useRef<Map<string, number>>(new Map());
  const regionCoordKeyRef = useRef<string | null>(null);
  const lastRenderedRegionSigRef = useRef<string | null>(null);
  const lastExactRetouchSigRef = useRef<string | null>(null);
  const [comparisonFrames] = useState(() => createComparisonFrameCache<RenderFrame>());
  const wantedBeforeKey = useRef<string | null>(null);
  const beforeRegionKeyRef = useRef<string | null>(null);
  const failedRegionKeyRef = useRef<string | null>(null);
  const effectRevision = useRef(0);
  const afterDirty = useRef(true);
  const nativeReadyEpoch = useRef(-1);
  const [renderQueue] = useState(() =>
    createRenderScheduler(
      () => photoEpoch.current,
      () => setRendering(false),
      () => {
        void window.pixelmaster?.cancelRender?.().catch(() => {});
      },
    ),
  );
  const lastDraftMsRef = useRef(0);
  const lastRegionMsRef = useRef(0);
  const regionPumpRunningRef = useRef(false);
  const beforePrewarmTimerRef = useRef<number | null>(null);

  const settledFrameParamsRef = useRef<AdjustParams | null>(null);
  const settledFrameCurvesRef = useRef<CurveBank | null>(null);
  const settledFrameLocalCurvesRef = useRef<Record<string, CurveBank> | null>(null);

  const getDraftMaxEdge = useCallback((nextParams?: AdjustParams | null) => {
    return computeAdaptiveDraftEdge(
      viewportSizeRef.current.width,
      viewportSizeRef.current.height,
      window.devicePixelRatio || 1,
      Boolean(nextParams && hasAiRetouchParams(nextParams)),
      lastDraftMsRef.current,
    );
  }, []);

  const {
    enqueueLiveWarpGrid,
    rebaseWarpAfterSettle,
    cancelPendingWarp,
    resetWarpState,
  } = useLiveWarpGrid({
    photoEpoch,
    nativeReadyEpoch,
    settledFrameParamsRef,
    paramsRef,
    setLiveGpuPreview,
  });

  const {
    applyOrWarmRetouchBlend,
    cancelWarming: cancelRetouchBlendWarming,
    resetBlendCache: invalidateRetouchBlendCache,
  } = useRetouchBlend({
    photoEpoch,
    afterFrameRef,
    getDraftMaxEdge,
    setLiveGpuPreview,
  });

  const clearRegionTiles = useCallback(() => {
    regionTilesSeqRef.current = 0;
    regionTileCacheRef.current.clear();
    regionTileSeqsRef.current.clear();
    lastRenderedRegionSigRef.current = null;
    setRegionTiles([]);
  }, []);

  const upsertRegionTiles = useCallback(
    (incoming: RegionFrame[], seq: number, replaceExisting: boolean) => {
      if (replaceExisting) {
        regionTileCacheRef.current.clear();
        regionTileSeqsRef.current.clear();
      } else if (incoming.length > 0) {
        // Prune any older-recipe tiles whose geometry overlaps incoming tiles so mixed
        // gridStep (1536 vs 1024) or mixed retouch states can NEVER coexist side-by-side.
        for (const [existingKey, existingTile] of Array.from(regionTileCacheRef.current.entries())) {
          if (regionTileSeqsRef.current.get(existingKey) === seq) continue;
          const ex0 = existingTile.originX;
          const ey0 = existingTile.originY;
          const ex1 = ex0 + existingTile.width;
          const ey1 = ey0 + existingTile.height;
          const overlaps = incoming.some((inc) => {
            const ix0 = inc.originX;
            const iy0 = inc.originY;
            const ix1 = ix0 + inc.width;
            const iy1 = iy0 + inc.height;
            return ex0 < ix1 && ex1 > ix0 && ey0 < iy1 && ey1 > iy0;
          });
          if (overlaps) {
            regionTileCacheRef.current.delete(existingKey);
            regionTileSeqsRef.current.delete(existingKey);
          }
        }
      }
      regionTilesSeqRef.current = seq;
      for (const tile of incoming) {
        const k = `${tile.originX},${tile.originY},${tile.width},${tile.height}`;
        regionTileCacheRef.current.delete(k);
        regionTileCacheRef.current.set(k, tile);
        regionTileSeqsRef.current.set(k, seq);
      }
      while (regionTileCacheRef.current.size > 64) {
        const oldest = regionTileCacheRef.current.keys().next().value;
        if (oldest === undefined) break;
        regionTileCacheRef.current.delete(oldest);
        regionTileSeqsRef.current.delete(oldest);
      }
      setRegionTiles(Array.from(regionTileCacheRef.current.values()));
    },
    [],
  );

  const invalidateRenderPipeline = useCallback(() => {
    const epoch = ++photoEpoch.current;
    regionSeq.current += 1;
    regionRecipeSeq.current += 1;
    regionTilesSeqRef.current = 0;
    regionTileCacheRef.current.clear();
    regionTileSeqsRef.current.clear();
    regionCoordKeyRef.current = null;
    lastRenderedRegionSigRef.current = null;
    lastExactRetouchSigRef.current = null;
    lastDraftMsRef.current = 0;
    lastRegionMsRef.current = 0;
    regionPumpRunningRef.current = false;
    if (beforePrewarmTimerRef.current !== null) {
      window.clearTimeout(beforePrewarmTimerRef.current);
      beforePrewarmTimerRef.current = null;
    }
    renderQueue.clear();
    comparisonFrames.clear();
    wantedBeforeKey.current = null;
    beforeRegionKeyRef.current = null;
    failedRegionKeyRef.current = null;
    effectRevision.current += 1;
    afterDirty.current = true;
    nativeReadyEpoch.current = -1;
    setRegionTiles([]);
    setBeforeRegionFrame(null);
    setRegionLoading(false);
    setPhotoLoading(false);
    setLiveGpuPreview(null);
    setAfterFrameCrop(null);
    settledFrameParamsRef.current = null;
    settledFrameCurvesRef.current = null;
    settledFrameLocalCurvesRef.current = null;
    resetWarpState();
    invalidateRetouchBlendCache();
    setOriginalHist(null);
    setRendering(false);
    editorEventBus.emit({ type: 'render:invalidated', epoch });
    return epoch;
  }, [renderQueue, comparisonFrames, setPhotoLoading, resetWarpState, invalidateRetouchBlendCache]);

  const getSettledMaxEdge = useCallback((nextParams?: AdjustParams | null, _zoomed = false) => {
    if (nextParams && hasAiRetouchParams(nextParams)) {
      return 2048;
    }
    return 2560;
  }, []);

  const prepareBeforeFrame = useCallback(
    (nextParams: AdjustParams, epoch: number, edge: number) => {
      const key = comparisonFrameKey(epoch, nextParams, edge, dcpProfilePathRef.current);
      return comparisonFrames
        .prepare(key, () =>
          window.pixelmaster.renderPreview({
            paramsJson: JSON.stringify(nextParams),
            curvesJson: null,
            localCurvesJson: null,
            maxWidth: edge,
            maxHeight: edge,
            neutralCompare: true,
          }),
        )
        .then((frame) => {
          if (
            epoch === photoEpoch.current &&
            nativeReadyEpoch.current === epoch &&
            wantedBeforeKey.current === key
          ) {
            setBeforeFrame(frame);
          }
          if (epoch === photoEpoch.current) {
            setOriginalHist({
              histR: frame.histR,
              histG: frame.histG,
              histB: frame.histB,
              histLuma: frame.histLuma,
            });
          }
          return frame;
        });
    },
    [comparisonFrames, dcpProfilePathRef],
  );

  const scheduleRender = useCallback(
    (
      nextParams: AdjustParams,
      nextCurves: CurveBank,
      mode: 'none' | 'before' | 'split',
      nextLocalCurves: Record<string, CurveBank> = localCurvesRef.current,
      settled = true,
    ) => {
      const epoch = photoEpoch.current;
      if (nativeReadyEpoch.current !== epoch) return;
      const revision = ++effectRevision.current;
      afterDirty.current = true;
      // Always read live tab directly from Zustand store so synchronous tab switches
      // (e.g. exiting 'crop' -> immediate scheduleRender) never see stale React prop refs!
      const isCropTab = editorStore.getState().tab === 'crop';
      const effectiveParams = toPreviewParams(nextParams, isCropTab);
      const beforeEdge = 2560;
      const beforeKey = comparisonFrameKey(epoch, effectiveParams, beforeEdge, dcpProfilePathRef.current);
      wantedBeforeKey.current = beforeKey;
      const needsBefore = compareModeRef.current !== 'none';
      if (needsBefore) {
        setBeforeFrame(comparisonFrames.peek(beforeKey) ?? null);
      }
      if (beforePrewarmTimerRef.current !== null) {
        window.clearTimeout(beforePrewarmTimerRef.current);
        beforePrewarmTimerRef.current = null;
      }
      renderQueue.cancelSettled();
      regionSeq.current += 1;
      const canUseLiveGpu =
        Boolean(afterFrameRef.current) &&
        Boolean(settledFrameParamsRef.current) &&
        compareModeRef.current !== 'before' &&
        nextCurves === settledFrameCurvesRef.current &&
        nextLocalCurves === settledFrameLocalCurvesRef.current;

      const decision = selectPreviewStrategy({
        settled,
        canUseLiveGpu,
        settledBase: settledFrameParamsRef.current,
        nextParams,
        backend: backendRef.current,
        activeMeta: activeMetaRef.current,
        hasRegionTiles: regionTilesRef.current.length > 0,
        zoomed: false,
        canDragTiles: false,
      });

      if (settled) {
        if (decision.liveDelta?.kind !== 'warp') {
          cancelPendingWarp();
        }
        cancelRetouchBlendWarming();
      }

      if (decision.strategy === 'noop_unchanged') {
        setLiveGpuPreview(null);
        return;
      }

      if (decision.strategy === 'webgl_warp_grid' && settledFrameParamsRef.current) {
        enqueueLiveWarpGrid(epoch, settledFrameParamsRef.current, nextParams);
        if (decision.shortCircuit) {
          renderQueue.settle(
            epoch,
            () => {
              scheduleRender(nextParams, nextCurves, mode, nextLocalCurves, true);
            },
            220,
          );
          return;
        }
      } else if (
        decision.strategy === 'webgl_color_delta' &&
        decision.liveDelta?.kind === 'color'
      ) {
        setLiveGpuPreview({ colorDelta: decision.liveDelta.delta });
        renderQueue.settle(epoch, () => {
          scheduleRender(nextParams, nextCurves, mode, nextLocalCurves, true);
        });
        return;
      } else if (
        decision.strategy === 'webgl_retouch_blend' &&
        decision.liveDelta?.kind === 'retouchSingle' &&
        settledFrameParamsRef.current
      ) {
        applyOrWarmRetouchBlend(
          epoch,
          decision.liveDelta.field,
          decision.liveDelta.value,
          settledFrameParamsRef.current,
          nextParams,
          nextCurves,
          nextLocalCurves,
        );
        renderQueue.settle(epoch, () => {
          scheduleRender(nextParams, nextCurves, mode, nextLocalCurves, true);
        });
        return;
      } else if (!settled && decision.liveDelta?.kind === 'color') {
        setLiveGpuPreview((prev) => (prev ? null : prev));
      }

      const pJson = JSON.stringify(effectiveParams);
      const cJson = JSON.stringify(nextCurves);
      const lcJson =
        Object.keys(nextLocalCurves).length > 0 ? JSON.stringify(nextLocalCurves) : null;
      const recipeSig = `${epoch}:${pJson}:${cJson}:${lcJson ?? ''}`;
      const curRetouchSig = retouchModelSig(effectiveParams, dcpProfilePathRef.current);
      const colorOnlyDelta =
        hasAiRetouchParams(effectiveParams) && lastExactRetouchSigRef.current === curRetouchSig;
      const useInteractive = !settled || colorOnlyDelta;
      const skipRegionBump =
        settled &&
        regionTilesRef.current.length > 0 &&
        regionTilesSeqRef.current === regionRecipeSeq.current &&
        lastRenderedRegionSigRef.current === recipeSig;
      const recipeSeq = skipRegionBump ? regionRecipeSeq.current : ++regionRecipeSeq.current;
      failedRegionKeyRef.current = null;
      const nextRegionCoordKey = comparisonFrameKey(epoch, effectiveParams, 0, null);
      if (regionCoordKeyRef.current !== nextRegionCoordKey) {
        regionCoordKeyRef.current = nextRegionCoordKey;
        clearRegionTiles();
      }
      setRegionLoading(false);
      const nextBeforeRegionKey = comparisonFrameKey(
        epoch,
        effectiveParams,
        0,
        dcpProfilePathRef.current,
      );
      if (beforeRegionKeyRef.current !== nextBeforeRegionKey) {
        beforeRegionKeyRef.current = nextBeforeRegionKey;
        setBeforeRegionFrame(null);
      }

      if (!settled) {
        renderQueue.settle(epoch, () => {
          scheduleRender(nextParams, nextCurves, mode, nextLocalCurves, true);
        });
      }
      setRendering(compareModeRef.current !== 'before');
      renderQueue.enqueue({
        kind: 'preview',
        epoch,
        onError: (err) => setErrorMsg(String(err)),
        run: async () => {
          if (nativeReadyEpoch.current !== epoch) return;
          if (needsBefore) {
            const before = await prepareBeforeFrame(effectiveParams, epoch, beforeEdge);
            if (epoch !== photoEpoch.current || nativeReadyEpoch.current !== epoch) return;
            if (wantedBeforeKey.current === beforeKey) {
              setAfterFrame((previous) => {
                if (previous) return previous;
                setAfterFrameCrop(effectiveParams.crop);
                return before;
              });
            }
            if (compareModeRef.current === 'before') return;
          }
          const dpr = Math.min(window.devicePixelRatio || 1, 2);
          const zoomedRegion =
            isCropTab || editorStore.getState().tab === 'crop'
              ? null
              : computeRegionViewport(
                  computePhotoExtent(activeMetaRef.current, effectiveParams),
                  afterFrameRef.current,
                  effectiveParams,
                  viewportSizeRef.current,
                  zoomRef.current,
                  panRef.current,
                  dpr,
                );
          if (!settled) {
            const canDragTiles =
              Boolean(zoomedRegion) &&
              (!hasAiRetouchParams(nextParams) || colorOnlyDelta || lastRegionMsRef.current <= 600);
            if (zoomedRegion && canDragTiles) {
              // Single-ROI viewport drag (darktable / PixCake style): render ONE exact
              // visible viewport ROI instead of awaiting 4 sequential 1536px tiles.
              const cell = zoomedRegion.dragTile;
              const tRegStart = performance.now();
              const tile = await window.pixelmaster.renderRegion({
                paramsJson: pJson,
                curvesJson: cJson,
                localCurvesJson: lcJson,
                originX: cell.x0,
                originY: cell.y0,
                width: cell.w,
                height: cell.h,
                neutralCompare: false,
                interactive: true,
              });
              if (
                epoch !== photoEpoch.current ||
                nativeReadyEpoch.current !== epoch ||
                recipeSeq !== regionRecipeSeq.current
              ) {
                return;
              }
              upsertRegionTiles([tile], recipeSeq, true);
              const regWallMs = performance.now() - tRegStart;
              lastRegionMsRef.current = regWallMs;
              editorEventBus.emit({
                type: 'render:completed',
                kind: 'region_draft',
                strategy: 'halide_single_roi_zoom',
                size: `${cell.w}x${cell.h}`,
                wallMs: regWallMs,
                gpuMs: tile.gpuMs,
                ipcMs: regWallMs - tile.gpuMs,
                retouch: hasAiRetouchParams(nextParams),
              });
              failedRegionKeyRef.current = null;
              return;
            }
            if (zoomedRegion && regionTilesRef.current.length > 0) {
              return;
            }
            const edge = getDraftMaxEdge(nextParams);
            const tDraftStart = performance.now();
            const draft = await window.pixelmaster.renderPreview({
              paramsJson: pJson,
              curvesJson: cJson,
              localCurvesJson: lcJson,
              maxWidth: edge,
              maxHeight: edge,
              neutralCompare: false,
              interactive: true,
            });
            if (epoch !== photoEpoch.current) return;
            const wallMs = performance.now() - tDraftStart;
            editorEventBus.emit({
              type: 'render:completed',
              kind: 'preview_draft',
              strategy: 'halide_draft_preview',
              size: `${draft.width}x${draft.height}`,
              wallMs,
              gpuMs: draft.gpuMs,
              ipcMs: wallMs - draft.gpuMs,
              retouch: hasAiRetouchParams(nextParams),
            });
            lastDraftMsRef.current =
              lastDraftMsRef.current > 0
                ? lastDraftMsRef.current * 0.6 + wallMs * 0.4
                : wallMs;
            settledFrameParamsRef.current = nextParams;
            settledFrameCurvesRef.current = nextCurves;
            settledFrameLocalCurvesRef.current = nextLocalCurves;
            setAfterFrame(draft);
            setAfterFrameCrop(effectiveParams.crop);
            setLiveGpuPreview(null);
            setPhotoLoading(false);
            if (revision === effectRevision.current) afterDirty.current = false;
            return;
          }

          // ALWAYS render the full-frame preview FIRST (~27-120ms) and atomically swap it on screen
          // (dropping any stale zoomed tiles from the old recipe) so Reset and slider commits update
          // the entire viewport instantaneously instead of blocking behind 12 sequential 100% tiles!
          // The non-blocking background `useRegionTilePump` then streams crisp 100% tiles on demand.
          const edge = getSettledMaxEdge(nextParams, zoomedRegion !== null);
          const tSettledStart = performance.now();
          const after = await window.pixelmaster.renderPreview({
            paramsJson: pJson,
            curvesJson: cJson,
            localCurvesJson: lcJson,
            maxWidth: edge,
            maxHeight: edge,
            neutralCompare: false,
            interactive: useInteractive,
          });
          if (epoch !== photoEpoch.current) return;
          const settledWallMs = performance.now() - tSettledStart;
          editorEventBus.emit({
            type: 'render:completed',
            kind: 'preview_settled',
            strategy: 'halide_settled_preview',
            size: `${after.width}x${after.height}`,
            wallMs: settledWallMs,
            gpuMs: after.gpuMs,
            ipcMs: settledWallMs - after.gpuMs,
            retouch: hasAiRetouchParams(nextParams),
          });
          if (!skipRegionBump && regionTilesRef.current.length > 0) {
            clearRegionTiles();
          }
          if (!useInteractive && hasAiRetouchParams(nextParams)) {
            lastExactRetouchSigRef.current = curRetouchSig;
          }
          settledFrameParamsRef.current = nextParams;
          settledFrameCurvesRef.current = nextCurves;
          settledFrameLocalCurvesRef.current = nextLocalCurves;
          cancelRetouchBlendWarming();
          setAfterFrame(after);
          setAfterFrameCrop(effectiveParams.crop);
          if (activePhotoPathRef.current) {
            photoPreviewCache.set(activePhotoPathRef.current, {
              frame: after,
              crop: effectiveParams.crop,
            });
          }
          if (
            paramsRef.current === nextParams ||
            JSON.stringify(paramsRef.current) === JSON.stringify(nextParams)
          ) {
            cancelPendingWarp();
            setLiveGpuPreview(null);
          } else if (
            paramsRef.current &&
            classifyLiveDelta(nextParams, paramsRef.current).kind === 'warp'
          ) {
            rebaseWarpAfterSettle(epoch, nextParams, paramsRef.current);
          }
          setPhotoLoading(false);
          if (revision === effectRevision.current) afterDirty.current = false;
          if (!comparisonFrames.peek(beforeKey)) {
            beforePrewarmTimerRef.current = window.setTimeout(() => {
              if (
                epoch === photoEpoch.current &&
                revision === effectRevision.current &&
                !comparisonFrames.peek(beforeKey)
              ) {
                void prepareBeforeFrame(effectiveParams, epoch, beforeEdge).catch(() => {});
              }
            }, 800);
          }
        },
      });
    },
    [
      renderQueue,
      comparisonFrames,
      prepareBeforeFrame,
      getSettledMaxEdge,
      getDraftMaxEdge,
      clearRegionTiles,
      upsertRegionTiles,
      enqueueLiveWarpGrid,
      rebaseWarpAfterSettle,
      cancelPendingWarp,
      applyOrWarmRetouchBlend,
      cancelRetouchBlendWarming,
      dcpProfilePathRef,
      localCurvesRef,
      setPhotoLoading,
      setErrorMsg,
    ],
  );

  const switchCompare = useCallback(
    (mode: 'none' | 'before' | 'split') => {
      setCompareMode(mode);
      editorEventBus.emit({ type: 'compare:changed', mode });
      regionSeq.current += 1;
      if (!params || nativeReadyEpoch.current !== photoEpoch.current) return;
      if (mode === 'before') {
        renderQueue.clear();
        setRendering(false);
      }
      if (mode !== 'none') {
        const epoch = photoEpoch.current;
        const edge = 2560;
        const key = comparisonFrameKey(epoch, params, edge, dcpProfilePathRef.current);
        wantedBeforeKey.current = key;
        const cached = comparisonFrames.peek(key);
        setBeforeFrame(cached ?? null);
        if (!cached) {
          void prepareBeforeFrame(params, epoch, edge).catch((err) => {
            if (epoch === photoEpoch.current && wantedBeforeKey.current === key) {
              setErrorMsg(String(err));
            }
          });
        }
      }
      if (mode !== 'before' && afterDirty.current) {
        scheduleRender(params, curves, mode, localCurvesRef.current);
      }
    },
    [
      params,
      curves,
      renderQueue,
      comparisonFrames,
      prepareBeforeFrame,
      scheduleRender,
      setCompareMode,
      dcpProfilePathRef,
      localCurvesRef,
      setErrorMsg,
    ],
  );

  const photoExtent = computePhotoExtent(
    activeMeta,
    params ? toPreviewParams(params, tab === 'crop') : null,
  );

  const { regionViewportInfo, regionHighResReady } = useRegionTilePump({
    activePhoto,
    activeMeta,
    params,
    curves,
    localCurves,
    afterFrame,
    beforeFrame,
    regionTiles,
    beforeRegionFrame,
    compareMode,
    rendering,
    tab,
    zoom,
    pan,
    viewportSize,
    photoExtent,
    photoEpoch,
    nativeReadyEpoch,
    regionSeq,
    regionRecipeSeq,
    regionTileSeqsRef,
    regionTilesRef,
    beforeRegionFrameRef,
    beforeRegionKeyRef,
    failedRegionKeyRef,
    lastExactRetouchSigRef,
    lastRegionMsRef,
    regionPumpRunningRef,
    paramsRef,
    curvesRef,
    activeMetaRef,
    afterFrameRef,
    beforeFrameRef,
    compareModeRef,
    viewportSizeRef,
    zoomRef,
    panRef,
    dcpProfilePathRef,
    localCurvesRef,
    renderQueue,
    upsertRegionTiles,
    setRegionLoading,
    setBeforeRegionFrame,
    setErrorMsg,
  });

  return {
    afterFrame,
    afterFrameCrop,
    setAfterFrame,
    beforeFrame,
    setBeforeFrame,
    regionTiles,
    beforeRegionFrame,
    setBeforeRegionFrame,
    regionLoading,
    setRegionLoading,
    liveGpuPreview,
    setLiveGpuPreview,
    invalidateRetouchBlendCache,
    originalHist,
    setOriginalHist,
    rendering,
    compareMode,
    compareModeRef,
    setCompareMode,
    photoEpoch,
    nativeReadyEpoch,
    regionSeq,
    beforeRegionKeyRef,
    wantedBeforeKey,
    afterFrameRef,
    beforeFrameRef,
    paramsRef,
    curvesRef,
    activeMetaRef,
    photoExtent,
    regionViewportInfo,
    regionHighResReady,
    renderQueue,
    comparisonFrames,
    clearRegionTiles,
    invalidateRenderPipeline,
    prepareBeforeFrame,
    scheduleRender,
    switchCompare,
    getSettledMaxEdge,
    getDraftMaxEdge,
  };
}
