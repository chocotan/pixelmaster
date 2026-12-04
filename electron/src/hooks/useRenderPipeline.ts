import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  AdjustParams,
  BackendInfo,
  CurveBank,
  InspectorTab,
  LoadedPhotoInfo,
  PhotoRecord,
  RegionFrame,
  RenderFrame,
} from '../types/editor';
import type { LiveGpuPreview } from '../components/CanvasViewport';
import { createRenderScheduler } from '../state/renderScheduler';
import { comparisonFrameKey, createComparisonFrameCache } from '../state/comparisonFrame';
import {
  classifyLiveDelta,
  shouldUseLiveGpuColorShader,
} from '../state/liveGpuPreview';
import {
  computePhotoExtent,
  computeRegionViewport,
  hasAiRetouchParams,
  retouchModelSig,
  toPreviewParams,
} from '../state/renderHelpers';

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

function tilesCoverCell(
  tiles: RegionFrame[],
  cell: { x0: number; y0: number; w: number; h: number },
  estFullW: number,
  estFullH: number,
): boolean {
  return tiles.some(
    (frame) =>
      frame.fullWidth === estFullW &&
      frame.fullHeight === estFullH &&
      frame.originX <= cell.x0 &&
      frame.originY <= cell.y0 &&
      frame.originX + frame.width >= cell.x0 + cell.w &&
      frame.originY + frame.height >= cell.y0 + cell.h,
  );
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
    createRenderScheduler(() => photoEpoch.current, () => setRendering(false)),
  );
  const lastDraftMsRef = useRef(0);
  const lastRegionMsRef = useRef(0);
  const regionPumpRunningRef = useRef(false);
  const beforePrewarmTimerRef = useRef<number | null>(null);

  const settledFrameParamsRef = useRef<AdjustParams | null>(null);
  const settledFrameCurvesRef = useRef<CurveBank | null>(null);
  const settledFrameLocalCurvesRef = useRef<Record<string, CurveBank> | null>(null);
  const warpGridBusyRef = useRef(false);
  const pendingWarpReqRef = useRef<{ epoch: number; baseJson: string; liveJson: string } | null>(null);
  const retouchBlendCacheRef = useRef<{
    key: string;
    frame0: RenderFrame;
    frame100: RenderFrame;
  } | null>(null);
  const retouchBlendWarmingKeyRef = useRef<string | null>(null);
  const retouchBlendLatestValRef = useRef(0);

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
    settledFrameParamsRef.current = null;
    settledFrameCurvesRef.current = null;
    settledFrameLocalCurvesRef.current = null;
    warpGridBusyRef.current = false;
    pendingWarpReqRef.current = null;
    retouchBlendCacheRef.current = null;
    retouchBlendWarmingKeyRef.current = null;
    setOriginalHist(null);
    setRendering(false);
    return epoch;
  }, [renderQueue, comparisonFrames, setPhotoLoading]);

  const getSettledMaxEdge = useCallback((nextParams?: AdjustParams | null, _zoomed = false) => {
    if (nextParams && hasAiRetouchParams(nextParams)) {
      return 2048;
    }
    return 2560;
  }, []);

  const getDraftMaxEdge = useCallback((nextParams?: AdjustParams | null) => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const vpEdge = Math.max(viewportSizeRef.current.width, viewportSizeRef.current.height) * dpr;
    const clampedEdge = Math.min(1536, Math.max(1024, Math.ceil(vpEdge / 64) * 64));
    if (nextParams && hasAiRetouchParams(nextParams)) {
      return Math.min(1280, clampedEdge);
    }
    if (lastDraftMsRef.current > 45) {
      return Math.min(1024, clampedEdge);
    }
    return clampedEdge;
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
      const beforeEdge = 2560;
      const beforeKey = comparisonFrameKey(epoch, nextParams, beforeEdge, dcpProfilePathRef.current);
      wantedBeforeKey.current = beforeKey;
      setBeforeFrame(comparisonFrames.peek(beforeKey) ?? null);
      if (beforePrewarmTimerRef.current !== null) {
        window.clearTimeout(beforePrewarmTimerRef.current);
        beforePrewarmTimerRef.current = null;
      }
      const needsBefore = compareModeRef.current !== 'none';
      renderQueue.cancelSettled();
      regionSeq.current += 1;
      if (settled) {
        pendingWarpReqRef.current = null;
        retouchBlendWarmingKeyRef.current = null;
      }

      // WebGL2 GPU Real-Time Interactive Preview Layer (0-IPC / <1ms 120 FPS drag):
      if (
        !settled &&
        afterFrameRef.current &&
        settledFrameParamsRef.current &&
        compareModeRef.current !== 'before' &&
        nextCurves === settledFrameCurvesRef.current &&
        nextLocalCurves === settledFrameLocalCurvesRef.current
      ) {
        const liveDelta = classifyLiveDelta(settledFrameParamsRef.current, nextParams);
        if (liveDelta.kind === 'none') {
          setLiveGpuPreview(null);
          return;
        }
        if (liveDelta.kind === 'color') {
          if (
            shouldUseLiveGpuColorShader(
              backendRef.current?.backend,
              activeMetaRef.current?.isRaw,
            )
          ) {
            setLiveGpuPreview({ colorDelta: liveDelta.delta });
            renderQueue.settle(epoch, () => {
              scheduleRender(nextParams, nextCurves, mode, nextLocalCurves, true);
            });
            return;
          }
          setLiveGpuPreview((prev) => (prev ? null : prev));
        }
        if (liveDelta.kind === 'warp') {
          const baseJson = JSON.stringify(settledFrameParamsRef.current);
          const liveJson = JSON.stringify(nextParams);
          pendingWarpReqRef.current = { epoch, baseJson, liveJson };
          if (!warpGridBusyRef.current) {
            warpGridBusyRef.current = true;
            const flushWarp = async () => {
              try {
                while (pendingWarpReqRef.current) {
                  const req = pendingWarpReqRef.current;
                  pendingWarpReqRef.current = null;
                  if (req.epoch !== photoEpoch.current || nativeReadyEpoch.current !== req.epoch) {
                    continue;
                  }
                  const grid = await window.pixelmaster.computeWarpGrid({
                    baseParamsJson: req.baseJson,
                    liveParamsJson: req.liveJson,
                    gridW: 96,
                    gridH: 96,
                  });
                  if (
                    !grid ||
                    req.epoch !== photoEpoch.current ||
                    nativeReadyEpoch.current !== req.epoch ||
                    settledFrameParamsRef.current === null
                  ) {
                    continue;
                  }
                  if (paramsRef.current === settledFrameParamsRef.current) {
                    continue;
                  }
                  const aligned =
                    grid.data.byteOffset % 4 === 0
                      ? new Float32Array(grid.data.buffer, grid.data.byteOffset, grid.data.byteLength / 4)
                      : new Float32Array(
                          grid.data.buffer.slice(
                            grid.data.byteOffset,
                            grid.data.byteOffset + grid.data.byteLength,
                          ),
                        );
                  setLiveGpuPreview({
                    warpGrid: { width: grid.width, height: grid.height, data: aligned },
                  });
                }
              } catch {
                // Fall through cleanly to settled render on release
              } finally {
                warpGridBusyRef.current = false;
              }
            };
            void flushWarp();
          }
          renderQueue.settle(epoch, () => {
            scheduleRender(nextParams, nextCurves, mode, nextLocalCurves, true);
          });
          return;
        }
        if (liveDelta.kind === 'retouchSingle' && regionTilesRef.current.length === 0) {
          const field = liveDelta.field;
          const settledBase = settledFrameParamsRef.current;
          const baseZero = { ...settledBase, [field]: 0 };
          const blendKey = `${epoch}:${String(field)}:${JSON.stringify(baseZero)}`;
          retouchBlendLatestValRef.current = liveDelta.value;
          const cached = retouchBlendCacheRef.current;
          if (cached && cached.key === blendKey) {
            setLiveGpuPreview({
              blend: {
                frame0: cached.frame0,
                frame100: cached.frame100,
                t: liveDelta.value / 100,
              },
            });
            renderQueue.settle(epoch, () => {
              scheduleRender(nextParams, nextCurves, mode, nextLocalCurves, true);
            });
            return;
          }
          if (retouchBlendWarmingKeyRef.current !== blendKey) {
            retouchBlendWarmingKeyRef.current = blendKey;
            const cJsonWarm = JSON.stringify(nextCurves);
            const lcJsonWarm =
              Object.keys(nextLocalCurves).length > 0 ? JSON.stringify(nextLocalCurves) : null;
            const edgeWarm = getDraftMaxEdge(nextParams);
            const p0Json = JSON.stringify(baseZero);
            const p100Json = JSON.stringify({ ...settledBase, [field]: 100 });
            void (async () => {
              try {
                const f0 = await window.pixelmaster.renderPreview({
                  paramsJson: p0Json,
                  curvesJson: cJsonWarm,
                  localCurvesJson: lcJsonWarm,
                  maxWidth: edgeWarm,
                  maxHeight: edgeWarm,
                  neutralCompare: false,
                  interactive: true,
                });
                if (epoch !== photoEpoch.current || retouchBlendWarmingKeyRef.current !== blendKey) {
                  return;
                }
                const f100 = await window.pixelmaster.renderPreview({
                  paramsJson: p100Json,
                  curvesJson: cJsonWarm,
                  localCurvesJson: lcJsonWarm,
                  maxWidth: edgeWarm,
                  maxHeight: edgeWarm,
                  neutralCompare: false,
                  interactive: true,
                });
                if (epoch !== photoEpoch.current || retouchBlendWarmingKeyRef.current !== blendKey) {
                  return;
                }
                retouchBlendCacheRef.current = { key: blendKey, frame0: f0, frame100: f100 };
                setLiveGpuPreview({
                  blend: {
                    frame0: f0,
                    frame100: f100,
                    t: retouchBlendLatestValRef.current / 100,
                  },
                });
              } catch {
                // Settled render on release will still update exact frame
              } finally {
                if (retouchBlendWarmingKeyRef.current === blendKey) {
                  retouchBlendWarmingKeyRef.current = null;
                }
              }
            })();
          }
          renderQueue.settle(epoch, () => {
            scheduleRender(nextParams, nextCurves, mode, nextLocalCurves, true);
          });
          return;
        }
      }

      const effectiveParams = toPreviewParams(nextParams, tabRef.current === 'crop');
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
              setAfterFrame((previous) => previous ?? before);
            }
            if (compareModeRef.current === 'before') return;
          }
          const dpr = Math.min(window.devicePixelRatio || 1, 2);
          const zoomedRegion =
            tabRef.current === 'crop'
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
              const dragCells =
                !hasAiRetouchParams(nextParams) || colorOnlyDelta || lastRegionMsRef.current <= 120
                  ? zoomedRegion.visibleCells.slice(0, 4)
                  : [zoomedRegion.visibleCells[0] ?? zoomedRegion.dragTile];
              const tRegStart = performance.now();
              let renderedCount = 0;
              for (let idx = 0; idx < dragCells.length; idx++) {
                const cell = dragCells[idx];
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
                renderedCount += 1;
                upsertRegionTiles([tile], recipeSeq, false);
              }
              lastRegionMsRef.current = (performance.now() - tRegStart) / Math.max(1, renderedCount);
              lastRenderedRegionSigRef.current = recipeSig;
              failedRegionKeyRef.current = null;
              return;
            }
            if (zoomedRegion && regionTilesRef.current.length > 0) {
              return;
            }
            const edge = getDraftMaxEdge(nextParams);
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
            lastDraftMsRef.current = draft.gpuMs;
            settledFrameParamsRef.current = nextParams;
            settledFrameCurvesRef.current = nextCurves;
            settledFrameLocalCurvesRef.current = nextLocalCurves;
            setAfterFrame(draft);
            setLiveGpuPreview(null);
            setPhotoLoading(false);
            if (revision === effectRevision.current) afterDirty.current = false;
            return;
          }

          if (zoomedRegion && !skipRegionBump) {
            const targetCells = zoomedRegion.visibleCells.slice(0, 12);
            const tRegStart = performance.now();
            let renderedCount = 0;
            for (let idx = 0; idx < targetCells.length; idx++) {
              const cell = targetCells[idx];
              const tile = await window.pixelmaster.renderRegion({
                paramsJson: pJson,
                curvesJson: cJson,
                localCurvesJson: lcJson,
                originX: cell.x0,
                originY: cell.y0,
                width: cell.w,
                height: cell.h,
                neutralCompare: false,
                interactive: useInteractive,
              });
              if (
                epoch !== photoEpoch.current ||
                nativeReadyEpoch.current !== epoch ||
                recipeSeq !== regionRecipeSeq.current
              ) {
                return;
              }
              renderedCount += 1;
              upsertRegionTiles([tile], recipeSeq, false);
            }
            lastRegionMsRef.current = (performance.now() - tRegStart) / Math.max(1, renderedCount);
            lastRenderedRegionSigRef.current = recipeSig;
            failedRegionKeyRef.current = null;
            if (!useInteractive && hasAiRetouchParams(nextParams)) {
              lastExactRetouchSigRef.current = curRetouchSig;
            }
          }

          const edge = getSettledMaxEdge(nextParams, zoomedRegion !== null);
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
          if (!useInteractive && hasAiRetouchParams(nextParams)) {
            lastExactRetouchSigRef.current = curRetouchSig;
          }
          settledFrameParamsRef.current = nextParams;
          settledFrameCurvesRef.current = nextCurves;
          settledFrameLocalCurvesRef.current = nextLocalCurves;
          pendingWarpReqRef.current = null;
          retouchBlendWarmingKeyRef.current = null;
          setAfterFrame(after);
          if (paramsRef.current === nextParams) {
            setLiveGpuPreview(null);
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
                void prepareBeforeFrame(nextParams, epoch, beforeEdge).catch(() => {});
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
      dcpProfilePathRef,
      localCurvesRef,
      setPhotoLoading,
      setErrorMsg,
    ],
  );

  const switchCompare = useCallback(
    (mode: 'none' | 'before' | 'split') => {
      setCompareMode(mode);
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

  const regionViewportInfo = (() => {
    const refFrame = compareMode === 'before' ? (beforeFrame ?? afterFrame) : afterFrame;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const geom = computeRegionViewport(photoExtent, refFrame, params, viewportSize, zoom, pan, dpr);
    if (!geom) return null;

    const currentTiles = regionTiles.filter(
      (t) =>
        regionTileSeqsRef.current.get(`${t.originX},${t.originY},${t.width},${t.height}`) ===
        regionRecipeSeq.current,
    );
    const missingCells = geom.visibleCells.filter(
      (cell) => !tilesCoverCell(currentTiles, cell, geom.estFullW, geom.estFullH),
    );
    const needAfter = compareMode !== 'before' && missingCells.length > 0;
    const needBefore =
      compareMode !== 'none' &&
      !(
        beforeRegionFrame &&
        beforeRegionFrame.fullWidth === geom.estFullW &&
        beforeRegionFrame.fullHeight === geom.estFullH &&
        beforeRegionFrame.originX <= geom.visX0 &&
        beforeRegionFrame.originY <= geom.visY0 &&
        beforeRegionFrame.originX + beforeRegionFrame.width >= geom.visX1 &&
        beforeRegionFrame.originY + beforeRegionFrame.height >= geom.visY1
      );
    return {
      afterTile: missingCells[0] ?? geom.afterTile,
      missingCells,
      beforeTileRect: geom.beforeTileRect,
      needAfter,
      needBefore,
      ready: !needAfter && !needBefore,
    };
  })();

  const regionHighResReady = Boolean(regionViewportInfo?.ready);

  // 100% zoomed region tile pump
  useEffect(() => {
    const epoch = photoEpoch.current;
    if (!activePhoto || nativeReadyEpoch.current !== epoch) {
      return;
    }
    if (rendering || !activeMeta || !params || !regionViewportInfo || tab === 'crop') {
      return;
    }
    if (!regionViewportInfo.needAfter && !regionViewportInfo.needBefore) {
      return;
    }
    if (regionPumpRunningRef.current) {
      return;
    }

    regionPumpRunningRef.current = true;
    const kickPump = async () => {
      try {
        while (epoch === photoEpoch.current && nativeReadyEpoch.current === epoch) {
          const curParams = paramsRef.current;
          const curMeta = activeMetaRef.current;
          if (!curParams || !curMeta) break;
          const curExtent = computePhotoExtent(curMeta, curParams);
          const curRef =
            compareModeRef.current === 'before'
              ? (beforeFrameRef.current ?? afterFrameRef.current)
              : afterFrameRef.current;
          const dpr = Math.min(window.devicePixelRatio || 1, 2);
          const geom = computeRegionViewport(
            curExtent,
            curRef,
            curParams,
            viewportSizeRef.current,
            zoomRef.current,
            panRef.current,
            dpr,
          );
          if (!geom) break;

          const recipeSeq = regionRecipeSeq.current;
          const currentTiles = regionTilesRef.current.filter(
            (t) =>
              regionTileSeqsRef.current.get(`${t.originX},${t.originY},${t.width},${t.height}`) ===
              recipeSeq,
          );
          const missingCells = geom.visibleCells.filter(
            (cell) => !tilesCoverCell(currentTiles, cell, geom.estFullW, geom.estFullH),
          );
          const needAfter = compareModeRef.current !== 'before' && missingCells.length > 0;
          const br = beforeRegionFrameRef.current;
          const needBefore =
            compareModeRef.current !== 'none' &&
            !(
              br &&
              br.fullWidth === geom.estFullW &&
              br.fullHeight === geom.estFullH &&
              br.originX <= geom.visX0 &&
              br.originY <= geom.visY0 &&
              br.originX + br.width >= geom.visX1 &&
              br.originY + br.height >= geom.visY1
            );
          if (!needAfter && !needBefore) break;

          const target = missingCells[0] ?? geom.afterTile;
          const expectedBeforeKey = comparisonFrameKey(epoch, curParams, 0, dcpProfilePathRef.current);
          const requestKey = `${epoch}:${recipeSeq}:${compareModeRef.current}:${target.x0},${target.y0},${target.w},${target.h}:${geom.beforeTileRect.x0},${geom.beforeTileRect.y0},${geom.beforeTileRect.w},${geom.beforeTileRect.h}`;
          if (failedRegionKeyRef.current === requestKey) break;

          const lcMap = localCurvesRef.current;
          const lcJson = Object.keys(lcMap).length > 0 ? JSON.stringify(lcMap) : null;
          const pJson = JSON.stringify(curParams);
          const cJson = JSON.stringify(curvesRef.current);
          const curRetouchSig = retouchModelSig(curParams, dcpProfilePathRef.current);
          const useInteractive =
            hasAiRetouchParams(curParams) && lastExactRetouchSigRef.current === curRetouchSig;

          const reqSeq = ++regionSeq.current;
          let completed = false;
          await new Promise<void>((resolve) => {
            renderQueue.enqueue({
              kind: 'region',
              epoch,
              onDrop: () => resolve(),
              onError: (err) => {
                if (epoch === photoEpoch.current) setErrorMsg(String(err));
                resolve();
              },
              run: async () => {
                if (epoch !== photoEpoch.current || nativeReadyEpoch.current !== epoch) {
                  resolve();
                  return;
                }
                setRegionLoading(true);
                try {
                  if (needAfter) {
                    const tReg = performance.now();
                    const tile = await window.pixelmaster.renderRegion({
                      paramsJson: pJson,
                      curvesJson: cJson,
                      localCurvesJson: lcJson,
                      originX: target.x0,
                      originY: target.y0,
                      width: target.w,
                      height: target.h,
                      neutralCompare: false,
                      interactive: useInteractive,
                    });
                    if (
                      epoch === photoEpoch.current &&
                      nativeReadyEpoch.current === epoch &&
                      recipeSeq === regionRecipeSeq.current
                    ) {
                      lastRegionMsRef.current = performance.now() - tReg;
                      failedRegionKeyRef.current = null;
                      upsertRegionTiles([tile], recipeSeq, false);
                      completed = true;
                    }
                  }
                  if (needBefore) {
                    const beforeTile = await window.pixelmaster.renderRegion({
                      paramsJson: pJson,
                      curvesJson: null,
                      localCurvesJson: null,
                      originX: geom.beforeTileRect.x0,
                      originY: geom.beforeTileRect.y0,
                      width: geom.beforeTileRect.w,
                      height: geom.beforeTileRect.h,
                      neutralCompare: true,
                    });
                    if (
                      epoch === photoEpoch.current &&
                      nativeReadyEpoch.current === epoch &&
                      beforeRegionKeyRef.current === expectedBeforeKey
                    ) {
                      failedRegionKeyRef.current = null;
                      setBeforeRegionFrame(beforeTile);
                      completed = true;
                    }
                  }
                } catch (err) {
                  failedRegionKeyRef.current = requestKey;
                  throw err;
                } finally {
                  if (reqSeq === regionSeq.current && epoch === photoEpoch.current) {
                    setRegionLoading(false);
                  }
                  resolve();
                }
              },
            });
          });
          if (!completed) break;
        }
      } finally {
        regionPumpRunningRef.current = false;
      }
    };
    void kickPump();
  }, [
    zoom,
    pan,
    viewportSize,
    compareMode,
    rendering,
    activePhoto,
    activeMeta,
    afterFrame,
    beforeFrame,
    regionTiles,
    beforeRegionFrame,
    params,
    curves,
    localCurves,
    tab,
    regionViewportInfo,
    renderQueue,
    upsertRegionTiles,
    dcpProfilePathRef,
    localCurvesRef,
    setErrorMsg,
  ]);

  return {
    afterFrame,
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
