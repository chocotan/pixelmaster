import { useEffect } from 'react';
import type {
  AdjustParams,
  CurveBank,
  InspectorTab,
  LoadedPhotoInfo,
  PhotoRecord,
  RegionFrame,
  RenderFrame,
} from '../types/editor';
import { comparisonFrameKey } from '../state/comparisonFrame';
import {
  computePhotoExtent,
  computeRegionViewport,
} from '../state/renderHelpers';

export function tilesCoverCell(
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

export interface UseRegionTilePumpOptions {
  activePhoto: PhotoRecord | null;
  activeMeta: LoadedPhotoInfo | null;
  params: AdjustParams | null;
  curves: CurveBank;
  localCurves: Record<string, CurveBank>;
  afterFrame: RenderFrame | null;
  beforeFrame: RenderFrame | null;
  regionTiles: RegionFrame[];
  beforeRegionFrame: RegionFrame | null;
  compareMode: 'none' | 'before' | 'split';
  rendering: boolean;
  tab: InspectorTab;
  zoom: number;
  pan: { x: number; y: number };
  viewportSize: { width: number; height: number };
  photoExtent: { width: number; height: number } | null;
  photoEpoch: React.MutableRefObject<number>;
  nativeReadyEpoch: React.MutableRefObject<number>;
  regionSeq: React.MutableRefObject<number>;
  regionRecipeSeq: React.MutableRefObject<number>;
  regionTileSeqsRef: React.MutableRefObject<Map<string, number>>;
  regionTilesRef: React.MutableRefObject<RegionFrame[]>;
  beforeRegionFrameRef: React.MutableRefObject<RegionFrame | null>;
  beforeRegionKeyRef: React.MutableRefObject<string | null>;
  failedRegionKeyRef: React.MutableRefObject<string | null>;
  lastExactRetouchSigRef: React.MutableRefObject<string | null>;
  lastRegionMsRef: React.MutableRefObject<number>;
  regionPumpRunningRef: React.MutableRefObject<boolean>;
  paramsRef: React.MutableRefObject<AdjustParams | null>;
  curvesRef: React.MutableRefObject<CurveBank>;
  activeMetaRef: React.MutableRefObject<LoadedPhotoInfo | null>;
  afterFrameRef: React.MutableRefObject<RenderFrame | null>;
  beforeFrameRef: React.MutableRefObject<RenderFrame | null>;
  compareModeRef: React.MutableRefObject<'none' | 'before' | 'split'>;
  viewportSizeRef: React.MutableRefObject<{ width: number; height: number }>;
  zoomRef: React.MutableRefObject<number>;
  panRef: React.MutableRefObject<{ x: number; y: number }>;
  dcpProfilePathRef: React.MutableRefObject<string | null>;
  localCurvesRef: React.MutableRefObject<Record<string, CurveBank>>;
  renderQueue: {
    enqueue: (job: {
      kind: 'preview' | 'region';
      epoch: number;
      onDrop?: () => void;
      onError?: (err: unknown) => void;
      run: () => Promise<void>;
    }) => void;
  };
  upsertRegionTiles: (incoming: RegionFrame[], seq: number, replaceExisting: boolean) => void;
  setRegionLoading: React.Dispatch<React.SetStateAction<boolean>>;
  setBeforeRegionFrame: React.Dispatch<React.SetStateAction<RegionFrame | null>>;
  setErrorMsg: React.Dispatch<React.SetStateAction<string | null>>;
}

export function useRegionTilePump({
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
}: UseRegionTilePumpOptions) {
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

  useEffect(() => {
    const epoch = photoEpoch.current;
    if (!activePhoto || nativeReadyEpoch.current !== epoch) return;
    if (rendering || !activeMeta || !params || !regionViewportInfo || tab === 'crop') return;
    if (!regionViewportInfo.needAfter && !regionViewportInfo.needBefore) return;
    if (regionPumpRunningRef.current) return;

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
          const expectedBeforeKey = comparisonFrameKey(
            epoch,
            curParams,
            0,
            dcpProfilePathRef.current,
          );
          const requestKey = `${epoch}:${recipeSeq}:${compareModeRef.current}:${target.x0},${target.y0},${target.w},${target.h}:${geom.beforeTileRect.x0},${geom.beforeTileRect.y0},${geom.beforeTileRect.w},${geom.beforeTileRect.h}`;
          if (failedRegionKeyRef.current === requestKey) break;

          const lcMap = localCurvesRef.current;
          const lcJson = Object.keys(lcMap).length > 0 ? JSON.stringify(lcMap) : null;
          const pJson = JSON.stringify(curParams);
          const cJson = JSON.stringify(curvesRef.current);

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
                      // Background tile pump always renders exact settled AI tiles (never the
                      // unretouched fast-drag path) so adjacent tiles are always consistent.
                      interactive: false,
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
    const debounceTimer = window.setTimeout(() => {
      if (epoch !== photoEpoch.current || nativeReadyEpoch.current !== epoch) return;
      if (regionPumpRunningRef.current) return;
      regionPumpRunningRef.current = true;
      void kickPump();
    }, 90);
    return () => {
      window.clearTimeout(debounceTimer);
    };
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
    setRegionLoading,
    setBeforeRegionFrame,
    setErrorMsg,
  ]);

  return { regionViewportInfo, regionHighResReady };
}
