import { useCallback, useRef, useState } from 'react';
import type { LiveGpuWarpGrid } from '../../components/canvas/webglRenderer';
import type { UseManualToolsOptions } from '../../hooks/useManualTools';
import { nativeClient, type LiquifyCommand, type LiquifyDabPayload } from '../../services/nativeClient';
import { geometryChanged } from '../../state/liveGpuPreview';
import { editorActions, editorStore, selectActivePhoto, useEditorStore } from '../../store/editorStore';
import type { CanvasToolMode } from '../../types/editor';
import { recordManualStep, type ManualCommands } from '../manual/useManualCommands';
import { LiveLiquifyField } from './liveWarpField';

export type LiquifyAction =
  | 'undo'
  | 'redo'
  | 'reset'
  | 'clearFreeze'
  | 'freezeFace'
  | 'freezeOrgans'
  | 'freezeBackground'
  | 'freezePerson'
  | 'invertFreeze'
  | 'pinEdges'
  | 'scaleWarp'
  | 'showMask'
  | 'compareStart'
  | 'compareEnd'
  | 'cancel'
  | 'commit';

export interface LiquifyStatus {
  active: boolean;
  hasFreeze: boolean;
  canUndo: boolean;
  canRedo: boolean;
  undoDepth?: number;
  redoDepth?: number;
}

function sampleWarpGridBilinear(grid: LiveGpuWarpGrid, u: number, v: number): [number, number] {
  const gw = grid.width;
  const gh = grid.height;
  const fx = Math.max(0, Math.min(gw - 1, u * gw - 0.5));
  const fy = Math.max(0, Math.min(gh - 1, v * gh - 0.5));
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = Math.min(gw - 1, x0 + 1);
  const y1 = Math.min(gh - 1, y0 + 1);
  const tx = fx - x0;
  const ty = fy - y0;
  const i00 = (y0 * gw + x0) * 2;
  const i10 = (y0 * gw + x1) * 2;
  const i01 = (y1 * gw + x0) * 2;
  const i11 = (y1 * gw + x1) * 2;
  const d = grid.data;
  const du = (d[i00] * (1 - tx) + d[i10] * tx) * (1 - ty) + (d[i01] * (1 - tx) + d[i11] * tx) * ty;
  const dv = (d[i00 + 1] * (1 - tx) + d[i10 + 1] * tx) * (1 - ty) + (d[i01 + 1] * (1 - tx) + d[i11 + 1] * tx) * ty;
  return [du, dv];
}

/**
 * Compute delta warp `delta(uv)` such that sampling the already-settled image
 * (`settled_img(p) = orig(p + settled(p))`) at `p = uv + delta(uv)` produces `orig(uv + live(uv))`.
 * Uses 2-step fixed-point inversion so secondary pushes and Reconstruct/Smooth stay exact.
 */
function computeWarpDeltaGrid(
  live: LiveGpuWarpGrid | null,
  settled: LiveGpuWarpGrid | null,
  version: number,
): LiveGpuWarpGrid | null {
  if (!live || live.width <= 0 || live.height <= 0 || live.data.length !== live.width * live.height * 2) {
    return null;
  }
  const gw = live.width;
  const gh = live.height;
  const delta = new Float32Array(live.data.length);
  let maxAbs = 0;
  const hasSettled = Boolean(settled && settled.width > 0 && settled.height > 0 && settled.data.length === settled.width * settled.height * 2);
  if (hasSettled && settled) {
    for (let y = 0; y < gh; y++) {
      const v = (y + 0.5) / gh;
      for (let x = 0; x < gw; x++) {
        const u = (x + 0.5) / gw;
        const idx = (y * gw + x) * 2;
        const lu = live.data[idx];
        const lv = live.data[idx + 1];
        const targetU = u + lu;
        const targetV = v + lv;
        const [su0, sv0] = sampleWarpGridBilinear(settled, u, v);
        let bu = Math.max(0, Math.min(1, targetU - su0));
        let bv = Math.max(0, Math.min(1, targetV - sv0));
        const [su1, sv1] = sampleWarpGridBilinear(settled, bu, bv);
        bu = Math.max(0, Math.min(1, targetU - su1));
        bv = Math.max(0, Math.min(1, targetV - sv1));
        const [su2, sv2] = sampleWarpGridBilinear(settled, bu, bv);
        bu = Math.max(0, Math.min(1, targetU - su2));
        bv = Math.max(0, Math.min(1, targetV - sv2));
        const du = bu - u;
        const dv = bv - v;
        delta[idx] = du;
        delta[idx + 1] = dv;
        const ad = Math.max(Math.abs(du), Math.abs(dv));
        if (ad > maxAbs) maxAbs = ad;
      }
    }
  } else {
    for (let i = 0; i < delta.length; i++) {
      const d = live.data[i];
      delta[i] = d;
      const ad = Math.abs(d);
      if (ad > maxAbs) maxAbs = ad;
    }
  }
  if (maxAbs < 1e-6) return null;
  return { width: gw, height: gh, data: delta, version };
}

export function useLiquifySession(
  { photoEpoch, compareModeRef, getOverlayVersion, invalidateRecipeCaches, scheduleRender }: UseManualToolsOptions,
  { enqueueManualSync, persistManualToolState }: ManualCommands,
  liquifySessionSeqRef: React.MutableRefObject<number>,
) {
  const liquifyStatus = useEditorStore((s) => s.liquifyStatus);
  const liquifyMeshGrid = useEditorStore((s) => s.liquifyMeshGrid);
  const [liquifyDeltaGrid, setLiquifyDeltaGrid] = useState<LiveGpuWarpGrid | null>(null);
  const pendingStrokeDabsRef = useRef<LiquifyDabPayload[]>([]);
  const liquifyRafRef = useRef<number | null>(null);
  const dragInFlightRef = useRef(false);
  const liquifyCompareHeldRef = useRef(false);
  const liquifyAcceptingRef = useRef(false);
  const liquifySessionDirtyRef = useRef(false);
  const liquifySessionStartRevRef = useRef<number>(0);
  const liquifySessionBeforeStateRef = useRef<string | null>(null);
  const liquifySettledGridRef = useRef<LiveGpuWarpGrid | null>(null);
  const liquifyPendingSettleGridRef = useRef<LiveGpuWarpGrid | null>(null);
  const liquifyDeltaVersionRef = useRef(0);
  const liquifySettledSeqRef = useRef(0);
  const activeDragRef = useRef(false);
  const liveFieldRef = useRef<LiveLiquifyField>(new LiveLiquifyField());

  const getPhotoAspect = useCallback((): [number, number] => {
    const meta = editorStore.getState().activeMeta;
    return [Math.max(1, meta?.width ?? 256), Math.max(1, meta?.height ?? 256)];
  }, []);

  const publishLiveDelta = useCallback(() => {
    if (liquifyCompareHeldRef.current) {
      setLiquifyDeltaGrid(null);
      return;
    }
    const ver = ++liquifyDeltaVersionRef.current;
    const liveGrid = liveFieldRef.current.exportGrid(ver);
    const deltaGrid = computeWarpDeltaGrid(liveGrid, liquifySettledGridRef.current, ver);
    setLiquifyDeltaGrid(deltaGrid);
    if (editorStore.getState().editorUi.liquifyShowMesh) {
      editorActions.setLiquifyMeshGrid(liveGrid);
    }
  }, []);

  const confirmLiquifyFrameSettled = useCallback(
    (settledSeq?: number, settledGrid?: LiveGpuWarpGrid | null) => {
      if (settledSeq !== undefined && settledSeq < liquifySettledSeqRef.current) return;
      const nextSettled = settledGrid !== undefined ? settledGrid : liquifyPendingSettleGridRef.current;
      if (nextSettled === undefined && settledGrid === undefined && liquifyPendingSettleGridRef.current === null) {
        return;
      }
      liquifySettledGridRef.current = nextSettled ?? null;
      if (settledSeq === undefined || settledSeq >= liquifySettledSeqRef.current) {
        liquifyPendingSettleGridRef.current = null;
      }
      // If the user is already dragging another stroke (or has unflushed dabs), rebase the live
      // delta onto the newly settled frame instead of wiping out the active stroke's live preview.
      if (activeDragRef.current || pendingStrokeDabsRef.current.length > 0) {
        publishLiveDelta();
      } else {
        setLiquifyDeltaGrid(null);
      }
    },
    [publishLiveDelta],
  );

  const refreshLiquifyView = useCallback(
    async (
      epoch: number,
      sessionSeq: number,
      settleRender = false,
      opts?: { fetchOverlay?: boolean; gridMaxDim?: number; syncLiveField?: boolean; hasFreeze?: boolean },
    ) => {
      const s = editorStore.getState();
      const photo = selectActivePhoto(s);
      if (
        !s.params ||
        !photo ||
        !liquifyAcceptingRef.current ||
        epoch !== photoEpoch.current ||
        sessionSeq !== liquifySessionSeqRef.current
      ) {
        return;
      }
      const params = s.params;
      const version = { ...getOverlayVersion(), photoEpoch: epoch };
      const shouldFetchOverlay = Boolean(opts?.fetchOverlay ?? true) && s.editorUi.liquifyShowMask;
      const gridDim = opts?.gridMaxDim ?? 256;
      const [overlay, grid] = await Promise.all([
        shouldFetchOverlay
          ? nativeClient.liquifyFreezeOverlay(params, version, photo.path)
          : Promise.resolve(undefined),
        nativeClient.liquifyWarpGrid(gridDim),
      ]);
      const latest = editorStore.getState();
      if (
        epoch !== photoEpoch.current ||
        sessionSeq !== liquifySessionSeqRef.current ||
        !liquifyAcceptingRef.current ||
        selectActivePhoto(latest)?.path !== photo.path ||
        !latest.params ||
        geometryChanged(params, latest.params) ||
        version.geometryRevision !== getOverlayVersion().geometryRevision
      ) {
        return;
      }
      if (!latest.editorUi.liquifyShowMask) {
        editorActions.setOverlayFrame(null);
      } else if (overlay !== undefined) {
        editorActions.setOverlayFrame(overlay);
      }
      const [aw, ah] = getPhotoAspect();
      const canSyncLive = (opts?.syncLiveField ?? true) && !activeDragRef.current && pendingStrokeDabsRef.current.length === 0;
      if (canSyncLive) {
        liveFieldRef.current.syncWarpGrid(grid, aw, ah);
      }
      const effectiveHasFreeze = opts?.hasFreeze ?? latest.liquifyStatus.hasFreeze;
      if (!effectiveHasFreeze) {
        liveFieldRef.current.clearFreeze();
      } else if (overlay) {
        liveFieldRef.current.syncFreezeFromOverlay(overlay, true);
      }
      if (canSyncLive) {
        editorActions.setLiquifyMeshGrid(grid);
        const deltaVer = ++liquifyDeltaVersionRef.current;
        const deltaGrid = liquifyCompareHeldRef.current
          ? null
          : computeWarpDeltaGrid(grid, liquifySettledGridRef.current, deltaVer);
        setLiquifyDeltaGrid(deltaGrid);
      } else {
        publishLiveDelta();
      }
      if (settleRender) {
        liquifyPendingSettleGridRef.current = grid;
        const seq = ++liquifySettledSeqRef.current;
        invalidateRecipeCaches(false);
        scheduleRender(
          latest.params,
          latest.curves,
          compareModeRef.current,
          latest.localCurves,
          true,
          () => confirmLiquifyFrameSettled(seq, grid),
        );
      }
    },
    [
      photoEpoch,
      liquifySessionSeqRef,
      getOverlayVersion,
      getPhotoAspect,
      publishLiveDelta,
      confirmLiquifyFrameSettled,
      invalidateRecipeCaches,
      scheduleRender,
      compareModeRef,
    ],
  );

  const resetLiquify = useCallback(() => {
    setLiquifyDeltaGrid(null);
    liquifySettledGridRef.current = null;
    liquifyPendingSettleGridRef.current = null;
    liquifySessionDirtyRef.current = false;
    liquifySessionBeforeStateRef.current = null;
    pendingStrokeDabsRef.current = [];
    dragInFlightRef.current = false;
    activeDragRef.current = false;
    liquifyCompareHeldRef.current = false;
    liquifyAcceptingRef.current = false;
    liveFieldRef.current.reset(1, 1);
    if (liquifyRafRef.current !== null) {
      window.cancelAnimationFrame(liquifyRafRef.current);
      liquifyRafRef.current = null;
    }
    editorActions.setLiquifyMeshGrid(null);
    editorActions.setLiquifyStatus({
      active: false,
      hasFreeze: false,
      canUndo: false,
      canRedo: false,
      undoDepth: 0,
      redoDepth: 0,
    });
  }, []);

  const enqueueLiquifySync = useCallback((fn: () => Promise<void>) => {
    void enqueueManualSync(fn).catch(() => {});
  }, [enqueueManualSync]);

  const flushLiquifyDabs = useCallback(
    (settleAfter = false) => {
      if (liquifyRafRef.current !== null) {
        window.cancelAnimationFrame(liquifyRafRef.current);
        liquifyRafRef.current = null;
      }
      const dabs = pendingStrokeDabsRef.current.splice(0);
      if (!dabs.length) return false;
      const epoch = photoEpoch.current;
      const sessionSeq = liquifySessionSeqRef.current;
      const crop = editorStore.getState().params?.crop;
      const touchesFreeze = dabs.some((d) => d.mode === 'freeze' || d.mode === 'thaw');
      if (!settleAfter) dragInFlightRef.current = true;
      enqueueLiquifySync(async () => {
        try {
          const st = await nativeClient.liquify({ action: 'dabs', dabs, crop });
          if (
            epoch !== photoEpoch.current ||
            sessionSeq !== liquifySessionSeqRef.current ||
            !liquifyAcceptingRef.current
          ) {
            return;
          }
          liquifySessionDirtyRef.current = true;
          editorActions.setLiquifyStatus(st);
          if (settleAfter) {
            await refreshLiquifyView(epoch, sessionSeq, true, {
              fetchOverlay: touchesFreeze,
              gridMaxDim: 256,
              syncLiveField: true,
              hasFreeze: st.hasFreeze,
            });
          } else if (touchesFreeze && editorStore.getState().editorUi.liquifyShowMask) {
            const latest = editorStore.getState();
            const photo = selectActivePhoto(latest);
            if (latest.params && photo) {
              const version = { ...getOverlayVersion(), photoEpoch: epoch };
              const overlay = await nativeClient.liquifyFreezeOverlay(latest.params, version, photo.path);
              if (
                epoch === photoEpoch.current &&
                sessionSeq === liquifySessionSeqRef.current &&
                liquifyAcceptingRef.current
              ) {
                editorActions.setOverlayFrame(overlay);
              }
            }
          }
        } finally {
          if (!settleAfter) {
            dragInFlightRef.current = false;
            if (
              pendingStrokeDabsRef.current.length > 0 &&
              liquifyAcceptingRef.current &&
              epoch === photoEpoch.current &&
              sessionSeq === liquifySessionSeqRef.current &&
              liquifyRafRef.current === null
            ) {
              liquifyRafRef.current = window.requestAnimationFrame(() => flushLiquifyDabs(false));
            }
          }
        }
      });
      return true;
    },
    [photoEpoch, liquifySessionSeqRef, enqueueLiquifySync, refreshLiquifyView, getOverlayVersion],
  );

  const closeLiquifySession = useCallback((action: 'commit' | 'cancel' | 'leave') => {
    const epoch = photoEpoch.current;
    const sessionSeq = liquifySessionSeqRef.current;
    const wasOpen = liquifyAcceptingRef.current;
    const hadDirty = liquifySessionDirtyRef.current;
    liquifyAcceptingRef.current = false;
    liquifyCompareHeldRef.current = false;
    activeDragRef.current = false;
    flushLiquifyDabs(false);
    liquifySettledGridRef.current = null;
    liquifyPendingSettleGridRef.current = null;
    setLiquifyDeltaGrid(null);
    editorActions.setLiquifyMeshGrid(null);
    editorActions.setOverlayFrame(null);
    if (!wasOpen) return;

    enqueueLiquifySync(async () => {
      const beforeState = liquifySessionBeforeStateRef.current;
      const st = await nativeClient.liquify({ action: action === 'cancel' ? 'cancelSession' : 'commitSession' });
      if (epoch !== photoEpoch.current) return;
      const committed = action !== 'cancel' && (hadDirty || st.revision !== liquifySessionStartRevRef.current);
      liquifySessionDirtyRef.current = false;
      // A rapid re-entry still needs the previous session saved before its own beginSession.
      const saved = await persistManualToolState(epoch, 'liquify', committed);
      if (epoch !== photoEpoch.current) return;
      if (committed) {
        recordManualStep('liquify', '手动液化', {
          before: { manualLiquify: beforeState },
          after: { manualLiquify: saved ?? null },
        });
      }
      if (epoch !== photoEpoch.current || sessionSeq !== liquifySessionSeqRef.current) return;
      if (action !== 'leave' && st.warning) editorActions.setErrorMsg(st.warning);
      editorActions.setLiquifyStatus(st);
      invalidateRecipeCaches(false);
      const latest = editorStore.getState();
      if (latest.params) scheduleRender(latest.params, latest.curves, compareModeRef.current, latest.localCurves, true);
    });
  }, [photoEpoch, liquifySessionSeqRef, compareModeRef, invalidateRecipeCaches, enqueueLiquifySync,
    flushLiquifyDabs, persistManualToolState, scheduleRender]);

  const onLiquifyToolChange = useCallback((prevTool: CanvasToolMode, nextTool: CanvasToolMode) => {
    if (nextTool !== 'liquify') {
      if (prevTool === 'liquify' || liquifyAcceptingRef.current) closeLiquifySession('leave');
      return;
    }
    if (prevTool === 'liquify') return;
    const epoch = photoEpoch.current;
    const sessionSeq = ++liquifySessionSeqRef.current;
    liquifyCompareHeldRef.current = false;
    liquifyAcceptingRef.current = true;
    liquifySessionDirtyRef.current = false;
    activeDragRef.current = false;
    const [aw, ah] = getPhotoAspect();
    liveFieldRef.current.reset(aw, ah);
    setLiquifyDeltaGrid(null);
    const crop = editorStore.getState().params?.crop;
    enqueueLiquifySync(async () => {
      liquifySessionBeforeStateRef.current = selectActivePhoto(editorStore.getState())?.manualLiquify ?? null;
      const st = await nativeClient.liquify({ action: 'beginSession', crop });
      if (epoch !== photoEpoch.current || sessionSeq !== liquifySessionSeqRef.current || !liquifyAcceptingRef.current) return;
      liquifySessionStartRevRef.current = st.revision;
      const settled = st.active ? await nativeClient.liquifyWarpGrid(256) : null;
      if (epoch !== photoEpoch.current || sessionSeq !== liquifySessionSeqRef.current || !liquifyAcceptingRef.current) return;
      liquifySettledGridRef.current = settled;
      if (!activeDragRef.current && pendingStrokeDabsRef.current.length === 0) {
        liveFieldRef.current.syncWarpGrid(settled, aw, ah);
      }
      editorActions.setLiquifyStatus(st);
      await refreshLiquifyView(epoch, sessionSeq, false, {
        fetchOverlay: true,
        gridMaxDim: 256,
        syncLiveField: !activeDragRef.current && pendingStrokeDabsRef.current.length === 0,
        hasFreeze: st.hasFreeze,
      });
    });
  }, [photoEpoch, liquifySessionSeqRef, getPhotoAspect, closeLiquifySession, enqueueLiquifySync, refreshLiquifyView]);

  const handleLiquifyStrokeBegin = useCallback(() => {
    if (!liquifyAcceptingRef.current) return;
    const epoch = photoEpoch.current;
    const sessionSeq = liquifySessionSeqRef.current;
    const crop = editorStore.getState().params?.crop;
    activeDragRef.current = true;
    const [aw, ah] = getPhotoAspect();
    liveFieldRef.current.ensureSize(aw, ah);
    flushLiquifyDabs(false);
    enqueueLiquifySync(async () => {
      const st = await nativeClient.liquify({ action: 'beginStroke', crop });
      if (epoch !== photoEpoch.current || sessionSeq !== liquifySessionSeqRef.current || !liquifyAcceptingRef.current) return;
      editorActions.setLiquifyStatus(st);
    });
  }, [photoEpoch, liquifySessionSeqRef, getPhotoAspect, enqueueLiquifySync, flushLiquifyDabs]);

  const handleLiquifyDabs = useCallback(
    (dabs: LiquifyDabPayload[], interactive: boolean) => {
      if (!editorStore.getState().params || !liquifyAcceptingRef.current) return;
      const epoch = photoEpoch.current;
      const sessionSeq = liquifySessionSeqRef.current;
      if (dabs.length > 0) {
        const [aw, ah] = getPhotoAspect();
        liveFieldRef.current.ensureSize(aw, ah);
        liveFieldRef.current.applyDabs(dabs);
        liquifySessionDirtyRef.current = true;
        publishLiveDelta();
        pendingStrokeDabsRef.current.push(...dabs);
      }
      if (interactive) {
        activeDragRef.current = true;
        if (!dragInFlightRef.current && liquifyRafRef.current === null && pendingStrokeDabsRef.current.length > 0) {
          liquifyRafRef.current = window.requestAnimationFrame(() => flushLiquifyDabs(false));
        }
      } else {
        activeDragRef.current = false;
        const flushed = flushLiquifyDabs(true);
        enqueueLiquifySync(async () => {
          if (!flushed) {
            await refreshLiquifyView(epoch, sessionSeq, true, { fetchOverlay: false, gridMaxDim: 256, syncLiveField: true });
          }
          await persistManualToolState(epoch, 'liquify', false);
        });
      }
    },
    [
      photoEpoch,
      liquifySessionSeqRef,
      getPhotoAspect,
      publishLiveDelta,
      enqueueLiquifySync,
      flushLiquifyDabs,
      refreshLiquifyView,
      persistManualToolState,
    ],
  );

  const handleLiquifyAction = useCallback(
    (action: LiquifyAction, arg?: boolean | number) => {
      const s = editorStore.getState();
      if (!s.params || !liquifyAcceptingRef.current) return;
      const epoch = photoEpoch.current;
      const sessionSeq = liquifySessionSeqRef.current;
      if (action === 'cancel' || action === 'commit') {
        if (selectActivePhoto(s)) closeLiquifySession(action);
        else flushLiquifyDabs(false);
        return;
      }
      const comparing = action === 'compareStart' || action === 'compareEnd';
      if (comparing) {
        const held = action === 'compareStart';
        if (liquifyCompareHeldRef.current === held) return;
        liquifyCompareHeldRef.current = held;
      }
      flushLiquifyDabs(false);
      if (action === 'showMask') {
        enqueueLiquifySync(() => refreshLiquifyView(epoch, sessionSeq, false));
        return;
      }
      const photo = selectActivePhoto(s);
      if (!photo) return;
      const cmd: LiquifyCommand =
        comparing
          ? { action: 'setCompare', held: action === 'compareStart' }
          : action === 'pinEdges'
            ? { action: 'setPinEdges', pinEdges: Boolean(arg) }
            : action === 'scaleWarp'
              ? { action: 'scaleWarp', factor: typeof arg === 'number' ? arg : 0.5 }
              : action === 'freezeFace' || action === 'freezeOrgans' || action === 'freezePerson' || action === 'freezeBackground'
                ? { action, params: s.params, sourcePath: photo.path }
                : { action };
      enqueueLiquifySync(async () => {
        const st = await nativeClient.liquify(cmd);
        if (epoch !== photoEpoch.current) return;
        if (!comparing) await persistManualToolState(epoch, 'liquify', false);
        if (epoch !== photoEpoch.current || sessionSeq !== liquifySessionSeqRef.current) return;
        if (st.warning) editorActions.setErrorMsg(st.warning);
        editorActions.setLiquifyStatus(action === 'compareStart'
          ? { ...st, active: editorStore.getState().liquifyStatus.active }
          : st);
        if (action === 'undo' || action === 'redo' || action === 'reset' || action === 'scaleWarp') {
          liquifySessionDirtyRef.current = true;
        }
        if (comparing) {
          setLiquifyDeltaGrid(null);
          invalidateRecipeCaches(false);
          const latest = editorStore.getState();
          if (latest.params) {
            scheduleRender(latest.params, latest.curves, compareModeRef.current, latest.localCurves, true);
          }
          return;
        }
        const fetchOverlay = action !== 'pinEdges' && action !== 'scaleWarp';
        await refreshLiquifyView(epoch, sessionSeq, true, {
          fetchOverlay,
          gridMaxDim: 256,
          syncLiveField: true,
          hasFreeze: st.hasFreeze,
        });
      });
    },
    [photoEpoch, liquifySessionSeqRef, closeLiquifySession, enqueueLiquifySync, flushLiquifyDabs,
      refreshLiquifyView, persistManualToolState],
  );

  return {
    onLiquifyToolChange,
    resetLiquify,
    liquifyStatus,
    setLiquifyStatus: editorActions.setLiquifyStatus,
    liquifyMeshGrid,
    liquifyDeltaGrid,
    confirmLiquifyFrameSettled,
    handleLiquifyStrokeBegin,
    handleLiquifyDabs,
    handleLiquifyAction,
  };
}
