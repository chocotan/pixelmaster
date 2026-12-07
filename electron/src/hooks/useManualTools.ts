import { useCallback, useRef } from 'react';
import type {
  AdjustParams,
  CanvasToolMode,
  CurveBank,
  PhotoRecord,
  RenderFrame,
} from '../types/editor';
import { createInitialHistory, pushHistoryStep } from '../state/history';
import { updateActivePhotoWithSync } from '../state/photoSyncMutation';
import {
  nativeClient,
  type LiquifyCommand,
  type LiquifyDabPayload,
  type RepairStrokePayload,
} from '../services/nativeClient';
import type { LiveGpuPreview, LiveGpuWarpGrid } from '../components/CanvasViewport';
import {
  editorActions,
  editorStore,
  selectActivePhoto,
  useEditorStore,
} from '../store/editorStore';
import { LocalLiquifyEngine } from '../components/canvas/localLiquifyEngine';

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
}

export interface RepairStatus {
  active: boolean;
  count: number;
  canUndo: boolean;
  canRedo: boolean;
}

export interface UseManualToolsOptions {
  photoEpoch: React.MutableRefObject<number>;
  compareModeRef: React.MutableRefObject<'none' | 'before' | 'split'>;
  setAfterFrame: React.Dispatch<React.SetStateAction<RenderFrame | null>>;
  setLiveGpuPreview: React.Dispatch<React.SetStateAction<LiveGpuPreview | null>>;
  invalidateRetouchBlendCache: () => void;
  clearRegionTiles: () => void;
  getDraftMaxEdge: (nextParams?: AdjustParams | null) => number;
  scheduleRender: (
    nextParams: AdjustParams,
    nextCurves: CurveBank,
    mode: 'none' | 'before' | 'split',
    nextLocalCurves?: Record<string, CurveBank>,
    settled?: boolean,
  ) => void;
}

export function useManualTools({
  photoEpoch,
  compareModeRef,
  setAfterFrame,
  setLiveGpuPreview,
  invalidateRetouchBlendCache,
  clearRegionTiles,
  getDraftMaxEdge,
  scheduleRender,
}: UseManualToolsOptions) {
  const liquifyStatus = useEditorStore((s) => s.liquifyStatus);
  const liquifyMeshGrid = useEditorStore((s) => s.liquifyMeshGrid);
  const repairStatus = useEditorStore((s) => s.repairStatus);

  const localLiquifyRef = useRef<LocalLiquifyEngine>(new LocalLiquifyEngine());
  const pendingStrokeDabsRef = useRef<LiquifyDabPayload[]>([]);
  const liquifyRafRef = useRef<number | null>(null);
  const liquifySyncChainRef = useRef<Promise<void>>(Promise.resolve());
  const liquifySessionSeqRef = useRef(0);
  const liquifyCompareHeldRef = useRef(false);
  const liquifyClosingByActionRef = useRef(false);
  const liquifyBaseFrameRef = useRef<{ width: number; height: number; rgba: Uint8Array } | null>(
    null,
  );

  const pushLocalLiquifyGpuFrame = useCallback(
    (pushOverlay: boolean) => {
      const eng = localLiquifyRef.current;
      const base = liquifyBaseFrameRef.current;
      const ui = editorStore.getState().turingUi;
      if (base && eng.width > 0 && eng.height > 0) {
        if (liquifyCompareHeldRef.current) {
          setLiveGpuPreview({ warpGrid: null, warpBase: base });
        } else {
          const grid: LiveGpuWarpGrid = {
            width: eng.width,
            height: eng.height,
            data: eng.grid,
            version: eng.warpVersion,
          };
          setLiveGpuPreview({ warpGrid: grid, warpBase: base });
          if (ui.liquifyShowMesh) {
            editorActions.setLiquifyMeshGrid(grid);
          }
        }
      }
      if (pushOverlay) {
        if (ui.liquifyShowMask && eng.hasFreeze && eng.width > 0 && eng.height > 0) {
          editorActions.setOverlayFrame({
            width: eng.width,
            height: eng.height,
            rgba: eng.overlayRgba,
            version: eng.overlayVersion,
          });
        } else {
          editorActions.setOverlayFrame(null);
        }
      }
    },
    [setLiveGpuPreview],
  );

  const resetManualToolsState = useCallback(() => {
    liquifySessionSeqRef.current += 1;
    pendingStrokeDabsRef.current = [];
    liquifyCompareHeldRef.current = false;
    if (liquifyRafRef.current !== null) {
      window.cancelAnimationFrame(liquifyRafRef.current);
      liquifyRafRef.current = null;
    }
    liquifyBaseFrameRef.current = null;
    invalidateRetouchBlendCache();
    editorActions.setLiquifyMeshGrid(null);
    setLiveGpuPreview(null);
    editorActions.setLiquifyStatus({
      active: false,
      hasFreeze: false,
      canUndo: false,
      canRedo: false,
    });
    editorActions.setRepairStatus({ active: false, count: 0, canUndo: false, canRedo: false });
  }, [setLiveGpuPreview, invalidateRetouchBlendCache]);

  const persistManualToolState = useCallback(
    async (epoch: number, kind: 'liquify' | 'repair') => {
      try {
        const st =
          kind === 'liquify'
            ? await nativeClient.liquify({ action: 'exportState' })
            : await nativeClient.repair({ action: 'exportState' });
        if (epoch !== photoEpoch.current) return;
        const saved = st.state ?? null;
        const s = editorStore.getState();
        if (s.activeIndex < 0) return;
        const patch: Partial<PhotoRecord> =
          kind === 'liquify' ? { manualLiquify: saved } : { manualRepair: saved };
        editorActions.setPhotos((prev) =>
          updateActivePhotoWithSync(
            prev,
            s.activeIndex,
            patch,
            {
              autoSync: s.autoSync,
              syncScope: s.syncScope,
              syncGroups: s.syncGroups,
              selectedIndices: s.selectedPhotoIndices,
            },
            {
              requiredGroup: 'manual',
              applyToTarget: (_src, dst) => ({ ...dst, ...patch }),
            },
          ),
        );
      } catch {
        // ignore exportState error if session closed
      }
    },
    [photoEpoch],
  );

  const runAiRemoveCmd = useCallback(
    async (cmd: Record<string, unknown>): Promise<Record<string, unknown> | null> => {
      const s = editorStore.getState();
      if (!s.params) return null;
      const curParams = s.params;
      const activePhoto = selectActivePhoto(s);
      const epoch = photoEpoch.current;
      try {
        const parsed = await nativeClient.aiRemove(cmd);
        if (epoch !== photoEpoch.current) return null;
        if (
          cmd.action === 'eraseObject' ||
          cmd.action === 'erasePassersby' ||
          (cmd.action === 'eraseBackStroke' && parsed.modified)
        ) {
          editorActions.setRepairStatus({
            active: Boolean(parsed.active),
            count: Number(parsed.count ?? 0),
            canUndo: Boolean(parsed.canUndo),
            canRedo: Boolean(parsed.canRedo),
          });
          const latest = editorStore.getState();
          if (activePhoto && cmd.action !== 'eraseBackStroke') {
            const label = cmd.action === 'erasePassersby' ? 'AI 去路人' : 'AI 去杂物';
            editorActions.setHistoryByPhoto((prev) => {
              const cur = prev[activePhoto.path] ?? createInitialHistory(curParams, latest.curves);
              return {
                ...prev,
                [activePhoto.path]: pushHistoryStep(
                  cur,
                  { label, kind: 'repair', params: curParams, curves: latest.curves },
                  false,
                ),
              };
            });
          }
          clearRegionTiles();
          void persistManualToolState(epoch, 'repair');
          void scheduleRender(
            curParams,
            latest.curves,
            compareModeRef.current,
            latest.localCurves,
            true,
          );
        }
        return parsed;
      } catch (err) {
        if (epoch === photoEpoch.current) editorActions.setErrorMsg(String(err));
        return null;
      }
    },
    [photoEpoch, compareModeRef, clearRegionTiles, persistManualToolState, scheduleRender],
  );

  const handleCanvasToolChange = useCallback(
    (nextTool: CanvasToolMode) => {
      const prevTool = editorStore.getState().canvasTool;
      editorActions.setCanvasTool(nextTool);
      const epoch = photoEpoch.current;
      if (nextTool === 'liquify' && prevTool !== 'liquify') {
        const sessionSeq = ++liquifySessionSeqRef.current;
        liquifyCompareHeldRef.current = false;
        pendingStrokeDabsRef.current = [];
        void (async () => {
          try {
            const st = await nativeClient.liquify({ action: 'beginSession' });
            if (epoch !== photoEpoch.current || sessionSeq !== liquifySessionSeqRef.current) return;
            editorActions.setLiquifyStatus({
              active: st.active,
              hasFreeze: st.hasFreeze,
              canUndo: st.canUndo,
              canRedo: st.canRedo,
            });
            const [ov, base, grid] = await Promise.all([
              nativeClient.liquifyFreezeOverlay(),
              nativeClient.liquifyBaseFrame(),
              nativeClient.liquifyWarpGrid(384),
            ]);
            if (epoch !== photoEpoch.current || sessionSeq !== liquifySessionSeqRef.current) return;
            liquifyBaseFrameRef.current = base;
            localLiquifyRef.current.syncFromBackend(
              grid,
              ov,
              st.pinEdges ?? editorStore.getState().turingUi.liquifyPinEdges,
              { width: st.width, height: st.height },
            );
            clearRegionTiles();
            pushLocalLiquifyGpuFrame(true);
          } catch (err) {
            if (epoch === photoEpoch.current) editorActions.setErrorMsg(String(err));
          }
        })();
      } else if (prevTool === 'liquify' && nextTool !== 'liquify') {
        const closedByExplicitAction = liquifyClosingByActionRef.current;
        liquifyClosingByActionRef.current = false;
        liquifySessionSeqRef.current += 1;
        pendingStrokeDabsRef.current = [];
        liquifyCompareHeldRef.current = false;
        if (liquifyRafRef.current !== null) {
          window.cancelAnimationFrame(liquifyRafRef.current);
          liquifyRafRef.current = null;
        }
        liquifyBaseFrameRef.current = null;
        editorActions.setLiquifyMeshGrid(null);
        setLiveGpuPreview(null);
        editorActions.setOverlayFrame(null);
        invalidateRetouchBlendCache();
        if (!closedByExplicitAction) {
          // User closed the Liquify panel via the toolbar toggle / X button: commit smoothly and render.
          const s = editorStore.getState();
          if (s.params) {
            const curParams = s.params;
            liquifySyncChainRef.current = liquifySyncChainRef.current
              .then(async () => {
                if (epoch !== photoEpoch.current) return;
                const st = await nativeClient.liquify({ action: 'commitSession' });
                if (epoch !== photoEpoch.current) return;
                editorActions.setLiquifyStatus({
                  active: st.active,
                  hasFreeze: st.hasFreeze,
                  canUndo: st.canUndo,
                  canRedo: st.canRedo,
                });
                clearRegionTiles();
                void persistManualToolState(epoch, 'liquify');
                const latest = editorStore.getState();
                void scheduleRender(
                  latest.params ?? curParams,
                  latest.curves,
                  compareModeRef.current,
                  latest.localCurves,
                  true,
                );
              })
              .catch((err) => {
                if (epoch === photoEpoch.current) editorActions.setErrorMsg(String(err));
              });
          }
        }
      }
      if (nextTool === 'remove' && prevTool !== 'remove') {
        void nativeClient
          .repair({ action: 'status' })
          .then((st) => {
            if (epoch !== photoEpoch.current) return;
            editorActions.setRepairStatus({
              active: st.active,
              count: st.count,
              canUndo: st.canUndo,
              canRedo: st.canRedo,
            });
          })
          .catch(() => {});
      }
    },
    [
      photoEpoch,
      compareModeRef,
      setLiveGpuPreview,
      clearRegionTiles,
      invalidateRetouchBlendCache,
      pushLocalLiquifyGpuFrame,
      persistManualToolState,
      scheduleRender,
    ],
  );

  const enqueueLiquifySync = useCallback((fn: () => Promise<void>) => {
    liquifySyncChainRef.current = liquifySyncChainRef.current
      .then(fn)
      .catch((err) => {
        editorActions.setErrorMsg(String(err));
      });
  }, []);

  const handleLiquifyStrokeBegin = useCallback(() => {
    const epoch = photoEpoch.current;
    const sessionSeq = liquifySessionSeqRef.current;
    pendingStrokeDabsRef.current = [];
    enqueueLiquifySync(async () => {
      if (epoch !== photoEpoch.current || sessionSeq !== liquifySessionSeqRef.current) return;
      const st = await nativeClient.liquify({ action: 'beginStroke' });
      if (epoch !== photoEpoch.current) return;
      editorActions.setLiquifyStatus({
        active: st.active,
        hasFreeze: st.hasFreeze,
        canUndo: st.canUndo,
        canRedo: st.canRedo,
      });
    });
  }, [photoEpoch, enqueueLiquifySync]);

  const handleLiquifyDabs = useCallback(
    (dabs: LiquifyDabPayload[], interactive: boolean) => {
      const curParams = editorStore.getState().params;
      if (!curParams) return;
      const epoch = photoEpoch.current;
      const sessionSeq = liquifySessionSeqRef.current;

      if (dabs.length > 0) {
        // 120 FPS zero-IPC local brush evaluation (~0.15 ms)
        const res = localLiquifyRef.current.applyDabs(dabs);
        pendingStrokeDabsRef.current.push(...dabs);
        if (res.warpDirty || res.freezeDirty) {
          const needOverlay = res.freezeDirty;
          if (liquifyRafRef.current === null) {
            liquifyRafRef.current = window.requestAnimationFrame(() => {
              liquifyRafRef.current = null;
              if (sessionSeq !== liquifySessionSeqRef.current || epoch !== photoEpoch.current) return;
              pushLocalLiquifyGpuFrame(needOverlay);
            });
          } else if (needOverlay) {
            pushLocalLiquifyGpuFrame(true);
          }
        }
      }

      // On mouseUp: keep the smooth GPU-warped preview alive (ZERO flash / ZERO Halide stall!)
      // and asynchronously commit the stroke's dabs to Rust in one single IPC call.
      if (!interactive) {
        const strokeDabs = pendingStrokeDabsRef.current.splice(0);
        if (strokeDabs.length === 0) return;
        enqueueLiquifySync(async () => {
          if (epoch !== photoEpoch.current || sessionSeq !== liquifySessionSeqRef.current) return;
          const st = await nativeClient.liquify({ action: 'dabs', dabs: strokeDabs });
          if (epoch !== photoEpoch.current) return;
          editorActions.setLiquifyStatus({
            active: st.active,
            hasFreeze: st.hasFreeze,
            canUndo: st.canUndo,
            canRedo: st.canRedo,
          });
          const s = editorStore.getState();
          const pNow = s.params ?? curParams;
          const cNow = s.curves;
          const activePhoto = selectActivePhoto(s);
          if (activePhoto) {
            editorActions.setHistoryByPhoto((prev) => {
              const cur = prev[activePhoto.path] ?? createInitialHistory(pNow, cNow);
              return {
                ...prev,
                [activePhoto.path]: pushHistoryStep(
                  cur,
                  { label: '手动液化', kind: 'liquify', params: pNow, curves: cNow },
                  false,
                ),
              };
            });
          }
          clearRegionTiles();
          invalidateRetouchBlendCache();
          void persistManualToolState(epoch, 'liquify');
        });
      }
    },
    [
      photoEpoch,
      enqueueLiquifySync,
      pushLocalLiquifyGpuFrame,
      clearRegionTiles,
      invalidateRetouchBlendCache,
      persistManualToolState,
    ],
  );

  const handleLiquifyAction = useCallback(
    (action: LiquifyAction, arg?: boolean | number) => {
      const s = editorStore.getState();
      if (!s.params) return;
      const curParams = s.params;
      const epoch = photoEpoch.current;
      const sessionSeq = liquifySessionSeqRef.current;

      // Instant zero-IPC UI actions (compare hold, freeze mask visibility toggle)
      if (action === 'compareStart') {
        liquifyCompareHeldRef.current = true;
        pushLocalLiquifyGpuFrame(false);
        return;
      }
      if (action === 'compareEnd') {
        liquifyCompareHeldRef.current = false;
        pushLocalLiquifyGpuFrame(false);
        return;
      }
      if (action === 'showMask') {
        pushLocalLiquifyGpuFrame(true);
        return;
      }

      const cmd: LiquifyCommand =
        action === 'cancel'
          ? { action: 'cancelSession' }
          : action === 'commit'
            ? { action: 'commitSession' }
            : action === 'pinEdges'
              ? { action: 'setPinEdges', pinEdges: Boolean(arg) }
              : action === 'scaleWarp'
                ? { action: 'scaleWarp', factor: typeof arg === 'number' ? arg : 0.5 }
                : { action };

      if (action === 'pinEdges') {
        localLiquifyRef.current.setPinEdges(Boolean(arg));
      }
      if (action === 'cancel' || action === 'commit') {
        liquifyClosingByActionRef.current = true;
      }

      enqueueLiquifySync(async () => {
        const st = await nativeClient.liquify(cmd);
        if (epoch !== photoEpoch.current) return;
        if (st.warning) editorActions.setErrorMsg(st.warning);
        editorActions.setLiquifyStatus({
          active: st.active,
          hasFreeze: st.hasFreeze,
          canUndo: st.canUndo,
          canRedo: st.canRedo,
        });
        if (action === 'cancel' || action === 'commit') {
          liquifySessionSeqRef.current += 1;
          pendingStrokeDabsRef.current = [];
          liquifyCompareHeldRef.current = false;
          if (liquifyRafRef.current !== null) {
            window.cancelAnimationFrame(liquifyRafRef.current);
            liquifyRafRef.current = null;
          }
          liquifyBaseFrameRef.current = null;
          editorActions.setLiquifyMeshGrid(null);
          setLiveGpuPreview(null);
          editorActions.setOverlayFrame(null);
          clearRegionTiles();
          invalidateRetouchBlendCache();
          void persistManualToolState(epoch, 'liquify');
          const latest = editorStore.getState();
          void scheduleRender(
            latest.params ?? curParams,
            latest.curves,
            compareModeRef.current,
            latest.localCurves,
            true,
          );
        } else {
          // Stay smoothly in 120 FPS WebGL2 preview without re-running Halide!
          if (sessionSeq !== liquifySessionSeqRef.current) return;
          const [ov, grid] = await Promise.all([
            nativeClient.liquifyFreezeOverlay(),
            nativeClient.liquifyWarpGrid(384),
          ]);
          if (epoch !== photoEpoch.current || sessionSeq !== liquifySessionSeqRef.current) return;
          localLiquifyRef.current.syncFromBackend(
            grid,
            ov,
            st.pinEdges ?? editorStore.getState().turingUi.liquifyPinEdges,
            { width: st.width, height: st.height },
          );
          pushLocalLiquifyGpuFrame(true);
          clearRegionTiles();
          invalidateRetouchBlendCache();
          void persistManualToolState(epoch, 'liquify');
        }
      });
    },
    [
      photoEpoch,
      compareModeRef,
      setLiveGpuPreview,
      enqueueLiquifySync,
      pushLocalLiquifyGpuFrame,
      clearRegionTiles,
      invalidateRetouchBlendCache,
      persistManualToolState,
      scheduleRender,
    ],
  );

  const handleRepairStroke = useCallback(
    (stroke: RepairStrokePayload) => {
      const s = editorStore.getState();
      if (!s.params) return;
      const curParams = s.params;
      const activePhoto = selectActivePhoto(s);
      const epoch = photoEpoch.current;
      void (async () => {
        try {
          const st = await nativeClient.repair({ action: 'addStroke', stroke });
          if (epoch !== photoEpoch.current) return;
          editorActions.setRepairStatus({
            active: st.active,
            count: st.count,
            canUndo: st.canUndo,
            canRedo: st.canRedo,
          });
          const latest = editorStore.getState();
          if (activePhoto) {
            const label =
              stroke.mode === 'stamp'
                ? '仿制图章'
                : stroke.mode === 'patch'
                  ? '修补画笔'
                  : '智能消除笔';
            editorActions.setHistoryByPhoto((prev) => {
              const cur = prev[activePhoto.path] ?? createInitialHistory(curParams, latest.curves);
              return {
                ...prev,
                [activePhoto.path]: pushHistoryStep(
                  cur,
                  { label, kind: 'repair', params: curParams, curves: latest.curves },
                  false,
                ),
              };
            });
          }
          clearRegionTiles();
          void persistManualToolState(epoch, 'repair');
          void scheduleRender(
            curParams,
            latest.curves,
            compareModeRef.current,
            latest.localCurves,
            true,
          );
        } catch (err) {
          if (epoch === photoEpoch.current) editorActions.setErrorMsg(String(err));
        }
      })();
    },
    [photoEpoch, compareModeRef, clearRegionTiles, persistManualToolState, scheduleRender],
  );

  const handleRepairAction = useCallback(
    (action: 'undo' | 'redo' | 'clear') => {
      const s = editorStore.getState();
      if (!s.params) return;
      const curParams = s.params;
      const epoch = photoEpoch.current;
      void (async () => {
        try {
          const st = await nativeClient.repair({ action });
          if (epoch !== photoEpoch.current) return;
          editorActions.setRepairStatus({
            active: st.active,
            count: st.count,
            canUndo: st.canUndo,
            canRedo: st.canRedo,
          });
          clearRegionTiles();
          void persistManualToolState(epoch, 'repair');
          const latest = editorStore.getState();
          void scheduleRender(
            curParams,
            latest.curves,
            compareModeRef.current,
            latest.localCurves,
            true,
          );
        } catch (err) {
          if (epoch === photoEpoch.current) editorActions.setErrorMsg(String(err));
        }
      })();
    },
    [photoEpoch, compareModeRef, clearRegionTiles, persistManualToolState, scheduleRender],
  );

  const handleRemoveClick = useCallback(
    async (nx: number, ny: number) => {
      const s = editorStore.getState();
      if (!s.params) return;
      const epoch = photoEpoch.current;
      try {
        const op = {
          kind: 'spotHeal',
          source: [nx, ny],
          radius: Math.max(0.005, s.turingUi.repairSize / 1400),
        };
        await window.pixelmaster.applyRemove(JSON.stringify(op));
        if (epoch !== photoEpoch.current) return;
        const latest = editorStore.getState();
        void scheduleRender(s.params, latest.curves, compareModeRef.current);
      } catch (err) {
        if (epoch === photoEpoch.current) editorActions.setErrorMsg(String(err));
      }
    },
    [photoEpoch, compareModeRef, scheduleRender],
  );

  return {
    liquifyStatus,
    setLiquifyStatus: editorActions.setLiquifyStatus,
    liquifyMeshGrid,
    repairStatus,
    setRepairStatus: editorActions.setRepairStatus,
    resetManualToolsState,
    runAiRemoveCmd,
    handleCanvasToolChange,
    handleLiquifyStrokeBegin,
    handleLiquifyDabs,
    handleLiquifyAction,
    handleRepairStroke,
    handleRepairAction,
    handleRemoveClick,
  };
}
