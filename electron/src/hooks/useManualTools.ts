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

export type LiquifyAction =
  | 'undo'
  | 'redo'
  | 'reset'
  | 'clearFreeze'
  | 'freezeFace'
  | 'freezeBackground'
  | 'pinEdges'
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
  clearRegionTiles,
  getDraftMaxEdge,
  scheduleRender,
}: UseManualToolsOptions) {
  const liquifyStatus = useEditorStore((s) => s.liquifyStatus);
  const liquifyMeshGrid = useEditorStore((s) => s.liquifyMeshGrid);
  const repairStatus = useEditorStore((s) => s.repairStatus);

  const liquifyDabQueueRef = useRef<LiquifyDabPayload[]>([]);
  const liquifyFlushBusyRef = useRef(false);
  const liquifySettledWantedRef = useRef(false);
  const liquifyBaseFrameRef = useRef<{ width: number; height: number; rgba: Uint8Array } | null>(
    null,
  );

  const resetManualToolsState = useCallback(() => {
    liquifyDabQueueRef.current = [];
    liquifyFlushBusyRef.current = false;
    liquifySettledWantedRef.current = false;
    liquifyBaseFrameRef.current = null;
    editorActions.setLiquifyMeshGrid(null);
    setLiveGpuPreview(null);
    editorActions.setLiquifyStatus({
      active: false,
      hasFreeze: false,
      canUndo: false,
      canRedo: false,
    });
    editorActions.setRepairStatus({ active: false, count: 0, canUndo: false, canRedo: false });
  }, [setLiveGpuPreview]);

  const fetchLiquifyWarpGrid = useCallback(
    async (epoch: number, maxEdge = 128): Promise<LiveGpuWarpGrid | null> => {
      try {
        const grid = await nativeClient.liquifyWarpGrid(maxEdge);
        if (epoch !== photoEpoch.current || !grid) return null;
        editorActions.setLiquifyMeshGrid(grid);
        return grid;
      } catch {
        return null;
      }
    },
    [photoEpoch],
  );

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
        if (cmd.action === 'eraseObject' || cmd.action === 'erasePassersby') {
          editorActions.setRepairStatus({
            active: Boolean(parsed.active),
            count: Number(parsed.count ?? 0),
            canUndo: Boolean(parsed.canUndo),
            canRedo: Boolean(parsed.canRedo),
          });
          const latest = editorStore.getState();
          if (activePhoto) {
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
        void (async () => {
          try {
            const st = await nativeClient.liquify({ action: 'beginSession' });
            if (epoch !== photoEpoch.current) return;
            editorActions.setLiquifyStatus({
              active: st.active,
              hasFreeze: st.hasFreeze,
              canUndo: st.canUndo,
              canRedo: st.canRedo,
            });
            const ov = await nativeClient.liquifyFreezeOverlay();
            if (epoch === photoEpoch.current) editorActions.setOverlayFrame(ov);
            const base = await nativeClient.liquifyBaseFrame();
            if (epoch === photoEpoch.current) liquifyBaseFrameRef.current = base;
            await fetchLiquifyWarpGrid(epoch, 128);
          } catch (err) {
            if (epoch === photoEpoch.current) editorActions.setErrorMsg(String(err));
          }
        })();
      } else if (prevTool === 'liquify' && nextTool !== 'liquify') {
        liquifyBaseFrameRef.current = null;
        editorActions.setLiquifyMeshGrid(null);
        setLiveGpuPreview(null);
        editorActions.setOverlayFrame(null);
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
    [photoEpoch, setLiveGpuPreview, fetchLiquifyWarpGrid],
  );

  const handleLiquifyStrokeBegin = useCallback(() => {
    const epoch = photoEpoch.current;
    void nativeClient
      .liquify({ action: 'beginStroke' })
      .then((st) => {
        if (epoch !== photoEpoch.current) return;
        editorActions.setLiquifyStatus({
          active: st.active,
          hasFreeze: st.hasFreeze,
          canUndo: st.canUndo,
          canRedo: st.canRedo,
        });
      })
      .catch((err) => {
        if (epoch === photoEpoch.current) editorActions.setErrorMsg(String(err));
      });
  }, [photoEpoch]);

  const handleLiquifyDabs = useCallback(
    (dabs: LiquifyDabPayload[], interactive: boolean) => {
      const curParams = editorStore.getState().params;
      if (!curParams) return;
      if (dabs.length > 0) liquifyDabQueueRef.current.push(...dabs);
      if (!interactive) liquifySettledWantedRef.current = true;
      if (liquifyFlushBusyRef.current) return;
      liquifyFlushBusyRef.current = true;
      const epoch = photoEpoch.current;
      void (async () => {
        try {
          while (liquifyDabQueueRef.current.length > 0 || liquifySettledWantedRef.current) {
            const batch = liquifyDabQueueRef.current.splice(0, 64);
            const settle =
              liquifyDabQueueRef.current.length === 0 && liquifySettledWantedRef.current;
            if (settle) liquifySettledWantedRef.current = false;
            if (batch.length > 0) {
              const st = await nativeClient.liquify({ action: 'dabs', dabs: batch });
              if (epoch !== photoEpoch.current) return;
              editorActions.setLiquifyStatus({
                active: st.active,
                hasFreeze: st.hasFreeze,
                canUndo: st.canUndo,
                canRedo: st.canRedo,
              });
            }
            if (batch.some((d) => d.mode === 'freeze' || d.mode === 'thaw') || settle) {
              const ov = await nativeClient.liquifyFreezeOverlay();
              if (epoch === photoEpoch.current) editorActions.setOverlayFrame(ov);
            }
            clearRegionTiles();
            const s = editorStore.getState();
            const pNow = s.params ?? curParams;
            const cNow = s.curves;
            const localCurvesArg =
              Object.keys(s.localCurves).length > 0 ? JSON.stringify(s.localCurves) : null;
            if (settle) {
              await fetchLiquifyWarpGrid(epoch, 128);
              if (epoch !== photoEpoch.current) return;
              const activePhoto = selectActivePhoto(editorStore.getState());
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
              void persistManualToolState(epoch, 'liquify');
              setLiveGpuPreview(null);
              void scheduleRender(pNow, cNow, compareModeRef.current, s.localCurves, true);
            } else {
              if (!liquifyBaseFrameRef.current) {
                const base = await nativeClient.liquifyBaseFrame();
                if (epoch !== photoEpoch.current) return;
                liquifyBaseFrameRef.current = base;
              }
              const grid = await fetchLiquifyWarpGrid(epoch, 128);
              if (epoch !== photoEpoch.current) return;
              if (grid && liquifyBaseFrameRef.current) {
                setLiveGpuPreview({ warpGrid: grid, warpBase: liquifyBaseFrameRef.current });
              } else {
                const edge = getDraftMaxEdge(pNow);
                const draft = await window.pixelmaster.renderPreview({
                  paramsJson: JSON.stringify(pNow),
                  curvesJson: JSON.stringify(cNow),
                  localCurvesJson: localCurvesArg,
                  maxWidth: edge,
                  maxHeight: edge,
                  neutralCompare: false,
                  interactive: true,
                });
                if (epoch !== photoEpoch.current) return;
                setAfterFrame(draft);
              }
            }
          }
        } catch (err) {
          if (epoch === photoEpoch.current) editorActions.setErrorMsg(String(err));
        } finally {
          liquifyFlushBusyRef.current = false;
        }
      })();
    },
    [
      photoEpoch,
      compareModeRef,
      setLiveGpuPreview,
      fetchLiquifyWarpGrid,
      clearRegionTiles,
      persistManualToolState,
      scheduleRender,
      getDraftMaxEdge,
      setAfterFrame,
    ],
  );

  const handleLiquifyAction = useCallback(
    (action: LiquifyAction, pinEdges?: boolean) => {
      const s = editorStore.getState();
      if (!s.params) return;
      const curParams = s.params;
      const epoch = photoEpoch.current;
      const cmd: LiquifyCommand =
        action === 'cancel'
          ? { action: 'cancelSession' }
          : action === 'commit'
            ? { action: 'commitSession' }
            : action === 'pinEdges'
              ? { action: 'setPinEdges', pinEdges: Boolean(pinEdges) }
              : { action };
      void (async () => {
        try {
          const st = await nativeClient.liquify(cmd);
          if (epoch !== photoEpoch.current) return;
          if (st.warning) editorActions.setErrorMsg(st.warning);
          editorActions.setLiquifyStatus({
            active: st.active,
            hasFreeze: st.hasFreeze,
            canUndo: st.canUndo,
            canRedo: st.canRedo,
          });
          setLiveGpuPreview(null);
          if (action === 'cancel' || action === 'commit') {
            liquifyBaseFrameRef.current = null;
            editorActions.setLiquifyMeshGrid(null);
            editorActions.setOverlayFrame(null);
          } else {
            const ov = await nativeClient.liquifyFreezeOverlay();
            if (epoch === photoEpoch.current) editorActions.setOverlayFrame(ov);
            await fetchLiquifyWarpGrid(epoch, 128);
          }
          clearRegionTiles();
          void persistManualToolState(epoch, 'liquify');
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
    [
      photoEpoch,
      compareModeRef,
      setLiveGpuPreview,
      fetchLiquifyWarpGrid,
      clearRegionTiles,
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
