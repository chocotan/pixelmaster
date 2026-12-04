import { useCallback, useRef, useState } from 'react';
import type {
  AdjustParams,
  CanvasToolMode,
  CurveBank,
  PhotoRecord,
  RenderFrame,
} from '../types/editor';
import {
  createInitialHistory,
  pushHistoryStep,
  type EditorHistoryState,
} from '../state/history';
import { type SyncGroups, type SyncScope } from '../utils/syncSettings';
import { updateActivePhotoWithSync } from '../state/photoSyncMutation';
import {
  nativeClient,
  type LiquifyCommand,
  type LiquifyDabPayload,
  type RepairStrokePayload,
} from '../services/nativeClient';
import type { TuringUiState } from '../state/turingUiState';
import type { LiveGpuPreview, LiveGpuWarpGrid } from '../components/CanvasViewport';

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
  activePhoto: PhotoRecord | null;
  canvasTool: CanvasToolMode;
  turingUi: TuringUiState;
  paramsRef: React.MutableRefObject<AdjustParams | null>;
  curvesRef: React.MutableRefObject<CurveBank>;
  compareModeRef: React.MutableRefObject<'none' | 'before' | 'split'>;
  localCurvesRef: React.MutableRefObject<Record<string, CurveBank>>;
  photoEpoch: React.MutableRefObject<number>;
  activeIndexRef: React.MutableRefObject<number>;
  autoSyncRef: React.MutableRefObject<boolean>;
  syncScopeRef: React.MutableRefObject<SyncScope>;
  syncGroupsRef: React.MutableRefObject<SyncGroups>;
  selectedPhotoIndicesRef: React.MutableRefObject<Set<number>>;
  setCanvasTool: React.Dispatch<React.SetStateAction<CanvasToolMode>>;
  setPhotos: React.Dispatch<React.SetStateAction<PhotoRecord[]>>;
  setHistoryByPhoto: React.Dispatch<React.SetStateAction<Record<string, EditorHistoryState>>>;
  setAfterFrame: React.Dispatch<React.SetStateAction<RenderFrame | null>>;
  setOverlayFrame: React.Dispatch<
    React.SetStateAction<{ width: number; height: number; rgba: Uint8Array } | null>
  >;
  setLiveGpuPreview: React.Dispatch<React.SetStateAction<LiveGpuPreview | null>>;
  setErrorMsg: React.Dispatch<React.SetStateAction<string | null>>;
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
  activePhoto,
  canvasTool,
  turingUi,
  paramsRef,
  curvesRef,
  compareModeRef,
  localCurvesRef,
  photoEpoch,
  activeIndexRef,
  autoSyncRef,
  syncScopeRef,
  syncGroupsRef,
  selectedPhotoIndicesRef,
  setCanvasTool,
  setPhotos,
  setHistoryByPhoto,
  setAfterFrame,
  setOverlayFrame,
  setLiveGpuPreview,
  setErrorMsg,
  clearRegionTiles,
  getDraftMaxEdge,
  scheduleRender,
}: UseManualToolsOptions) {
  const [liquifyStatus, setLiquifyStatus] = useState<LiquifyStatus>({
    active: false,
    hasFreeze: false,
    canUndo: false,
    canRedo: false,
  });
  const [repairStatus, setRepairStatus] = useState<RepairStatus>({
    active: false,
    count: 0,
    canUndo: false,
    canRedo: false,
  });
  const [liquifyMeshGrid, setLiquifyMeshGrid] = useState<LiveGpuWarpGrid | null>(null);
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
    setLiquifyMeshGrid(null);
    setLiveGpuPreview(null);
    setLiquifyStatus({ active: false, hasFreeze: false, canUndo: false, canRedo: false });
    setRepairStatus({ active: false, count: 0, canUndo: false, canRedo: false });
  }, [setLiveGpuPreview]);

  const fetchLiquifyWarpGrid = useCallback(
    async (epoch: number, maxEdge = 128): Promise<LiveGpuWarpGrid | null> => {
      try {
        const grid = await nativeClient.liquifyWarpGrid(maxEdge);
        if (epoch !== photoEpoch.current || !grid) return null;
        setLiquifyMeshGrid(grid);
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
        const idx = activeIndexRef.current;
        if (idx < 0) return;
        const patch: Partial<PhotoRecord> =
          kind === 'liquify' ? { manualLiquify: saved } : { manualRepair: saved };
        setPhotos((prev) =>
          updateActivePhotoWithSync(
            prev,
            idx,
            patch,
            {
              autoSync: autoSyncRef.current,
              syncScope: syncScopeRef.current,
              syncGroups: syncGroupsRef.current,
              selectedIndices: selectedPhotoIndicesRef.current,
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
    [
      photoEpoch,
      activeIndexRef,
      setPhotos,
      autoSyncRef,
      syncScopeRef,
      syncGroupsRef,
      selectedPhotoIndicesRef,
    ],
  );

  const persistManualLiquify = useCallback(
    (epoch: number) => persistManualToolState(epoch, 'liquify'),
    [persistManualToolState],
  );

  const persistManualRepair = useCallback(
    (epoch: number) => persistManualToolState(epoch, 'repair'),
    [persistManualToolState],
  );

  const runAiRemoveCmd = useCallback(
    async (cmd: Record<string, unknown>): Promise<Record<string, unknown> | null> => {
      const curParams = paramsRef.current;
      if (!curParams) return null;
      const epoch = photoEpoch.current;
      try {
        const parsed = await nativeClient.aiRemove(cmd);
        if (epoch !== photoEpoch.current) return null;
        if (cmd.action === 'eraseObject' || cmd.action === 'erasePassersby') {
          setRepairStatus({
            active: Boolean(parsed.active),
            count: Number(parsed.count ?? 0),
            canUndo: Boolean(parsed.canUndo),
            canRedo: Boolean(parsed.canRedo),
          });
          if (activePhoto) {
            const label = cmd.action === 'erasePassersby' ? 'AI 去路人' : 'AI 去杂物';
            setHistoryByPhoto((prev) => {
              const cur =
                prev[activePhoto.path] ?? createInitialHistory(curParams, curvesRef.current);
              return {
                ...prev,
                [activePhoto.path]: pushHistoryStep(
                  cur,
                  { label, kind: 'repair', params: curParams, curves: curvesRef.current },
                  false,
                ),
              };
            });
          }
          clearRegionTiles();
          void persistManualRepair(epoch);
          void scheduleRender(
            curParams,
            curvesRef.current,
            compareModeRef.current,
            localCurvesRef.current,
            true,
          );
        }
        return parsed;
      } catch (err) {
        if (epoch === photoEpoch.current) setErrorMsg(String(err));
        return null;
      }
    },
    [
      activePhoto,
      paramsRef,
      curvesRef,
      compareModeRef,
      localCurvesRef,
      photoEpoch,
      setHistoryByPhoto,
      setErrorMsg,
      clearRegionTiles,
      persistManualRepair,
      scheduleRender,
    ],
  );

  const handleCanvasToolChange = useCallback(
    (nextTool: CanvasToolMode) => {
      const prevTool = canvasTool;
      setCanvasTool(nextTool);
      const epoch = photoEpoch.current;
      if (nextTool === 'liquify' && prevTool !== 'liquify') {
        void (async () => {
          try {
            const st = await nativeClient.liquify({ action: 'beginSession' });
            if (epoch !== photoEpoch.current) return;
            setLiquifyStatus({
              active: st.active,
              hasFreeze: st.hasFreeze,
              canUndo: st.canUndo,
              canRedo: st.canRedo,
            });
            const ov = await nativeClient.liquifyFreezeOverlay();
            if (epoch === photoEpoch.current) setOverlayFrame(ov);
            const base = await nativeClient.liquifyBaseFrame();
            if (epoch === photoEpoch.current) {
              liquifyBaseFrameRef.current = base;
            }
            await fetchLiquifyWarpGrid(epoch, 128);
          } catch (err) {
            if (epoch === photoEpoch.current) setErrorMsg(String(err));
          }
        })();
      } else if (prevTool === 'liquify' && nextTool !== 'liquify') {
        liquifyBaseFrameRef.current = null;
        setLiquifyMeshGrid(null);
        setLiveGpuPreview(null);
        setOverlayFrame(null);
      }
      if (nextTool === 'remove' && prevTool !== 'remove') {
        void nativeClient
          .repair({ action: 'status' })
          .then((st) => {
            if (epoch !== photoEpoch.current) return;
            setRepairStatus({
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
      canvasTool,
      setCanvasTool,
      photoEpoch,
      setOverlayFrame,
      setLiveGpuPreview,
      fetchLiquifyWarpGrid,
      setErrorMsg,
    ],
  );

  const handleLiquifyStrokeBegin = useCallback(() => {
    const epoch = photoEpoch.current;
    void nativeClient
      .liquify({ action: 'beginStroke' })
      .then((st) => {
        if (epoch !== photoEpoch.current) return;
        setLiquifyStatus({
          active: st.active,
          hasFreeze: st.hasFreeze,
          canUndo: st.canUndo,
          canRedo: st.canRedo,
        });
      })
      .catch((err) => {
        if (epoch === photoEpoch.current) setErrorMsg(String(err));
      });
  }, [photoEpoch, setErrorMsg]);

  const handleLiquifyDabs = useCallback(
    (dabs: LiquifyDabPayload[], interactive: boolean) => {
      const curParams = paramsRef.current;
      if (!curParams) return;
      if (dabs.length > 0) {
        liquifyDabQueueRef.current.push(...dabs);
      }
      if (!interactive) {
        liquifySettledWantedRef.current = true;
      }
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
              setLiquifyStatus({
                active: st.active,
                hasFreeze: st.hasFreeze,
                canUndo: st.canUndo,
                canRedo: st.canRedo,
              });
            }
            if (batch.some((d) => d.mode === 'freeze' || d.mode === 'thaw') || settle) {
              const ov = await nativeClient.liquifyFreezeOverlay();
              if (epoch === photoEpoch.current) setOverlayFrame(ov);
            }
            clearRegionTiles();
            const pNow = paramsRef.current ?? curParams;
            const cNow = curvesRef.current;
            const localCurvesArg =
              Object.keys(localCurvesRef.current).length > 0
                ? JSON.stringify(localCurvesRef.current)
                : null;
            if (settle) {
              await fetchLiquifyWarpGrid(epoch, 128);
              if (epoch !== photoEpoch.current) return;
              if (activePhoto) {
                setHistoryByPhoto((prev) => {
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
              void persistManualLiquify(epoch);
              setLiveGpuPreview(null);
              void scheduleRender(pNow, cNow, compareModeRef.current, localCurvesRef.current, true);
            } else {
              if (!liquifyBaseFrameRef.current) {
                const base = await nativeClient.liquifyBaseFrame();
                if (epoch !== photoEpoch.current) return;
                liquifyBaseFrameRef.current = base;
              }
              const grid = await fetchLiquifyWarpGrid(epoch, 128);
              if (epoch !== photoEpoch.current) return;
              if (grid && liquifyBaseFrameRef.current) {
                setLiveGpuPreview({
                  warpGrid: grid,
                  warpBase: liquifyBaseFrameRef.current,
                });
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
          if (epoch === photoEpoch.current) setErrorMsg(String(err));
        } finally {
          liquifyFlushBusyRef.current = false;
        }
      })();
    },
    [
      activePhoto,
      paramsRef,
      curvesRef,
      compareModeRef,
      localCurvesRef,
      photoEpoch,
      setOverlayFrame,
      setLiveGpuPreview,
      setHistoryByPhoto,
      fetchLiquifyWarpGrid,
      clearRegionTiles,
      persistManualLiquify,
      scheduleRender,
      getDraftMaxEdge,
      setAfterFrame,
      setErrorMsg,
    ],
  );

  const handleLiquifyAction = useCallback(
    (action: LiquifyAction, pinEdges?: boolean) => {
      const curParams = paramsRef.current;
      if (!curParams) return;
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
          if (st.warning) setErrorMsg(st.warning);
          setLiquifyStatus({
            active: st.active,
            hasFreeze: st.hasFreeze,
            canUndo: st.canUndo,
            canRedo: st.canRedo,
          });
          setLiveGpuPreview(null);
          if (action === 'cancel' || action === 'commit') {
            liquifyBaseFrameRef.current = null;
            setLiquifyMeshGrid(null);
            setOverlayFrame(null);
          } else {
            const ov = await nativeClient.liquifyFreezeOverlay();
            if (epoch === photoEpoch.current) setOverlayFrame(ov);
            await fetchLiquifyWarpGrid(epoch, 128);
          }
          clearRegionTiles();
          void persistManualLiquify(epoch);
          void scheduleRender(
            curParams,
            curvesRef.current,
            compareModeRef.current,
            localCurvesRef.current,
            true,
          );
        } catch (err) {
          if (epoch === photoEpoch.current) setErrorMsg(String(err));
        }
      })();
    },
    [
      paramsRef,
      curvesRef,
      compareModeRef,
      localCurvesRef,
      photoEpoch,
      setOverlayFrame,
      setLiveGpuPreview,
      fetchLiquifyWarpGrid,
      clearRegionTiles,
      persistManualLiquify,
      scheduleRender,
      setErrorMsg,
    ],
  );

  const handleRepairStroke = useCallback(
    (stroke: RepairStrokePayload) => {
      const curParams = paramsRef.current;
      if (!curParams) return;
      const epoch = photoEpoch.current;
      void (async () => {
        try {
          const st = await nativeClient.repair({ action: 'addStroke', stroke });
          if (epoch !== photoEpoch.current) return;
          setRepairStatus({
            active: st.active,
            count: st.count,
            canUndo: st.canUndo,
            canRedo: st.canRedo,
          });
          if (activePhoto) {
            const label =
              stroke.mode === 'stamp'
                ? '仿制图章'
                : stroke.mode === 'patch'
                  ? '修补画笔'
                  : '智能消除笔';
            setHistoryByPhoto((prev) => {
              const cur =
                prev[activePhoto.path] ?? createInitialHistory(curParams, curvesRef.current);
              return {
                ...prev,
                [activePhoto.path]: pushHistoryStep(
                  cur,
                  { label, kind: 'repair', params: curParams, curves: curvesRef.current },
                  false,
                ),
              };
            });
          }
          clearRegionTiles();
          void persistManualRepair(epoch);
          void scheduleRender(
            curParams,
            curvesRef.current,
            compareModeRef.current,
            localCurvesRef.current,
            true,
          );
        } catch (err) {
          if (epoch === photoEpoch.current) setErrorMsg(String(err));
        }
      })();
    },
    [
      activePhoto,
      paramsRef,
      curvesRef,
      compareModeRef,
      localCurvesRef,
      photoEpoch,
      setHistoryByPhoto,
      clearRegionTiles,
      persistManualRepair,
      scheduleRender,
      setErrorMsg,
    ],
  );

  const handleRepairAction = useCallback(
    (action: 'undo' | 'redo' | 'clear') => {
      const curParams = paramsRef.current;
      if (!curParams) return;
      const epoch = photoEpoch.current;
      void (async () => {
        try {
          const st = await nativeClient.repair({ action });
          if (epoch !== photoEpoch.current) return;
          setRepairStatus({
            active: st.active,
            count: st.count,
            canUndo: st.canUndo,
            canRedo: st.canRedo,
          });
          clearRegionTiles();
          void persistManualRepair(epoch);
          void scheduleRender(
            curParams,
            curvesRef.current,
            compareModeRef.current,
            localCurvesRef.current,
            true,
          );
        } catch (err) {
          if (epoch === photoEpoch.current) setErrorMsg(String(err));
        }
      })();
    },
    [
      paramsRef,
      curvesRef,
      compareModeRef,
      localCurvesRef,
      photoEpoch,
      clearRegionTiles,
      persistManualRepair,
      scheduleRender,
      setErrorMsg,
    ],
  );

  const handleRemoveClick = useCallback(
    async (nx: number, ny: number) => {
      const curParams = paramsRef.current;
      if (!curParams) return;
      const epoch = photoEpoch.current;
      try {
        const op = {
          kind: 'spotHeal',
          source: [nx, ny],
          radius: Math.max(0.005, turingUi.repairSize / 1400),
        };
        await window.pixelmaster.applyRemove(JSON.stringify(op));
        if (epoch !== photoEpoch.current) return;
        void scheduleRender(curParams, curvesRef.current, compareModeRef.current);
      } catch (err) {
        if (epoch === photoEpoch.current) setErrorMsg(String(err));
      }
    },
    [paramsRef, curvesRef, compareModeRef, photoEpoch, turingUi.repairSize, scheduleRender, setErrorMsg],
  );

  return {
    liquifyStatus,
    setLiquifyStatus,
    liquifyMeshGrid,
    repairStatus,
    setRepairStatus,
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
