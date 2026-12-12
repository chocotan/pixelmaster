import { useCallback, useRef, useState } from 'react';
import type { AdjustParams, CanvasToolMode, CurveBank, PhotoRecord } from '../types/editor';
import type { LiveGpuWarpGrid } from '../components/canvas/webglRenderer';
import { geometryChanged } from '../state/liveGpuPreview';
import { createInitialHistory, pushHistoryStep } from '../state/history';
import { updateActivePhotoWithSync } from '../state/photoSyncMutation';
import {
  nativeClient,
  type LiquifyCommand,
  type LiquifyDabPayload,
  type RepairStrokePayload,
} from '../services/nativeClient';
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
  getOverlayVersion: () => import('../../electron-src/renderProtocol').RenderVersion;
  invalidateRecipeCaches: (bumpGeometry?: boolean) => void;
  stepRepairHistoryRef?: React.MutableRefObject<((dir: 'undo' | 'redo') => void) | null>;
  scheduleRender: (
    nextParams: AdjustParams,
    nextCurves: CurveBank,
    mode: 'none' | 'before' | 'split',
    nextLocalCurves?: Record<string, CurveBank>,
    settled?: boolean,
    onSettled?: () => void,
  ) => void;
}

function computeWarpDeltaGrid(
  live: LiveGpuWarpGrid | null,
  settled: LiveGpuWarpGrid | null,
  version: number,
): LiveGpuWarpGrid | null {
  if (!live || live.width <= 0 || live.height <= 0 || live.data.length !== live.width * live.height * 2) {
    return null;
  }
  const delta = new Float32Array(live.data.length);
  let maxAbs = 0;
  if (settled && settled.width === live.width && settled.height === live.height && settled.data.length === live.data.length) {
    for (let i = 0; i < delta.length; i++) {
      const d = live.data[i] - settled.data[i];
      delta[i] = d;
      const ad = Math.abs(d);
      if (ad > maxAbs) maxAbs = ad;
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
  return { width: live.width, height: live.height, data: delta, version };
}

export function useManualTools({
  photoEpoch,
  compareModeRef,
  getOverlayVersion,
  invalidateRecipeCaches,
  stepRepairHistoryRef,
  scheduleRender,
}: UseManualToolsOptions) {
  const liquifyStatus = useEditorStore((s) => s.liquifyStatus);
  const liquifyMeshGrid = useEditorStore((s) => s.liquifyMeshGrid);
  const repairStatus = useEditorStore((s) => s.repairStatus);
  const [pendingRepairStroke, setPendingRepairStroke] = useState<RepairStrokePayload | null>(null);
  const [liquifyDeltaGrid, setLiquifyDeltaGrid] = useState<LiveGpuWarpGrid | null>(null);
  const pendingRepairSeqRef = useRef(0);

  const pendingStrokeDabsRef = useRef<LiquifyDabPayload[]>([]);
  const liquifyRafRef = useRef<number | null>(null);
  const liquifySyncChainRef = useRef<Promise<void>>(Promise.resolve());
  const manualFailureRef = useRef<unknown>(null);
  const sourceChangingRef = useRef(false);
  const flushPromiseRef = useRef<Promise<void> | null>(null);
  const liquifySessionSeqRef = useRef(0);
  const liquifyCompareHeldRef = useRef(false);
  const liquifyAcceptingRef = useRef(false);
  const liquifySessionDirtyRef = useRef(false);
  const liquifySessionStartRevRef = useRef<number>(0);
  const liquifySettledGridRef = useRef<LiveGpuWarpGrid | null>(null);
  const liquifyPendingSettleGridRef = useRef<LiveGpuWarpGrid | null>(null);
  const liquifyDeltaVersionRef = useRef(0);

  const confirmLiquifyFrameSettled = useCallback(() => {
    if (liquifyPendingSettleGridRef.current !== null) {
      liquifySettledGridRef.current = liquifyPendingSettleGridRef.current;
      liquifyPendingSettleGridRef.current = null;
      setLiquifyDeltaGrid(null);
    }
  }, []);

  const refreshLiquifyView = useCallback(
    async (epoch: number, sessionSeq: number, settleRender = false) => {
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
      const [overlay, grid] = await Promise.all([
        s.editorUi.liquifyShowMask
          ? nativeClient.liquifyFreezeOverlay(params, version, photo.path)
          : Promise.resolve(null),
        nativeClient.liquifyWarpGrid(512),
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
      editorActions.setOverlayFrame(latest.editorUi.liquifyShowMask ? overlay : null);
      editorActions.setLiquifyMeshGrid(grid);
      const deltaVer = ++liquifyDeltaVersionRef.current;
      const deltaGrid = computeWarpDeltaGrid(grid, liquifySettledGridRef.current, deltaVer);
      setLiquifyDeltaGrid(deltaGrid);
      if (settleRender) {
        liquifyPendingSettleGridRef.current = grid;
        invalidateRecipeCaches(false);
        scheduleRender(
          latest.params,
          latest.curves,
          compareModeRef.current,
          latest.localCurves,
          true,
        );
      }
    },
    [photoEpoch, getOverlayVersion, invalidateRecipeCaches, scheduleRender, compareModeRef],
  );

  const resetManualToolsState = useCallback(() => {
    liquifySessionSeqRef.current += 1;
    pendingRepairSeqRef.current += 1;
    setPendingRepairStroke(null);
    setLiquifyDeltaGrid(null);
    liquifySettledGridRef.current = null;
    liquifyPendingSettleGridRef.current = null;
    liquifySessionDirtyRef.current = false;
    pendingStrokeDabsRef.current = [];
    liquifyCompareHeldRef.current = false;
    liquifyAcceptingRef.current = false;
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
    });
    editorActions.setRepairStatus({ active: false, count: 0, canUndo: false, canRedo: false });
  }, []);

  const enqueueManualSync = useCallback(<T,>(fn: () => Promise<T>): Promise<T | undefined> => {
    const epoch = photoEpoch.current;
    const work = liquifySyncChainRef.current.then(() => epoch === photoEpoch.current ? fn() : undefined);
    liquifySyncChainRef.current = work.then(() => {}, (err) => {
      if (epoch === photoEpoch.current) {
        manualFailureRef.current = err;
        editorActions.setErrorMsg(String(err));
      }
    });
    return work;
  }, [photoEpoch]);

  const enqueueLiquifySync = useCallback((fn: () => Promise<void>) => {
    void enqueueManualSync(fn).catch(() => {});
  }, [enqueueManualSync]);

  const persistManualToolState = useCallback(
    async (epoch: number, kind: 'liquify' | 'repair', sync = true) => {
      const sourcePath = selectActivePhoto(editorStore.getState())?.path;
      if (epoch !== photoEpoch.current || !sourcePath) return;
      const st = kind === 'liquify'
        ? await nativeClient.liquify({ action: 'exportState' })
        : await nativeClient.repair({ action: 'exportState' });
      if (epoch !== photoEpoch.current) return;
      const saved = st.state ?? null;
      const s = editorStore.getState();
      const patch: Partial<PhotoRecord> = kind === 'liquify' ? { manualLiquify: saved } : { manualRepair: saved };
      editorActions.setPhotos((prev) => {
        const sourceIndex = prev.findIndex(photo => photo.path === sourcePath);
        if (sourceIndex < 0) throw new Error('Manual tool source disappeared before saving');
        return updateActivePhotoWithSync(prev, sourceIndex, patch, {
          autoSync: sync && s.autoSync, syncScope: s.syncScope, syncGroups: s.syncGroups,
          selectedIndices: s.selectedPhotoIndices,
        }, { requiredGroup: 'manual', applyToTarget: (_src, dst) => ({ ...dst, ...patch }) });
      });
    },
    [photoEpoch],
  );

  const runAiRemoveCmd = useCallback(
    async (cmd: Record<string, unknown>): Promise<Record<string, unknown> | null> => {
      const s = editorStore.getState();
      if (!s.params || !selectActivePhoto(s) || sourceChangingRef.current) return null;
      const curParams = s.params;
      const activePhoto = selectActivePhoto(s);
      const epoch = photoEpoch.current;
      return (await enqueueManualSync(async () => {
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
              const cur =
                prev[activePhoto.path] ??
                createInitialHistory(curParams, latest.curves, latest.customMaskUi, latest.localCurves);
              return {
                ...prev,
                [activePhoto.path]: pushHistoryStep(
                  cur,
                  {
                    label,
                    kind: 'repair',
                    params: curParams,
                    curves: latest.curves,
                    customMasks: structuredClone(latest.customMaskUi),
                    localCurves: structuredClone(latest.localCurves),
                  },
                  false,
                ),
              };
            });
          }
          await persistManualToolState(epoch, 'repair');
          invalidateRecipeCaches(false);
          void scheduleRender(
            curParams,
            latest.curves,
            compareModeRef.current,
            latest.localCurves,
            true,
          );
        }
        return parsed;
      }).catch(() => null)) ?? null;
    },
    [photoEpoch, compareModeRef, enqueueManualSync, invalidateRecipeCaches, persistManualToolState, scheduleRender],
  );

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
      enqueueLiquifySync(async () => {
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
        await refreshLiquifyView(epoch, sessionSeq, settleAfter);
      });
      return true;
    },
    [photoEpoch, enqueueLiquifySync, refreshLiquifyView],
  );

  const pushUnifiedLiquifyHistory = useCallback(() => {
    const s = editorStore.getState();
    const activePhoto = selectActivePhoto(s);
    if (!s.params || !activePhoto) return;
    const { params, curves, customMaskUi, localCurves } = s;
    editorActions.setHistoryByPhoto((prev) => {
      const cur =
        prev[activePhoto.path] ??
        createInitialHistory(params, curves, customMaskUi, localCurves);
      return {
        ...prev,
        [activePhoto.path]: pushHistoryStep(
          cur,
          {
            label: '手动液化',
            kind: 'liquify',
            params,
            curves,
            customMasks: structuredClone(customMaskUi),
            localCurves: structuredClone(localCurves),
          },
          false,
        ),
      };
    });
  }, []);

  const handleCanvasToolChange = useCallback(
    (nextTool: CanvasToolMode) => {
      if (sourceChangingRef.current || (nextTool !== 'none' && !selectActivePhoto(editorStore.getState()))) return;
      const prevTool = editorStore.getState().canvasTool;
      editorActions.setCanvasTool(nextTool);
      const epoch = photoEpoch.current;
      if (nextTool === 'liquify' && prevTool !== 'liquify') {
        const sessionSeq = ++liquifySessionSeqRef.current;
        liquifyCompareHeldRef.current = false;
        liquifyAcceptingRef.current = true;
        liquifySessionDirtyRef.current = false;
        setLiquifyDeltaGrid(null);
        const crop = editorStore.getState().params?.crop;
        enqueueLiquifySync(async () => {
          const st = await nativeClient.liquify({ action: 'beginSession', crop });
          if (epoch !== photoEpoch.current || sessionSeq !== liquifySessionSeqRef.current || !liquifyAcceptingRef.current) return;
          liquifySessionStartRevRef.current = st.revision;
          liquifySettledGridRef.current = st.active ? await nativeClient.liquifyWarpGrid(512) : null;
          if (epoch !== photoEpoch.current || sessionSeq !== liquifySessionSeqRef.current || !liquifyAcceptingRef.current) return;
          editorActions.setLiquifyStatus(st);
          await refreshLiquifyView(epoch, sessionSeq, false);
        });
      } else if ((prevTool === 'liquify' || liquifyAcceptingRef.current) && nextTool !== 'liquify') {
        const shouldCommit = liquifyAcceptingRef.current;
        const sessionSeq = liquifySessionSeqRef.current;
        const hadSessionDirty = liquifySessionDirtyRef.current;
        liquifyAcceptingRef.current = false;
        liquifyCompareHeldRef.current = false;
        flushLiquifyDabs(false);
        liquifySettledGridRef.current = null;
        setLiquifyDeltaGrid(null);
        editorActions.setLiquifyMeshGrid(null);
        editorActions.setOverlayFrame(null);
        if (shouldCommit) enqueueLiquifySync(async () => {
          const st = await nativeClient.liquify({ action: 'commitSession' });
          if (epoch !== photoEpoch.current) return;
          if (hadSessionDirty || st.revision !== liquifySessionStartRevRef.current) {
            pushUnifiedLiquifyHistory();
          }
          liquifySessionDirtyRef.current = false;
          await persistManualToolState(epoch, 'liquify');
          if (epoch !== photoEpoch.current || sessionSeq !== liquifySessionSeqRef.current) return;
          editorActions.setLiquifyStatus(st);
          invalidateRecipeCaches(false);
          const latest = editorStore.getState();
          if (latest.params) scheduleRender(latest.params, latest.curves, compareModeRef.current, latest.localCurves, true);
        });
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
    [photoEpoch, compareModeRef, invalidateRecipeCaches, refreshLiquifyView, enqueueLiquifySync,
      flushLiquifyDabs, persistManualToolState, pushUnifiedLiquifyHistory, scheduleRender],
  );

  const handleLiquifyStrokeBegin = useCallback(() => {
    if (!liquifyAcceptingRef.current) return;
    const epoch = photoEpoch.current;
    const sessionSeq = liquifySessionSeqRef.current;
    const crop = editorStore.getState().params?.crop;
    flushLiquifyDabs(false);
    enqueueLiquifySync(async () => {
      const st = await nativeClient.liquify({ action: 'beginStroke', crop });
      if (epoch !== photoEpoch.current || sessionSeq !== liquifySessionSeqRef.current || !liquifyAcceptingRef.current) return;
      editorActions.setLiquifyStatus(st);
    });
  }, [photoEpoch, enqueueLiquifySync, flushLiquifyDabs]);

  const handleLiquifyDabs = useCallback(
    (dabs: LiquifyDabPayload[], interactive: boolean) => {
      if (!editorStore.getState().params || !liquifyAcceptingRef.current) return;
      const epoch = photoEpoch.current;
      const sessionSeq = liquifySessionSeqRef.current;
      pendingStrokeDabsRef.current.push(...dabs);
      if (interactive) {
        if (liquifyRafRef.current === null) {
          liquifyRafRef.current = window.requestAnimationFrame(() => flushLiquifyDabs(false));
        }
      } else {
        const flushed = flushLiquifyDabs(true);
        enqueueLiquifySync(async () => {
          if (!flushed) {
            await refreshLiquifyView(epoch, sessionSeq, true);
          }
          await persistManualToolState(epoch, 'liquify');
        });
      }
    },
    [photoEpoch, enqueueLiquifySync, flushLiquifyDabs, refreshLiquifyView, persistManualToolState],
  );

  const handleLiquifyAction = useCallback(
    (action: LiquifyAction, arg?: boolean | number) => {
      const s = editorStore.getState();
      if (!s.params || !liquifyAcceptingRef.current) return;
      const epoch = photoEpoch.current;
      const sessionSeq = liquifySessionSeqRef.current;
      const closing = action === 'cancel' || action === 'commit';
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
        action === 'compareStart' || action === 'compareEnd'
          ? { action: 'setCompare', held: action === 'compareStart' }
          : action === 'cancel'
            ? { action: 'cancelSession' }
            : action === 'commit'
              ? { action: 'commitSession' }
              : action === 'pinEdges'
                ? { action: 'setPinEdges', pinEdges: Boolean(arg) }
                : action === 'scaleWarp'
                  ? { action: 'scaleWarp', factor: typeof arg === 'number' ? arg : 0.5 }
                  : action === 'freezeFace' || action === 'freezeOrgans' || action === 'freezePerson' || action === 'freezeBackground'
                    ? { action, params: s.params, sourcePath: photo.path }
                    : { action };
      if (closing) {
        liquifyAcceptingRef.current = false;
        liquifyCompareHeldRef.current = false;
        liquifySettledGridRef.current = null;
        setLiquifyDeltaGrid(null);
        editorActions.setLiquifyMeshGrid(null);
        editorActions.setOverlayFrame(null);
      }
      const hadDirty = liquifySessionDirtyRef.current;
      enqueueLiquifySync(async () => {
        const st = await nativeClient.liquify(cmd);
        if (epoch !== photoEpoch.current) return;
        if (action === 'commit' && (hadDirty || st.revision !== liquifySessionStartRevRef.current)) {
          pushUnifiedLiquifyHistory();
        }
        if (closing) {
          liquifySessionDirtyRef.current = false;
        } else if (!comparing && action !== 'undo' && action !== 'redo' && action !== 'reset') {
          // Freeze actions mark state dirty on non-geometry actions cleanly
        }
        if (!comparing) await persistManualToolState(epoch, 'liquify');
        if (epoch !== photoEpoch.current || sessionSeq !== liquifySessionSeqRef.current) return;
        if (st.warning) editorActions.setErrorMsg(st.warning);
        editorActions.setLiquifyStatus(action === 'compareStart'
          ? { ...st, active: editorStore.getState().liquifyStatus.active }
          : st);
        if (closing) {
          invalidateRecipeCaches(false);
          const latest = editorStore.getState();
          if (latest.params) scheduleRender(latest.params, latest.curves, compareModeRef.current, latest.localCurves, true);
        } else {
          if (action === 'undo' || action === 'redo' || action === 'reset' || action === 'scaleWarp') {
            liquifySessionDirtyRef.current = true;
          }
          await refreshLiquifyView(epoch, sessionSeq, !comparing);
        }
      });
    },
    [photoEpoch, compareModeRef, enqueueLiquifySync, flushLiquifyDabs, refreshLiquifyView,
      invalidateRecipeCaches, persistManualToolState, pushUnifiedLiquifyHistory, scheduleRender],
  );

  const flushManualTools = useCallback((): Promise<void> => {
    if (flushPromiseRef.current) return flushPromiseRef.current;
    // Close once before blocking new input; explicit cancel/commit has already closed acceptance.
    handleCanvasToolChange('none');
    sourceChangingRef.current = true;
    const epoch = photoEpoch.current;
    const work = liquifySyncChainRef.current.then(async () => {
      if (manualFailureRef.current !== null) {
        const error = manualFailureRef.current;
        manualFailureRef.current = null;
        throw error;
      }
      await persistManualToolState(epoch, 'liquify', false);
      await persistManualToolState(epoch, 'repair', false);
    });
    flushPromiseRef.current = work.catch((err) => {
      sourceChangingRef.current = false;
      flushPromiseRef.current = null;
      editorActions.setErrorMsg(String(err));
      throw err;
    });
    return flushPromiseRef.current;
  }, [handleCanvasToolChange, photoEpoch, persistManualToolState]);

  const resumeManualTools = useCallback(() => {
    sourceChangingRef.current = false;
    flushPromiseRef.current = null;
    manualFailureRef.current = null;
  }, []);

  const handleRepairStroke = useCallback(
    (stroke: RepairStrokePayload) => {
      const s = editorStore.getState();
      if (!s.params || !selectActivePhoto(s) || sourceChangingRef.current) return false;
      const curParams = s.params;
      const activePhoto = selectActivePhoto(s);
      const epoch = photoEpoch.current;
      const reqId = ++pendingRepairSeqRef.current;
      setPendingRepairStroke(stroke);
      void enqueueManualSync(async () => {
        try {
          const st = await nativeClient.repair({ action: 'addStroke', stroke, crop: curParams.crop });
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
              const cur =
                prev[activePhoto.path] ??
                createInitialHistory(curParams, latest.curves, latest.customMaskUi, latest.localCurves);
              return {
                ...prev,
                [activePhoto.path]: pushHistoryStep(
                  cur,
                  {
                    label,
                    kind: 'repair',
                    params: curParams,
                    curves: latest.curves,
                    customMasks: structuredClone(latest.customMaskUi),
                    localCurves: structuredClone(latest.localCurves),
                  },
                  false,
                ),
              };
            });
          }
          await persistManualToolState(epoch, 'repair');
          if (compareModeRef.current === 'before') {
            if (pendingRepairSeqRef.current === reqId) setPendingRepairStroke(null);
            return;
          }
          invalidateRecipeCaches(false);
          void scheduleRender(
            curParams,
            latest.curves,
            compareModeRef.current,
            latest.localCurves,
            true,
            () => {
              if (pendingRepairSeqRef.current === reqId) setPendingRepairStroke(null);
            },
          );
        } catch (err) {
          if (pendingRepairSeqRef.current === reqId) setPendingRepairStroke(null);
          if (epoch === photoEpoch.current) editorActions.setErrorMsg(String(err));
          throw err;
        }
      }).catch(() => {});
      return true;
    },
    [photoEpoch, compareModeRef, enqueueManualSync, invalidateRecipeCaches, persistManualToolState, scheduleRender],
  );

  const handleRepairAction = useCallback(
    (action: 'undo' | 'redo' | 'clear') => {
      const s = editorStore.getState();
      const activePhoto = selectActivePhoto(s);
      if (!s.params || !activePhoto || sourceChangingRef.current) return;
      if (action === 'undo' || action === 'redo') {
        const hist = s.historyByPhoto[activePhoto.path];
        const targetSnap =
          action === 'undo'
            ? hist && hist.cursor > 0
              ? hist.steps[hist.cursor]
              : undefined
            : hist && hist.cursor + 1 < hist.steps.length
              ? hist.steps[hist.cursor + 1]
              : undefined;
        if (targetSnap?.kind === 'repair' && stepRepairHistoryRef?.current) {
          pendingRepairSeqRef.current += 1;
          setPendingRepairStroke(null);
          invalidateRecipeCaches(false);
          stepRepairHistoryRef.current(action);
          return;
        }
      }
      const curParams = s.params;
      const epoch = photoEpoch.current;
      pendingRepairSeqRef.current += 1;
      setPendingRepairStroke(null);
      void enqueueManualSync(async () => {
        try {
          const st = await nativeClient.repair({ action });
          if (epoch !== photoEpoch.current) return;
          editorActions.setRepairStatus({
            active: st.active,
            count: st.count,
            canUndo: st.canUndo,
            canRedo: st.canRedo,
          });
          await persistManualToolState(epoch, 'repair');
          invalidateRecipeCaches(false);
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
          throw err;
        }
      }).catch(() => {});
    },
    [photoEpoch, compareModeRef, enqueueManualSync, invalidateRecipeCaches, persistManualToolState, scheduleRender, stepRepairHistoryRef],
  );

  const handleRemoveClick = useCallback(
    async (nx: number, ny: number) => {
      const s = editorStore.getState();
      if (!s.params || !selectActivePhoto(s) || sourceChangingRef.current) return;
      const epoch = photoEpoch.current;
      await enqueueManualSync(async () => {
        const op = {
          kind: 'spotHeal',
          source: [nx, ny],
          radius: Math.max(0.005, s.editorUi.repairSize / 1400),
        };
        await window.pixelmaster.applyRemove(JSON.stringify(op));
        if (epoch !== photoEpoch.current) return;
        await persistManualToolState(epoch, 'repair');
        invalidateRecipeCaches(false);
        const latest = editorStore.getState();
        void scheduleRender(s.params!, latest.curves, compareModeRef.current);
      }).catch(() => {});
    },
    [photoEpoch, compareModeRef, enqueueManualSync, invalidateRecipeCaches, persistManualToolState, scheduleRender],
  );

  return {
    liquifyStatus,
    setLiquifyStatus: editorActions.setLiquifyStatus,
    liquifyMeshGrid,
    liquifyDeltaGrid,
    confirmLiquifyFrameSettled,
    repairStatus,
    setRepairStatus: editorActions.setRepairStatus,
    pendingRepairStroke,
    resetManualToolsState,
    flushManualTools,
    resumeManualTools,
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
