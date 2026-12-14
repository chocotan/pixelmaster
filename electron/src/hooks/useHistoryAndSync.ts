import { useCallback, useEffect, useRef } from 'react';
import type {
  AdjustParams,
  CurveBank,
  PhotoMetaState,
  PhotoRecord,
  PointColorSelection,
} from '../types/editor';
import { defaultCurves } from '../schema/controls';
import { checkHistoryCursorReachability, nativeDepthsFromStatus, stepRedo, stepUndo } from '../state/history';
import { defaultParamsForPhoto } from '../state/renderHelpers';
import { activeEditSnapshot, photoEditSnapshot, type PhotoEditSnapshot } from '../features/history/photoEditSnapshot';
import { invalidateSyncTargets } from '../features/history/commitPhotoEdit';
import {
  clearDcpTimer,
  createMutationTracker,
  replayManualHistory,
  restoreNativeEdit,
  rollbackNativeEdit,
} from '../features/history/nativeReplay';
import { syncSelectedPhotos } from '../features/history/syncSelectedPhotos';
import { projectPersistence } from '../services/projectPersistence';
import { nativeClient } from '../services/nativeClient';
import type { useManualTools } from './useManualTools';
import {
  readActivePointColors,
  writeActivePointColors,
} from '../components/PointColorPanel';
import { computeImageDisplayRect, croppedCanvasSize, uncroppedCanvasSize } from '../viewport/viewMath';
import { editorActions, editorStore, selectActivePhoto } from '../store/editorStore';

export interface UseHistoryAndSyncOptions {
  photoEpoch: React.MutableRefObject<number>;
  nativeReadyEpoch: React.MutableRefObject<number>;
  viewportSize?: { width: number; height: number };
  runPhotoEdit: ReturnType<typeof useManualTools>['runPhotoEdit'];
  enqueueWriteBarrier?: ReturnType<typeof useManualTools>['enqueueWriteBarrier'];
  dcpAmountTimer: React.MutableRefObject<number | null>;
  invalidateRecipeCaches: () => void;
  compareMode: 'none' | 'before' | 'split';
  setDcpProfilePath: (path: string | null) => void;
  commitState: (
    nextParams: AdjustParams,
    nextCurves: CurveBank,
    commit: boolean,
    field?: string,
  ) => void;
  scheduleRender: (
    nextParams: AdjustParams,
    nextCurves: CurveBank,
    mode: 'none' | 'before' | 'split',
    nextLocalCurves?: Record<string, CurveBank>,
    settled?: boolean,
  ) => void;
  switchCompare: (mode: 'none' | 'before' | 'split') => void;
  selectPhoto: (idx: number, listOverride?: PhotoRecord[]) => Promise<void>;
  showToast: (msg: string) => void;
}

export function useHistoryAndSync({
  photoEpoch,
  nativeReadyEpoch,
  viewportSize,
  runPhotoEdit,
  enqueueWriteBarrier,
  dcpAmountTimer,
  invalidateRecipeCaches,
  compareMode,
  setDcpProfilePath,
  commitState,
  scheduleRender,
  switchCompare,
  selectPhoto,
  showToast,
}: UseHistoryAndSyncOptions) {
  const applyHistoryTransition = useCallback((move: 'undo' | 'redo' | 'reset' | number) => {
    if (nativeReadyEpoch.current !== photoEpoch.current ||
        (typeof move === 'number' && !Number.isInteger(move))) return;
    clearDcpTimer(dcpAmountTimer);
    void runPhotoEdit(async (isCurrent) => {
      const s = editorStore.getState();
      const photo = selectActivePhoto(s);
      const before = activeEditSnapshot(s);
      if (!photo || !before || s.canvasTool === 'liquify') return;
      if (s.desyncedPhotos[photo.path]) {
        const msg = '当前照片原生状态不一致，请先重新加载该照片后再继续操作。';
        editorActions.setErrorMsg(msg);
        showToast(msg);
        return;
      }
      const history = s.historyByPhoto[photo.path];
      if (!history) return;
      const next = move === 'undo' ? stepUndo(history) : move === 'redo' ? stepRedo(history)
        : typeof move === 'number'
          ? { ...history, cursor: Math.max(0, Math.min(history.steps.length - 1, move)) }
          : history;
      let edit: PhotoEditSnapshot;
      if (move === 'reset') {
        if (!s.defaultParams) return;
        edit = photoEditSnapshot({ params: defaultParamsForPhoto(s.defaultParams, photo.path), curves: defaultCurves() });
      } else {
        if (next.cursor === history.cursor) return;
        const reachability = checkHistoryCursorReachability(
          history,
          next.cursor,
          nativeDepthsFromStatus(s.liquifyStatus, s.repairStatus),
        );
        if (!reachability.reachable) {
          showToast(reachability.reason ?? '该历史步骤当前不可达');
          return;
        }
        edit = structuredClone(photoEditSnapshot(next.steps[next.cursor]));
      }
      const previousCommitted = structuredClone(photoEditSnapshot(photo));
      const previousManual = {
        manualLiquify: photo.manualLiquify ?? null,
        manualRepair: photo.manualRepair ?? null,
      };
      const tracker = createMutationTracker();
      let restored: { profileChanged: boolean; masksChanged: boolean } | undefined;
      let manual: Partial<{ manualLiquify: string | null; manualRepair: string | null }> = {};
      try {
        restored = await restoreNativeEdit(before, edit, history.steps[history.cursor], isCurrent, tracker);
        if (!restored || !isCurrent()) return;
        if (move === 'reset') {
          if (s.liquifyStatus?.active || photo.manualLiquify) {
            const st = await nativeClient.liquify({ action: 'reset' });
            if (!isCurrent()) return;
            tracker.liquifyChanged = true;
            editorActions.setLiquifyStatus(st);
            manual.manualLiquify = null;
          }
          if (s.repairStatus?.active || photo.manualRepair) {
            const st = await nativeClient.repair({ action: 'clear' });
            if (!isCurrent()) return;
            tracker.repairChanged = true;
            editorActions.setRepairStatus(st);
            manual.manualRepair = null;
          }
        } else {
          manual = await replayManualHistory(history, next.cursor, isCurrent, tracker);
          if (!isCurrent()) return;
        }
      } catch (err) {
        if (!isCurrent()) return;
        const hasNativeMutation =
          tracker.profileChanged || tracker.masksChanged || tracker.liquifyChanged || tracker.repairChanged;
        if (hasNativeMutation) {
          try {
            await rollbackNativeEdit(previousCommitted, previousManual, tracker, isCurrent);
            if (!isCurrent()) return;
            invalidateRecipeCaches();
            scheduleRender(
              previousCommitted.params,
              previousCommitted.curves,
              compareMode,
              previousCommitted.localCurves,
              true,
            );
            editorActions.setErrorMsg(`历史切换失败，已恢复到上一个已提交状态: ${String(err)}`);
          } catch (rollbackErr) {
            if (!isCurrent()) return;
            const reason = `历史回放失败且无法恢复原生状态（${String(rollbackErr)}）`;
            editorActions.markPhotoDesynced(photo.path, reason);
            editorActions.setErrorMsg(`${reason}。已暂停该照片的提交与导出，请重新加载该照片。`);
          }
        } else {
          editorActions.setErrorMsg(`历史切换失败: ${String(err)}`);
        }
        return;
      }
      const latest = editorStore.getState();
      if (latest.historyByPhoto[photo.path] !== history) return;
      const { params, curves, localCurves, customMasks, dcpProfilePath } = edit;
      if (restored.profileChanged) setDcpProfilePath(dcpProfilePath);
      else if (restored.masksChanged || Object.keys(manual).length) invalidateRecipeCaches();
      editorStore.setState({ localCurves, customMaskUi: customMasks, overlayFrame: null });
      invalidateSyncTargets([photo.path]);
      if (move === 'reset') {
        if (Object.keys(manual).length > 0 && latest.activeIndex >= 0 && latest.photos[latest.activeIndex]) {
          const nextPhotos = latest.photos.slice();
          nextPhotos[latest.activeIndex] = { ...nextPhotos[latest.activeIndex], ...manual };
          editorStore.setState({ photos: nextPhotos });
        }
        commitState(params, curves, true, '全部重置');
        return;
      }
      const photos = latest.photos.slice();
      photos[latest.activeIndex] = { ...photos[latest.activeIndex], ...edit, ...manual };
      editorStore.setState({
        photos, params, curves, dcpProfilePath,
        historyByPhoto: { ...latest.historyByPhoto, [photo.path]: next },
      });
      editorActions.bumpCommitSeqs([photo.path]);
      projectPersistence.markDirty(latest.activeProjectPath);
      scheduleRender(params, curves, compareMode, localCurves, true);
    });
  }, [nativeReadyEpoch, photoEpoch, dcpAmountTimer, runPhotoEdit, setDcpProfilePath, invalidateRecipeCaches,
    commitState, scheduleRender, compareMode, showToast]);

  const handleUndo = useCallback(() => applyHistoryTransition('undo'), [applyHistoryTransition]);
  const handleRedo = useCallback(() => applyHistoryTransition('redo'), [applyHistoryTransition]);
  const handleResetAll = useCallback(() => applyHistoryTransition('reset'), [applyHistoryTransition]);
  const handleJumpHistory = useCallback((cursor: number) => applyHistoryTransition(cursor), [applyHistoryTransition]);

  const handlePointColorPick = useCallback(
    async (nx: number, ny: number) => {
      const s = editorStore.getState();
      if (!s.params) return;
      const curParams = s.params;
      const epoch = photoEpoch.current;
      try {
        const picked = await window.pixelmaster.pickPointColor(nx, ny, JSON.stringify(curParams));
        if (epoch !== photoEpoch.current || picked.length < 3) return;
        const newPoint: PointColorSelection = {
          hue: picked[0],
          chroma: picked[1],
          lum: picked[2],
          hueShift: 0,
          satShift: 0,
          lumShift: 0,
          variance: 0,
          range: 50,
          hueRange: 50,
          satRange: 50,
          lumRange: 50,
        };
        const nextPoints = [...readActivePointColors(curParams), newPoint].slice(0, 8);
        commitState(
          {
            ...curParams,
            pointCount: nextPoints.length,
            pointColors: writeActivePointColors(nextPoints),
          },
          editorStore.getState().curves,
          true,
          '取样点颜色',
        );
        editorActions.setPointPicking(false);
      } catch (err) {
        if (epoch === photoEpoch.current) editorActions.setErrorMsg(String(err));
      }
    },
    [photoEpoch, commitState],
  );

  const handleSyncSelected = useCallback(() => {
    const s = editorStore.getState();
    if (!s.params || s.photos.length <= 1) return;
    const otherSelected = Array.from(s.selectedPhotoIndices).filter(
      (i) => i !== s.activeIndex && i >= 0 && i < s.photos.length,
    );
    if (otherSelected.length > 0) editorActions.setSyncScope('selected');
    else if (s.syncScope === 'selected') editorActions.setSyncScope('all');
    editorActions.setSyncOpen(true);
  }, []);

  const executeSyncSettings = useCallback(() => {
    void syncSelectedPhotos(enqueueWriteBarrier)
      .then((count) => {
        if (count) showToast(`已将修图配置同步至 ${count} 张照片`);
      })
      .catch((err) => {
        const msg = String(err).replace(/^Error:\s*/i, '');
        editorActions.setErrorMsg(msg);
        showToast(msg);
      });
  }, [enqueueWriteBarrier, showToast]);

  const handleFilmstripSelect = useCallback(
    (
      idx: number,
      modifiers?: { ctrlKey?: boolean; shiftKey?: boolean; visibleOrder?: number[] },
    ) => {
      const activeIndex = editorStore.getState().activeIndex;
      if (modifiers?.ctrlKey) {
        editorActions.setSelectedPhotoIndices((prev) => {
          const next = new Set(prev);
          if (next.has(idx)) next.delete(idx);
          else next.add(idx);
          return next;
        });
        return;
      }
      if (modifiers?.shiftKey && activeIndex >= 0) {
        const order = modifiers.visibleOrder;
        const posA = order ? order.indexOf(activeIndex) : -1;
        const posB = order ? order.indexOf(idx) : -1;
        editorActions.setSelectedPhotoIndices((prev) => {
          const next = new Set(prev);
          if (order && posA >= 0 && posB >= 0) {
            const lo = Math.min(posA, posB);
            const hi = Math.max(posA, posB);
            for (let p = lo; p <= hi; p += 1) next.add(order[p]);
          } else {
            const lo = Math.min(activeIndex, idx);
            const hi = Math.max(activeIndex, idx);
            for (let i = lo; i <= hi; i += 1) next.add(i);
          }
          return next;
        });
        return;
      }
      editorActions.setSelectedPhotoIndices(new Set());
      void selectPhoto(idx);
    },
    [selectPhoto],
  );

  const handleSetPhotoMeta = useCallback(
    (photoPath: string, patch: Partial<PhotoMetaState>) => {
      editorActions.setPhotoMetaMap((prev) => {
        const cur = prev[photoPath] ?? { rating: 0, flag: 'pending' as const };
        return { ...prev, [photoPath]: { ...cur, ...patch } };
      });
      projectPersistence.markDirty(editorStore.getState().activeProjectPath);
    },
    [],
  );

  // Global keyboard shortcuts (Undo / Redo / Sync / Zoom / PointColor Escape / Hold \ Compare)
  const viewportSizeRef = useRef(viewportSize);
  viewportSizeRef.current = viewportSize;
  const keyHoldPrevModeRef = useRef<'none' | 'split' | null>(null);
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target;
      if (target instanceof HTMLElement) {
        if (target.isContentEditable || target instanceof HTMLTextAreaElement || target instanceof HTMLSelectElement) return;
        if (target instanceof HTMLInputElement && !['range', 'checkbox', 'radio', 'button', 'submit', 'reset'].includes(target.type)) {
          return;
        }
      }
      const s = editorStore.getState();
      if (s.view !== 'workspace' || s.workspaceMode !== 'retouch' || s.syncOpen || s.exportOpen) return;
      if (e.key === 'Escape' && s.pointPicking) {
        e.preventDefault();
        editorActions.setPointPicking(false);
        return;
      }
      if ((e.ctrlKey || e.metaKey) && !e.altKey && selectActivePhoto(s)) {
        if (e.key === '=' || e.key === '+') {
          e.preventDefault();
          editorActions.setZoom((z) => Math.min(16, Math.max(0.1, Number((z * 1.25).toFixed(4)))));
          return;
        }
        if (e.key === '-') {
          e.preventDefault();
          editorActions.setZoom((z) => Math.min(16, Math.max(0.1, Number((z / 1.25).toFixed(4)))));
          return;
        }
        if (e.key === '0') {
          e.preventDefault();
          editorActions.setZoom(1);
          editorActions.setPan({ x: 0, y: 0 });
          return;
        }
        if (e.key === '1') {
          e.preventDefault();
          const vp = viewportSizeRef.current;
          let targetZoom = 1;
          if (vp && vp.width > 0 && vp.height > 0 && s.activeMeta && s.params) {
            const extent = (s.tab === 'crop' ? uncroppedCanvasSize : croppedCanvasSize)(s.activeMeta, s.params.crop);
            const rect = computeImageDisplayRect(extent, vp, 1, { x: 0, y: 0 });
            if (rect.baseScale > 1e-4) {
              targetZoom = Math.min(16, Math.max(0.1, 1 / rect.baseScale));
            }
          }
          editorActions.setZoom(targetZoom);
          editorActions.setPan({ x: 0, y: 0 });
          return;
        }
      }
      // While the Manual Liquify session is active, yield Ctrl+Z / Ctrl+Y / \ to Liquify's own handler
      if (s.canvasTool === 'liquify') return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) handleRedo();
        else handleUndo();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
        e.preventDefault();
        handleRedo();
      } else if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === 's') {
        e.preventDefault();
        handleSyncSelected();
      } else if (e.key === '\\' && !e.repeat && selectActivePhoto(s) && s.params) {
        if (keyHoldPrevModeRef.current === null) {
          keyHoldPrevModeRef.current = compareMode === 'before' ? 'none' : compareMode;
        }
        if (compareMode !== 'before') switchCompare('before');
      }
    };
    const releaseKeyHold = () => {
      if (keyHoldPrevModeRef.current === null) return;
      const restoreMode = keyHoldPrevModeRef.current;
      keyHoldPrevModeRef.current = null;
      switchCompare(restoreMode);
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === '\\') releaseKeyHold();
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', releaseKeyHold);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', releaseKeyHold);
    };
  }, [handleUndo, handleRedo, handleSyncSelected, compareMode, switchCompare]);

  return {
    handleUndo,
    handleRedo,
    handleJumpHistory,
    handlePointColorPick,
    handleSyncSelected,
    executeSyncSettings,
    handleFilmstripSelect,
    handleSetPhotoMeta,
    handleResetAll,
  };
}
