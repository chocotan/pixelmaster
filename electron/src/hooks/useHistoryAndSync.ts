import { useCallback, useEffect, useRef } from 'react';
import type {
  AdjustParams,
  CurveBank,
  PhotoMetaState,
  PhotoRecord,
  PointColorSelection,
} from '../types/editor';
import { defaultCurves } from '../schema/controls';
import {
  createDefaultCustomMaskUiState,
  serializeCustomMaskDocumentForCrop,
  type CustomMaskDocument,
  type CustomMaskUiState,
} from '../state/customMasks';
import {
  countNativeStepsCrossed,
  createInitialHistory,
  pushHistoryStep,
  stepRedo,
  stepUndo,
  type EditorHistoryState,
} from '../state/history';
import { defaultParamsForPhoto, hasAuxiliaryPhotoState } from '../state/renderHelpers';
import {
  readActivePointColors,
  writeActivePointColors,
} from '../components/PointColorPanel';
import { applySyncSettings, resolveSyncTargetIndices } from '../utils/syncSettings';
import type { LiquifyStatus, RepairStatus } from './useManualTools';
import { nativeClient } from '../services/nativeClient';
import { editorActions, editorStore, selectActivePhoto } from '../store/editorStore';

export interface UseHistoryAndSyncOptions {
  photoEpoch: React.MutableRefObject<number>;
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
  compareMode,
  setDcpProfilePath,
  commitState,
  scheduleRender,
  switchCompare,
  selectPhoto,
  showToast,
}: UseHistoryAndSyncOptions) {
  const syncNativeManualDeltas = useCallback(
    async (
      repairDelta: number,
      liquifyDelta: number,
      snapParams: AdjustParams,
      snapCurves: CurveBank,
      snapLocalCurves?: Record<string, CurveBank>,
      customDocToApply?: CustomMaskDocument | null,
    ) => {
      const targetLocal = snapLocalCurves ?? editorStore.getState().localCurves;
      if (repairDelta === 0 && liquifyDelta === 0 && !customDocToApply) {
        void scheduleRender(snapParams, snapCurves, compareMode, targetLocal, true);
        return;
      }
      const epoch = photoEpoch.current;
      try {
        if (customDocToApply) {
          const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(
            customDocToApply,
            snapParams.crop,
          );
          await window.pixelmaster.applyCustomMasks(docJson, cropJson);
          if (epoch !== photoEpoch.current) return;
        }
        if (repairDelta !== 0) {
          const action = repairDelta > 0 ? 'redo' : 'undo';
          let lastSt: RepairStatus | null = null;
          for (let i = 0; i < Math.abs(repairDelta); i++) {
            const st = await nativeClient.repair({ action });
            if (epoch !== photoEpoch.current) return;
            lastSt = { active: st.active, count: st.count, canUndo: st.canUndo, canRedo: st.canRedo };
          }
          if (lastSt) editorActions.setRepairStatus(lastSt);
        }
        if (liquifyDelta !== 0) {
          const action = liquifyDelta > 0 ? 'redo' : 'undo';
          let lastSt: LiquifyStatus | null = null;
          for (let i = 0; i < Math.abs(liquifyDelta); i++) {
            const st = await nativeClient.liquify({ action });
            if (epoch !== photoEpoch.current) return;
            lastSt = {
              active: st.active,
              hasFreeze: st.hasFreeze,
              canUndo: st.canUndo,
              canRedo: st.canRedo,
            };
          }
          if (lastSt) editorActions.setLiquifyStatus(lastSt);
        }
        const currentPhoto = selectActivePhoto(editorStore.getState());
        if (currentPhoto) {
          editorActions.bumpTargetEpochs([currentPhoto.path]);
          void window.pixelmaster?.syncPrebakeInvalidate?.([currentPhoto.path]).catch(() => {});
        }
        void scheduleRender(snapParams, snapCurves, compareMode, targetLocal, true);
      } catch (err) {
        if (epoch === photoEpoch.current) editorActions.setErrorMsg(String(err));
      }
    },
    [compareMode, scheduleRender, photoEpoch],
  );

  const applyHistoryTransition = useCallback(
    (next: EditorHistoryState) => {
      const s = editorStore.getState();
      const activePhoto = selectActivePhoto(s);
      const activeHistory = activePhoto ? s.historyByPhoto[activePhoto.path] : undefined;
      if (!activePhoto || !activeHistory || next === activeHistory) return;
      const repairDelta = countNativeStepsCrossed(
        activeHistory.steps,
        activeHistory.cursor,
        next.cursor,
        'repair',
      );
      const liquifyDelta = countNativeStepsCrossed(
        activeHistory.steps,
        activeHistory.cursor,
        next.cursor,
        'liquify',
      );
      const snap = next.steps[next.cursor];
      const nextLocal = snap.localCurves ?? s.localCurves;
      const nextCustomMasks = snap.customMasks ?? s.customMaskUi;
      const customDocChanged =
        JSON.stringify(nextCustomMasks.document) !== JSON.stringify(s.customMaskUi.document) ||
        JSON.stringify(snap.params.crop) !== JSON.stringify(s.params?.crop ?? null);
      editorActions.setHistoryByPhoto((prev) => ({ ...prev, [activePhoto.path]: next }));
      editorActions.setParams(snap.params);
      editorActions.setCurves(snap.curves);
      if (snap.localCurves) editorActions.setLocalCurves(snap.localCurves);
      if (snap.customMasks) editorActions.setCustomMaskUi(snap.customMasks);
      editorActions.setPhotos((prev) =>
        prev.map((p, i) =>
          i === s.activeIndex
            ? {
                ...p,
                params: snap.params,
                curves: snap.curves,
                ...(snap.localCurves ? { localCurves: snap.localCurves } : {}),
                ...(snap.customMasks ? { customMasks: snap.customMasks } : {}),
              }
            : p,
        ),
      );
      void syncNativeManualDeltas(
        repairDelta,
        liquifyDelta,
        snap.params,
        snap.curves,
        nextLocal,
        customDocChanged ? nextCustomMasks.document : null,
      );
    },
    [syncNativeManualDeltas],
  );

  const handleUndo = useCallback(() => {
    const s = editorStore.getState();
    const activePhoto = selectActivePhoto(s);
    const activeHistory = activePhoto ? s.historyByPhoto[activePhoto.path] : undefined;
    if (activeHistory) applyHistoryTransition(stepUndo(activeHistory));
  }, [applyHistoryTransition]);

  const handleRedo = useCallback(() => {
    const s = editorStore.getState();
    const activePhoto = selectActivePhoto(s);
    const activeHistory = activePhoto ? s.historyByPhoto[activePhoto.path] : undefined;
    if (activeHistory) applyHistoryTransition(stepRedo(activeHistory));
  }, [applyHistoryTransition]);

  const handleJumpHistory = useCallback(
    (targetCursor: number) => {
      const s = editorStore.getState();
      const activePhoto = selectActivePhoto(s);
      const activeHistory = activePhoto ? s.historyByPhoto[activePhoto.path] : undefined;
      if (!activeHistory) return;
      const clamped = Math.max(0, Math.min(activeHistory.steps.length - 1, targetCursor));
      if (clamped === activeHistory.cursor) return;
      applyHistoryTransition({ ...activeHistory, cursor: clamped });
    },
    [applyHistoryTransition],
  );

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
          lum: picked[0],
          chroma: picked[1],
          hue: picked[2],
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
    const s = editorStore.getState();
    if (!s.params || s.activeIndex < 0 || s.photos.length <= 1) return;
    const sourceRecord: PhotoRecord = {
      ...(s.photos[s.activeIndex] ?? { path: '', params: s.params, curves: s.curves }),
      params: s.params,
      curves: s.curves,
      localCurves: s.localCurves,
      dcpProfilePath: s.dcpProfilePath,
      customMasks: s.customMaskUi,
    };
    const targets = resolveSyncTargetIndices(
      s.photos.length,
      s.activeIndex,
      s.syncScope,
      s.selectedPhotoIndices,
    );
    if (targets.length === 0) {
      editorActions.setSyncOpen(false);
      return;
    }
    const targetSet = new Set(targets);
    editorActions.setPhotos((prev) =>
      prev.map((item, idx) =>
        idx === s.activeIndex
          ? sourceRecord
          : targetSet.has(idx)
            ? applySyncSettings(sourceRecord, item, s.syncGroups)
            : item,
      ),
    );
    editorActions.setHistoryByPhoto((prev) => {
      const next = { ...prev };
      for (const idx of targets) {
        const targetPhoto = s.photos[idx];
        if (!targetPhoto) continue;
        const synced = applySyncSettings(sourceRecord, targetPhoto, s.syncGroups);
        const syncedCustomMasks = synced.customMasks as CustomMaskUiState | undefined;
        const cur =
          next[targetPhoto.path] ??
          createInitialHistory(synced.params, synced.curves, syncedCustomMasks, synced.localCurves);
        next[targetPhoto.path] = pushHistoryStep(
          cur,
          {
            label: '同步配置',
            field: 'syncSettings',
            params: synced.params,
            curves: synced.curves,
            customMasks: syncedCustomMasks,
            localCurves: synced.localCurves,
          },
          true,
        );
      }
      return next;
    });
    editorActions.setSyncOpen(false);
    const syncedPaths = targets
      .map((idx) => s.photos[idx]?.path)
      .filter((p): p is string => Boolean(p));
    const nextEpochs = editorActions.bumpTargetEpochs(syncedPaths);
    void window.pixelmaster?.syncPrebakeInvalidate?.(syncedPaths).catch(() => {});
    const prebakeTargets = targets
      .map((idx) => s.photos[idx])
      .filter((p): p is PhotoRecord => Boolean(p))
      .map((targetPhoto) => {
        const synced = applySyncSettings(sourceRecord, targetPhoto, s.syncGroups);
        return {
          photoPath: synced.path,
          targetEpoch: nextEpochs[synced.path] ?? 1,
          paramsJson: JSON.stringify(synced.params),
          curvesJson: JSON.stringify(synced.curves),
          localCurvesJson: JSON.stringify(synced.localCurves ?? {}),
          dcpProfilePath: synced.dcpProfilePath ?? null,
          hasAuxiliaryState: hasAuxiliaryPhotoState(synced),
        };
      });
    const hasCustomMasks = s.customMaskUi.active.some(Boolean);
    const hasManualTools = Boolean(
      s.liquifyStatus.active || s.repairStatus.active || (s.liquifyStatus.hasFreeze ?? false),
    );
    void window.pixelmaster
      ?.syncPrebakeEnqueue?.({
        projectEpoch: s.projectEpoch,
        sourceParamsJson: JSON.stringify(sourceRecord.params),
        sourceCurvesJson: JSON.stringify(sourceRecord.curves),
        sourceLocalCurvesJson: JSON.stringify(sourceRecord.localCurves ?? {}),
        sourceDcpProfilePath: sourceRecord.dcpProfilePath ?? null,
        hasCustomMasks,
        hasManualTools,
        targets: prebakeTargets,
      })
      .catch(() => {});
    showToast(`已将修图配置同步至 ${targets.length} 张照片`);
  }, [showToast]);

  const handleFilmstripSelect = useCallback(
    (idx: number, modifiers?: { ctrlKey?: boolean; shiftKey?: boolean }) => {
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
        const lo = Math.min(activeIndex, idx);
        const hi = Math.max(activeIndex, idx);
        editorActions.setSelectedPhotoIndices((prev) => {
          const next = new Set(prev);
          for (let i = lo; i <= hi; i += 1) next.add(i);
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
    },
    [],
  );

  const handleResetAll = useCallback(() => {
    const s = editorStore.getState();
    if (!s.defaultParams) return;
    const activePhoto = selectActivePhoto(s);
    const hadCustomMasks = s.customMaskUi.active.some(Boolean);
    const emptyUi = createDefaultCustomMaskUiState();
    if (activePhoto) {
      editorActions.bumpTargetEpochs([activePhoto.path]);
      void window.pixelmaster?.syncPrebakeInvalidate?.([activePhoto.path]).catch(() => {});
    }
    editorActions.setCustomMaskUi(emptyUi);
    editorActions.setOverlayFrame(null);
    editorActions.setLocalCurves({});
    const freshParams = activePhoto
      ? defaultParamsForPhoto(s.defaultParams, activePhoto.path)
      : structuredClone(s.defaultParams);
    if (hadCustomMasks) {
      const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(
        emptyUi.document,
        freshParams.crop,
      );
      void window.pixelmaster.applyCustomMasks(docJson, cropJson).catch(() => {});
    }
    editorActions.setPhotos((prev) =>
      prev.map((item, i) =>
        i === s.activeIndex
          ? {
              ...item,
              localCurves: {},
              customMasks: emptyUi,
              ...(s.dcpProfilePath ? { dcpProfilePath: null } : {}),
            }
          : item,
      ),
    );
    if (s.dcpProfilePath) {
      const epoch = photoEpoch.current;
      setDcpProfilePath(null);
      void window.pixelmaster
        .setDcpProfile(null, 100)
        .then(() => {
          if (epoch === photoEpoch.current) {
            commitState(freshParams, defaultCurves(), true, '全部重置');
          }
        })
        .catch((err) => {
          if (epoch === photoEpoch.current) editorActions.setErrorMsg(String(err));
        });
    } else {
      commitState(freshParams, defaultCurves(), true, '全部重置');
    }
  }, [photoEpoch, setDcpProfilePath, commitState]);

  // Global keyboard shortcuts (Undo / Redo / Sync / Hold \ Compare)
  const keyHoldPrevModeRef = useRef<'none' | 'split' | null>(null);
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      const s = editorStore.getState();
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
