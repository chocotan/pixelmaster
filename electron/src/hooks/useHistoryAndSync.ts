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
import { defaultParamsForPhoto } from '../state/renderHelpers';
import {
  readActivePointColors,
  writeActivePointColors,
} from '../components/PointColorPanel';
import {
  applySyncSettings,
  resolveSyncTargetIndices,
  type SyncGroups,
  type SyncScope,
} from '../utils/syncSettings';
import type { LiquifyStatus, RepairStatus } from './useManualTools';

export interface UseHistoryAndSyncOptions {
  defaultParams: AdjustParams | null;
  activePhoto: PhotoRecord | null;
  activeHistory: EditorHistoryState | undefined;
  activeIndex: number;
  photos: PhotoRecord[];
  params: AdjustParams | null;
  curves: CurveBank;
  dcpProfilePath: string | null;
  compareMode: 'none' | 'before' | 'split';
  syncScope: SyncScope;
  syncGroups: SyncGroups;
  selectedPhotoIndices: Set<number>;
  photoEpoch: React.MutableRefObject<number>;
  localCurvesRef: React.MutableRefObject<Record<string, CurveBank>>;
  dcpProfilePathRef: React.MutableRefObject<string | null>;
  customMaskUiRef: React.MutableRefObject<CustomMaskUiState>;
  selectedPhotoIndicesRef: React.MutableRefObject<Set<number>>;
  syncScopeRef: React.MutableRefObject<SyncScope>;
  setHistoryByPhoto: React.Dispatch<React.SetStateAction<Record<string, EditorHistoryState>>>;
  setParams: React.Dispatch<React.SetStateAction<AdjustParams | null>>;
  setCurves: React.Dispatch<React.SetStateAction<CurveBank>>;
  setLocalCurves: React.Dispatch<React.SetStateAction<Record<string, CurveBank>>>;
  setPhotos: React.Dispatch<React.SetStateAction<PhotoRecord[]>>;
  setRepairStatus: React.Dispatch<React.SetStateAction<RepairStatus>>;
  setLiquifyStatus: React.Dispatch<React.SetStateAction<LiquifyStatus>>;
  setPointPicking: React.Dispatch<React.SetStateAction<boolean>>;
  setSyncScope: React.Dispatch<React.SetStateAction<SyncScope>>;
  setSyncOpen: React.Dispatch<React.SetStateAction<boolean>>;
  setSelectedPhotoIndices: React.Dispatch<React.SetStateAction<Set<number>>>;
  setPhotoMetaMap: React.Dispatch<React.SetStateAction<Record<string, PhotoMetaState>>>;
  setCustomMaskUi: (
    updater: CustomMaskUiState | ((prev: CustomMaskUiState) => CustomMaskUiState),
  ) => void;
  setOverlayFrame: React.Dispatch<
    React.SetStateAction<{ width: number; height: number; rgba: Uint8Array } | null>
  >;
  setDcpProfilePath: (path: string | null) => void;
  setErrorMsg: React.Dispatch<React.SetStateAction<string | null>>;
  clearRegionTiles: () => void;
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
  defaultParams,
  activePhoto,
  activeHistory,
  activeIndex,
  photos,
  params,
  curves,
  dcpProfilePath,
  compareMode,
  syncScope,
  syncGroups,
  selectedPhotoIndices,
  photoEpoch,
  localCurvesRef,
  dcpProfilePathRef,
  customMaskUiRef,
  selectedPhotoIndicesRef,
  syncScopeRef,
  setHistoryByPhoto,
  setParams,
  setCurves,
  setLocalCurves,
  setPhotos,
  setRepairStatus,
  setLiquifyStatus,
  setPointPicking,
  setSyncScope,
  setSyncOpen,
  setSelectedPhotoIndices,
  setPhotoMetaMap,
  setCustomMaskUi,
  setOverlayFrame,
  setDcpProfilePath,
  setErrorMsg,
  clearRegionTiles,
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
    ) => {
      if (repairDelta === 0 && liquifyDelta === 0) {
        void scheduleRender(snapParams, snapCurves, compareMode);
        return;
      }
      const epoch = photoEpoch.current;
      try {
        if (repairDelta !== 0) {
          const action = repairDelta > 0 ? 'redo' : 'undo';
          let lastSt: Record<string, unknown> | null = null;
          for (let i = 0; i < Math.abs(repairDelta); i++) {
            const raw = await window.pixelmaster.repairCommand(JSON.stringify({ action }));
            if (epoch !== photoEpoch.current) return;
            lastSt = JSON.parse(raw) as Record<string, unknown>;
          }
          if (lastSt) {
            setRepairStatus({
              active: Boolean(lastSt.active),
              count: Number(lastSt.count ?? 0),
              canUndo: Boolean(lastSt.canUndo),
              canRedo: Boolean(lastSt.canRedo),
            });
          }
        }
        if (liquifyDelta !== 0) {
          const action = liquifyDelta > 0 ? 'redo' : 'undo';
          let lastSt: Record<string, unknown> | null = null;
          for (let i = 0; i < Math.abs(liquifyDelta); i++) {
            const raw = await window.pixelmaster.liquifyCommand(JSON.stringify({ action }));
            if (epoch !== photoEpoch.current) return;
            lastSt = JSON.parse(raw) as Record<string, unknown>;
          }
          if (lastSt) {
            setLiquifyStatus({
              active: Boolean(lastSt.active),
              hasFreeze: Boolean(lastSt.hasFreeze),
              canUndo: Boolean(lastSt.canUndo),
              canRedo: Boolean(lastSt.canRedo),
            });
          }
        }
        clearRegionTiles();
        void scheduleRender(snapParams, snapCurves, compareMode, localCurvesRef.current, true);
      } catch (err) {
        if (epoch === photoEpoch.current) setErrorMsg(String(err));
      }
    },
    [
      clearRegionTiles,
      compareMode,
      scheduleRender,
      photoEpoch,
      localCurvesRef,
      setRepairStatus,
      setLiquifyStatus,
      setErrorMsg,
    ],
  );

  const applyHistoryTransition = useCallback(
    (next: EditorHistoryState) => {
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
      setHistoryByPhoto((prev) => ({ ...prev, [activePhoto.path]: next }));
      setParams(snap.params);
      setCurves(snap.curves);
      setPhotos((prev) =>
        prev.map((p, i) =>
          i === activeIndex ? { ...p, params: snap.params, curves: snap.curves } : p,
        ),
      );
      void syncNativeManualDeltas(repairDelta, liquifyDelta, snap.params, snap.curves);
    },
    [
      activePhoto,
      activeHistory,
      activeIndex,
      setHistoryByPhoto,
      setParams,
      setCurves,
      setPhotos,
      syncNativeManualDeltas,
    ],
  );

  const handleUndo = useCallback(() => {
    if (activeHistory) applyHistoryTransition(stepUndo(activeHistory));
  }, [activeHistory, applyHistoryTransition]);

  const handleRedo = useCallback(() => {
    if (activeHistory) applyHistoryTransition(stepRedo(activeHistory));
  }, [activeHistory, applyHistoryTransition]);

  const handleJumpHistory = useCallback(
    (targetCursor: number) => {
      if (!activeHistory) return;
      const clamped = Math.max(0, Math.min(activeHistory.steps.length - 1, targetCursor));
      if (clamped === activeHistory.cursor) return;
      applyHistoryTransition({ ...activeHistory, cursor: clamped });
    },
    [activeHistory, applyHistoryTransition],
  );

  const handlePointColorPick = async (nx: number, ny: number) => {
    if (!params) return;
    const epoch = photoEpoch.current;
    try {
      const picked = await window.pixelmaster.pickPointColor(nx, ny, JSON.stringify(params));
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
      const nextPoints = [...readActivePointColors(params), newPoint].slice(0, 8);
      commitState(
        {
          ...params,
          pointCount: nextPoints.length,
          pointColors: writeActivePointColors(nextPoints),
        },
        curves,
        true,
        '取样点颜色',
      );
      setPointPicking(false);
    } catch (err) {
      if (epoch === photoEpoch.current) setErrorMsg(String(err));
    }
  };

  const handleSyncSelected = useCallback(() => {
    if (!params || photos.length <= 1) return;
    const otherSelected = Array.from(selectedPhotoIndicesRef.current).filter(
      (i) => i !== activeIndex && i >= 0 && i < photos.length,
    );
    if (otherSelected.length > 0) setSyncScope('selected');
    else if (syncScopeRef.current === 'selected') setSyncScope('all');
    setSyncOpen(true);
  }, [
    params,
    photos.length,
    activeIndex,
    selectedPhotoIndicesRef,
    syncScopeRef,
    setSyncScope,
    setSyncOpen,
  ]);

  const executeSyncSettings = useCallback(() => {
    if (!params || activeIndex < 0 || photos.length <= 1) return;
    const sourceRecord: PhotoRecord = {
      ...(photos[activeIndex] ?? { path: '', params, curves }),
      params,
      curves,
      localCurves: localCurvesRef.current,
      dcpProfilePath: dcpProfilePathRef.current,
      customMasks: customMaskUiRef.current,
    };
    const targets = resolveSyncTargetIndices(
      photos.length,
      activeIndex,
      syncScope,
      selectedPhotoIndices,
    );
    if (targets.length === 0) {
      setSyncOpen(false);
      return;
    }
    const targetSet = new Set(targets);
    setPhotos((prev) =>
      prev.map((item, idx) =>
        idx === activeIndex
          ? sourceRecord
          : targetSet.has(idx)
            ? applySyncSettings(sourceRecord, item, syncGroups)
            : item,
      ),
    );
    setHistoryByPhoto((prev) => {
      const next = { ...prev };
      for (const idx of targets) {
        const targetPhoto = photos[idx];
        if (!targetPhoto) continue;
        const synced = applySyncSettings(sourceRecord, targetPhoto, syncGroups);
        const cur = next[targetPhoto.path] ?? createInitialHistory(synced.params, synced.curves);
        next[targetPhoto.path] = pushHistoryStep(
          cur,
          { label: '同步配置', field: 'syncSettings', params: synced.params, curves: synced.curves },
          true,
        );
      }
      return next;
    });
    setSyncOpen(false);
    showToast(`已将修图配置同步至 ${targets.length} 张照片`);
  }, [
    params,
    curves,
    activeIndex,
    photos,
    syncScope,
    selectedPhotoIndices,
    syncGroups,
    localCurvesRef,
    dcpProfilePathRef,
    customMaskUiRef,
    setSyncOpen,
    setPhotos,
    setHistoryByPhoto,
    showToast,
  ]);

  const handleFilmstripSelect = useCallback(
    (idx: number, modifiers?: { ctrlKey?: boolean; shiftKey?: boolean }) => {
      if (modifiers?.ctrlKey) {
        setSelectedPhotoIndices((prev) => {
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
        setSelectedPhotoIndices((prev) => {
          const next = new Set(prev);
          for (let i = lo; i <= hi; i += 1) next.add(i);
          return next;
        });
        return;
      }
      setSelectedPhotoIndices(new Set());
      void selectPhoto(idx);
    },
    [activeIndex, selectPhoto, setSelectedPhotoIndices],
  );

  const handleSetPhotoMeta = useCallback(
    (photoPath: string, patch: Partial<PhotoMetaState>) => {
      setPhotoMetaMap((prev) => {
        const cur = prev[photoPath] ?? { rating: 0, flag: 'pending' as const };
        return { ...prev, [photoPath]: { ...cur, ...patch } };
      });
    },
    [setPhotoMetaMap],
  );

  const handleResetAll = useCallback(() => {
    if (!defaultParams) return;
    const emptyUi = createDefaultCustomMaskUiState();
    setCustomMaskUi(emptyUi);
    setOverlayFrame(null);
    localCurvesRef.current = {};
    setLocalCurves({});
    const freshParams = activePhoto
      ? defaultParamsForPhoto(defaultParams, activePhoto.path)
      : structuredClone(defaultParams);
    const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(
      emptyUi.document,
      freshParams.crop,
    );
    void window.pixelmaster.applyCustomMasks(docJson, cropJson).catch(() => {});
    setPhotos((prev) =>
      prev.map((item, i) =>
        i === activeIndex
          ? {
              ...item,
              localCurves: {},
              customMasks: emptyUi,
              ...(dcpProfilePath ? { dcpProfilePath: null } : {}),
            }
          : item,
      ),
    );
    if (dcpProfilePath) {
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
          if (epoch === photoEpoch.current) setErrorMsg(String(err));
        });
    } else {
      commitState(freshParams, defaultCurves(), true, '全部重置');
    }
  }, [
    defaultParams,
    activePhoto,
    activeIndex,
    dcpProfilePath,
    photoEpoch,
    localCurvesRef,
    setCustomMaskUi,
    setOverlayFrame,
    setLocalCurves,
    setPhotos,
    setDcpProfilePath,
    setErrorMsg,
    commitState,
  ]);

  // Global keyboard shortcuts (Undo / Redo / Sync / Hold \ Compare)
  const keyHoldPrevModeRef = useRef<'none' | 'split' | null>(null);
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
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
      } else if (e.key === '\\' && !e.repeat && activePhoto && params) {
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
  }, [handleUndo, handleRedo, handleSyncSelected, activePhoto, params, compareMode, switchCompare]);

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
