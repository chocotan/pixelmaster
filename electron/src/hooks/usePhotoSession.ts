import { useCallback, useEffect, useRef, useState } from 'react';
import { isInteractionActive, observePointer } from '../state/interactionTrace';
import type {
  AdjustParams,
  CurveBank,
  LoadedPhotoInfo,
  PhotoRecord,
  RenderViewportFrame,
} from '../types/editor';
import { defaultCurves } from '../schema/controls';
import {
  createDefaultCustomMaskUiState,
  serializeCustomMaskDocumentForCrop,
  type CustomMaskUiState,
} from '../state/customMasks';
import { createInitialHistory } from '../state/history';
import { photoPreviewCache } from '../state/photoPreviewCache';
import { editorEventBus } from '../state/eventBus';
import {
  defaultParamsForPhoto,
  hasAuxiliaryPhotoState,
  isSdkCancellationError,
  putBoundedThumbnail,
} from '../state/renderHelpers';
import { editorActions, editorStore, useEditorStore } from '../store/editorStore';

export interface SourceChange {
  ready: Promise<void>;
  isCurrent: () => boolean;
  cancel: () => void;
}

export interface UsePhotoSessionOptions {
  rendering: boolean;
  afterFrame: import('../types/editor').RenderFrame | null;
  paramsRef: React.MutableRefObject<AdjustParams | null>;
  invalidateRecipeCaches: () => void;
  compareModeRef: React.MutableRefObject<'none' | 'before' | 'split'>;
  photoEpoch: React.MutableRefObject<number>;
  nativeReadyEpoch: React.MutableRefObject<number>;
  dcpProfilePathRef: React.MutableRefObject<string | null>;
  dcpAmountTimer: React.MutableRefObject<number | null>;
  localCurvesRef: React.MutableRefObject<Record<string, CurveBank>>;
  thumbnailsRef: React.MutableRefObject<Record<string, string>>;
  hoverPreviewSeqRef: React.MutableRefObject<number>;
  setDcpProfilePath: (path: string | null, invalidate?: boolean) => void;
  setCustomMaskUi: (
    updater: CustomMaskUiState | ((prev: CustomMaskUiState) => CustomMaskUiState),
  ) => void;
  markNativeReady?: (epoch: number, meta: LoadedPhotoInfo) => void;
  invalidateRenderPipeline: (nextPhotoPath?: string | null, editedCacheEligible?: boolean) => number;
  resetManualToolsState: () => void;
  flushManualTools: () => Promise<void>;
  resumeManualTools: () => void;
  prepareBeforeFrame: (
    nextParams: AdjustParams,
    epoch: number,
    edge: number,
    interactive?: boolean,
  ) => Promise<RenderViewportFrame>;
  scheduleRender: (
    nextParams: AdjustParams,
    nextCurves: CurveBank,
    mode: 'none' | 'before' | 'split',
    nextLocalCurves?: Record<string, CurveBank>,
    settled?: boolean,
    onSettled?: () => void,
  ) => void;
}

export function usePhotoSession({
  rendering,
  afterFrame,
  paramsRef,
  invalidateRecipeCaches,
  compareModeRef,
  photoEpoch,
  nativeReadyEpoch,
  dcpProfilePathRef,
  dcpAmountTimer,
  localCurvesRef,
  thumbnailsRef,
  hoverPreviewSeqRef,
  setDcpProfilePath,
  setCustomMaskUi,
  markNativeReady,
  invalidateRenderPipeline,
  resetManualToolsState,
  flushManualTools,
  resumeManualTools,
  prepareBeforeFrame,
  scheduleRender,
}: UsePhotoSessionOptions) {
  const defaultParams = useEditorStore((s) => s.defaultParams);
  const activeMeta = useEditorStore((s) => s.activeMeta);
  const photoLoading = useEditorStore((s) => s.photoLoading);
  const autoAnalyzedEpochRef = useRef(-1);
  const [autoAnalysisRetry,setAutoAnalysisRetry]=useState(0);
  useEffect(()=>observePointer((active)=>{
    if(!active && autoAnalyzedEpochRef.current!==photoEpoch.current)setAutoAnalysisRetry(value=>value+1);
  }),[photoEpoch]);
  const bootstrappedRef = useRef(false);
  const sourceChangeSeqRef = useRef(0);
  const sourceWorkRef = useRef<Promise<void>>(Promise.resolve());
  const runSourceTask = useCallback(<T,>(run: () => Promise<T>): Promise<T> => {
    const work = sourceWorkRef.current.then(run);
    sourceWorkRef.current = work.then(() => {}, () => {});
    return work;
  }, []);
  const beginSourceChange = useCallback((): SourceChange => {
    const seq = ++sourceChangeSeqRef.current;
    return {
      isCurrent: () => seq === sourceChangeSeqRef.current,
      cancel: () => {
        if (seq === sourceChangeSeqRef.current && nativeReadyEpoch.current === photoEpoch.current) resumeManualTools();
      },
      ready: Promise.all([flushManualTools(), sourceWorkRef.current]).then(async () => {
        if (seq !== sourceChangeSeqRef.current) return;
        const current = editorStore.getState();
        if (current.activeProjectPath) {
          await window.pixelmaster.saveProject(current.activeProjectPath, JSON.stringify({
            version: 2, current: current.activeIndex, photos: current.photos,
          }));
        }
      }).catch((err) => {
        if (seq === sourceChangeSeqRef.current && nativeReadyEpoch.current === photoEpoch.current) resumeManualTools();
        throw err;
      }),
    };
  }, [flushManualTools, resumeManualTools, nativeReadyEpoch, photoEpoch]);
  const {
    setView,
    setBackend,
    setDefaultParams,
    setPresets,
    setProjects,
    setPhotos,
    setActiveIndex,
    setThumbnails,
    setActiveMeta,
    setHistoryByPhoto,
    setParams,
    setCurves,
    setLocalCurves,
    setDcpDirs,
    setDcpProfiles,
    setPhotoLoading,
    setLoadingThumbUrl,
    setOverlayFrame,
    setAiSummary,
    setAiBusy,
    setFaceThumbnails,
    setCanvasTool,
    setLiquifyStatus,
    setRepairStatus,
    setErrorMsg,
    setPhotoStage,
    setZoom,
    setPan,
  } = editorActions;
  const invalidatePhoto = useCallback((nextPhotoPath?: string | null, editedCacheEligible = true) => {
    const epoch = invalidateRenderPipeline(nextPhotoPath, editedCacheEligible);
    resetManualToolsState();
    setCanvasTool('none');
    setOverlayFrame(null);
    if (dcpAmountTimer.current !== null) {
      window.clearTimeout(dcpAmountTimer.current);
      dcpAmountTimer.current = null;
    }
    return epoch;
  }, [invalidateRenderPipeline, resetManualToolsState, setCanvasTool, setOverlayFrame, dcpAmountTimer]);

  useEffect(() => () => {
    sourceChangeSeqRef.current += 1;
    invalidatePhoto();
  }, [invalidatePhoto]);

  const refreshDcpProfiles = useCallback(
    async (meta?: LoadedPhotoInfo | null) => {
      const epoch = photoEpoch.current;
      try {
        const [dirs, list] = await Promise.all([
          window.pixelmaster.listDcpProfileDirs(),
          window.pixelmaster.listDcpProfiles(meta?.cameraMake ?? null, meta?.cameraModel ?? null),
        ]);
        if (epoch !== photoEpoch.current) return;
        setDcpDirs(dirs);
        setDcpProfiles(list);
      } catch {
        // ignore DCP scan errors
      }
    },
    [photoEpoch, setDcpDirs, setDcpProfiles],
  );

  const selectPhotoRef = useRef<(idx: number, listOverride?: PhotoRecord[], projectPath?: string | null) => Promise<void>>(async () => {});

  // Initial app bootstrap (strictly one-shot; never re-run when state setters or scheduleRender update)
  useEffect(() => {
    if (bootstrappedRef.current) return;
    bootstrappedRef.current = true;
    const epoch = photoEpoch.current;
    const sourceSeq = sourceChangeSeqRef.current;
    void (async () => {
      try {
        const [defJson, info, presetList, projectList, startupPhoto, startupPhotos] = await Promise.all([
          window.pixelmaster.defaultParamsJson(),
          window.pixelmaster.probeBackend(),
          window.pixelmaster.listPresets(),
          window.pixelmaster.listProjects(),
          window.pixelmaster.getStartupPhoto(),
          window.pixelmaster.getStartupPhotos?.() ?? Promise.resolve([]),
        ]);
        if (epoch !== photoEpoch.current || sourceSeq !== sourceChangeSeqRef.current) return;
        const parsed = JSON.parse(defJson) as AdjustParams;
        setDefaultParams(parsed);
        setParams(parsed);
        setBackend(info);
        setPresets(presetList);
        setProjects(projectList);
        void refreshDcpProfiles(null);
        for (const proj of projectList) {
          if (proj.coverPath) {
            window.pixelmaster
              .readThumbnail(proj.coverPath, 360)
              .then((url) =>
                setThumbnails((prev) => putBoundedThumbnail(prev, proj.coverPath!, url)),
              )
              .catch(() => {});
          }
        }

        const startupPaths = startupPhoto ? [startupPhoto] : startupPhotos;
        if (startupPaths?.length) {
          const initialPhotos: PhotoRecord[] = startupPaths.map((path) => ({
            path, params: defaultParamsForPhoto(parsed, path), curves: defaultCurves(),
            localCurves: {}, dcpProfilePath: null,
          }));
          setView('workspace');
          await selectPhotoRef.current(0, initialPhotos);
        }
      } catch (err) {
        if (epoch === photoEpoch.current) setErrorMsg(String(err));
      }
    })();
  }, [
    scheduleRender,
    prepareBeforeFrame,
    refreshDcpProfiles,
    setDcpProfilePath,
    compareModeRef,
    photoEpoch,
    nativeReadyEpoch,
    setDefaultParams,
    setParams,
    setBackend,
    setPresets,
    setProjects,
    setThumbnails,
    setView,
    setPhotoLoading,
    setPhotos,
    setActiveIndex,
    setLoadingThumbUrl,
    setActiveMeta,
    setAiSummary,
    setPhotoStage,
    setZoom,
    setPan,
    setHistoryByPhoto,
    setErrorMsg,
  ]);

  const selectPhoto = useCallback(
    async (idx: number, listOverride?: PhotoRecord[], projectPath?: string | null) => {
      const beforeDrain = editorStore.getState().photos;
      const targetPath = (listOverride ?? beforeDrain)[idx]?.path;
      if (!targetPath) return;
      const change = beginSourceChange();
      let epoch = photoEpoch.current;
      try {
        await change.ready;
        if (!change.isCurrent()) return;
        const livePhotos = editorStore.getState().photos;
        const list = listOverride ? listOverride.map(photo => {
          const before = beforeDrain.find(item => item.path === photo.path);
          const live = livePhotos.find(item => item.path === photo.path);
          return before && live ? { ...photo,
            ...(before.manualLiquify !== live.manualLiquify ? { manualLiquify: live.manualLiquify } : {}),
            ...(before.manualRepair !== live.manualRepair ? { manualRepair: live.manualRepair } : {}),
          } : photo;
        }) : livePhotos;
        const targetIndex = list.findIndex(photo => photo.path === targetPath);
        const target = list[targetIndex];
        if (!target) { resumeManualTools(); return; }
        setPhotos(list);
        if (projectPath !== undefined) editorActions.setActiveProjectPath(projectPath);
        // Reset zoom/pan only after the old source has been saved.
        setZoom(1);
        setPan({ x: 0, y: 0 });
        const nextDcp = target.dcpProfilePath ?? null;
        const restoredMaskUi: CustomMaskUiState = target.customMasks
          ? {
              ...(target.customMasks as CustomMaskUiState),
              overlay: false,
              layersViewOpen: false,
              armedTool: 'none',
            }
          : createDefaultCustomMaskUiState();
        const hasCustomMasks = restoredMaskUi.active.some(Boolean) ||
          restoredMaskUi.document.slots.some((slot) => slot.components.length > 0);
        const editedCacheEligible = !hasAuxiliaryPhotoState(target);
        epoch = invalidatePhoto(target.path, editedCacheEligible);
        const cachedPreview = editedCacheEligible ? photoPreviewCache.get(target.path) : null;
        editorEventBus.emit({
          type: 'photo:selected',
          photoPath: target.path,
          cacheHit: Boolean(cachedPreview),
        });
        setActiveIndex(targetIndex);
        setActiveMeta(null);
        setPhotoLoading(true);
        const quickThumb = thumbnailsRef.current[target.path] ?? null;
        setLoadingThumbUrl(quickThumb);
        setPhotoStage(quickThumb ? 'proxy_visible' : 'idle');
        setAiSummary(null);
        setFaceThumbnails({});
        hoverPreviewSeqRef.current += 1;
        setOverlayFrame(null);
        setErrorMsg(null);
        setParams(target.params);
        setCurves(target.curves);
        setLocalCurves(target.localCurves ?? {});
        setCustomMaskUi(restoredMaskUi);
        setDcpProfilePath(nextDcp, false);

        void window.pixelmaster.readThumbnail?.(target.path, 1600)?.then((url) => {
          if (epoch === photoEpoch.current && editorStore.getState().photoLoading && url) {
            setLoadingThumbUrl(url);
            setPhotoStage('proxy_visible');
          }
        }).catch(() => {});

        const meta = await runSourceTask(() => window.pixelmaster.loadPhoto(target.path));
        if (epoch !== photoEpoch.current || !change.isCurrent()) return;
        setActiveMeta(meta);
        setAiSummary(meta.aiAnalysis ?? null);
        setPhotoStage(meta.aiAnalysis ? 'analysis_ready' : 'source_ready');
        void refreshDcpProfiles(meta);
        setHistoryByPhoto((prev) =>
          prev[target.path]
            ? prev
            : {
                ...prev,
                [target.path]: createInitialHistory(
                  target.params,
                  target.curves,
                  restoredMaskUi,
                  target.localCurves,
                ),
              },
        );
        if (nextDcp) {
          await runSourceTask(() => window.pixelmaster.setDcpProfile(nextDcp, target.params.profileAmount ?? 100));
          if (epoch !== photoEpoch.current || !change.isCurrent()) return;
        }
        if (hasCustomMasks) {
          const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(
            restoredMaskUi.document,
            target.params.crop,
          );
          await runSourceTask(() => window.pixelmaster.applyCustomMasks(docJson, cropJson));
          if (epoch !== photoEpoch.current || !change.isCurrent()) return;
        }
        if (target.manualLiquify) {
          const rawL = await runSourceTask(() => window.pixelmaster
            .liquifyCommand(JSON.stringify({ action: 'importState', state: target.manualLiquify })));
          if (epoch !== photoEpoch.current || !change.isCurrent()) return;
          if (rawL) {
            const st = JSON.parse(rawL);
            setLiquifyStatus({
              active: Boolean(st.active),
              hasFreeze: Boolean(st.hasFreeze),
              canUndo: Boolean(st.canUndo),
              canRedo: Boolean(st.canRedo),
            });
          }
        }
        if (target.manualRepair) {
          const rawR = await runSourceTask(() => window.pixelmaster
            .repairCommand(JSON.stringify({ action: 'importState', state: target.manualRepair })));
          if (epoch !== photoEpoch.current || !change.isCurrent()) return;
          if (rawR) {
            const st = JSON.parse(rawR);
            setRepairStatus({
              active: Boolean(st.active),
              count: Number(st.count ?? 0),
              canUndo: Boolean(st.canUndo),
              canRedo: Boolean(st.canRedo),
            });
          }
        }
        if (epoch !== photoEpoch.current || !change.isCurrent()) return;
        markNativeReady?.(epoch, meta);
        nativeReadyEpoch.current = epoch;
        resumeManualTools();
        const latestState = editorStore.getState();
        const activeParams = latestState.params ?? target.params;
        const activeCurves = latestState.curves ?? target.curves;
        const activeLocalCurves = latestState.localCurves ?? target.localCurves ?? {};
        // The controller owns startup cache/original/exact presentation as one versioned flow.
        void scheduleRender(
          activeParams,
          activeCurves,
          compareModeRef.current,
          activeLocalCurves,
          true,
          () => {
            if (epoch === photoEpoch.current && compareModeRef.current === 'none') {
              const latest = editorStore.getState();
              const latestParams = latest.params ?? activeParams;
              void prepareBeforeFrame(latestParams, epoch, 2560, false).catch(() => {});
            }
          },
        );
      } catch (err) {
        if (epoch === photoEpoch.current && change.isCurrent()) {
          change.cancel();
          setPhotoLoading(false);
          if (!isSdkCancellationError(err)) setErrorMsg(String(err));
        }
      }
    },
    [
      beginSourceChange,
      runSourceTask,
      resumeManualTools,
      setPhotos,
      compareModeRef,
      scheduleRender,
      prepareBeforeFrame,
      markNativeReady,
      refreshDcpProfiles,
      invalidatePhoto,
      setCustomMaskUi,
      setDcpProfilePath,
      setActiveIndex,
      setActiveMeta,
      setPhotoLoading,
      setPhotoStage,
      setLoadingThumbUrl,
      setThumbnails,
      setZoom,
      setPan,
      setAiSummary,
      setFaceThumbnails,
      setOverlayFrame,
      setErrorMsg,
      setParams,
      setCurves,
      setLocalCurves,
      setHistoryByPhoto,
      setLiquifyStatus,
      setRepairStatus,
      photoEpoch,
      nativeReadyEpoch,
      dcpProfilePathRef,
      thumbnailsRef,
      hoverPreviewSeqRef,
    ],
  );
  selectPhotoRef.current = selectPhoto;

  const refreshProjects = useCallback(async () => {
    try {
      const list = await window.pixelmaster.listProjects();
      setProjects(list);
      for (const proj of list) {
        if (proj.coverPath) {
          window.pixelmaster
            .readThumbnail(proj.coverPath, 360)
            .then((url) =>
              setThumbnails((prev) => putBoundedThumbnail(prev, proj.coverPath!, url)),
            )
            .catch(() => {});
        }
      }
    } catch {
      // ignore project refresh error
    }
  }, [setProjects, setThumbnails]);

  const importPhotoPaths = async (chosen: string[], enterWorkspace = true) => {
    const current = editorStore.getState();
    if (!current.defaultParams || !chosen.length) return;
    const existing = new Set(current.photos.map((p) => p.path));
    const added: PhotoRecord[] = Array.from(new Set(chosen))
      .filter((path) => !existing.has(path))
      .map((path) => ({ path, params: defaultParamsForPhoto(current.defaultParams!, path),
        curves: defaultCurves(), localCurves: {} }));
    if (!added.length && current.activeIndex >= 0) return;
    const nextPhotos = [...current.photos, ...added];
    if (!nextPhotos.length) return;
    if (enterWorkspace) setView('workspace');
    await selectPhoto(current.activeIndex < 0 ? 0 : current.photos.length, nextPhotos);
    const latest = editorStore.getState();
    if (latest.activeProjectPath) {
      await window.pixelmaster.saveProject(latest.activeProjectPath, JSON.stringify({
        version: 2, current: latest.activeIndex, photos: latest.photos,
      }));
      void refreshProjects();
    }
  };

  const handleOpenPhotos = async (enterWorkspace = true) => {
    try {
      const chosen = await window.pixelmaster.openPhotosDialog();
      await importPhotoPaths(chosen, enterWorkspace);
    } catch (err) { setErrorMsg(String(err)); }
  };

  const handleOpenFolder = async (enterWorkspace = true) => {
    try {
      const chosen = await window.pixelmaster.openPhotosFolderDialog();
      await importPhotoPaths(chosen, enterWorkspace);
    } catch (err) { setErrorMsg(String(err)); }
  };

  const handleRemovePhoto = async (idx: number) => {
    const removedPath = editorStore.getState().photos[idx]?.path;
    if (!removedPath) return;
    const change = beginSourceChange();
    try {
      await change.ready;
      if (!change.isCurrent()) return;
      const current = editorStore.getState();
      const removedIndex = current.photos.findIndex(photo => photo.path === removedPath);
      if (removedIndex < 0) { resumeManualTools(); return; }
      const activePath = current.photos[current.activeIndex]?.path;
      const nextPhotos = current.photos.filter(photo => photo.path !== removedPath);
      const nextIdx = activePath === removedPath
        ? Math.min(removedIndex, nextPhotos.length - 1)
        : nextPhotos.findIndex(photo => photo.path === activePath);
      editorActions.bumpTargetEpochs([removedPath]);
      void window.pixelmaster?.syncPrebakeInvalidate?.([removedPath]).catch(() => {});
      if (nextIdx >= 0) {
        await selectPhoto(nextIdx, nextPhotos);
      } else {
        invalidatePhoto();
        setPhotos(nextPhotos);
        setActiveIndex(-1);
        setActiveMeta(null);
        setOverlayFrame(null);
        setAiSummary(null);
        setFaceThumbnails({});
        setCustomMaskUi(createDefaultCustomMaskUiState());
        if (defaultParams) {
          setParams(structuredClone(defaultParams));
          setCurves(defaultCurves());
          setLocalCurves({});
          localCurvesRef.current = {};
        }
      }
      const latest = editorStore.getState();
      if (latest.activeProjectPath) {
        await window.pixelmaster.saveProject(latest.activeProjectPath, JSON.stringify({
          version: 2, current: latest.activeIndex, photos: latest.photos,
        }));
        void refreshProjects();
      }
    } catch (err) {
      if (change.isCurrent()) setErrorMsg(String(err));
    }
  };

  const hasAfterFrame = afterFrame !== null;
  useEffect(() => {
    const epoch = photoEpoch.current;
    if (
      !activeMeta ||
      photoLoading ||
      rendering ||
      isInteractionActive() ||
      !hasAfterFrame ||
      nativeReadyEpoch.current !== epoch ||
      activeMeta.aiAnalysis?.hasMasks ||
      autoAnalyzedEpochRef.current === epoch
    ) {
      return;
    }
    autoAnalyzedEpochRef.current = epoch;
    setAiBusy(true);
    void window.pixelmaster
      .analyzePhoto(false)
      .then((summary) => {
        if (epoch !== photoEpoch.current) return;
        setAiSummary(summary);
        setPhotoStage('analysis_ready');
        invalidateRecipeCaches();
        const state = editorStore.getState();
        const curParams = paramsRef.current ?? state.params;
        // Native beauty, geometry and local masks all depend on the newly installed analysis.
        if(curParams)scheduleRender(curParams,state.curves,compareModeRef.current,localCurvesRef.current,!isInteractionActive());
      })
      .catch((error) => {
        if(epoch===photoEpoch.current && isSdkCancellationError(error)) {
          autoAnalyzedEpochRef.current=-1;
          setAutoAnalysisRetry(value=>value+1);
        }
        // Silent background auto-analysis; manual Analyze button surfaces explicit errors if needed.
      })
      .finally(() => {
        if (epoch === photoEpoch.current) {
          setAiBusy(false);
        }
      });
  }, [
    autoAnalysisRetry,
    paramsRef,
    invalidateRecipeCaches,
    compareModeRef,
    activeMeta,
    photoLoading,
    rendering,
    hasAfterFrame,
    nativeReadyEpoch,
    photoEpoch,
    setAiBusy,
    setAiSummary,
    localCurvesRef,
    scheduleRender,
  ]);

  return {
    invalidatePhoto,
    beginSourceChange,
    refreshDcpProfiles,
    selectPhoto,
    refreshProjects,
    handleOpenPhotos,
    handleOpenFolder,
    handleRemovePhoto,
  };
}
