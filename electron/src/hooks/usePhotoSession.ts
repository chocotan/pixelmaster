import { useCallback, useEffect, useRef, useState } from 'react';
import { isInteractionActive, observePointer } from '../state/interactionTrace';
import type {
  AdjustParams,
  CurveBank,
  LoadedPhotoInfo,
  PhotoMetaState,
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
import { buildLiquifyImportCommand, buildRepairImportCommand } from '../../shared/toolCommands';
import { photoEditSnapshot } from '../features/history/photoEditSnapshot';
import { clearDcpTimer } from '../features/history/nativeReplay';
import { projectPersistence } from '../services/projectPersistence';
import { photoPreviewCache } from '../state/photoPreviewCache';
import { editorEventBus } from '../state/eventBus';
import {
  defaultParamsForPhoto,
  hasAuxiliaryPhotoState,
  isRawPhotoPath,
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
  dcpProfilePathRef?: React.MutableRefObject<string | null>;
  dcpAmountTimer: React.MutableRefObject<number | null>;
  localCurvesRef?: React.MutableRefObject<Record<string, CurveBank>>;
  thumbnailsRef?: React.MutableRefObject<Record<string, string>>;
  hoverPreviewSeqRef: React.MutableRefObject<number>;
  setDcpProfilePath: (path: string | null, invalidate?: boolean) => void;
  setCustomMaskUi?: (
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
  const loadingSource = useRef(false);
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
          await projectPersistence.saveNow(current.activeProjectPath);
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
    clearDcpTimer(dcpAmountTimer);
    editorActions.setDcpBusy(false);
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
    async (idx: number, listOverride?: PhotoRecord[], projectPath?: string | null, projectMeta?: Record<string, PhotoMetaState>) => {
      const beforeDrain = editorStore.getState().photos;
      const targetPath = (listOverride ?? beforeDrain)[idx]?.path;
      if (!targetPath) return;
      // Cancel only a superseded decode, never the manual-tool flush or an import.
      if (loadingSource.current) void window.pixelmaster.cancelRender?.().catch(() => {});
      const change = beginSourceChange();
      let epoch = photoEpoch.current;
      try {
        await change.ready;
        if (!change.isCurrent()) return;
        const livePhotos = editorStore.getState().photos;
        let list = listOverride ?? livePhotos;
        if (listOverride && projectPath === undefined) {
          // Add/remove may have captured this list before queued edits drained. Never merge across projects.
          const byPath = new Map(livePhotos.map((photo) => [photo.path, photo]));
          list = listOverride.map((photo) => byPath.get(photo.path) ?? photo);
        }
        const targetIndex = list.findIndex(photo => photo.path === targetPath);
        const target = list[targetIndex];
        if (!target) { resumeManualTools(); return; }
        if (listOverride) {
          const selected = new Set<number>();
          if (projectPath === undefined) {
            const paths = new Set([...editorStore.getState().selectedPhotoIndices].map(i => livePhotos[i]?.path));
            list.forEach((photo, i) => { if (paths.has(photo.path)) selected.add(i); });
          }
          editorStore.setState({
            photos: list, activeIndex: targetIndex, selectedPhotoIndices: selected,
            ...(projectPath !== undefined && {
              historyByPhoto: {}, desyncedPhotos: {}, commitSeqByPhoto: {}, sourceSha256ByPhoto: {},
              activeProjectPath: projectPath, photoMetaMap: projectMeta ?? {},
            }),
          });
        }
        // Reset zoom/pan only after the old source has been saved.
        setZoom(1);
        setPan({ x: 0, y: 0 });
        const edit = photoEditSnapshot(target);
        const currentDcpPath = dcpProfilePathRef?.current ?? editorStore.getState().dcpProfilePath;
        const restoreProfile = edit.dcpProfilePath !== null || currentDcpPath !== null;
        const restoredMaskUi: CustomMaskUiState = {
          ...edit.customMasks, overlay: false, layersViewOpen: false, armedTool: 'none',
        };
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
        const quickThumb = (thumbnailsRef?.current ?? editorStore.getState().thumbnails)[target.path] ?? null;
        setLoadingThumbUrl(quickThumb);
        setPhotoStage(quickThumb ? 'proxy_visible' : 'idle');
        setAiSummary(null);
        setAiBusy(false);
        setFaceThumbnails({});
        hoverPreviewSeqRef.current += 1;
        setOverlayFrame(null);
        setErrorMsg(null);
        setParams(edit.params);
        setCurves(edit.curves);
        if (localCurvesRef) localCurvesRef.current = edit.localCurves;
        setLocalCurves(edit.localCurves);
        (setCustomMaskUi ?? editorActions.setCustomMaskUi)(restoredMaskUi);
        setDcpProfilePath(edit.dcpProfilePath, false);

        if (!quickThumb && (isRawPhotoPath(target.path) || /\.jpe?g$/i.test(target.path))) {
          void window.pixelmaster.readThumbnail?.(target.path, 1600)?.then((url) => {
            if (epoch === photoEpoch.current && editorStore.getState().photoLoading && url) {
              setLoadingThumbUrl(url);
              setPhotoStage('proxy_visible');
            }
          }).catch(() => {});
        }

        const meta = await runSourceTask(async () => {
          loadingSource.current = true;
          try {
            return await window.pixelmaster.loadPhoto(target.path);
          } finally {
            loadingSource.current = false;
          }
        });
        if (epoch !== photoEpoch.current || !change.isCurrent()) return;
        setActiveMeta(meta);
        editorActions.setPhotoSourceSha256(target.path, meta.sourceSha256 ?? null);
        setAiSummary(meta.aiAnalysis ?? null);
        setPhotoStage(meta.aiAnalysis ? 'analysis_ready' : 'source_ready');
        void refreshDcpProfiles(meta);
        if (restoreProfile) {
          try {
            await runSourceTask(() => window.pixelmaster.setDcpProfile(
              edit.dcpProfilePath, edit.dcpProfilePath ? edit.params.profileAmount ?? 100 : 100,
            ));
            if (epoch !== photoEpoch.current || !change.isCurrent()) return;
            if (edit.dcpProfilePath && window.pixelmaster.getDcpProfileEvidence) {
              const evidence = await window.pixelmaster.getDcpProfileEvidence(edit.dcpProfilePath);
              if (epoch !== photoEpoch.current || !change.isCurrent()) return;
              editorActions.setDcpEvidence(edit.dcpProfilePath, evidence);
            }
          } catch (error) {
            if (epoch !== photoEpoch.current || !change.isCurrent()) return;
            if (!edit.dcpProfilePath || isSdkCancellationError(error) || !window.confirm(
              `无法加载相机配置 ${edit.dcpProfilePath}。\n${String(error)}\n\n是否移除此照片的配置引用并使用内置配置继续打开？`,
            )) throw error;
            await runSourceTask(() => window.pixelmaster.setDcpProfile(null, 100));
            if (epoch !== photoEpoch.current || !change.isCurrent()) return;
            edit.dcpProfilePath = null;
            setDcpProfilePath(null, false);
            setPhotos(photos => photos.map(p => p.path === target.path ? { ...p, dcpProfilePath: null } : p));
          }
          if (epoch !== photoEpoch.current || !change.isCurrent()) return;
        }
        setHistoryByPhoto(prev => prev[target.path] ? prev : {
          ...prev, [target.path]: createInitialHistory({ ...edit, customMasks: restoredMaskUi }),
        });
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
            .liquifyCommand(JSON.stringify(buildLiquifyImportCommand(target.manualLiquify ?? null, edit.params.crop))));
          if (epoch !== photoEpoch.current || !change.isCurrent()) return;
          if (rawL) {
            const st = JSON.parse(rawL);
            setLiquifyStatus({
              active: Boolean(st.active),
              hasFreeze: Boolean(st.hasFreeze),
              canUndo: Boolean(st.canUndo),
              canRedo: Boolean(st.canRedo),
              undoDepth: typeof st.undoDepth === 'number' ? st.undoDepth : 0,
              redoDepth: typeof st.redoDepth === 'number' ? st.redoDepth : 0,
            });
          }
        }
        if (target.manualRepair) {
          const rawR = await runSourceTask(() => window.pixelmaster
            .repairCommand(JSON.stringify(buildRepairImportCommand(target.manualRepair ?? null))));
          if (epoch !== photoEpoch.current || !change.isCurrent()) return;
          if (rawR) {
            const st = JSON.parse(rawR);
            setRepairStatus({
              active: Boolean(st.active),
              count: Number(st.count ?? 0),
              canUndo: Boolean(st.canUndo),
              canRedo: Boolean(st.canRedo),
              undoDepth: typeof st.undoDepth === 'number' ? st.undoDepth : Number(st.count ?? 0),
              redoDepth: typeof st.redoDepth === 'number' ? st.redoDepth : 0,
            });
          }
        }
        if (epoch !== photoEpoch.current || !change.isCurrent()) return;
        editorActions.clearPhotoDesynced(target.path);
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
      setAiBusy,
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
      localCurvesRef,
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
      await projectPersistence.saveNow(latest.activeProjectPath);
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
      setHistoryByPhoto((prev) => {
        const next = { ...prev };
        delete next[removedPath];
        return next;
      });
      editorActions.setPhotoMetaMap((prev) => {
        const next = { ...prev };
        delete next[removedPath];
        return next;
      });
      editorActions.bumpTargetEpochs([removedPath]);
      void window.pixelmaster?.syncPrebakeInvalidate?.([removedPath]).catch(() => {});
      if (nextIdx >= 0) {
        await selectPhoto(nextIdx, nextPhotos);
      } else {
        invalidatePhoto();
        editorStore.setState({ photos: nextPhotos, activeIndex: -1, selectedPhotoIndices: new Set() });
        setDcpProfilePath(null, false);
        setActiveMeta(null);
        setOverlayFrame(null);
        setAiSummary(null);
        setFaceThumbnails({});
        (setCustomMaskUi ?? editorActions.setCustomMaskUi)(createDefaultCustomMaskUiState());
        if (defaultParams) {
          setParams(structuredClone(defaultParams));
          setCurves(defaultCurves());
          setLocalCurves({});
          if (localCurvesRef) localCurvesRef.current = {};
        }
      }
      const latest = editorStore.getState();
      if (latest.activeProjectPath) {
        await projectPersistence.saveNow(latest.activeProjectPath);
        void refreshProjects();
      }
    } catch (err) {
      if (change.isCurrent()) setErrorMsg(String(err));
    }
  };

  const hasAfterFrame = afterFrame !== null;
  // Recipes that require analysis already request it in the native render path.
  const needsAnalysisUi = useEditorStore((s) => s.view === 'workspace' && s.workspaceMode === 'retouch' &&
    (s.tab === 'portrait' || s.tab === 'clothes' ||
      (s.tab === 'aiCreative' && s.editorUi.aiSubjectProtectEnabled) ||
      (s.tab === 'adjust' && s.adjustSubMode === 'local' && s.customMaskUi.areaScope !== 'custom') || s.canvasTool === 'liquify') &&
    !s.aiSummary && !s.aiBusy);
  useEffect(() => {
    const epoch = photoEpoch.current;
    if (
      !needsAnalysisUi ||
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
        if(curParams)scheduleRender(curParams,state.curves,compareModeRef.current,localCurvesRef?.current ?? state.localCurves,!isInteractionActive());
      })
      .catch((error) => {
        if (epoch !== photoEpoch.current) return;
        if (isSdkCancellationError(error)) {
          autoAnalyzedEpochRef.current = -1;
          setAutoAnalysisRetry(value => value + 1);
        } else if (typeof navigator !== 'undefined' && /^Win/i.test(navigator.platform)) {
          setErrorMsg(`AI 自动分析失败：${String(error)}`);
        }
      })
      .finally(() => {
        if (epoch === photoEpoch.current) {
          setAiBusy(false);
        }
      });
  }, [
    needsAnalysisUi,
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
    setErrorMsg,
    localCurvesRef,
    scheduleRender,
  ]);

  const closeInFlightRef = useRef<Promise<{ allowClose: boolean; error?: string }> | null>(null);
  useEffect(() => {
    const onClose = window.pixelmaster?.onCloseRequest;
    const respond = window.pixelmaster?.respondCloseRequest;
    if (!onClose || !respond) return;
    return onClose((requestId) => {
      const runClose = async (): Promise<{ allowClose: boolean; error?: string }> => {
        clearDcpTimer(dcpAmountTimer);
        let toolsFlushed = false;
        try {
          await Promise.all([flushManualTools(), sourceWorkRef.current]);
          toolsFlushed = true;
          const current = editorStore.getState();
          if (current.activeProjectPath) {
            await projectPersistence.saveNow(current.activeProjectPath);
            return { allowClose: true };
          }
          if (projectPersistence.hasUnsavedWorkspaceEdits()) {
            const choice = window.pixelmaster.promptUnsavedCloseDialog
              ? await window.pixelmaster.promptUnsavedCloseDialog()
              : 'cancel';
            if (choice === 'cancel') {
              resumeManualTools();
              return { allowClose: false };
            }
            if (choice === 'save') {
              const projectName = `PixelMaster_${new Date().toISOString().replace(/[:T]/g, '-').slice(0, 16)}`;
              const createdPath = await window.pixelmaster.createProject(projectName);
              const latest = editorStore.getState();
              await projectPersistence.saveNow(createdPath, {
                current: latest.activeIndex,
                photos: latest.photos,
                photoMetaMap: latest.photoMetaMap,
              });
              editorActions.setActiveProjectPath(createdPath);
              projectPersistence.bindProject(createdPath, true);
              return { allowClose: true };
            }
          }
          return { allowClose: true };
        } catch (err) {
          const msg = String(err);
          if (toolsFlushed) resumeManualTools();
          setErrorMsg(`关闭前保存失败: ${msg}`);
          return { allowClose: false, error: msg };
        }
      };
      const pending = closeInFlightRef.current ?? runClose().finally(() => {
        if (closeInFlightRef.current === pending) closeInFlightRef.current = null;
      });
      closeInFlightRef.current = pending;
      void pending.then((result) => respond(requestId, result));
    });
  }, [dcpAmountTimer, flushManualTools, resumeManualTools, setErrorMsg]);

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
