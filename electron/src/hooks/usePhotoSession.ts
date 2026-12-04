import { useCallback, useEffect } from 'react';
import type {
  AdjustParams,
  AiAnalysisSummary,
  BackendInfo,
  CanvasToolMode,
  CurveBank,
  DcpProfileInfo,
  LoadedPhotoInfo,
  PhotoRecord,
  PresetItem,
  ProjectSummary,
  RegionFrame,
  RenderFrame,
} from '../types/editor';
import { defaultCurves } from '../schema/controls';
import {
  createDefaultCustomMaskUiState,
  serializeCustomMaskDocumentForCrop,
  type CustomMaskUiState,
} from '../state/customMasks';
import { createInitialHistory, type EditorHistoryState } from '../state/history';
import { comparisonFrameKey } from '../state/comparisonFrame';
import {
  defaultParamsForPhoto,
  isRawPhotoPath,
  putBoundedThumbnail,
} from '../state/renderHelpers';
import type { LiquifyStatus, RepairStatus } from './useManualTools';

export interface UsePhotoSessionOptions {
  defaultParams: AdjustParams | null;
  photos: PhotoRecord[];
  activeIndex: number;
  activeProjectPath: string | null;
  compareMode: 'none' | 'before' | 'split';
  photoEpoch: React.MutableRefObject<number>;
  nativeReadyEpoch: React.MutableRefObject<number>;
  beforeRegionKeyRef: React.MutableRefObject<string | null>;
  wantedBeforeKey: React.MutableRefObject<string | null>;
  dcpProfilePathRef: React.MutableRefObject<string | null>;
  dcpAmountTimer: React.MutableRefObject<number | null>;
  localCurvesRef: React.MutableRefObject<Record<string, CurveBank>>;
  thumbnailsRef: React.MutableRefObject<Record<string, string>>;
  hoverPreviewSeqRef: React.MutableRefObject<number>;
  setView: React.Dispatch<React.SetStateAction<'home' | 'workspace'>>;
  setBackend: React.Dispatch<React.SetStateAction<BackendInfo | null>>;
  setDefaultParams: React.Dispatch<React.SetStateAction<AdjustParams | null>>;
  setPresets: React.Dispatch<React.SetStateAction<PresetItem[]>>;
  setProjects: React.Dispatch<React.SetStateAction<ProjectSummary[]>>;
  setPhotos: React.Dispatch<React.SetStateAction<PhotoRecord[]>>;
  setActiveIndex: React.Dispatch<React.SetStateAction<number>>;
  setThumbnails: React.Dispatch<React.SetStateAction<Record<string, string>>>;
  setActiveMeta: React.Dispatch<React.SetStateAction<LoadedPhotoInfo | null>>;
  setHistoryByPhoto: React.Dispatch<React.SetStateAction<Record<string, EditorHistoryState>>>;
  setParams: React.Dispatch<React.SetStateAction<AdjustParams | null>>;
  setCurves: React.Dispatch<React.SetStateAction<CurveBank>>;
  setLocalCurves: React.Dispatch<React.SetStateAction<Record<string, CurveBank>>>;
  setDcpDirs: React.Dispatch<React.SetStateAction<string[]>>;
  setDcpProfiles: React.Dispatch<React.SetStateAction<DcpProfileInfo[]>>;
  setDcpProfilePath: (path: string | null) => void;
  setAfterFrame: React.Dispatch<React.SetStateAction<RenderFrame | null>>;
  setBeforeFrame: React.Dispatch<React.SetStateAction<RenderFrame | null>>;
  setBeforeRegionFrame: React.Dispatch<React.SetStateAction<RegionFrame | null>>;
  setRegionLoading: React.Dispatch<React.SetStateAction<boolean>>;
  setPhotoLoading: React.Dispatch<React.SetStateAction<boolean>>;
  setLoadingThumbUrl: React.Dispatch<React.SetStateAction<string | null>>;
  setOverlayFrame: React.Dispatch<
    React.SetStateAction<{ width: number; height: number; rgba: Uint8Array } | null>
  >;
  setAiSummary: React.Dispatch<React.SetStateAction<AiAnalysisSummary | null>>;
  setFaceThumbnails: React.Dispatch<React.SetStateAction<Record<number, string>>>;
  setCanvasTool: React.Dispatch<React.SetStateAction<CanvasToolMode>>;
  setCustomMaskUi: (
    updater: CustomMaskUiState | ((prev: CustomMaskUiState) => CustomMaskUiState),
  ) => void;
  setLiquifyStatus: React.Dispatch<React.SetStateAction<LiquifyStatus>>;
  setRepairStatus: React.Dispatch<React.SetStateAction<RepairStatus>>;
  setErrorMsg: React.Dispatch<React.SetStateAction<string | null>>;
  clearRegionTiles: () => void;
  invalidateRenderPipeline: () => number;
  resetManualToolsState: () => void;
  prepareBeforeFrame: (
    nextParams: AdjustParams,
    epoch: number,
    edge: number,
  ) => Promise<RenderFrame>;
  scheduleRender: (
    nextParams: AdjustParams,
    nextCurves: CurveBank,
    mode: 'none' | 'before' | 'split',
    nextLocalCurves?: Record<string, CurveBank>,
    settled?: boolean,
  ) => void;
}

export function usePhotoSession({
  defaultParams,
  photos,
  activeIndex,
  activeProjectPath,
  compareMode,
  photoEpoch,
  nativeReadyEpoch,
  beforeRegionKeyRef,
  wantedBeforeKey,
  dcpProfilePathRef,
  dcpAmountTimer,
  localCurvesRef,
  thumbnailsRef,
  hoverPreviewSeqRef,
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
  setDcpProfilePath,
  setAfterFrame,
  setBeforeFrame,
  setBeforeRegionFrame,
  setRegionLoading,
  setPhotoLoading,
  setLoadingThumbUrl,
  setOverlayFrame,
  setAiSummary,
  setFaceThumbnails,
  setCanvasTool,
  setCustomMaskUi,
  setLiquifyStatus,
  setRepairStatus,
  setErrorMsg,
  clearRegionTiles,
  invalidateRenderPipeline,
  resetManualToolsState,
  prepareBeforeFrame,
  scheduleRender,
}: UsePhotoSessionOptions) {
  const invalidatePhoto = useCallback(() => {
    const epoch = invalidateRenderPipeline();
    resetManualToolsState();
    setCanvasTool('none');
    setOverlayFrame(null);
    if (dcpAmountTimer.current !== null) {
      window.clearTimeout(dcpAmountTimer.current);
      dcpAmountTimer.current = null;
    }
    return epoch;
  }, [invalidateRenderPipeline, resetManualToolsState, setCanvasTool, setOverlayFrame, dcpAmountTimer]);

  const loadThumbnailsQueue = useCallback(
    (items: PhotoRecord[], maxEdge = 280) => {
      if (items.length === 0) return;
      let cursor = 0;
      const workers = Array.from({ length: Math.min(3, items.length) }, async () => {
        while (cursor < items.length) {
          const item = items[cursor++];
          if (!item || thumbnailsRef.current[item.path]) continue;
          try {
            const url = await window.pixelmaster.readThumbnail(item.path, maxEdge);
            setThumbnails((prev) => putBoundedThumbnail(prev, item.path, url));
          } catch {
            // ignore thumbnail failure
          }
        }
      });
      void Promise.all(workers);
    },
    [thumbnailsRef, setThumbnails],
  );

  useEffect(() => () => {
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

  // Initial app bootstrap
  useEffect(() => {
    const epoch = photoEpoch.current;
    void (async () => {
      try {
        const [defJson, info, presetList, projectList, startupPhoto] = await Promise.all([
          window.pixelmaster.defaultParamsJson(),
          window.pixelmaster.probeBackend(),
          window.pixelmaster.listPresets(),
          window.pixelmaster.listProjects(),
          window.pixelmaster.getStartupPhoto(),
        ]);
        if (epoch !== photoEpoch.current) return;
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

        if (startupPhoto) {
          setView('workspace');
          setPhotoLoading(true);
          const initial: PhotoRecord = {
            path: startupPhoto,
            params: defaultParamsForPhoto(parsed, startupPhoto),
            curves: defaultCurves(),
            localCurves: {},
            dcpProfilePath: null,
          };
          setPhotos([initial]);
          setActiveIndex(0);
          setDcpProfilePath(null);
          if (isRawPhotoPath(startupPhoto)) {
            void window.pixelmaster
              .readThumbnail(startupPhoto, 1600)
              .then((url) => {
                if (epoch === photoEpoch.current) setLoadingThumbUrl(url);
              })
              .catch(() => {});
          }
          const meta = await window.pixelmaster.loadPhoto(startupPhoto);
          if (epoch !== photoEpoch.current) return;
          setActiveMeta(meta);
          setAiSummary(meta.aiAnalysis ?? null);
          void refreshDcpProfiles(meta);
          setHistoryByPhoto({
            [startupPhoto]: createInitialHistory(initial.params, initial.curves),
          });
          nativeReadyEpoch.current = epoch;
          scheduleRender(initial.params, initial.curves, 'none', {});
        }
      } catch (err) {
        if (epoch === photoEpoch.current) setErrorMsg(String(err));
      }
    })();
  }, [
    scheduleRender,
    refreshDcpProfiles,
    setDcpProfilePath,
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
    setHistoryByPhoto,
    setErrorMsg,
  ]);

  const selectPhoto = useCallback(
    async (idx: number, listOverride?: PhotoRecord[]) => {
      const list = listOverride ?? photos;
      const target = list[idx];
      if (!target) return;
      const epoch = invalidatePhoto();
      const nextDcp = target.dcpProfilePath ?? null;
      const restoredMaskUi: CustomMaskUiState = target.customMasks
        ? {
            ...(target.customMasks as CustomMaskUiState),
            overlay: false,
            layersViewOpen: false,
            armedTool: 'none',
          }
        : createDefaultCustomMaskUiState();
      setActiveIndex(idx);
      setActiveMeta(null);
      setAfterFrame(null);
      setPhotoLoading(true);
      setLoadingThumbUrl(null);
      void window.pixelmaster
        .readThumbnail(target.path, 1600)
        .then((url) => {
          if (epoch === photoEpoch.current) setLoadingThumbUrl(url);
        })
        .catch(() => {});
      setAiSummary(null);
      setFaceThumbnails({});
      hoverPreviewSeqRef.current += 1;
      setOverlayFrame(null);
      setBeforeFrame(null);
      clearRegionTiles();
      setBeforeRegionFrame(null);
      setRegionLoading(false);
      beforeRegionKeyRef.current = null;
      setErrorMsg(null);
      setParams(target.params);
      setCurves(target.curves);
      setLocalCurves(target.localCurves ?? {});
      setCustomMaskUi(restoredMaskUi);
      setDcpProfilePath(nextDcp);

      try {
        const meta = await window.pixelmaster.loadPhoto(target.path);
        if (epoch !== photoEpoch.current) return;
        setActiveMeta(meta);
        setAiSummary(meta.aiAnalysis ?? null);
        void refreshDcpProfiles(meta);
        setHistoryByPhoto((prev) =>
          prev[target.path]
            ? prev
            : { ...prev, [target.path]: createInitialHistory(target.params, target.curves) },
        );
        if (nextDcp) {
          await window.pixelmaster.setDcpProfile(nextDcp, target.params.profileAmount ?? 100);
          if (epoch !== photoEpoch.current) return;
        }
        const hasCustomMasks =
          restoredMaskUi.active.some(Boolean) ||
          restoredMaskUi.document.slots.some((s) => s.components.length > 0);
        if (hasCustomMasks) {
          const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(
            restoredMaskUi.document,
            target.params.crop,
          );
          await window.pixelmaster.applyCustomMasks(docJson, cropJson).catch(() => {});
        }
        if (target.manualLiquify) {
          const rawL = await window.pixelmaster
            .liquifyCommand(JSON.stringify({ action: 'importState', state: target.manualLiquify }))
            .catch(() => null);
          if (rawL && epoch === photoEpoch.current) {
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
          const rawR = await window.pixelmaster
            .repairCommand(JSON.stringify({ action: 'importState', state: target.manualRepair }))
            .catch(() => null);
          if (rawR && epoch === photoEpoch.current) {
            const st = JSON.parse(rawR);
            setRepairStatus({
              active: Boolean(st.active),
              count: Number(st.count ?? 0),
              canUndo: Boolean(st.canUndo),
              canRedo: Boolean(st.canRedo),
            });
          }
        }
        if (epoch !== photoEpoch.current) return;
        nativeReadyEpoch.current = epoch;
        if (compareMode !== 'none') {
          const edge = 2560;
          const key = comparisonFrameKey(epoch, target.params, edge, dcpProfilePathRef.current);
          wantedBeforeKey.current = key;
          void prepareBeforeFrame(target.params, epoch, edge).catch((err) => {
            if (epoch === photoEpoch.current && wantedBeforeKey.current === key) {
              setErrorMsg(String(err));
            }
          });
        }
        void scheduleRender(target.params, target.curves, compareMode, target.localCurves ?? {});
      } catch (err) {
        if (epoch === photoEpoch.current) {
          setPhotoLoading(false);
          setErrorMsg(String(err));
        }
      }
    },
    [
      photos,
      compareMode,
      scheduleRender,
      prepareBeforeFrame,
      refreshDcpProfiles,
      invalidatePhoto,
      setCustomMaskUi,
      setDcpProfilePath,
      setActiveIndex,
      setActiveMeta,
      setAfterFrame,
      setPhotoLoading,
      setLoadingThumbUrl,
      setAiSummary,
      setFaceThumbnails,
      setOverlayFrame,
      setBeforeFrame,
      setBeforeRegionFrame,
      setRegionLoading,
      setErrorMsg,
      setParams,
      setCurves,
      setLocalCurves,
      setHistoryByPhoto,
      clearRegionTiles,
      setLiquifyStatus,
      setRepairStatus,
      photoEpoch,
      nativeReadyEpoch,
      beforeRegionKeyRef,
      wantedBeforeKey,
      dcpProfilePathRef,
      hoverPreviewSeqRef,
    ],
  );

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
    if (!defaultParams || !chosen.length) return;
    if (enterWorkspace) setView('workspace');
    const existing = new Set(photos.map((p) => p.path));
    const added: PhotoRecord[] = chosen
      .filter((p) => !existing.has(p))
      .map((p) => ({
        path: p,
        params: defaultParamsForPhoto(defaultParams, p),
        curves: defaultCurves(),
        localCurves: {},
      }));
    const nextPhotos = [...photos, ...added];
    const nextIdx =
      activeIndex < 0 && nextPhotos.length > 0
        ? 0
        : added.length > 0
          ? photos.length
          : activeIndex;
    setPhotos(nextPhotos);

    if (activeProjectPath) {
      await window.pixelmaster
        .saveProject(
          activeProjectPath,
          JSON.stringify({
            version: 2,
            current: nextPhotos.length > 0 ? Math.max(0, nextIdx) : -1,
            photos: nextPhotos,
          }),
        )
        .catch(() => {});
      void refreshProjects();
    }

    if (activeIndex < 0 && nextPhotos.length > 0) {
      await selectPhoto(0, nextPhotos);
    } else if (added.length > 0) {
      await selectPhoto(photos.length, nextPhotos);
    }
    loadThumbnailsQueue(added, 280);
  };

  const handleOpenPhotos = async (enterWorkspace = true) => {
    const chosen = await window.pixelmaster.openPhotosDialog();
    await importPhotoPaths(chosen, enterWorkspace);
  };

  const handleOpenFolder = async (enterWorkspace = true) => {
    const chosen = await window.pixelmaster.openPhotosFolderDialog();
    await importPhotoPaths(chosen, enterWorkspace);
  };

  const handleRemovePhoto = async (idx: number) => {
    const nextPhotos = photos.filter((_, i) => i !== idx);
    let nextIdx = activeIndex;
    if (nextPhotos.length === 0) nextIdx = -1;
    else if (idx === activeIndex) nextIdx = Math.min(idx, nextPhotos.length - 1);
    else if (idx < activeIndex) nextIdx = activeIndex - 1;

    setPhotos(nextPhotos);
    if (activeProjectPath) {
      await window.pixelmaster
        .saveProject(
          activeProjectPath,
          JSON.stringify({ version: 2, current: nextIdx, photos: nextPhotos }),
        )
        .catch(() => {});
      void refreshProjects();
    }

    if (nextIdx >= 0) {
      await selectPhoto(nextIdx, nextPhotos);
    } else {
      invalidatePhoto();
      setActiveIndex(-1);
      setActiveMeta(null);
      setAfterFrame(null);
      setBeforeFrame(null);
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
  };

  return {
    invalidatePhoto,
    loadThumbnailsQueue,
    refreshDcpProfiles,
    selectPhoto,
    refreshProjects,
    handleOpenPhotos,
    handleOpenFolder,
    handleRemovePhoto,
  };
}
