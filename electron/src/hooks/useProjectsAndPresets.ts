import { useEffect } from 'react';
import type {
  AdjustParams,
  AiAnalysisSummary,
  CurveBank,
  LoadedPhotoInfo,
  PhotoRecord,
  PresetItem,
  RenderFrame,
} from '../types/editor';
import { defaultCurves } from '../schema/controls';
import { createDefaultCustomMaskUiState, type CustomMaskUiState } from '../state/customMasks';
import { defaultParamsForPhoto } from '../state/renderHelpers';

export interface UseProjectsAndPresetsOptions {
  defaultParams: AdjustParams | null;
  params: AdjustParams | null;
  curves: CurveBank;
  photos: PhotoRecord[];
  activeIndex: number;
  activeProjectPath: string | null;
  photoEpoch: React.MutableRefObject<number>;
  localCurvesRef: React.MutableRefObject<Record<string, CurveBank>>;
  setView: React.Dispatch<React.SetStateAction<'home' | 'workspace'>>;
  setActiveProjectPath: React.Dispatch<React.SetStateAction<string | null>>;
  setPhotos: React.Dispatch<React.SetStateAction<PhotoRecord[]>>;
  setActiveIndex: React.Dispatch<React.SetStateAction<number>>;
  setActiveMeta: React.Dispatch<React.SetStateAction<LoadedPhotoInfo | null>>;
  setAfterFrame: React.Dispatch<React.SetStateAction<RenderFrame | null>>;
  setBeforeFrame: React.Dispatch<React.SetStateAction<RenderFrame | null>>;
  setOverlayFrame: React.Dispatch<
    React.SetStateAction<{ width: number; height: number; rgba: Uint8Array } | null>
  >;
  setAiSummary: React.Dispatch<React.SetStateAction<AiAnalysisSummary | null>>;
  setFaceThumbnails: React.Dispatch<React.SetStateAction<Record<number, string>>>;
  setParams: React.Dispatch<React.SetStateAction<AdjustParams | null>>;
  setCurves: React.Dispatch<React.SetStateAction<CurveBank>>;
  setLocalCurves: React.Dispatch<React.SetStateAction<Record<string, CurveBank>>>;
  setPresets: React.Dispatch<React.SetStateAction<PresetItem[]>>;
  setCustomMaskUi: (
    updater: CustomMaskUiState | ((prev: CustomMaskUiState) => CustomMaskUiState),
  ) => void;
  setErrorMsg: React.Dispatch<React.SetStateAction<string | null>>;
  invalidatePhoto: () => number;
  selectPhoto: (idx: number, listOverride?: PhotoRecord[]) => Promise<void>;
  loadThumbnailsQueue: (items: PhotoRecord[], maxEdge?: number) => void;
  refreshProjects: () => Promise<void>;
  commitState: (
    nextParams: AdjustParams,
    nextCurves: CurveBank,
    commit: boolean,
    field?: string,
  ) => void;
}

export function useProjectsAndPresets({
  defaultParams,
  params,
  curves,
  photos,
  activeIndex,
  activeProjectPath,
  photoEpoch,
  localCurvesRef,
  setView,
  setActiveProjectPath,
  setPhotos,
  setActiveIndex,
  setActiveMeta,
  setAfterFrame,
  setBeforeFrame,
  setOverlayFrame,
  setAiSummary,
  setFaceThumbnails,
  setParams,
  setCurves,
  setLocalCurves,
  setPresets,
  setCustomMaskUi,
  setErrorMsg,
  invalidatePhoto,
  selectPhoto,
  loadThumbnailsQueue,
  refreshProjects,
  commitState,
}: UseProjectsAndPresetsOptions) {
  useEffect(() => {
    if (!activeProjectPath) return;
    const timer = window.setTimeout(() => {
      void window.pixelmaster
        .saveProject(
          activeProjectPath,
          JSON.stringify({
            version: 2,
            current: photos.length > 0 ? Math.max(0, activeIndex) : -1,
            photos,
          }),
        )
        .catch(() => {});
    }, 600);
    return () => window.clearTimeout(timer);
  }, [activeProjectPath, activeIndex, photos]);

  const resetEmptyWorkspace = () => {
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
      localCurvesRef.current = {};
      setLocalCurves({});
    }
  };

  const handleSelectProject = async (projPath: string) => {
    if (!defaultParams) return;
    try {
      const json = await window.pixelmaster.loadProject(projPath);
      const parsed = JSON.parse(json) as {
        current?: number;
        photos?: Array<{
          path: string;
          params?: AdjustParams;
          curves?: CurveBank;
          localCurves?: Record<string, CurveBank>;
          customMasks?: unknown;
          dcpProfilePath?: string | null;
          manualLiquify?: string | null;
          manualRepair?: string | null;
        }>;
      };
      const loadedPhotos: PhotoRecord[] = (parsed.photos ?? []).map((p) => ({
        path: p.path,
        params: { ...defaultParams, ...(p.params ?? {}) },
        curves: p.curves ?? defaultCurves(),
        localCurves: p.localCurves ?? {},
        customMasks: p.customMasks,
        dcpProfilePath: p.dcpProfilePath ?? null,
        manualLiquify: p.manualLiquify ?? null,
        manualRepair: p.manualRepair ?? null,
      }));
      setActiveProjectPath(projPath);
      setPhotos(loadedPhotos);
      setView('workspace');
      if (loadedPhotos.length > 0) {
        const idx = Math.max(0, Math.min(loadedPhotos.length - 1, parsed.current ?? 0));
        await selectPhoto(idx, loadedPhotos);
        loadThumbnailsQueue(loadedPhotos, 280);
      } else {
        resetEmptyWorkspace();
      }
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const createProjectWithPhotos = async (projectName: string, chosen: string[]) => {
    if (!defaultParams || chosen.length === 0) return;
    try {
      const createdPath = await window.pixelmaster.createProject(projectName);
      const uniquePaths = Array.from(new Set(chosen));
      const initialPhotos: PhotoRecord[] = uniquePaths.map((p) => ({
        path: p,
        params: defaultParamsForPhoto(defaultParams, p),
        curves: defaultCurves(),
        localCurves: {},
      }));
      await window.pixelmaster
        .saveProject(
          createdPath,
          JSON.stringify({ version: 2, current: 0, photos: initialPhotos }),
        )
        .catch(() => {});

      resetEmptyWorkspace();
      setActiveProjectPath(createdPath);
      setPhotos(initialPhotos);
      setView('workspace');

      await selectPhoto(0, initialPhotos);
      loadThumbnailsQueue(initialPhotos, 280);
      await refreshProjects();
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const handleImportPhotosProject = async () => {
    const chosen = await window.pixelmaster.openPhotosDialog();
    if (!chosen.length) return;
    const dirs = chosen.map((p) => p.split(/[/\\]/).slice(0, -1));
    let common = dirs[0] ?? [];
    for (let i = 1; i < dirs.length; i++) {
      let len = 0;
      while (len < common.length && len < dirs[i].length && common[len] === dirs[i][len]) {
        len++;
      }
      common = common.slice(0, len);
    }
    const folderName = common[common.length - 1]?.trim();
    const projectName = folderName || `导入图片_${new Date().toISOString().slice(0, 10)}`;
    await createProjectWithPhotos(projectName, chosen);
  };

  const handleImportFolderProject = async () => {
    const picked = await window.pixelmaster.pickFolderPhotos();
    if (!picked) return;
    if (picked.filePaths.length === 0) {
      setErrorMsg(`文件夹「${picked.folderName}」内未找到支持的图片文件`);
      return;
    }
    await createProjectWithPhotos(picked.folderName, picked.filePaths);
  };

  const handleCreateProject = async (rawName: string) => {
    if (!defaultParams) return;
    try {
      const name = rawName.trim() || `PixelMaster_${new Date().toISOString().slice(0, 10)}`;
      const createdPath = await window.pixelmaster.createProject(name);
      resetEmptyWorkspace();
      setActiveProjectPath(createdPath);
      setPhotos([]);
      setView('workspace');
      await refreshProjects();
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const handleRenameProject = async (projPath: string, nextName: string) => {
    if (!nextName.trim()) return;
    try {
      const renamedPath = await window.pixelmaster.renameProject(projPath, nextName.trim());
      if (activeProjectPath === projPath) {
        setActiveProjectPath(renamedPath);
      }
      await refreshProjects();
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const handleDeleteProject = async (projPath: string) => {
    try {
      await window.pixelmaster.deleteProject(projPath);
      if (activeProjectPath === projPath) {
        invalidatePhoto();
        setActiveProjectPath(null);
        setPhotos([]);
        setActiveIndex(-1);
        setActiveMeta(null);
        setAfterFrame(null);
      }
      await refreshProjects();
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const handleGoHome = async () => {
    if (activeProjectPath) {
      await window.pixelmaster
        .saveProject(
          activeProjectPath,
          JSON.stringify({
            version: 2,
            current: photos.length > 0 ? Math.max(0, activeIndex) : -1,
            photos,
          }),
        )
        .catch(() => {});
    }
    setView('home');
    await refreshProjects();
  };

  const handleApplyPreset = async (presetPath: string) => {
    if (!params) return;
    const epoch = photoEpoch.current;
    try {
      const applied = await window.pixelmaster.applyPreset(presetPath, JSON.stringify(params));
      if (epoch !== photoEpoch.current) return;
      const nextParams = JSON.parse(applied.paramsJson) as AdjustParams;
      const nextCurves = JSON.parse(applied.curvesJson) as CurveBank;
      commitState(nextParams, nextCurves, true, `应用预设: ${applied.name}`);
    } catch (err) {
      if (epoch === photoEpoch.current) setErrorMsg(String(err));
    }
  };

  const handleSavePreset = async (name: string) => {
    if (!params) return;
    try {
      await window.pixelmaster.savePreset(name, JSON.stringify(params), JSON.stringify(curves));
      setPresets(await window.pixelmaster.listPresets());
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const handleDeletePreset = async (presetPath: string) => {
    await window.pixelmaster.deletePreset(presetPath);
    setPresets(await window.pixelmaster.listPresets());
  };

  return {
    handleSelectProject,
    handleImportPhotosProject,
    handleImportFolderProject,
    handleCreateProject,
    handleRenameProject,
    handleDeleteProject,
    handleGoHome,
    handleApplyPreset,
    handleSavePreset,
    handleDeletePreset,
  };
}
