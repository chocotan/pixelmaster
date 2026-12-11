import { useEffect } from 'react';
import type { AdjustParams, CurveBank, PhotoRecord } from '../types/editor';
import { defaultCurves } from '../schema/controls';
import { createDefaultCustomMaskUiState } from '../state/customMasks';
import { defaultParamsForPhoto } from '../state/renderHelpers';
import { editorActions, editorStore, useEditorStore } from '../store/editorStore';
import type { SourceChange } from './usePhotoSession';

export interface UseProjectsAndPresetsOptions {
  photoEpoch: React.MutableRefObject<number>;
  localCurvesRef: React.MutableRefObject<Record<string, CurveBank>>;
  invalidatePhoto: () => number;
  beginSourceChange: () => SourceChange;
  selectPhoto: (idx: number, listOverride?: PhotoRecord[], projectPath?: string | null) => Promise<void>;
  refreshProjects: () => Promise<void>;
  commitState: (
    nextParams: AdjustParams,
    nextCurves: CurveBank,
    commit: boolean,
    field?: string,
  ) => void;
}

export function useProjectsAndPresets({
  photoEpoch,
  localCurvesRef,
  invalidatePhoto,
  beginSourceChange,
  selectPhoto,
  refreshProjects,
  commitState,
}: UseProjectsAndPresetsOptions) {
  const defaultParams = useEditorStore((s) => s.defaultParams);
  const params = useEditorStore((s) => s.params);
  const curves = useEditorStore((s) => s.curves);
  const photos = useEditorStore((s) => s.photos);
  const activeIndex = useEditorStore((s) => s.activeIndex);
  const activeProjectPath = useEditorStore((s) => s.activeProjectPath);
  const {
    setView,
    setActiveProjectPath,
    setPhotos,
    setActiveIndex,
    setActiveMeta,
    setOverlayFrame,
    setAiSummary,
    setFaceThumbnails,
    setParams,
    setCurves,
    setLocalCurves,
    setPresets,
    setCustomMaskUi,
    setErrorMsg,
  } = editorActions;
  useEffect(() => {
    if (!activeProjectPath) return;
    const timer = window.setTimeout(() => {
      const current = editorStore.getState();
      if (current.activeProjectPath !== activeProjectPath) return;
      void window.pixelmaster
        .saveProject(
          activeProjectPath,
          JSON.stringify({ version: 2, current: current.activeIndex, photos: current.photos }),
        )
        .catch((err) => setErrorMsg(String(err)));
    }, 600);
    return () => window.clearTimeout(timer);
  }, [activeProjectPath, activeIndex, photos]);

  const resetEmptyWorkspace = () => {
    invalidatePhoto();
    setPhotos([]);
    setActiveIndex(-1);
    setActiveMeta(null);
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
    const change = beginSourceChange();
    try {
      await change.ready;
      if (!change.isCurrent()) return;
      const json = await window.pixelmaster.loadProject(projPath);
      if (!change.isCurrent()) return;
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
      setView('workspace');
      if (loadedPhotos.length > 0) {
        const idx = Math.max(0, Math.min(loadedPhotos.length - 1, parsed.current ?? 0));
        await selectPhoto(idx, loadedPhotos, projPath);
      } else {
        resetEmptyWorkspace();
        setActiveProjectPath(projPath);
      }
    } catch (err) {
      if (change.isCurrent()) { change.cancel(); setErrorMsg(String(err)); }
    }
  };

  const createProjectWithPhotos = async (projectName: string, chosen: string[]) => {
    if (!defaultParams || chosen.length === 0) return;
    const change = beginSourceChange();
    try {
      await change.ready;
      if (!change.isCurrent()) return;
      const createdPath = await window.pixelmaster.createProject(projectName);
      if (!change.isCurrent()) return;
      const uniquePaths = Array.from(new Set(chosen));
      const initialPhotos: PhotoRecord[] = uniquePaths.map((p) => ({
        path: p,
        params: defaultParamsForPhoto(defaultParams, p),
        curves: defaultCurves(),
        localCurves: {},
      }));
      await window.pixelmaster.saveProject(createdPath, JSON.stringify({ version: 2, current: 0, photos: initialPhotos }));
      if (!change.isCurrent()) return;
      setView('workspace');
      await selectPhoto(0, initialPhotos, createdPath);
      await refreshProjects();
    } catch (err) {
      if (change.isCurrent()) { change.cancel(); setErrorMsg(String(err)); }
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
    const change = beginSourceChange();
    try {
      await change.ready;
      if (!change.isCurrent()) return;
      const name = rawName.trim() || `PixelMaster_${new Date().toISOString().slice(0, 10)}`;
      const createdPath = await window.pixelmaster.createProject(name);
      if (!change.isCurrent()) return;
      resetEmptyWorkspace();
      setActiveProjectPath(createdPath);
      setView('workspace');
      await refreshProjects();
    } catch (err) {
      if (change.isCurrent()) { change.cancel(); setErrorMsg(String(err)); }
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
    const change = editorStore.getState().activeProjectPath === projPath ? beginSourceChange() : null;
    try {
      if (change) { await change.ready; if (!change.isCurrent()) return; }
      await window.pixelmaster.deleteProject(projPath);
      if (change?.isCurrent() && editorStore.getState().activeProjectPath === projPath) {
        resetEmptyWorkspace();
        setActiveProjectPath(null);
      }
      await refreshProjects();
    } catch (err) {
      if (!change || change.isCurrent()) { change?.cancel(); setErrorMsg(String(err)); }
    }
  };

  const handleGoHome = async () => {
    const change = beginSourceChange();
    try {
      await change.ready;
      if (!change.isCurrent()) return;
      invalidatePhoto();
      setView('home');
      await refreshProjects();
    } catch (err) {
      if (change.isCurrent()) { change.cancel(); setErrorMsg(String(err)); }
    }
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
