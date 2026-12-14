import { useEffect, useRef } from 'react';
import type { AdjustParams, CurveBank, PhotoMetaState, PhotoRecord } from '../types/editor';
import { defaultCurves } from '../schema/controls';
import { createDefaultCustomMaskUiState } from '../state/customMasks';
import { photoEditSnapshot } from '../features/history/photoEditSnapshot';
import { projectPersistence } from '../services/projectPersistence';
import { defaultParamsForPhoto } from '../state/renderHelpers';
import { editorActions, editorStore, useEditorStore } from '../store/editorStore';
import type { SourceChange } from './usePhotoSession';

export interface UseProjectsAndPresetsOptions {
  photoEpoch: React.MutableRefObject<number>;
  localCurvesRef?: React.MutableRefObject<Record<string, CurveBank>>;
  invalidatePhoto: () => number;
  beginSourceChange: () => SourceChange;
  selectPhoto: (idx: number, listOverride?: PhotoRecord[], projectPath?: string | null, projectMeta?: Record<string, PhotoMetaState>) => Promise<void>;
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
  const photoMetaMap = useEditorStore((s) => s.photoMetaMap);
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
  const lastBoundProjectRef = useRef<string | null>(null);
  useEffect(() => {
    if (!activeProjectPath) {
      if (lastBoundProjectRef.current !== null) {
        lastBoundProjectRef.current = null;
        projectPersistence.bindProject(null, true);
      }
      return;
    }
    if (lastBoundProjectRef.current !== activeProjectPath) {
      lastBoundProjectRef.current = activeProjectPath;
      projectPersistence.bindProject(activeProjectPath, true);
      return;
    }
    projectPersistence.scheduleDebouncedSave(activeProjectPath, (err) => setErrorMsg(String(err)), 600);
    return () => projectPersistence.cancelDebounce(activeProjectPath);
  }, [activeProjectPath, activeIndex, photos, photoMetaMap, setErrorMsg]);

  const resetEmptyWorkspace = () => {
    invalidatePhoto();
    projectPersistence.bindProject(null, true);
    setPhotos([]);
    editorStore.setState({
      historyByPhoto: {},
      desyncedPhotos: {},
      commitSeqByPhoto: {},
      sourceSha256ByPhoto: {},
      photoMetaMap: {},
      dcpProfilePath: null,
      selectedPhotoIndices: new Set(),
    });
    setActiveIndex(-1);
    setActiveMeta(null);
    setOverlayFrame(null);
    setAiSummary(null);
    setFaceThumbnails({});
    setCustomMaskUi(createDefaultCustomMaskUiState());
    if (defaultParams) {
      setParams(structuredClone(defaultParams));
      setCurves(defaultCurves());
      if (localCurvesRef) localCurvesRef.current = {};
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
        photos?: Array<Pick<PhotoRecord, 'path'> & Partial<PhotoRecord>>;
        meta?: Record<string, PhotoMetaState>;
      };
      const loadedPhotos: PhotoRecord[] = (parsed.photos ?? []).map((p) => ({
        path: p.path,
        ...photoEditSnapshot({
          ...p,
          params: { ...defaultParams, ...p.params },
          curves: p.curves ?? defaultCurves(),
        }),
        manualLiquify: p.manualLiquify ?? null,
        manualRepair: p.manualRepair ?? null,
      }));
      const loadedMeta: Record<string, PhotoMetaState> = {};
      if (parsed.meta && typeof parsed.meta === 'object') {
        const pathSet = new Set(loadedPhotos.map((p) => p.path));
        for (const [k, v] of Object.entries(parsed.meta)) {
          if (pathSet.has(k) && v && typeof v === 'object') {
            loadedMeta[k] = {
              rating: typeof v.rating === 'number' ? Math.max(0, Math.min(5, Math.round(v.rating))) : 0,
              flag: v.flag === 'picked' || v.flag === 'rejected' ? v.flag : 'pending',
            };
          }
        }
      }
      setView('workspace');
      if (loadedPhotos.length > 0) {
        const idx = Math.max(0, Math.min(loadedPhotos.length - 1, parsed.current ?? 0));
        await selectPhoto(idx, loadedPhotos, projPath, loadedMeta);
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
      await projectPersistence.saveNow(createdPath, { current: 0, photos: initialPhotos });
      if (!change.isCurrent()) return;
      projectPersistence.bindProject(createdPath, true);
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
        const wasDirty = projectPersistence.isProjectDirty(projPath);
        projectPersistence.bindProject(renamedPath, !wasDirty);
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
    const curParams = editorStore.getState().params;
    if (!curParams) return;
    const epoch = photoEpoch.current;
    try {
      const applied = await window.pixelmaster.applyPreset(presetPath, JSON.stringify(curParams));
      if (epoch !== photoEpoch.current) return;
      if (editorStore.getState().dcpProfilePath) {
        await window.pixelmaster.setDcpProfile(null, 100).catch(() => {});
        if (epoch !== photoEpoch.current) return;
        editorActions.setDcpProfilePath(null);
      }
      const nextParams = JSON.parse(applied.paramsJson) as AdjustParams;
      const nextCurves = JSON.parse(applied.curvesJson) as CurveBank;
      commitState(nextParams, nextCurves, true, `应用预设: ${applied.name}`);
    } catch (err) {
      if (epoch === photoEpoch.current) setErrorMsg(String(err));
    }
  };

  const handleSavePreset = async (name: string) => {
    const cur = editorStore.getState();
    if (!cur.params) return;
    try {
      await window.pixelmaster.savePreset(name, JSON.stringify(cur.params), JSON.stringify(cur.curves));
      setPresets(await window.pixelmaster.listPresets());
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const handleDeletePreset = async (presetPath: string) => {
    try {
      await window.pixelmaster.deletePreset(presetPath);
      setPresets(await window.pixelmaster.listPresets());
    } catch (err) {
      setErrorMsg(String(err));
    }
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
