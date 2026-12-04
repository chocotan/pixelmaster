import React, { Suspense, useCallback, useRef, useState } from 'react';
import type {
  AdjustParams,
  AdjustSubMode,
  AiAnalysisSummary,
  BackendInfo,
  CanvasToolMode,
  CurveBank,
  DcpProfileInfo,
  ExportTaskRecord,
  InspectorTab,
  LoadedPhotoInfo,
  PhotoMetaState,
  PhotoRecord,
  PresetItem,
  ProjectSummary,
  WorkspaceMode,
} from './types/editor';
import { pathBasename } from './utils/platform';
import { defaultCurves } from './schema/controls';
import {
  createDefaultCustomMaskUiState,
  serializeCustomMaskDocumentForCrop,
  type CustomMaskUiState,
} from './state/customMasks';
import {
  createInitialHistory,
  pushHistoryStep,
  type EditorHistoryState,
} from './state/history';
import { createDefaultTuringUiState, type TuringUiState } from './state/turingUiState';
import { useTheme } from './state/theme';
import { useRenderPipeline } from './hooks/useRenderPipeline';
import { useManualTools } from './hooks/useManualTools';
import { useAiCreative } from './hooks/useAiCreative';
import { usePhotoSession } from './hooks/usePhotoSession';
import { useLocalMasks } from './hooks/useLocalMasks';
import { useCameraProfilesAndExport } from './hooks/useCameraProfilesAndExport';
import { useProjectsAndPresets } from './hooks/useProjectsAndPresets';
import { useComposition } from './hooks/useComposition';
import { useHistoryAndSync } from './hooks/useHistoryAndSync';
import { TopBar } from './components/TopBar';
import { BottomFilmstrip } from './components/BottomFilmstrip';
import { CanvasViewport } from './components/CanvasViewport';
import { RightInspector } from './components/RightInspector';
import {
  applySyncSettings,
  DEFAULT_SYNC_GROUPS,
  resolveSyncTargetIndices,
  type SyncGroups,
  type SyncScope,
} from './utils/syncSettings';

const ProjectHome = React.lazy(() =>
  import('./components/ProjectHome').then((m) => ({ default: m.ProjectHome })),
);
const BatchExportModal = React.lazy(() =>
  import('./components/BatchExportModal').then((m) => ({ default: m.BatchExportModal })),
);
const SyncSettingsModal = React.lazy(() =>
  import('./components/SyncSettingsModal').then((m) => ({ default: m.SyncSettingsModal })),
);
const LibraryGridOverlay = React.lazy(() =>
  import('./components/LibraryGridOverlay').then((m) => ({ default: m.LibraryGridOverlay })),
);

export const App: React.FC = () => {
  const { resolvedTheme, toggleTheme } = useTheme();
  const [view, setView] = useState<'home' | 'workspace'>('home');
  const [workspaceMode, setWorkspaceMode] = useState<WorkspaceMode>('retouch');
  const [canvasTool, setCanvasTool] = useState<CanvasToolMode>('none');
  const [pointPicking, setPointPicking] = useState(false);
  const [turingUi, setTuringUi] = useState<TuringUiState>(createDefaultTuringUiState);
  const [photoMetaMap, setPhotoMetaMap] = useState<Record<string, PhotoMetaState>>({});
  const [tasks, setTasks] = useState<ExportTaskRecord[]>([]);
  const [backend, setBackend] = useState<BackendInfo | null>(null);
  const [defaultParams, setDefaultParams] = useState<AdjustParams | null>(null);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [activeProjectPath, setActiveProjectPath] = useState<string | null>(null);
  const [photos, setPhotos] = useState<PhotoRecord[]>([]);
  const [activeIndex, setActiveIndex] = useState<number>(-1);
  const [thumbnails, setThumbnails] = useState<Record<string, string>>({});
  const [activeMeta, setActiveMeta] = useState<LoadedPhotoInfo | null>(null);
  const [presets, setPresets] = useState<PresetItem[]>([]);

  const [historyByPhoto, setHistoryByPhoto] = useState<Record<string, EditorHistoryState>>({});
  const [params, setParams] = useState<AdjustParams | null>(null);
  const [curves, setCurves] = useState<CurveBank>(defaultCurves);
  const [localCurves, setLocalCurves] = useState<Record<string, CurveBank>>({});
  const localCurvesRef = useRef(localCurves);
  localCurvesRef.current = localCurves;
  const [dcpProfilePath, setDcpProfilePathState] = useState<string | null>(null);
  const dcpProfilePathRef = useRef<string | null>(null);
  const [dcpProfiles, setDcpProfiles] = useState<DcpProfileInfo[]>([]);
  const [dcpDirs, setDcpDirs] = useState<string[]>([]);
  const [dcpBusy, setDcpBusy] = useState(false);
  const dcpAmountTimer = useRef<number | null>(null);

  const [viewportSize, setViewportSize] = useState({ width: 1280, height: 800 });
  const [overlayFrame, setOverlayFrame] = useState<{
    width: number;
    height: number;
    rgba: Uint8Array;
  } | null>(null);

  const [tab, setTab] = useState<InspectorTab>('adjust');
  const tabRef = useRef<InspectorTab>('adjust');
  tabRef.current = tab;
  const [adjustSubMode, setAdjustSubMode] = useState<AdjustSubMode>('full');
  const [customMaskUi, setCustomMaskUiState] = useState<CustomMaskUiState>(
    createDefaultCustomMaskUiState,
  );
  const customMaskUiRef = useRef<CustomMaskUiState>(customMaskUi);
  const setCustomMaskUi = useCallback(
    (updater: CustomMaskUiState | ((prev: CustomMaskUiState) => CustomMaskUiState)) => {
      const next = typeof updater === 'function' ? updater(customMaskUiRef.current) : updater;
      customMaskUiRef.current = next;
      setCustomMaskUiState(next);
    },
    [],
  );

  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [photoLoading, setPhotoLoading] = useState(false);
  const [loadingThumbUrl, setLoadingThumbUrl] = useState<string | null>(null);
  const thumbnailsRef = useRef(thumbnails);
  thumbnailsRef.current = thumbnails;

  const [aiSummary, setAiSummary] = useState<AiAnalysisSummary | null>(null);
  const [aiBusy, setAiBusy] = useState(false);
  const [faceThumbnails, setFaceThumbnails] = useState<Record<number, string>>({});
  const hoverPreviewSeqRef = useRef(0);
  const runAiRef = useRef<(() => Promise<void>) | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [exportOpen, setExportOpen] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [exportProgress, setExportProgress] = useState('');

  const [syncOpen, setSyncOpen] = useState(false);
  const [syncScope, setSyncScope] = useState<SyncScope>('all');
  const [syncGroups, setSyncGroups] = useState<SyncGroups>(DEFAULT_SYNC_GROUPS);
  const [autoSync, setAutoSync] = useState(false);
  const [selectedPhotoIndices, setSelectedPhotoIndices] = useState<Set<number>>(() => new Set());
  const [toastMsg, setToastMsg] = useState<string | null>(null);
  const toastTimerRef = useRef<number | null>(null);
  const activeIndexRef = useRef(activeIndex);
  activeIndexRef.current = activeIndex;
  const autoSyncRef = useRef(autoSync);
  autoSyncRef.current = autoSync;
  const syncScopeRef = useRef(syncScope);
  syncScopeRef.current = syncScope;
  const syncGroupsRef = useRef(syncGroups);
  syncGroupsRef.current = syncGroups;
  const selectedPhotoIndicesRef = useRef(selectedPhotoIndices);
  selectedPhotoIndicesRef.current = selectedPhotoIndices;

  const activePhoto = photos[activeIndex] ?? null;
  const activeHistory = activePhoto ? historyByPhoto[activePhoto.path] : undefined;

  const showToast = useCallback((msg: string) => {
    setToastMsg(msg);
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
    }
    toastTimerRef.current = window.setTimeout(() => {
      setToastMsg(null);
      toastTimerRef.current = null;
    }, 2800);
  }, []);

  const updateTuringUi = useCallback((patch: Partial<TuringUiState>) => {
    setTuringUi((prev) => ({ ...prev, ...patch }));
  }, []);

  // 1. Core Render Pipeline (WebGL2 live GPU preview + Halide preview + 100% tile pump)
  const {
    afterFrame,
    setAfterFrame,
    beforeFrame,
    setBeforeFrame,
    regionTiles,
    beforeRegionFrame,
    setBeforeRegionFrame,
    regionLoading,
    setRegionLoading,
    liveGpuPreview,
    setLiveGpuPreview,
    originalHist,
    setOriginalHist,
    rendering,
    compareMode,
    compareModeRef,
    photoEpoch,
    nativeReadyEpoch,
    beforeRegionKeyRef,
    wantedBeforeKey,
    paramsRef,
    curvesRef,
    activeMetaRef,
    photoExtent,
    regionViewportInfo,
    regionHighResReady,
    renderQueue,
    comparisonFrames,
    clearRegionTiles,
    invalidateRenderPipeline,
    prepareBeforeFrame,
    scheduleRender,
    switchCompare,
    getDraftMaxEdge,
  } = useRenderPipeline({
    activePhoto,
    activeMeta,
    params,
    curves,
    localCurves,
    backend,
    tab,
    zoom,
    pan,
    viewportSize,
    dcpProfilePathRef,
    localCurvesRef,
    setPhotoLoading,
    setErrorMsg,
  });

  const setDcpProfilePath = useCallback(
    (path: string | null) => {
      dcpProfilePathRef.current = path;
      beforeRegionKeyRef.current = null;
      setBeforeRegionFrame(null);
      setDcpProfilePathState(path);
    },
    [beforeRegionKeyRef, setBeforeRegionFrame],
  );

  // 2. Manual Liquify, Repair/Clone & AI-Remove native bridge
  const {
    liquifyStatus,
    setLiquifyStatus,
    liquifyMeshGrid,
    repairStatus,
    setRepairStatus,
    resetManualToolsState,
    runAiRemoveCmd,
    handleCanvasToolChange,
    handleLiquifyStrokeBegin,
    handleLiquifyDabs,
    handleLiquifyAction,
    handleRepairStroke,
    handleRepairAction,
    handleRemoveClick,
  } = useManualTools({
    activePhoto,
    canvasTool,
    turingUi,
    paramsRef,
    curvesRef,
    compareModeRef,
    localCurvesRef,
    photoEpoch,
    activeIndexRef,
    autoSyncRef,
    syncScopeRef,
    syncGroupsRef,
    selectedPhotoIndicesRef,
    setCanvasTool,
    setPhotos,
    setHistoryByPhoto,
    setAfterFrame,
    setOverlayFrame,
    setLiveGpuPreview,
    setErrorMsg,
    clearRegionTiles,
    getDraftMaxEdge,
    scheduleRender,
  });

  // 3. AI Creative (SAM 2 Object Removal & One-Click Passerby Removal)
  const {
    aiCreativeState,
    clearSelection: handleAiCreativeClearSelection,
    detectPassersby: handleAiDetectPassersby,
    selectMode: handleAiCreativeSelectMode,
    addObjectPoint: handleAiObjectPoint,
    selectObjectBox: handleAiObjectBox,
    eraseObject: handleAiEraseObject,
    togglePasserby: handleAiTogglePasserby,
    selectAllPassersby: handleAiSelectAllPassersby,
    erasePassersby: handleAiErasePassersby,
  } = useAiCreative({
    activePhotoPath: activePhoto?.path ?? null,
    turingUi,
    updateTuringUi,
    runAiRemoveCmd,
  });

  // 4. Photo Session Lifecycle (Bootstrap, Select, Import, Remove, Thumbnail Queue)
  const {
    invalidatePhoto,
    loadThumbnailsQueue,
    refreshDcpProfiles,
    selectPhoto,
    refreshProjects,
    handleOpenPhotos,
    handleOpenFolder,
    handleRemovePhoto,
  } = usePhotoSession({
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
  });

  const commitState = useCallback(
    (nextParams: AdjustParams, nextCurves: CurveBank, commit: boolean, field?: string) => {
      const prevParams = params;
      const cropChanged = prevParams ? nextParams.crop !== prevParams.crop : false;
      const cropOverlayOnlyInCropTab =
        tabRef.current === 'crop' &&
        Boolean(prevParams) &&
        cropChanged &&
        prevParams!.crop.quarterTurns === nextParams.crop.quarterTurns &&
        prevParams!.crop.flipH === nextParams.crop.flipH &&
        prevParams!.crop.flipV === nextParams.crop.flipV &&
        prevParams!.keystoneV === nextParams.keystoneV &&
        prevParams!.keystoneH === nextParams.keystoneH &&
        prevParams!.distortion === nextParams.distortion;
      setParams(nextParams);
      setCurves(nextCurves);
      if (activePhoto) {
        if (commit) {
          setPhotos((prev) => {
            const curItem = prev[activeIndex];
            if (!curItem) return prev;
            const updatedSource: PhotoRecord = {
              ...curItem,
              params: nextParams,
              curves: nextCurves,
            };
            if (!autoSyncRef.current || prev.length <= 1) {
              return prev.map((item, i) => (i === activeIndex ? updatedSource : item));
            }
            const targets = new Set(
              resolveSyncTargetIndices(
                prev.length,
                activeIndex,
                syncScopeRef.current,
                selectedPhotoIndicesRef.current,
              ),
            );
            return prev.map((item, i) =>
              i === activeIndex
                ? updatedSource
                : targets.has(i)
                  ? applySyncSettings(updatedSource, item, syncGroupsRef.current)
                  : item,
            );
          });
          setHistoryByPhoto((prev) => {
            const cur = prev[activePhoto.path] ?? createInitialHistory(nextParams, nextCurves);
            return {
              ...prev,
              [activePhoto.path]: pushHistoryStep(
                cur,
                { label: field ?? '调整', field, params: nextParams, curves: nextCurves },
                true,
              ),
            };
          });
        }
        if (cropOverlayOnlyInCropTab) return;
        if (cropChanged && tabRef.current !== 'crop' && customMaskUiRef.current.active.some(Boolean)) {
          const epoch = photoEpoch.current;
          const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(
            customMaskUiRef.current.document,
            nextParams.crop,
          );
          void window.pixelmaster
            .applyCustomMasks(docJson, cropJson)
            .then(() => {
              if (epoch === photoEpoch.current) {
                void scheduleRender(nextParams, nextCurves, compareMode, localCurvesRef.current, commit);
              }
            })
            .catch(() => {
              if (epoch === photoEpoch.current) {
                void scheduleRender(nextParams, nextCurves, compareMode, localCurvesRef.current, commit);
              }
            });
          return;
        }
        void scheduleRender(nextParams, nextCurves, compareMode, localCurvesRef.current, commit);
      }
    },
    [activePhoto, activeIndex, compareMode, params, scheduleRender, photoEpoch],
  );

  // 4. Local Masks & Custom Mask Geometry
  const {
    handlePreviewAiMaskOverlay,
    handleToggleMaskOverlay,
    handleUpdateCustomMaskUi,
    handleSelectAiScope,
    handleSelectOtherTarget,
    handleCreateCustomSlot,
    handleDeleteCustomSlot,
    handleDeleteCustomComponent,
    handleCommitCanvasMaskGeometry,
    handleCommitDirectGeometry,
    handleMaskColorPick,
    handleLocalFieldChange,
    handleLocalHslChange,
    handleResetLocalRecord,
    handleDeleteAllMasks,
    handleLocalCurveRecordChange,
    handleAdjustSubModeChange,
  } = useLocalMasks({
    activePhoto,
    activeIndex,
    params,
    curves,
    afterFrame,
    aiSummary,
    aiBusy,
    compareMode,
    compareModeRef,
    photoEpoch,
    localCurvesRef,
    customMaskUiRef,
    hoverPreviewSeqRef,
    runAiRef,
    autoSyncRef,
    syncScopeRef,
    syncGroupsRef,
    selectedPhotoIndicesRef,
    setParams,
    setPhotos,
    setLocalCurves,
    setAdjustSubMode,
    setCustomMaskUi,
    setOverlayFrame,
    setErrorMsg,
    commitState,
    scheduleRender,
  });

  // 5. AI Analysis, Face Thumbnails, DCP Camera Profiles & Batch Export
  const {
    handleRunAiAnalysis,
    handleSelectBuiltinProfile,
    handleSelectDcpProfile,
    handleProfileAmountChange,
    handleImportDcpFiles,
    handleAddDcpDir,
    handleRemoveDcpDir,
    handleExport,
  } = useCameraProfilesAndExport({
    activePhoto,
    activeIndex,
    activeMeta,
    photos,
    params,
    curves,
    localCurves,
    afterFrame,
    aiSummary,
    aiBusy,
    faceThumbnails,
    dcpProfilePath,
    compareMode,
    compareModeRef,
    photoEpoch,
    nativeReadyEpoch,
    wantedBeforeKey,
    dcpProfilePathRef,
    dcpAmountTimer,
    localCurvesRef,
    customMaskUiRef,
    runAiRef,
    renderQueue,
    comparisonFrames,
    setParams,
    setPhotos,
    setAiBusy,
    setAiSummary,
    setFaceThumbnails,
    setDcpBusy,
    setDcpProfilePath,
    setOverlayFrame,
    setOriginalHist,
    setExporting,
    setExportProgress,
    setTasks,
    setErrorMsg,
    refreshDcpProfiles,
    commitState,
    scheduleRender,
  });

  // 6. Projects & Presets Management
  const {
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
  } = useProjectsAndPresets({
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
  });

  // 7. Composition (Crop / Rotate / Perspective / Shortcuts)
  const {
    handleTabChange,
    handleResetComposition,
    handleCancelComposition,
    handleConfirmComposition,
    handleAutoStraighten,
    handleAutoPerspective,
  } = useComposition({
    view,
    workspaceMode,
    activePhoto,
    tabRef,
    paramsRef,
    curvesRef,
    activeMetaRef,
    compareModeRef,
    localCurvesRef,
    customMaskUiRef,
    photoEpoch,
    setTab,
    setParams,
    setCanvasTool,
    setErrorMsg,
    updateTuringUi,
    clearRegionTiles,
    handleAiCreativeClearSelection,
    commitState,
    scheduleRender,
    showToast,
  });

  // 8. Unified Undo/Redo History, Batch Sync, Filmstrip Selection, Reset & Global Shortcuts
  const {
    handleUndo,
    handleRedo,
    handleJumpHistory,
    handlePointColorPick,
    handleSyncSelected,
    executeSyncSettings,
    handleFilmstripSelect,
    handleSetPhotoMeta,
    handleResetAll,
  } = useHistoryAndSync({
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
  });

  if (view === 'home') {
    return (
      <Suspense fallback={<div className="h-screen w-screen bg-[#111113]" />}>
        <ProjectHome
          backend={backend}
          theme={resolvedTheme}
          projects={projects}
          thumbnails={thumbnails}
          errorMsg={errorMsg}
          onToggleTheme={toggleTheme}
          onDismissError={() => setErrorMsg(null)}
          onCreateProject={(name) => void handleCreateProject(name)}
          onOpenProject={(projPath) => void handleSelectProject(projPath)}
          onRenameProject={(projPath, newName) => void handleRenameProject(projPath, newName)}
          onDeleteProject={(projPath) => void handleDeleteProject(projPath)}
          onImportPhotosProject={() => void handleImportPhotosProject()}
          onImportFolderProject={() => void handleImportFolderProject()}
        />
      </Suspense>
    );
  }

  return (
    <div className="h-screen w-screen flex flex-col bg-[#111113] text-[#ECECEF] overflow-hidden">
      <TopBar
        backend={backend}
        projectTitle={activePhoto ? pathBasename(activePhoto.path) : '未打开照片'}
        projects={projects}
        activeProjectPath={activeProjectPath}
        workspaceMode={workspaceMode}
        theme={resolvedTheme}
        canUndo={Boolean(activeHistory && activeHistory.cursor > 0)}
        canRedo={Boolean(activeHistory && activeHistory.cursor < activeHistory.steps.length - 1)}
        hasPhoto={Boolean(activePhoto)}
        canSync={Boolean(activePhoto && photos.length > 1)}
        autoSync={autoSync}
        aiBusy={aiBusy}
        exporting={exporting}
        tasks={tasks}
        onGoHome={() => void handleGoHome()}
        onToggleTheme={toggleTheme}
        onWorkspaceModeChange={setWorkspaceMode}
        onSelectProject={(p) => void handleSelectProject(p)}
        onUndo={handleUndo}
        onRedo={handleRedo}
        onOpenSync={handleSyncSelected}
        onResetAll={handleResetAll}
        onOpenExport={() => {
          setExportProgress('');
          setExportOpen(true);
        }}
      />

      {errorMsg && (
        <div className="bg-[#381A22] border-b border-[#803044] px-4 py-1.5 text-xs text-[#F5B0C0] flex justify-between items-center shrink-0">
          <span>{errorMsg}</span>
          <button type="button" onClick={() => setErrorMsg(null)} className="underline ml-4">
            关闭
          </button>
        </div>
      )}

      {workspaceMode === 'library' ? (
        <Suspense fallback={<div className="flex-1 bg-[#111113]" />}>
          <LibraryGridOverlay
            photos={photos}
            activeIndex={activeIndex}
            thumbnails={thumbnails}
            photoMetaMap={photoMetaMap}
            onSelectPhoto={(i) => void selectPhoto(i)}
            onEnterRetouch={(i) => {
              void selectPhoto(i);
              setWorkspaceMode('retouch');
            }}
            onAddPhotos={() => void handleOpenPhotos(true)}
            onAddFolder={() => void handleOpenFolder(true)}
            onRemovePhoto={(i) => void handleRemovePhoto(i)}
            onSetPhotoMeta={handleSetPhotoMeta}
          />
        </Suspense>
      ) : (
        <div className="flex-1 flex min-h-0">
          <CanvasViewport
            afterFrame={afterFrame}
            beforeFrame={beforeFrame}
            regionTiles={regionViewportInfo ? regionTiles : []}
            beforeRegionFrame={regionViewportInfo ? beforeRegionFrame : null}
            overlayFrame={overlayFrame}
            liveGpuPreview={liveGpuPreview}
            compareMode={compareMode}
            activeTab={tab}
            canvasTool={canvasTool}
            pointPicking={pointPicking}
            localModeActive={adjustSubMode === 'local'}
            customMaskUi={customMaskUi}
            crop={
              params?.crop ?? {
                rect: { x: 0, y: 0, width: 1, height: 1 },
                aspect: { kind: 'free' },
                quarterTurns: 0,
                straighten: 0,
                flipH: false,
                flipV: false,
              }
            }
            zoom={zoom}
            pan={pan}
            rendering={rendering}
            photoLoading={photoLoading}
            loadingThumbUrl={loadingThumbUrl}
            regionLoading={regionLoading}
            regionHighResReady={regionHighResReady}
            photoExtent={photoExtent}
            presets={presets}
            turingUi={turingUi}
            onUpdateTuringUi={updateTuringUi}
            onCanvasToolChange={handleCanvasToolChange}
            liquifyStatus={liquifyStatus}
            liquifyMeshGrid={liquifyMeshGrid}
            repairStatus={repairStatus}
            onLiquifyStrokeBegin={handleLiquifyStrokeBegin}
            onLiquifyDabs={handleLiquifyDabs}
            onLiquifyAction={handleLiquifyAction}
            onRepairStroke={handleRepairStroke}
            onRepairAction={handleRepairAction}
            onOpenAiCreativeTab={() => handleTabChange('aiCreative')}
            aiCreativeState={aiCreativeState}
            onAiObjectPoint={(nx, ny, pos) => void handleAiObjectPoint(nx, ny, pos)}
            onAiObjectBox={(box) => void handleAiObjectBox(box)}
            onAiPasserbyToggle={(id) => void handleAiTogglePasserby(id)}
            onCycleCompare={switchCompare}
            onZoomChange={setZoom}
            onZoomFit={() => {
              setZoom(1);
              setPan({ x: 0, y: 0 });
            }}
            onPanChange={setPan}
            onViewportSize={setViewportSize}
            sourceDimensions={
              activeMeta ? { width: activeMeta.width, height: activeMeta.height } : null
            }
            onCropChange={(nextCrop, commit) => {
              if (!params) return;
              commitState({ ...params, crop: nextCrop }, curves, commit, 'crop');
            }}
            onRemoveClick={handleRemoveClick}
            onPointColorPick={(nx, ny) => void handlePointColorPick(nx, ny)}
            onCommitMaskGeometry={handleCommitCanvasMaskGeometry}
            onMaskColorPick={handleMaskColorPick}
            onApplyPreset={(presetPath) => void handleApplyPreset(presetPath)}
            onSavePreset={(name) => void handleSavePreset(name)}
            onDeletePreset={(presetPath) => void handleDeletePreset(presetPath)}
            onAddPhotos={() => void handleOpenPhotos(true)}
            onAddFolder={() => void handleOpenFolder(true)}
          />

          {params && (
            <RightInspector
              tab={tab}
              params={params}
              activeMeta={activeMeta}
              curves={curves}
              localCurves={localCurves}
              frame={afterFrame}
              originalHist={originalHist}
              aiSummary={aiSummary}
              aiBusy={aiBusy}
              faceThumbnails={faceThumbnails}
              hasPhoto={Boolean(activePhoto)}
              pointPicking={pointPicking}
              adjustSubMode={adjustSubMode}
              customMaskUi={customMaskUi}
              history={activeHistory}
              dcpProfilePath={dcpProfilePath}
              dcpProfiles={dcpProfiles}
              dcpDirs={dcpDirs}
              dcpBusy={dcpBusy}
              turingUi={turingUi}
              onAdjustSubModeChange={handleAdjustSubModeChange}
              onPreviewAiMaskOverlay={handlePreviewAiMaskOverlay}
              onUpdateCustomMaskUi={handleUpdateCustomMaskUi}
              onLocalFieldChange={handleLocalFieldChange}
              onLocalHslChange={handleLocalHslChange}
              onResetLocalRecord={handleResetLocalRecord}
              onDeleteAllMasks={handleDeleteAllMasks}
              onSelectAiScope={handleSelectAiScope}
              onSelectOtherTarget={handleSelectOtherTarget}
              onCreateCustomSlot={handleCreateCustomSlot}
              onDeleteCustomSlot={handleDeleteCustomSlot}
              onDeleteCustomComponent={handleDeleteCustomComponent}
              onCommitDirectGeometry={handleCommitDirectGeometry}
              onLocalCurveRecordChange={handleLocalCurveRecordChange}
              onToggleMaskOverlay={handleToggleMaskOverlay}
              onUpdateTuringUi={updateTuringUi}
              onTogglePointPicking={() => setPointPicking((v) => !v)}
              onTabChange={handleTabChange}
              onParamsChange={(next, commit, field) => commitState(next, curves, commit, field)}
              onCurvesChange={(nextCurves, commit) => commitState(params, nextCurves, commit, 'curves')}
              onSelectBuiltinProfile={(id) => void handleSelectBuiltinProfile(id)}
              onSelectDcpProfile={(p) => void handleSelectDcpProfile(p)}
              onProfileAmountChange={handleProfileAmountChange}
              onImportDcpFiles={() => void handleImportDcpFiles()}
              onAddDcpDir={() => void handleAddDcpDir()}
              onRemoveDcpDir={(d) => void handleRemoveDcpDir(d)}
              onRunAiAnalysis={() => void handleRunAiAnalysis()}
              onAutoStraighten={handleAutoStraighten}
              onAutoPerspective={(mode) => void handleAutoPerspective(mode)}
              onResetComposition={handleResetComposition}
              onCancelComposition={handleCancelComposition}
              onConfirmComposition={handleConfirmComposition}
              aiCreativeState={aiCreativeState}
              repairStatus={repairStatus}
              onAiCreativeSelectMode={handleAiCreativeSelectMode}
              onAiCreativeEraseObject={() => void handleAiEraseObject()}
              onAiCreativeClearSelection={handleAiCreativeClearSelection}
              onAiCreativeDetectPassersby={() => void handleAiDetectPassersby()}
              onAiCreativeTogglePasserby={(id) => void handleAiTogglePasserby(id)}
              onAiCreativeSelectAllPassersby={(sel) => void handleAiSelectAllPassersby(sel)}
              onAiCreativeErasePassersby={() => void handleAiErasePassersby()}
              onRepairAction={handleRepairAction}
              onJumpHistory={handleJumpHistory}
              onSavePreset={(name) => void handleSavePreset(name)}
              onSyncSelected={handleSyncSelected}
              onActivateRepairTool={() => setCanvasTool('remove')}
            />
          )}
        </div>
      )}

      <BottomFilmstrip
        photos={photos}
        activeIndex={activeIndex}
        selectedIndices={selectedPhotoIndices}
        autoSync={autoSync}
        thumbnails={thumbnails}
        activeMeta={activeMeta}
        photoMetaMap={photoMetaMap}
        onSelectPhoto={handleFilmstripSelect}
        onOpenSync={handleSyncSelected}
        onAddPhotos={() => void handleOpenPhotos(true)}
        onAddFolder={() => void handleOpenFolder(true)}
        onRemovePhoto={(i) => void handleRemovePhoto(i)}
        onSetPhotoMeta={handleSetPhotoMeta}
      />

      {syncOpen && (
        <Suspense fallback={null}>
          <SyncSettingsModal
            open={syncOpen}
            sourceName={activePhoto ? pathBasename(activePhoto.path) : ''}
            totalPhotos={photos.length}
            activeIndex={activeIndex}
            selectedOtherCount={
              Array.from(selectedPhotoIndices).filter(
                (i) => i !== activeIndex && i >= 0 && i < photos.length,
              ).length
            }
            followingCount={activeIndex >= 0 ? Math.max(0, photos.length - 1 - activeIndex) : 0}
            scope={syncScope}
            groups={syncGroups}
            autoSync={autoSync}
            onScopeChange={setSyncScope}
            onGroupsChange={setSyncGroups}
            onAutoSyncChange={(enabled) => {
              setAutoSync(enabled);
              showToast(
                enabled ? '已开启自动同步：后续修改将自动同步至目标照片' : '已关闭自动同步',
              );
            }}
            onConfirm={executeSyncSettings}
            onClose={() => setSyncOpen(false)}
          />
        </Suspense>
      )}

      {exportOpen && (
        <Suspense fallback={null}>
          <BatchExportModal
            open={exportOpen}
            photoCount={photos.length}
            exporting={exporting}
            progressText={exportProgress}
            onClose={() => setExportOpen(false)}
            onExport={(opts) => void handleExport(opts)}
          />
        </Suspense>
      )}

      {toastMsg && (
        <div className="pointer-events-none fixed bottom-28 left-1/2 -translate-x-1/2 z-50 px-4 py-2 rounded-lg bg-[#1F2428]/95 border border-[#3B424D] shadow-2xl text-xs text-[#ECEFF4]">
          {toastMsg}
        </div>
      )}
    </div>
  );
};
