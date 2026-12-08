import { hasActiveHdr } from '../electron-src/exportTypes';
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
import { editorEventBus } from './state/eventBus';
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
import { createDefaultEditorUiState, type EditorUiState } from './state/editorUiState';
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
  DEFAULT_SYNC_GROUPS,
  type SyncGroups,
  type SyncScope,
} from './utils/syncSettings';
import { updateActivePhotoWithSync } from './state/photoSyncMutation';
import {
  editorActions,
  editorStore,
  useEditorStore,
} from './store/editorStore';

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
  const view = useEditorStore((s) => s.view);
  const workspaceMode = useEditorStore((s) => s.workspaceMode);
  const canvasTool = useEditorStore((s) => s.canvasTool);
  const pointPicking = useEditorStore((s) => s.pointPicking);
  const editorUi = useEditorStore((s) => s.editorUi);
  const photoMetaMap = useEditorStore((s) => s.photoMetaMap);
  const tasks = useEditorStore((s) => s.tasks);
  const backend = useEditorStore((s) => s.backend);
  const defaultParams = useEditorStore((s) => s.defaultParams);
  const projects = useEditorStore((s) => s.projects);
  const activeProjectPath = useEditorStore((s) => s.activeProjectPath);
  const photos = useEditorStore((s) => s.photos);
  const activeIndex = useEditorStore((s) => s.activeIndex);
  const thumbnails = useEditorStore((s) => s.thumbnails);
  const activeMeta = useEditorStore((s) => s.activeMeta);
  const presets = useEditorStore((s) => s.presets);

  const historyByPhoto = useEditorStore((s) => s.historyByPhoto);
  const params = useEditorStore((s) => s.params);
  const curves = useEditorStore((s) => s.curves);
  const localCurves = useEditorStore((s) => s.localCurves);
  const localCurvesRef = useRef(localCurves);
  localCurvesRef.current = localCurves;
  const dcpProfilePath = useEditorStore((s) => s.dcpProfilePath);
  const dcpProfilePathRef = useRef<string | null>(dcpProfilePath);
  dcpProfilePathRef.current = dcpProfilePath;
  const dcpProfiles = useEditorStore((s) => s.dcpProfiles);
  const dcpDirs = useEditorStore((s) => s.dcpDirs);
  const dcpBusy = useEditorStore((s) => s.dcpBusy);
  const dcpAmountTimer = useRef<number | null>(null);

  const [viewportSize, setViewportSize] = useState({ width: 1280, height: 800 });
  const overlayFrame = useEditorStore((s) => s.overlayFrame);

  const tab = useEditorStore((s) => s.tab);
  const tabRef = useRef<InspectorTab>(tab);
  tabRef.current = tab;
  const adjustSubMode = useEditorStore((s) => s.adjustSubMode);
  const customMaskUi = useEditorStore((s) => s.customMaskUi);
  const customMaskUiRef = useRef<CustomMaskUiState>(customMaskUi);
  customMaskUiRef.current = customMaskUi;
  const setCustomMaskUi = useCallback(
    (updater: CustomMaskUiState | ((prev: CustomMaskUiState) => CustomMaskUiState)) => {
      editorActions.setCustomMaskUi(updater);
      customMaskUiRef.current = editorStore.getState().customMaskUi;
    },
    [],
  );

  const zoom = useEditorStore((s) => s.zoom);
  const pan = useEditorStore((s) => s.pan);
  const photoLoading = useEditorStore((s) => s.photoLoading);
  const loadingThumbUrl = useEditorStore((s) => s.loadingThumbUrl);
  const thumbnailsRef = useRef(thumbnails);
  thumbnailsRef.current = thumbnails;

  const aiSummary = useEditorStore((s) => s.aiSummary);
  const aiBusy = useEditorStore((s) => s.aiBusy);
  const faceThumbnails = useEditorStore((s) => s.faceThumbnails);
  const hoverPreviewSeqRef = useRef(0);
  const runAiRef = useRef<(() => Promise<void>) | null>(null);
  const errorMsg = useEditorStore((s) => s.errorMsg);

  const exportOpen = useEditorStore((s) => s.exportOpen);
  const exporting = useEditorStore((s) => s.exporting);
  const exportProgress = useEditorStore((s) => s.exportProgress);

  const syncOpen = useEditorStore((s) => s.syncOpen);
  const syncScope = useEditorStore((s) => s.syncScope);
  const syncGroups = useEditorStore((s) => s.syncGroups);
  const autoSync = useEditorStore((s) => s.autoSync);
  const selectedPhotoIndices = useEditorStore((s) => s.selectedPhotoIndices);
  const toastMsg = useEditorStore((s) => s.toastMsg);
  const toastTimerRef = useRef<number | null>(null);

  const {
    setWorkspaceMode,
    setCanvasTool,
    setPointPicking,
    setPhotos,
    setHistoryByPhoto,
    setParams,
    setCurves,
    setZoom,
    setPan,
    setPhotoLoading,
    setErrorMsg,
    setExportOpen,
    setExportProgress,
    setSyncOpen,
    setSyncScope,
    setSyncGroups,
    setAutoSync,
    setToastMsg,
    updateEditorUi,
  } = editorActions;

  const activePhoto = photos[activeIndex] ?? null;
  const activeHistory = activePhoto ? historyByPhoto[activePhoto.path] : undefined;

  const [toastAction, setToastAction] = useState<{ label: string; onClick: () => void } | null>(null);
  const showToast = useCallback(
    (msg: string, action: { label: string; onClick: () => void } | null = null) => {
      setToastMsg(msg);
      setToastAction(action);
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
      }
      toastTimerRef.current = window.setTimeout(
        () => {
          setToastMsg(null);
          setToastAction(null);
          toastTimerRef.current = null;
        },
        action ? 5200 : 2800,
      );
    },
    [setToastMsg],
  );

  // 1. Core Render Pipeline (WebGL2 live GPU preview + Halide preview + 100% tile pump)
  const {
    afterFrame,
    afterFrameCrop,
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
    invalidateRetouchBlendCache,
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
      editorActions.setDcpProfilePath(path);
    },
    [beforeRegionKeyRef, setBeforeRegionFrame],
  );

  // 2. Manual Liquify, Repair/Clone & AI-Remove native bridge
  const {
    liquifyStatus,
    liquifyMeshGrid,
    repairStatus,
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
    photoEpoch,
    compareModeRef,
    setAfterFrame,
    setLiveGpuPreview,
    invalidateRetouchBlendCache,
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
    brushMaskStroke: handleAiBrushStroke,
    invertMask: handleAiInvertMask,
    clearTargetMask: handleAiClearTargetMask,
    togglePasserby: handleAiTogglePasserby,
    selectAllPassersby: handleAiSelectAllPassersby,
    erasePassersby: handleAiErasePassersby,
    eraseBackStroke: handleAiEraseBackStroke,
    commitSession: handleAiCommitSession,
  } = useAiCreative({
    activePhotoPath: activePhoto?.path ?? null,
    editorUi,
    updateEditorUi,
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
    setDcpProfilePath,
    setCustomMaskUi,
    setAfterFrame,
    setBeforeFrame,
    setBeforeRegionFrame,
    setRegionLoading,
    clearRegionTiles,
    invalidateRenderPipeline,
    resetManualToolsState,
    prepareBeforeFrame,
    scheduleRender,
  });

  const commitState = useCallback(
    (nextParams: AdjustParams, nextCurves: CurveBank, commit: boolean, field?: string) => {
      const s = editorStore.getState();
      const prevParams = s.params;
      const cropChanged = prevParams ? nextParams.crop !== prevParams.crop : false;
      const cropOverlayOnlyInCropTab =
        s.tab === 'crop' &&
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
          const val = field ? (nextParams as unknown as Record<string, unknown>)[field] : undefined;
          editorEventBus.emit({
            type: 'param:committed',
            tab: s.tab,
            field: field ?? 'adjust',
            ...(typeof val === 'number' || typeof val === 'boolean' || typeof val === 'string'
              ? { value: val }
              : {}),
          });
          setPhotos((prev) =>
            updateActivePhotoWithSync(
              prev,
              activeIndex,
              { params: nextParams, curves: nextCurves },
              {
                autoSync: s.autoSync,
                syncScope: s.syncScope,
                syncGroups: s.syncGroups,
                selectedIndices: s.selectedPhotoIndices,
              },
            ),
          );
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
        if (cropChanged && s.tab !== 'crop' && s.customMaskUi.active.some(Boolean)) {
          const epoch = photoEpoch.current;
          const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(
            s.customMaskUi.document,
            nextParams.crop,
          );
          void window.pixelmaster
            .applyCustomMasks(docJson, cropJson)
            .then(() => {
              if (epoch === photoEpoch.current) {
                void scheduleRender(nextParams, nextCurves, compareMode, editorStore.getState().localCurves, commit);
              }
            })
            .catch(() => {
              if (epoch === photoEpoch.current) {
                void scheduleRender(nextParams, nextCurves, compareMode, editorStore.getState().localCurves, commit);
              }
            });
          return;
        }
        void scheduleRender(nextParams, nextCurves, compareMode, s.localCurves, commit);
      }
    },
    [activePhoto, activeIndex, compareMode, scheduleRender, photoEpoch, setParams, setCurves, setPhotos, setHistoryByPhoto],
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
    afterFrame,
    compareMode,
    compareModeRef,
    photoEpoch,
    localCurvesRef,
    customMaskUiRef,
    hoverPreviewSeqRef,
    runAiRef,
    setCustomMaskUi,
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
    handleCancelExportTask,
    handleCancelAllExports,
    handleClearFinishedExports,
  } = useCameraProfilesAndExport({
    afterFrame,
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
    setDcpProfilePath,
    setOriginalHist,
    refreshDcpProfiles,
    commitState,
    scheduleRender,
    showToast,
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
    photoEpoch,
    localCurvesRef,
    setAfterFrame,
    setBeforeFrame,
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
    photoEpoch,
    compareModeRef,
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
    photoEpoch,
    compareMode,
    clearRegionTiles,
    setDcpProfilePath,
    commitState,
    scheduleRender,
    switchCompare,
    selectPhoto,
    showToast,
  });

  if (view === 'home') {
    return (
      <Suspense fallback={<div className="h-screen w-screen bg-pm-surface-0" />}>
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
    <div className="h-screen w-screen flex flex-col bg-pm-surface-0 text-pm-text-1 overflow-hidden">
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
          setExportOpen(true);
        }}
        onCancelExportTask={handleCancelExportTask}
        onCancelAllExports={handleCancelAllExports}
        onClearFinishedExports={handleClearFinishedExports}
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
        <Suspense fallback={<div className="flex-1 bg-pm-surface-0" />}>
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
            afterFrameCrop={afterFrameCrop}
            beforeFrame={beforeFrame}
            regionTiles={regionViewportInfo ? regionTiles : []}
            beforeRegionFrame={regionViewportInfo ? beforeRegionFrame : null}
            liveGpuPreview={liveGpuPreview}
            compareMode={compareMode}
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
            photoExtent={photoExtent}
            onCanvasToolChange={handleCanvasToolChange}
            onLiquifyStrokeBegin={handleLiquifyStrokeBegin}
            onLiquifyDabs={handleLiquifyDabs}
            onLiquifyAction={handleLiquifyAction}
            onRepairStroke={handleRepairStroke}
            onRepairAction={handleRepairAction}
            onOpenAiCreativeTab={() => handleTabChange('aiCreative')}
            aiCreativeState={aiCreativeState}
            onAiObjectPoint={(nx, ny, pos) => void handleAiObjectPoint(nx, ny, pos)}
            onAiObjectBox={(box) => void handleAiObjectBox(box)}
            onAiBrushStroke={(pts, add) => void handleAiBrushStroke(pts, add)}
            onAiEraseBackStroke={(pts, restore) => void handleAiEraseBackStroke(pts, restore)}
            onAiInvertMask={() => void handleAiInvertMask()}
            onAiClearTargetMask={() => void handleAiClearTargetMask()}
            onAiPasserbyToggle={(id) => void handleAiTogglePasserby(id)}
            onCycleCompare={switchCompare}
            onZoomFit={() => {
              setZoom(1);
              setPan({ x: 0, y: 0 });
            }}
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
            onConfirmComposition={handleConfirmComposition}
          />

          {params && (
            <RightInspector
              params={params}
              frame={afterFrame}
              originalHist={originalHist}
              hasPhoto={Boolean(activePhoto)}
              history={activeHistory}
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
              onAiCreativeSelectMode={handleAiCreativeSelectMode}
              onAiCreativeEraseObject={() => void handleAiEraseObject()}
              onAiCreativeClearSelection={handleAiCreativeClearSelection}
              onAiCreativeInvertMask={() => void handleAiInvertMask()}
              onAiCreativeClearTargetMask={() => void handleAiClearTargetMask()}
              onAiCreativeDetectPassersby={() => void handleAiDetectPassersby()}
              onAiCreativeTogglePasserby={(id) => void handleAiTogglePasserby(id)}
              onAiCreativeSelectAllPassersby={(sel) => void handleAiSelectAllPassersby(sel)}
              onAiCreativeErasePassersby={() => void handleAiErasePassersby()}
              onAiCreativeCommitSession={() => {
                void handleAiCommitSession();
                handleTabChange('adjust');
                showToast('已应用智能消除');
              }}
              onAiCreativeCancelSession={() => {
                handleAiCreativeClearSelection();
                handleTabChange('adjust');
              }}
              onRepairAction={handleRepairAction}
              onJumpHistory={handleJumpHistory}
              onSavePreset={(name) => void handleSavePreset(name)}
              onSyncSelected={handleSyncSelected}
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
            activePhotoPath={activePhoto?.path ?? null}
            photoCount={photos.length}
            selectedCount={selectedPhotoIndices.size}
            hdrReady={{
              current: Boolean(params && hasActiveHdr(params)),
              selected: selectedPhotoIndices.size > 0 && [...selectedPhotoIndices].every((index) => {
                const photo = photos[index];
                return Boolean(photo && hasActiveHdr(photo.path === activePhoto?.path && params ? params : photo.params));
              }),
              all: photos.length > 0 && photos.every((photo) =>
                hasActiveHdr(photo.path === activePhoto?.path && params ? params : photo.params)),
            }}
            exporting={exporting}
            progressText={exportProgress}
            tasks={tasks}
            onClose={() => setExportOpen(false)}
            onExport={(opts) => void handleExport(opts)}
          />
        </Suspense>
      )}

      {toastMsg && (
        <div
          className={`${
            toastAction ? 'pointer-events-auto' : 'pointer-events-none'
          } fixed bottom-28 left-1/2 -translate-x-1/2 z-50 px-4 py-2 rounded-lg bg-pm-surface-3/95 border border-pm-border-strong shadow-2xl text-xs text-pm-text-1 flex items-center gap-3`}
        >
          <span>{toastMsg}</span>
          {toastAction && (
            <button
              type="button"
              onClick={() => {
                toastAction.onClick();
                setToastMsg(null);
                setToastAction(null);
              }}
              className="px-2 py-0.5 rounded bg-pm-accent hover:bg-pm-accent-hover text-white font-medium text-[11px]"
            >
              {toastAction.label}
            </button>
          )}
        </div>
      )}
    </div>
  );
};
