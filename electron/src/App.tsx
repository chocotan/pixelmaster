import { WorkspaceDialogs } from "./features/workspace/WorkspaceDialogs";
import React, { Suspense, useCallback, useEffect, useRef, useState } from 'react';
import { pathBasename } from './utils/platform';
import { useCommitState } from './features/history/useCommitState';
import { canReachHistoryCursor, nativeDepthsFromStatus } from './state/history';
import { useTheme } from './state/theme';
import { useRenderPipeline } from './hooks/useRenderPipeline';
import { useManualTools } from './hooks/useManualTools';
import { useAiCreative } from './hooks/useAiCreative';
import { usePhotoSession } from './hooks/usePhotoSession';
import { useWorkspaceBackground } from "./features/workspace/useWorkspaceBackground";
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
  editorActions,
  editorStore,
  useEditorStore,
} from './store/editorStore';

const ProjectHome = React.lazy(() =>
  import('./components/ProjectHome').then((m) => ({ default: m.ProjectHome })),
);
const LibraryGridOverlay = React.lazy(() =>
  import('./components/LibraryGridOverlay').then((m) => ({ default: m.LibraryGridOverlay })),
);

export const App: React.FC = () => {
  const { resolvedTheme, toggleTheme } = useTheme();
  const view = useEditorStore((s) => s.view);
  const workspaceMode = useEditorStore((s) => s.workspaceMode);
  const editorUi = useEditorStore((s) => s.editorUi);
  const photoMetaMap = useEditorStore((s) => s.photoMetaMap);
  const tasks = useEditorStore((s) => s.tasks);
  const backend = useEditorStore((s) => s.backend);
  const projects = useEditorStore((s) => s.projects);
  const activeProjectPath = useEditorStore((s) => s.activeProjectPath);
  const photos = useEditorStore((s) => s.photos);
  const activeIndex = useEditorStore((s) => s.activeIndex);
  const thumbnails = useEditorStore((s) => s.thumbnails);
  const activeMeta = useEditorStore((s) => s.activeMeta);

  const historyByPhoto = useEditorStore((s) => s.historyByPhoto);
  const desyncedPhotos = useEditorStore((s) => s.desyncedPhotos);
  const liquifyStatus = useEditorStore((s) => s.liquifyStatus);
  const repairStatus = useEditorStore((s) => s.repairStatus);
  const params = useEditorStore((s) => s.params);
  const curves = useEditorStore((s) => s.curves);
  const localCurves = useEditorStore((s) => s.localCurves);
  const dcpAmountTimer = useRef<number | null>(null);

  const [viewportSize, setViewportSize] = useState({ width: 1280, height: 800 });

  const tab = useEditorStore((s) => s.tab);
  const photoStage = useEditorStore((s) => s.photoStage);
  const prepSnapshot = useEditorStore((s) => s.prepSnapshot);

  const aiBusy = useEditorStore((s) => s.aiBusy);
  const hoverPreviewSeqRef = useRef(0);
  const runAiRef = useRef<(() => Promise<void>) | null>(null);
  const errorMsg = useEditorStore((s) => s.errorMsg);

  const exporting = useEditorStore((s) => s.exporting);

  const autoSync = useEditorStore((s) => s.autoSync);
  const selectedPhotoIndices = useEditorStore((s) => s.selectedPhotoIndices);
  const toastMsg = useEditorStore((s) => s.toastMsg);
  const toastTimerRef = useRef<number | null>(null);

  const {
    setWorkspaceMode,
    setZoom,
    setPan,
    setPhotoLoading,
    setErrorMsg,
    setExportOpen,
    setToastMsg,
    updateEditorUi,
  } = editorActions;

  const activePhoto = photos[activeIndex] ?? null;
  const activeHistory = activePhoto ? historyByPhoto[activePhoto.path] : undefined;
  const activeDesyncedReason = activePhoto ? desyncedPhotos[activePhoto.path] : undefined;
  const nativeHistoryDepths = nativeDepthsFromStatus(liquifyStatus, repairStatus);
  const canUndoHistory = Boolean(
    !activeDesyncedReason &&
    activeHistory &&
    activeHistory.cursor > 0 &&
    canReachHistoryCursor(activeHistory, activeHistory.cursor - 1, nativeHistoryDepths),
  );
  const canRedoHistory = Boolean(
    !activeDesyncedReason &&
    activeHistory &&
    activeHistory.cursor < activeHistory.steps.length - 1 &&
    canReachHistoryCursor(activeHistory, activeHistory.cursor + 1, nativeHistoryDepths),
  );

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

  // 1. Core Render Pipeline (AtomicPresenter + ViewportController + WebGL2)
  const {
    presenter,
    afterFrame,
    targetVersion,
    getOverlayVersion,
    invalidateRecipeCaches,
    globalHist,
    originalHist,
    setOriginalHist,
    rendering,
    basePaintEpoch,
    compareMode,
    compareModeRef,
    photoEpoch,
    nativeReadyEpoch,
    recipeRevisionRef,
    paramsRef,
    photoExtent,
    markNativeReady,
    invalidateRenderPipeline,
    prepareBeforeFrame,
    scheduleRender,
    switchCompare,
  } = useRenderPipeline({
    activePhoto,
    activeMeta,
    params,
    curves,
    localCurves,
    backend,
    tab,
    viewportSize,
    setPhotoLoading,
    setErrorMsg,
  });

  const setDcpProfilePath = useCallback(
    (path: string | null, invalidate = true) => {
      if (invalidate) invalidateRecipeCaches();
      editorActions.setDcpProfilePath(path);
    },
    [invalidateRecipeCaches],
  );

  // 2. Manual Liquify, Repair/Clone & AI-Remove native bridge
  const stepRepairHistoryRef = useRef<((dir: 'undo' | 'redo') => void) | null>(null);
  const {
    liquifyDeltaGrid,
    pendingRepairStroke,
    resetManualToolsState,
    flushManualTools,
    resumeManualTools,
    runPhotoEdit,
    enqueueWriteBarrier,
    hasPendingBarrier,
    runAiRemoveCmd,
    handleCanvasToolChange,
    handleLiquifyStrokeBegin,
    handleLiquifyDabs,
    handleLiquifyAction,
    handleRepairStroke,
    handleRepairAction,
  } = useManualTools({
    photoEpoch,
    compareModeRef,
    getOverlayVersion,
    invalidateRecipeCaches,
    stepRepairHistoryRef,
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

  // 4. Photo Session Lifecycle (Bootstrap, Select, Import, Remove)
  const {
    invalidatePhoto,
    beginSourceChange,
    refreshDcpProfiles,
    selectPhoto,
    refreshProjects,
    handleOpenPhotos,
    handleOpenFolder,
    handleRemovePhoto,
  } = usePhotoSession({
    afterFrame,
    paramsRef,
    invalidateRecipeCaches,
    rendering,
    compareModeRef,
    photoEpoch,
    nativeReadyEpoch,
    dcpAmountTimer,
    hoverPreviewSeqRef,
    setDcpProfilePath,
    markNativeReady,
    invalidateRenderPipeline,
    resetManualToolsState,
    flushManualTools,
    resumeManualTools,
    prepareBeforeFrame,
    scheduleRender,
  });

  const { handleFilmstripVisiblePaths, handleLibraryVisiblePaths } = useWorkspaceBackground({
    epoch: photoEpoch.current, path: activePhoto?.path, hasFrame: afterFrame !== null,
    basePaintEpoch,
  });

  const commitState = useCommitState({
    photoEpoch,
    recipeRevisionRef,
    compareMode,
    runPhotoEdit,
    hasPendingBarrier,
    scheduleRender,
  });

  // 4. Local Masks & Custom Mask Geometry
  const {
    handlePreviewAiMaskOverlay,
    handlePreviewCustomMaskOverlay,
    handleToggleMaskOverlay,
    handleUpdateCustomMaskUi,
    handleSelectAiScope,
    handleSelectOtherTarget,
    handleCreateCustomSlot,
    handleDeleteCustomSlot,
    handleDeleteCustomComponent,
    handleUpdateCustomComponent,
    handleDuplicateCustomSlot,
    handleConvertAiToCustom,
    handleRenameCustomSlot,
    handleCommitCanvasMaskGeometries,
    handleCommitDirectGeometry,
    handleMaskColorPick,
    handleLocalFieldChange,
    handleLocalFieldsReset,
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
    getOverlayVersion,
    hoverPreviewSeqRef,
    runAiRef,
    runPhotoEdit,
    hasPendingBarrier,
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
    paramsRef,
    invalidateRecipeCaches,
    compareMode,
    compareModeRef,
    photoEpoch,
    nativeReadyEpoch,
    dcpAmountTimer,
    runAiRef,
    runPhotoEdit,
    enqueueWriteBarrier,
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
    invalidatePhoto,
    beginSourceChange,
    selectPhoto,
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
    handleAiCreativeClearSelection,
    onCanvasToolChange: handleCanvasToolChange,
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
    nativeReadyEpoch,
    viewportSize,
    runPhotoEdit,
    enqueueWriteBarrier,
    dcpAmountTimer,
    invalidateRecipeCaches,
    compareMode,
    setDcpProfilePath,
    commitState,
    scheduleRender,
    switchCompare,
    selectPhoto,
    showToast,
  });
  stepRepairHistoryRef.current = (dir) => {
    if (dir === 'undo') handleUndo();
    else handleRedo();
  };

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
        canUndo={canUndoHistory}
        canRedo={canRedoHistory}
        hasPhoto={Boolean(activePhoto)}
        canSync={Boolean(activePhoto && photos.length > 1)}
        autoSync={autoSync}
        aiBusy={aiBusy}
        exporting={exporting}
        tasks={tasks}
        photoCount={photos.length}
        photoStage={photoStage}
        prepSnapshot={prepSnapshot}
        onPrepareProject={() => {
          const s = editorStore.getState();
          if (s.photos.length === 0) return;
          void window.pixelmaster
            ?.prepStartProject?.({
              projectEpoch: s.projectEpoch,
              photoPaths: s.photos.map((p) => p.path),
              includeAnalysis: true,
            })
            ?.catch?.(() => {});
        }}
        onCancelPrepareProject={() => {
          void window.pixelmaster?.prepCancelProject?.()?.catch?.(() => {});
        }}
        onGoHome={() => void handleGoHome()}
        onToggleTheme={toggleTheme}
        onWorkspaceModeChange={(mode) => {
          setWorkspaceMode(mode);
          if (mode === 'retouch') {
            const s = editorStore.getState();
            const target = s.photos[s.activeIndex];
            if (target && s.activeMeta?.path !== target.path) {
              void selectPhoto(s.activeIndex);
            }
          }
        }}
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
          <div className="flex items-center gap-3 ml-4 shrink-0">
            {activeDesyncedReason && activeIndex >= 0 && (
              <button
                type="button"
                onClick={() => void selectPhoto(activeIndex)}
                className="px-2 py-0.5 rounded bg-pm-accent hover:bg-pm-accent-hover text-white font-medium"
              >
                重新加载照片
              </button>
            )}
            <button type="button" onClick={() => setErrorMsg(null)} className="underline">
              关闭
            </button>
          </div>
        </div>
      )}

      {workspaceMode === 'library' ? (
        <Suspense fallback={<div className="flex-1 bg-pm-surface-0" />}>
          <LibraryGridOverlay
            photos={photos}
            activeIndex={activeIndex}
            selectedIndices={selectedPhotoIndices}
            thumbnails={thumbnails}
            photoMetaMap={photoMetaMap}
            onSelectPhoto={(i, mods) => {
              if (mods?.ctrlKey || mods?.shiftKey) {
                handleFilmstripSelect(i, mods);
              } else {
                editorActions.setSelectedPhotoIndices(new Set());
                editorActions.setActiveIndex(i);
              }
            }}
            onEnterRetouch={(i) => {
              setWorkspaceMode('retouch');
              void selectPhoto(i);
            }}
            onAddPhotos={() => void handleOpenPhotos(true)}
            onAddFolder={() => void handleOpenFolder(true)}
            onRemovePhoto={(i) => void handleRemovePhoto(i)}
            onSetPhotoMeta={handleSetPhotoMeta}
            onVisiblePathsChange={handleLibraryVisiblePaths}
          />
        </Suspense>
      ) : (
        <div className="flex-1 flex min-h-0">
          <CanvasViewport
            presenter={presenter}
            afterFrame={afterFrame}
            targetVersion={targetVersion}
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
            pendingRepairStroke={pendingRepairStroke}
            liquifyDeltaGrid={liquifyDeltaGrid}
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
            onPointColorPick={(nx, ny) => void handlePointColorPick(nx, ny)}
            onCommitMaskGeometries={handleCommitCanvasMaskGeometries}
            onUpdateCustomComponent={handleUpdateCustomComponent}
            onUpdateCustomMaskUi={handleUpdateCustomMaskUi}
            onDeleteCustomComponent={handleDeleteCustomComponent}
            onToggleMaskOverlay={handleToggleMaskOverlay}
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
              globalHist={globalHist}
              originalHist={originalHist}
              hasPhoto={Boolean(activePhoto)}
              history={activeHistory}
              onAdjustSubModeChange={handleAdjustSubModeChange}
              onPreviewAiMaskOverlay={handlePreviewAiMaskOverlay}
              onPreviewCustomMaskOverlay={handlePreviewCustomMaskOverlay}
              onUpdateCustomMaskUi={handleUpdateCustomMaskUi}
              onLocalFieldChange={handleLocalFieldChange}
              onLocalFieldsReset={handleLocalFieldsReset}
              onLocalHslChange={handleLocalHslChange}
              onResetLocalRecord={handleResetLocalRecord}
              onDeleteAllMasks={handleDeleteAllMasks}
              onSelectAiScope={handleSelectAiScope}
              onSelectOtherTarget={handleSelectOtherTarget}
              onCreateCustomSlot={handleCreateCustomSlot}
              onDeleteCustomSlot={handleDeleteCustomSlot}
              onDeleteCustomComponent={handleDeleteCustomComponent}
              onUpdateCustomComponent={handleUpdateCustomComponent}
              onDuplicateCustomSlot={handleDuplicateCustomSlot}
              onConvertAiToCustom={handleConvertAiToCustom}
              onRenameCustomSlot={handleRenameCustomSlot}
              onCommitDirectGeometry={handleCommitDirectGeometry}
              onLocalCurveRecordChange={handleLocalCurveRecordChange}
              onToggleMaskOverlay={handleToggleMaskOverlay}
              onTabChange={handleTabChange}
              onParamsChange={(next, commit, field) => commitState(next, editorStore.getState().curves, commit, field)}
              onCurvesChange={(nextCurves, commit) => {
                const liveParams = editorStore.getState().params;
                if (liveParams) commitState(liveParams, nextCurves, commit, 'curves');
              }}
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
              onCanvasToolChange={handleCanvasToolChange}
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
        onVisiblePathsChange={handleFilmstripVisiblePaths}
      />

      <WorkspaceDialogs executeSyncSettings={executeSyncSettings} handleExport={handleExport} showToast={showToast} />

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
