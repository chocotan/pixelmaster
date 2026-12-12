import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { FolderOpen, ImagePlus, Sparkles } from 'lucide-react';
import type { RenderVersion } from '../../electron-src/renderProtocol';
import type {
  AiCreativeRuntimeState,
  CanvasToolMode,
  CropSettings,
  RenderFrame,
} from '../types/editor';
import type {
  CustomMaskComponent,
  CustomMaskGeometry,
  CustomMaskOperation,
  CustomMaskUiState,
} from '../state/customMasks';
import type { PersistMaskOptions } from '../hooks/useLocalMasks';
import { THEME_CHANGE_EVENT } from '../state/theme';
import type { LiquifyAction } from '../hooks/useManualTools';
import { beginInteraction, interactionPhotoEpoch, isTracePending, markInteraction, markTraceUiPaint, visualTraceId } from '../state/interactionTrace';
import type { RepairStrokePayload } from '../services/nativeClient';
import { editorActions, useEditorStore } from '../store/editorStore';
import type { AtomicPresenter, TextureSlotState } from '../viewport/AtomicPresenter';
import { croppedCanvasSize, uncroppedCanvasSize } from '../viewport/viewMath';
import { CropOverlay } from './canvas/CropOverlay';
import { AiCreativeOverlay } from './canvas/AiCreativeOverlay';
import { LiveLiquifyCanvasOverlay } from './canvas/LiveLiquifyCanvasOverlay';
import { MaskAndBrushOverlay } from './canvas/MaskAndBrushOverlay';
import {
  BottomCompareButton,
  BottomZoomPill,
  TopLeftToolbars,
  TopRightPresets,
} from './canvas/FloatingToolbars';
import { useCanvasInteractions } from './canvas/useCanvasInteractions';
import { createPresentationAck } from './canvas/presentationAck';
import {
  drawPresentedSnapshot,
  disposeViewportGl,
  type ClonePreviewParams,
  type GlState,
  type LiveGpuColorDelta,
  type LiveGpuWarpGrid,
} from './canvas/webglRenderer';
export type { LiveGpuColorDelta, LiveGpuWarpGrid };

interface CanvasViewportProps {
  presenter: AtomicPresenter;
  afterFrame: RenderFrame | null;
  beforeFrame: RenderFrame | null;
  targetVersion?: RenderVersion;
  compareMode: 'none' | 'before' | 'split';
  crop: CropSettings;
  photoExtent?: { width: number; height: number } | null;
  onCanvasToolChange: (tool: CanvasToolMode) => void;
  onCycleCompare: (mode: 'none' | 'before' | 'split') => void;
  onZoomFit: () => void;
  onViewportSize?: (size: { width: number; height: number }) => void;
  sourceDimensions?: { width: number; height: number } | null;
  onCropChange: (nextCrop: CropSettings, commit: boolean) => void;
  onOpenAiCreativeTab?: () => void;
  aiCreativeState?: AiCreativeRuntimeState;
  onAiObjectPoint?: (nx: number, ny: number, positive: boolean) => void;
  onAiObjectBox?: (box: [number, number, number, number]) => void;
  onAiBrushStroke?: (points: Array<[number, number]>, add: boolean) => void;
  onAiEraseBackStroke?: (points: Array<[number, number]>, restore: boolean) => void;
  onAiInvertMask?: () => void;
  onAiClearTargetMask?: () => void;
  onAiPasserbyToggle?: (id: number) => void;
  onRemoveClick: (nx: number, ny: number) => void;
  onLiquifyStrokeBegin?: () => void;
  onLiquifyDabs?: (
    dabs: Array<{
      mode: 'push' | 'pushLeft' | 'reconstruct' | 'smooth' | 'twirl' | 'pucker' | 'bloat' | 'freeze' | 'thaw';
      x: number;
      y: number;
      dx: number;
      dy: number;
      radius: number;
      pressure: number;
      rate: number;
      direction: number;
      pinEdges: boolean;
    }>,
    interactive: boolean,
  ) => void;
  onLiquifyAction?: (action: LiquifyAction, arg?: boolean | number) => void;
  onRepairStroke?: (stroke: {
    mode: 'spot' | 'patch' | 'stamp';
    blendMode: 'normal' | 'multiply' | 'screen' | 'darken' | 'lighten';
    points: Array<[number, number]>;
    radius: number;
    feather: number;
    opacity: number;
    sourceOffset?: [number, number];
  }) => void;
  onRepairAction?: (action: 'undo' | 'redo' | 'clear') => void;
  pendingRepairStroke?: RepairStrokePayload | null;
  liquifyDeltaGrid?: LiveGpuWarpGrid | null;
  onPointColorPick: (nx: number, ny: number) => void;
  onCommitMaskGeometry: (geometry: CustomMaskGeometry) => void;
  onCommitMaskGeometries?: (geometries: CustomMaskGeometry[], operationOverride?: CustomMaskOperation) => void;
  onUpdateCustomComponent?: (
    slotIdx: number,
    compIdx: number,
    updater: (comp: CustomMaskComponent) => CustomMaskComponent,
    commit?: boolean,
  ) => void;
  onUpdateCustomMaskUi?: (
    updater: (prev: CustomMaskUiState) => CustomMaskUiState,
    applyToEngine?: boolean,
    persistOpts?: PersistMaskOptions,
  ) => void;
  onDeleteCustomComponent?: (slotIdx: number, compIdx: number) => void;
  onToggleMaskOverlay?: (show: boolean) => void;
  onMaskColorPick: (nx: number, ny: number) => void;
  onApplyPreset: (presetPath: string) => void;
  onSavePreset: (name: string) => void;
  onDeletePreset: (presetPath: string) => void;
  onAddPhotos: () => void;
  onAddFolder: () => void;
  onConfirmComposition?: () => void;
}

export const CanvasViewport: React.FC<CanvasViewportProps> = ({
  presenter,
  afterFrame,
  beforeFrame,
  targetVersion,
  compareMode,
  crop,
  photoExtent = null,
  onCanvasToolChange,
  onCycleCompare,
  onZoomFit,
  onViewportSize,
  sourceDimensions = null,
  onCropChange,
  onOpenAiCreativeTab,
  aiCreativeState,
  onAiObjectPoint,
  onAiObjectBox,
  onAiBrushStroke,
  onAiEraseBackStroke,
  onAiInvertMask,
  onAiClearTargetMask,
  onAiPasserbyToggle,
  onRemoveClick,
  onLiquifyStrokeBegin,
  onLiquifyDabs,
  onLiquifyAction,
  onRepairStroke,
  onRepairAction,
  pendingRepairStroke = null,
  liquifyDeltaGrid = null,
  onPointColorPick,
  onCommitMaskGeometry,
  onCommitMaskGeometries,
  onUpdateCustomComponent,
  onUpdateCustomMaskUi,
  onDeleteCustomComponent,
  onToggleMaskOverlay,
  onMaskColorPick,
  onApplyPreset,
  onSavePreset,
  onDeletePreset,
  onAddPhotos,
  onAddFolder,
  onConfirmComposition,
}) => {
  const overlayFrame = useEditorStore((s) => s.overlayFrame);
  const activeTab = useEditorStore((s) => s.tab);
  const canvasTool = useEditorStore((s) => s.canvasTool);
  const pointPicking = useEditorStore((s) => s.pointPicking);
  const localModeActive = useEditorStore((s) => s.adjustSubMode === 'local');
  const customMaskUi = useEditorStore((s) => s.customMaskUi);
  const zoom = useEditorStore((s) => s.zoom);
  const pan = useEditorStore((s) => s.pan);
  const photoLoading = useEditorStore((s) => s.photoLoading);
  const photoStage = useEditorStore((s) => s.photoStage);
  const loadingThumbUrl = useEditorStore((s) => s.loadingThumbUrl);
  const presets = useEditorStore((s) => s.presets);
  const editorUi = useEditorStore((s) => s.editorUi);
  const liquifyStatus = useEditorStore((s) => s.liquifyStatus);
  const repairStatus = useEditorStore((s) => s.repairStatus);
  const {
    updateEditorUi: onUpdateEditorUi,
    setZoom: onZoomChange,
    setPan: onPanChange,
    setCamera: onCameraChange,
  } = editorActions;
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const imageBoxRef = useRef<HTMLDivElement | null>(null);
  const glStateRef = useRef<GlState | null>(null);
  const glFailedRef = useRef(false);
  const beforeHoldPrevModeRef = useRef<'none' | 'split' | null>(null);
  const [containerSize, setContainerSize] = useState<{ width: number; height: number } | null>(null);

  const maskDrawArmed =
    localModeActive &&
    (customMaskUi.areaScope === 'custom' ||
      (customMaskUi.areaScope === 'other' && customMaskUi.otherTarget !== 'bg')) &&
    customMaskUi.selectedSlot !== null &&
    customMaskUi.armedTool !== 'none' &&
    canvasTool === 'none' &&
    activeTab !== 'crop';

  const [presenterTick, setPresenterTick] = useState(0);
  const paintCanvasRef = useRef<(committedAt: number) => void>(() => {});
  const isPaintingRef = useRef(false);
  const fullFallbackRef = useRef<TextureSlotState | null>(null);
  const presented = presenter.getPresented();
  const staged = presenter.getStaged();
  const lastSlotRefs = useRef({
    after: presented.afterViewport,
    neutral: presented.neutralBefore,
    uncropped: presented.uncroppedOverview,
    overlay: presented.overlayMask,
    stagedAfter: staged.after,
    stagedNeutral: staged.neutral,
    stagedUncropped: staged.uncropped,
    stagedOverlay: staged.overlay,
  });
  lastSlotRefs.current = {
    after: presented.afterViewport,
    neutral: presented.neutralBefore,
    uncropped: presented.uncroppedOverview,
    overlay: presented.overlayMask,
    stagedAfter: staged.after,
    stagedNeutral: staged.neutral,
    stagedUncropped: staged.uncropped,
    stagedOverlay: staged.overlay,
  };
  useEffect(
    () =>
      presenter.subscribe(() => {
        if (isPaintingRef.current) return;
        const next = presenter.getPresented();
        const nextStaged = presenter.getStaged();
        const prev = lastSlotRefs.current;
        const textureSlotsChanged =
          next.afterViewport !== prev.after ||
          next.neutralBefore !== prev.neutral ||
          next.uncroppedOverview !== prev.uncropped ||
          next.overlayMask !== prev.overlay ||
          nextStaged.after !== prev.stagedAfter ||
          nextStaged.neutral !== prev.stagedNeutral ||
          nextStaged.uncropped !== prev.stagedUncropped ||
          nextStaged.overlay !== prev.stagedOverlay;
        if (!textureSlotsChanged) {
          paintCanvasRef.current(performance.now());
          return;
        }
        setPresenterTick((t) => t + 1);
      }),
    [presenter],
  );
  const displayCropEditing = presented.view?.cropEditing ?? activeTab === 'crop';
  const displayCompare = presented.view?.compareMode ?? compareMode;
  const afterDisplaySlot = presented.afterViewport;
  const neutralDisplaySlot = presented.neutralBefore;
  const primarySlot = displayCompare === 'before' ? neutralDisplaySlot
    : displayCropEditing ? presented.uncroppedOverview : afterDisplaySlot;
  const hasRenderablePhoto = Boolean(
    primarySlot || afterDisplaySlot || presented.uncroppedOverview || staged.after || staged.neutral || staged.uncropped,
  );
  const processing = useSyncExternalStore(presenter.subscribe, presenter.getProcessing);
  const isOriginalProcessing = primarySlot?.kind === 'original';
  const [updatingOverlayVisible, setUpdatingOverlayVisible] = useState(false);
  useEffect(() => {
    if (!hasRenderablePhoto || !processing || isOriginalProcessing) {
      setUpdatingOverlayVisible(false);
      return;
    }
    const timer = window.setTimeout(() => setUpdatingOverlayVisible(true), 260);
    return () => window.clearTimeout(timer);
  }, [hasRenderablePhoto, processing, isOriginalProcessing]);
  const logicalSize = primarySlot?.fullSize ?? photoExtent ?? (sourceDimensions
    ? (activeTab === 'crop' ? uncroppedCanvasSize : croppedCanvasSize)(sourceDimensions, crop)
    : presenter.getTarget().canvasSize);
  const frameW = logicalSize.width;
  const frameH = logicalSize.height;
  const srcW = sourceDimensions?.width ?? frameW;
  const srcH = sourceDimensions?.height ?? frameH;

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const notify = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        const next = { width: Math.round(rect.width), height: Math.round(rect.height) };
        setContainerSize(next);
        onViewportSize?.(next);
      }
    };
    notify();
    const ro = new ResizeObserver(notify);
    ro.observe(el);
    return () => ro.disconnect();
  }, [onViewportSize]);

  useEffect(() => {
    if (!hasRenderablePhoto) {
      lastPaintedRef.current.snapshot = null;
      if (glStateRef.current) disposeViewportGl(glStateRef.current);
      glStateRef.current = null;
      glFailedRef.current = false;
    }
  }, [hasRenderablePhoto]);

  const releaseHoldBefore = useRef<() => void>(() => {});
  releaseHoldBefore.current = () => {
    const restoreMode = beforeHoldPrevModeRef.current;
    if (restoreMode === null) return;
    beforeHoldPrevModeRef.current = null;
    if (compareMode !== restoreMode) onCycleCompare(restoreMode);
  };
  useEffect(() => {
    const onRelease = () => releaseHoldBefore.current();
    window.addEventListener('pointerup', onRelease);
    window.addEventListener('mouseup', onRelease);
    window.addEventListener('blur', onRelease);
    return () => {
      window.removeEventListener('pointerup', onRelease);
      window.removeEventListener('mouseup', onRelease);
      window.removeEventListener('blur', onRelease);
    };
  }, []);

  const computedImgRect = useMemo(() => {
    const aspectSrc =
      photoExtent && photoExtent.width > 0 && photoExtent.height > 0
        ? photoExtent
        : hasRenderablePhoto
          ? { width: frameW, height: frameH }
          : null;
    if (!aspectSrc || !containerSize) return null;
    const availW = Math.max(1, containerSize.width - 24);
    const availH = Math.max(1, containerSize.height - 24);
    const baseScale = Math.min(availW / aspectSrc.width, availH / aspectSrc.height);
    const dispW = aspectSrc.width * baseScale * zoom;
    const dispH = aspectSrc.height * baseScale * zoom;
    return {
      left: (containerSize.width - dispW) / 2 + pan.x,
      top: (containerSize.height - dispH) / 2 + pan.y,
      width: dispW,
      height: dispH,
    };
  }, [photoExtent, hasRenderablePhoto, frameW, frameH, containerSize, zoom, pan.x, pan.y]);

  const ix = useCanvasInteractions({
    containerRef,
    imageBoxRef,
    activeTab,
    canvasTool,
    compareMode,
    pointPicking,
    localModeActive,
    maskDrawArmed,
    customMaskUi,
    crop,
    srcW,
    srcH,
    zoom,
    pan,
    editorUi,
    aiCreativeState,
    onCanvasToolChange,
    onUpdateEditorUi,
    onZoomChange,
    onPanChange,
    onCameraChange,
    onCropChange,
    onAiObjectPoint,
    onAiObjectBox,
    onAiBrushStroke,
    onAiEraseBackStroke,
    onAiPasserbyToggle,
    onRemoveClick,
    onLiquifyStrokeBegin,
    onLiquifyDabs,
    onLiquifyAction,
    onRepairStroke,
    onRepairAction,
    onPointColorPick,
    onCommitMaskGeometry,
    onCommitMaskGeometries,
    onUpdateCustomComponent,
    onUpdateCustomMaskUi,
    onDeleteCustomComponent,
    onToggleMaskOverlay,
    onMaskColorPick,
  });

  const [themeTick, setThemeTick] = useState(0);
  const presentations = useRef<ReturnType<typeof createPresentationAck> | null>(null);
  useEffect(() => () => {
    presentations.current?.dispose();
    presentations.current = null;
    if(glStateRef.current)disposeViewportGl(glStateRef.current);
    glStateRef.current=null;
  },[]);
  const liquifyMeshGrid = useEditorStore((s) => s.liquifyMeshGrid);
  const clonePreview: ClonePreviewParams | null = useMemo(() => {
    if (
      canvasTool !== 'remove' ||
      (editorUi.repairMode !== 'stamp' && editorUi.repairMode !== 'patch') ||
      !editorUi.repairShowOverlay ||
      ix.spacePanning ||
      !ix.toolHover ||
      !ix.activeRepairOffset ||
      ix.pickingRepairSource ||
      ix.altPressed
    ) {
      return null;
    }
    const opacity = Math.max(0, Math.min(1, editorUi.repairOverlayOpacity / 100));
    if (opacity <= 0.01) return null;
    return {
      hover: ix.toolHover,
      offset: ix.activeRepairOffset,
      radius: ix.repairRadiusNorm,
      feather: Math.max(0.05, 1 - editorUi.repairDensity / 100),
      opacity,
    };
  }, [
    canvasTool,
    editorUi.repairMode,
    editorUi.repairShowOverlay,
    editorUi.repairOverlayOpacity,
    editorUi.repairDensity,
    ix.spacePanning,
    ix.toolHover,
    ix.activeRepairOffset,
    ix.pickingRepairSource,
    ix.altPressed,
    ix.repairRadiusNorm,
  ]);
  useEffect(() => {
    const onTheme = () => setThemeTick((t) => t + 1);
    window.addEventListener(THEME_CHANGE_EVENT, onTheme);
    return () => window.removeEventListener(THEME_CHANGE_EVENT, onTheme);
  }, []);

  const drawArgsRef = useRef({
    hasRenderablePhoto,
    crop,
    activeTab,
    compareMode,
    splitPos: ix.splitPos,
    containerSize,
    computedImgRect,
    zoom,
    clonePreview,
  });
  drawArgsRef.current = {
    hasRenderablePhoto,
    crop,
    activeTab,
    compareMode,
    splitPos: ix.splitPos,
    containerSize,
    computedImgRect,
    zoom,
    clonePreview,
  };

  const lastPaintedRef = useRef<{
    snapshot: ReturnType<AtomicPresenter['getPresented']> | null;
    staged: ReturnType<AtomicPresenter['getStaged']> | null;
    processing: boolean;
    crop: CropSettings | null;
    dpr: number;
    cropEditing: boolean;
    compareMode: CanvasViewportProps['compareMode'];
    splitPos: number;
    containerSize: { width: number; height: number } | null;
    computedImgRect: { left: number; top: number; width: number; height: number } | null;
    zoom: number;
    clonePreview: ClonePreviewParams | null;
  }>({
    snapshot: null,
    staged: null,
    processing: false,
    crop: null,
    dpr: 0,
    cropEditing: false,
    compareMode: 'none',
    splitPos: 0.5,
    containerSize: null,
    computedImgRect: null,
    zoom: 1,
    clonePreview: null,
  });

  const paintCanvasNow = useCallback(
    (committedAt: number) => {
      const canvas = canvasRef.current;
      const args = drawArgsRef.current;
      if (!canvas || !args.hasRenderablePhoto) return;
      const snapshot = presenter.getPresented();
      const currentStaged = presenter.getStaged();
      const processing = presenter.getProcessing();
      const cropEditing = args.activeTab === 'crop';
      const dpr = window.devicePixelRatio || 1;
      const last = lastPaintedRef.current;
      if (
        last.snapshot === snapshot &&
        last.staged === currentStaged &&
        last.processing === processing &&
        last.crop === args.crop &&
        last.dpr === dpr &&
        last.cropEditing === cropEditing &&
        last.compareMode === args.compareMode &&
        last.splitPos === args.splitPos &&
        last.containerSize === args.containerSize &&
        last.computedImgRect === args.computedImgRect &&
        last.zoom === args.zoom &&
        last.clonePreview === args.clonePreview
      ) {
        return;
      }
      if (
        fullFallbackRef.current &&
        (fullFallbackRef.current.version.photoEpoch !== snapshot.version.photoEpoch ||
          fullFallbackRef.current.version.geometryRevision !== snapshot.version.geometryRevision)
      ) {
        fullFallbackRef.current = null;
      }
      if (
        snapshot.afterViewport &&
        snapshot.afterViewport.quality === 'exact' &&
        snapshot.afterViewport.validRect.x === 0 &&
        snapshot.afterViewport.validRect.y === 0 &&
        snapshot.afterViewport.validRect.width === snapshot.afterViewport.fullSize.width &&
        snapshot.afterViewport.validRect.height === snapshot.afterViewport.fullSize.height
      ) {
        fullFallbackRef.current = snapshot.afterViewport;
      }
      isPaintingRef.current = true;
      let timings: ReturnType<typeof drawPresentedSnapshot>;
      try {
        timings = drawPresentedSnapshot({
          canvas,
          glStateRef,
          glFailedRef,
          snapshot,
          staged: currentStaged,
          markUploaded: (role, digest) => presenter.markUploadedToGl(role, digest),
          commitReady: () => presenter.commitReady(),
          getProcessing: presenter.getProcessing,
          crop: args.crop,
          cropEditing,
          compareMode: args.compareMode,
          splitPos: args.splitPos,
          containerSize: args.containerSize,
          computedImgRect: args.computedImgRect,
          zoom: args.zoom,
          target: presenter.getTarget(),
          fallbackAfter: fullFallbackRef.current,
          clonePreview: args.clonePreview,
        });
      } finally {
        isPaintingRef.current = false;
      }
      if (timings) {
        if (presenter.getPresented() !== snapshot) setPresenterTick((tick) => tick + 1);
        lastPaintedRef.current = {
          snapshot: presenter.getPresented(),
          staged: presenter.getStaged(),
          processing,
          crop: args.crop,
          dpr,
          cropEditing,
          compareMode: args.compareMode,
          splitPos: args.splitPos,
          containerSize: args.containerSize,
          computedImgRect: args.computedImgRect,
          zoom: args.zoom,
          clonePreview: args.clonePreview,
        };
        const traceIds = [...new Set(timings.sources.map(visualTraceId).filter(isTracePending))];
        const gl = glStateRef.current?.gl;
        for (const traceId of traceIds) {
          if (gl && traceId !== undefined) {
            const ack = presentations.current ??= createPresentationAck(isTracePending, markTraceUiPaint, () => {
              // Retry only on the next valid notification, with another real draw and fence.
              lastPaintedRef.current.snapshot = null;
            });
            if (ack.enqueue(traceId, gl, canvas)) {
              markInteraction(traceId, {
                texUploadMs: timings.texUploadMs,
                glDrawMs: timings.glDrawMs,
                tReactCommitMs: committedAt,
                tGlDrawMs: performance.now(),
              });
            }
          }
        }
      }
    },
    [presenter],
  );
  paintCanvasRef.current = paintCanvasNow;

  useLayoutEffect(() => {
    paintCanvasNow(performance.now());
  }, [
    presenter,
    presenterTick,
    hasRenderablePhoto,
    afterFrame,
    beforeFrame,
    overlayFrame,
    processing,
    targetVersion,
    crop,
    activeTab,
    compareMode,
    ix.splitPos,
    containerSize,
    computedImgRect,
    photoExtent,
    zoom,
    pan,
    clonePreview,
    themeTick,
    paintCanvasNow,
  ]);

  return (
    <main
      ref={containerRef}
      onWheel={(event) => {
        if (hasRenderablePhoto) {
          const id = beginInteraction('wheel', '缩放', 'zoom');
          markInteraction(id, {
            photoEpoch: interactionPhotoEpoch() ?? afterDisplaySlot?.version.photoEpoch ?? targetVersion?.photoEpoch,
            recipeRevision:
              afterDisplaySlot?.version.intentSeq ??
              targetVersion?.recipeRevision,
            geometryRevision:
              afterDisplaySlot?.version.geometryRevision ??
              targetVersion?.geometryRevision,
            renderMode: 'viewport_pending',
            cacheStatus: 'native_pending',
            zoomed: true,
            tInputMs: performance.now(),
            tStrategyMs: performance.now(),
          });
        }
        ix.handleWheel(event);
      }}
      onContextMenu={ix.onContextMenu}
      onMouseDown={ix.onMouseDown}
      onMouseMove={ix.onMouseMove}
      onMouseUp={ix.onMouseUp}
      onMouseLeave={ix.onMouseLeave}
      className="flex-1 relative pm-canvas-stage bg-pm-stage overflow-hidden flex items-center justify-center select-none"
    >
      {hasRenderablePhoto && (
        <TopLeftToolbars
          canvasTool={canvasTool}
          editorUi={editorUi}
          liquifyStatus={liquifyStatus}
          repairStatus={repairStatus}
          repairSource={ix.repairSource}
          hasAlignedOffset={ix.hasAlignedOffset}
          pickingRepairSource={ix.pickingRepairSource}
          repairSourceHint={ix.repairSourceHint}
          onClearRepairHint={() => ix.setRepairSourceHint(null)}
          onTogglePickRepairSource={() => ix.setPickingRepairSource((v) => !v)}
          onResetRepairAligned={ix.resetRepairAlignedOffset}
          onCanvasToolChange={onCanvasToolChange}
          onUpdateEditorUi={onUpdateEditorUi}
          onLiquifyAction={onLiquifyAction}
          onRepairAction={onRepairAction}
          onOpenAiCreativeTab={onOpenAiCreativeTab}
        />
      )}

      {hasRenderablePhoto && (
        <TopRightPresets
          presets={presets}
          onApplyPreset={onApplyPreset}
          onSavePreset={onSavePreset}
          onDeletePreset={onDeletePreset}
        />
      )}

      {hasRenderablePhoto &&
        activeTab === 'aiCreative' &&
        canvasTool === 'none' &&
        editorUi.aiCreativeMode === 'passerby' &&
        (editorUi.aiPasserbyEditMask || editorUi.aiPasserbyEraseBack) && (
          <div
            onMouseDown={(e) => e.stopPropagation()}
            className="absolute top-3 left-1/2 -translate-x-1/2 z-20 flex items-center gap-2.5 px-3 py-1.5 rounded-xl bg-[#1E1E1E]/95 border border-white/15 shadow-2xl text-[11px] text-white backdrop-blur-sm"
          >
            {editorUi.aiPasserbyEditMask ? (
              <>
                <span className="text-pm-text-3 font-medium">编辑路人选区</span>
                <div className="flex items-center bg-[#141414] rounded-lg p-0.5 border border-white/10">
                  <button
                    type="button"
                    onClick={() => onUpdateEditorUi({ aiPasserbyBrushMode: 'add' })}
                    className={`px-2 py-0.5 rounded text-[11px] transition ${
                      editorUi.aiPasserbyBrushMode === 'add'
                        ? 'bg-pm-accent text-white font-medium'
                        : 'text-pm-text-3 hover:text-white'
                    }`}
                  >
                    添加
                  </button>
                  <button
                    type="button"
                    onClick={() => onUpdateEditorUi({ aiPasserbyBrushMode: 'sub' })}
                    className={`px-2 py-0.5 rounded text-[11px] transition ${
                      editorUi.aiPasserbyBrushMode === 'sub'
                        ? 'bg-[#F59E0B] text-black font-medium'
                        : 'text-pm-text-3 hover:text-white'
                    }`}
                  >
                    减去
                  </button>
                </div>
                <label className="flex items-center gap-1.5 text-pm-text-2">
                  <span>大小</span>
                  <input
                    type="range"
                    min={8}
                    max={140}
                    step={2}
                    value={editorUi.aiPasserbyBrushSize}
                    onChange={(e) =>
                      onUpdateEditorUi({ aiPasserbyBrushSize: Number(e.target.value) })
                    }
                    className="w-20 accent-[#EE2B5B]"
                  />
                  <span className="w-7 text-right font-mono text-[10px] text-pm-text-3">
                    {editorUi.aiPasserbyBrushSize}
                  </span>
                </label>
                {onAiInvertMask && (
                  <button
                    type="button"
                    onClick={onAiInvertMask}
                    className="px-2 py-0.5 rounded bg-[#2A2A2A] hover:bg-[#383838] text-pm-text-1"
                  >
                    反选
                  </button>
                )}
                {onAiClearTargetMask && (
                  <button
                    type="button"
                    onClick={onAiClearTargetMask}
                    className="px-2 py-0.5 rounded bg-[#2A2A2A] hover:bg-[#383838] text-pm-text-1"
                  >
                    清空
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => onUpdateEditorUi({ aiPasserbyEditMask: false })}
                  className="px-2.5 py-0.5 rounded bg-pm-accent hover:bg-pm-accent-hover text-white font-medium"
                >
                  完成
                </button>
              </>
            ) : (
              <>
                <span className="text-pm-success font-medium">蒙版精修</span>
                <div className="flex items-center bg-[#141414] rounded-lg p-0.5 border border-white/10">
                  <button
                    type="button"
                    onClick={() => onUpdateEditorUi({ aiPasserbyEraseBackRestore: false })}
                    className={`px-2 py-0.5 rounded text-[11px] transition ${
                      !editorUi.aiPasserbyEraseBackRestore
                        ? 'bg-pm-success text-black font-medium'
                        : 'text-pm-text-3 hover:text-white'
                    }`}
                  >
                    擦回原图
                  </button>
                  <button
                    type="button"
                    onClick={() => onUpdateEditorUi({ aiPasserbyEraseBackRestore: true })}
                    className={`px-2 py-0.5 rounded text-[11px] transition ${
                      editorUi.aiPasserbyEraseBackRestore
                        ? 'bg-pm-accent text-white font-medium'
                        : 'text-pm-text-3 hover:text-white'
                    }`}
                  >
                    恢复消除
                  </button>
                </div>
                <label className="flex items-center gap-1.5 text-pm-text-2">
                  <span>大小</span>
                  <input
                    type="range"
                    min={8}
                    max={140}
                    step={2}
                    value={editorUi.aiPasserbyEraseBackSize}
                    onChange={(e) =>
                      onUpdateEditorUi({ aiPasserbyEraseBackSize: Number(e.target.value) })
                    }
                    className="w-16 accent-[#4EC978]"
                  />
                </label>
                <label className="flex items-center gap-1.5 text-pm-text-2">
                  <span>羽化</span>
                  <input
                    type="range"
                    min={0}
                    max={100}
                    step={5}
                    value={editorUi.aiPasserbyEraseBackFeather}
                    onChange={(e) =>
                      onUpdateEditorUi({ aiPasserbyEraseBackFeather: Number(e.target.value) })
                    }
                    className="w-14 accent-[#4EC978]"
                  />
                </label>
                <label className="flex items-center gap-1.5 text-pm-text-2">
                  <span>不透明度</span>
                  <input
                    type="range"
                    min={10}
                    max={100}
                    step={5}
                    value={editorUi.aiPasserbyEraseBackOpacity}
                    onChange={(e) =>
                      onUpdateEditorUi({ aiPasserbyEraseBackOpacity: Number(e.target.value) })
                    }
                    className="w-14 accent-[#4EC978]"
                  />
                </label>
                <button
                  type="button"
                  onClick={() => onUpdateEditorUi({ aiPasserbyEraseBack: false })}
                  className="px-2.5 py-0.5 rounded bg-pm-success/90 hover:bg-pm-success text-black font-semibold"
                >
                  完成
                </button>
              </>
            )}
          </div>
        )}

      {/* Main Canvas or Loading / Empty Workspace */}
      {!hasRenderablePhoto ? (
        photoLoading || photoStage === 'proxy_visible' ? (
          <div className="relative flex items-center justify-center w-full h-full p-6">
            {loadingThumbUrl && (
              <img
                src={loadingThumbUrl}
                alt=""
                draggable={false}
                className="max-w-full max-h-full object-contain pointer-events-none select-none shadow-lg"
              />
            )}
            <div role="status" className="absolute bottom-5 px-3 py-1.5 rounded-md bg-black/75 border border-white/15 text-xs text-white">
              正在显影照片...
            </div>
          </div>
        ) : (
          <div className="text-center space-y-4 max-w-sm px-6">
            <div className="w-16 h-16 mx-auto rounded-2xl bg-pm-surface-2 border border-pm-border flex items-center justify-center">
              <Sparkles className="w-8 h-8 text-pm-accent" />
            </div>
            <div>
              <h2 className="text-base font-semibold text-white">打开 RAW 或图片开始精修</h2>
              <p className="text-xs text-pm-text-3 mt-1">
                支持 Sony ARW · Canon CR2/CR3 · Nikon NEF · DNG · JPG · PNG · TIFF
              </p>
            </div>
            <div className="flex items-center justify-center gap-2.5 pt-1">
              <button
                type="button"
                onClick={onAddPhotos}
                className="h-8 px-3.5 rounded-md bg-pm-accent hover:bg-pm-accent-hover text-white text-xs font-medium flex items-center gap-1.5 transition"
              >
                <ImagePlus className="w-3.5 h-3.5" />
                <span>导入图片</span>
              </button>
              <button
                type="button"
                onClick={onAddFolder}
                className="h-8 px-3.5 rounded-md bg-pm-surface-3 hover:bg-pm-hover border border-pm-border text-pm-text-1 text-xs flex items-center gap-1.5 transition"
              >
                <FolderOpen className="w-3.5 h-3.5 text-pm-gold" />
                <span>导入文件夹</span>
              </button>
            </div>
          </div>
        )
      ) : (() => {
        const physicalRatio = presented.view ? presented.view.dpr / (window.devicePixelRatio || 1) : 1;
        const committedRect = presented.view?.imageRect ?? computedImgRect;
        const imgRect = committedRect ? {
          left: committedRect.left * physicalRatio, top: committedRect.top * physicalRatio,
          width: committedRect.width * physicalRatio, height: committedRect.height * physicalRatio,
        } : { left: 0, top: 0, width: frameW, height: frameH };
        return (
          <div
            className="absolute inset-0 overflow-hidden"
            style={{
              cursor:
                ix.spacePanning
                  ? ix.panDrag
                    ? 'grabbing'
                    : 'grab'
                  : canvasTool === 'liquify' || canvasTool === 'remove' || ix.aiBrushActive
                    ? 'none'
                    : activeTab === 'crop' && editorUi.cropStraightenTool
                      ? 'crosshair'
                      : activeTab === 'aiCreative' && canvasTool === 'none'
                        ? editorUi.aiCreativeMode === 'passerby'
                          ? 'pointer'
                          : 'crosshair'
                        : maskDrawArmed || pointPicking
                          ? customMaskUi.armedTool === 'brush'
                            ? 'none'
                            : 'crosshair'
                          : ix.panDrag
                            ? 'grabbing'
                            : 'grab',
            }}
          >
            <canvas
              ref={canvasRef}
              data-testid="pm-viewport-canvas"
              className="absolute inset-0 w-full h-full block"
            />

            <div
              ref={imageBoxRef}
              data-testid="pm-image-box"
              className="absolute pointer-events-none"
              style={{
                left: `${imgRect.left}px`,
                top: `${imgRect.top}px`,
                width: `${imgRect.width}px`,
                height: `${imgRect.height}px`,
              }}
            >
              {canvasTool === 'liquify' &&
                compareMode !== 'before' &&
                afterFrame &&
                liquifyDeltaGrid && (
                  <LiveLiquifyCanvasOverlay baseFrame={afterFrame} deltaGrid={liquifyDeltaGrid} />
                )}

              {activeTab === 'aiCreative' && (
                <AiCreativeOverlay
                  mode={editorUi.aiCreativeMode}
                  showMaskOverlay={editorUi.aiShowMaskOverlay}
                  state={aiCreativeState}
                  boxDrag={ix.aiBoxDrag}
                  brushDrag={ix.aiBrushDrag}
                  brushHover={ix.spacePanning ? null : ix.aiBrushHover}
                  frameWidth={frameW}
                  frameHeight={frameH}
                />
              )}

              <MaskAndBrushOverlay
                frameWidth={frameW}
                frameHeight={frameH}
                sourceSize={{ width: srcW, height: srcH }}
                crop={crop}
                localModeActive={localModeActive}
                canvasTool={canvasTool}
                editorUi={editorUi}
                liquifyRadiusNorm={ix.liquifyRadiusNorm}
                repairRadiusNorm={ix.repairRadiusNorm}
                repairDrag={ix.repairDrag}
                pendingRepairStroke={pendingRepairStroke}
                repairSource={ix.repairSource}
                activeRepairOffset={ix.activeRepairOffset}
                pickingRepairSource={ix.pickingRepairSource}
                altPressed={ix.altPressed}
                liquifyWarpGrid={liquifyMeshGrid}
                toolHover={ix.spacePanning ? null : ix.toolHover}
                maskDrawArmed={maskDrawArmed}
                customMaskUi={customMaskUi}
                maskDrag={ix.maskDrag}
                maskHover={ix.maskHover}
                onStartMaskHandleDrag={ix.handleStartMaskHandleDrag}
                onFlipLinearGradient={ix.handleFlipLinearGradient}
              />

              {activeTab === 'crop' && displayCropEditing && (
                <CropOverlay
                  crop={crop}
                  frameWidth={frameW}
                  frameHeight={frameH}
                  guide={editorUi.cropGuide}
                  straightenToolActive={editorUi.cropStraightenTool}
                  rotating={Boolean(ix.cropRotateDrag)}
                  straightenLine={ix.straightenLine}
                  onHandleDown={ix.handleCropPointerDown}
                  onRotateDown={ix.handleCropRotateDown}
                  onConfirm={onConfirmComposition}
                />
              )}
            </div>
          </div>
        );
      })()}

      {hasRenderablePhoto && (isOriginalProcessing ? processing : updatingOverlayVisible) && (
        <div role="status" className="absolute bottom-14 left-1/2 -translate-x-1/2 px-3 py-1.5 rounded-md bg-black/75 text-xs text-white pointer-events-none">
          {isOriginalProcessing ? '原图 · 正在处理完整效果…' : '正在更新视图…'}
        </div>
      )}

      {hasRenderablePhoto && (
        <BottomZoomPill zoom={zoom} onZoomFit={onZoomFit} onZoomChange={onZoomChange} />
      )}

      {hasRenderablePhoto && (
        <BottomCompareButton
          compareMode={compareMode}
          onHoldStart={() => {
            if (beforeHoldPrevModeRef.current === null) {
              beforeHoldPrevModeRef.current = compareMode === 'before' ? 'none' : compareMode;
            }
            if (compareMode !== 'before') {
              onCycleCompare('before');
            }
          }}
          onHoldEnd={() => releaseHoldBefore.current()}
        />
      )}
    </main>
  );
};
