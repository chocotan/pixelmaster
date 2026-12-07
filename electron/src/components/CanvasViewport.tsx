import React, { useEffect, useMemo, useRef, useState } from 'react';
import { FolderOpen, ImagePlus, Sparkles } from 'lucide-react';
import type {
  AiCreativeRuntimeState,
  CanvasToolMode,
  CropSettings,
  RegionFrame,
  RenderFrame,
} from '../types/editor';
import type { CustomMaskGeometry } from '../state/customMasks';
import { displayStraightenDeg, sourceRectToDisplayRect } from '../state/cropMath';
import { isDefaultUncroppedRect } from '../state/renderHelpers';
import { THEME_CHANGE_EVENT } from '../state/theme';
import type { LiquifyAction } from '../hooks/useManualTools';
import { editorActions, useEditorStore } from '../store/editorStore';
import { CropOverlay } from './canvas/CropOverlay';
import { AiCreativeOverlay } from './canvas/AiCreativeOverlay';
import { MaskAndBrushOverlay } from './canvas/MaskAndBrushOverlay';
import {
  BottomCompareButton,
  BottomZoomPill,
  TopLeftToolbars,
  TopRightPresets,
} from './canvas/FloatingToolbars';
import { useCanvasInteractions } from './canvas/useCanvasInteractions';
import {
  drawViewportCanvas,
  type GlState,
  type LiveGpuBlend,
  type LiveGpuColorDelta,
  type LiveGpuCropPreview,
  type LiveGpuPreview,
  type LiveGpuWarpGrid,
} from './canvas/webglRenderer';
export type { LiveGpuBlend, LiveGpuColorDelta, LiveGpuPreview, LiveGpuWarpGrid };

interface CanvasViewportProps {
  afterFrame: RenderFrame | null;
  afterFrameCrop?: CropSettings | null;
  beforeFrame: RenderFrame | null;
  regionTiles: RegionFrame[];
  beforeRegionFrame: RegionFrame | null;
  liveGpuPreview?: LiveGpuPreview | null;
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
      mode: 'push' | 'pushLeft' | 'reconstruct' | 'twirl' | 'pucker' | 'bloat' | 'freeze' | 'thaw';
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
  onPointColorPick: (nx: number, ny: number) => void;
  onCommitMaskGeometry: (geometry: CustomMaskGeometry) => void;
  onMaskColorPick: (nx: number, ny: number) => void;
  onApplyPreset: (presetPath: string) => void;
  onSavePreset: (name: string) => void;
  onDeletePreset: (presetPath: string) => void;
  onAddPhotos: () => void;
  onAddFolder: () => void;
  onConfirmComposition?: () => void;
}

export const CanvasViewport: React.FC<CanvasViewportProps> = ({
  afterFrame,
  afterFrameCrop = null,
  beforeFrame,
  regionTiles,
  beforeRegionFrame,
  liveGpuPreview = null,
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
  onPointColorPick,
  onCommitMaskGeometry,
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
  const loadingThumbUrl = useEditorStore((s) => s.loadingThumbUrl);
  const presets = useEditorStore((s) => s.presets);
  const turingUi = useEditorStore((s) => s.turingUi);
  const liquifyStatus = useEditorStore((s) => s.liquifyStatus);
  const liquifyMeshGrid = useEditorStore((s) => s.liquifyMeshGrid);
  const repairStatus = useEditorStore((s) => s.repairStatus);
  const { updateTuringUi: onUpdateTuringUi, setZoom: onZoomChange, setPan: onPanChange } =
    editorActions;
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const imageBoxRef = useRef<HTMLDivElement | null>(null);
  const glStateRef = useRef<GlState | null>(null);
  const glFailedRef = useRef(false);
  const beforeHoldPrevModeRef = useRef<'none' | 'split' | null>(null);
  const [containerSize, setContainerSize] = useState<{ width: number; height: number } | null>(null);

  const maskDrawArmed =
    localModeActive &&
    customMaskUi.areaScope === 'custom' &&
    customMaskUi.selectedSlot !== null &&
    customMaskUi.armedTool !== 'none' &&
    canvasTool === 'none' &&
    activeTab !== 'crop';

  const primaryFrame = compareMode === 'before' && beforeFrame ? beforeFrame : afterFrame;
  const srcW = sourceDimensions?.width ?? primaryFrame?.width ?? 1000;
  const srcH = sourceDimensions?.height ?? primaryFrame?.height ?? 1000;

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
    if (!primaryFrame) {
      glStateRef.current = null;
      glFailedRef.current = false;
    }
  }, [primaryFrame]);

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
        : primaryFrame;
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
  }, [photoExtent, primaryFrame, containerSize, zoom, pan.x, pan.y]);

  const ix = useCanvasInteractions({
    containerRef,
    imageBoxRef,
    activeTab,
    canvasTool,
    compareMode,
    pointPicking,
    maskDrawArmed,
    customMaskUi,
    crop,
    srcW,
    srcH,
    zoom,
    pan,
    turingUi,
    aiCreativeState,
    onCanvasToolChange,
    onUpdateTuringUi,
    onZoomChange,
    onPanChange,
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
    onPointColorPick,
    onCommitMaskGeometry,
    onMaskColorPick,
  });

  const [themeTick, setThemeTick] = useState(0);
  useEffect(() => {
    const onTheme = () => setThemeTick((t) => t + 1);
    window.addEventListener(THEME_CHANGE_EVENT, onTheme);
    return () => window.removeEventListener(THEME_CHANGE_EVENT, onTheme);
  }, []);

  // Instant 0ms WebGL2 crop+straighten UV preview when exiting the Crop tab while the backend
  // renders the crisp high-res cropped frame.
  const liveCropPreview: LiveGpuCropPreview | null = useMemo(() => {
    if (activeTab === 'crop' || !primaryFrame || !afterFrameCrop) return null;
    if (!isDefaultUncroppedRect(afterFrameCrop) || isDefaultUncroppedRect(crop)) return null;
    const sameOrientation =
      ((afterFrameCrop.quarterTurns % 4) + 4) % 4 === ((crop.quarterTurns % 4) + 4) % 4 &&
      afterFrameCrop.flipH === crop.flipH &&
      afterFrameCrop.flipV === crop.flipV;
    if (!sameOrientation) return null;
    const dispRect = sourceRectToDisplayRect(
      crop.rect,
      crop.quarterTurns,
      crop.flipH,
      crop.flipV,
    );
    return {
      rect: [dispRect.x, dispRect.y, dispRect.width, dispRect.height],
      straightenRad: (displayStraightenDeg(crop) * Math.PI) / 180,
      srcAspect: primaryFrame.width / Math.max(1, primaryFrame.height),
    };
  }, [activeTab, primaryFrame, afterFrameCrop, crop]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !primaryFrame) return;
    drawViewportCanvas({
      canvas,
      glStateRef,
      glFailedRef,
      primaryFrame,
      afterFrame,
      beforeFrame,
      regionTiles,
      beforeRegionFrame,
      overlayFrame,
      liveGpuPreview,
      cropPreview: liveCropPreview,
      compareMode,
      splitPos: ix.splitPos,
      containerSize,
      computedImgRect,
      photoExtent,
      zoom,
    });
  }, [
    primaryFrame,
    afterFrame,
    beforeFrame,
    regionTiles,
    beforeRegionFrame,
    overlayFrame,
    liveGpuPreview,
    liveCropPreview,
    compareMode,
    ix.splitPos,
    containerSize,
    computedImgRect,
    photoExtent,
    zoom,
    pan,
    themeTick,
  ]);

  return (
    <main
      ref={containerRef}
      onWheel={ix.handleWheel}
      onContextMenu={ix.onContextMenu}
      onMouseDown={ix.onMouseDown}
      onMouseMove={ix.onMouseMove}
      onMouseUp={ix.onMouseUp}
      onMouseLeave={ix.onMouseLeave}
      className="flex-1 relative pm-canvas-stage bg-pm-stage overflow-hidden flex items-center justify-center select-none"
    >
      {primaryFrame && (
        <TopLeftToolbars
          canvasTool={canvasTool}
          turingUi={turingUi}
          liquifyStatus={liquifyStatus}
          repairStatus={repairStatus}
          repairSourceHint={ix.repairSourceHint}
          onClearRepairHint={() => ix.setRepairSourceHint(null)}
          onCanvasToolChange={onCanvasToolChange}
          onUpdateTuringUi={onUpdateTuringUi}
          onLiquifyAction={onLiquifyAction}
          onRepairAction={onRepairAction}
          onOpenAiCreativeTab={onOpenAiCreativeTab}
        />
      )}

      {primaryFrame && (
        <TopRightPresets
          presets={presets}
          onApplyPreset={onApplyPreset}
          onSavePreset={onSavePreset}
          onDeletePreset={onDeletePreset}
        />
      )}

      {primaryFrame &&
        activeTab === 'aiCreative' &&
        canvasTool === 'none' &&
        turingUi.aiCreativeMode === 'passerby' &&
        (turingUi.aiPasserbyEditMask || turingUi.aiPasserbyEraseBack) && (
          <div
            onMouseDown={(e) => e.stopPropagation()}
            className="absolute top-3 left-1/2 -translate-x-1/2 z-20 flex items-center gap-2.5 px-3 py-1.5 rounded-xl bg-[#1E1E1E]/95 border border-white/15 shadow-2xl text-[11px] text-white backdrop-blur-sm"
          >
            {turingUi.aiPasserbyEditMask ? (
              <>
                <span className="text-pm-text-3 font-medium">编辑路人选区</span>
                <div className="flex items-center bg-[#141414] rounded-lg p-0.5 border border-white/10">
                  <button
                    type="button"
                    onClick={() => onUpdateTuringUi({ aiPasserbyBrushMode: 'add' })}
                    className={`px-2 py-0.5 rounded text-[11px] transition ${
                      turingUi.aiPasserbyBrushMode === 'add'
                        ? 'bg-pm-accent text-white font-medium'
                        : 'text-pm-text-3 hover:text-white'
                    }`}
                  >
                    添加
                  </button>
                  <button
                    type="button"
                    onClick={() => onUpdateTuringUi({ aiPasserbyBrushMode: 'sub' })}
                    className={`px-2 py-0.5 rounded text-[11px] transition ${
                      turingUi.aiPasserbyBrushMode === 'sub'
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
                    value={turingUi.aiPasserbyBrushSize}
                    onChange={(e) =>
                      onUpdateTuringUi({ aiPasserbyBrushSize: Number(e.target.value) })
                    }
                    className="w-20 accent-[#EE2B5B]"
                  />
                  <span className="w-7 text-right font-mono text-[10px] text-pm-text-3">
                    {turingUi.aiPasserbyBrushSize}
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
                  onClick={() => onUpdateTuringUi({ aiPasserbyEditMask: false })}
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
                    onClick={() => onUpdateTuringUi({ aiPasserbyEraseBackRestore: false })}
                    className={`px-2 py-0.5 rounded text-[11px] transition ${
                      !turingUi.aiPasserbyEraseBackRestore
                        ? 'bg-pm-success text-black font-medium'
                        : 'text-pm-text-3 hover:text-white'
                    }`}
                  >
                    擦回原图
                  </button>
                  <button
                    type="button"
                    onClick={() => onUpdateTuringUi({ aiPasserbyEraseBackRestore: true })}
                    className={`px-2 py-0.5 rounded text-[11px] transition ${
                      turingUi.aiPasserbyEraseBackRestore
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
                    value={turingUi.aiPasserbyEraseBackSize}
                    onChange={(e) =>
                      onUpdateTuringUi({ aiPasserbyEraseBackSize: Number(e.target.value) })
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
                    value={turingUi.aiPasserbyEraseBackFeather}
                    onChange={(e) =>
                      onUpdateTuringUi({ aiPasserbyEraseBackFeather: Number(e.target.value) })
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
                    value={turingUi.aiPasserbyEraseBackOpacity}
                    onChange={(e) =>
                      onUpdateTuringUi({ aiPasserbyEraseBackOpacity: Number(e.target.value) })
                    }
                    className="w-14 accent-[#4EC978]"
                  />
                </label>
                <button
                  type="button"
                  onClick={() => onUpdateTuringUi({ aiPasserbyEraseBack: false })}
                  className="px-2.5 py-0.5 rounded bg-pm-success/90 hover:bg-pm-success text-black font-semibold"
                >
                  完成
                </button>
              </>
            )}
          </div>
        )}

      {/* Main Canvas or Loading / Empty Workspace */}
      {!primaryFrame ? (
        photoLoading ? (
          <div className="relative flex items-center justify-center w-full h-full">
            {loadingThumbUrl && (
              <img
                src={loadingThumbUrl}
                alt=""
                className="max-w-[calc(100%-24px)] max-h-[calc(100%-24px)] object-contain opacity-85"
              />
            )}
            <div className="absolute bottom-5 px-3 py-1.5 rounded-md bg-black/75 border border-white/15 text-xs text-white">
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
        const imgRect = computedImgRect ?? {
          left: 0,
          top: 0,
          width: primaryFrame.width,
          height: primaryFrame.height,
        };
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
                    : activeTab === 'crop' && turingUi.cropStraightenTool
                      ? 'crosshair'
                      : activeTab === 'aiCreative' && canvasTool === 'none'
                        ? turingUi.aiCreativeMode === 'passerby'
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
              className="absolute inset-0 w-full h-full block"
              style={
                activeTab === 'crop' && Math.abs(crop.straighten) > 1e-4
                  ? {
                      transform: `rotate(${displayStraightenDeg(crop)}deg)`,
                      transformOrigin: `${imgRect.left + imgRect.width * 0.5}px ${imgRect.top + imgRect.height * 0.5}px`,
                    }
                  : undefined
              }
            />

            <div
              ref={imageBoxRef}
              className="absolute pointer-events-none"
              style={{
                left: `${imgRect.left}px`,
                top: `${imgRect.top}px`,
                width: `${imgRect.width}px`,
                height: `${imgRect.height}px`,
              }}
            >
              {activeTab === 'aiCreative' && (
                <AiCreativeOverlay
                  mode={turingUi.aiCreativeMode}
                  showMaskOverlay={turingUi.aiShowMaskOverlay}
                  state={aiCreativeState}
                  boxDrag={ix.aiBoxDrag}
                  brushDrag={ix.aiBrushDrag}
                  brushHover={ix.spacePanning ? null : ix.aiBrushHover}
                  frameWidth={primaryFrame.width}
                  frameHeight={primaryFrame.height}
                />
              )}

              <MaskAndBrushOverlay
                afterFrame={afterFrame}
                frameWidth={primaryFrame.width}
                frameHeight={primaryFrame.height}
                canvasTool={canvasTool}
                turingUi={turingUi}
                liquifyRadiusNorm={ix.liquifyRadiusNorm}
                repairRadiusNorm={ix.repairRadiusNorm}
                repairDrag={ix.repairDrag}
                repairSource={ix.repairSource}
                activeRepairOffset={ix.activeRepairOffset}
                liquifyWarpGrid={liveGpuPreview?.warpGrid ?? liquifyMeshGrid}
                toolHover={ix.spacePanning ? null : ix.toolHover}
                maskDrawArmed={maskDrawArmed}
                customMaskUi={customMaskUi}
                maskDrag={ix.maskDrag}
                maskHover={ix.maskHover}
              />

              {activeTab === 'crop' && (
                <CropOverlay
                  crop={crop}
                  frameWidth={primaryFrame.width}
                  frameHeight={primaryFrame.height}
                  guide={turingUi.cropGuide}
                  straightenToolActive={turingUi.cropStraightenTool}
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

      {primaryFrame && (
        <BottomZoomPill zoom={zoom} onZoomFit={onZoomFit} onZoomChange={onZoomChange} />
      )}

      {primaryFrame && (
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
