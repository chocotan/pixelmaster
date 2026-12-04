import React, { useEffect, useRef, useState } from 'react';
import { FolderOpen, ImagePlus, Sparkles } from 'lucide-react';
import type {
  AiCreativeRuntimeState,
  CanvasToolMode,
  CropSettings,
  InspectorTab,
  PresetItem,
  RegionFrame,
  RenderFrame,
} from '../types/editor';
import type { TuringUiState } from '../state/turingUiState';
import type { CustomMaskGeometry, CustomMaskUiState } from '../state/customMasks';
import { displayStraightenDeg } from '../state/cropMath';
import { THEME_CHANGE_EVENT } from '../state/theme';
import type { LiquifyAction } from '../hooks/useManualTools';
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
  type LiveGpuPreview,
  type LiveGpuWarpGrid,
} from './canvas/webglRenderer';
export type { LiveGpuBlend, LiveGpuColorDelta, LiveGpuPreview, LiveGpuWarpGrid };

interface CanvasViewportProps {
  afterFrame: RenderFrame | null;
  beforeFrame: RenderFrame | null;
  regionTiles: RegionFrame[];
  beforeRegionFrame: RegionFrame | null;
  overlayFrame: { width: number; height: number; rgba: Uint8Array } | null;
  liveGpuPreview?: LiveGpuPreview | null;
  compareMode: 'none' | 'before' | 'split';
  activeTab: InspectorTab;
  canvasTool: CanvasToolMode;
  pointPicking: boolean;
  localModeActive: boolean;
  customMaskUi: CustomMaskUiState;
  crop: CropSettings;
  zoom: number;
  pan: { x: number; y: number };
  rendering: boolean;
  photoLoading?: boolean;
  loadingThumbUrl?: string | null;
  regionLoading?: boolean;
  regionHighResReady?: boolean;
  photoExtent?: { width: number; height: number } | null;
  presets: PresetItem[];
  turingUi: TuringUiState;
  onUpdateTuringUi: (patch: Partial<TuringUiState>) => void;
  onCanvasToolChange: (tool: CanvasToolMode) => void;
  onCycleCompare: (mode: 'none' | 'before' | 'split') => void;
  onZoomChange: (nextZoom: number) => void;
  onZoomFit: () => void;
  onPanChange: (nextPan: { x: number; y: number }) => void;
  onViewportSize?: (size: { width: number; height: number }) => void;
  sourceDimensions?: { width: number; height: number } | null;
  onCropChange: (nextCrop: CropSettings, commit: boolean) => void;
  onOpenAiCreativeTab?: () => void;
  aiCreativeState?: AiCreativeRuntimeState;
  onAiObjectPoint?: (nx: number, ny: number, positive: boolean) => void;
  onAiObjectBox?: (box: [number, number, number, number]) => void;
  onAiPasserbyToggle?: (id: number) => void;
  onRemoveClick: (nx: number, ny: number) => void;
  liquifyStatus?: { active: boolean; hasFreeze: boolean; canUndo: boolean; canRedo: boolean };
  liquifyMeshGrid?: LiveGpuWarpGrid | null;
  repairStatus?: { active: boolean; count: number; canUndo: boolean; canRedo: boolean };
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
  onLiquifyAction?: (action: LiquifyAction, pinEdges?: boolean) => void;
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
}

export const CanvasViewport: React.FC<CanvasViewportProps> = ({
  afterFrame,
  beforeFrame,
  regionTiles,
  beforeRegionFrame,
  overlayFrame,
  liveGpuPreview = null,
  compareMode,
  activeTab,
  canvasTool,
  pointPicking,
  localModeActive,
  customMaskUi,
  crop,
  zoom,
  pan,
  rendering: _rendering,
  photoLoading = false,
  loadingThumbUrl = null,
  regionLoading: _regionLoading = false,
  regionHighResReady: _regionHighResReady = false,
  photoExtent = null,
  presets,
  turingUi,
  onUpdateTuringUi,
  onCanvasToolChange,
  onCycleCompare,
  onZoomChange,
  onZoomFit,
  onPanChange,
  onViewportSize,
  sourceDimensions = null,
  onCropChange,
  onOpenAiCreativeTab,
  aiCreativeState,
  onAiObjectPoint,
  onAiObjectBox,
  onAiPasserbyToggle,
  onRemoveClick,
  liquifyStatus,
  liquifyMeshGrid = null,
  repairStatus,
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
}) => {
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

  const computedImgRect = (() => {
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
  })();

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
    onUpdateTuringUi,
    onZoomChange,
    onPanChange,
    onCropChange,
    onAiObjectPoint,
    onAiObjectBox,
    onAiPasserbyToggle,
    onRemoveClick,
    onLiquifyStrokeBegin,
    onLiquifyDabs,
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
      className="flex-1 relative pm-canvas-stage bg-[#121214] overflow-hidden flex items-center justify-center select-none"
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
            <div className="absolute bottom-5 px-3 py-1.5 rounded-md bg-black/75 border border-white/10 text-xs text-[#D8D8E0]">
              正在显影照片...
            </div>
          </div>
        ) : (
          <div className="text-center space-y-4 max-w-sm px-6">
            <div className="w-16 h-16 mx-auto rounded-2xl bg-[#18181B] border border-[#282830] flex items-center justify-center">
              <Sparkles className="w-8 h-8 text-[#EE2B5B]" />
            </div>
            <div>
              <h2 className="text-base font-semibold text-white">打开 RAW 或图片开始精修</h2>
              <p className="text-xs text-[#8E8E98] mt-1">
                支持 Sony ARW · Canon CR2/CR3 · Nikon NEF · DNG · JPG · PNG · TIFF
              </p>
            </div>
            <div className="flex items-center justify-center gap-2.5 pt-1">
              <button
                type="button"
                onClick={onAddPhotos}
                className="h-8 px-3.5 rounded-md bg-[#EE2B5B] hover:bg-[#FF3B6B] text-white text-xs font-medium flex items-center gap-1.5 transition"
              >
                <ImagePlus className="w-3.5 h-3.5" />
                <span>导入图片</span>
              </button>
              <button
                type="button"
                onClick={onAddFolder}
                className="h-8 px-3.5 rounded-md bg-[#202025] hover:bg-[#2A2A32] border border-[#2E2E36] text-[#D8D8E0] text-xs flex items-center gap-1.5 transition"
              >
                <FolderOpen className="w-3.5 h-3.5 text-[#E5A93B]" />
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
                canvasTool === 'liquify' || canvasTool === 'remove'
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
                toolHover={ix.toolHover}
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
