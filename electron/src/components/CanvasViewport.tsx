import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Droplet,
  Eraser,
  Eye,
  FolderOpen,
  ImagePlus,
  Maximize2,
  MoreHorizontal,
  Plus,
  Sparkles,
  Square,
  Trash2,
  X,
} from 'lucide-react';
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
import {
  constrainCrop,
  displayStraightenDeg,
  dragCropInDisplaySpace,
  type CropDragHandle,
} from '../state/cropMath';
import { ResetSlider, TuringSwitch } from './ResetSlider';
import { CropOverlay } from './canvas/CropOverlay';
import { AiCreativeOverlay } from './canvas/AiCreativeOverlay';

import {
  initWebGl2,
  uploadSlot,
  uploadWarpSlot,
  createGlTex,
  LIQUIFY_MODES,
  type GlState,
  type GlTexSlot,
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
  onLiquifyAction?: (action: 'undo' | 'redo' | 'reset' | 'cancel' | 'commit' | 'pinEdges', pinEdges?: boolean) => void;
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
  const zoomLiveRef = useRef(zoom);
  zoomLiveRef.current = zoom;
  const panLiveRef = useRef(pan);
  panLiveRef.current = pan;

  const [splitPos, setSplitPos] = useState(0.5);
  const [draggingSplit, setDraggingSplit] = useState(false);
  const [panDrag, setPanDrag] = useState<{ startX: number; startY: number; origX: number; origY: number } | null>(
    null,
  );
  const [cropDrag, setCropDrag] = useState<{
    mode: CropDragHandle;
    startX: number;
    startY: number;
    origCrop: CropSettings;
  } | null>(null);
  const [cropRotateDrag, setCropRotateDrag] = useState<{
    centerX: number;
    centerY: number;
    startAngleDeg: number;
    origCrop: CropSettings;
  } | null>(null);
  const [straightenLine, setStraightenLine] = useState<{
    start: [number, number];
    end: [number, number];
  } | null>(null);

  const [presetOpen, setPresetOpen] = useState(false);
  const [presetName, setPresetName] = useState('');
  const [zoomMenuOpen, setZoomMenuOpen] = useState(false);
  const [containerSize, setContainerSize] = useState<{ width: number; height: number } | null>(null);
  const [maskHover, setMaskHover] = useState<[number, number] | null>(null);
  const [toolHover, setToolHover] = useState<[number, number] | null>(null);
  const [repairSource, setRepairSource] = useState<[number, number] | null>(null);
  const [repairSourceHint, setRepairSourceHint] = useState<string | null>(null);
  const [repairDrag, setRepairDrag] = useState<{
    points: Array<[number, number]>;
    offset?: [number, number];
  } | null>(null);
  const [aiBoxDrag, setAiBoxDrag] = useState<{ start: [number, number]; end: [number, number] } | null>(null);
  const liquifyDragRef = useRef<{
    lastX: number;
    lastY: number;
    altKey: boolean;
    timer: number | null;
  } | null>(null);
  const [maskDrag, setMaskDrag] = useState<
    | { kind: 'brush'; points: Array<[number, number]> }
    | { kind: 'linear'; start: [number, number]; end: [number, number] }
    | { kind: 'radial'; center: [number, number]; edge: [number, number] }
    | null
  >(null);

  const liquifyRadiusNorm = Math.max(0.008, turingUi.liquifySize / 900);
  const repairRadiusNorm = Math.max(0.005, turingUi.repairSize / 1000);

  // Clean up liquify hold timer when tool closes or unmounts
  useEffect(() => {
    if (canvasTool !== 'liquify' && liquifyDragRef.current) {
      if (liquifyDragRef.current.timer !== null) {
        window.clearInterval(liquifyDragRef.current.timer);
      }
      liquifyDragRef.current = null;
    }
    if (canvasTool !== 'remove') {
      setRepairDrag(null);
      setRepairSourceHint(null);
    }
  }, [canvasTool]);

  // `[` / `]` brush size hotkeys when Liquify or Remove tool is active
  useEffect(() => {
    if (canvasTool !== 'liquify' && canvasTool !== 'remove') return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement
      ) {
        return;
      }
      if (e.key === '[' || e.key === ']') {
        const delta = e.key === ']' ? 6 : -6;
        if (canvasTool === 'liquify') {
          onUpdateTuringUi({
            liquifySize: Math.min(200, Math.max(5, turingUi.liquifySize + delta)),
          });
        } else {
          onUpdateTuringUi({
            repairSize: Math.min(120, Math.max(5, turingUi.repairSize + delta)),
          });
        }
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (canvasTool === 'liquify') {
          onLiquifyAction?.(e.shiftKey ? 'redo' : 'undo');
        } else if (canvasTool === 'remove') {
          onRepairAction?.(e.shiftKey ? 'redo' : 'undo');
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    canvasTool,
    turingUi.liquifySize,
    turingUi.repairSize,
    onUpdateTuringUi,
    onLiquifyAction,
    onRepairAction,
  ]);

  const maskDrawArmed =
    activeTab === 'adjust' &&
    localModeActive &&
    (customMaskUi.armedTool === 'brush' ||
      customMaskUi.armedTool === 'linear' ||
      customMaskUi.armedTool === 'radial' ||
      customMaskUi.armedTool === 'color-range');

  const primaryFrame = compareMode === 'before' && beforeFrame ? beforeFrame : afterFrame;

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const notify = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 100 && rect.height > 100) {
        const next = { width: Math.round(rect.width), height: Math.round(rect.height) };
        setContainerSize((prev) =>
          prev && prev.width === next.width && prev.height === next.height ? prev : next,
        );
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
    if (beforeHoldPrevModeRef.current === null) return;
    const restoreMode = beforeHoldPrevModeRef.current;
    beforeHoldPrevModeRef.current = null;
    onCycleCompare(restoreMode);
  };

  useEffect(() => {
    const onRelease = () => releaseHoldBefore.current();
    window.addEventListener('pointerup', onRelease, true);
    window.addEventListener('mouseup', onRelease, true);
    window.addEventListener('pointercancel', onRelease, true);
    window.addEventListener('blur', onRelease);
    return () => {
      window.removeEventListener('pointerup', onRelease, true);
      window.removeEventListener('mouseup', onRelease, true);
      window.removeEventListener('pointercancel', onRelease, true);
      window.removeEventListener('blur', onRelease);
    };
  }, []);

  const computedImgRect = (() => {
    const aspectSrc =
      photoExtent && photoExtent.width > 0 && photoExtent.height > 0 ? photoExtent : primaryFrame;
    if (!containerSize || !aspectSrc || aspectSrc.width <= 0 || aspectSrc.height <= 0) {
      return null;
    }
    const availW = Math.max(1, containerSize.width - 24);
    const availH = Math.max(1, containerSize.height - 24);
    const baseScale = Math.min(availW / aspectSrc.width, availH / aspectSrc.height);
    const dispW = aspectSrc.width * baseScale * zoom;
    const dispH = aspectSrc.height * baseScale * zoom;
    return {
      left: containerSize.width * 0.5 + pan.x - dispW * 0.5,
      top: containerSize.height * 0.5 + pan.y - dispH * 0.5,
      width: dispW,
      height: dispH,
    };
  })();

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !primaryFrame) return;
    const { width, height, rgba } = primaryFrame;
    if (rgba.length !== width * height * 4) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    const viewW = containerSize ? containerSize.width : width;
    const viewH = containerSize ? containerSize.height : height;
    const targetW = Math.max(1, Math.round(viewW * dpr));
    const targetH = Math.max(1, Math.round(viewH * dpr));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const imgRect = computedImgRect ?? { left: 0, top: 0, width: viewW, height: viewH };

    if (!glStateRef.current && !glFailedRef.current) {
      const init = initWebGl2(canvas);
      if (init) {
        glStateRef.current = init;
      } else {
        glFailedRef.current = true;
      }
    }

    const st = glStateRef.current;
    if (st) {
      const { gl } = st;
      const magFilter = zoom >= 4 ? gl.NEAREST : gl.LINEAR;
      gl.viewport(0, 0, targetW, targetH);
      gl.useProgram(st.program);
      gl.bindVertexArray(st.vao);

      if (afterFrame && afterFrame.rgba.length === afterFrame.width * afterFrame.height * 4) {
        uploadSlot(gl, 0, st.after, afterFrame.width, afterFrame.height, afterFrame.rgba, magFilter);
      } else {
        uploadSlot(gl, 0, st.after, width, height, rgba, magFilter);
      }

      const hasBefore = Boolean(
        beforeFrame && beforeFrame.rgba.length === beforeFrame.width * beforeFrame.height * 4,
      );
      if (hasBefore && beforeFrame) {
        uploadSlot(gl, 1, st.before, beforeFrame.width, beforeFrame.height, beforeFrame.rgba, magFilter);
      }

      const extentRef = photoExtent && photoExtent.width > 0 && photoExtent.height > 0 ? photoExtent : null;

      const hasBeforeRegion = Boolean(
        beforeRegionFrame &&
          compareMode !== 'none' &&
          beforeRegionFrame.fullWidth > 0 &&
          beforeRegionFrame.fullHeight > 0 &&
          (!extentRef ||
            (beforeRegionFrame.fullWidth === extentRef.width &&
              beforeRegionFrame.fullHeight === extentRef.height)) &&
          beforeRegionFrame.rgba.length === beforeRegionFrame.width * beforeRegionFrame.height * 4,
      );
      if (hasBeforeRegion && beforeRegionFrame) {
        uploadSlot(
          gl,
          4,
          st.beforeRegion,
          beforeRegionFrame.width,
          beforeRegionFrame.height,
          beforeRegionFrame.rgba,
          magFilter,
        );
        gl.uniform4f(
          st.uBeforeRegionRect,
          beforeRegionFrame.originX / beforeRegionFrame.fullWidth,
          beforeRegionFrame.originY / beforeRegionFrame.fullHeight,
          beforeRegionFrame.width / beforeRegionFrame.fullWidth,
          beforeRegionFrame.height / beforeRegionFrame.fullHeight,
        );
      }

      const hasOverlay = Boolean(
        overlayFrame && overlayFrame.rgba.length === overlayFrame.width * overlayFrame.height * 4,
      );
      if (hasOverlay && overlayFrame) {
        uploadSlot(gl, 3, st.overlay, overlayFrame.width, overlayFrame.height, overlayFrame.rgba, gl.LINEAR);
      }

      const warp = liveGpuPreview?.warpGrid ?? null;
      const hasWarp = Boolean(
        warp && warp.width > 0 && warp.height > 0 && warp.data.length === warp.width * warp.height * 2,
      );
      if (hasWarp && warp) {
        uploadWarpSlot(gl, 5, st.warpGrid, warp.width, warp.height, warp.data);
        gl.uniform2i(st.uWarpSize, warp.width, warp.height);
      }
      gl.uniform1i(st.uHasWarp, hasWarp ? 1 : 0);

      const blend = liveGpuPreview?.blend ?? null;
      const hasBlend = Boolean(
        blend &&
          blend.frame0.rgba.length === blend.frame0.width * blend.frame0.height * 4 &&
          blend.frame100.rgba.length === blend.frame100.width * blend.frame100.height * 4,
      );
      if (hasBlend && blend) {
        uploadSlot(gl, 6, st.blend0, blend.frame0.width, blend.frame0.height, blend.frame0.rgba, magFilter);
        uploadSlot(gl, 7, st.blend100, blend.frame100.width, blend.frame100.height, blend.frame100.rgba, magFilter);
        gl.uniform1f(st.uBlendT, blend.t);
      }
      gl.uniform1i(st.uHasBlend, hasBlend ? 1 : 0);

      const cd = liveGpuPreview?.colorDelta ?? null;
      const hasColorDelta = Boolean(
        cd &&
          (Math.abs(cd.liveExposure - cd.baseExposure) > 1e-4 ||
            Math.abs(cd.brightness) > 1e-4 ||
            Math.abs(cd.liveContrast - cd.baseContrast) > 1e-4 ||
            Math.abs(cd.highlights) > 1e-4 ||
            Math.abs(cd.shadows) > 1e-4 ||
            Math.abs(cd.whites) > 1e-4 ||
            Math.abs(cd.blacks) > 1e-4 ||
            Math.abs(cd.wbGains[0] - 1) > 1e-4 ||
            Math.abs(cd.wbGains[1] - 1) > 1e-4 ||
            Math.abs(cd.wbGains[2] - 1) > 1e-4 ||
            Math.abs(cd.liveVibrance - cd.baseVibrance) > 1e-4 ||
            Math.abs(cd.liveSaturation - cd.baseSaturation) > 1e-4 ||
            Math.abs(cd.vignette) > 1e-4),
      );
      if (hasColorDelta && cd) {
        gl.uniform4f(st.uCd0, cd.baseExposure, cd.liveExposure, cd.highlights, cd.shadows);
        gl.uniform4f(st.uCd1, cd.whites, cd.blacks, cd.vignette, cd.brightness);
        gl.uniform4f(st.uExpCon, cd.baseContrast, cd.liveContrast, 0, 0);
        gl.uniform3f(st.uWbGains, cd.wbGains[0], cd.wbGains[1], cd.wbGains[2]);
        gl.uniform4f(
          st.uVibSat,
          cd.baseVibrance,
          cd.liveVibrance,
          cd.baseSaturation,
          cd.liveSaturation,
        );
      }
      gl.uniform1i(st.uHasColorDelta, hasColorDelta ? 1 : 0);

      gl.uniform2f(st.uViewportCss, viewW, viewH);
      gl.uniform4f(st.uImgRectCss, imgRect.left, imgRect.top, imgRect.width, imgRect.height);
      gl.uniform1i(
        st.uCompareMode,
        compareMode === 'before' ? 1 : compareMode === 'split' ? 2 : 0,
      );
      gl.uniform1f(st.uSplitPos, splitPos);
      gl.uniform1i(st.uHasBefore, hasBefore ? 1 : 0);
      gl.uniform1i(st.uHasRegion, 0);
      gl.uniform1i(st.uHasBeforeRegion, hasBeforeRegion ? 1 : 0);
      gl.uniform1i(st.uHasOverlay, hasOverlay ? 1 : 0);

      gl.disable(gl.SCISSOR_TEST);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      if (compareMode !== 'before' && regionTiles.length > 0 && !hasBlend) {
        const activeKeys = new Set<string>();
        gl.enable(gl.SCISSOR_TEST);
        gl.uniform1i(st.uHasRegion, 1);
        for (const tile of regionTiles) {
          if (
            tile.fullWidth <= 0 ||
            tile.fullHeight <= 0 ||
            (extentRef && (tile.fullWidth !== extentRef.width || tile.fullHeight !== extentRef.height)) ||
            tile.rgba.length !== tile.width * tile.height * 4
          ) {
            continue;
          }
          const sx0 = Math.max(0, Math.floor((imgRect.left + (tile.originX / tile.fullWidth) * imgRect.width) * dpr));
          const sx1 = Math.min(targetW, Math.ceil((imgRect.left + ((tile.originX + tile.width) / tile.fullWidth) * imgRect.width) * dpr));
          const topPx0 = Math.max(0, Math.floor((imgRect.top + (tile.originY / tile.fullHeight) * imgRect.height) * dpr));
          const topPx1 = Math.min(targetH, Math.ceil((imgRect.top + ((tile.originY + tile.height) / tile.fullHeight) * imgRect.height) * dpr));
          if (sx1 <= sx0 || topPx1 <= topPx0) continue;

          const key = `${tile.originX},${tile.originY},${tile.width},${tile.height}`;
          activeKeys.add(key);
          let slot = st.tileSlots.get(key);
          if (!slot) {
            slot = createGlTex(gl, 2);
            st.tileSlots.set(key, slot);
          }
          uploadSlot(gl, 2, slot, tile.width, tile.height, tile.rgba, magFilter);
          gl.uniform4f(
            st.uRegionRect,
            tile.originX / tile.fullWidth,
            tile.originY / tile.fullHeight,
            tile.width / tile.fullWidth,
            tile.height / tile.fullHeight,
          );
          gl.scissor(sx0, targetH - topPx1, sx1 - sx0, topPx1 - topPx0);
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        }
        gl.disable(gl.SCISSOR_TEST);
        if (st.tileSlots.size > 64) {
          for (const [key, slot] of st.tileSlots.entries()) {
            if (!activeKeys.has(key) && st.tileSlots.size > 64) {
              gl.deleteTexture(slot.tex);
              st.tileSlots.delete(key);
            }
          }
        }
      }
      return;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = '#121214';
    ctx.fillRect(0, 0, targetW, targetH);
    const toClamped = (src: Uint8Array): Uint8ClampedArray<ArrayBuffer> =>
      src.buffer instanceof ArrayBuffer
        ? new Uint8ClampedArray(src.buffer, src.byteOffset, src.byteLength)
        : new Uint8ClampedArray(src);

    const tmp = document.createElement('canvas');
    tmp.width = width;
    tmp.height = height;
    tmp.getContext('2d')?.putImageData(new ImageData(toClamped(rgba), width, height), 0, 0);
    ctx.imageSmoothingEnabled = zoom < 4;
    ctx.drawImage(tmp, imgRect.left * dpr, imgRect.top * dpr, imgRect.width * dpr, imgRect.height * dpr);

    if (overlayFrame && overlayFrame.rgba.length === overlayFrame.width * overlayFrame.height * 4) {
      const ovTmp = document.createElement('canvas');
      ovTmp.width = overlayFrame.width;
      ovTmp.height = overlayFrame.height;
      ovTmp.getContext('2d')?.putImageData(
        new ImageData(toClamped(overlayFrame.rgba), overlayFrame.width, overlayFrame.height),
        0,
        0,
      );
      ctx.drawImage(ovTmp, imgRect.left * dpr, imgRect.top * dpr, imgRect.width * dpr, imgRect.height * dpr);
    }
  }, [
    primaryFrame,
    afterFrame,
    beforeFrame,
    regionTiles,
    beforeRegionFrame,
    overlayFrame,
    liveGpuPreview,
    compareMode,
    splitPos,
    containerSize,
    photoExtent,
    zoom,
    pan,
  ]);

  const handleWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    const curZoom = zoomLiveRef.current;
    const curPan = panLiveRef.current;
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    const nextZoom = Math.min(16, Math.max(0.1, curZoom * factor));
    if (nextZoom === curZoom) return;
    zoomLiveRef.current = nextZoom;
    const container = containerRef.current;
    if (container) {
      const rect = container.getBoundingClientRect();
      const mx = e.clientX - (rect.left + rect.width / 2);
      const my = e.clientY - (rect.top + rect.height / 2);
      const ratio = nextZoom / curZoom;
      const nextPan = {
        x: mx - (mx - curPan.x) * ratio,
        y: my - (my - curPan.y) * ratio,
      };
      panLiveRef.current = nextPan;
      onPanChange(nextPan);
    }
    onZoomChange(nextZoom);
  };

  const srcW = sourceDimensions?.width ?? primaryFrame?.width ?? 1000;
  const srcH = sourceDimensions?.height ?? primaryFrame?.height ?? 1000;

  const handleCropPointerDown = (e: React.MouseEvent, mode: CropDragHandle) => {
    e.stopPropagation();
    setCropDrag({
      mode,
      startX: e.clientX,
      startY: e.clientY,
      origCrop: { ...crop, rect: { ...crop.rect } },
    });
  };

  const handleCropRotateDown = (e: React.MouseEvent) => {
    if (!imageBoxRef.current) return;
    e.stopPropagation();
    const box = imageBoxRef.current.getBoundingClientRect();
    const cx = box.left + box.width * 0.5;
    const cy = box.top + box.height * 0.5;
    const startAngleDeg = (Math.atan2(e.clientY - cy, e.clientX - cx) * 180) / Math.PI;
    setCropRotateDrag({
      centerX: cx,
      centerY: cy,
      startAngleDeg,
      origCrop: { ...crop, rect: { ...crop.rect } },
    });
  };

  const updateCropDrag = (clientX: number, clientY: number, commit: boolean) => {
    if (!cropDrag || !imageBoxRef.current) return;
    const box = imageBoxRef.current.getBoundingClientRect();
    const dx = (clientX - cropDrag.startX) / Math.max(box.width, 1);
    const dy = (clientY - cropDrag.startY) / Math.max(box.height, 1);
    const nextCrop = dragCropInDisplaySpace(cropDrag.origCrop, cropDrag.mode, dx, dy, srcW, srcH);
    onCropChange(nextCrop, commit);
  };

  const updateCropRotate = (clientX: number, clientY: number, commit: boolean) => {
    if (!cropRotateDrag) return;
    const curAngleDeg =
      (Math.atan2(clientY - cropRotateDrag.centerY, clientX - cropRotateDrag.centerX) * 180) /
      Math.PI;
    let delta = curAngleDeg - cropRotateDrag.startAngleDeg;
    if (delta > 180) delta -= 360;
    if (delta < -180) delta += 360;
    const flipped = (cropRotateDrag.origCrop.flipH ? 1 : 0) ^ (cropRotateDrag.origCrop.flipV ? 1 : 0);
    const signedDelta = flipped ? -delta : delta;
    const nextStraighten = Math.max(
      -45,
      Math.min(45, Math.round((cropRotateDrag.origCrop.straighten + signedDelta) * 10) / 10),
    );
    const nextCrop = constrainCrop(
      { ...cropRotateDrag.origCrop, straighten: nextStraighten },
      srcW,
      srcH,
    );
    onCropChange(nextCrop, commit);
  };

  return (
    <main
      ref={containerRef}
      onWheel={handleWheel}
      onContextMenu={(e) => {
        if (activeTab === 'aiCreative' && turingUi.aiCreativeMode === 'object') {
          e.preventDefault();
        }
      }}
      onMouseDown={(e) => {
        if (activeTab === 'crop' && turingUi.cropStraightenTool && imageBoxRef.current && e.button === 0) {
          const box = imageBoxRef.current.getBoundingClientRect();
          if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
            const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
            const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
            setStraightenLine({ start: [nx, ny], end: [nx, ny] });
            return;
          }
        }
        if (activeTab === 'aiCreative' && canvasTool === 'none' && imageBoxRef.current) {
          const box = imageBoxRef.current.getBoundingClientRect();
          if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
            const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
            const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
            if (turingUi.aiCreativeMode === 'object') {
              if (aiCreativeState?.busy) return;
              if (e.button === 0) {
                setAiBoxDrag({ start: [nx, ny], end: [nx, ny] });
                return;
              }
              if (e.button === 2) {
                e.preventDefault();
                onAiObjectPoint?.(nx, ny, false);
                return;
              }
            }
            if (turingUi.aiCreativeMode === 'passerby' && e.button === 0) {
              if (aiCreativeState?.busy) return;
              const hit = aiCreativeState?.passerbyCandidates.find(
                (c) => nx >= c.bboxNorm[0] && nx <= c.bboxNorm[2] && ny >= c.bboxNorm[1] && ny <= c.bboxNorm[3],
              );
              if (hit) {
                onAiPasserbyToggle?.(hit.id);
              }
              return;
            }
          }
        }
        if (maskDrawArmed && imageBoxRef.current && e.button === 0) {
          const box = imageBoxRef.current.getBoundingClientRect();
          if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
            const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
            const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
            if (customMaskUi.armedTool === 'color-range') {
              onMaskColorPick(nx, ny);
            } else if (customMaskUi.armedTool === 'brush') {
              setMaskDrag({ kind: 'brush', points: [[nx, ny]] });
            } else if (customMaskUi.armedTool === 'linear') {
              setMaskDrag({ kind: 'linear', start: [nx, ny], end: [nx, ny] });
            } else if (customMaskUi.armedTool === 'radial') {
              setMaskDrag({ kind: 'radial', center: [nx, ny], edge: [nx, ny] });
            }
            return;
          }
        }
        if (canvasTool === 'liquify' && imageBoxRef.current && e.button === 0) {
          const box = imageBoxRef.current.getBoundingClientRect();
          if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
            const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
            const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
            onLiquifyStrokeBegin?.();
            const resolveMode = (): 'push' | 'reconstruct' | 'twirl' | 'pucker' | 'bloat' | 'freeze' | 'thaw' => {
              if (e.altKey && turingUi.liquifyTool === 'bloat') return 'pucker';
              if (e.altKey && turingUi.liquifyTool === 'pucker') return 'bloat';
              return turingUi.liquifyTool;
            };
            const mode = resolveMode();
            const dir = e.altKey && turingUi.liquifyTool === 'twirl' ? -1 : 1;
            const makeDab = (x: number, y: number, dx: number, dy: number) => ({
              mode,
              x,
              y,
              dx,
              dy,
              radius: liquifyRadiusNorm,
              pressure: turingUi.liquifyPressure / 100,
              rate: turingUi.liquifyRate / 100,
              direction: dir,
              pinEdges: turingUi.liquifyPinEdges,
            });
            // Stationary tools (twirl/pucker/bloat/reconstruct/freeze/thaw) act immediately + repeat while held
            if (mode !== 'push') {
              onLiquifyDabs?.([makeDab(nx, ny, 0, 0)], true);
            }
            const timer =
              mode === 'twirl' || mode === 'pucker' || mode === 'bloat'
                ? window.setInterval(() => {
                    const cur = liquifyDragRef.current;
                    if (!cur) return;
                    onLiquifyDabs?.([makeDab(cur.lastX, cur.lastY, 0, 0)], true);
                  }, 55)
                : null;
            liquifyDragRef.current = { lastX: nx, lastY: ny, altKey: e.altKey, timer };
            setToolHover([nx, ny]);
            return;
          }
        }
        if (canvasTool === 'remove' && imageBoxRef.current) {
          const box = imageBoxRef.current.getBoundingClientRect();
          if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
            const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
            const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
            if (e.button !== 0) return;
            if (e.altKey && (turingUi.repairMode === 'stamp' || turingUi.repairMode === 'patch')) {
              setRepairSource([nx, ny]);
              setRepairSourceHint(null);
              return;
            }
            if (turingUi.repairMode === 'stamp' && !repairSource) {
              setRepairSourceHint('请先按住 Alt + 左键点击画布，设置仿制图章的取样源点');
              return;
            }
            setRepairSourceHint(null);
            const offset: [number, number] | undefined =
              repairSource && (turingUi.repairMode === 'stamp' || turingUi.repairMode === 'patch')
                ? [repairSource[0] - nx, repairSource[1] - ny]
                : undefined;
            setRepairDrag({ points: [[nx, ny]], offset });
            setToolHover([nx, ny]);
            return;
          }
        }
        if (pointPicking && imageBoxRef.current && e.button === 0) {
          const box = imageBoxRef.current.getBoundingClientRect();
          if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
            const nx = (e.clientX - box.left) / box.width;
            const ny = (e.clientY - box.top) / box.height;
            onPointColorPick(nx, ny);
            return;
          }
        }
        if (compareMode === 'split' && imageBoxRef.current) {
          const box = imageBoxRef.current.getBoundingClientRect();
          const splitClientX = box.left + box.width * splitPos;
          if (Math.abs(e.clientX - splitClientX) < 12) {
            setDraggingSplit(true);
            return;
          }
        }
        setPanDrag({ startX: e.clientX, startY: e.clientY, origX: pan.x, origY: pan.y });
      }}
      onMouseMove={(e) => {
        if (straightenLine && imageBoxRef.current) {
          const box = imageBoxRef.current.getBoundingClientRect();
          const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
          const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
          setStraightenLine({ ...straightenLine, end: [nx, ny] });
          return;
        }
        if (aiBoxDrag && imageBoxRef.current) {
          const box = imageBoxRef.current.getBoundingClientRect();
          const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
          const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
          setAiBoxDrag({ ...aiBoxDrag, end: [nx, ny] });
          return;
        }
        if (maskDrawArmed && imageBoxRef.current) {
          const box = imageBoxRef.current.getBoundingClientRect();
          const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
          const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
          setMaskHover([nx, ny]);
          if (maskDrag) {
            if (maskDrag.kind === 'brush') {
              const last = maskDrag.points[maskDrag.points.length - 1];
              if (!last || Math.hypot(nx - last[0], ny - last[1]) >= 0.008) {
                if (maskDrag.points.length < 120) {
                  setMaskDrag({ kind: 'brush', points: [...maskDrag.points, [nx, ny]] });
                }
              }
            } else if (maskDrag.kind === 'linear') {
              setMaskDrag({ ...maskDrag, end: [nx, ny] });
            } else if (maskDrag.kind === 'radial') {
              setMaskDrag({ ...maskDrag, edge: [nx, ny] });
            }
            return;
          }
        } else if (maskHover) {
          setMaskHover(null);
        }
        if ((canvasTool === 'liquify' || canvasTool === 'remove') && imageBoxRef.current) {
          const box = imageBoxRef.current.getBoundingClientRect();
          if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
            const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
            const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
            setToolHover([nx, ny]);
            if (canvasTool === 'liquify' && liquifyDragRef.current) {
              const drag = liquifyDragRef.current;
              const dist = Math.hypot(nx - drag.lastX, ny - drag.lastY);
              const step = Math.max(0.0035, liquifyRadiusNorm * 0.22);
              if (dist >= step) {
                const nSteps = Math.min(16, Math.max(1, Math.ceil(dist / step)));
                const ddx = (nx - drag.lastX) / nSteps;
                const ddy = (ny - drag.lastY) / nSteps;
                const mode =
                  drag.altKey && turingUi.liquifyTool === 'bloat'
                    ? 'pucker'
                    : drag.altKey && turingUi.liquifyTool === 'pucker'
                      ? 'bloat'
                      : turingUi.liquifyTool;
                const dir = drag.altKey && turingUi.liquifyTool === 'twirl' ? -1 : 1;
                const dabs = [];
                for (let k = 1; k <= nSteps; k++) {
                  const px = drag.lastX + ddx * k;
                  const py = drag.lastY + ddy * k;
                  dabs.push({
                    mode,
                    x: px,
                    y: py,
                    dx: ddx,
                    dy: ddy,
                    radius: liquifyRadiusNorm,
                    pressure: turingUi.liquifyPressure / 100,
                    rate: turingUi.liquifyRate / 100,
                    direction: dir,
                    pinEdges: turingUi.liquifyPinEdges,
                  });
                }
                drag.lastX = nx;
                drag.lastY = ny;
                onLiquifyDabs?.(dabs, true);
              }
              return;
            }
            if (canvasTool === 'remove' && repairDrag) {
              const last = repairDrag.points[repairDrag.points.length - 1];
              const step = Math.max(0.004, repairRadiusNorm * 0.35);
              if (!last || Math.hypot(nx - last[0], ny - last[1]) >= step) {
                if (repairDrag.points.length < 240) {
                  setRepairDrag({ ...repairDrag, points: [...repairDrag.points, [nx, ny]] });
                }
              }
              return;
            }
          } else if (toolHover) {
            setToolHover(null);
          }
        } else if (toolHover) {
          setToolHover(null);
        }
        if (draggingSplit && imageBoxRef.current) {
          const box = imageBoxRef.current.getBoundingClientRect();
          setSplitPos(Math.min(0.98, Math.max(0.02, (e.clientX - box.left) / box.width)));
        } else if (cropRotateDrag) {
          updateCropRotate(e.clientX, e.clientY, false);
        } else if (cropDrag) {
          updateCropDrag(e.clientX, e.clientY, false);
        } else if (panDrag) {
          onPanChange({
            x: panDrag.origX + (e.clientX - panDrag.startX),
            y: panDrag.origY + (e.clientY - panDrag.startY),
          });
        }
      }}
      onMouseUp={(e) => {
        if (liquifyDragRef.current) {
          if (liquifyDragRef.current.timer !== null) {
            window.clearInterval(liquifyDragRef.current.timer);
          }
          liquifyDragRef.current = null;
          // Trigger final settled high-quality Catmull-Rom pass + freeze overlay refresh
          onLiquifyDabs?.([], false);
        }
        if (straightenLine && imageBoxRef.current) {
          const line = straightenLine;
          setStraightenLine(null);
          const box = imageBoxRef.current.getBoundingClientRect();
          const dxPx = (line.end[0] - line.start[0]) * box.width;
          const dyPx = (line.end[1] - line.start[1]) * box.height;
          if (Math.hypot(dxPx, dyPx) > 12) {
            let deg = (Math.atan2(dyPx, dxPx) * 180) / Math.PI;
            // Snap to nearest horizontal (0 / ±180) or vertical (±90) axis
            while (deg > 45) deg -= 90;
            while (deg < -45) deg += 90;
            const flipped = (crop.flipH ? 1 : 0) ^ (crop.flipV ? 1 : 0);
            const delta = flipped ? deg : -deg;
            const nextAngle = Math.max(
              -45,
              Math.min(45, Math.round((crop.straighten + delta) * 10) / 10),
            );
            onCropChange(constrainCrop({ ...crop, straighten: nextAngle }, srcW, srcH), true);
            onUpdateTuringUi({ cropStraightenTool: false });
          }
          return;
        }
        if (aiBoxDrag) {
          const committedBox = aiBoxDrag;
          setAiBoxDrag(null);
          const dx = Math.abs(committedBox.end[0] - committedBox.start[0]);
          const dy = Math.abs(committedBox.end[1] - committedBox.start[1]);
          if (dx > 0.015 || dy > 0.015) {
            onAiObjectBox?.([
              Math.min(committedBox.start[0], committedBox.end[0]),
              Math.min(committedBox.start[1], committedBox.end[1]),
              Math.max(committedBox.start[0], committedBox.end[0]),
              Math.max(committedBox.start[1], committedBox.end[1]),
            ]);
          } else {
            onAiObjectPoint?.(committedBox.start[0], committedBox.start[1], true);
          }
          return;
        }
        if (repairDrag && repairDrag.points.length > 0) {
          const committed = repairDrag;
          setRepairDrag(null);
          const manualMode: 'spot' | 'patch' | 'stamp' =
            turingUi.repairMode === 'patch' || turingUi.repairMode === 'stamp'
              ? turingUi.repairMode
              : 'spot';
          if (onRepairStroke) {
            onRepairStroke({
              mode: manualMode,
              blendMode: turingUi.repairBlendMode,
              points: committed.points,
              radius: repairRadiusNorm,
              feather: Math.max(0.05, 1 - turingUi.repairDensity / 100),
              opacity: Math.max(0.05, turingUi.repairPressure / 100),
              sourceOffset: committed.offset,
            });
          } else {
            onRemoveClick(committed.points[0][0], committed.points[0][1]);
          }
        }
        if (maskDrag) {
          if (maskDrag.kind === 'brush' && maskDrag.points.length > 0) {
            onCommitMaskGeometry({
              kind: 'brush',
              points: maskDrag.points,
              radius: customMaskUi.brushRadius,
              feather: customMaskUi.feather,
              density: customMaskUi.density,
            });
          } else if (
            maskDrag.kind === 'linear' &&
            Math.hypot(maskDrag.end[0] - maskDrag.start[0], maskDrag.end[1] - maskDrag.start[1]) > 0.01
          ) {
            onCommitMaskGeometry({
              kind: 'linear',
              start: maskDrag.start,
              end: maskDrag.end,
              feather: customMaskUi.feather,
              density: customMaskUi.density,
            });
          } else if (maskDrag.kind === 'radial') {
            const rx = Math.max(0.03, Math.abs(maskDrag.edge[0] - maskDrag.center[0]));
            const ry = Math.max(0.03, Math.abs(maskDrag.edge[1] - maskDrag.center[1]));
            onCommitMaskGeometry({
              kind: 'radial',
              center: maskDrag.center,
              radii: [Math.min(1, rx), Math.min(1, ry)],
              feather: customMaskUi.feather,
              density: customMaskUi.density,
            });
          }
          setMaskDrag(null);
        }
        if (cropRotateDrag) {
          updateCropRotate(e.clientX, e.clientY, true);
        }
        if (cropDrag) {
          updateCropDrag(e.clientX, e.clientY, true);
        }
        setDraggingSplit(false);
        setPanDrag(null);
        setCropDrag(null);
        setCropRotateDrag(null);
      }}
      onMouseLeave={() => {
        if (liquifyDragRef.current) {
          if (liquifyDragRef.current.timer !== null) {
            window.clearInterval(liquifyDragRef.current.timer);
          }
          liquifyDragRef.current = null;
          onLiquifyDabs?.([], false);
        }
        setToolHover(null);
        setRepairDrag(null);
        setMaskHover(null);
        setMaskDrag(null);
        setDraggingSplit(false);
        setPanDrag(null);
        setCropDrag(null);
        setCropRotateDrag(null);
        setStraightenLine(null);
      }}
      className="flex-1 relative bg-black overflow-hidden flex items-center justify-center select-none"
    >
      {/* Top-left floating tool pill (液化 / 修补) */}
      {primaryFrame && (
        <div className="absolute top-3 left-3 z-20 flex flex-col items-start gap-2">
          <div className="flex items-center bg-[#1C1C20]/95 border border-[#2C2C34] rounded-lg p-1 gap-1 shadow-lg">
            <button
              type="button"
              onClick={() => onCanvasToolChange(canvasTool === 'liquify' ? 'none' : 'liquify')}
              title="液化工具"
              className={`w-7 h-7 rounded flex items-center justify-center transition ${
                canvasTool === 'liquify'
                  ? 'bg-[#EE2B5B] text-white'
                  : 'text-[#B4B4C0] hover:bg-[#2A2A32] hover:text-white'
              }`}
            >
              <Droplet className="w-3.5 h-3.5" />
            </button>
            <div className="w-px h-4 bg-[#2E2E36]" />
            <button
              type="button"
              onClick={() => onCanvasToolChange(canvasTool === 'remove' ? 'none' : 'remove')}
              title="污点消除 / 修补画笔"
              className={`w-7 h-7 rounded flex items-center justify-center transition ${
                canvasTool === 'remove'
                  ? 'bg-[#EE2B5B] text-white'
                  : 'text-[#B4B4C0] hover:bg-[#2A2A32] hover:text-white'
              }`}
            >
              <Eraser className="w-3.5 h-3.5" />
            </button>
          </div>

          {canvasTool === 'liquify' && (
            <div
              onMouseDown={(e) => e.stopPropagation()}
              className="w-60 rounded-lg bg-[#1A1A1E]/95 border border-[#2D2D36] shadow-2xl p-3 space-y-2.5 text-xs backdrop-blur"
            >
              <div className="flex items-center justify-between">
                <span className="font-medium text-white">液化</span>
                <button
                  type="button"
                  onClick={() => onCanvasToolChange('none')}
                  className="text-[#7E7E8A] hover:text-white"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
              <div className="grid grid-cols-4 gap-1">
                {LIQUIFY_MODES.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => onUpdateTuringUi({ liquifyTool: m.id })}
                    className={`py-1 rounded text-[10px] border transition ${
                      turingUi.liquifyTool === m.id
                        ? 'border-[#EE2B5B] bg-[#2D1820] text-white'
                        : 'border-[#2A2A32] bg-[#131315] text-[#9A9AA6] hover:text-white'
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
              <ResetSlider
                label="大小"
                value={turingUi.liquifySize}
                min={5}
                max={200}
                step={1}
                defaultValue={45}
                onChange={(v) => onUpdateTuringUi({ liquifySize: v })}
              />
              <ResetSlider
                label="压力"
                value={turingUi.liquifyPressure}
                min={1}
                max={100}
                step={1}
                defaultValue={50}
                onChange={(v) => onUpdateTuringUi({ liquifyPressure: v })}
              />
              <ResetSlider
                label="速率"
                value={turingUi.liquifyRate}
                min={1}
                max={100}
                step={1}
                defaultValue={60}
                onChange={(v) => onUpdateTuringUi({ liquifyRate: v })}
              />
              <TuringSwitch
                label="固定边缘"
                checked={turingUi.liquifyPinEdges}
                onChange={(v) => {
                  onUpdateTuringUi({ liquifyPinEdges: v });
                  onLiquifyAction?.('pinEdges', v);
                }}
              />
              <div className="grid grid-cols-3 gap-1 pt-0.5">
                <button
                  type="button"
                  disabled={!liquifyStatus?.canUndo}
                  onClick={() => onLiquifyAction?.('undo')}
                  className="py-1 rounded bg-[#222228] hover:bg-[#2C2C34] disabled:opacity-40 text-[#D2D2DA] text-[10px]"
                >
                  撤销
                </button>
                <button
                  type="button"
                  disabled={!liquifyStatus?.canRedo}
                  onClick={() => onLiquifyAction?.('redo')}
                  className="py-1 rounded bg-[#222228] hover:bg-[#2C2C34] disabled:opacity-40 text-[#D2D2DA] text-[10px]"
                >
                  重做
                </button>
                <button
                  type="button"
                  disabled={!liquifyStatus?.active && !liquifyStatus?.hasFreeze}
                  onClick={() => onLiquifyAction?.('reset')}
                  className="py-1 rounded bg-[#222228] hover:bg-[#2C2C34] disabled:opacity-40 text-[#D2D2DA] text-[10px]"
                >
                  重置
                </button>
              </div>
              <p className="text-[10px] text-[#7E7E8A] leading-snug">
                快捷键：[ / ] 调大小，按住 Alt 反向旋转/缩放。
              </p>
              <div className="grid grid-cols-2 gap-1.5 pt-0.5">
                <button
                  type="button"
                  onClick={() => {
                    onLiquifyAction?.('cancel');
                    onCanvasToolChange('none');
                  }}
                  className="py-1 rounded bg-[#24242A] hover:bg-[#2F2F38] text-[#D2D2DA] text-[11px]"
                >
                  取消
                </button>
                <button
                  type="button"
                  onClick={() => {
                    onLiquifyAction?.('commit');
                    onCanvasToolChange('none');
                  }}
                  className="py-1 rounded bg-[#EE2B5B] hover:bg-[#FF3B6B] text-white font-medium text-[11px]"
                >
                  确认
                </button>
              </div>
            </div>
          )}

          {canvasTool === 'remove' && (
            <div
              onMouseDown={(e) => e.stopPropagation()}
              className="w-60 rounded-lg bg-[#1A1A1E]/95 border border-[#2D2D36] shadow-2xl p-3 space-y-2 text-xs backdrop-blur"
            >
              <div className="flex items-center justify-between">
                <span className="font-medium text-white">
                  修补 / 仿制图章
                  {repairStatus && repairStatus.count > 0 && (
                    <span className="ml-1.5 text-[10px] text-[#EE2B5B] font-normal">
                      ({repairStatus.count})
                    </span>
                  )}
                </span>
                <button
                  type="button"
                  onClick={() => onCanvasToolChange('none')}
                  className="text-[#7E7E8A] hover:text-white"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
              <div className="grid grid-cols-3 gap-1">
                {(
                  [
                    { id: 'spot', label: '智能消除' },
                    { id: 'patch', label: '修补' },
                    { id: 'stamp', label: '仿制图章' },
                  ] as const
                ).map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => {
                      onUpdateTuringUi({ repairMode: m.id });
                      setRepairSourceHint(null);
                    }}
                    className={`py-1 rounded text-[10px] border transition ${
                      turingUi.repairMode === m.id
                        ? 'border-[#EE2B5B] bg-[#2D1820] text-white'
                        : 'border-[#2A2A32] bg-[#131315] text-[#9A9AA6]'
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
              {turingUi.repairMode === 'stamp' && (
                <div className="space-y-1">
                  <div className="text-[10px] text-[#8E8E98]">混合模式</div>
                  <div className="grid grid-cols-5 gap-1">
                    {(
                      [
                        { id: 'normal', label: '正常' },
                        { id: 'multiply', label: '叠底' },
                        { id: 'screen', label: '滤色' },
                        { id: 'darken', label: '变暗' },
                        { id: 'lighten', label: '变亮' },
                      ] as const
                    ).map((b) => (
                      <button
                        key={b.id}
                        type="button"
                        onClick={() => onUpdateTuringUi({ repairBlendMode: b.id })}
                        className={`py-0.5 rounded text-[10px] border transition ${
                          turingUi.repairBlendMode === b.id
                            ? 'border-[#EE2B5B] bg-[#2D1820] text-white'
                            : 'border-[#2A2A32] bg-[#131315] text-[#9A9AA6]'
                        }`}
                      >
                        {b.label}
                      </button>
                    ))}
                  </div>
                </div>
              )}
              <ResetSlider
                label="大小"
                value={turingUi.repairSize}
                min={5}
                max={120}
                step={1}
                defaultValue={28}
                onChange={(v) => onUpdateTuringUi({ repairSize: v })}
              />
              <ResetSlider
                label="硬度/密度"
                value={turingUi.repairDensity}
                min={0}
                max={100}
                step={1}
                defaultValue={65}
                onChange={(v) => onUpdateTuringUi({ repairDensity: v })}
              />
              <ResetSlider
                label="不透明度"
                value={turingUi.repairPressure}
                min={1}
                max={100}
                step={1}
                defaultValue={85}
                onChange={(v) => onUpdateTuringUi({ repairPressure: v })}
              />
              <TuringSwitch
                label="显示取样参考线"
                checked={turingUi.repairShowGuides}
                onChange={(v) => onUpdateTuringUi({ repairShowGuides: v })}
              />
              <div className="grid grid-cols-3 gap-1 pt-0.5">
                <button
                  type="button"
                  disabled={!repairStatus?.canUndo}
                  onClick={() => onRepairAction?.('undo')}
                  className="py-1 rounded bg-[#222228] hover:bg-[#2C2C34] disabled:opacity-40 text-[#D2D2DA] text-[10px]"
                >
                  撤销
                </button>
                <button
                  type="button"
                  disabled={!repairStatus?.canRedo}
                  onClick={() => onRepairAction?.('redo')}
                  className="py-1 rounded bg-[#222228] hover:bg-[#2C2C34] disabled:opacity-40 text-[#D2D2DA] text-[10px]"
                >
                  重做
                </button>
                <button
                  type="button"
                  disabled={!repairStatus?.active}
                  onClick={() => onRepairAction?.('clear')}
                  className="py-1 rounded bg-[#222228] hover:bg-[#2C2C34] disabled:opacity-40 text-[#D2D2DA] text-[10px]"
                >
                  清空
                </button>
              </div>
              {onOpenAiCreativeTab && (
                <button
                  type="button"
                  onClick={() => {
                    onCanvasToolChange('none');
                    onOpenAiCreativeTab();
                  }}
                  className="w-full py-1.5 rounded bg-[#23171D] hover:bg-[#311D27] border border-[#462332] text-[10px] text-[#F29CB5] flex items-center justify-center gap-1 transition"
                >
                  <Sparkles className="w-3 h-3" />
                  <span>大面积去杂物 / 去路人 → AI 创意</span>
                </button>
              )}
              {repairSourceHint ? (
                <p className="text-[10px] text-[#F5B041] leading-snug">{repairSourceHint}</p>
              ) : (
                <p className="text-[10px] text-[#8E8E98] leading-snug">
                  {turingUi.repairMode === 'spot'
                    ? '点按或涂抹瑕疵即可自动寻找最优纹理并无痕融合；[ / ] 调画笔大小。'
                    : '按住 Alt + 点击设置取样源点，再涂抹目标区域（修补自动匹配光影，图章直接复制纹理）。'}
                </p>
              )}
            </div>
          )}
        </div>
      )}

      {/* Top-right floating Presets bar & drawer */}
      {primaryFrame && (
        <div
          onMouseDown={(e) => e.stopPropagation()}
          className="absolute top-3 right-3 z-20 flex flex-col items-end"
        >
          <div className="h-8 px-2.5 rounded-md bg-[#1C1C20]/95 border border-[#2C2C34] flex items-center gap-3 text-xs text-[#E2E2EA] shadow-lg">
            <button
              type="button"
              onClick={() => setPresetOpen((v) => !v)}
              className="hover:text-white font-medium"
            >
              预设
            </button>
            <button
              type="button"
              onClick={() => setPresetOpen((v) => !v)}
              className="text-[#8E8E98] hover:text-white"
              title="管理预设"
            >
              <MoreHorizontal className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setPresetOpen((v) => !v)}
              className="text-[#8E8E98] hover:text-white"
              title={presetOpen ? '收起预设面板' : '展开预设面板'}
            >
              {presetOpen ? (
                <ChevronRight className="w-3.5 h-3.5" />
              ) : (
                <ChevronLeft className="w-3.5 h-3.5" />
              )}
            </button>
          </div>

          {presetOpen && (
            <div className="mt-1.5 w-60 rounded-lg bg-[#1A1A1E]/95 border border-[#2E2E36] shadow-2xl p-2.5 space-y-2.5 backdrop-blur">
              <form
                className="flex gap-1"
                onSubmit={(e) => {
                  e.preventDefault();
                  if (!presetName.trim()) return;
                  onSavePreset(presetName.trim());
                  setPresetName('');
                }}
              >
                <input
                  type="text"
                  value={presetName}
                  onChange={(e) => setPresetName(e.target.value)}
                  placeholder="新预设名称..."
                  className="flex-1 min-w-0 bg-[#111113] border border-[#2C2C34] focus:border-[#EE2B5B] rounded px-2 py-1 text-xs outline-none text-white"
                />
                <button
                  type="submit"
                  className="px-2 py-1 rounded bg-[#EE2B5B] hover:bg-[#FF3B6B] text-white text-xs font-medium flex items-center gap-0.5 shrink-0"
                >
                  <Plus className="w-3 h-3" />
                  <span>保存</span>
                </button>
              </form>

              <div className="max-h-56 overflow-y-auto space-y-1">
                {presets.length === 0 ? (
                  <div className="text-[11px] text-[#6E6E78] text-center py-4">
                    暂无本地预设，可输入名称保存当前参数
                  </div>
                ) : (
                  presets.map((preset) => (
                    <div
                      key={preset.path}
                      className="flex items-center justify-between gap-1 bg-[#141416] border border-[#26262E] hover:border-[#EE2B5B]/70 rounded px-2 py-1.5"
                    >
                      <button
                        type="button"
                        onClick={() => onApplyPreset(preset.path)}
                        className="flex-1 text-left text-xs text-[#E8E8EE] hover:text-white truncate"
                      >
                        {preset.name}
                      </button>
                      <button
                        type="button"
                        onClick={() => onDeletePreset(preset.path)}
                        className="text-[#787882] hover:text-[#EE2B5B] p-0.5"
                        title="删除预设"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  ))
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Main Canvas or Loading / Empty Workspace */}
      {!primaryFrame ? (
        photoLoading ? (
          <div className="relative flex flex-col items-center justify-center gap-3">
            {loadingThumbUrl && (
              <img
                src={loadingThumbUrl}
                alt=""
                className="max-w-[calc(100vw-385px)] max-h-[calc(100vh-195px)] object-contain opacity-75 shadow-2xl"
              />
            )}
            <div className="flex items-center gap-2 px-3 py-1.5 rounded-md bg-[#18181C]/90 border border-[#2C2C34] text-xs text-[#E4E4EA] shadow-lg">
              <span className="w-3 h-3 rounded-full border-2 border-[#EE2B5B] border-t-transparent animate-spin" />
              <span>正在载入照片...</span>
            </div>
          </div>
        ) : (
        <div className="flex flex-col items-center gap-3 text-[#787882]">
          <div className="w-16 h-16 rounded-2xl bg-[#161619] border border-[#26262C] flex items-center justify-center shadow-lg">
            <Sparkles className="w-8 h-8 text-[#EE2B5B]" />
          </div>
          <p className="text-xs text-[#8E8E98]">添加照片以开始修图</p>
          <div className="flex items-center gap-2 mt-1">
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
        const imgRect = computedImgRect ?? { left: 0, top: 0, width: primaryFrame.width, height: primaryFrame.height };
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
                      : panDrag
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
              boxDrag={aiBoxDrag}
              frameWidth={primaryFrame.width}
              frameHeight={primaryFrame.height}
            />
          )}

          {/* Liquify / Clone Stamp / Heal Live Brush Cursor, Stroke Ribbon & Source Guides */}
          {(canvasTool === 'liquify' || canvasTool === 'remove') && (() => {
            const svgW = primaryFrame.width;
            const svgH = primaryFrame.height;
            const minEdge = Math.min(svgW, svgH);
            const unitStroke = Math.max(1.5, minEdge * 0.0022);
            const activeRadius =
              (canvasTool === 'liquify' ? liquifyRadiusNorm : repairRadiusNorm) * minEdge;
            const liveSourcePt =
              canvasTool === 'remove' && (turingUi.repairMode === 'stamp' || turingUi.repairMode === 'patch')
                ? repairDrag?.offset && toolHover
                  ? ([toolHover[0] + repairDrag.offset[0], toolHover[1] + repairDrag.offset[1]] as [number, number])
                  : repairSource
                : null;
            return (
              <svg
                viewBox={`0 0 ${svgW} ${svgH}`}
                className="absolute inset-0 w-full h-full pointer-events-none"
              >
                {canvasTool === 'remove' && repairDrag && repairDrag.points.length > 0 && (
                  <path
                    d={repairDrag.points
                      .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt[0] * svgW} ${pt[1] * svgH}`)
                      .join(' ')}
                    fill="none"
                    stroke="rgba(238, 43, 91, 0.50)"
                    strokeWidth={Math.max(4, repairRadiusNorm * 2 * minEdge)}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                )}
                {canvasTool === 'remove' && turingUi.repairShowGuides && liveSourcePt && (
                  <g>
                    {toolHover && (
                      <line
                        x1={liveSourcePt[0] * svgW}
                        y1={liveSourcePt[1] * svgH}
                        x2={toolHover[0] * svgW}
                        y2={toolHover[1] * svgH}
                        stroke="rgba(56, 217, 245, 0.75)"
                        strokeWidth={unitStroke}
                        strokeDasharray={`${unitStroke * 4} ${unitStroke * 3}`}
                      />
                    )}
                    <circle
                      cx={liveSourcePt[0] * svgW}
                      cy={liveSourcePt[1] * svgH}
                      r={Math.max(4, activeRadius * 0.4)}
                      fill="none"
                      stroke="#38D9F5"
                      strokeWidth={unitStroke * 1.1}
                    />
                    <line
                      x1={liveSourcePt[0] * svgW - unitStroke * 5}
                      y1={liveSourcePt[1] * svgH}
                      x2={liveSourcePt[0] * svgW + unitStroke * 5}
                      y2={liveSourcePt[1] * svgH}
                      stroke="#38D9F5"
                      strokeWidth={unitStroke * 1.1}
                    />
                    <line
                      x1={liveSourcePt[0] * svgW}
                      y1={liveSourcePt[1] * svgH - unitStroke * 5}
                      x2={liveSourcePt[0] * svgW}
                      y2={liveSourcePt[1] * svgH + unitStroke * 5}
                      stroke="#38D9F5"
                      strokeWidth={unitStroke * 1.1}
                    />
                  </g>
                )}
                {toolHover && (
                  <g>
                    <circle
                      cx={toolHover[0] * svgW}
                      cy={toolHover[1] * svgH}
                      r={Math.max(4, activeRadius)}
                      fill="none"
                      stroke="rgba(0, 0, 0, 0.65)"
                      strokeWidth={unitStroke * 1.8}
                    />
                    <circle
                      cx={toolHover[0] * svgW}
                      cy={toolHover[1] * svgH}
                      r={Math.max(4, activeRadius)}
                      fill="none"
                      stroke={
                        canvasTool === 'liquify' && turingUi.liquifyTool === 'freeze'
                          ? '#EE2B5B'
                          : canvasTool === 'liquify' && turingUi.liquifyTool === 'thaw'
                            ? '#38D9F5'
                            : '#FFFFFF'
                      }
                      strokeWidth={unitStroke}
                    />
                    <circle
                      cx={toolHover[0] * svgW}
                      cy={toolHover[1] * svgH}
                      r={Math.max(1.5, unitStroke * 1.1)}
                      fill="#FFFFFF"
                    />
                  </g>
                )}
              </svg>
            );
          })()}

          {/* Custom Mask Overlay + Live Drag Guides + Brush Cursor */}
          {(maskDrawArmed ||
            (customMaskUi.overlay &&
              (customMaskUi.areaScope === 'custom' ||
                (customMaskUi.areaScope === 'other' && customMaskUi.otherTarget !== 'bg')) &&
              customMaskUi.selectedSlot !== null)) && (() => {
            const svgW = primaryFrame.width;
            const svgH = primaryFrame.height;
            const minEdge = Math.min(svgW, svgH);
            const unitStroke = Math.max(1.5, minEdge * 0.0025);
            const ptR = Math.max(4, minEdge * 0.006);
            return (
              <svg
                viewBox={`0 0 ${svgW} ${svgH}`}
                className="absolute inset-0 w-full h-full pointer-events-none"
              >
                {customMaskUi.overlay &&
                  customMaskUi.selectedSlot !== null &&
                  customMaskUi.document.slots[customMaskUi.selectedSlot]?.components.map((comp, idx) => {
                    const g = comp.geometry;
                    const fill =
                      comp.operation === 'subtract' ? 'rgba(40, 120, 255, 0.25)' : 'rgba(255, 64, 96, 0.35)';
                    if (g.kind === 'brush') {
                      const d = g.points
                        .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt[0] * svgW} ${pt[1] * svgH}`)
                        .join(' ');
                      return (
                        <path
                          key={idx}
                          d={d}
                          fill="none"
                          stroke={fill}
                          strokeWidth={Math.max(4, g.radius * 2 * minEdge)}
                          strokeLinecap="round"
                          strokeLinejoin="round"
                        />
                      );
                    }
                    if (g.kind === 'radial') {
                      return (
                        <ellipse
                          key={idx}
                          cx={g.center[0] * svgW}
                          cy={g.center[1] * svgH}
                          rx={g.radii[0] * svgW}
                          ry={g.radii[1] * svgH}
                          fill={fill}
                          stroke="rgba(255, 255, 255, 0.75)"
                          strokeWidth={unitStroke}
                        />
                      );
                    }
                    if (g.kind === 'linear') {
                      return (
                        <g key={idx}>
                          <line
                            x1={g.start[0] * svgW}
                            y1={g.start[1] * svgH}
                            x2={g.end[0] * svgW}
                            y2={g.end[1] * svgH}
                            stroke="#EE2B5B"
                            strokeWidth={unitStroke * 1.3}
                          />
                          <circle cx={g.start[0] * svgW} cy={g.start[1] * svgH} r={ptR} fill="#FFFFFF" stroke="#EE2B5B" strokeWidth={unitStroke} />
                          <circle cx={g.end[0] * svgW} cy={g.end[1] * svgH} r={ptR} fill="#EE2B5B" stroke="#FFFFFF" strokeWidth={unitStroke} />
                        </g>
                      );
                    }
                    return null;
                  })}

                {maskDrag?.kind === 'brush' && (
                  <path
                    d={maskDrag.points
                      .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt[0] * svgW} ${pt[1] * svgH}`)
                      .join(' ')}
                    fill="none"
                    stroke="rgba(238, 43, 91, 0.55)"
                    strokeWidth={Math.max(4, customMaskUi.brushRadius * 2 * minEdge)}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                )}

                {maskDrag?.kind === 'linear' && (
                  <g>
                    <line
                      x1={maskDrag.start[0] * svgW}
                      y1={maskDrag.start[1] * svgH}
                      x2={maskDrag.end[0] * svgW}
                      y2={maskDrag.end[1] * svgH}
                      stroke="#FFFFFF"
                      strokeWidth={unitStroke * 1.2}
                      strokeDasharray={`${ptR} ${ptR * 0.7}`}
                    />
                    <circle cx={maskDrag.start[0] * svgW} cy={maskDrag.start[1] * svgH} r={ptR} fill="#EE2B5B" />
                    <circle cx={maskDrag.end[0] * svgW} cy={maskDrag.end[1] * svgH} r={ptR} fill="#FFFFFF" />
                  </g>
                )}

                {maskDrag?.kind === 'radial' && (
                  <ellipse
                    cx={maskDrag.center[0] * svgW}
                    cy={maskDrag.center[1] * svgH}
                    rx={Math.max(ptR * 3, Math.abs(maskDrag.edge[0] - maskDrag.center[0]) * svgW)}
                    ry={Math.max(ptR * 3, Math.abs(maskDrag.edge[1] - maskDrag.center[1]) * svgH)}
                    fill="rgba(238, 43, 91, 0.22)"
                    stroke="#FFFFFF"
                    strokeWidth={unitStroke}
                    strokeDasharray={`${ptR} ${ptR * 0.7}`}
                  />
                )}

                {maskDrawArmed && customMaskUi.armedTool === 'brush' && maskHover && (
                  <circle
                    cx={maskHover[0] * svgW}
                    cy={maskHover[1] * svgH}
                    r={Math.max(4, customMaskUi.brushRadius * minEdge)}
                    fill="none"
                    stroke="#FFFFFF"
                    strokeWidth={unitStroke}
                  />
                )}
              </svg>
            );
          })()}

          {activeTab === 'crop' && (
            <CropOverlay
              crop={crop}
              frameWidth={primaryFrame.width}
              frameHeight={primaryFrame.height}
              guide={turingUi.cropGuide}
              straightenToolActive={turingUi.cropStraightenTool}
              rotating={Boolean(cropRotateDrag)}
              straightenLine={straightenLine}
              onHandleDown={handleCropPointerDown}
              onRotateDown={handleCropRotateDown}
            />
          )}
          </div>
        </div>
        );
      })()}

      {/* Bottom-left floating Zoom Pill */}
      {primaryFrame && (
        <div
          onMouseDown={(e) => e.stopPropagation()}
          className="absolute bottom-3 left-3 z-20"
        >
          <div className="h-7 px-2 rounded-md bg-[#1C1C20]/95 border border-[#2C2C34] flex items-center gap-1.5 text-[11px] text-[#D8D8E0] shadow-lg">
            <button
              type="button"
              onClick={onZoomFit}
              title="适应窗口"
              className="text-[#A6A6B2] hover:text-white"
            >
              <Maximize2 className="w-3 h-3" />
            </button>
            <button
              type="button"
              onClick={() => setZoomMenuOpen((v) => !v)}
              className="flex items-center gap-1 font-mono tabular-nums hover:text-white"
            >
              <span>{Math.round(zoom * 100)}%</span>
              <ChevronDown className="w-3 h-3 text-[#8E8E98]" />
            </button>
          </div>

          {zoomMenuOpen && (
            <div
              className="absolute left-0 bottom-8 w-28 rounded-lg bg-[#1E1E22] border border-[#303038] shadow-2xl py-1 text-xs z-50"
              onMouseLeave={() => setZoomMenuOpen(false)}
            >
              {[
                { label: '适应窗口', action: onZoomFit },
                { label: '50%', action: () => onZoomChange(0.5) },
                { label: '100%', action: () => onZoomChange(1.0) },
                { label: '200%', action: () => onZoomChange(2.0) },
                { label: '400%', action: () => onZoomChange(4.0) },
              ].map((item) => (
                <button
                  key={item.label}
                  type="button"
                  onClick={() => {
                    item.action();
                    setZoomMenuOpen(false);
                  }}
                  className="w-full px-3 py-1 text-left text-[#D8D8E0] hover:bg-[#2A2A32] hover:text-white"
                >
                  {item.label}
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Bottom-right floating View Mode Switcher */}
      {primaryFrame && (
        <div
          onMouseDown={(e) => e.stopPropagation()}
          onPointerDown={(e) => e.stopPropagation()}
          className="absolute bottom-3 right-3 z-20 flex items-center gap-1.5"
        >
          <button
            type="button"
            onPointerDown={(e) => {
              if (e.button !== 0) return;
              e.stopPropagation();
              if (beforeHoldPrevModeRef.current === null) {
                beforeHoldPrevModeRef.current = compareMode === 'before' ? 'none' : compareMode;
              }
              if (compareMode !== 'before') {
                onCycleCompare('before');
              }
            }}
            onMouseDown={(e) => {
              if (e.button !== 0) return;
              e.stopPropagation();
              if (beforeHoldPrevModeRef.current === null) {
                beforeHoldPrevModeRef.current = compareMode === 'before' ? 'none' : compareMode;
              }
              if (compareMode !== 'before') {
                onCycleCompare('before');
              }
            }}
            onPointerUp={(e) => {
              e.stopPropagation();
              releaseHoldBefore.current();
            }}
            onMouseUp={(e) => {
              e.stopPropagation();
              releaseHoldBefore.current();
            }}
            onPointerCancel={() => releaseHoldBefore.current()}
            onKeyDown={(e) => {
              if ((e.key === ' ' || e.key === 'Enter') && !e.repeat) {
                e.preventDefault();
                if (beforeHoldPrevModeRef.current === null) {
                  beforeHoldPrevModeRef.current = compareMode === 'before' ? 'none' : compareMode;
                }
                if (compareMode !== 'before') {
                  onCycleCompare('before');
                }
              }
            }}
            onKeyUp={(e) => {
              if (e.key === ' ' || e.key === 'Enter') {
                e.preventDefault();
                releaseHoldBefore.current();
              }
            }}
            title="按住查看原图，松开恢复效果图"
            className={`h-7 min-w-[78px] px-2.5 rounded-md border text-[11px] flex items-center justify-center gap-1.5 transition shadow-lg select-none ${
              compareMode === 'before'
                ? 'bg-[#2D1820] border-[#EE2B5B] text-[#EE2B5B]'
                : 'bg-[#1C1C20]/95 border-[#2C2C34] text-[#D8D8E0] hover:bg-[#26262C]'
            }`}
          >
            {compareMode === 'before' ? (
              <Eye className="w-3 h-3" />
            ) : (
              <Square className="w-3 h-3 fill-current" />
            )}
            <span>{compareMode === 'before' ? '原图' : '按住原图'}</span>
          </button>
        </div>
      )}
    </main>
  );
};
