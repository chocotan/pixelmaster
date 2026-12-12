import React, { useEffect, useRef, useState } from 'react';
import type {
  AiCreativeRuntimeState,
  CanvasToolMode,
  CropSettings,
  InspectorTab,
} from '../../types/editor';
import type { EditorUiState } from '../../state/editorUiState';
import {
  displayBrushRadiusToSource,
  displayLinearToSource,
  displayRadialToSource,
  displayStrokePointsToSource,
  sourceLinearToDisplay,
  sourceRadialToDisplay,
  splitBrushGeometryChunks,
  type CustomMaskComponent,
  type CustomMaskGeometry,
  type CustomMaskOperation,
  type CustomMaskUiState,
} from '../../state/customMasks';
import type { PersistMaskOptions } from '../../hooks/useLocalMasks';
import { displayNormToSourceNorm, sourceNormToDisplayNorm } from '../../viewport/viewMath';
import {
  constrainCrop,
  dragCropInDisplaySpace,
  type CropDragHandle,
} from '../../state/cropMath';
import type { MaskDragState, MaskHandleKind } from './MaskAndBrushOverlay';
import type { AiBrushStrokePreview } from './AiCreativeOverlay';
import type { LiquifyAction } from '../../hooks/useManualTools';

export interface UseCanvasInteractionsOptions {
  containerRef: React.RefObject<HTMLDivElement | null>;
  imageBoxRef: React.RefObject<HTMLDivElement | null>;
  activeTab: InspectorTab;
  canvasTool: CanvasToolMode;
  compareMode: 'none' | 'before' | 'split';
  pointPicking: boolean;
  localModeActive: boolean;
  maskDrawArmed: boolean;
  customMaskUi: CustomMaskUiState;
  crop: CropSettings;
  srcW: number;
  srcH: number;
  zoom: number;
  pan: { x: number; y: number };
  editorUi: EditorUiState;
  aiCreativeState?: AiCreativeRuntimeState;
  onCanvasToolChange: (tool: CanvasToolMode) => void;
  onUpdateEditorUi: (patch: Partial<EditorUiState>) => void;
  onZoomChange: (nextZoom: number) => void;
  onPanChange: (nextPan: { x: number; y: number }) => void;
  onCameraChange?: (nextZoom: number, nextPan: { x: number; y: number }) => void;
  onCropChange: (nextCrop: CropSettings, commit: boolean) => void;
  onAiObjectPoint?: (nx: number, ny: number, positive: boolean) => void;
  onAiObjectBox?: (box: [number, number, number, number]) => void;
  onAiBrushStroke?: (points: Array<[number, number]>, add: boolean) => void;
  onAiEraseBackStroke?: (points: Array<[number, number]>, restore: boolean) => void;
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
}

export function useCanvasInteractions(opts: UseCanvasInteractionsOptions) {
  const {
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
  } = opts;

  const zoomLiveRef = useRef(zoom);
  zoomLiveRef.current = zoom;
  const panLiveRef = useRef(pan);
  panLiveRef.current = pan;

  const [splitPos, setSplitPos] = useState(0.5);
  const [draggingSplit, setDraggingSplit] = useState(false);
  const [panDrag, setPanDrag] = useState<{ startX: number; startY: number; origX: number; origY: number } | null>(null);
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
  const [straightenLine, setStraightenLine] = useState<{ start: [number, number]; end: [number, number] } | null>(null);
  const [maskHover, setMaskHover] = useState<[number, number] | null>(null);
  const [toolHover, setToolHover] = useState<[number, number] | null>(null);
  const [repairSource, setRepairSource] = useState<[number, number] | null>(null);
  const [repairAlignedOffset, setRepairAlignedOffset] = useState<[number, number] | null>(null);
  const [repairSourceHint, setRepairSourceHint] = useState<string | null>(null);
  const [pickingRepairSource, setPickingRepairSource] = useState(false);
  const [altPressed, setAltPressed] = useState(false);
  const [repairDrag, setRepairDrag] = useState<{
    points: Array<[number, number]>;
    offset?: [number, number];
  } | null>(null);
  const [aiBrushDrag, setAiBrushDrag] = useState<AiBrushStrokePreview | null>(null);
  const [aiBrushHover, setAiBrushHover] = useState<{
    pos: [number, number];
    radiusNorm: number;
    add: boolean;
    kind: 'mask' | 'eraseBack';
  } | null>(null);

  const aiObjectBrushActive =
    activeTab === 'aiCreative' &&
    canvasTool === 'none' &&
    editorUi.aiCreativeMode === 'object' &&
    (editorUi.aiObjectTool === 'brush' || editorUi.aiObjectTool === 'eraser');
  const aiPasserbyEditActive =
    activeTab === 'aiCreative' &&
    canvasTool === 'none' &&
    editorUi.aiCreativeMode === 'passerby' &&
    editorUi.aiPasserbyEditMask;
  const aiPasserbyEraseBackActive =
    activeTab === 'aiCreative' &&
    canvasTool === 'none' &&
    editorUi.aiCreativeMode === 'passerby' &&
    editorUi.aiPasserbyEraseBack;
  const aiBrushActive = aiObjectBrushActive || aiPasserbyEditActive || aiPasserbyEraseBackActive;
  const aiBrushKind: 'mask' | 'eraseBack' = aiPasserbyEraseBackActive ? 'eraseBack' : 'mask';
  const aiBrushRadiusNorm = Math.max(
    0.005,
    Math.min(
      0.22,
      (aiPasserbyEraseBackActive
        ? editorUi.aiPasserbyEraseBackSize
        : aiPasserbyEditActive
          ? editorUi.aiPasserbyBrushSize
          : editorUi.aiBrushSize) / 1000,
    ),
  );
  const aiBrushDefaultAdd = aiPasserbyEraseBackActive
    ? editorUi.aiPasserbyEraseBackRestore
    : aiPasserbyEditActive
      ? editorUi.aiPasserbyBrushMode === 'add'
      : editorUi.aiObjectTool === 'brush';

  // Reset locked aligned offset whenever user switches aligned mode or exits remove tool
  useEffect(() => {
    if (!editorUi.repairAligned || canvasTool !== 'remove') {
      setRepairAlignedOffset(null);
    }
    if (canvasTool !== 'remove' || editorUi.repairMode === 'spot') {
      setPickingRepairSource(false);
    }
  }, [editorUi.repairAligned, editorUi.repairMode, canvasTool]);
  const [aiBoxDrag, setAiBoxDrag] = useState<{ start: [number, number]; end: [number, number] } | null>(null);
  const [maskDrag, setMaskDrag] = useState<MaskDragState>(null);
  const [maskHandleDrag, setMaskHandleDrag] = useState<{
    slotIdx: number;
    compIdx: number;
    handle: MaskHandleKind;
    midStartDisp?: [number, number];
    midEndDisp?: [number, number];
    midOriginDisp?: [number, number];
  } | null>(null);
  const [spacePanning, setSpacePanning] = useState(false);
  const spacePanningRef = useRef(false);
  const liquifyCompareKeyHeldRef = useRef(false);
  const onLiquifyActionRef = useRef(onLiquifyAction);
  onLiquifyActionRef.current = onLiquifyAction;
  const onRepairActionRef = useRef(onRepairAction);
  onRepairActionRef.current = onRepairAction;
  const onCanvasToolChangeRef = useRef(onCanvasToolChange);
  onCanvasToolChangeRef.current = onCanvasToolChange;
  const liquifyDragRef = useRef<{
    lastX: number;
    lastY: number;
    altKey: boolean;
    rafId: number | null;
    lastTickMs: number;
  } | null>(null);

  const liquifyRadiusNorm = Math.max(0.004, editorUi.liquifySize / 1000);
  const repairRadiusNorm = Math.max(0.0012, editorUi.repairSize / 1600);

  // Clean up liquify hold rAF loop when tool closes or unmounts (never depend on callback identity!)
  useEffect(() => {
    return () => {
      if (liquifyDragRef.current?.rafId != null) {
        window.cancelAnimationFrame(liquifyDragRef.current.rafId);
      }
      liquifyDragRef.current = null;
      spacePanningRef.current = false;
      setSpacePanning(false);
      setAltPressed(false);
      setPickingRepairSource(false);
      if (liquifyCompareKeyHeldRef.current) {
        liquifyCompareKeyHeldRef.current = false;
        onLiquifyActionRef.current?.('compareEnd');
      }
    };
  }, [canvasTool]);

  // Tool hotkeys when Liquify, Remove, AI brush, or Local Mask is active:
  // `[` / `]` brush size, `Shift+[` / `]` (`{`/`}`) pressure/feather, `Space` temporary hand-pan,
  // `Alt` live inverse/source-pick indicator, `O` mask overlay, `Backspace`/`Delete` undo mask component,
  // `Ctrl/Cmd+Z` / `Ctrl/Cmd+Shift+Z` / `Ctrl+Y`, `\`, `Esc`, `Enter`.
  const localMaskHotkeysActive =
    localModeActive &&
    canvasTool === 'none' &&
    activeTab !== 'crop' &&
    (customMaskUi.areaScope === 'custom' ||
      (customMaskUi.areaScope === 'other' && customMaskUi.otherTarget !== 'bg')) &&
    customMaskUi.selectedSlot !== null;

  useEffect(() => {
    if (
      canvasTool !== 'liquify' &&
      canvasTool !== 'remove' &&
      !aiBrushActive &&
      !localMaskHotkeysActive &&
      !maskDrawArmed
    ) {
      return;
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Alt') {
        setAltPressed(true);
      }
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT')
      ) {
        return;
      }

      if (e.code === 'Space') {
        e.preventDefault();
        if (!spacePanningRef.current) {
          spacePanningRef.current = true;
          setSpacePanning(true);
        }
        return;
      }

      if (e.key === '[' || e.key === ']') {
        e.preventDefault();
        const dir = e.key === ']' ? 1 : -1;
        const delta = dir * 6;
        if (canvasTool === 'liquify') {
          onUpdateEditorUi({
            liquifySize: Math.max(5, Math.min(240, editorUi.liquifySize + delta)),
          });
        } else if (canvasTool === 'remove') {
          const step = editorUi.repairSize <= 20 ? dir * 2 : dir * 6;
          onUpdateEditorUi({
            repairSize: Math.max(2, Math.min(150, editorUi.repairSize + step)),
          });
        } else if (localMaskHotkeysActive && onUpdateCustomMaskUi) {
          onUpdateCustomMaskUi(
            (p) => ({
              ...p,
              brushRadius: Math.max(0.005, Math.min(0.15, p.brushRadius + dir * 0.005)),
            }),
            false,
          );
        } else if (aiPasserbyEraseBackActive) {
          onUpdateEditorUi({
            aiPasserbyEraseBackSize: Math.max(
              8,
              Math.min(140, editorUi.aiPasserbyEraseBackSize + delta),
            ),
          });
        } else if (aiPasserbyEditActive) {
          onUpdateEditorUi({
            aiPasserbyBrushSize: Math.max(8, Math.min(140, editorUi.aiPasserbyBrushSize + delta)),
          });
        } else if (aiObjectBrushActive) {
          onUpdateEditorUi({
            aiBrushSize: Math.max(8, Math.min(140, editorUi.aiBrushSize + delta)),
          });
        }
        return;
      }

      if (localMaskHotkeysActive) {
        if ((e.key === '{' || e.key === '}') && onUpdateCustomMaskUi) {
          e.preventDefault();
          const dir = e.key === '}' ? 1 : -1;
          onUpdateCustomMaskUi(
            (p) => ({
              ...p,
              feather: Math.max(0, Math.min(1, Number((p.feather + dir * 0.05).toFixed(2)))),
            }),
            false,
          );
          return;
        }
        if (e.key.toLowerCase() === 'o' && !e.ctrlKey && !e.metaKey && !e.altKey) {
          e.preventDefault();
          onToggleMaskOverlay?.(!customMaskUi.overlay);
          return;
        }
        if ((e.key === 'Backspace' || e.key === 'Delete') && customMaskUi.selectedSlot !== null) {
          const slot = customMaskUi.document.slots[customMaskUi.selectedSlot];
          if (slot && slot.components.length > 0 && onDeleteCustomComponent) {
            e.preventDefault();
            onDeleteCustomComponent(customMaskUi.selectedSlot, slot.components.length - 1);
            return;
          }
        }
        if (e.key === 'Escape') {
          e.preventDefault();
          if (maskHandleDrag) {
            setMaskHandleDrag(null);
          } else if (maskDrag) {
            setMaskDrag(null);
          } else if (customMaskUi.armedTool !== 'none' && onUpdateCustomMaskUi) {
            onUpdateCustomMaskUi((p) => ({ ...p, armedTool: 'none' }), false);
          }
          return;
        }
      }

      if (canvasTool === 'remove') {
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
          e.preventDefault();
          onRepairActionRef.current?.(e.shiftKey ? 'redo' : 'undo');
          return;
        }
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
          e.preventDefault();
          onRepairActionRef.current?.('redo');
          return;
        }
        if (e.key === 'Escape') {
          e.preventDefault();
          if (pickingRepairSource) {
            setPickingRepairSource(false);
          } else {
            onCanvasToolChangeRef.current('none');
          }
          return;
        }
      }

      if (canvasTool === 'liquify') {
        if (e.key === '{' || e.key === '}') {
          e.preventDefault();
          const delta = e.key === '}' ? 5 : -5;
          onUpdateEditorUi({
            liquifyPressure: Math.max(1, Math.min(100, editorUi.liquifyPressure + delta)),
          });
          return;
        }
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
          e.preventDefault();
          onLiquifyActionRef.current?.(e.shiftKey ? 'redo' : 'undo');
          return;
        }
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
          e.preventDefault();
          onLiquifyActionRef.current?.('redo');
          return;
        }
        if (e.key === '\\' && !e.repeat) {
          e.preventDefault();
          if (!liquifyCompareKeyHeldRef.current) {
            liquifyCompareKeyHeldRef.current = true;
            onLiquifyActionRef.current?.('compareStart');
          }
          return;
        }
        if (e.key === 'Escape') {
          e.preventDefault();
          onLiquifyActionRef.current?.('cancel');
          onCanvasToolChangeRef.current('none');
          return;
        }
        if (e.key === 'Enter') {
          e.preventDefault();
          onLiquifyActionRef.current?.('commit');
          onCanvasToolChangeRef.current('none');
          return;
        }
      }
    };
    const releaseSpace = () => {
      if (spacePanningRef.current) {
        spacePanningRef.current = false;
        setSpacePanning(false);
      }
    };
    const releaseCompare = () => {
      if (liquifyCompareKeyHeldRef.current) {
        liquifyCompareKeyHeldRef.current = false;
        onLiquifyActionRef.current?.('compareEnd');
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === 'Alt') setAltPressed(false);
      if (e.code === 'Space') releaseSpace();
      if (e.key === '\\') releaseCompare();
    };
    const onBlur = () => {
      setAltPressed(false);
      releaseSpace();
      releaseCompare();
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', onBlur);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onBlur);
    };
  }, [
    canvasTool,
    pickingRepairSource,
    aiBrushActive,
    aiObjectBrushActive,
    aiPasserbyEditActive,
    aiPasserbyEraseBackActive,
    localMaskHotkeysActive,
    maskDrawArmed,
    customMaskUi.overlay,
    customMaskUi.selectedSlot,
    customMaskUi.armedTool,
    customMaskUi.document,
    maskDrag,
    maskHandleDrag,
    editorUi.liquifySize,
    editorUi.liquifyPressure,
    editorUi.repairSize,
    editorUi.aiBrushSize,
    editorUi.aiPasserbyBrushSize,
    editorUi.aiPasserbyEraseBackSize,
    onUpdateEditorUi,
    onUpdateCustomMaskUi,
    onDeleteCustomComponent,
    onToggleMaskOverlay,
  ]);

  const handleWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    const curZoom = zoomLiveRef.current;
    const curPan = panLiveRef.current;
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    const nextZoom = Math.min(16, Math.max(0.1, curZoom * factor));
    if (nextZoom === curZoom) return;
    zoomLiveRef.current = nextZoom;
    let nextPan = curPan;
    const container = containerRef.current;
    if (container) {
      const rect = container.getBoundingClientRect();
      const mx = e.clientX - (rect.left + rect.width / 2);
      const my = e.clientY - (rect.top + rect.height / 2);
      const ratio = nextZoom / curZoom;
      nextPan = {
        x: mx - (mx - curPan.x) * ratio,
        y: my - (my - curPan.y) * ratio,
      };
      panLiveRef.current = nextPan;
    }
    if (onCameraChange) {
      onCameraChange(nextZoom, nextPan);
    } else {
      if (container) onPanChange(nextPan);
      onZoomChange(nextZoom);
    }
  };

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
    onCropChange(dragCropInDisplaySpace(cropDrag.origCrop, cropDrag.mode, dx, dy, srcW, srcH), commit);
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
    onCropChange(
      constrainCrop({ ...cropRotateDrag.origCrop, straighten: nextStraighten }, srcW, srcH),
      commit,
    );
  };

  const onContextMenu = (e: React.MouseEvent) => {
    if ((activeTab === 'aiCreative' && editorUi.aiCreativeMode === 'object') || pickingRepairSource) {
      e.preventDefault();
    }
  };

  const onMouseDown = (e: React.MouseEvent) => {
    if (e.button === 1) {
      e.preventDefault();
      setPanDrag({ startX: e.clientX, startY: e.clientY, origX: pan.x, origY: pan.y });
      return;
    }
    if (activeTab === 'crop' && editorUi.cropStraightenTool && imageBoxRef.current && e.button === 0) {
      const box = imageBoxRef.current.getBoundingClientRect();
      if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
        const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
        const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
        setStraightenLine({ start: [nx, ny], end: [nx, ny] });
        return;
      }
    }
    if (activeTab === 'aiCreative' && canvasTool === 'none' && !spacePanningRef.current && imageBoxRef.current) {
      const box = imageBoxRef.current.getBoundingClientRect();
      if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
        const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
        const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
        if (aiBrushActive) {
          if (aiCreativeState?.busy || e.button !== 0) return;
          const add = e.altKey ? !aiBrushDefaultAdd : aiBrushDefaultAdd;
          setAiBrushDrag({
            points: [[nx, ny]],
            radiusNorm: aiBrushRadiusNorm,
            add,
            kind: aiBrushKind,
          });
          setAiBrushHover({ pos: [nx, ny], radiusNorm: aiBrushRadiusNorm, add, kind: aiBrushKind });
          return;
        }
        if (editorUi.aiCreativeMode === 'object') {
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
        if (editorUi.aiCreativeMode === 'passerby' && e.button === 0) {
          if (aiCreativeState?.busy) return;
          const hit = aiCreativeState?.passerbyCandidates.find(
            (c) => nx >= c.bboxNorm[0] && nx <= c.bboxNorm[2] && ny >= c.bboxNorm[1] && ny <= c.bboxNorm[3],
          );
          if (hit) onAiPasserbyToggle?.(hit.id);
          return;
        }
      }
    }
    if (maskDrawArmed && !spacePanningRef.current && imageBoxRef.current && e.button === 0) {
      const box = imageBoxRef.current.getBoundingClientRect();
      if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
        const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
        const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
        if (customMaskUi.armedTool === 'color-range' || customMaskUi.armedTool === 'luminance-range') {
          onMaskColorPick(nx, ny);
        } else if (customMaskUi.armedTool === 'brush') {
          setMaskDrag({ kind: 'brush', points: [[nx, ny]], altKey: e.altKey });
        } else if (customMaskUi.armedTool === 'linear') {
          setMaskDrag({ kind: 'linear', start: [nx, ny], end: [nx, ny], altKey: e.altKey });
        } else if (customMaskUi.armedTool === 'radial') {
          setMaskDrag({ kind: 'radial', center: [nx, ny], edge: [nx, ny], altKey: e.altKey });
        }
        return;
      }
    }
    if (canvasTool === 'liquify' && !spacePanningRef.current && imageBoxRef.current && e.button === 0) {
      const box = imageBoxRef.current.getBoundingClientRect();
      if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
        const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
        const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
        onLiquifyStrokeBegin?.();
        const resolveLiquifyModeAndDir = (alt: boolean) => {
          const mode:
            | 'push'
            | 'pushLeft'
            | 'reconstruct'
            | 'smooth'
            | 'twirl'
            | 'pucker'
            | 'bloat'
            | 'freeze'
            | 'thaw' =
            alt && editorUi.liquifyTool === 'bloat'
              ? 'pucker'
              : alt && editorUi.liquifyTool === 'pucker'
                ? 'bloat'
                : alt && editorUi.liquifyTool === 'freeze'
                  ? 'thaw'
                  : alt && editorUi.liquifyTool === 'thaw'
                    ? 'freeze'
                    : editorUi.liquifyTool;
          const dir =
            alt && (editorUi.liquifyTool === 'twirl' || editorUi.liquifyTool === 'pushLeft') ? -1 : 1;
          return { mode, dir };
        };
        const makeDab = (x: number, y: number, dx: number, dy: number, alt: boolean) => {
          const { mode, dir } = resolveLiquifyModeAndDir(alt);
          return {
            mode,
            x,
            y,
            dx,
            dy,
            radius: liquifyRadiusNorm,
            pressure: editorUi.liquifyPressure / 100,
            rate: editorUi.liquifyRate / 100,
            direction: dir,
            pinEdges: editorUi.liquifyPinEdges,
          };
        };
        const initialMode = resolveLiquifyModeAndDir(e.altKey).mode;
        if (initialMode !== 'push' && initialMode !== 'pushLeft') {
          onLiquifyDabs?.([makeDab(nx, ny, 0, 0, e.altKey)], true);
        }
        const state: {
          lastX: number;
          lastY: number;
          altKey: boolean;
          rafId: number | null;
          lastTickMs: number;
        } = { lastX: nx, lastY: ny, altKey: e.altKey, rafId: null, lastTickMs: performance.now() };
        if (
          initialMode === 'reconstruct' ||
          initialMode === 'smooth' ||
          initialMode === 'twirl' ||
          initialMode === 'pucker' ||
          initialMode === 'bloat'
        ) {
          const tickHold = (now: number) => {
            if (liquifyDragRef.current !== state) return;
            if (now - state.lastTickMs >= 30) {
              state.lastTickMs = now;
              onLiquifyDabs?.([makeDab(state.lastX, state.lastY, 0, 0, state.altKey)], true);
            }
            state.rafId = window.requestAnimationFrame(tickHold);
          };
          state.rafId = window.requestAnimationFrame(tickHold);
        }
        liquifyDragRef.current = state;
        setToolHover([nx, ny]);
        return;
      }
    }
    if (canvasTool === 'remove' && !spacePanningRef.current && imageBoxRef.current) {
      const box = imageBoxRef.current.getBoundingClientRect();
      if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
        const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
        const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
        if (e.button === 2 && pickingRepairSource) {
          e.preventDefault();
          setPickingRepairSource(false);
          return;
        }
        if (e.button !== 0) return;
        const canSetSource = editorUi.repairMode === 'stamp' || editorUi.repairMode === 'patch';
        if (
          canSetSource &&
          (e.altKey || pickingRepairSource || (editorUi.repairMode === 'stamp' && !repairSource))
        ) {
          setRepairSource([nx, ny]);
          setRepairAlignedOffset(null);
          setPickingRepairSource(false);
          setRepairSourceHint(null);
          setToolHover([nx, ny]);
          return;
        }
        setRepairSourceHint(null);
        let offset: [number, number] | undefined = undefined;
        if (repairSource && canSetSource) {
          if (editorUi.repairAligned && repairAlignedOffset) {
            offset = repairAlignedOffset;
          } else {
            offset = [repairSource[0] - nx, repairSource[1] - ny];
            if (editorUi.repairAligned) {
              setRepairAlignedOffset(offset);
            }
          }
        }
        setRepairDrag({ points: [[nx, ny]], offset });
        setToolHover([nx, ny]);
        return;
      }
    }
    if (pointPicking && imageBoxRef.current && e.button === 0) {
      const box = imageBoxRef.current.getBoundingClientRect();
      if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
        onPointColorPick((e.clientX - box.left) / box.width, (e.clientY - box.top) / box.height);
        return;
      }
    }
    if (compareMode === 'split' && imageBoxRef.current) {
      const box = imageBoxRef.current.getBoundingClientRect();
      if (Math.abs(e.clientX - (box.left + box.width * splitPos)) < 12) {
        setDraggingSplit(true);
        return;
      }
    }
    setPanDrag({ startX: e.clientX, startY: e.clientY, origX: pan.x, origY: pan.y });
  };

  const applyMaskHandleDragUpdate = (nx: number, ny: number, commit: boolean) => {
    if (!maskHandleDrag || !onUpdateCustomComponent) return;
    const sourceSize = { width: Math.max(1, srcW), height: Math.max(1, srcH) };
    onUpdateCustomComponent(
      maskHandleDrag.slotIdx,
      maskHandleDrag.compIdx,
      (comp) => {
        const g = comp.geometry;
        if (g.kind === 'linear') {
          if (maskHandleDrag.handle === 'linear-start') {
            return { ...comp, geometry: { ...g, start: displayNormToSourceNorm(nx, ny, sourceSize, crop) } };
          }
          if (maskHandleDrag.handle === 'linear-end') {
            return { ...comp, geometry: { ...g, end: displayNormToSourceNorm(nx, ny, sourceSize, crop) } };
          }
          if (
            maskHandleDrag.handle === 'linear-mid' &&
            maskHandleDrag.midStartDisp &&
            maskHandleDrag.midEndDisp &&
            maskHandleDrag.midOriginDisp
          ) {
            const dx = nx - maskHandleDrag.midOriginDisp[0];
            const dy = ny - maskHandleDrag.midOriginDisp[1];
            const nextLin = displayLinearToSource(
              [maskHandleDrag.midStartDisp[0] + dx, maskHandleDrag.midStartDisp[1] + dy],
              [maskHandleDrag.midEndDisp[0] + dx, maskHandleDrag.midEndDisp[1] + dy],
              sourceSize,
              crop,
            );
            return { ...comp, geometry: { ...g, start: nextLin.start, end: nextLin.end } };
          }
        }
        if (g.kind === 'radial') {
          const disp = sourceRadialToDisplay(g.center, g.radii, sourceSize, crop);
          if (maskHandleDrag.handle === 'radial-center') {
            return { ...comp, geometry: { ...g, center: displayNormToSourceNorm(nx, ny, sourceSize, crop) } };
          }
          const nextRx =
            maskHandleDrag.handle === 'radial-left' || maskHandleDrag.handle === 'radial-right'
              ? Math.max(0.02, Math.min(1, Math.abs(nx - disp.center[0])))
              : disp.radii[0];
          const nextRy =
            maskHandleDrag.handle === 'radial-top' || maskHandleDrag.handle === 'radial-bottom'
              ? Math.max(0.02, Math.min(1, Math.abs(ny - disp.center[1])))
              : disp.radii[1];
          const nextRad = displayRadialToSource(disp.center, nextRx, nextRy, sourceSize, crop);
          return { ...comp, geometry: { ...g, radii: nextRad.radii } };
        }
        return comp;
      },
      commit,
    );
  };

  const onMouseMove = (e: React.MouseEvent) => {
    if (straightenLine && imageBoxRef.current) {
      const box = imageBoxRef.current.getBoundingClientRect();
      setStraightenLine({
        ...straightenLine,
        end: [
          Math.min(1, Math.max(0, (e.clientX - box.left) / box.width)),
          Math.min(1, Math.max(0, (e.clientY - box.top) / box.height)),
        ],
      });
      return;
    }
    if (aiBrushActive && imageBoxRef.current) {
      const box = imageBoxRef.current.getBoundingClientRect();
      if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
        const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
        const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
        const add = aiBrushDrag ? aiBrushDrag.add : e.altKey ? !aiBrushDefaultAdd : aiBrushDefaultAdd;
        setAiBrushHover({ pos: [nx, ny], radiusNorm: aiBrushRadiusNorm, add, kind: aiBrushKind });
        if (aiBrushDrag) {
          const last = aiBrushDrag.points[aiBrushDrag.points.length - 1];
          const step = Math.max(0.004, aiBrushRadiusNorm * 0.25);
          if ((!last || Math.hypot(nx - last[0], ny - last[1]) >= step) && aiBrushDrag.points.length < 240) {
            setAiBrushDrag({ ...aiBrushDrag, points: [...aiBrushDrag.points, [nx, ny]] });
          }
          return;
        }
      } else if (aiBrushHover) {
        setAiBrushHover(null);
      }
    } else if (aiBrushHover) {
      setAiBrushHover(null);
    }
    if (aiBoxDrag && imageBoxRef.current) {
      const box = imageBoxRef.current.getBoundingClientRect();
      setAiBoxDrag({
        ...aiBoxDrag,
        end: [
          Math.min(1, Math.max(0, (e.clientX - box.left) / box.width)),
          Math.min(1, Math.max(0, (e.clientY - box.top) / box.height)),
        ],
      });
      return;
    }
    if (maskHandleDrag && imageBoxRef.current) {
      const box = imageBoxRef.current.getBoundingClientRect();
      const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
      const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
      applyMaskHandleDragUpdate(nx, ny, false);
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
          const step = Math.max(0.0025, customMaskUi.brushRadius * 0.25);
          if (!last || Math.hypot(nx - last[0], ny - last[1]) >= step) {
            setMaskDrag({ ...maskDrag, points: [...maskDrag.points, [nx, ny]] });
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
      setAltPressed(e.altKey);
      const box = imageBoxRef.current.getBoundingClientRect();
      if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
        const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
        const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
        setToolHover([nx, ny]);
        if (canvasTool === 'liquify' && liquifyDragRef.current) {
          const drag = liquifyDragRef.current;
          drag.altKey = e.altKey;
          const dist = Math.hypot(nx - drag.lastX, ny - drag.lastY);
          const step = Math.max(0.001, liquifyRadiusNorm * 0.04);
          if (dist >= step) {
            const nSteps = Math.min(32, Math.max(1, Math.ceil(dist / step)));
            const ddx = (nx - drag.lastX) / nSteps;
            const ddy = (ny - drag.lastY) / nSteps;
            const mode =
              e.altKey && editorUi.liquifyTool === 'bloat'
                ? 'pucker'
                : e.altKey && editorUi.liquifyTool === 'pucker'
                  ? 'bloat'
                  : e.altKey && editorUi.liquifyTool === 'freeze'
                    ? 'thaw'
                    : e.altKey && editorUi.liquifyTool === 'thaw'
                      ? 'freeze'
                      : editorUi.liquifyTool;
            const dir =
              e.altKey && (editorUi.liquifyTool === 'twirl' || editorUi.liquifyTool === 'pushLeft')
                ? -1
                : 1;
            const dabs = [];
            for (let k = 1; k <= nSteps; k++) {
              dabs.push({
                mode,
                x: drag.lastX + ddx * k,
                y: drag.lastY + ddy * k,
                dx: ddx,
                dy: ddy,
                radius: liquifyRadiusNorm,
                pressure: editorUi.liquifyPressure / 100,
                rate: editorUi.liquifyRate / 100,
                direction: dir,
                pinEdges: editorUi.liquifyPinEdges,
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
          const step = Math.max(0.0025, repairRadiusNorm * 0.25);
          if (!last || Math.hypot(nx - last[0], ny - last[1]) >= step) {
            setRepairDrag({ ...repairDrag, points: [...repairDrag.points, [nx, ny]] });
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
  };

  const commitActiveRepairDrag = () => {
    if (!repairDrag || repairDrag.points.length === 0) return;
    const committed = repairDrag;
    setRepairDrag(null);
    const manualMode: 'spot' | 'patch' | 'stamp' =
      editorUi.repairMode === 'patch' || editorUi.repairMode === 'stamp'
        ? editorUi.repairMode
        : 'spot';
    if (onRepairStroke) {
      onRepairStroke({
        mode: manualMode,
        blendMode: editorUi.repairBlendMode,
        points: committed.points,
        radius: repairRadiusNorm,
        feather: Math.max(0.05, 1 - editorUi.repairDensity / 100),
        opacity: Math.max(0.05, editorUi.repairPressure / 100),
        sourceOffset: committed.offset,
      });
    } else {
      onRemoveClick(committed.points[0][0], committed.points[0][1]);
    }
  };

  const commitMaskDragState = (drag: MaskDragState, altHeldNow: boolean) => {
    if (!drag) return;
    const sourceSize = { width: Math.max(1, srcW), height: Math.max(1, srcH) };
    const invertOp = Boolean(drag.altKey || altHeldNow);
    const opOverride: CustomMaskOperation | undefined = invertOp
      ? customMaskUi.operation === 'subtract'
        ? 'add'
        : 'subtract'
      : undefined;
    if (drag.kind === 'brush' && drag.points.length > 0) {
      const srcPts = displayStrokePointsToSource(drag.points, sourceSize, crop);
      const srcRadius = displayBrushRadiusToSource(customMaskUi.brushRadius, sourceSize, crop);
      const chunks = splitBrushGeometryChunks(
        srcPts,
        srcRadius,
        customMaskUi.feather,
        customMaskUi.density,
        220,
      );
      if (onCommitMaskGeometries) {
        onCommitMaskGeometries(chunks, opOverride);
      } else if (chunks[0]) {
        onCommitMaskGeometry(chunks[0]);
      }
    } else if (
      drag.kind === 'linear' &&
      Math.hypot(drag.end[0] - drag.start[0], drag.end[1] - drag.start[1]) > 0.01
    ) {
      const srcLin = displayLinearToSource(drag.start, drag.end, sourceSize, crop);
      const geo: CustomMaskGeometry = {
        kind: 'linear',
        start: srcLin.start,
        end: srcLin.end,
        feather: customMaskUi.feather,
        density: customMaskUi.density,
      };
      if (onCommitMaskGeometries) onCommitMaskGeometries([geo], opOverride);
      else onCommitMaskGeometry(geo);
    } else if (drag.kind === 'radial') {
      const rx = Math.max(0.03, Math.abs(drag.edge[0] - drag.center[0]));
      const ry = Math.max(0.03, Math.abs(drag.edge[1] - drag.center[1]));
      const srcRad = displayRadialToSource(drag.center, rx, ry, sourceSize, crop);
      const geo: CustomMaskGeometry = {
        kind: 'radial',
        center: srcRad.center,
        radii: srcRad.radii,
        feather: customMaskUi.feather,
        density: customMaskUi.density,
      };
      if (onCommitMaskGeometries) onCommitMaskGeometries([geo], opOverride);
      else onCommitMaskGeometry(geo);
    }
    setMaskDrag(null);
  };

  const onMouseUp = (e: React.MouseEvent) => {
    if (liquifyDragRef.current) {
      if (liquifyDragRef.current.rafId !== null) {
        window.cancelAnimationFrame(liquifyDragRef.current.rafId);
      }
      liquifyDragRef.current = null;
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
        while (deg > 45) deg -= 90;
        while (deg < -45) deg += 90;
        const flipped = (crop.flipH ? 1 : 0) ^ (crop.flipV ? 1 : 0);
        const delta = flipped ? deg : -deg;
        const nextAngle = Math.max(-45, Math.min(45, Math.round((crop.straighten + delta) * 10) / 10));
        onCropChange(constrainCrop({ ...crop, straighten: nextAngle }, srcW, srcH), true);
        onUpdateEditorUi({ cropStraightenTool: false });
      }
      return;
    }
    if (aiBrushDrag && aiBrushDrag.points.length > 0) {
      const committed = aiBrushDrag;
      setAiBrushDrag(null);
      if (committed.kind === 'eraseBack') {
        onAiEraseBackStroke?.(committed.points, committed.add);
      } else {
        onAiBrushStroke?.(committed.points, committed.add);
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
    commitActiveRepairDrag();
    if (maskHandleDrag) {
      if (imageBoxRef.current) {
        const box = imageBoxRef.current.getBoundingClientRect();
        const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
        const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
        applyMaskHandleDragUpdate(nx, ny, true);
      }
      setMaskHandleDrag(null);
    }
    commitMaskDragState(maskDrag, e.altKey);
    if (cropRotateDrag) {
      const curAngleDeg =
        (Math.atan2(e.clientY - cropRotateDrag.centerY, e.clientX - cropRotateDrag.centerX) * 180) /
        Math.PI;
      if (Math.abs(curAngleDeg - cropRotateDrag.startAngleDeg) >= 0.05) {
        updateCropRotate(e.clientX, e.clientY, true);
      }
    }
    if (cropDrag) {
      const movedPx = Math.hypot(e.clientX - cropDrag.startX, e.clientY - cropDrag.startY);
      if (movedPx >= 1.5) {
        updateCropDrag(e.clientX, e.clientY, true);
      }
    }
    setDraggingSplit(false);
    setPanDrag(null);
    setCropDrag(null);
    setCropRotateDrag(null);
  };

  const handleStartMaskHandleDrag = (
    compIdx: number,
    handle: MaskHandleKind,
    e: React.MouseEvent,
  ) => {
    const slotIdx = customMaskUi.selectedSlot;
    if (slotIdx === null || !imageBoxRef.current) return;
    const comp = customMaskUi.document.slots[slotIdx]?.components[compIdx];
    if (!comp) return;
    const box = imageBoxRef.current.getBoundingClientRect();
    const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
    const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
    const sourceSize = { width: Math.max(1, srcW), height: Math.max(1, srcH) };
    if (handle === 'linear-mid' && comp.geometry.kind === 'linear') {
      const disp = sourceLinearToDisplay(comp.geometry.start, comp.geometry.end, sourceSize, crop);
      setMaskHandleDrag({
        slotIdx,
        compIdx,
        handle,
        midStartDisp: disp.start,
        midEndDisp: disp.end,
        midOriginDisp: [nx, ny],
      });
    } else {
      setMaskHandleDrag({ slotIdx, compIdx, handle });
    }
  };

  const handleFlipLinearGradient = (compIdx: number) => {
    const slotIdx = customMaskUi.selectedSlot;
    if (slotIdx === null || !onUpdateCustomComponent) return;
    onUpdateCustomComponent(
      slotIdx,
      compIdx,
      (comp) =>
        comp.geometry.kind === 'linear'
          ? {
              ...comp,
              geometry: {
                ...comp.geometry,
                start: comp.geometry.end,
                end: comp.geometry.start,
              },
            }
          : comp,
      true,
    );
  };

  const onMouseLeave = () => {
    if (liquifyDragRef.current) {
      if (liquifyDragRef.current.rafId !== null) {
        window.cancelAnimationFrame(liquifyDragRef.current.rafId);
      }
      liquifyDragRef.current = null;
      onLiquifyDabs?.([], false);
    }
    if (maskHandleDrag && onUpdateCustomComponent) {
      const { slotIdx, compIdx } = maskHandleDrag;
      setMaskHandleDrag(null);
      onUpdateCustomComponent(slotIdx, compIdx, (c) => c, true);
    }
    commitMaskDragState(maskDrag, false);
    commitActiveRepairDrag();
    setToolHover(null);
    setAiBrushHover(null);
    setAiBrushDrag(null);
    setMaskHover(null);
    setDraggingSplit(false);
    setPanDrag(null);
    setCropDrag(null);
    setCropRotateDrag(null);
    setStraightenLine(null);
  };

  const activeRepairOffset: [number, number] | null =
    repairDrag?.offset ??
    (editorUi.repairAligned && repairAlignedOffset
      ? repairAlignedOffset
      : repairSource && toolHover
        ? [repairSource[0] - toolHover[0], repairSource[1] - toolHover[1]]
        : null);

  return {
    splitPos,
    panDrag,
    spacePanning,
    altPressed,
    pickingRepairSource,
    setPickingRepairSource,
    hasAlignedOffset: Boolean(repairAlignedOffset),
    resetRepairAlignedOffset: () => setRepairAlignedOffset(null),
    cropRotateDrag,
    straightenLine,
    maskHover,
    toolHover,
    repairSource,
    activeRepairOffset,
    repairSourceHint,
    setRepairSourceHint,
    repairDrag,
    aiBoxDrag,
    aiBrushDrag,
    aiBrushHover,
    aiBrushActive,
    maskDrag,
    liquifyRadiusNorm,
    repairRadiusNorm,
    handleWheel,
    handleCropPointerDown,
    handleCropRotateDown,
    handleStartMaskHandleDrag,
    handleFlipLinearGradient,
    onContextMenu,
    onMouseDown,
    onMouseMove,
    onMouseUp,
    onMouseLeave,
  };
}
