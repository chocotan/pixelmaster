import React, { useEffect, useRef, useState } from 'react';
import type {
  AiCreativeRuntimeState,
  CanvasToolMode,
  CropSettings,
  InspectorTab,
} from '../../types/editor';
import type { TuringUiState } from '../../state/turingUiState';
import type { CustomMaskGeometry, CustomMaskUiState } from '../../state/customMasks';
import {
  constrainCrop,
  dragCropInDisplaySpace,
  type CropDragHandle,
} from '../../state/cropMath';
import type { MaskDragState } from './MaskAndBrushOverlay';

export interface UseCanvasInteractionsOptions {
  containerRef: React.RefObject<HTMLDivElement | null>;
  imageBoxRef: React.RefObject<HTMLDivElement | null>;
  activeTab: InspectorTab;
  canvasTool: CanvasToolMode;
  compareMode: 'none' | 'before' | 'split';
  pointPicking: boolean;
  maskDrawArmed: boolean;
  customMaskUi: CustomMaskUiState;
  crop: CropSettings;
  srcW: number;
  srcH: number;
  zoom: number;
  pan: { x: number; y: number };
  turingUi: TuringUiState;
  aiCreativeState?: AiCreativeRuntimeState;
  onUpdateTuringUi: (patch: Partial<TuringUiState>) => void;
  onZoomChange: (nextZoom: number) => void;
  onPanChange: (nextPan: { x: number; y: number }) => void;
  onCropChange: (nextCrop: CropSettings, commit: boolean) => void;
  onAiObjectPoint?: (nx: number, ny: number, positive: boolean) => void;
  onAiObjectBox?: (box: [number, number, number, number]) => void;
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
  onRepairStroke?: (stroke: {
    mode: 'spot' | 'patch' | 'stamp';
    blendMode: 'normal' | 'multiply' | 'screen' | 'darken' | 'lighten';
    points: Array<[number, number]>;
    radius: number;
    feather: number;
    opacity: number;
    sourceOffset?: [number, number];
  }) => void;
  onPointColorPick: (nx: number, ny: number) => void;
  onCommitMaskGeometry: (geometry: CustomMaskGeometry) => void;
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
  const [repairDrag, setRepairDrag] = useState<{
    points: Array<[number, number]>;
    offset?: [number, number];
  } | null>(null);

  // Reset locked aligned offset whenever user switches aligned mode or exits remove tool
  useEffect(() => {
    if (!turingUi.repairAligned || canvasTool !== 'remove') {
      setRepairAlignedOffset(null);
    }
  }, [turingUi.repairAligned, canvasTool]);
  const [aiBoxDrag, setAiBoxDrag] = useState<{ start: [number, number]; end: [number, number] } | null>(null);
  const [maskDrag, setMaskDrag] = useState<MaskDragState>(null);
  const liquifyDragRef = useRef<{
    lastX: number;
    lastY: number;
    altKey: boolean;
    timer: number | null;
  } | null>(null);

  const liquifyRadiusNorm = Math.max(0.008, turingUi.liquifySize / 900);
  const repairRadiusNorm = Math.max(0.005, turingUi.repairSize / 1000);

  // Clean up liquify hold timer when tool closes or unmounts
  useEffect(() => {
    return () => {
      if (liquifyDragRef.current?.timer != null) {
        window.clearInterval(liquifyDragRef.current.timer);
      }
      liquifyDragRef.current = null;
    };
  }, [canvasTool]);

  // `[` / `]` brush size hotkeys when Liquify or Remove tool is active
  useEffect(() => {
    if (canvasTool !== 'liquify' && canvasTool !== 'remove') return;
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA')) return;
      if (e.key === '[' || e.key === ']') {
        e.preventDefault();
        const delta = e.key === ']' ? 6 : -6;
        if (canvasTool === 'liquify') {
          onUpdateTuringUi({
            liquifySize: Math.max(5, Math.min(200, turingUi.liquifySize + delta)),
          });
        } else {
          onUpdateTuringUi({
            repairSize: Math.max(5, Math.min(120, turingUi.repairSize + delta)),
          });
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [canvasTool, turingUi.liquifySize, turingUi.repairSize, onUpdateTuringUi]);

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
    if (activeTab === 'aiCreative' && turingUi.aiCreativeMode === 'object') {
      e.preventDefault();
    }
  };

  const onMouseDown = (e: React.MouseEvent) => {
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
          if (hit) onAiPasserbyToggle?.(hit.id);
          return;
        }
      }
    }
    if (maskDrawArmed && imageBoxRef.current && e.button === 0) {
      const box = imageBoxRef.current.getBoundingClientRect();
      if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
        const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
        const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
        if (customMaskUi.armedTool === 'color-range') onMaskColorPick(nx, ny);
        else if (customMaskUi.armedTool === 'brush') setMaskDrag({ kind: 'brush', points: [[nx, ny]] });
        else if (customMaskUi.armedTool === 'linear') setMaskDrag({ kind: 'linear', start: [nx, ny], end: [nx, ny] });
        else if (customMaskUi.armedTool === 'radial') setMaskDrag({ kind: 'radial', center: [nx, ny], edge: [nx, ny] });
        return;
      }
    }
    if (canvasTool === 'liquify' && imageBoxRef.current && e.button === 0) {
      const box = imageBoxRef.current.getBoundingClientRect();
      if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
        const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
        const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
        onLiquifyStrokeBegin?.();
        const mode:
          | 'push'
          | 'pushLeft'
          | 'reconstruct'
          | 'twirl'
          | 'pucker'
          | 'bloat'
          | 'freeze'
          | 'thaw' =
          e.altKey && turingUi.liquifyTool === 'bloat'
            ? 'pucker'
            : e.altKey && turingUi.liquifyTool === 'pucker'
              ? 'bloat'
              : turingUi.liquifyTool;
        const dir =
          e.altKey && (turingUi.liquifyTool === 'twirl' || turingUi.liquifyTool === 'pushLeft')
            ? -1
            : 1;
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
        if (mode !== 'push' && mode !== 'pushLeft') onLiquifyDabs?.([makeDab(nx, ny, 0, 0)], true);
        const timer =
          mode === 'twirl' || mode === 'pucker' || mode === 'bloat'
            ? window.setInterval(() => {
                const cur = liquifyDragRef.current;
                if (cur) onLiquifyDabs?.([makeDab(cur.lastX, cur.lastY, 0, 0)], true);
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
          setRepairAlignedOffset(null);
          setRepairSourceHint(null);
          return;
        }
        if (turingUi.repairMode === 'stamp' && !repairSource) {
          setRepairSourceHint('请先按住 Alt + 左键点击画布，设置仿制图章的取样源点');
          return;
        }
        setRepairSourceHint(null);
        let offset: [number, number] | undefined = undefined;
        if (repairSource && (turingUi.repairMode === 'stamp' || turingUi.repairMode === 'patch')) {
          if (turingUi.repairAligned && repairAlignedOffset) {
            offset = repairAlignedOffset;
          } else {
            offset = [repairSource[0] - nx, repairSource[1] - ny];
            if (turingUi.repairAligned) {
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
    if (maskDrawArmed && imageBoxRef.current) {
      const box = imageBoxRef.current.getBoundingClientRect();
      const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
      const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
      setMaskHover([nx, ny]);
      if (maskDrag) {
        if (maskDrag.kind === 'brush') {
          const last = maskDrag.points[maskDrag.points.length - 1];
          if ((!last || Math.hypot(nx - last[0], ny - last[1]) >= 0.008) && maskDrag.points.length < 120) {
            setMaskDrag({ kind: 'brush', points: [...maskDrag.points, [nx, ny]] });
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
            const dir =
              drag.altKey && (turingUi.liquifyTool === 'twirl' || turingUi.liquifyTool === 'pushLeft')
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
          if ((!last || Math.hypot(nx - last[0], ny - last[1]) >= step) && repairDrag.points.length < 240) {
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

  const onMouseUp = (e: React.MouseEvent) => {
    if (liquifyDragRef.current) {
      if (liquifyDragRef.current.timer !== null) {
        window.clearInterval(liquifyDragRef.current.timer);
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
    if (cropRotateDrag) updateCropRotate(e.clientX, e.clientY, true);
    if (cropDrag) updateCropDrag(e.clientX, e.clientY, true);
    setDraggingSplit(false);
    setPanDrag(null);
    setCropDrag(null);
    setCropRotateDrag(null);
  };

  const onMouseLeave = () => {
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
  };

  const activeRepairOffset: [number, number] | null =
    repairDrag?.offset ??
    (turingUi.repairAligned && repairAlignedOffset
      ? repairAlignedOffset
      : repairSource && toolHover
        ? [repairSource[0] - toolHover[0], repairSource[1] - toolHover[1]]
        : null);

  return {
    splitPos,
    panDrag,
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
    maskDrag,
    liquifyRadiusNorm,
    repairRadiusNorm,
    handleWheel,
    handleCropPointerDown,
    handleCropRotateDown,
    onContextMenu,
    onMouseDown,
    onMouseMove,
    onMouseUp,
    onMouseLeave,
  };
}
