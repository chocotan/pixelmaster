import { useEffect, useRef, useState, type MouseEvent, type RefObject } from 'react';
import {
  displayBrushRadiusToSource, displayLinearToSource, displayRadialToSource, displayStrokePointsToSource,
  sourceLinearToDisplay, sourceRadialToDisplay, splitBrushGeometryChunks,
  type CustomMaskComponent, type CustomMaskGeometry, type CustomMaskUiState,
} from '../../../state/customMasks';
import { useEditorStore } from '../../../store/editorStore';
import { displayNormToSourceNorm, type PixelSize } from '../../../viewport/viewMath';
import { imagePointer, shouldSample, type Point, type ImagePointer } from '../gestures/coordinates';
import type { CanvasViewportProps } from '../viewportProps';

export type MaskHandleKind =
  | 'linear-start'
  | 'linear-end'
  | 'linear-mid'
  | 'radial-center'
  | 'radial-right'
  | 'radial-left'
  | 'radial-top'
  | 'radial-bottom';

export type MaskDragState =
  | { kind: 'brush'; points: Point[]; altKey?: boolean }
  | { kind: 'linear'; start: Point; end: Point; altKey?: boolean }
  | { kind: 'radial'; center: Point; edge: Point; altKey?: boolean }
  | null;

export function useMaskGestures(
  { crop, onCommitMaskGeometries, onUpdateCustomComponent, onMaskColorPick, onUpdateCustomMaskUi }:
    Pick<CanvasViewportProps, 'crop' | 'onCommitMaskGeometries' | 'onUpdateCustomComponent' | 'onMaskColorPick' | 'onUpdateCustomMaskUi'>,
  enabled: boolean,
  customMaskUi: CustomMaskUiState,
  size: PixelSize,
  imageBoxRef: RefObject<HTMLDivElement | null>,
) {
  const { selectedSlot, armedTool, overlay } = customMaskUi;
  const active = enabled && !customMaskUi.layersViewOpen && customMaskUi.areaScope === 'custom' &&
    selectedSlot !== null && customMaskUi.active[selectedSlot] && customMaskUi.document.slots[selectedSlot].visible;
  const armed = active && armedTool !== 'none' && armedTool !== 'semantic';
  const sourceSize = { width: Math.max(1, size.width), height: Math.max(1, size.height) };
  const [maskHover, setMaskHover] = useState<Point | null>(null);
  const [maskDrag, setMaskDrag] = useState<MaskDragState>(null);
  const [pendingMaskDrag, setPendingMaskDrag] = useState<MaskDragState>(null);
  const overlayFrame = useEditorStore((s) => s.overlayFrame);
  const pendingOverlayAtCommitRef = useRef(overlayFrame);
  useEffect(() => {
    if (!pendingMaskDrag) return;
    if (overlayFrame && overlayFrame !== pendingOverlayAtCommitRef.current) {
      setPendingMaskDrag(null);
      return;
    }
    const timer = window.setTimeout(() => setPendingMaskDrag(null), 1500);
    return () => window.clearTimeout(timer);
  }, [overlayFrame, pendingMaskDrag]);
  const [maskHandleDrag, setMaskHandleDrag] = useState<{
    original: CustomMaskComponent;
    slotIdx: number;
    compIdx: number;
    handle: MaskHandleKind;
    midStartDisp?: Point;
    midEndDisp?: Point;
    midOriginDisp?: Point;
  } | null>(null);

  useEffect(() => {
    setMaskDrag(null);
    setMaskHandleDrag(null);
    setPendingMaskDrag(null);
    setMaskHover(null);
  }, [active, selectedSlot, armedTool]);

  const begin = (point: Point, altKey: boolean) => {
    switch (customMaskUi.armedTool) {
      case 'luminance-range':
      case 'color-range': onMaskColorPick(...point); break;
      case 'brush': setMaskDrag({ kind: 'brush', points: [point], altKey }); break;
      case 'linear': setMaskDrag({ kind: 'linear', start: point, end: point, altKey }); break;
      case 'radial': setMaskDrag({ kind: 'radial', center: point, edge: point, altKey }); break;
    }
  };

  const applyMaskHandleDragUpdate = (nx: number, ny: number, commit: boolean) => {
    if (!maskHandleDrag) return;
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

  const move = (pointer: ImagePointer | null) => {
    if (pointer && maskHandleDrag) {
      applyMaskHandleDragUpdate(...pointer.point, false);
      return true;
    }
    if (!armed || !pointer || (!pointer.inside && !maskDrag)) {
      if (maskHover) setMaskHover(null);
      return false;
    }
    const { point } = pointer;
    setMaskHover(point);
    if (!maskDrag) return false;
    if (maskDrag.kind === 'brush') {
      if (shouldSample(maskDrag.points, point, customMaskUi.brushRadius)) {
        setMaskDrag({ ...maskDrag, points: [...maskDrag.points, point] });
      }
    } else if (maskDrag.kind === 'linear') setMaskDrag({ ...maskDrag, end: point });
    else setMaskDrag({ ...maskDrag, edge: point });
    return true;
  };

  const geometries = (drag: NonNullable<MaskDragState>): CustomMaskGeometry[] => {
    const { feather, density, brushRadius } = customMaskUi;
    if (drag.kind === 'brush') {
      const points = displayStrokePointsToSource(drag.points, sourceSize, crop);
      const radius = displayBrushRadiusToSource(brushRadius, sourceSize, crop);
      return splitBrushGeometryChunks(points, radius, feather, density, 220);
    }
    if (drag.kind === 'linear') {
      if (Math.hypot(drag.end[0] - drag.start[0], drag.end[1] - drag.start[1]) <= 0.01) return [];
      const { start, end } = displayLinearToSource(drag.start, drag.end, sourceSize, crop);
      return [{ kind: 'linear', start, end, feather, density }];
    }
    const rx = Math.max(0.03, Math.abs(drag.edge[0] - drag.center[0]));
    const ry = Math.max(0.03, Math.abs(drag.edge[1] - drag.center[1]));
    const { center, radii } = displayRadialToSource(drag.center, rx, ry, sourceSize, crop);
    return [{ kind: 'radial', center, radii, feather, density }];
  };

  const finish = (pointer?: ImagePointer | null) => {
    if (maskHandleDrag) {
      const { slotIdx, compIdx } = maskHandleDrag;
      if (pointer) applyMaskHandleDragUpdate(...pointer.point, true);
      else onUpdateCustomComponent(slotIdx, compIdx, c => c, true);
      setMaskHandleDrag(null);
    }
    if (!pointer) setMaskHover(null);
    if (!maskDrag) return;
    const operation = maskDrag.altKey
      ? customMaskUi.operation === 'subtract' ? 'add' : 'subtract'
      : undefined;
    const result = geometries(maskDrag);
    if (result.length) {
      pendingOverlayAtCommitRef.current = overlayFrame;
      if (overlay) setPendingMaskDrag(maskDrag);
      onCommitMaskGeometries(result, operation);
    }
    setMaskDrag(null);
  };

  const handleStartMaskHandleDrag = (
    compIdx: number,
    handle: MaskHandleKind,
    e: MouseEvent,
  ) => {
    const slotIdx = customMaskUi.selectedSlot;
    if (slotIdx === null || !imageBoxRef.current) return;
    const comp = customMaskUi.document.slots[slotIdx]?.components[compIdx];
    if (!comp) return;
    const pointer = imagePointer(imageBoxRef.current, e);
    if (!pointer) return;
    if (handle === 'linear-mid' && comp.geometry.kind === 'linear') {
      const disp = sourceLinearToDisplay(comp.geometry.start, comp.geometry.end, sourceSize, crop);
      setMaskHandleDrag({
        original: comp,
        slotIdx,
        compIdx,
        handle,
        midStartDisp: disp.start,
        midEndDisp: disp.end,
        midOriginDisp: pointer.point,
      });
    } else {
      setMaskHandleDrag({ original: comp, slotIdx, compIdx, handle });
    }
  };

  const handleFlipLinearGradient = (compIdx: number) => {
    const slotIdx = customMaskUi.selectedSlot;
    if (slotIdx === null) return;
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

  const escape = () => {
    if (maskHandleDrag) {
      const { slotIdx, compIdx, original } = maskHandleDrag;
      onUpdateCustomComponent(slotIdx, compIdx, () => original, false);
      setMaskHandleDrag(null);
    } else if (maskDrag) setMaskDrag(null);
    else if (armedTool !== 'none') onUpdateCustomMaskUi(p => ({ ...p, armedTool: 'none' }), false, false);
  };
  return { active, armed, dragging: Boolean(maskHandleDrag || maskDrag), begin, move, finish, escape,
    clearHover: () => setMaskHover(null),
    maskHover, maskDrag: maskDrag ?? (overlay ? pendingMaskDrag : null),
    handleStartMaskHandleDrag, handleFlipLinearGradient };
}
