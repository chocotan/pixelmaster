import { useEffect, useMemo, useState, type MouseEvent } from 'react';
import type { EditorUiState } from '../../../state/editorUiState';
import type { RepairStrokePayload } from '../../../services/nativeClient';
import { shouldSample, type Point } from '../gestures/coordinates';
import type { ClonePreviewParams } from '../webglRenderer';
import type { CanvasViewportProps } from '../viewportProps';
import { repairFeather } from './manualBrush';

export type RepairPath = Pick<RepairStrokePayload, 'points' | 'sourceOffset'>;

export function useRepairStroke(
  active: boolean,
  ui: EditorUiState,
  onRepairStroke: CanvasViewportProps['onRepairStroke'],
  hover: Point | null,
  altPressed: boolean,
  photoKey?: string | null,
) {
  const [source, setSource] = useState<Point | null>(null);
  const [alignedOffset, setAlignedOffset] = useState<Point | null>(null);
  const [pickingSource, setPickingSource] = useState(false);
  const [drag, setDrag] = useState<RepairPath | null>(null);
  const radius = Math.max(0.0008, ui.repairSize / 1200);
  const feather = repairFeather(ui.repairDensity);
  const canSample = ui.repairMode === 'stamp' || ui.repairMode === 'patch';

  useEffect(() => {
    setSource(null);
    setAlignedOffset(null);
    setPickingSource(false);
    setDrag(null);
  }, [photoKey]);

  useEffect(() => {
    if (!active || !ui.repairAligned) setAlignedOffset(null);
    if (!active || !canSample) setPickingSource(false);
  }, [active, ui.repairAligned, canSample]);

  useEffect(() => {
    setAlignedOffset(null);
  }, [ui.repairMode]);

  const begin = (e: MouseEvent, point: Point) => {
    if (e.button === 2 && pickingSource) {
      e.preventDefault();
      setPickingSource(false);
      return;
    }
    if (e.button !== 0) return;
    if (canSample && (e.altKey || pickingSource || (ui.repairMode === 'stamp' && !source))) {
      setSource(point);
      setAlignedOffset(null);
      setPickingSource(false);
      return;
    }
    let sourceOffset: Point | undefined;
    if (source && canSample) {
      sourceOffset = ui.repairAligned && alignedOffset
        ? alignedOffset : [source[0] - point[0], source[1] - point[1]];
      if (ui.repairAligned) setAlignedOffset(sourceOffset);
    }
    setDrag({ points: [point], sourceOffset });
  };

  const move = (point: Point) => {
    if (!drag) return false;
    if (shouldSample(drag.points, point, radius)) setDrag({ ...drag, points: [...drag.points, point] });
    return true;
  };

  const finish = () => {
    if (!drag) return;
    setDrag(null);
    onRepairStroke({
      ...drag, mode: ui.repairMode, blendMode: ui.repairBlendMode, radius, feather,
      opacity: Math.max(0.05, ui.repairPressure / 100),
    });
  };

  const offset = useMemo<Point | null>(() => drag?.sourceOffset ?? (
    ui.repairAligned && alignedOffset ? alignedOffset : source && hover
      ? [source[0] - hover[0], source[1] - hover[1]] : null
  ), [drag?.sourceOffset, ui.repairAligned, alignedOffset, source, hover]);
  const opacity = Math.max(0, Math.min(1, ui.repairOverlayOpacity / 100));
  const clonePreview = useMemo<ClonePreviewParams | null>(() => {
    if (!active || !canSample || !ui.repairShowOverlay || !hover || !offset || pickingSource || altPressed || opacity <= 0.01 || drag) {
      return null;
    }
    return { hover, offset, radius, feather, opacity };
  }, [active, canSample, ui.repairShowOverlay, hover, offset, pickingSource, altPressed, opacity, radius, feather, drag]);

  return {
    begin, move, finish, drag, radius, feather, source, offset, clonePreview,
    strokeOpacity: Math.max(0.05, ui.repairPressure / 100),
    pickingSource, setPickingSource, hasAlignedOffset: Boolean(alignedOffset),
    resetAligned: () => setAlignedOffset(null),
  };
}
