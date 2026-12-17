import { useState, type MouseEvent, type RefObject } from 'react';
import { constrainCrop, dragCropInDisplaySpace, type CropDragHandle } from '../../../state/cropMath';
import { editorActions } from '../../../store/editorStore';
import type { CropSettings } from '../../../types/editor';
import type { PixelSize } from '../../../viewport/viewMath';
import type { Point } from '../gestures/coordinates';
import type { CanvasViewportProps } from '../viewportProps';

function angle(e: MouseEvent, cx: number, cy: number) {
  return Math.atan2(e.clientY - cy, e.clientX - cx) * 180 / Math.PI;
}

export function useCropGestures(
  { crop, onCropChange }: Pick<CanvasViewportProps, 'crop' | 'onCropChange'>,
  sourceSize: PixelSize,
  imageBoxRef: RefObject<HTMLDivElement | null>,
) {
  const { width, height } = sourceSize;
  const [drag, setDrag] = useState<{
    mode: CropDragHandle; startX: number; startY: number; origCrop: CropSettings;
  } | null>(null);
  const [rotate, setRotate] = useState<{
    cx: number; cy: number; startAngle: number; origCrop: CropSettings;
  } | null>(null);
  const [line, setLine] = useState<{ start: Point; end: Point } | null>(null);

  const onHandleDown = (e: MouseEvent, mode: CropDragHandle) => {
    e.stopPropagation();
    setDrag({ mode, startX: e.clientX, startY: e.clientY, origCrop: { ...crop, rect: { ...crop.rect } } });
  };
  const onRotateDown = (e: MouseEvent) => {
    const box = imageBoxRef.current?.getBoundingClientRect();
    if (!box) return;
    e.stopPropagation();
    const cx = box.left + box.width / 2;
    const cy = box.top + box.height / 2;
    setRotate({ cx, cy, startAngle: angle(e, cx, cy), origCrop: { ...crop, rect: { ...crop.rect } } });
  };

  const straighten = (base: CropSettings, delta: number, commit: boolean) => {
    const signed = base.flipH !== base.flipV ? -delta : delta;
    const value = Math.max(-45, Math.min(45, Math.round((base.straighten + signed) * 10) / 10));
    onCropChange(constrainCrop({ ...base, straighten: value }, width, height), commit);
  };

  const finishLine = (box: DOMRect) => {
    if (!line) return;
    setLine(null);
    const dx = (line.end[0] - line.start[0]) * box.width;
    const dy = (line.end[1] - line.start[1]) * box.height;
    if (Math.hypot(dx, dy) > 12) {
      let deg = Math.atan2(dy, dx) * 180 / Math.PI;
      while (deg > 45) deg -= 90;
      while (deg < -45) deg += 90;
      straighten(crop, -deg, true);
      editorActions.updateEditorUi({ cropStraightenTool: false });
    }
  };

  const update = (e: MouseEvent, box: DOMRect | undefined, commit: boolean) => {
    if (rotate) {
      let delta = angle(e, rotate.cx, rotate.cy) - rotate.startAngle;
      if (commit && Math.abs(delta) < 0.05) return;
      if (delta > 180) delta -= 360;
      if (delta < -180) delta += 360;
      straighten(rotate.origCrop, delta, commit);
    } else if (drag && box) {
      const dx = e.clientX - drag.startX;
      const dy = e.clientY - drag.startY;
      if (commit && Math.hypot(dx, dy) < 1.5) return;
      onCropChange(dragCropInDisplaySpace(drag.origCrop, drag.mode,
        dx / Math.max(box.width, 1), dy / Math.max(box.height, 1), width, height), commit);
    }
  };
  const reset = () => {
    setDrag(null);
    setRotate(null);
    setLine(null);
  };
  return { onHandleDown, onRotateDown, line, setLine, finishLine, update, reset,
    rotating: Boolean(rotate), dragging: Boolean(rotate || drag) };
}
