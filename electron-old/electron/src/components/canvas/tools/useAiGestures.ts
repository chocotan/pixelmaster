import { useState, type MouseEvent } from 'react';
import type { EditorUiState } from '../../../state/editorUiState';
import type { AiBrushStrokePreview } from '../AiCreativeOverlay';
import { shouldSample, type ImagePointer, type Point } from '../gestures/coordinates';
import type { CanvasViewportProps } from '../viewportProps';

type AiActions = Pick<CanvasViewportProps, 'aiCreativeState' | 'onAiObjectPoint' | 'onAiObjectBox' |
  'onAiBrushStroke' | 'onAiEraseBackStroke' | 'onAiPasserbyToggle'>;

export function useAiGestures(active: boolean, ui: EditorUiState, actions: AiActions) {
  const [boxDrag, setBoxDrag] = useState<{ start: Point; end: Point } | null>(null);
  const [brushDrag, setBrushDrag] = useState<AiBrushStrokePreview | null>(null);
  const [hover, setHover] = useState<(Omit<AiBrushStrokePreview, 'points'> & { pos: Point }) | null>(null);

  const passerby = active && ui.aiCreativeMode === 'passerby';
  const object = active && ui.aiCreativeMode === 'object';
  const eraseBack = passerby && ui.aiPasserbyEraseBack;
  const edit = passerby && ui.aiPasserbyEditMask;
  const brushSizeKey = eraseBack ? 'aiPasserbyEraseBackSize' : edit ? 'aiPasserbyBrushSize'
    : object && (ui.aiObjectTool === 'brush' || ui.aiObjectTool === 'eraser') ? 'aiBrushSize' : null;
  const kind = eraseBack ? 'eraseBack' : 'mask';
  const radiusNorm = brushSizeKey ? Math.max(0.005, Math.min(0.22, ui[brushSizeKey] / 1000)) : 0;
  const defaultAdd = eraseBack ? ui.aiPasserbyEraseBackRestore
    : edit ? ui.aiPasserbyBrushMode === 'add' : ui.aiObjectTool === 'brush';

  const begin = (e: MouseEvent, point: Point) => {
    const { aiCreativeState } = actions;
    const [x, y] = point;
    if (brushSizeKey) {
      if (aiCreativeState?.busy || e.button !== 0) return true;
      const add = e.altKey ? !defaultAdd : defaultAdd;
      setBrushDrag({ points: [point], radiusNorm, add, kind });
      setHover({ pos: point, radiusNorm, add, kind });
      return true;
    }
    if (object) {
      if (aiCreativeState?.busy) return true;
      if (e.button === 0) {
        setBoxDrag({ start: point, end: point });
        return true;
      }
      if (e.button === 2) {
        e.preventDefault();
        actions.onAiObjectPoint?.(x, y, false);
        return true;
      }
    }
    if (passerby && e.button === 0) {
      if (aiCreativeState?.busy) return true;
      const hits = (aiCreativeState?.passerbyCandidates ?? []).filter(
        ({ bboxNorm: b }) => x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3],
      );
      if (hits.length > 0) {
        hits.sort((a, b) => {
          const areaA = Math.max(0, a.bboxNorm[2] - a.bboxNorm[0]) * Math.max(0, a.bboxNorm[3] - a.bboxNorm[1]);
          const areaB = Math.max(0, b.bboxNorm[2] - b.bboxNorm[0]) * Math.max(0, b.bboxNorm[3] - b.bboxNorm[1]);
          return areaA - areaB;
        });
        actions.onAiPasserbyToggle?.(hits[0].id);
        return true;
      }
      return false;
    }
    return false;
  };

  const move = (pointer: ImagePointer | null, altKey: boolean) => {
    if (brushSizeKey && pointer && (pointer.inside || brushDrag)) {
      const { point } = pointer;
      const add = brushDrag?.add ?? (altKey ? !defaultAdd : defaultAdd);
      setHover({ pos: point, radiusNorm, add, kind });
      if (brushDrag) {
        if (brushDrag.points.length < 240 && shouldSample(brushDrag.points, point, radiusNorm, 0.004)) {
          setBrushDrag({ ...brushDrag, points: [...brushDrag.points, point] });
        }
        return true;
      }
    } else if (hover) setHover(null);
    if (boxDrag && pointer) {
      setBoxDrag({ ...boxDrag, end: pointer.point });
      return true;
    }
    return false;
  };

  const finish = () => {
    if (brushDrag) {
      setBrushDrag(null);
      const commit = brushDrag.kind === 'eraseBack' ? actions.onAiEraseBackStroke : actions.onAiBrushStroke;
      commit?.(brushDrag.points, brushDrag.add);
      return true;
    }
    if (!boxDrag) return false;
    setBoxDrag(null);
    const { start: [x, y], end: [ex, ey] } = boxDrag;
    if (Math.abs(ex - x) > 0.015 || Math.abs(ey - y) > 0.015) {
      actions.onAiObjectBox?.([Math.min(x, ex), Math.min(y, ey), Math.max(x, ex), Math.max(y, ey)]);
    } else actions.onAiObjectPoint?.(x, y, true);
    return true;
  };

  const leave = () => {
    setHover(null);
    setBrushDrag(null);
  };
  return { begin, move, finish, leave, boxDrag, brushDrag, hover, brushSizeKey, passerbyEditing: edit || eraseBack } as const;
}
