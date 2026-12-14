import { useEffect, useRef } from 'react';
import type { LiquifyDabPayload } from '../../../services/nativeClient';
import type { EditorUiState } from '../../../state/editorUiState';
import type { Point } from '../gestures/coordinates';
import type { CanvasViewportProps } from '../viewportProps';
import { liquifyMode } from './manualBrush';

interface LiquifyDrag {
  lastX: number;
  lastY: number;
  altKey: boolean;
  rafId: number | null;
  lastTickMs: number;
  strokeStarted: boolean;
}

export function useLiquifyStroke(
  active: boolean,
  ui: EditorUiState,
  { onLiquifyStrokeBegin, onLiquifyDabs }: Pick<CanvasViewportProps, 'onLiquifyStrokeBegin' | 'onLiquifyDabs'>,
) {
  const dragRef = useRef<LiquifyDrag | null>(null);
  const uiRef = useRef(ui);
  uiRef.current = ui;
  const radius = Math.max(0.004, ui.liquifySize / 1000);

  const cancelHold = () => {
    if (dragRef.current?.rafId != null) window.cancelAnimationFrame(dragRef.current.rafId);
    dragRef.current = null;
  };
  // A changed callback must not interrupt a stationary stroke.
  useEffect(() => cancelHold, [active]);

  const makeDab = (x: number, y: number, dx: number, dy: number, alt: boolean): LiquifyDabPayload => {
    const cur = uiRef.current;
    return {
      ...liquifyMode(cur.liquifyTool, alt),
      x,
      y,
      dx,
      dy,
      radius: Math.max(0.004, cur.liquifySize / 1000),
      pressure: cur.liquifyPressure / 100,
      rate: cur.liquifyRate / 100,
      pinEdges: cur.liquifyPinEdges,
    };
  };

  const begin = ([x, y]: Point, altKey: boolean) => {
    const initial = makeDab(x, y, 0, 0, altKey);
    const { mode } = initial;
    const push = mode === 'push' || mode === 'pushLeft';
    const drag: LiquifyDrag = {
      lastX: x,
      lastY: y,
      altKey,
      rafId: null,
      lastTickMs: performance.now(),
      strokeStarted: !push,
    };
    dragRef.current = drag;
    if (!push) {
      onLiquifyStrokeBegin();
      onLiquifyDabs([initial], true);
    }
    if (push || mode === 'freeze' || mode === 'thaw') return;
    const tickHold = (now: number) => {
      if (dragRef.current !== drag) return;
      if (now - drag.lastTickMs >= 30) {
        drag.lastTickMs = now;
        onLiquifyDabs([makeDab(drag.lastX, drag.lastY, 0, 0, drag.altKey)], true);
      }
      drag.rafId = window.requestAnimationFrame(tickHold);
    };
    drag.rafId = window.requestAnimationFrame(tickHold);
  };

  const move = ([x, y]: Point, altKey: boolean) => {
    const drag = dragRef.current;
    if (!drag) return false;
    drag.altKey = altKey;
    const curRadius = Math.max(0.004, uiRef.current.liquifySize / 1000);
    const dist = Math.hypot(x - drag.lastX, y - drag.lastY);
    const step = Math.max(0.0015, curRadius * 0.12);
    if (dist >= step) {
      if (!drag.strokeStarted) {
        drag.strokeStarted = true;
        onLiquifyStrokeBegin();
      }
      const count = Math.min(24, Math.max(1, Math.ceil(dist / step)));
      const dx = (x - drag.lastX) / count;
      const dy = (y - drag.lastY) / count;
      const dabs = [];
      for (let k = 1; k <= count; k++) {
        dabs.push(makeDab(drag.lastX + dx * k, drag.lastY + dy * k, dx, dy, altKey));
      }
      drag.lastX = x;
      drag.lastY = y;
      onLiquifyDabs(dabs, true);
    }
    return true;
  };

  const finish = () => {
    const drag = dragRef.current;
    if (!drag) return;
    const started = drag.strokeStarted;
    cancelHold();
    if (started) onLiquifyDabs([], false);
  };
  return { begin, move, finish, radius, dragging: () => dragRef.current !== null };
}
