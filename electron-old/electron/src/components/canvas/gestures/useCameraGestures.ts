import { useEffect, useLayoutEffect, useRef, useState, type MouseEvent } from 'react';
import { beginInteraction, interactionPhotoEpoch, markInteraction } from '../../../state/interactionTrace';
import { editorActions } from '../../../store/editorStore';
import type { CanvasLayout } from '../presentation/useCanvasLayout';
import type { CanvasViewportProps } from '../viewportProps';

export function useCameraGestures(
  { containerRef, presented, activeTab, zoom, pan, hasRenderablePhoto }: CanvasLayout,
  { compareMode, targetVersion }: Pick<CanvasViewportProps, 'compareMode' | 'targetVersion'>,
) {
  const wheel = useRef<{
    raf: number; zoom: number; pan: typeof pan; cx: number; cy: number;
  } | null>(null);
  const pendingPan = useRef<{ raf: number; pan: typeof pan } | null>(null);
  const flushPan = () => {
    const pending = pendingPan.current;
    pendingPan.current = null;
    if (pending) editorActions.setPan(pending.pan);
  };
  useLayoutEffect(() => () => {
    if (wheel.current) cancelAnimationFrame(wheel.current.raf);
    if (pendingPan.current) cancelAnimationFrame(pendingPan.current.raf);
    wheel.current = null;
    pendingPan.current = null;
  }, [presented.version.photoEpoch, activeTab]);

  const onWheel = (e: globalThis.WheelEvent) => {
    if (hasRenderablePhoto) {
      const id = beginInteraction('wheel', '缩放', 'zoom');
      const version = presented.afterViewport?.version;
      markInteraction(id, {
        photoEpoch: interactionPhotoEpoch() ?? version?.photoEpoch ?? targetVersion?.photoEpoch,
        recipeRevision: version?.intentSeq ?? targetVersion?.recipeRevision,
        geometryRevision: version?.geometryRevision ?? targetVersion?.geometryRevision,
        renderMode: 'viewport_pending', cacheStatus: 'native_pending', zoomed: true,
        tInputMs: performance.now(), tStrategyMs: performance.now(),
      });
    }
    e.preventDefault();
    const container = containerRef.current;
    if (!container || !e.deltaY) return;
    const curZoom = wheel.current?.zoom ?? zoom;
    // Preserve wheel notches, but don't turn a fractional trackpad delta into a full notch.
    const steps = e.deltaMode === 0 ? Math.max(-1, Math.min(1, -e.deltaY / 100)) : -Math.sign(e.deltaY);
    const nextZoom = Math.min(16, Math.max(0.1, curZoom * 1.15 ** steps));
    if (nextZoom === curZoom) return;
    const rect = container.getBoundingClientRect();
    if (!wheel.current) {
      const raf = requestAnimationFrame(() => {
        const pending = wheel.current;
        wheel.current = null;
        if (pending) editorActions.setCamera(pending.zoom, pending.pan);
      });
      wheel.current = { raf, zoom, pan, cx: rect.left + rect.width / 2, cy: rect.top + rect.height / 2 };
    }
    const pending = wheel.current;
    const mx = e.clientX - pending.cx, my = e.clientY - pending.cy;
    const ratio = nextZoom / curZoom;
    const maxPanX = Math.max(rect.width * 0.85, rect.width * nextZoom * 0.75);
    const maxPanY = Math.max(rect.height * 0.85, rect.height * nextZoom * 0.75);
    const rawX = mx - (mx - pending.pan.x) * ratio;
    const rawY = my - (my - pending.pan.y) * ratio;
    pending.pan = {
      x: Math.max(-maxPanX, Math.min(maxPanX, rawX)),
      y: Math.max(-maxPanY, Math.min(maxPanY, rawY)),
    };
    pending.zoom = nextZoom;
  };
  const onWheelRef = useRef(onWheel);
  onWheelRef.current = onWheel;
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const handler = (ev: globalThis.WheelEvent) => onWheelRef.current(ev);
    el.addEventListener('wheel', handler, { passive: false });
    return () => el.removeEventListener('wheel', handler);
  }, [containerRef]);

  const [splitPos, setSplitPos] = useState(0.5);
  const [drag, setDrag] = useState<'split' | { x: number; y: number; origin: typeof pan } | null>(null);
  const begin = (e: MouseEvent, box?: DOMRect) => {
    if (compareMode === 'split' && box && Math.abs(e.clientX - (box.left + box.width * splitPos)) < 12) {
      setDrag('split');
    } else {
      setDrag({ x: e.clientX, y: e.clientY, origin: pan });
    }
  };
  const move = (e: MouseEvent, box?: DOMRect) => {
    if (drag === 'split') {
      if (box) setSplitPos(Math.min(0.98, Math.max(0.02, (e.clientX - box.left) / box.width)));
    } else if (drag) {
      const next = { x: drag.origin.x + (e.clientX - drag.x), y: drag.origin.y + (e.clientY - drag.y) };
      if (pendingPan.current) pendingPan.current.pan = next;
      else pendingPan.current = { raf: requestAnimationFrame(flushPan), pan: next };
    }
  };
  const finish = () => {
    if (pendingPan.current) {
      cancelAnimationFrame(pendingPan.current.raf);
      flushPan();
    }
    setDrag(null);
  };
  return { onWheel, splitPos, panning: !!drag && drag !== 'split', splitting: drag === 'split',
    begin, move, finish };
}
