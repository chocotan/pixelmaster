import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { isTracePending, markInteraction, markTraceUiPaint, visualTraceId } from '../../../state/interactionTrace';
import { THEME_CHANGE_EVENT } from '../../../state/theme';
import type { AtomicPresenter, TextureSlotState } from '../../../viewport/AtomicPresenter';
import { createPresentationAck } from '../presentationAck';
import { drawPresentedSnapshot, disposeViewportGl, type ClonePreviewParams, type GlState } from '../webglRenderer';
import { cameraPreview } from './cameraPreview';
import type { CanvasLayout } from './useCanvasLayout';

export function useViewportCanvas(layout: CanvasLayout, splitPos: number, clonePreview: ClonePreviewParams | null) {
  const { presenter, presented, staged, processing, hasRenderablePhoto, activeTab, crop, compareMode,
    containerSize, computedImgRect, zoom, logicalSize } = layout;
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const glStateRef = useRef<GlState | null>(null);
  const glFailedRef = useRef(false);
  const [presenterTick, setPresenterTick] = useState(0);
  const isPaintingRef = useRef(false);
  const lastDrawRef = useRef<readonly unknown[] | null>(null);
  const overview = presenter.getCameraOverview();
  const lastSlots = useRef({ presented, staged, overview });
  lastSlots.current = { presented, staged, overview };
  const [themeTick, setThemeTick] = useState(0);
  const presentations = useRef<ReturnType<typeof createPresentationAck> | null>(null);
  useEffect(() => {
    const onTheme = () => setThemeTick((t) => t + 1);
    window.addEventListener(THEME_CHANGE_EVENT, onTheme);
    return () => window.removeEventListener(THEME_CHANGE_EVENT, onTheme);
  }, []);

  const cropEditing = activeTab === 'crop';
  const cpuClonePreview = glFailedRef.current ? clonePreview : null;
  const glClonePreview = glFailedRef.current ? null : clonePreview;
  const dpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1;
  const drawArgs = useMemo(() => ({
    hasRenderablePhoto, crop, cropEditing, compareMode, splitPos,
    containerSize, computedImgRect, zoom, clonePreview: glClonePreview,
  }), [hasRenderablePhoto, crop, cropEditing, compareMode, splitPos,
    containerSize, computedImgRect, zoom, glClonePreview, themeTick, dpr]);
  const drawArgsRef = useRef(drawArgs);
  drawArgsRef.current = drawArgs;
  const lastPaintedRef = useRef<{
    args: typeof drawArgs;
    snapshot: ReturnType<AtomicPresenter['getPresented']>;
    staged: ReturnType<AtomicPresenter['getStaged']>;
    target: ReturnType<AtomicPresenter['getTarget']>;
    overview: TextureSlotState | null;
    processing: boolean;
  } | null>(null);

  const paintCanvasNow = useCallback(
    (committedAt: number) => {
      const canvas = canvasRef.current;
      const args = drawArgsRef.current;
      if (!canvas || !args.hasRenderablePhoto) return;
      const snapshot = presenter.getPresented();
      const currentStaged = presenter.getStaged();
      const target = presenter.getTarget();
      const fallbackAfter = presenter.getCameraOverview();
      const last = lastPaintedRef.current;
      if (last?.args === args && last.snapshot === snapshot && last.staged === currentStaged &&
        last.target === target && last.overview === fallbackAfter && last.processing === presenter.getProcessing()) return;
      isPaintingRef.current = true;
      let timings: ReturnType<typeof drawPresentedSnapshot>;
      try {
        timings = drawPresentedSnapshot({
          canvas,
          glStateRef,
          glFailedRef,
          snapshot,
          staged: currentStaged,
          markUploaded: (role, digest) => presenter.markUploadedToGl(role, digest),
          commitReady: () => presenter.commitReady(),
          getProcessing: presenter.getProcessing,
          ...args,
          target,
          lastDrawRef,
          fallbackAfter,
        });
      } finally {
        isPaintingRef.current = false;
      }
      const committed = presenter.getPresented();
      if (committed !== snapshot) setPresenterTick((tick) => tick + 1);
      lastPaintedRef.current = lastDrawRef.current
        ? { args, snapshot: committed, staged: presenter.getStaged(), target, overview: fallbackAfter, processing: presenter.getProcessing() }
        : null;
      if (timings) {
        const traceIds = [...new Set(timings.sources.map(visualTraceId).filter(isTracePending))];
        const gl = glStateRef.current?.gl;
        for (const traceId of traceIds) {
          if (gl && traceId !== undefined) {
            const ack = presentations.current ??= createPresentationAck(isTracePending, markTraceUiPaint, () => {
              // Retry only on the next valid notification, with another real draw and fence.
              lastPaintedRef.current = null;
              lastDrawRef.current = null;
            });
            if (ack.enqueue(traceId, gl, canvas)) {
              markInteraction(traceId, {
                texUploadMs: timings.texUploadMs,
                glDrawMs: timings.glDrawMs,
                tReactCommitMs: committedAt,
                tGlDrawMs: performance.now(),
              });
            }
          }
        }
      }
    },
    [presenter],
  );

  useEffect(
    () =>
      presenter.subscribe(() => {
        if (isPaintingRef.current) return;
        const prev = lastSlots.current;
        if (presenter.getPresented() === prev.presented && presenter.getStaged() === prev.staged &&
            presenter.getCameraOverview() === prev.overview) {
          paintCanvasNow(performance.now());
          return;
        }
        setPresenterTick((t) => t + 1);
      }),
    [presenter, paintCanvasNow],
  );
  useLayoutEffect(() => {
    paintCanvasNow(performance.now());
  }, [presenterTick, drawArgs, paintCanvasNow]);

  useEffect(() => {
    if (!hasRenderablePhoto) return;
    return () => {
      presentations.current?.dispose();
      presentations.current = null;
      lastPaintedRef.current = null;
      lastDrawRef.current = null;
      if (glStateRef.current) disposeViewportGl(glStateRef.current);
      glStateRef.current = null;
      glFailedRef.current = false;
    };
  }, [hasRenderablePhoto]);

  const physicalRatio = presented.view ? presented.view.dpr / dpr : 1;
  const preview = cameraPreview(presented, presenter.getTarget(), overview, processing);
  const rect = preview?.view.imageRect ?? presented.view?.imageRect ?? computedImgRect;
  const imageRect = rect ? {
    left: rect.left * physicalRatio, top: rect.top * physicalRatio,
    width: rect.width * physicalRatio, height: rect.height * physicalRatio,
  } : { left: 0, top: 0, ...logicalSize };
  return { canvasRef, imageRect, cpuClonePreview, showingCropPreview: Boolean(preview?.selection) };
}
