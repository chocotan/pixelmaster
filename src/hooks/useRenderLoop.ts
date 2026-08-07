import { useCallback, useEffect, useRef } from "react";
import type { RefObject } from "react";
import { renderFrame, setCurvePoints } from "../api/ipc";
import { useStore } from "../store";
import { computeHistogram } from "../components/Histogram";

/** Renders the current params to the canvas and updates perf + histogram. */
export function useRenderLoop(canvasRef: RefObject<HTMLCanvasElement | null>) {
  /** histogram only depends on grading params + curve + source, never on zoom/pan */
  const lastHistKey = useRef("");
  const renderGeneration = useRef(0);
  const underlayGeneration = useRef(0);

  const renderOnce = useCallback(async () => {
    const canvas = canvasRef.current;
    const s = useStore.getState();
    const photoPath = s.photos[s.currentIndex]?.path;
    if (!canvas || !s.source || !photoPath) return;
    const generation = ++renderGeneration.current;
    const isCurrent = () => {
      const current = useStore.getState();
      return (
        generation === renderGeneration.current &&
        canvasRef.current === canvas &&
        current.photos[current.currentIndex]?.path === photoPath
      );
    };
    const t0 = performance.now();
    // 视口缩放/平移全部在 CSS 层；引擎永远渲染全图，canvas 分辨率随 zoom 提升
    const req = { ...s.params, zoom: 1, panX: 0, panY: 0, activeFace: s.activeFace };
    try {
      const buf = await renderFrame(req, canvas.width, canvas.height, photoPath, true);
      if (!isCurrent()) return;
      const bmp = await createImageBitmap(new Blob([buf], { type: "image/jpeg" }));
      if (!isCurrent()) {
        bmp.close();
        return;
      }
      const ctx = canvas.getContext("2d")!;
      ctx.drawImage(bmp, 0, 0);
      bmp.close();
      // 直方图从刚渲染的 bitmap 统计（画布 width/height 变化会清空位图，不可信），
      // 且只在调色参数/曲线/照片变化时重算——缩放平移不影响
      const histKey =
        JSON.stringify({ ...s.params, zoom: 0, panX: 0, panY: 0, applyCurve: 0 }) +
        JSON.stringify(s.curves) +
        `${photoPath}:${s.source.width}x${s.source.height}` +
        `#${s.renderRevision}`;
      if (histKey !== lastHistKey.current) {
        const hbmp = await createImageBitmap(new Blob([buf], { type: "image/jpeg" }));
        if (!isCurrent()) {
          hbmp.close();
          return;
        }
        lastHistKey.current = histKey;
        useStore.getState().setHistogram(computeHistogram(hbmp));
        hbmp.close();
      }
      if (isCurrent()) {
        const elapsed = performance.now() - t0;
        useStore.getState().setPerf(1000 / elapsed, elapsed);
      }
    } catch (reason) {
      if (isCurrent()) console.warn("render_frame failed", reason);
    }
  }, [canvasRef]);

  // re-render on param/source change (single-flight, latest state wins)
  useEffect(() => {
    let queued = false;
    let running = false;
    let pending = false;
    let cancelled = false;
    const run = async () => {
      if (cancelled || running) return;
      running = true;
      do {
        pending = false;
        await renderOnce();
      } while (pending && !cancelled);
      running = false;
    };
    const schedule = () => {
      pending = true;
      if (queued || running) return;
      queued = true;
      requestAnimationFrame(() => {
        queued = false;
        void run();
      });
    };
    const unsubscribe = useStore.subscribe((s, prev) => {
      if (
        s.params !== prev.params ||
        s.source !== prev.source ||
        s.renderRevision !== prev.renderRevision
      )
        schedule();
    });
    return () => {
      cancelled = true;
      unsubscribe();
    };
  }, [renderOnce]);

  // 曲线面板底纹：无曲线小图渲染，只随调色参数/照片变化（拉曲线不触发）
  const params = useStore((s) => s.params);
  const source = useStore((s) => s.source);
  const renderRevision = useStore((s) => s.renderRevision);
  const lastUnderlayKey = useRef("");
  useEffect(() => {
    if (!source) return;
    const state = useStore.getState();
    const photoPath = state.photos[state.currentIndex]?.path;
    if (!photoPath) return;
    const key =
      JSON.stringify({ ...params, zoom: 0, panX: 0, panY: 0, applyCurve: 0 }) +
      `${photoPath}:${source.width}x${source.height}#${renderRevision}`;
    if (key === lastUnderlayKey.current) return;
    lastUnderlayKey.current = key;
    const generation = ++underlayGeneration.current;
    let cancelled = false;
    const id = setTimeout(async () => {
      const req = { ...params, zoom: 1, panX: 0, panY: 0, applyCurve: 0 };
      const w = 384;
      const h = Math.max(16, Math.round((w * source.height) / source.width));
      try {
        const buf = await renderFrame(req, w, h, photoPath, false);
        if (cancelled || generation !== underlayGeneration.current) return;
        const bmp = await createImageBitmap(new Blob([buf], { type: "image/jpeg" }));
        if (cancelled || generation !== underlayGeneration.current) {
          bmp.close();
          return;
        }
        useStore.getState().setCurveUnderlay(computeHistogram(bmp));
        bmp.close();
      } catch (reason) {
        if (!cancelled && generation === underlayGeneration.current) {
          console.warn("curve underlay render failed", reason);
        }
      }
    }, 100);
    return () => {
      cancelled = true;
      clearTimeout(id);
    };
  }, [params, source, renderRevision]);

  // curve control points -> engine LUT (debounced, only changed channels) -> re-render
  const curves = useStore((s) => s.curves);
  const prevCurves = useRef<string[]>([]);
  useEffect(() => {
    const state = useStore.getState();
    const photoPath = state.photos[state.currentIndex]?.path;
    if (!state.source || !photoPath) return;
    let cancelled = false;
    const id = setTimeout(() => {
      const pushes: Promise<unknown>[] = [];
      for (let ch = 0; ch < 4; ch++) {
        const key = JSON.stringify(curves[ch]);
        if (prevCurves.current[ch] !== key) {
          prevCurves.current[ch] = key;
          pushes.push(setCurvePoints(ch, curves[ch], photoPath));
        }
      }
      void Promise.all(pushes)
        .then(() => {
          if (!cancelled) return renderOnce();
        })
        .catch((reason) => {
          if (!cancelled) console.warn("set_curve_points failed", reason);
        });
    }, 60);
    return () => {
      cancelled = true;
      clearTimeout(id);
    };
  }, [curves, source, renderOnce]);

  return renderOnce;
}
