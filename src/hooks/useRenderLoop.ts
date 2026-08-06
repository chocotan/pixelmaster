import { useCallback, useEffect, useRef } from "react";
import type { RefObject } from "react";
import { renderFrame, setCurvePoints } from "../api/ipc";
import { useStore } from "../store";
import { computeHistogram } from "../components/Histogram";

/** Renders the current params to the canvas and updates perf + histogram. */
export function useRenderLoop(canvasRef: RefObject<HTMLCanvasElement | null>) {
  /** histogram only depends on grading params + curve + source, never on zoom/pan */
  const lastHistKey = useRef("");

  const renderOnce = useCallback(async () => {
    const canvas = canvasRef.current;
    if (!canvas || !useStore.getState().source) return;
    const s = useStore.getState();
    const t0 = performance.now();
    // 视口缩放/平移全部在 CSS 层；引擎永远渲染全图，canvas 分辨率随 zoom 提升
    const req = { ...s.params, zoom: 1, panX: 0, panY: 0, activeFace: s.activeFace };
    const buf = await renderFrame(req, canvas.width, canvas.height);
    const bmp = await createImageBitmap(new Blob([buf], { type: "image/jpeg" }));
    const ctx = canvas.getContext("2d")!;
    ctx.drawImage(bmp, 0, 0);
    bmp.close();
    // 直方图从刚渲染的 bitmap 统计（画布 width/height 变化会清空位图，不可信），
    // 且只在调色参数/曲线/照片变化时重算——缩放平移不影响
    const histKey =
      JSON.stringify({ ...s.params, zoom: 0, panX: 0, panY: 0, applyCurve: 0 }) +
      JSON.stringify(s.curves) +
      (s.source ? `${s.source.width}x${s.source.height}` : "");
    if (histKey !== lastHistKey.current) {
      lastHistKey.current = histKey;
      const hbmp = await createImageBitmap(new Blob([buf], { type: "image/jpeg" }));
      useStore.getState().setHistogram(computeHistogram(hbmp));
      hbmp.close();
    }
    useStore.getState().setPerf(1000 / (performance.now() - t0), performance.now() - t0);
  }, [canvasRef]);

  // re-render on param/source change (rAF-coalesced)
  useEffect(() => {
    let queued = false;
    const schedule = () => {
      if (queued) return;
      queued = true;
      requestAnimationFrame(() => {
        queued = false;
        void renderOnce();
      });
    };
    return useStore.subscribe((s, prev) => {
      if (s.params !== prev.params || s.source !== prev.source) schedule();
    });
  }, [renderOnce]);

  // 曲线面板底纹：无曲线小图渲染，只随调色参数/照片变化（拉曲线不触发）
  const params = useStore((s) => s.params);
  const source = useStore((s) => s.source);
  const lastUnderlayKey = useRef("");
  useEffect(() => {
    if (!source) return;
    const key =
      JSON.stringify({ ...params, zoom: 0, panX: 0, panY: 0, applyCurve: 0 }) +
      `${source.width}x${source.height}`;
    if (key === lastUnderlayKey.current) return;
    lastUnderlayKey.current = key;
    const id = setTimeout(async () => {
      const req = { ...params, zoom: 1, panX: 0, panY: 0, applyCurve: 0 };
      const w = 384;
      const h = Math.max(16, Math.round((w * source.height) / source.width));
      const buf = await renderFrame(req, w, h);
      const bmp = await createImageBitmap(new Blob([buf], { type: "image/jpeg" }));
      useStore.getState().setCurveUnderlay(computeHistogram(bmp));
      bmp.close();
    }, 100);
    return () => clearTimeout(id);
  }, [params, source]);

  // curve control points -> engine LUT (debounced, only changed channels) -> re-render
  const curves = useStore((s) => s.curves);
  const prevCurves = useRef<string[]>([]);
  useEffect(() => {
    if (!useStore.getState().source) return;
    const id = setTimeout(() => {
      const pushes: Promise<unknown>[] = [];
      for (let ch = 0; ch < 4; ch++) {
        const key = JSON.stringify(curves[ch]);
        if (prevCurves.current[ch] !== key) {
          prevCurves.current[ch] = key;
          pushes.push(setCurvePoints(ch, curves[ch]));
        }
      }
      Promise.all(pushes).then(() => renderOnce());
    }, 60);
    return () => clearTimeout(id);
  }, [curves, renderOnce]);

  return renderOnce;
}
