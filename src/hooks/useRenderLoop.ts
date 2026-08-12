import { useCallback, useEffect, useRef } from "react";
import type { RefObject } from "react";
import { renderFrame, rendererStatus, setCurvePoints } from "../api/ipc";
import { useStore } from "../store";
import { computeHistogram } from "../components/Histogram";

/** Renders the current params to the canvas and updates perf + histogram. */
export function useRenderLoop(canvasRef: RefObject<HTMLCanvasElement | null>) {
  /** histogram only depends on grading params + curve + source, never on zoom/pan */
  const lastHistKey = useRef("");
  const renderGeneration = useRef(0);
  const underlayGeneration = useRef(0);
  const levelsUnderlayGeneration = useRef(0);
  const requestRenderRef = useRef<() => void>(() => {});
  const requestRender = useCallback(() => requestRenderRef.current(), []);

  const renderOnce = useCallback(async (intent?: number) => {
    const generation = intent ?? ++renderGeneration.current;
    const canvas = canvasRef.current;
    const s = useStore.getState();
    const photoPath = s.photos[s.currentIndex]?.path;
    if (!canvas || !s.source || !photoPath) return;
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
      const buf = await renderFrame(
        req,
        canvas.width,
        canvas.height,
        photoPath,
        true,
        s.activeInstanceId,
      );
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
        `#${s.renderRevision}:face${s.activeFace}:${s.activeInstanceId ?? ""}`;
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
        const store = useStore.getState();
        store.setPerf(1000 / elapsed, elapsed);
        store.setRendererReady();
      }
    } catch (reason) {
      if (!isCurrent()) return;
      console.warn("render_frame failed", reason);
      try {
        const status = await rendererStatus();
        if (isCurrent() && status.state === "unavailable") {
          useStore
            .getState()
            .setRendererUnavailable("渲染器进程已停止，当前照片与调整已保留。");
        }
      } catch (statusReason) {
        if (isCurrent()) console.warn("renderer_status failed", statusReason);
      }
    }
  }, [canvasRef]);

  // re-render on param/source change (single-flight, latest state wins)
  useEffect(() => {
    let queued = false;
    let running = false;
    let pendingGeneration: number | null = null;
    let cancelled = false;
    const enqueue = () => {
      if (queued || running || cancelled) return;
      queued = true;
      requestAnimationFrame(() => {
        queued = false;
        void run();
      });
    };
    const run = async () => {
      if (cancelled || running) return;
      running = true;
      try {
        while (!cancelled && pendingGeneration !== null) {
          const generation = pendingGeneration;
          pendingGeneration = null;
          if (generation === renderGeneration.current) await renderOnce(generation);
        }
      } finally {
        running = false;
        // A request can arrive after the loop observes an empty queue but before
        // running is cleared. Re-check here so an explicit renderer retry cannot
        // lose the first recovery frame.
        if (!cancelled && pendingGeneration !== null) enqueue();
      }
    };
    const schedule = () => {
      pendingGeneration = ++renderGeneration.current;
      ++underlayGeneration.current;
      enqueue();
    };
    requestRenderRef.current = schedule;
    const unsubscribe = useStore.subscribe((s, prev) => {
      if (
        s.params !== prev.params ||
        s.source !== prev.source ||
        s.renderRevision !== prev.renderRevision ||
        s.activeFace !== prev.activeFace ||
        s.activeInstanceId !== prev.activeInstanceId
      ) {
        schedule();
      }
    });
    return () => {
      cancelled = true;
      ++renderGeneration.current;
      ++underlayGeneration.current;
      requestRenderRef.current = () => {};
      unsubscribe();
    };
  }, [renderOnce]);

  // 曲线面板底纹：无曲线小图渲染，只随调色参数/照片变化（拉曲线不触发）
  const params = useStore((s) => s.params);
  const source = useStore((s) => s.source);
  const renderRevision = useStore((s) => s.renderRevision);
  const activeFace = useStore((s) => s.activeFace);
  const activeInstanceId = useStore((s) => s.activeInstanceId);
  const lastUnderlayKey = useRef("");
  useEffect(() => {
    if (!source) return;
    const state = useStore.getState();
    const photoPath = state.photos[state.currentIndex]?.path;
    if (!photoPath) return;
    const key =
      JSON.stringify({ ...params, zoom: 0, panX: 0, panY: 0, applyCurve: 0 }) +
      `${photoPath}:${source.width}x${source.height}#${renderRevision}` +
      `:face${activeFace}:${activeInstanceId ?? ""}`;
    if (key === lastUnderlayKey.current) return;
    lastUnderlayKey.current = key;
    const generation = ++underlayGeneration.current;
    let cancelled = false;
    const id = setTimeout(async () => {
      const req = { ...params, zoom: 1, panX: 0, panY: 0, applyCurve: 0, activeFace };
      const w = 384;
      const h = Math.max(16, Math.round((w * source.height) / source.width));
      try {
        const buf = await renderFrame(req, w, h, photoPath, false, activeInstanceId);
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
  }, [params, source, renderRevision, activeFace, activeInstanceId]);

  // 色阶面板底纹：levels 恒等 + HSL 置零 + applyCurve=0 → 精确的色阶级输入，
  // key 不含 levels/hsl/curves，拖色阶/HSL/曲线不会触发重渲染
  const lastLevelsKey = useRef("");
  useEffect(() => {
    if (!source) return;
    const state = useStore.getState();
    const photoPath = state.photos[state.currentIndex]?.path;
    if (!photoPath) return;
    const req = {
      ...params,
      zoom: 1,
      panX: 0,
      panY: 0,
      applyCurve: 0,
      levelsInBlack: 0,
      levelsInWhite: 1,
      levelsGamma: 1,
      levelsOutBlack: 0,
      levelsOutWhite: 1,
      levelsRgb: [
        [0, 1, 1, 0, 1],
        [0, 1, 1, 0, 1],
        [0, 1, 1, 0, 1],
      ],
      hsl: Array.from({ length: 8 }, () => [0, 0, 0]),
      activeFace,
    };
    const key =
      JSON.stringify(req) +
      `${photoPath}:${source.width}x${source.height}#${renderRevision}` +
      `:${activeInstanceId ?? ""}`;
    if (key === lastLevelsKey.current) return;
    lastLevelsKey.current = key;
    // 独立的代数计数器：与曲线底纹共用会使两条通道互相作废
    const generation = ++levelsUnderlayGeneration.current;
    let cancelled = false;
    const id = setTimeout(async () => {
      const w = 384;
      const h = Math.max(16, Math.round((w * source.height) / source.width));
      try {
        const buf = await renderFrame(req, w, h, photoPath, false, activeInstanceId);
        if (cancelled || generation !== levelsUnderlayGeneration.current) return;
        const bmp = await createImageBitmap(new Blob([buf], { type: "image/jpeg" }));
        if (cancelled || generation !== levelsUnderlayGeneration.current) {
          bmp.close();
          return;
        }
        useStore.getState().setLevelsUnderlay(computeHistogram(bmp));
        bmp.close();
      } catch (reason) {
        if (!cancelled && generation !== levelsUnderlayGeneration.current) {
          console.warn("levels underlay render failed", reason);
        }
      }
    }, 100);
    return () => {
      cancelled = true;
      clearTimeout(id);
    };
  }, [params, source, renderRevision, activeFace, activeInstanceId]);

  // curve control points -> engine LUT (debounced, only changed channels) -> re-render
  const curves = useStore((s) => s.curves);
  const prevCurves = useRef<string[]>([]);
  useEffect(() => {
    const state = useStore.getState();
    const photoPath = state.photos[state.currentIndex]?.path;
    if (!state.source || !photoPath) return;
    ++renderGeneration.current;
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
          if (cancelled) return;
          useStore.getState().bumpRenderRevision();
        })
        .catch((reason) => {
          if (!cancelled) console.warn("set_curve_points failed", reason);
        });
    }, 60);
    return () => {
      cancelled = true;
      clearTimeout(id);
    };
  }, [curves, source]);

  return requestRender;
}
