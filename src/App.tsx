import { useEffect, useMemo, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import type { InpaintStroke } from "./types";
import { defaultParams, isRawSource } from "./types";
import { kelvinToRasterTemp, rasterTempToKelvin, solveWb } from "./utils/wb";
import { renderFrame } from "./api/ipc";
import { useImageLoader } from "./hooks/useImageLoader";
import { useRenderLoop } from "./hooks/useRenderLoop";
import { useStore } from "./store";
import { Section, Slider } from "./components/controls";
import { Histogram } from "./components/Histogram";
import { CurveEditor } from "./components/CurveEditor";
import { WbPanel } from "./components/panels/WbPanel";
import { HslPanel } from "./components/panels/HslPanel";
import { LocalTonePanel } from "./components/panels/LocalTonePanel";
import { CalibrationPanel } from "./components/panels/CalibrationPanel";
import { LevelsEditor } from "./components/LevelsEditor";
import { ColorEditor } from "./components/ColorEditor";
import { ColorGrading } from "./components/ColorGrading";
import { rgbToHsl255 } from "./utils/color";
import Filmstrip from "./components/Filmstrip";
import AiPanel from "./components/AiPanel";
import BeautyPanel from "./components/panels/BeautyPanel";
import Home from "./components/Home";
import { PANELS } from "./store/panels";

const BTN =
  "whitespace-nowrap rounded border border-[var(--hairline)] px-2 py-0.5 text-[11px] text-[var(--text-2)] hover:text-[var(--text)]";

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const mainRef = useRef<HTMLElement>(null);
  const renderOnce = useRenderLoop(canvasRef);
  const {
    openFiles,
    select,
    openProjectPath,
    createProject,
    backToHome,
    exportJpeg,
    removePhotoAt,
    retryCurrentRenderer,
  } = useImageLoader(renderOnce);
  const { fps, frameMs, source, loading, panelWidth, panelOpen, view, projectName } = useStore();
  const togglePanel = useStore((s) => s.togglePanel);
  const resetParams = useStore((s) => s.resetParams);
  const resetCurves = useStore((s) => s.resetCurves);
  const setPanelWidth = useStore((s) => s.setPanelWidth);
  const zoom = useStore((s) => s.params.zoom);
  const ai = useStore((s) => s.ai);
  const rightTab = useStore((s) => s.rightTab);
  const setRightTab = useStore((s) => s.setRightTab);
  const currentIndex = useStore((s) => s.currentIndex);
  const inpaintEnabled = useStore((s) => s.inpaintEnabled);
  const wbPickerArmed = useStore((s) => s.wbPicker);
  const cePickerArmed = useStore((s) => s.cePicker);
  const inpaintStrokes = useStore((s) => s.inpaintStrokes);
  const [draftStroke, setDraftStroke] = useState<InpaintStroke | null>(null);
  // ---- 按住看原图：overlay 独立 <img>，不触碰主 canvas，避免与渲染循环竞争 ----
  const [originalPreview, setOriginalPreview] = useState<string | null>(null);
  const [holdingOriginal, setHoldingOriginal] = useState(false);
  const holdingOriginalRef = useRef(false);
  const originalCacheRef = useRef<Map<string, string>>(new Map());
  const renderRevision = useStore((s) => s.renderRevision);
  const rendererUiState = useStore((s) => s.rendererUiState);
  const rendererError = useStore((s) => s.rendererError);
  const photoSelectionError = useStore((s) => s.photoSelectionError);
  const currentPhotoBroken = useStore((s) => s.photos[s.currentIndex]?.broken === true);

  const showOriginal = async () => {
    if (holdingOriginalRef.current) return;
    const canvas = canvasRef.current;
    const s = useStore.getState();
    const photoPath = s.photos[s.currentIndex]?.path;
    if (!canvas || !s.source || !photoPath) return;
    holdingOriginalRef.current = true;
    setHoldingOriginal(true);
    const key = `${photoPath}:${canvas.width}x${canvas.height}:#${s.renderRevision}`;
    const cached = originalCacheRef.current.get(key);
    if (cached) {
      setOriginalPreview(cached);
      return;
    }
    try {
      // 中性参数 + 关闭曲线；persistParams=false，不影响工程状态和渲染循环
      const req = { ...defaultParams(), zoom: 1, panX: 0, panY: 0, applyCurve: 0 };
      const buf = await renderFrame(req, canvas.width, canvas.height, photoPath, false, null);
      if (!holdingOriginalRef.current) return;
      const url = URL.createObjectURL(new Blob([buf], { type: "image/jpeg" }));
      originalCacheRef.current.set(key, url);
      setOriginalPreview(url);
    } catch (reason) {
      if (holdingOriginalRef.current) console.warn("original preview failed", reason);
    }
  };

  const hideOriginal = () => {
    holdingOriginalRef.current = false;
    setHoldingOriginal(false);
    setOriginalPreview(null);
  };

  // ---- 白平衡吸管/自动：从画布采样 RGB，求解 kelvin+tint 并写回参数 ----
  const applyWbFromSample = (rgb: [number, number, number]) => {
    const s = useStore.getState();
    const src = s.source;
    if (!src) return;
    const raw = isRawSource(src);
    const p = s.params;
    const asShotKelvin = src.asShotWb?.kelvin ?? 6500;
    const asShotTint = src.asShotWb?.tint ?? 0;
    const curK = raw
      ? p.kelvin === 0
        ? asShotKelvin
        : p.kelvin
      : rasterTempToKelvin(p.temperature);
    const currentTint = raw && p.kelvin === 0 ? asShotTint + p.tint : p.tint;
    const { k, t } = solveWb(rgb, curK, currentTint / 100, raw ? 6500 : 5250);
    const tintClamped = Math.round(Math.min(100, Math.max(-100, t * 100)));
    if (raw) {
      s.setParam("kelvin", Math.round(Math.min(12000, Math.max(2000, k))));
      s.setParam("tint", tintClamped);
    } else {
      s.setParam("temperature", Math.min(100, Math.max(-100, kelvinToRasterTemp(k))));
      s.setParam("tint", tintClamped);
    }
  };

  // 自动白平衡：整帧均值（灰世界假设）
  const autoWbTick = useStore((s) => s.autoWbTick);
  useEffect(() => {
    if (autoWbTick === 0) return;
    const canvas = canvasRef.current;
    if (!canvas || !useStore.getState().source) return;
    const off = document.createElement("canvas");
    off.width = 32;
    off.height = Math.max(1, Math.round((32 * canvas.height) / canvas.width));
    const ctx = off.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(canvas, 0, 0, off.width, off.height);
    const data = ctx.getImageData(0, 0, off.width, off.height).data;
    let r = 0;
    let g = 0;
    let b = 0;
    const n = data.length / 4;
    for (let i = 0; i < data.length; i += 4) {
      r += data[i];
      g += data[i + 1];
      b += data[i + 2];
    }
    applyWbFromSample([r / n, g / n, b / n]);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoWbTick]);
  const draftStrokeRef = useRef<InpaintStroke | null>(null);
  const activeStrokePointerRef = useRef<number | null>(null);
  const cancelActiveStrokeRef = useRef<(() => void) | null>(null);
  draftStrokeRef.current = draftStroke;

  const srcAspect = source ? source.width / source.height : 16 / 9;

  // ---- infinite canvas: element grows with zoom, pan via CSS transform ----
  const [mainSize, setMainSize] = useState({ w: 0, h: 0 });
  const [panPx, setPanPx] = useState({ x: 0, y: 0 });
  const geomRef = useRef({ dispW: 0, dispH: 0, mainW: 0, mainH: 0 });
  const panRef = useRef(panPx);
  panRef.current = panPx;

  useEffect(() => {
    const el = mainRef.current;
    if (!el || view !== "editor") return;
    const ro = new ResizeObserver(() => setMainSize({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    return () => ro.disconnect();
  }, [view]);

  /** fit size at zoom=1 (contain with 16px padding) */
  const fit = useMemo(() => {
    const aw = Math.max(0, mainSize.w - 32);
    const ah = Math.max(0, mainSize.h - 32);
    let w = ah * srcAspect;
    let h = ah;
    if (w > aw) {
      w = aw;
      h = aw / srcAspect;
    }
    return { w, h };
  }, [mainSize, srcAspect]);

  const dispW = Math.max(8, fit.w * zoom);
  const dispH = Math.max(8, fit.h * zoom);
  geomRef.current = { dispW, dispH, mainW: mainSize.w, mainH: mainSize.h };
  /** backing resolution follows zoom — but only after zoom settles (250ms).
   *  During wheeling the canvas is CSS-upscaled (slightly soft), then a crisp
   *  re-render happens once at the final size. Quantized to 256px steps. */
  const targetBackingW = Math.min(
    4096,
    Math.max(256, Math.round((dispW * Math.min(window.devicePixelRatio || 1, 2)) / 256) * 256),
  );
  const [backingW, setBackingW] = useState(targetBackingW);
  useEffect(() => {
    if (targetBackingW === backingW) return;
    const id = setTimeout(() => setBackingW(targetBackingW), 250);
    return () => clearTimeout(id);
  }, [targetBackingW, backingW]);
  const backingH = Math.max(16, Math.round(backingW / srcAspect));

  // canvas 分辨率改为命令式管理：React 写 width/height 属性会清空位图造成闪白。
  // backing 变化时先把旧帧缩放画回，渲染循环随后会输出清晰帧。
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (canvas.width === backingW && canvas.height === backingH) return;
    const tmp = document.createElement("canvas");
    tmp.width = canvas.width;
    tmp.height = canvas.height;
    if (tmp.width > 1 && tmp.height > 1) tmp.getContext("2d")?.drawImage(canvas, 0, 0);
    canvas.width = backingW;
    canvas.height = backingH;
    if (tmp.width > 1 && tmp.height > 1) {
      canvas.getContext("2d")?.drawImage(tmp, 0, 0, backingW, backingH);
    }
  }, [backingW, backingH, view]);

  const clampPan = (x: number, y: number) => {
    const g = geomRef.current;
    const mx = (g.dispW + g.mainW) / 2;
    const my = (g.dispH + g.mainH) / 2;
    return { x: Math.min(mx, Math.max(-mx, x)), y: Math.min(my, Math.max(-my, y)) };
  };

  // reset pan and unfinished repair stroke on photo switch
  useEffect(() => {
    cancelActiveStrokeRef.current?.();
    setPanPx({ x: 0, y: 0 });
    setDraftStroke(null);
    draftStrokeRef.current = null;
    hideOriginal();
    for (const url of originalCacheRef.current.values()) URL.revokeObjectURL(url);
    originalCacheRef.current.clear();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [currentIndex]);

  useEffect(() => {
    if (!inpaintEnabled || view !== "editor") cancelActiveStrokeRef.current?.();
  }, [inpaintEnabled, view]);

  useEffect(() => {
    const onEscape = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      if (useStore.getState().wbPicker) {
        event.preventDefault();
        useStore.getState().setWbPicker(false);
        return;
      }
      if (useStore.getState().cePicker) {
        event.preventDefault();
        useStore.getState().setCePicker(false);
        return;
      }
      if (!useStore.getState().inpaintEnabled) return;
      event.preventDefault();
      if (cancelActiveStrokeRef.current) {
        cancelActiveStrokeRef.current();
        return;
      }
      const store = useStore.getState();
      store.clearInpaintStrokes();
      store.setInpaintEnabled(false);
    };
    window.addEventListener("keydown", onEscape);
    return () => {
      window.removeEventListener("keydown", onEscape);
      cancelActiveStrokeRef.current?.();
    };
  }, []);

  // re-render after backing resolution changes
  useEffect(() => {
    renderOnce();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backingW, backingH]);

  // Ctrl + wheel: zoom anchored at cursor position
  useEffect(() => {
    const el = mainRef.current;
    if (!el || view !== "editor") return;
    const onWheel = (e: WheelEvent) => {
      if (!e.ctrlKey) return;
      e.preventDefault();
      const st = useStore.getState();
      const z = st.params.zoom;
      const z2 = Math.min(64, Math.max(0.05, z * (e.deltaY < 0 ? 1.15 : 1 / 1.15)));
      const rect = el.getBoundingClientRect();
      const g = geomRef.current;
      const pan = panRef.current;
      // cursor position relative to canvas center (canvas center = main center + pan)
      const vx = e.clientX - rect.left - g.mainW / 2 - pan.x;
      const vy = e.clientY - rect.top - g.mainH / 2 - pan.y;
      const k = 1 - z2 / z;
      let next = { x: pan.x + vx * k, y: pan.y + vy * k };
      if (z2 <= 1) next = { x: 0, y: 0 };
      setPanPx(clampPan(next.x, next.y));
      st.setParam("zoom", z2);
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [view]);

  // 原图预览缓存随渲染版本失效（修复笔画等引擎级变化后重新取帧）
  useEffect(() => {
    for (const url of originalCacheRef.current.values()) URL.revokeObjectURL(url);
    originalCacheRef.current.clear();
  }, [renderRevision]);

  const sourcePointAt = (clientX: number, clientY: number) => {
    const canvas = canvasRef.current;
    const currentSource = useStore.getState().source;
    if (!canvas || !currentSource) return null;
    const rect = canvas.getBoundingClientRect();
    const nx = (clientX - rect.left) / rect.width;
    const ny = (clientY - rect.top) / rect.height;
    if (nx < 0 || nx > 1 || ny < 0 || ny > 1) return null;
    return { x: nx * currentSource.width, y: ny * currentSource.height };
  };

  // Repair tool and canvas panning are mutually exclusive.
  const onCanvasPointerDown = (e: ReactPointerEvent) => {
    if (e.button !== 0) return;
    const canvas = canvasRef.current!;
    const store = useStore.getState();
    // 白平衡吸管：采样 6×6 区域均值求解 WB
    if (store.wbPicker) {
      const pt = sourcePointAt(e.clientX, e.clientY);
      const src = store.source;
      if (pt && src) {
        const cx = Math.min(
          canvas.width - 1,
          Math.max(0, Math.round((pt.x / src.width) * canvas.width)),
        );
        const cy = Math.min(
          canvas.height - 1,
          Math.max(0, Math.round((pt.y / src.height) * canvas.height)),
        );
        const ctx = canvas.getContext("2d");
        if (ctx) {
          const half = 3;
          const sx = Math.max(0, cx - half);
          const sy = Math.max(0, cy - half);
          const w = Math.min(canvas.width - sx, half * 2);
          const h = Math.min(canvas.height - sy, half * 2);
          const data = ctx.getImageData(sx, sy, w, h).data;
          let r = 0;
          let g = 0;
          let b = 0;
          const n = data.length / 4;
          for (let i = 0; i < data.length; i += 4) {
            r += data[i];
            g += data[i + 1];
            b += data[i + 2];
          }
          applyWbFromSample([r / n, g / n, b / n]);
        }
      }
      store.setWbPicker(false);
      return;
    }
    // 色彩编辑器吸管：采样 6×6 均值 → HSL 选区中心
    if (store.cePicker) {
      const pt = sourcePointAt(e.clientX, e.clientY);
      const src = store.source;
      if (pt && src) {
        const cx = Math.min(
          canvas.width - 1,
          Math.max(0, Math.round((pt.x / src.width) * canvas.width)),
        );
        const cy = Math.min(
          canvas.height - 1,
          Math.max(0, Math.round((pt.y / src.height) * canvas.height)),
        );
        const ctx = canvas.getContext("2d");
        if (ctx) {
          const half = 3;
          const sx = Math.max(0, cx - half);
          const sy = Math.max(0, cy - half);
          const data = ctx.getImageData(
            sx,
            sy,
            Math.min(canvas.width - sx, half * 2),
            Math.min(canvas.height - sy, half * 2),
          ).data;
          let r = 0;
          let g = 0;
          let b = 0;
          const n = data.length / 4;
          for (let i = 0; i < data.length; i += 4) {
            r += data[i];
            g += data[i + 1];
            b += data[i + 2];
          }
          const [h, s2, l] = rgbToHsl255(r / n, g / n, b / n);
          store.pickColorEditor(h, s2, l);
        }
      }
      store.setCePicker(false);
      return;
    }
    if (store.inpaintEnabled) {
      if (store.inpaintBusy || activeStrokePointerRef.current !== null) return;
      const committedPoints = store.inpaintStrokes.reduce(
        (total, stroke) => total + stroke.points.length,
        0,
      );
      if (committedPoints >= 4096) {
        store.setInpaintError("单次生成最多记录 4096 个笔刷点");
        return;
      }
      const point = sourcePointAt(e.clientX, e.clientY);
      if (!point) return;
      e.preventDefault();
      const pointerId = e.pointerId;
      activeStrokePointerRef.current = pointerId;
      canvas.setPointerCapture(pointerId);
      const stroke: InpaintStroke = {
        mode: store.inpaintMode,
        radius: store.inpaintRadius,
        points: [point],
      };
      draftStrokeRef.current = stroke;
      setDraftStroke(stroke);

      const cleanup = () => {
        window.removeEventListener("pointermove", move);
        window.removeEventListener("pointerup", finish);
        window.removeEventListener("pointercancel", cancelEvent);
        canvas.removeEventListener("lostpointercapture", lostCapture);
        if (canvas.hasPointerCapture(pointerId)) canvas.releasePointerCapture(pointerId);
        if (activeStrokePointerRef.current === pointerId) activeStrokePointerRef.current = null;
        if (cancelActiveStrokeRef.current === cancel) cancelActiveStrokeRef.current = null;
      };
      const cancel = () => {
        draftStrokeRef.current = null;
        setDraftStroke(null);
        cleanup();
      };
      const move = (event: PointerEvent) => {
        if (event.pointerId !== pointerId) return;
        const nextPoint = sourcePointAt(event.clientX, event.clientY);
        const current = draftStrokeRef.current;
        if (!nextPoint || !current || committedPoints + current.points.length >= 4096) return;
        const previous = current.points[current.points.length - 1];
        if ((nextPoint.x - previous.x) ** 2 + (nextPoint.y - previous.y) ** 2 < 0.25) return;
        const next = { ...current, points: [...current.points, nextPoint] };
        draftStrokeRef.current = next;
        setDraftStroke(next);
      };
      const finish = (event: PointerEvent) => {
        if (event.pointerId !== pointerId) return;
        const current = draftStrokeRef.current;
        if (current && current.points.length > 0) useStore.getState().addInpaintStroke(current);
        draftStrokeRef.current = null;
        setDraftStroke(null);
        cleanup();
      };
      const cancelEvent = (event: PointerEvent) => {
        if (event.pointerId === pointerId) cancel();
      };
      const lostCapture = (event: PointerEvent) => {
        if (event.pointerId === pointerId) cancel();
      };
      cancelActiveStrokeRef.current = cancel;
      window.addEventListener("pointermove", move);
      window.addEventListener("pointerup", finish);
      window.addEventListener("pointercancel", cancelEvent);
      canvas.addEventListener("lostpointercapture", lostCapture);
      return;
    }

    canvas.setPointerCapture(e.pointerId);
    let lx = e.clientX;
    let ly = e.clientY;
    const move = (ev: PointerEvent) => {
      const p = panRef.current;
      setPanPx(clampPan(p.x + ev.clientX - lx, p.y + ev.clientY - ly));
      lx = ev.clientX;
      ly = ev.clientY;
    };
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  };

  // undo/redo shortcuts
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!(e.ctrlKey || e.metaKey)) return;
      const k = e.key.toLowerCase();
      if (k === "z" && !e.shiftKey) {
        e.preventDefault();
        useStore.getState().undo();
      } else if ((k === "z" && e.shiftKey) || k === "y") {
        e.preventDefault();
        useStore.getState().redo();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  if (view === "home") {
    return (
      <div className="grid h-full grid-rows-[44px_1fr]">
        <header className="flex items-center gap-3 border-b border-[var(--hairline)] bg-[var(--panel)] px-4">
          <span className="text-sm font-semibold">PixelMaster</span>
        </header>
        <Home onOpen={openProjectPath} onCreate={createProject} />
      </div>
    );
  }

  const onDividerDown = (e: ReactPointerEvent) => {
    const el = e.target as Element;
    el.setPointerCapture(e.pointerId);
    const move = (ev: PointerEvent) => setPanelWidth(window.innerWidth - ev.clientX);
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  };

  return (
    <div className="grid h-full grid-rows-[44px_minmax(0,1fr)_auto]">
      <header className="flex items-center gap-3 border-b border-[var(--hairline)] bg-[var(--panel)] px-4">
        <span className="text-sm font-semibold">PixelMaster</span>
        <button onClick={backToHome} title="返回工程列表" className={BTN}>←</button>
        {projectName && <span className="text-xs text-[var(--text-2)]">{projectName}</span>}
        <button onClick={openFiles} className="whitespace-nowrap rounded bg-[var(--accent)] px-2.5 py-1 text-[11px] font-semibold text-white">
          {loading ? "处理中…" : "导入照片"}
        </button>
        <button onClick={exportJpeg} className={BTN} disabled={!source}>导出</button>
        {source && (
          <span className="font-mono text-[11px] text-[var(--text-2)]">
            {source.format} · {source.width}×{source.height} · mip×{source.mipLevels} · {Math.round(zoom * 100)}%
          </span>
        )}
        <div className="flex-1" />
        <button onClick={togglePanel} title={panelOpen ? "收起面板" : "展开面板"} className={BTN}>
          {panelOpen ? "⇥" : "⇤"}
        </button>
        <span className="font-mono text-xs text-[var(--text-2)]">
          {frameMs > 0 && (
            <>
              {frameMs.toFixed(1)} ms/帧 ·{" "}
              <b className={fps >= 50 ? "text-green-400" : "text-amber-400"}>{fps.toFixed(0)} fps</b>
            </>
          )}
        </span>
      </header>

      <div className="flex min-h-0">
        <main
          ref={mainRef}
          className="relative min-h-0 min-w-0 flex-1 overflow-hidden bg-[radial-gradient(ellipse_at_50%_40%,#ffffff_0%,#e7e9ee_70%)]"
        >
          {source ? (
            <canvas
              ref={canvasRef}
              onPointerDown={onCanvasPointerDown}
              onDoubleClick={() => {
                if (inpaintEnabled) return;
                setPanPx({ x: 0, y: 0 });
                useStore.getState().setParam("zoom", 1);
              }}
              style={{
                left: "50%",
                top: "50%",
                width: dispW,
                height: dispH,
                transform: `translate(calc(-50% + ${panPx.x}px), calc(-50% + ${panPx.y}px))`,
                touchAction: inpaintEnabled ? "none" : "auto",
              }}
              className={`absolute rounded shadow-2xl ${
                inpaintEnabled || wbPickerArmed || cePickerArmed ? "cursor-crosshair" : "cursor-grab active:cursor-grabbing"
              }`}
            />
          ) : null}
          {source && originalPreview ? (
            <img
              src={originalPreview}
              alt=""
              draggable={false}
              className="pointer-events-none absolute max-w-none rounded shadow-2xl"
              style={{
                left: "50%",
                top: "50%",
                width: dispW,
                height: dispH,
                maxWidth: "none",
                transform: `translate(calc(-50% + ${panPx.x}px), calc(-50% + ${panPx.y}px))`,
              }}
            />
          ) : null}
          {source && inpaintEnabled ? (
            <InpaintOverlay
              dispW={dispW}
              dispH={dispH}
              panPx={panPx}
              strokes={draftStroke ? [...inpaintStrokes, draftStroke] : inpaintStrokes}
            />
          ) : null}
          {source && ai && rightTab === "beauty" && !inpaintEnabled ? (
            <FaceOverlay dispW={dispW} dispH={dispH} panPx={panPx} />
          ) : null}
          {source ? (
            <button
              onPointerDown={(e) => {
                if (e.button !== 0) return;
                e.preventDefault();
                e.currentTarget.setPointerCapture(e.pointerId);
                void showOriginal();
              }}
              onPointerUp={hideOriginal}
              onPointerCancel={hideOriginal}
              onContextMenu={(e) => e.preventDefault()}
              title="按住查看未调整的原图，松开恢复"
              className={`absolute bottom-3 right-3 select-none rounded border px-2.5 py-1 text-[11px] shadow-lg backdrop-blur transition ${
                originalPreview
                  ? "border-[var(--accent)] bg-[var(--accent)] font-semibold text-white"
                  : holdingOriginal
                    ? "border-[var(--accent)] bg-black/60 text-[var(--accent)]"
                    : "border-[var(--hairline)] bg-black/50 text-[var(--text-2)] hover:text-[var(--text)]"
              }`}
            >
              {originalPreview ? "原图（松开恢复）" : holdingOriginal ? "原图加载中…" : "按住看原图"}
            </button>
          ) : null}
          {currentIndex >= 0 && rendererUiState !== "ready" ? (
            <RendererUnavailableOverlay
              retrying={rendererUiState === "retrying"}
              error={rendererError}
              onRetry={() => void retryCurrentRenderer()}
            />
          ) : null}
          {source ? null : (
            <div className="absolute inset-0 grid place-items-center">
              {currentIndex >= 0 ? (
                <div className="text-center text-[var(--text-2)]">
                  <div className="mb-2 text-4xl">⚠</div>
                  <div className="text-sm">
                    {currentPhotoBroken ? "该照片无法打开" : "照片加载流程失败"}
                  </div>
                  <div className="mt-1 text-[11px]">
                    {currentPhotoBroken
                      ? "文件已损坏或被移动 · 参数与历史仍保留在工程中"
                      : photoSelectionError || "请重新选择当前照片"}
                  </div>
                </div>
              ) : (
                <div className="text-center text-[var(--text-2)]">
                  <div className="mb-2 text-4xl">◐</div>
                  <div className="text-sm">导入 RAW 或照片开始</div>
                  <div className="mt-1 text-[11px]">LibRaw 解码 · Halide 渲染 · 像素不走 JSON IPC</div>
                </div>
              )}
            </div>
          )}
        </main>

        {panelOpen && (
          <>
            <div
              onPointerDown={onDividerDown}
              className="w-1 shrink-0 cursor-col-resize bg-[var(--hairline)] hover:bg-[var(--accent)]"
            />
            <aside
              style={{ width: panelWidth }}
              className="flex shrink-0 border-l border-[var(--hairline)] bg-[var(--panel)]"
            >
            <div className="flex min-w-0 flex-1 flex-col gap-2 overflow-y-auto p-3">
          {source && (
            <div className="rounded border border-[var(--hairline)] bg-[var(--bg)] p-2.5 text-[11px]">
              <div className="grid grid-cols-2 gap-x-3 gap-y-0.5 font-mono text-[var(--text-2)]">
                <span>{source.exif.camera.replaceAll('"', "")}</span>
                <span>{source.exif.focal}</span>
                <span>{source.exif.lens.replaceAll('"', "")}</span>
                <span>
                  {source.exif.aperture} · {source.exif.shutter} · ISO {source.exif.iso}
                </span>
              </div>
            </div>
          )}

          {rightTab === "develop" ? (
            <>
          <Section title="直方图" open>
            <Histogram />
          </Section>

          <Section title="白平衡" open onReset={() => resetParams(["kelvin", "temperature", "tint"])}>
            <WbPanel />
          </Section>

          {PANELS.slice(0, 1).map((p, i) => (
            <Section key={p.id} title={p.title} open={i === 0} onReset={() => resetParams(p.sliders.map((sl) => sl.key))}>
              {p.sliders.map((sl) => (
                <Slider key={sl.key} k={sl.key} label={sl.label} min={sl.min} max={sl.max} step={sl.step} />
              ))}
            </Section>
          ))}

          <Section title="色阶" open onReset={() => resetParams(["levelsInBlack", "levelsInWhite", "levelsGamma", "levelsOutBlack", "levelsOutWhite", "levelsRgb"])}>
            <LevelsEditor />
          </Section>

          <Section title="曲线" open onReset={resetCurves}>
            <CurveEditor />
          </Section>

          <Section title="HSL 混色" onReset={() => resetParams(["hsl"])}>
            <HslPanel />
          </Section>

          <Section title="色彩编辑器" onReset={() => resetParams(["ceSelections", "ceShowMask"])}>
            <ColorEditor />
          </Section>

          <Section title="颜色分级" onReset={() => resetParams(["cgShH", "cgShS", "cgShL", "cgMidH", "cgMidS", "cgMidL", "cgHiH", "cgHiS", "cgHiL", "cgBlend", "cgBalance"])}>
            <ColorGrading />
          </Section>

          {PANELS.slice(1).map((p) => (
            <Section key={p.id} title={p.title} onReset={() => resetParams(p.sliders.map((sl) => sl.key))}>
              {p.sliders.map((sl) => (
                <Slider key={sl.key} k={sl.key} label={sl.label} min={sl.min} max={sl.max} step={sl.step} />
              ))}
            </Section>
          ))}

          <Section title="校准" onReset={() => resetParams(["calibRH", "calibRS", "calibGH", "calibGS", "calibBH", "calibBS"])}>
            <CalibrationPanel />
          </Section>
            </>
          ) : rightTab === "local" ? (
            <Section
              title="局部影调"
              open
              onReset={() =>
                resetParams([
                  "ltMask", "ltExposure", "ltContrast", "ltBrightness",
                  "ltHighlights", "ltShadows", "ltWhites", "ltBlacks",
                  "ltTexture", "ltClarity", "ltDehaze", "ltVibrance", "ltSaturation",
                ])
              }
            >
              <LocalTonePanel />
            </Section>
          ) : (
            <>
              <Section title="人物">
                <AiPanel />
              </Section>
              <BeautyPanel />
            </>
          )}
            </div>
            {/* 竖排页签（右侧） */}
            <div className="flex w-10 shrink-0 flex-col gap-1 border-l border-[var(--hairline)] py-2">
              {(
                [
                  ["develop", "全局影调"],
                  ["local", "局部影调"],
                  ["beauty", "人像美化"],
                ] as const
              ).map(([t, label]) => (
                <button
                  key={t}
                  onClick={() => setRightTab(t)}
                  className={`mx-1 rounded py-3 text-[11px] tracking-widest transition ${
                    rightTab === t
                      ? "bg-[var(--bg)] font-semibold text-[var(--accent)]"
                      : "text-[var(--text-2)] hover:text-[var(--text)]"
                  }`}
                  style={{ writingMode: "vertical-rl" }}
                >
                  {label}
                </button>
              ))}
            </div>
            </aside>
          </>
        )}
      </div>

      <Filmstrip onSelect={select} onRemove={removePhotoAt} />
    </div>
  );
}

function RendererUnavailableOverlay({
  retrying,
  error,
  onRetry,
}: {
  retrying: boolean;
  error: string;
  onRetry: () => void;
}) {
  return (
    <div className="absolute inset-0 z-30 grid place-items-center bg-white/70">
      <div
        className="w-[min(360px,calc(100%-32px))] border border-[var(--hairline)] bg-[var(--panel)] px-5 py-4 text-center shadow-xl"
        role="alert"
        aria-live="assertive"
        aria-atomic="true"
      >
        <div
          className="mx-auto mb-3 grid size-9 place-items-center rounded-full border border-red-200 bg-red-50 text-lg font-semibold text-red-700"
          aria-hidden="true"
        >
          !
        </div>
        <h2 className="text-sm font-semibold text-[var(--text)]">渲染器不可用</h2>
        <p className="mt-1 text-xs leading-5 text-[var(--text-2)]">
          {retrying ? "正在重新启动渲染器并恢复当前照片…" : "当前照片与全部调整已保留。"}
        </p>
        {!retrying && error ? (
          <p className="mt-1 text-xs leading-5 text-red-700">
            {error}
          </p>
        ) : null}
        <button
          type="button"
          onClick={onRetry}
          disabled={retrying}
          autoFocus
          className="mt-4 h-10 min-w-32 rounded border border-[var(--accent)] bg-[var(--accent)] px-4 text-xs font-semibold text-white transition hover:brightness-95 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] disabled:cursor-wait disabled:opacity-65"
        >
          {retrying ? "正在重试…" : "重试渲染器"}
        </button>
      </div>
    </div>
  );
}

/** Source-coordinate repair stroke overlay. */
function InpaintOverlay({
  dispW,
  dispH,
  panPx,
  strokes,
}: {
  dispW: number;
  dispH: number;
  panPx: { x: number; y: number };
  strokes: InpaintStroke[];
}) {
  const source = useStore((state) => state.source);
  if (!source) return null;
  const scaleX = dispW / source.width;
  const scaleY = dispH / source.height;
  const radiusScale = (scaleX + scaleY) * 0.5;
  return (
    <svg
      viewBox={`0 0 ${dispW} ${dispH}`}
      className="pointer-events-none absolute overflow-visible"
      style={{
        left: "50%",
        top: "50%",
        width: dispW,
        height: dispH,
        transform: `translate(calc(-50% + ${panPx.x}px), calc(-50% + ${panPx.y}px))`,
      }}
    >
      {strokes.map((stroke, index) => {
        const points = stroke.points.map((point) => `${point.x * scaleX},${point.y * scaleY}`).join(" ");
        const color = stroke.mode === "add" ? "rgba(255,62,62,0.48)" : "rgba(255,180,180,0.34)";
        const width = Math.max(2, stroke.radius * 2 * radiusScale);
        if (stroke.points.length === 1) {
          return (
            <circle
              key={index}
              cx={stroke.points[0].x * scaleX}
              cy={stroke.points[0].y * scaleY}
              r={width / 2}
              fill={color}
              stroke="rgba(255,80,80,0.8)"
              strokeWidth={1}
            />
          );
        }
        return (
          <polyline
            key={index}
            points={points}
            fill="none"
            stroke={color}
            strokeWidth={width}
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeDasharray={stroke.mode === "erase" ? `${width} ${width * 0.45}` : undefined}
          />
        );
      })}
    </svg>
  );
}

/** 人脸框 overlay：与 canvas 同变换，框可点击选中单人 */
function FaceOverlay({
  dispW,
  dispH,
  panPx,
}: {
  dispW: number;
  dispH: number;
  panPx: { x: number; y: number };
}) {
  const ai = useStore((s) => s.ai);
  const source = useStore((s) => s.source);
  const activeFace = useStore((s) => s.activeFace);
  const setActiveFace = useStore((s) => s.setActiveFace);
  if (!ai || !source || ai.faces.length === 0) return null;
  const sx = dispW / source.width;
  const sy = dispH / source.height;
  return (
    <div
      className="pointer-events-none absolute"
      style={{
        left: "50%",
        top: "50%",
        width: dispW,
        height: dispH,
        transform: `translate(calc(-50% + ${panPx.x}px), calc(-50% + ${panPx.y}px))`,
      }}
    >
      {ai.faces.map((f, i) => (
        <button
          key={f.instanceId ?? i}
          onClick={() => setActiveFace(i)}
          title={`人脸${i + 1}`}
          className={`pointer-events-auto absolute rounded-sm border transition ${
            activeFace === i
              ? "border-2 border-[var(--accent)]"
              : "border-white/40 hover:border-white/80"
          }`}
          style={{
            left: f.bbox[0] * sx,
            top: f.bbox[1] * sy,
            width: (f.bbox[2] - f.bbox[0]) * sx,
            height: (f.bbox[3] - f.bbox[1]) * sy,
          }}
        />
      ))}
    </div>
  );
}
