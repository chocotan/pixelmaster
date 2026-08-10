import { useRef } from "react";
import type React from "react";
import { useStore } from "../store";
import { hslToCss } from "../utils/color";

const SIZE = 160;
const C = SIZE / 2;
const RING_R = 70;
const RING_W = 10;

const polar = (deg: number, r: number): [number, number] => [
  C + r * Math.cos(((deg - 90) * Math.PI) / 180),
  C + r * Math.sin(((deg - 90) * Math.PI) / 180),
];

/** 圆心扇形（a0..a1 度，半径 r） */
function pie(a0: number, a1: number, r: number): string {
  const [x0, y0] = polar(a0, r);
  const [x1, y1] = polar(a1, r);
  const large = a1 - a0 > 180 ? 1 : 0;
  return `M${C},${C} L${x0},${y0} A${r},${r} 0 ${large} 1 ${x1},${y1} Z`;
}

function annular(a0: number, a1: number, rOut: number, rIn: number): string {
  const [x0, y0] = polar(a0, rOut);
  const [x1, y1] = polar(a1, rOut);
  const [x2, y2] = polar(a1, rIn);
  const [x3, y3] = polar(a0, rIn);
  const large = a1 - a0 > 180 ? 1 : 0;
  return `M${x0},${y0} A${rOut},${rOut} 0 ${large} 1 ${x1},${y1} L${x2},${y2} A${rIn},${rIn} 0 ${large} 0 ${x3},${y3} Z`;
}

const FIELDS = [
  { idx: 4, label: "色相范围", min: 2, max: 90, step: 1 },
  { idx: 5, label: "色彩平滑", min: 0, max: 100, step: 1 },
  { idx: 6, label: "亮度范围", min: 0, max: 50, step: 1 },
  { idx: 7, label: "亮度平滑", min: 0, max: 100, step: 1 },
  { idx: 8, label: "色相偏移", min: -100, max: 100, step: 1 },
  { idx: 9, label: "饱和度偏移", min: -100, max: 100, step: 1 },
  { idx: 10, label: "明亮度偏移", min: -100, max: 100, step: 1 },
  { idx: 11, label: "色彩均匀度", min: 0, max: 100, step: 1 },
] as const;

/** 色彩编辑器：多选区（最多 4 个色板）+ 色轮扇形 + 亮度条。 */
export function ColorEditor() {
  const params = useStore((s) => s.params);
  const setParam = useStore((s) => s.setParam);
  const cePicker = useStore((s) => s.cePicker);
  const setCePicker = useStore((s) => s.setCePicker);
  const setCeSelection = useStore((s) => s.setCeSelection);
  const deleteCeSelection = useStore((s) => s.deleteCeSelection);
  const ceSelected = useStore((s) => s.ceSelected);
  const setCeSelected = useStore((s) => s.setCeSelected);
  const wheelRef = useRef<SVGSVGElement>(null);
  const stripRef = useRef<HTMLDivElement>(null);
  const dragging = useRef<"wheel" | "strip" | null>(null);

  const sels = params.ceSelections;
  const sel = sels[ceSelected];
  const active = sel[0] > 0.5;
  const [_, hue, sat, light, hueW, hueS, lightW] = sel;
  const fadeDeg = (hueS / 100) * 60;

  const ringSegs: string[] = [];
  for (let i = 0; i < 72; i++) {
    ringSegs.push(annular(i * 5 + 0.3, (i + 1) * 5 - 0.3, RING_R, RING_R - RING_W));
  }

  const setFromWheel = (e: React.PointerEvent) => {
    if (!active) return;
    const rect = wheelRef.current!.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * SIZE - C;
    const y = ((e.clientY - rect.top) / rect.height) * SIZE - C;
    let deg = (Math.atan2(y, x) * 180) / Math.PI + 90;
    deg = ((deg % 360) + 360) % 360;
    setCeSelection(ceSelected, 1, Math.round(deg));
    setCeSelection(
      ceSelected,
      2,
      Math.round(Math.min(100, Math.max(0, (Math.hypot(x, y) / (RING_R - RING_W)) * 100))),
    );
  };
  const setFromStrip = (e: React.PointerEvent) => {
    if (!active) return;
    const rect = stripRef.current!.getBoundingClientRect();
    const t = 1 - Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height));
    setCeSelection(ceSelected, 3, Math.round(t * 100));
  };
  // 亮度条三个拖点：中心白点 / 上边缘 / 下边缘（参考图语义）
  const stripMode = useRef<"center" | "top" | "bottom">("center");
  const stripValue = (e: React.PointerEvent) => {
    const rect = stripRef.current!.getBoundingClientRect();
    return {
      v: (1 - Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height))) * 100,
      px: 100 / rect.height, // 1px 对应的亮度单位
    };
  };
  const onStripDown = (e: React.PointerEvent) => {
    if (!active || e.button !== 0) return;
    const { v, px } = stripValue(e);
    const topEdge = Math.min(100, light + lightW);
    const botEdge = Math.max(0, light - lightW);
    const dC = Math.abs(v - light);
    const dT = Math.abs(v - topEdge);
    const dB = Math.abs(v - botEdge);
    // 7px 内命中边缘标记则拖范围，否则拖中心
    stripMode.current =
      dT < 7 * px && dT <= dC && dT <= dB
        ? "top"
        : dB < 7 * px && dB <= dC
          ? "bottom"
          : "center";
    dragging.current = "strip";
    (e.target as Element).setPointerCapture(e.pointerId);
    applyStrip(e);
  };
  const applyStrip = (e: React.PointerEvent) => {
    if (!active) return;
    const { v } = stripValue(e);
    if (stripMode.current === "center") {
      setCeSelection(ceSelected, 3, Math.round(v));
    } else if (stripMode.current === "top") {
      setCeSelection(ceSelected, 6, Math.round(Math.min(50, Math.max(0, v - light))));
    } else {
      setCeSelection(ceSelected, 6, Math.round(Math.min(50, Math.max(0, light - v))));
    }
  };

  const dragStart = (which: "wheel" | "strip") => (e: React.PointerEvent) => {
    if (e.button !== 0) return;
    dragging.current = which;
    (e.target as Element).setPointerCapture(e.pointerId);
    (which === "wheel" ? setFromWheel : setFromStrip)(e);
  };
  const onMove = (e: React.PointerEvent) => {
    if (dragging.current === "wheel") setFromWheel(e);
    else if (dragging.current === "strip") applyStrip(e);
  };
  const dragEnd = () => {
    dragging.current = null;
  };

  const [dotX, dotY] = polar(hue, (sat / 100) * (RING_R - RING_W - 6));
  // 亮度条标记位置（%）：中心和范围边缘
  const stripMark = (v: number) => `${100 - v}%`;
  // 选区覆盖层：标记内全选，标记外按「亮度平滑」渐隐（与 shader smoothstep 一致）
  const smoothOuter = (sel[7] / 100) * 25; // 平滑 → 亮度单位（shader: ce_ls*0.25）
  const lo1 = Math.max(0, light - lightW);
  const hi1 = Math.min(100, light + lightW);
  const lo0 = Math.max(0, lo1 - smoothOuter);
  const hi2 = Math.min(100, hi1 + smoothOuter);
  const coverGradient = `linear-gradient(to top, rgba(255,255,255,0) ${lo0}%, rgba(255,255,255,.42) ${lo1}%, rgba(255,255,255,.42) ${hi1}%, rgba(255,255,255,0) ${hi2}%)`;

  return (
    <div className="flex flex-col gap-2">
      {/* 吸管 + 色板列表 + 蒙版开关 */}
      <div className="flex items-center gap-1.5">
        <button
          title="从画面拾取颜色（新增选区）"
          onClick={() => setCePicker(!cePicker)}
          className={`grid h-6 w-6 shrink-0 place-items-center rounded border transition ${
            cePicker
              ? "border-[var(--accent)] text-[var(--accent)]"
              : "border-[var(--hairline)] text-[var(--text-2)] hover:text-[var(--text)]"
          }`}
        >
          <svg viewBox="0 0 24 24" className="h-3.5 w-3.5" fill="currentColor">
            <path d="M20.71 5.63a2 2 0 0 0 0-2.83 2 2 0 0 0-2.83 0l-3.1 3.1-1.77-1.77-1.41 1.41 1.06 1.06-8.49 8.49V17a2 2 0 0 0 2 2h1.9l8.49-8.49 1.06 1.06 1.41-1.41-1.77-1.77zM7.07 18.07 5.93 16.93l7.07-7.07 1.14 1.14z" />
          </svg>
        </button>
        {sels.map((row, i) =>
          row[0] > 0.5 ? (
            <span key={i} className="group relative">
              <button
                onClick={() => setCeSelected(i)}
                className={`h-6 w-9 rounded border-2 transition ${
                  ceSelected === i ? "border-[var(--accent)]" : "border-[var(--hairline)]"
                }`}
                style={{ background: hslToCss(row[1], row[2], row[3]) }}
                title={`选区 ${i + 1} · H:${row[1]} S:${row[2]} L:${row[3]}`}
              />
              <button
                onClick={() => deleteCeSelection(i)}
                title="删除选区"
                className="absolute -right-1.5 -top-1.5 hidden h-4 w-4 place-items-center rounded-full bg-red-500/90 text-[9px] text-white group-hover:grid"
              >
                ×
              </button>
            </span>
          ) : null,
        )}
        <div className="flex-1" />
        <label className="flex cursor-pointer items-center gap-1 text-[10px] text-[var(--text-2)]" title="显示所选色彩范围">
          <input
            type="checkbox"
            className="h-3 w-3"
            checked={params.ceShowMask > 0.5}
            onChange={(e) => setParam("ceShowMask", e.target.checked ? 1 : 0)}
          />
          范围
        </label>
      </div>
      {cePicker && (
        <div className="px-0.5 text-[10px] text-[var(--accent)]">吸管已激活：点击画面取色（Esc 取消）</div>
      )}

      {/* 色轮 + 亮度条 */}
      <div className="flex items-center justify-center gap-3">
        <svg
          ref={wheelRef}
          viewBox={`0 0 ${SIZE} ${SIZE}`}
          className="touch-none select-none"
          style={{ width: SIZE, height: SIZE, cursor: active ? "crosshair" : "default" }}
          onPointerDown={dragStart("wheel")}
          onPointerMove={onMove}
          onPointerUp={dragEnd}
          onPointerCancel={dragEnd}
        >
          {ringSegs.map((d, i) => (
            <path key={i} d={d} fill={`hsl(${i * 5} 85% 55%)`} />
          ))}
          {active && (
            <>
              <defs>
                {/* 从圆心发出的径向辉光（参考图：中心亮、向外渐隐） */}
                <radialGradient id="ceGlow" gradientUnits="userSpaceOnUse" cx={C} cy={C} r={RING_R - RING_W - 4}>
                  <stop offset="0%" stopColor={hslToCss(hue, sat, light)} stopOpacity={0.55} />
                  <stop offset="60%" stopColor={hslToCss(hue, sat, light)} stopOpacity={0.25} />
                  <stop offset="100%" stopColor={hslToCss(hue, sat, light)} stopOpacity={0.05} />
                </radialGradient>
              </defs>
              {/* 平滑衰减扇形（两侧，弱光） */}
              <path
                d={pie(hue - hueW - fadeDeg, hue - hueW, RING_R - RING_W - 4)}
                fill={hslToCss(hue, sat, light)}
                opacity={0.15}
              />
              <path
                d={pie(hue + hueW, hue + hueW + fadeDeg, RING_R - RING_W - 4)}
                fill={hslToCss(hue, sat, light)}
                opacity={0.15}
              />
              {/* 核心选区扇形（径向辉光） */}
              <path d={pie(hue - hueW, hue + hueW, RING_R - RING_W - 4)} fill="url(#ceGlow)" />
              {/* 范围边缘凸刺（环外侧） */}
              {[hue - hueW, hue + hueW].map((deg) => {
                const [x0, y0] = polar(deg, RING_R + 1);
                const [x1, y1] = polar(deg, RING_R + 6);
                return (
                  <line key={deg} x1={x0} y1={y0} x2={x1} y2={y1} stroke="#2f3540" strokeWidth={2.5} />
                );
              })}
              <circle cx={dotX} cy={dotY} r={4} fill="#fff" stroke="#2f3540" strokeWidth={1.5} />
            </>
          )}
        </svg>
        {/* 亮度条：中心白点 + 范围边缘双标记 */}
        <div
          ref={stripRef}
          className="relative touch-none rounded border border-[var(--hairline)]"
          style={{
            width: 14,
            height: SIZE - 12,
            cursor: active ? "ns-resize" : "default",
            background: `linear-gradient(to top, #000, ${hslToCss(hue, Math.max(sat, 20), 50)} 50%, #fff)`,
          }}
          onPointerDown={onStripDown}
          onPointerMove={onMove}
          onPointerUp={dragEnd}
          onPointerCancel={dragEnd}
        >
          {active && (
            <>
              {/* 选区覆盖层：白亮 = 选中强度，两侧按平滑度渐隐 */}
              <div
                className="absolute inset-0 rounded"
                style={{ background: coverGradient }}
              />
              <div
                className="absolute left-[-2px] right-[-2px] h-[3px] bg-[#2f3540]"
                style={{ top: stripMark(Math.min(100, light + lightW)) }}
              />
              <div
                className="absolute left-[-2px] right-[-2px] h-[3px] bg-[#2f3540]"
                style={{ top: stripMark(Math.max(0, light - lightW)) }}
              />
              <div
                className="absolute left-1/2 h-2.5 w-2.5 rounded-full border border-[#2f3540] bg-white"
                style={{ top: stripMark(light), transform: "translate(-50%, -50%)" }}
              />
            </>
          )}
        </div>
      </div>

      {/* 选区颜色渐变条 + 读数（拾取值 / 偏移后估值） */}
      {active ? (
        <>
          <div
            className="h-2.5 w-full rounded"
            style={{
              background: `linear-gradient(to right, ${hslToCss(hue, sat, 12)}, ${hslToCss(hue, sat, 50)}, ${hslToCss(hue, sat, 80)})`,
            }}
          />
          <div className="flex justify-between px-0.5 font-mono text-[10px] text-[var(--text-2)]">
            <span>
              H:{Math.round(hue)} S:{Math.round(sat)} L:{Math.round(light)}
            </span>
            <span>
              H:{Math.round(((hue + sel[8] * 0.35) % 360 + 360) % 360)} S:
              {Math.round(Math.min(100, Math.max(0, sat * (1 + sel[9] / 100))))} L:
              {Math.round(Math.min(100, Math.max(0, light + sel[10] * 0.15)))}
            </span>
          </div>
        </>
      ) : null}

      {/* 当前参数 */}
      {active ? (
        <>
          {FIELDS.map((f) => (
            <label key={f.idx} className="grid grid-cols-[64px_1fr_44px] items-center gap-2 py-0.5">
              <span className="text-xs text-[var(--text-2)]">{f.label}</span>
              <input
                type="range"
                min={f.min}
                max={f.max}
                step={f.step}
                value={sel[f.idx]}
                onChange={(e) => setCeSelection(ceSelected, f.idx, parseFloat(e.target.value))}
                onDoubleClick={() => setCeSelection(ceSelected, f.idx, f.idx < 8 ? [30, 50, 25, 50][f.idx - 4] : 0)}
              />
              <span className="text-right font-mono text-[11px]">
                {f.min < 0 && sel[f.idx] > 0 ? "+" : ""}
                {Math.round(sel[f.idx])}
              </span>
            </label>
          ))}
        </>
      ) : (
        <div className="py-2 text-center text-[11px] text-[var(--text-3)]">
          用吸管从画面拾取颜色，最多 4 个选区
        </div>
      )}
    </div>
  );
}
