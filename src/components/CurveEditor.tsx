import { useRef } from "react";
import { useStore } from "../store";
import type { CurvePoints } from "../types";

const W = 264;
const H = 264; // 曲线编辑区为正方形（输入=横轴，输出=纵轴，等比才不扭曲手感）

const CHANNELS = [
  { name: "RGB", color: "#2f3540" },
  { name: "R", color: "#d43a3a" },
  { name: "G", color: "#2ea44f" },
  { name: "B", color: "#3b6fd4" },
];

/** Tone-curve editor: master + per-channel (R/G/B) curves.
 *  Click to add, drag to move, double-click to remove (endpoints pinned). */
export function CurveEditor() {
  const channel = useStore((s) => s.activeCurveChannel);
  const setChannel = useStore((s) => s.setActiveCurveChannel);
  const curves = useStore((s) => s.curves);
  const setCurvePts = useStore((s) => s.setCurvePoints);
  const pts = curves[channel];
  const setPts = (p: CurvePoints) => setCurvePts(channel, p);
  const hist = useStore((s) => s.curveUnderlay);
  const svgRef = useRef<SVGSVGElement>(null);
  const dragIdx = useRef(-1);

  const toXY = (e: React.PointerEvent | React.MouseEvent): [number, number] => {
    const rect = svgRef.current!.getBoundingClientRect();
    const x = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const y = Math.min(1, Math.max(0, 1 - (e.clientY - rect.top) / rect.height));
    return [x, y];
  };

  const onPointerDown = (e: React.PointerEvent) => {
    const [x, y] = toXY(e);
    const hit = pts.findIndex(([px, py]) => Math.hypot(px - x, py - y) < 0.05);
    if (hit >= 0) {
      dragIdx.current = hit;
    } else {
      const next = [...pts, [x, y] as [number, number]].sort((a, b) => a[0] - b[0]);
      dragIdx.current = next.findIndex((p) => p[0] === x && p[1] === y);
      setPts(next);
    }
    (e.target as Element).setPointerCapture(e.pointerId);
  };

  const onPointerMove = (e: React.PointerEvent) => {
    if (dragIdx.current < 0) return;
    const [x, y] = toXY(e);
    const next = pts.map((p, i) => (i === dragIdx.current ? ([x, y] as [number, number]) : p));
    next.sort((a, b) => a[0] - b[0]);
    dragIdx.current = next.findIndex((p) => p[0] === x && p[1] === y);
    setPts(next);
  };

  const onDoubleClick = (e: React.MouseEvent) => {
    const [x, y] = toXY(e);
    const hit = pts.findIndex(([px, py]) => Math.hypot(px - x, py - y) < 0.06);
    if (hit > 0 && hit < pts.length - 1) setPts(pts.filter((_, i) => i !== hit));
  };

  // 底纹随通道切换：master 用绿通道（亮度近似），R/G/B 各用本通道数据 + 通道色
  const histArr = hist ? (channel === 0 ? hist.g : [hist.r, hist.g, hist.b][channel - 1]) : null;
  const histFill =
    channel === 0
      ? "rgba(100,106,120,.18)"
      : ["", "rgba(212,58,58,.22)", "rgba(46,164,79,.22)", "rgba(59,111,212,.22)"][channel];
  const histPath = histArr
    ? `M0,${H} ` +
      histArr.map((v, i) => `L${((i + 0.5) * W) / histArr.length},${H - v * (H - 12)}`).join(" ") +
      ` L${W},${H} Z`
    : "";

  return (
    <div>
      <div className="mb-1 flex gap-1">
        {CHANNELS.map((c, i) => (
          <button
            key={c.name}
            onClick={() => setChannel(i)}
            className={`rounded px-1.5 py-0.5 text-[10px] font-semibold transition ${
              i === channel ? "text-white" : "text-[var(--text-2)] hover:text-[var(--text)]"
            }`}
            style={i === channel ? { background: c.color } : undefined}
          >
            {c.name}
          </button>
        ))}
      </div>
      <svg
        ref={svgRef}
        viewBox={`0 0 ${W} ${H}`}
        className="w-full touch-none rounded bg-[#f4f5f7]"
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={() => (dragIdx.current = -1)}
        onDoubleClick={onDoubleClick}
      >
        {histArr && <path d={histPath} fill={histFill} />}
        <g stroke="#d6d9e0" strokeWidth="1">
          {[0.25, 0.5, 0.75].map((t) => (
            <g key={t}>
              <line x1={t * W} y1={0} x2={t * W} y2={H} />
              <line x1={0} y1={t * H} x2={W} y2={t * H} />
            </g>
          ))}
        </g>
        <line x1={0} y1={H} x2={W} y2={0} stroke="#b9bec8" strokeDasharray="4 4" />
        {/* 非活动通道曲线淡显作参考 */}
        {curves.map((c, i) =>
          i !== channel && JSON.stringify(c) !== JSON.stringify([[0, 0], [1, 1]]) ? (
            <path
              key={i}
              d={catmullPath(c)}
              fill="none"
              stroke={CHANNELS[i].color}
              strokeOpacity={0.25}
              strokeWidth="1"
            />
          ) : null,
        )}
        <path d={catmullPath(pts)} fill="none" stroke={CHANNELS[channel].color} strokeWidth="1.5" />
        {pts.map(([x, y], i) => (
          <circle
            key={i}
            cx={x * W}
            cy={(1 - y) * H}
            r={5}
            fill={CHANNELS[channel].color}
            stroke="#ffffff"
            strokeWidth="1.5"
            style={{ cursor: "grab" }}
          />
        ))}
      </svg>
      <div className="mt-1 flex items-center justify-end">
        <button
          className="rounded border border-[var(--hairline)] px-1.5 py-0.5 text-[10px] text-[var(--text-3)] hover:text-[var(--text)]"
          onClick={() =>
            setPts([
              [0, 0],
              [1, 1],
            ])
          }
        >
          重置
        </button>
      </div>
    </div>
  );
}

/** Natural cubic spline display path — must match pm_engine::natural_cubic_eval. */
function catmullPath(pts: CurvePoints): string {
  if (pts.length < 2) return "";
  const sorted = [...pts].sort((a, b) => a[0] - b[0]);
  const n = sorted.length;
  const y2 = new Array<number>(n).fill(0);
  const u = new Array<number>(n).fill(0);
  for (let i = 1; i < n - 1; i++) {
    const sig = (sorted[i][0] - sorted[i - 1][0]) / Math.max(sorted[i + 1][0] - sorted[i - 1][0], 1e-6);
    const p = sig * y2[i - 1] + 2;
    y2[i] = (sig - 1) / p;
    const dd =
      (sorted[i + 1][1] - sorted[i][1]) / Math.max(sorted[i + 1][0] - sorted[i][0], 1e-6) -
      (sorted[i][1] - sorted[i - 1][1]) / Math.max(sorted[i][0] - sorted[i - 1][0], 1e-6);
    u[i] = ((6 * dd) / Math.max(sorted[i + 1][0] - sorted[i - 1][0], 1e-6) - sig * u[i - 1]) / p;
  }
  for (let k = n - 2; k >= 0; k--) y2[k] = y2[k] * y2[k + 1] + u[k];
  const evalAt = (x: number): number => {
    if (x <= sorted[0][0]) return sorted[0][1];
    if (x >= sorted[n - 1][0]) return sorted[n - 1][1];
    const i = sorted.findIndex((p, j) => j < n - 1 && x >= p[0] && x <= sorted[j + 1][0]);
    const h = Math.max(sorted[i + 1][0] - sorted[i][0], 1e-6);
    const a = (sorted[i + 1][0] - x) / h;
    const b = (x - sorted[i][0]) / h;
    return Math.min(
      1,
      Math.max(
        0,
        a * sorted[i][1] +
          b * sorted[i + 1][1] +
          (((a * a * a - a) * y2[i] + (b * b * b - b) * y2[i + 1]) * h * h) / 6,
      ),
    );
  };
  const parts: string[] = [];
  for (let i = 0; i <= 64; i++) {
    const x = i / 64;
    parts.push(`${i === 0 ? "M" : "L"}${(x * W).toFixed(1)},${((1 - evalAt(x)) * H).toFixed(1)}`);
  }
  return parts.join(" ");
}
