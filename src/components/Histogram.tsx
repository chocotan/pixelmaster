import { useStore } from "../store";
import type { HistogramData } from "../store";

const BINS = 48;

/** Downsample a rendered frame (bitmap/canvas) and bin RGB channels (48 bins, normalized). */
export function computeHistogram(src: ImageBitmap): HistogramData {
  const W = 128;
  const off = document.createElement("canvas");
  off.width = W;
  off.height = Math.max(1, Math.round((W * src.height) / src.width));
  const ctx = off.getContext("2d")!;
  ctx.drawImage(src, 0, 0, off.width, off.height);
  const data = ctx.getImageData(0, 0, off.width, off.height).data;
  const r = new Array(BINS).fill(0);
  const g = new Array(BINS).fill(0);
  const b = new Array(BINS).fill(0);
  for (let i = 0; i < data.length; i += 4) {
    r[Math.min(BINS - 1, (data[i] * BINS) / 256 | 0)]++;
    g[Math.min(BINS - 1, (data[i + 1] * BINS) / 256 | 0)]++;
    b[Math.min(BINS - 1, (data[i + 2] * BINS) / 256 | 0)]++;
  }
  const norm = (arr: number[]) => {
    const m = Math.max(...arr, 1);
    return arr.map((v) => v / m);
  };
  return { r: norm(r), g: norm(g), b: norm(b) };
}

export function Histogram({ height = 64 }: { height?: number }) {
  const h = useStore((s) => s.histogram);
  if (!h) return <div className="grid h-16 place-items-center text-[10px] text-[var(--text-3)]">—</div>;
  const path = (arr: number[]) =>
    `M0,${height} ` +
    arr.map((v, i) => `L${((i + 0.5) * 256) / arr.length},${height - v * (height - 4)}`).join(" ") +
    ` L256,${height} Z`;
  // 加色混合（Lightroom 语义）：R+G=黄、G+B=青、B+R=品红、RGB=白
  return (
    <svg viewBox={`0 0 256 ${height}`} className="w-full rounded bg-[#121419]" style={{ height }}>
      <path d={path(h.r)} fill="rgba(255,0,0,.6)" style={{ mixBlendMode: "screen" }} />
      <path d={path(h.g)} fill="rgba(0,255,0,.6)" style={{ mixBlendMode: "screen" }} />
      <path d={path(h.b)} fill="rgba(0,0,255,.6)" style={{ mixBlendMode: "screen" }} />
    </svg>
  );
}
