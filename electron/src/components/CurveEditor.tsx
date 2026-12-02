import React, { useMemo, useRef, useState } from 'react';
import type { CurveBank, CurvePoint } from '../types/editor';

interface CurveEditorProps {
  curves: CurveBank;
  histR?: number[];
  histG?: number[];
  histB?: number[];
  histLuma?: number[];
  onChange: (next: CurveBank, commit: boolean) => void;
}

const CHANNELS = [
  { id: 0, label: 'RGB', color: '#F0F0F4', histFill: 'rgba(255,255,255,0.16)' },
  { id: 1, label: 'R', color: '#EF4D56', histFill: 'rgba(239,77,86,0.28)' },
  { id: 2, label: 'G', color: '#4EC978', histFill: 'rgba(78,201,120,0.28)' },
  { id: 3, label: 'B', color: '#4B8BF4', histFill: 'rgba(75,139,244,0.28)' },
] as const;

const SIZE = 256;

/** Monotone cubic Hermite (Fritsch-Carlson), matching pm_engine::natural_cubic_eval. */
export function evalMonotoneCubic(points: CurvePoint[], x: number): number {
  if (points.length === 0) return x;
  if (points.length === 1) return points[0][1];
  const n = points.length;
  const cx = Math.min(points[n - 1][0], Math.max(points[0][0], x));
  const d: number[] = new Array(n - 1);
  for (let k = 0; k < n - 1; k += 1) {
    const h = Math.max(points[k + 1][0] - points[k][0], 1e-6);
    d[k] = (points[k + 1][1] - points[k][1]) / h;
  }
  const m: number[] = new Array(n).fill(0);
  m[0] = d[0];
  m[n - 1] = d[n - 2];
  for (let k = 1; k < n - 1; k += 1) {
    m[k] = d[k - 1] * d[k] <= 0 ? 0 : (d[k - 1] + d[k]) * 0.5;
  }
  for (let k = 0; k < n - 1; k += 1) {
    if (Math.abs(d[k]) > 1e-12) {
      const a = m[k] / d[k];
      const b = m[k + 1] / d[k];
      const s = a * a + b * b;
      if (s > 9) {
        const scale = 3 / Math.sqrt(s);
        m[k] = scale * a * d[k];
        m[k + 1] = scale * b * d[k];
      }
    }
  }
  let i = 0;
  while (i + 1 < n && !(points[i][0] <= cx && cx <= points[i + 1][0])) {
    i += 1;
  }
  const [x0, y0] = points[i];
  const [x1, y1] = points[Math.min(i + 1, n - 1)];
  const h = Math.max(x1 - x0, 1e-6);
  const t = Math.min(1, Math.max(0, (cx - x0) / h));
  const t2 = t * t;
  const t3 = t2 * t;
  const y =
    (2 * t3 - 3 * t2 + 1) * y0 +
    (t3 - 2 * t2 + t) * h * m[i] +
    (-2 * t3 + 3 * t2) * y1 +
    (t3 - t2) * h * m[i + 1];
  return Math.min(1, Math.max(0, y));
}

export function buildSmoothCurvePath(pts: CurvePoint[]): string {
  const sorted = [...pts].sort((a, b) => a[0] - b[0]);
  const samples = 128;
  const parts: string[] = [];
  for (let i = 0; i <= samples; i += 1) {
    const x = i / samples;
    const y = evalMonotoneCubic(sorted, x);
    parts.push(`${i === 0 ? 'M' : 'L'} ${(x * SIZE).toFixed(2)} ${((1 - y) * SIZE).toFixed(2)}`);
  }
  return parts.join(' ');
}

export function removeInteriorCurvePoint(pts: CurvePoint[], idx: number): CurvePoint[] {
  if (idx <= 0 || idx >= pts.length - 1) return pts;
  return pts.filter((_, i) => i !== idx);
}

export const CurveEditor: React.FC<CurveEditorProps> = ({
  curves,
  histR,
  histG,
  histB,
  histLuma,
  onChange,
}) => {
  const [channel, setChannel] = useState<number>(0);
  const [dragIdx, setDragIdx] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const pts = curves[channel] ?? [
    [0, 0],
    [1, 1],
  ];

  const activeHist =
    channel === 1 ? histR : channel === 2 ? histG : channel === 3 ? histB : histLuma;

  const histPath = useMemo(() => {
    if (!activeHist || activeHist.length === 0) return null;
    const len = activeHist.length;
    const smoothed = new Array<number>(len);
    for (let i = 0; i < len; i += 1) {
      let sum = 0;
      let count = 0;
      for (let k = Math.max(0, i - 2); k <= Math.min(len - 1, i + 2); k += 1) {
        sum += activeHist[k] ?? 0;
        count += 1;
      }
      smoothed[i] = sum / Math.max(1, count);
    }
    const innerPeak = Math.max(1, ...smoothed.slice(Math.min(2, len - 1), Math.max(3, len - 2)));
    const peak = Math.max(1, innerPeak);
    const stepX = SIZE / Math.max(len - 1, 1);
    const parts: string[] = [`M 0 ${SIZE}`];
    for (let i = 0; i < len; i += 1) {
      const x = i * stepX;
      const height = Math.sqrt(Math.min(1, smoothed[i] / peak));
      const y = SIZE - height * (SIZE * 0.85);
      parts.push(`L ${x.toFixed(1)} ${y.toFixed(1)}`);
    }
    parts.push(`L ${SIZE} ${SIZE} Z`);
    return parts.join(' ');
  }, [activeHist]);

  const toLocal = (clientX: number, clientY: number): CurvePoint => {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect) return [0.5, 0.5];
    const x = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
    const y = Math.min(1, Math.max(0, 1 - (clientY - rect.top) / rect.height));
    return [x, y];
  };

  const updateChannel = (nextPts: CurvePoint[], commit: boolean) => {
    const nextBank = curves.map((c, idx) => (idx === channel ? nextPts : c)) as CurveBank;
    onChange(nextBank, commit);
  };

  const findHitIndex = (nx: number, ny: number): number =>
    pts.findIndex(([px, py]) => Math.hypot(px - nx, py - ny) < 0.06);

  const deleteAtIndex = (hitIdx: number) => {
    if (hitIdx > 0 && hitIdx < pts.length - 1) {
      setDragIdx(null);
      updateChannel(removeInteriorCurvePoint(pts, hitIdx), true);
    }
  };

  const handleMouseDown = (e: React.MouseEvent<SVGSVGElement>) => {
    const [nx, ny] = toLocal(e.clientX, e.clientY);
    const hitIdx = findHitIndex(nx, ny);
    if (e.button === 2) {
      deleteAtIndex(hitIdx);
      return;
    }
    if (hitIdx >= 0) {
      if (e.detail >= 2 && hitIdx > 0 && hitIdx < pts.length - 1) {
        return;
      }
      setDragIdx(hitIdx);
      return;
    }
    const inserted = [...pts, [nx, ny] as CurvePoint].sort((a, b) => a[0] - b[0]);
    const idx = inserted.findIndex(([px, py]) => px === nx && py === ny);
    setDragIdx(idx);
    updateChannel(inserted, false);
  };

  const handleDoubleClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const [nx, ny] = toLocal(e.clientX, e.clientY);
    deleteAtIndex(findHitIndex(nx, ny));
  };

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (dragIdx === null) return;
    const [nx, ny] = toLocal(e.clientX, e.clientY);
    const nextPts = pts.map((pt, idx) => {
      if (idx !== dragIdx) return pt;
      const minX = idx === 0 ? 0 : idx === pts.length - 1 ? 1 : pts[idx - 1][0] + 0.01;
      const maxX = idx === 0 ? 0 : idx === pts.length - 1 ? 1 : pts[idx + 1][0] - 0.01;
      return [Math.min(maxX, Math.max(minX, nx)), ny] as CurvePoint;
    });
    updateChannel(nextPts, false);
  };

  const handleMouseUp = () => {
    if (dragIdx !== null) {
      setDragIdx(null);
      updateChannel(pts, true);
    }
  };

  const pathD = buildSmoothCurvePath(pts);

  return (
    <div className="select-none space-y-2">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-1 bg-[#121214] p-0.5 rounded border border-[#26262C]">
          {CHANNELS.map((c) => (
            <button
              key={c.id}
              type="button"
              onClick={() => setChannel(c.id)}
              className={`px-2 py-0.5 text-[10px] rounded font-medium transition ${
                channel === c.id
                  ? 'bg-[#282830] text-white'
                  : 'text-[#7E7E8A] hover:text-[#D2D2DA]'
              }`}
              style={{ color: channel === c.id ? c.color : undefined }}
            >
              {c.label}
            </button>
          ))}
        </div>
        <button
          type="button"
          onClick={() => updateChannel([[0, 0], [1, 1]], true)}
          className="text-[10px] text-[#7E7E8A] hover:text-[#EE2B5B]"
        >
          重置当前通道
        </button>
      </div>

      <svg
        ref={svgRef}
        viewBox="0 0 256 256"
        className="w-full aspect-square bg-[#121214] rounded border border-[#2A2A30] cursor-crosshair block"
        onMouseDown={handleMouseDown}
        onDoubleClick={handleDoubleClick}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
        onContextMenu={(e) => e.preventDefault()}
      >
        <defs>
          <linearGradient id="pmCurveBg" x1="0" y1="1" x2="1" y2="0">
            <stop offset="0%" stopColor="#141416" />
            <stop offset="100%" stopColor="#26262B" />
          </linearGradient>
        </defs>
        <rect x="0" y="0" width="256" height="256" fill="url(#pmCurveBg)" />
        {histPath && <path d={histPath} fill={CHANNELS[channel].histFill} />}
        <line x1="64" y1="0" x2="64" y2="256" stroke="rgba(255,255,255,0.08)" />
        <line x1="128" y1="0" x2="128" y2="256" stroke="rgba(255,255,255,0.08)" />
        <line x1="192" y1="0" x2="192" y2="256" stroke="rgba(255,255,255,0.08)" />
        <line x1="0" y1="64" x2="256" y2="64" stroke="rgba(255,255,255,0.08)" />
        <line x1="0" y1="128" x2="256" y2="128" stroke="rgba(255,255,255,0.08)" />
        <line x1="0" y1="192" x2="256" y2="192" stroke="rgba(255,255,255,0.08)" />
        <line x1="0" y1="256" x2="256" y2="0" stroke="rgba(255,255,255,0.16)" strokeDasharray="3 3" />
        <path d={pathD} fill="none" stroke={CHANNELS[channel].color} strokeWidth="1.75" />
        {pts.map(([px, py], i) => (
          <circle
            key={i}
            cx={px * SIZE}
            cy={(1 - py) * SIZE}
            r="4"
            fill="#1A1A1C"
            stroke="#FFFFFF"
            strokeWidth="1.5"
            onDoubleClick={(e) => {
              e.stopPropagation();
              deleteAtIndex(i);
            }}
          />
        ))}
      </svg>
    </div>
  );
};
