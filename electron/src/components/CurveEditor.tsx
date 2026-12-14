import React, { useId, useMemo, useRef, useState } from 'react';
import type { CurveBank, CurvePoint } from '../types/editor';
import { beginInteraction } from '../state/interactionTrace';

export type CurveEditorTab = 'param' | number;

export interface ParametricCurveOptions {
  regions: [number, number, number, number];
  splits: [number, number, number];
  onChangeRegions: (next: [number, number, number, number], commit: boolean) => void;
  activeRegion?: number | null;
  onActiveRegionChange?: (region: number | null) => void;
  onReset?: () => void;
}

interface CurveEditorProps {
  curves: CurveBank;
  histR?: number[];
  histG?: number[];
  histB?: number[];
  histLuma?: number[];
  onChange: (next: CurveBank, commit: boolean) => void;
  parametric?: ParametricCurveOptions;
  tab?: CurveEditorTab;
  onTabChange?: (tab: CurveEditorTab) => void;
}

const CHANNELS = [
  {
    id: 0,
    label: 'RGB',
    color: 'var(--pm-curve-rgb)',
    histFill: 'var(--pm-curve-hist)',
    tintTopLeft: 'rgba(0,0,0,0)',
    tintBottomRight: 'rgba(0,0,0,0)',
  },
  {
    id: 1,
    label: 'R',
    color: '#E5424A',
    histFill: 'var(--pm-curve-hist-ch)',
    tintTopLeft: 'rgba(220,66,62,0.28)',
    tintBottomRight: 'rgba(32,168,148,0.28)',
  },
  {
    id: 2,
    label: 'G',
    color: '#25B853',
    histFill: 'var(--pm-curve-hist-ch)',
    tintTopLeft: 'rgba(82,178,72,0.26)',
    tintBottomRight: 'rgba(176,66,166,0.26)',
  },
  {
    id: 3,
    label: 'B',
    color: '#3478E8',
    histFill: 'var(--pm-curve-hist-ch)',
    tintTopLeft: 'rgba(64,128,232,0.28)',
    tintBottomRight: 'rgba(196,166,44,0.26)',
  },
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

function quadSlope(t: number): number {
  return 0.5 * t * t + 1.5 * t + 1.0;
}

function darkSlopes(v: number): [number, number] {
  const vc = Math.min(100, Math.max(-100, v));
  const a =
    vc >= 0
      ? quadSlope(vc / 100)
      : vc >= -50
        ? quadSlope((vc * 1.8) / 100)
        : quadSlope(((vc + 50) * 0.2 - 90) / 100);
  const b = vc < -50 ? quadSlope((2 * vc + 100) / 100) : 1.0;
  return [a, b];
}

function lightSlopes(v: number): [number, number] {
  const vc = Math.min(100, Math.max(-100, v));
  const a =
    vc <= 0
      ? quadSlope(-vc / 100)
      : vc <= 50
        ? quadSlope((-vc * 1.8) / 100)
        : quadSlope(((50 - vc) * 0.2 - 90) / 100);
  const b = vc > 50 ? quadSlope((100 - 2 * vc) / 100) : 1.0;
  return [a, b];
}

function srgbToLinear(v: number): number {
  return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}

function linearToSrgb(v: number): number {
  if (v <= 0) return 0;
  if (v >= 1) return 1;
  return v <= 0.0031308 ? v * 12.92 : Math.min(1, Math.max(0, 1.055 * Math.pow(v, 1 / 2.4) - 0.055));
}

function hermite01(t: number, m0: number, m1: number): number {
  return t * (t * t + (1 - t) * (m0 + (3 - m0 - m1) * t));
}

/** Native linear-light Schlick-biased dual-Hermite parametric curve, matching composition::parametric_curve. */
export function evalParametricCurve(
  regions: readonly [number, number, number, number],
  splits: readonly [number, number, number],
  xSrgb: number,
): number {
  if (xSrgb <= 0) return 0;
  if (xSrgb >= 1) return 1;
  const [shadows, darks, lights, highlights] = regions;
  if (shadows === 0 && darks === 0 && lights === 0 && highlights === 0) return xSrgb;
  const s0 = Math.max(srgbToLinear(Math.min(0.96, Math.max(0.01, (splits[0] ?? 25) / 100))), 1e-4);
  const s1 = Math.min(
    1 - 2e-4,
    Math.max(s0 + 1e-4, srgbToLinear(Math.min(0.98, Math.max(0.02, (splits[1] ?? 50) / 100)))),
  );
  const s2 = Math.min(
    1 - 1e-4,
    Math.max(s1 + 1e-4, srgbToLinear(Math.min(0.99, Math.max(0.03, (splits[2] ?? 75) / 100)))),
  );
  const r0 = Math.min(1 - 1e-4, Math.max(1e-4, s0 / s1));
  const k0 = (1 - r0) / r0;
  const k1 = (1 - s1) / s1;
  const r2 = Math.min(1 - 1e-4, Math.max(1e-4, (s2 - s1) / (1 - s1)));
  const k2 = (1 - r2) / r2;
  const [ms0, ms1] = darkSlopes(shadows);
  const [md0, md1] = darkSlopes(darks);
  const [ml0, ml1] = lightSlopes(lights);
  const [mh0, mh1] = lightSlopes(highlights);

  const x = srgbToLinear(xSrgb);
  let y: number;
  if (x < s1) {
    const u = Math.min(1, Math.max(0, x / s1));
    const ub = (k0 * u) / Math.max(k0 * u + (1 - u), 1e-6);
    const y2 = hermite01(hermite01(ub, ms0, 1), ms1, 1);
    y = (y2 / Math.max(k0 * (1 - y2) + y2, 1e-6)) * s1;
  } else {
    const u = Math.min(1, Math.max(0, (x - s1) / (1 - s1)));
    const ub = (k2 * u) / Math.max(k2 * u + (1 - u), 1e-6);
    const y2 = hermite01(hermite01(ub, 1, mh0), 1, mh1);
    y = s1 + (y2 / Math.max(k2 * (1 - y2) + y2, 1e-6)) * (1 - s1);
  }
  const yc = Math.min(1, Math.max(0, y));
  const yb = (k1 * yc) / Math.max(k1 * yc + (1 - yc), 1e-6);
  const z = hermite01(hermite01(yb, md0, ml0), md1, ml1);
  const zu = Math.min(1, Math.max(0, z / Math.max(k1 * (1 - z) + z, 1e-6)));
  return linearToSrgb(zu);
}

export function buildParametricCurvePath(
  regions: readonly [number, number, number, number],
  splits: readonly [number, number, number],
): string {
  const samples = 128;
  const parts: string[] = [];
  let prev = 0;
  for (let i = 0; i <= samples; i += 1) {
    const x = i / samples;
    const y = Math.max(prev, evalParametricCurve(regions, splits, x));
    prev = y;
    parts.push(`${i === 0 ? 'M' : 'L'} ${(x * SIZE).toFixed(2)} ${((1 - y) * SIZE).toFixed(2)}`);
  }
  return parts.join(' ');
}

function buildParametricEnvelopePath(
  regions: readonly [number, number, number, number],
  splits: readonly [number, number, number],
  regionIdx: number,
): string {
  const samples = 96;
  const lowR: [number, number, number, number] = [...regions] as [number, number, number, number];
  const highR: [number, number, number, number] = [...regions] as [number, number, number, number];
  lowR[regionIdx] = -100;
  highR[regionIdx] = 100;
  const upperPts: string[] = [];
  const lowerPts: string[] = [];
  let prevLo = 0;
  let prevHi = 0;
  for (let i = 0; i <= samples; i += 1) {
    const x = i / samples;
    const yHi = Math.max(prevHi, evalParametricCurve(highR, splits, x));
    const yLo = Math.max(prevLo, evalParametricCurve(lowR, splits, x));
    prevHi = yHi;
    prevLo = yLo;
    upperPts.push(`${i === 0 ? 'M' : 'L'} ${(x * SIZE).toFixed(2)} ${((1 - yHi) * SIZE).toFixed(2)}`);
    lowerPts.unshift(`L ${(x * SIZE).toFixed(2)} ${((1 - yLo) * SIZE).toFixed(2)}`);
  }
  return `${upperPts.join(' ')} ${lowerPts.join(' ')} Z`;
}

export function moveCurvePoint(pts: CurvePoint[], idx: number, [x, y]: CurvePoint): CurvePoint[] {
  if (!pts[idx] || !Number.isFinite(x) || !Number.isFinite(y)) return pts;
  const left = idx === 0 ? 0 : pts[idx - 1][0];
  const right = idx === pts.length - 1 ? 1 : pts[idx + 1][0];
  // Imported curves can have neighbours closer than the usual drag spacing.
  const gap = Math.min(0.01, (right - left) / 3);
  const minX = idx === 0 ? 0 : left + gap;
  const maxX = idx === pts.length - 1 ? 1 : right - gap;
  const nextPoint: CurvePoint = [Math.min(maxX, Math.max(minX, x)), Math.min(1, Math.max(0, y))];
  return pts.map((pt, i) => (i === idx ? nextPoint : pt));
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
  parametric,
  tab,
  onTabChange,
}) => {
  const gradId = useId();
  const [internalTab, setInternalTab] = useState<CurveEditorTab>(0);
  const activeTab: CurveEditorTab = tab !== undefined ? tab : internalTab;
  const isParam = activeTab === 'param' && Boolean(parametric);
  const channel = typeof activeTab === 'number' ? activeTab : 0;
  const [dragIdx, setDragIdx] = useState<number | null>(null);
  const [paramDrag, setParamDrag] = useState<{
    region: number;
    startY: number;
    startVal: number;
  } | null>(null);
  const [hoverRegion, setHoverRegion] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const selectTab = (next: CurveEditorTab) => {
    setDragIdx(null);
    setParamDrag(null);
    setInternalTab(next);
    onTabChange?.(next);
  };

  const activeChannel = CHANNELS[channel] ?? CHANNELS[0];
  const pts = curves[channel] ?? [
    [0, 0],
    [1, 1],
  ];

  const activeHist = isParam
    ? histLuma
    : channel === 1
      ? histR
      : channel === 2
        ? histG
        : channel === 3
          ? histB
          : histLuma;

  const histPaths = useMemo(() => {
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
    const lineParts: string[] = [];
    for (let i = 0; i < len; i += 1) {
      const x = i * stepX;
      const height = Math.sqrt(Math.min(1, smoothed[i] / peak));
      const y = SIZE - height * (SIZE * 0.85);
      lineParts.push(`${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`);
    }
    const stroke = lineParts.join(' ');
    const fill = `M 0 ${SIZE} ${lineParts.map((cmd, i) => (i === 0 ? cmd.replace('M', 'L') : cmd)).join(' ')} L ${SIZE} ${SIZE} Z`;
    return { fill, stroke };
  }, [activeHist]);

  const toLocal = (clientX: number, clientY: number): CurvePoint => {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect) return [0.5, 0.5];
    const x = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
    const y = Math.min(1, Math.max(0, 1 - (clientY - rect.top) / rect.height));
    return [x, y];
  };

  const updateChannel = (nextPts: CurvePoint[], commit: boolean) => {
    beginInteraction(commit ? 'pointer_up' : 'drag_input', '曲线', `curves.${channel}`);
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

  const resolveZone = (nx: number): number => {
    if (!parametric) return 0;
    const s0 = (parametric.splits[0] ?? 25) / 100;
    const s1 = (parametric.splits[1] ?? 50) / 100;
    const s2 = (parametric.splits[2] ?? 75) / 100;
    if (nx < s0) return 0;
    if (nx < s1) return 1;
    if (nx < s2) return 2;
    return 3;
  };

  const dragStateRef = useRef<{
    mode: 'point' | 'param';
    idx: number;
    region: number;
    startY: number;
    startVal: number;
    pts: CurvePoint[];
    moved: boolean;
    regions: [number, number, number, number];
  } | null>(null);
  const attachWindowDrag = () => {
    if (typeof window === 'undefined') return;
    const onMove = (ev: MouseEvent) => {
      const ds = dragStateRef.current;
      if (!ds) return;
      const [nx, ny] = toLocal(ev.clientX, ev.clientY);
      if (ds.mode === 'param' && parametric) {
        const nextVal = Math.round(
          Math.min(100, Math.max(-100, ds.startVal + (ny - ds.startY) * 200)),
        );
        if (nextVal !== ds.regions[ds.region]) {
          ds.moved = true;
          ds.regions = [...ds.regions] as [number, number, number, number];
          ds.regions[ds.region] = nextVal;
          parametric.onChangeRegions(ds.regions, false);
        }
      } else if (ds.mode === 'point') {
        const nextPts = moveCurvePoint(ds.pts, ds.idx, [nx, ny]);
        ds.pts = nextPts;
        ds.moved = true;
        updateChannel(nextPts, false);
      }
    };
    const onUp = () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
      const ds = dragStateRef.current;
      dragStateRef.current = null;
      if (!ds) return;
      if (ds.mode === 'param' && parametric) {
        if (ds.moved) parametric.onChangeRegions([...ds.regions] as [number, number, number, number], true);
        setParamDrag(null);
      } else if (ds.mode === 'point') {
        setDragIdx(null);
        if (ds.moved) updateChannel(ds.pts, true);
      }
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
  };

  const handleMouseDown = (e: React.MouseEvent<SVGSVGElement>) => {
    const [nx, ny] = toLocal(e.clientX, e.clientY);
    if (isParam && parametric) {
      if (e.button === 2) return;
      const zone = resolveZone(nx);
      const regions = [...parametric.regions] as [number, number, number, number];
      setParamDrag({ region: zone, startY: ny, startVal: regions[zone] ?? 0 });
      dragStateRef.current = {
        mode: 'param', idx: -1, region: zone, startY: ny, startVal: regions[zone] ?? 0,
        pts, moved: false, regions,
      };
      parametric.onActiveRegionChange?.(zone);
      attachWindowDrag();
      return;
    }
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
      dragStateRef.current = {
        mode: 'point', idx: hitIdx, region: -1, startY: ny, startVal: 0,
        pts, moved: false, regions: [0, 0, 0, 0],
      };
      attachWindowDrag();
      return;
    }
    // Enforce strict X monotonicity (>= 0.005 gap) so preset/engine curve validation never fails.
    const safeX = Math.min(0.995, Math.max(0.005, nx));
    const nearXIdx = pts.findIndex(([px]) => Math.abs(px - safeX) < 0.005);
    if (nearXIdx >= 0) {
      const moved = moveCurvePoint(pts, nearXIdx, [pts[nearXIdx][0], ny]);
      setDragIdx(nearXIdx);
      dragStateRef.current = {
        mode: 'point', idx: nearXIdx, region: -1, startY: ny, startVal: 0,
        pts: moved, moved: true, regions: [0, 0, 0, 0],
      };
      updateChannel(moved, false);
      attachWindowDrag();
      return;
    }
    const inserted = [...pts, [safeX, ny] as CurvePoint].sort((a, b) => a[0] - b[0]);
    const idx = inserted.findIndex(([px, py]) => px === safeX && py === ny);
    setDragIdx(idx);
    dragStateRef.current = {
      mode: 'point', idx, region: -1, startY: ny, startVal: 0,
      pts: inserted, moved: true, regions: [0, 0, 0, 0],
    };
    updateChannel(inserted, false);
    attachWindowDrag();
  };

  const handleDoubleClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (isParam) return;
    const [nx, ny] = toLocal(e.clientX, e.clientY);
    deleteAtIndex(findHitIndex(nx, ny));
  };

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const [nx, ny] = toLocal(e.clientX, e.clientY);
    if (isParam && parametric) {
      if (paramDrag) {
        const nextVal = Math.round(
          Math.min(100, Math.max(-100, paramDrag.startVal + (ny - paramDrag.startY) * 200)),
        );
        const next = [...parametric.regions] as [number, number, number, number];
        next[paramDrag.region] = nextVal;
        if (dragStateRef.current) {
          dragStateRef.current.regions = next;
          dragStateRef.current.moved = true;
        }
        parametric.onChangeRegions(next, false);
      } else {
        const zone = resolveZone(nx);
        setHoverRegion(zone);
        parametric.onActiveRegionChange?.(zone);
      }
      return;
    }
    if (dragIdx === null) return;
    const nextPts = moveCurvePoint(pts, dragIdx, [nx, ny]);
    if (dragStateRef.current) {
      dragStateRef.current.pts = nextPts;
      dragStateRef.current.moved = true;
    }
    updateChannel(nextPts, false);
  };

  const handleMouseUp = (isLeave?: boolean) => {
    if (isLeave) {
      if (!paramDrag && isParam && parametric) {
        setHoverRegion(null);
        parametric.onActiveRegionChange?.(null);
      }
      return;
    }
    const rawDs = dragStateRef.current;
    const ds = rawDs && (rawDs.mode === 'point' || rawDs.mode === 'param') ? rawDs : null;
    dragStateRef.current = null;
    if (isParam && parametric) {
      if (paramDrag) {
        if (!ds || ds.moved) {
          parametric.onChangeRegions([...parametric.regions] as [number, number, number, number], true);
        }
        setParamDrag(null);
      }
      return;
    }
    if (dragIdx !== null) {
      setDragIdx(null);
      if (!ds || ds.moved) updateChannel(pts, true);
    }
  };

  const pathD =
    isParam && parametric
      ? buildParametricCurvePath(parametric.regions, parametric.splits)
      : buildSmoothCurvePath(pts);

  const highlightRegion = isParam ? (parametric?.activeRegion ?? hoverRegion) : null;
  const paramEnvelopeD =
    isParam && parametric && highlightRegion !== null
      ? buildParametricEnvelopePath(parametric.regions, parametric.splits, highlightRegion)
      : null;

  const zoneBounds =
    parametric && highlightRegion !== null
      ? (() => {
          const edges = [
            0,
            (parametric.splits[0] ?? 25) / 100,
            (parametric.splits[1] ?? 50) / 100,
            (parametric.splits[2] ?? 75) / 100,
            1,
          ];
          const x0 = edges[highlightRegion] * SIZE;
          const x1 = edges[highlightRegion + 1] * SIZE;
          return { x: x0, w: Math.max(0, x1 - x0) };
        })()
      : null;

  return (
    <div data-acceptance-curve data-feature-parent="curves" className="select-none space-y-2">
      <div className="flex items-center justify-between gap-1">
        <div className="flex items-center gap-0.5 bg-pm-stage p-0.5 rounded border border-pm-border">
          {parametric && (
            <button
              type="button"
              data-acceptance-curve-channel="param"
              onClick={() => selectTab('param')}
              className={`px-1.5 py-0.5 text-[10px] rounded font-medium transition whitespace-nowrap ${
                isParam ? 'bg-pm-hover text-white' : 'text-pm-text-muted hover:text-pm-text-1'
              }`}
            >
              参数曲线
            </button>
          )}
          {CHANNELS.map((c) => (
            <button
              key={c.id}
              type="button"
              data-acceptance-curve-channel={c.id}
              onClick={() => selectTab(c.id)}
              className={`px-1.5 py-0.5 text-[10px] rounded font-medium transition whitespace-nowrap ${
                !isParam && channel === c.id
                  ? 'bg-pm-hover text-white'
                  : 'text-pm-text-muted hover:text-pm-text-1'
              }`}
              style={{ color: !isParam && channel === c.id ? c.color : undefined }}
            >
              {c.label}
            </button>
          ))}
        </div>
        <button
          type="button"
          onClick={() => {
            if (isParam) {
              parametric?.onReset?.();
            } else {
              updateChannel(
                [
                  [0, 0],
                  [1, 1],
                ],
                true,
              );
            }
          }}
          className="text-[10px] text-pm-text-muted hover:text-pm-accent whitespace-nowrap shrink-0"
        >
          {isParam ? '重置参数' : '重置当前通道'}
        </button>
      </div>

      <div className="space-y-1">
        <svg
          ref={svgRef}
          data-feature-key={isParam ? undefined : `curves.${channel}`}
          data-feature-kind={isParam ? undefined : 'curve'}
          data-feature-label={activeChannel.label}
          data-curve-points={JSON.stringify(pts)}
          viewBox="0 0 256 256"
          className={`w-full aspect-square bg-pm-surface-2 rounded border border-pm-border block ${
            isParam ? 'cursor-ns-resize' : 'cursor-crosshair'
          }`}
          onMouseDown={handleMouseDown}
          onDoubleClick={handleDoubleClick}
          onMouseMove={handleMouseMove}
          onMouseUp={() => handleMouseUp(false)}
          onMouseLeave={() => handleMouseUp(true)}
          onContextMenu={(e) => e.preventDefault()}
        >
          <defs>
            <linearGradient id={`${gradId}-base`} x1="0" y1="1" x2="1" y2="0">
              <stop offset="0%" stopColor="var(--pm-curve-bg-0)" />
              <stop offset="50%" stopColor="var(--pm-curve-bg-1)" />
              <stop offset="100%" stopColor="var(--pm-curve-bg-2)" />
            </linearGradient>
            <linearGradient id={`${gradId}-tint`} x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stopColor={activeChannel.tintTopLeft} />
              <stop offset="50%" stopColor="rgba(0,0,0,0)" />
              <stop offset="100%" stopColor={activeChannel.tintBottomRight} />
            </linearGradient>
          </defs>
          <rect x="0" y="0" width="256" height="256" fill={`url(#${gradId}-base)`} />
          {!isParam && channel !== 0 && (
            <rect x="0" y="0" width="256" height="256" fill={`url(#${gradId}-tint)`} />
          )}
          {zoneBounds && (
            <rect
              x={zoneBounds.x}
              y="0"
              width={zoneBounds.w}
              height="256"
              fill="var(--pm-curve-zone)"
            />
          )}
          {histPaths && (
            <>
              <path d={histPaths.fill} fill={activeChannel.histFill} />
              <path d={histPaths.stroke} fill="none" stroke="var(--pm-curve-diag)" strokeWidth="1" />
            </>
          )}
          {paramEnvelopeD && <path d={paramEnvelopeD} fill="var(--pm-curve-grid)" />}
          <line x1="64" y1="0" x2="64" y2="256" stroke="var(--pm-curve-grid)" />
          <line x1="128" y1="0" x2="128" y2="256" stroke="var(--pm-curve-grid)" />
          <line x1="192" y1="0" x2="192" y2="256" stroke="var(--pm-curve-grid)" />
          <line x1="0" y1="64" x2="256" y2="64" stroke="var(--pm-curve-grid)" />
          <line x1="0" y1="128" x2="256" y2="128" stroke="var(--pm-curve-grid)" />
          <line x1="0" y1="192" x2="256" y2="192" stroke="var(--pm-curve-grid)" />
          {isParam &&
            parametric &&
            parametric.splits.map((sp, i) => {
              const sx = (Math.min(99, Math.max(1, sp)) / 100) * SIZE;
              return (
                <line
                  key={i}
                  x1={sx}
                  y1="0"
                  x2={sx}
                  y2="256"
                  stroke="var(--pm-curve-diag)"
                  strokeDasharray="2 3"
                />
              );
            })}
          <line x1="0" y1="256" x2="256" y2="0" stroke="var(--pm-curve-diag)" strokeDasharray="3 3" />
          <path
            d={pathD}
            fill="none"
            stroke={isParam ? 'var(--pm-curve-rgb)' : activeChannel.color}
            strokeWidth="1.75"
          />
          {!isParam &&
            pts.map(([px, py], i) => (
              <circle
                key={i}
                cx={px * SIZE}
                cy={(1 - py) * SIZE}
                r="4"
                fill="var(--pm-bg-panel)"
                stroke="var(--pm-curve-rgb)"
                strokeWidth="1.5"
                onDoubleClick={(e) => {
                  e.stopPropagation();
                  deleteAtIndex(i);
                }}
              />
            ))}
        </svg>
        <div className="flex items-center justify-between text-[10px] text-pm-text-muted px-0.5 leading-none">
          <span>阴影</span>
          <span>中间调</span>
          <span>高光</span>
        </div>
      </div>
    </div>
  );
};
