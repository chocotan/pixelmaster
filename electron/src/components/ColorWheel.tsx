import React, { useEffect, useRef, useState } from 'react';
import type { AdjustParams } from '../types/editor';
import { ResetSlider } from './ResetSlider';

interface ColorWheelProps {
  params: AdjustParams;
  onChange: (next: AdjustParams, commit: boolean) => void;
}

const WHEELS = [
  { idx: 0, label: '暗部' },
  { idx: 1, label: '中灰' },
  { idx: 2, label: '亮部' },
  { idx: 3, label: '偏移' },
] as const;

export const ColorGradingPanel: React.FC<ColorWheelProps> = ({ params, onChange }) => {
  const [active, setActive] = useState(0);
  const wheelRef = useRef<SVGSVGElement | null>(null);
  const [dragging, setDragging] = useState(false);

  const cur = params.colorGrading[active] ?? [0, 0, 0];
  const hueRad = ((cur[0] ?? 0) * Math.PI) / 180;
  const sat = Math.min(1, Math.max(0, (cur[1] ?? 0) / 100));
  const cx = 64 + Math.cos(hueRad) * sat * 50;
  const cy = 64 - Math.sin(hueRad) * sat * 50;

  // Approximate Y/R/G/B readouts from wheel angle, saturation & luminance
  const yVal = ((cur[2] ?? 0) / 100).toFixed(2);
  const rVal = ((Math.cos(hueRad) * sat * 0.5) + (cur[2] ?? 0) / 100).toFixed(2);
  const gVal = ((Math.cos(hueRad - (2 * Math.PI) / 3) * sat * 0.5) + (cur[2] ?? 0) / 100).toFixed(2);
  const bVal = ((Math.cos(hueRad + (2 * Math.PI) / 3) * sat * 0.5) + (cur[2] ?? 0) / 100).toFixed(2);

  const setWheel = (hue: number, saturation: number, lum: number, commit: boolean) => {
    const next = params.colorGrading.map((row, idx) =>
      idx === active ? [hue, saturation, lum] : row,
    );
    onChange({ ...params, colorGrading: next }, commit);
  };

  const applyPointer = (clientX: number, clientY: number, commit: boolean) => {
    const rect = wheelRef.current?.getBoundingClientRect();
    if (!rect) return;
    const dx = ((clientX - rect.left) / rect.width) * 128 - 64;
    const dy = 64 - ((clientY - rect.top) / rect.height) * 128;
    const dist = Math.min(50, Math.hypot(dx, dy));
    let deg = (Math.atan2(dy, dx) * 180) / Math.PI;
    if (deg < 0) deg += 360;
    setWheel(deg, (dist / 50) * 100, cur[2] ?? 0, commit);
  };

  const applyPointerRef = useRef(applyPointer);
  applyPointerRef.current = applyPointer;
  useEffect(() => {
    if (!dragging) return;
    const onMove = (ev: MouseEvent) => applyPointerRef.current(ev.clientX, ev.clientY, false);
    const onUp = (ev: MouseEvent) => {
      setDragging(false);
      applyPointerRef.current(ev.clientX, ev.clientY, true);
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, [dragging]);

  return (
    <div className="select-none space-y-2.5">
      <div className="grid grid-cols-4 gap-1">
        {WHEELS.map((w) => (
          <button
            key={w.idx}
            type="button"
            onClick={() => setActive(w.idx)}
            className={`py-1 text-[11px] rounded border transition ${
              active === w.idx
                ? 'border-pm-accent bg-pm-accent-soft text-pm-text-1 font-medium'
                : 'border-pm-border bg-pm-surface-1 text-pm-text-3 hover:text-pm-text-1'
            }`}
          >
            {w.label}
          </button>
        ))}
      </div>

      <div className="flex flex-col items-center">
        <div className="relative w-32 h-32">
          <div
            className="absolute inset-[10px] rounded-full pointer-events-none"
            style={{
              background:
                'radial-gradient(circle, var(--pm-wheel-core) 0%, var(--pm-wheel-core) 76%, transparent 78%), conic-gradient(from 90deg, #ff3b3b, #ff45d8, #5c6bff, #38e2ff, #45e86a, #ffe245, #ff3b3b)',
              padding: '4px',
            }}
          />
          <svg
            ref={wheelRef}
            viewBox="0 0 128 128"
            className="relative w-32 h-32 cursor-crosshair"
            onMouseDown={(e) => {
              e.preventDefault();
              setDragging(true);
              applyPointer(e.clientX, e.clientY, false);
            }}
            onDoubleClick={() => setWheel(0, 0, 0, true)}
          >
            <circle cx="64" cy="64" r="52" fill="none" stroke="var(--pm-wheel-line)" strokeWidth="1" />
            <line x1="64" y1="12" x2="64" y2="116" stroke="var(--pm-wheel-line)" strokeWidth="1" />
            <line x1="12" y1="64" x2="116" y2="64" stroke="var(--pm-wheel-line)" strokeWidth="1" />
            <line x1="64" y1="64" x2={cx} y2={cy} stroke="var(--pm-wheel-ray)" strokeWidth="1.2" />
            <circle cx={cx} cy={cy} r="4" fill="#FFFFFF" stroke="#18181A" strokeWidth="1.5" />
          </svg>
        </div>

        <div className="grid grid-cols-4 gap-1.5 w-full mt-2">
          {[
            { tag: 'Y', val: yVal, bg: '#EAEAEF', fg: '#141416' },
            { tag: 'R', val: rVal, bg: '#DC2626', fg: '#FFFFFF' },
            { tag: 'G', val: gVal, bg: '#22C55E', fg: '#141416' },
            { tag: 'B', val: bVal, bg: '#2563EB', fg: '#FFFFFF' },
          ].map((ch) => (
            <div key={ch.tag} className="flex flex-col items-center gap-0.5">
              <div className="w-full py-0.5 text-center rounded bg-pm-surface-1 border border-pm-border text-[10px] font-mono tabular-nums text-pm-text-1">
                {ch.val}
              </div>
              <div
                className="w-full py-px text-center rounded text-[9px] font-semibold"
                style={{ backgroundColor: ch.bg, color: ch.fg }}
              >
                {ch.tag}
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="pt-1 border-t border-pm-border">
        <ResetSlider
          label="明度"
          value={cur[2] ?? 0}
          min={-100}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(val, commit) => setWheel(cur[0] ?? 0, cur[1] ?? 0, val, commit)}
        />
        <ResetSlider
          label="混合"
          value={params.gradingBlending}
          min={0}
          max={100}
          step={1}
          defaultValue={50}
          onChange={(val, commit) => onChange({ ...params, gradingBlending: val }, commit)}
        />
        <ResetSlider
          label="平衡"
          value={params.gradingBalance}
          min={-100}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(val, commit) => onChange({ ...params, gradingBalance: val }, commit)}
        />
      </div>
    </div>
  );
};
