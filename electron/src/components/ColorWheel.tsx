import React, { useRef, useState } from 'react';
import type { AdjustParams } from '../types/editor';
import { ResetSlider } from './ResetSlider';

interface ColorWheelProps {
  params: AdjustParams;
  onChange: (next: AdjustParams, commit: boolean) => void;
}

const WHEELS = [
  { idx: 0, label: '阴影' },
  { idx: 1, label: '中间调' },
  { idx: 2, label: '高光' },
  { idx: 3, label: '全局' },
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

  return (
    <div className="bg-[#141418] border border-[#2A2A34] rounded-lg p-2.5 select-none">
      <div className="flex items-center justify-between mb-2">
        <div className="flex gap-1">
          {WHEELS.map((w) => (
            <button
              key={w.idx}
              type="button"
              onClick={() => setActive(w.idx)}
              className={`px-2 py-0.5 text-[10px] rounded border ${
                active === w.idx
                  ? 'border-[#FFDD4C] bg-[#282832] text-[#ECECEF]'
                  : 'border-[#2A2A34] bg-[#18181D] text-[#8B8B98]'
              }`}
            >
              {w.label}
            </button>
          ))}
        </div>
        <button
          type="button"
          onClick={() => setWheel(0, 0, 0, true)}
          className="text-[10px] text-[#8B8B98] hover:text-[#FFDD4C]"
        >
          重置当前色轮
        </button>
      </div>
      <div className="flex items-center gap-3">
        <svg
          ref={wheelRef}
          viewBox="0 0 128 128"
          className="w-28 h-28 shrink-0 cursor-crosshair"
          onMouseDown={(e) => {
            setDragging(true);
            applyPointer(e.clientX, e.clientY, false);
          }}
          onMouseMove={(e) => {
            if (dragging) applyPointer(e.clientX, e.clientY, false);
          }}
          onMouseUp={(e) => {
            if (dragging) {
              setDragging(false);
              applyPointer(e.clientX, e.clientY, true);
            }
          }}
          onDoubleClick={() => setWheel(0, 0, 0, true)}
        >
          <defs>
            <radialGradient id="wheelGrad">
              <stop offset="0%" stopColor="#888894" stopOpacity="0.22" />
              <stop offset="100%" stopColor="#888894" stopOpacity="0.06" />
            </radialGradient>
          </defs>
          <circle cx="64" cy="64" r="54" fill="url(#wheelGrad)" stroke="#383846" strokeWidth="1.5" />
          <line x1="64" y1="10" x2="64" y2="118" stroke="#282833" strokeWidth="1" />
          <line x1="10" y1="64" x2="118" y2="64" stroke="#282833" strokeWidth="1" />
          <line x1="64" y1="64" x2={cx} y2={cy} stroke="#FFDD4C" strokeWidth="1.2" opacity="0.65" />
          <circle cx={cx} cy={cy} r="5" fill="#FFDD4C" stroke="#141418" strokeWidth="1.5" />
        </svg>
        <div className="flex-1 min-w-0">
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
    </div>
  );
};
