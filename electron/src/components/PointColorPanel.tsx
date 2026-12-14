import React, { useEffect, useRef, useState } from 'react';
import { Pipette, Trash2 } from 'lucide-react';
import type { AdjustParams, PointColorSelection } from '../types/editor';
import { ResetSlider } from './ResetSlider';

export const MAX_POINT_COLORS = 8;

export function emptyPointColor(): PointColorSelection {
  return {
    lum: 0,
    chroma: 0,
    hue: 0,
    hueShift: 0,
    satShift: 0,
    lumShift: 0,
    variance: 0,
    range: 50,
    hueRange: 50,
    satRange: 50,
    lumRange: 50,
  };
}

/** Return active point color entries up to clamped pointCount. */
export function readActivePointColors(
  params: Pick<AdjustParams, 'pointCount' | 'pointColors'>,
): PointColorSelection[] {
  const count = Math.max(0, Math.min(MAX_POINT_COLORS, Math.round(params.pointCount ?? 0)));
  return (params.pointColors ?? []).slice(0, count);
}

/** Pad point color array to the fixed 8 slots expected by Rust serde. */
export function writeActivePointColors(activePoints: PointColorSelection[]): PointColorSelection[] {
  const trimmed = activePoints.slice(0, MAX_POINT_COLORS);
  while (trimmed.length < MAX_POINT_COLORS) {
    trimmed.push(emptyPointColor());
  }
  return trimmed;
}

interface PointColorPanelProps {
  params: AdjustParams;
  picking: boolean;
  hasPhoto: boolean;
  onTogglePicking: () => void;
  onChange: (next: AdjustParams, commit: boolean) => void;
}

export const PointColorPanel: React.FC<PointColorPanelProps> = ({
  params,
  picking,
  hasPhoto,
  onTogglePicking,
  onChange,
}) => {
  const [selectedIdx, setSelectedIdx] = useState(0);
  const points = readActivePointColors(params);
  const prevCountRef = useRef(points.length);
  useEffect(() => {
    if (points.length > prevCountRef.current) {
      setSelectedIdx(points.length - 1);
    }
    prevCountRef.current = points.length;
  }, [points.length]);
  const activeIdx = Math.min(selectedIdx, Math.max(0, points.length - 1));
  const activePoint = points[activeIdx];

  const updatePoint = (idx: number, patch: Partial<PointColorSelection>, commit: boolean) => {
    const nextPoints = points.map((p, i) => (i === idx ? { ...p, ...patch } : p));
    onChange(
      {
        ...params,
        pointCount: nextPoints.length,
        pointColors: writeActivePointColors(nextPoints),
      },
      commit,
    );
  };

  const removePoint = (idx: number) => {
    const nextPoints = points.filter((_, i) => i !== idx);
    onChange(
      {
        ...params,
        pointCount: nextPoints.length,
        pointColors: writeActivePointColors(nextPoints),
      },
      true,
    );
    setSelectedIdx((prev) => Math.max(0, Math.min(prev, nextPoints.length - 1)));
  };

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between gap-2">
        <button
          type="button"
          disabled={!hasPhoto || points.length >= 8}
          onClick={onTogglePicking}
          className={`flex-1 py-1.5 px-2.5 rounded border text-xs flex items-center justify-center gap-1.5 transition disabled:opacity-40 ${
            picking
              ? 'border-pm-accent bg-pm-accent-soft text-pm-accent'
              : 'border-pm-border bg-pm-surface-3 text-pm-text-1 hover:bg-pm-hover'
          }`}
        >
          <Pipette className="w-3.5 h-3.5" />
          <span>{picking ? '点击画布取样目标色...' : `吸管取样点颜色 (${points.length}/8)`}</span>
        </button>
      </div>

      {points.length > 0 && (
        <>
          <div className="flex flex-wrap gap-1.5">
            {points.map((pt, idx) => {
              const hueDeg = Math.round(((pt.hue % 360) + 360) % 360);
              const satPct = Math.round(Math.min(100, Math.max(15, pt.chroma * 180)));
              const lightPct = Math.round(Math.min(80, Math.max(25, pt.lum * 70)));
              return (
                <div
                  key={`${pt.hue.toFixed(3)}-${pt.chroma.toFixed(3)}-${idx}`}
                  onClick={() => setSelectedIdx(idx)}
                  className={`flex items-center gap-1.5 px-2 py-1 rounded border text-[10px] cursor-pointer ${
                    idx === activeIdx
                      ? 'border-pm-accent bg-pm-surface-3 text-pm-text-1'
                      : 'border-pm-border bg-pm-surface-1 text-pm-text-2'
                  }`}
                >
                  <span
                    className="w-3 h-3 rounded-full border border-pm-border-strong inline-block"
                    style={{ backgroundColor: `hsl(${hueDeg}deg ${satPct}% ${lightPct}%)` }}
                  />
                  <span>#{idx + 1}</span>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      removePoint(idx);
                    }}
                    className="text-pm-text-3 hover:text-pm-accent"
                    title="移除该点颜色选区"
                  >
                    <Trash2 className="w-3 h-3" />
                  </button>
                </div>
              );
            })}
          </div>

          {activePoint && (
            <div className="pt-1 border-t border-pm-border">
              <ResetSlider
                label="色相偏移"
                value={activePoint.hueShift}
                min={-100}
                max={100}
                step={1}
                defaultValue={0}
                onChange={(val, commit) => updatePoint(activeIdx, { hueShift: val }, commit)}
              />
              <ResetSlider
                label="饱和度偏移"
                value={activePoint.satShift}
                min={-100}
                max={100}
                step={1}
                defaultValue={0}
                onChange={(val, commit) => updatePoint(activeIdx, { satShift: val }, commit)}
              />
              <ResetSlider
                label="明度偏移"
                value={activePoint.lumShift}
                min={-100}
                max={100}
                step={1}
                defaultValue={0}
                onChange={(val, commit) => updatePoint(activeIdx, { lumShift: val }, commit)}
              />
              <ResetSlider
                label="选区总范围"
                value={activePoint.range}
                min={0}
                max={100}
                step={1}
                defaultValue={50}
                onChange={(val, commit) => updatePoint(activeIdx, { range: val }, commit)}
              />
              <ResetSlider
                label="色相容差"
                value={activePoint.hueRange}
                min={0}
                max={100}
                step={1}
                defaultValue={50}
                onChange={(val, commit) => updatePoint(activeIdx, { hueRange: val }, commit)}
              />
              <ResetSlider
                label="饱和度容差"
                value={activePoint.satRange}
                min={0}
                max={100}
                step={1}
                defaultValue={50}
                onChange={(val, commit) => updatePoint(activeIdx, { satRange: val }, commit)}
              />
              <ResetSlider
                label="明度容差"
                value={activePoint.lumRange}
                min={0}
                max={100}
                step={1}
                defaultValue={50}
                onChange={(val, commit) => updatePoint(activeIdx, { lumRange: val }, commit)}
              />
            </div>
          )}
        </>
      )}
    </div>
  );
};
