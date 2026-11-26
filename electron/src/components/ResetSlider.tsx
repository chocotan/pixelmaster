import React, { useState } from 'react';
import { RotateCcw } from 'lucide-react';

interface ResetSliderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
  unit?: string;
  isAi?: boolean;
  trackColors?: string[];
  onChange: (value: number, commit: boolean) => void;
}

export const ResetSlider: React.FC<ResetSliderProps> = ({
  label,
  value,
  min,
  max,
  step,
  defaultValue,
  unit,
  isAi,
  trackColors,
  onChange,
}) => {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState('');
  const span = Math.max(max - min, 1e-6);
  const pct = Math.min(100, Math.max(0, ((value - min) / span) * 100));
  const defPct = Math.min(100, Math.max(0, ((defaultValue - min) / span) * 100));
  const changed = Math.abs(value - defaultValue) > Math.max(step * 0.25, 1e-4);

  const formatted =
    step < 0.2
      ? value.toFixed(2)
      : step < 1
        ? value.toFixed(1)
        : Math.round(value).toString();

  const commitText = () => {
    setEditing(false);
    const parsed = Number.parseFloat(draft.replace(/[^\d.+-]/g, ''));
    if (Number.isFinite(parsed)) {
      onChange(Math.min(max, Math.max(min, parsed)), true);
    }
  };

  const trackBg = trackColors
    ? `linear-gradient(90deg, ${trackColors.join(', ')})`
    : undefined;

  return (
    <div className="group py-1.5 select-none">
      <div className="flex items-center justify-between text-[11px] mb-1">
        <div className="flex items-center gap-1.5 min-w-0">
          <span
            className="truncate text-[#D2D2DA] group-hover:text-[#ECECEF] cursor-pointer"
            onDoubleClick={() => onChange(defaultValue, true)}
            title="双击重置为默认值"
          >
            {label}
          </span>
          {isAi && (
            <span className="px-1 py-px text-[9px] leading-none rounded bg-[#2D2818] text-[#FFDD4C] border border-[#6E5F28]/70 font-medium shrink-0">
              AI
            </span>
          )}
        </div>
        <div className="flex items-center gap-1 shrink-0">
          {changed && (
            <button
              type="button"
              onClick={() => onChange(defaultValue, true)}
              className="opacity-0 group-hover:opacity-100 text-[#8B8B98] hover:text-[#FFDD4C] transition-opacity"
              title="重置"
            >
              <RotateCcw className="w-3 h-3" />
            </button>
          )}
          {editing ? (
            <input
              type="text"
              autoFocus
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onBlur={commitText}
              onKeyDown={(e) => {
                if (e.key === 'Enter') commitText();
                if (e.key === 'Escape') setEditing(false);
              }}
              className="w-14 bg-[#121215] border border-[#FFDD4C] rounded px-1 py-0 text-right text-[11px] text-[#ECECEF] outline-none font-mono"
            />
          ) : (
            <button
              type="button"
              onClick={() => {
                setDraft(formatted);
                setEditing(true);
              }}
              className={`min-w-[44px] text-right font-mono tabular-nums px-1 rounded hover:bg-[#2A2A34] ${
                changed ? 'text-[#FFDD4C]' : 'text-[#8B8B98]'
              }`}
            >
              {formatted}
              {unit ? ` ${unit}` : ''}
            </button>
          )}
        </div>
      </div>
      <div className="relative h-4 flex items-center">
        <div
          className="w-full h-1 rounded-full relative overflow-hidden bg-[#2C2C36]"
          style={trackBg ? { background: trackBg } : undefined}
        >
          {!trackBg && (
            <div
              className="absolute top-0 bottom-0 bg-[#FFDD4C]/85"
              style={{
                left: `${Math.min(pct, defPct)}%`,
                width: `${Math.abs(pct - defPct)}%`,
              }}
            />
          )}
        </div>
        <input
          type="range"
          min={min}
          max={max}
          step={step}
          value={value}
          onChange={(e) => onChange(Number.parseFloat(e.target.value), false)}
          onMouseUp={(e) => onChange(Number.parseFloat((e.target as HTMLInputElement).value), true)}
          onKeyUp={(e) => onChange(Number.parseFloat((e.target as HTMLInputElement).value), true)}
          onDoubleClick={() => onChange(defaultValue, true)}
          className="pm-range absolute inset-0 w-full h-full"
        />
      </div>
    </div>
  );
};
