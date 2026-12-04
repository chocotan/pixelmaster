import React, { useRef, useState } from 'react';
import { ChevronDown, ChevronRight, Info, Link2, RotateCcw } from 'lucide-react';

interface ResetSliderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
  unit?: string;
  isAi?: boolean;
  badge?: string;
  hint?: string;
  isModified?: boolean;
  onReset?: () => void;
  trackColors?: string[];
  hasSubPanel?: boolean;
  subPanelOpen?: boolean;
  onToggleSubPanel?: () => void;
  disabled?: boolean;
  onChange: (value: number, commit: boolean) => void;
}

export const ResetSlider: React.FC<ResetSliderProps> = React.memo(({
  label,
  value,
  min,
  max,
  step,
  defaultValue,
  unit,
  isAi,
  badge,
  hint,
  isModified,
  onReset,
  trackColors,
  hasSubPanel,
  subPanelOpen,
  onToggleSubPanel,
  disabled,
  onChange,
}) => {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState('');
  const suppressNextChangeRef = useRef(false);
  const lastResetAtRef = useRef(0);
  const span = Math.max(max - min, 1e-6);
  const pct = Math.min(100, Math.max(0, ((value - min) / span) * 100));
  const defPct = Math.min(100, Math.max(0, ((defaultValue - min) / span) * 100));
  const changed = isModified ?? Math.abs(value - defaultValue) > Math.max(step * 0.25, 1e-4);

  const triggerReset = () => {
    if (disabled) return;
    lastResetAtRef.current = Date.now();
    suppressNextChangeRef.current = false;
    if (onReset) {
      onReset();
    } else {
      onChange(defaultValue, true);
    }
  };

  const handleDoubleClickReset = (e: React.MouseEvent) => {
    e.stopPropagation();
    if (Date.now() - lastResetAtRef.current > 80) {
      triggerReset();
    }
  };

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
    <div className={`group py-1 select-none ${disabled ? 'opacity-50' : ''}`}>
      <div
        className="flex items-center justify-between text-[11px] leading-tight mb-1"
        onDoubleClick={handleDoubleClickReset}
      >
        <div className="flex items-center gap-1 min-w-0">
          <span
            className={`truncate cursor-pointer transition-colors ${
              changed ? 'text-pm-text-1' : 'text-pm-text-2 group-hover:text-pm-text-1'
            }`}
            title={hint ?? '双击滑块或名称重置为默认值'}
          >
            {label}
          </span>
          {badge && (
            <span className="px-1 py-[1px] text-[9px] leading-none rounded-[3px] border border-pm-border-strong text-pm-text-2 bg-pm-surface-1 shrink-0">
              {badge}
            </span>
          )}
          {!badge && isAi && (
            <span className="px-1 py-[1px] text-[9px] leading-none rounded-[3px] border border-[#4E3C22] text-pm-gold bg-pm-surface-2 shrink-0">
              AI
            </span>
          )}
          {hint && (
            <span title={hint} className="text-pm-text-muted hover:text-pm-text-2 shrink-0 cursor-help">
              <Info className="w-2.5 h-2.5" />
            </span>
          )}
        </div>

        <div className="flex items-center gap-1 shrink-0">
          {changed && !disabled && (
            <button
              type="button"
              onClick={triggerReset}
              className="opacity-0 group-hover:opacity-100 text-pm-text-muted hover:text-pm-accent transition-opacity"
              title="重置"
            >
              <RotateCcw className="w-2.5 h-2.5" />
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
              className="w-12 bg-pm-surface-0 border border-pm-accent rounded px-1 py-0 text-right text-[11px] text-pm-text-1 outline-none font-mono"
            />
          ) : (
            <button
              type="button"
              disabled={disabled}
              onClick={() => {
                setDraft(formatted);
                setEditing(true);
              }}
              onDoubleClick={(e) => {
                e.stopPropagation();
                setEditing(false);
                triggerReset();
              }}
              className={`min-w-[32px] text-right font-mono tabular-nums px-0.5 rounded hover:bg-pm-surface-3 ${
                changed ? 'text-pm-text-1' : 'text-pm-text-3'
              }`}
            >
              {formatted}
              {unit ? `${unit}` : ''}
            </button>
          )}
          {hasSubPanel && onToggleSubPanel && (
            <button
              type="button"
              onClick={onToggleSubPanel}
              className="text-pm-text-muted hover:text-pm-text-1 p-0.5 -mr-1"
              title={subPanelOpen ? '收起子项' : '展开子项'}
            >
              {subPanelOpen ? (
                <ChevronDown className="w-3 h-3" />
              ) : (
                <ChevronRight className="w-3 h-3" />
              )}
            </button>
          )}
        </div>
      </div>

      <div
        className="relative h-3.5 flex items-center"
        onDoubleClick={handleDoubleClickReset}
        title="双击滑块重置为默认值"
      >
        <div
          className="w-full h-[2px] rounded-full relative overflow-hidden bg-pm-hover"
          style={trackBg ? { background: trackBg } : undefined}
        >
          {!trackBg && (
            <div
              className="absolute top-0 bottom-0 bg-[#E6E6EC]"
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
          disabled={disabled}
          onMouseDown={(e) => {
            if (e.detail >= 2) {
              suppressNextChangeRef.current = true;
            }
          }}
          onChange={(e) => {
            if (!suppressNextChangeRef.current) {
              onChange(Number.parseFloat(e.target.value), false);
            }
          }}
          onMouseUp={(e) => {
            if (e.detail >= 2 || suppressNextChangeRef.current) {
              triggerReset();
              return;
            }
            onChange(Number.parseFloat((e.target as HTMLInputElement).value), true);
          }}
          onKeyUp={(e) => onChange(Number.parseFloat((e.target as HTMLInputElement).value), true)}
          onDoubleClick={handleDoubleClickReset}
          className="pm-range absolute inset-0 w-full h-full"
        />
      </div>
    </div>
  );
});

interface TuringSwitchProps {
  label: string;
  checked: boolean;
  badge?: string;
  hint?: string;
  expandable?: boolean;
  expanded?: boolean;
  onToggleExpand?: () => void;
  onChange: (next: boolean) => void;
}

export const TuringSwitch: React.FC<TuringSwitchProps> = ({
  label,
  checked,
  badge,
  hint,
  expandable,
  expanded,
  onToggleExpand,
  onChange,
}) => (
  <div className="flex items-center justify-between py-1.5 select-none">
    <div
      className="flex items-center gap-1 min-w-0 cursor-pointer"
      onClick={() => expandable && onToggleExpand?.()}
    >
      {expandable && (
        <span className="text-pm-text-3">
          {expanded ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
        </span>
      )}
      <span className="text-[11px] text-pm-text-2 truncate">{label}</span>
      {badge && (
        <span className="px-1 py-[1px] text-[9px] leading-none rounded-[3px] border border-pm-border-strong text-pm-text-2 bg-pm-surface-1 shrink-0">
          {badge}
        </span>
      )}
      {hint && (
        <span title={hint} className="text-pm-text-muted hover:text-pm-text-2 shrink-0 cursor-help">
          <Info className="w-2.5 h-2.5" />
        </span>
      )}
    </div>
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={() => onChange(!checked)}
      className={`relative w-7 h-3.5 rounded-full transition-colors shrink-0 ${
        checked ? 'bg-pm-accent' : 'bg-pm-hover'
      }`}
    >
      <span
        className={`absolute top-0.5 w-2.5 h-2.5 rounded-full bg-white transition-transform ${
          checked ? 'left-[16px]' : 'left-0.5'
        }`}
      />
    </button>
  </div>
);

interface LinkedPairSliderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
  badge?: string;
  isAi?: boolean;
  onChange: (value: number, commit: boolean) => void;
}

export const LinkedPairSlider: React.FC<LinkedPairSliderProps> = ({
  label,
  value,
  min,
  max,
  step,
  defaultValue,
  badge,
  isAi,
  onChange,
}) => {
  const [linked, setLinked] = useState(true);
  const [rightOffset, setRightOffset] = useState(0);
  const rightVal = linked ? value : Math.min(max, Math.max(min, value + rightOffset));

  const span = Math.max(max - min, 1e-6);
  const renderMini = (sideLabel: string, curVal: number, onSideChange: (v: number, commit: boolean) => void) => {
    const pct = Math.min(100, Math.max(0, ((curVal - min) / span) * 100));
    const defPct = Math.min(100, Math.max(0, ((defaultValue - min) / span) * 100));
    return (
      <div className="flex-1 min-w-0">
        <div className="flex items-center justify-between text-[10px] text-pm-text-3 mb-0.5">
          <span>{sideLabel}</span>
          <span className="font-mono tabular-nums text-pm-text-2">{Math.round(curVal)}</span>
        </div>
        <div className="relative h-3.5 flex items-center" onDoubleClick={() => onSideChange(defaultValue, true)}>
          <div className="w-full h-[2px] rounded-full relative overflow-hidden bg-pm-hover">
            <div
              className="absolute top-0 bottom-0 bg-[#E6E6EC]"
              style={{
                left: `${Math.min(pct, defPct)}%`,
                width: `${Math.abs(pct - defPct)}%`,
              }}
            />
          </div>
          <input
            type="range"
            min={min}
            max={max}
            step={step}
            value={curVal}
            onChange={(e) => onSideChange(Number.parseFloat(e.target.value), false)}
            onMouseUp={(e) => onSideChange(Number.parseFloat((e.target as HTMLInputElement).value), true)}
            className="pm-range absolute inset-0 w-full h-full"
          />
        </div>
      </div>
    );
  };

  return (
    <div className="py-1 select-none">
      <div className="flex items-center gap-1 text-[11px] text-pm-text-2 mb-0.5">
        <span className="truncate">{label}</span>
        {badge && (
          <span className="px-1 py-[1px] text-[9px] leading-none rounded-[3px] border border-pm-border-strong text-pm-text-2 bg-pm-surface-1 shrink-0">
            {badge}
          </span>
        )}
        {!badge && isAi && (
          <span className="px-1 py-[1px] text-[9px] leading-none rounded-[3px] border border-[#4E3C22] text-pm-gold bg-pm-surface-2 shrink-0">
            AI
          </span>
        )}
      </div>
      <div className="flex items-end gap-1.5">
        {renderMini('左', value, onChange)}
        <button
          type="button"
          onClick={() => {
            if (!linked) setRightOffset(0);
            setLinked((v) => !v);
          }}
          title={linked ? '取消左右联动' : '开启左右联动'}
          className={`mb-0.5 p-1 rounded border text-[10px] transition shrink-0 ${
            linked
              ? 'border-pm-border-strong bg-pm-surface-3 text-pm-text-1'
              : 'border-pm-border bg-pm-surface-1 text-pm-text-muted'
          }`}
        >
          <Link2 className="w-3 h-3" />
        </button>
        {renderMini('右', rightVal, (v, commit) => {
          if (linked) {
            onChange(v, commit);
          } else {
            setRightOffset(v - value);
            if (commit) onChange(value, true);
          }
        })}
      </div>
    </div>
  );
};
