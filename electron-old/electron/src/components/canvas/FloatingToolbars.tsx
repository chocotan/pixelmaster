import React, { useEffect, useRef, useState } from 'react';
import { ChevronDown, Columns2, Eye, Maximize2, Square } from 'lucide-react';

interface BottomZoomPillProps {
  zoom: number;
  baseScale?: number;
  pan?: { x: number; y: number };
  onZoomFit: () => void;
  onZoomChange: (nextZoom: number) => void;
}

const clampZoom = (z: number) => Math.max(0.1, Math.min(16, z));

export const BottomZoomPill: React.FC<BottomZoomPillProps> = React.memo(
  ({ zoom, baseScale = 1, pan, onZoomFit, onZoomChange }) => {
    const [zoomMenuOpen, setZoomMenuOpen] = useState(false);
    const wrapRef = useRef<HTMLDivElement | null>(null);

    useEffect(() => {
      if (!zoomMenuOpen) return;
      const onDown = (e: MouseEvent) => {
        if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
          setZoomMenuOpen(false);
        }
      };
      const onKey = (e: KeyboardEvent) => {
        if (e.key === 'Escape') setZoomMenuOpen(false);
      };
      document.addEventListener('mousedown', onDown);
      window.addEventListener('keydown', onKey);
      return () => {
        document.removeEventListener('mousedown', onDown);
        window.removeEventListener('keydown', onKey);
      };
    }, [zoomMenuOpen]);

    const safeBase = baseScale > 1e-4 ? baseScale : 1;
    const actualPct = Math.max(1, Math.round(safeBase * zoom * 100));
    const isFitted = Math.abs(zoom - 1) < 0.01 && (!pan || (Math.abs(pan.x) < 1 && Math.abs(pan.y) < 1));

    return (
      <div
        ref={wrapRef}
        onMouseDown={(e) => e.stopPropagation()}
        onWheel={(e) => e.stopPropagation()}
        className="absolute bottom-3 left-3 z-20"
      >
        <div className="h-8 px-2.5 rounded-lg bg-pm-surface-2/95 border border-pm-border flex items-center gap-2 text-xs text-pm-text-1 shadow-lg">
          <button
            type="button"
            onClick={onZoomFit}
            title="适应窗口 (Ctrl+0)"
            className="text-pm-text-2 hover:text-pm-text-1 p-0.5"
          >
            <Maximize2 className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setZoomMenuOpen((v) => !v)}
            title="切换视图缩放比例（Ctrl+0 适应 · Ctrl+1 100% 原尺寸）"
            className="flex items-center gap-1 font-mono tabular-nums hover:text-pm-text-1"
          >
            <span>{isFitted ? `适应 ${actualPct}%` : `${actualPct}%`}</span>
            <ChevronDown className="w-3.5 h-3.5 text-pm-text-3" />
          </button>
        </div>

        {zoomMenuOpen && (
          <div className="absolute left-0 bottom-9 w-32 rounded-lg bg-pm-surface-2 border border-pm-border-strong shadow-2xl py-1 text-xs z-50">
            {[
              { label: '适应窗口', action: onZoomFit },
              { label: '50%', action: () => onZoomChange(clampZoom(0.5 / safeBase)) },
              { label: '100% (1:1)', action: () => onZoomChange(clampZoom(1.0 / safeBase)) },
              { label: '200%', action: () => onZoomChange(clampZoom(2.0 / safeBase)) },
              { label: '400%', action: () => onZoomChange(clampZoom(4.0 / safeBase)) },
            ].map((item) => (
              <button
                key={item.label}
                type="button"
                onClick={() => {
                  item.action();
                  setZoomMenuOpen(false);
                }}
                className="w-full px-3 py-1.5 text-left text-pm-text-1 hover:bg-pm-hover"
              >
                {item.label}
              </button>
            ))}
          </div>
        )}
      </div>
    );
  },
);

interface BottomCompareButtonProps {
  compareMode: 'none' | 'before' | 'split';
  onCycleCompare?: (mode: 'none' | 'before' | 'split') => void;
  onHoldStart: () => void;
  onHoldEnd: () => void;
}

export const BottomCompareButton: React.FC<BottomCompareButtonProps> = React.memo(
  ({ compareMode, onCycleCompare, onHoldStart, onHoldEnd }) => (
    <div
      onMouseDown={(e) => e.stopPropagation()}
      onPointerDown={(e) => e.stopPropagation()}
      onWheel={(e) => e.stopPropagation()}
      className="absolute bottom-3 right-3 z-20 flex items-center gap-2"
    >
      {onCycleCompare && (
        <button
          type="button"
          onClick={() => onCycleCompare(compareMode === 'split' ? 'none' : 'split')}
          title="切换左右分屏对比（拖拽中线查看前后差异）"
          className={`h-8 px-2.5 rounded-lg border text-xs flex items-center justify-center gap-1.5 transition shadow-lg select-none ${
            compareMode === 'split'
              ? 'bg-pm-accent-soft border-pm-accent text-pm-accent font-medium'
              : 'bg-pm-surface-2/95 border-pm-border text-pm-text-1 hover:bg-pm-surface-3'
          }`}
        >
          <Columns2 className="w-3.5 h-3.5" />
          <span>分屏对比</span>
        </button>
      )}
      <button
        type="button"
        onPointerDown={(e) => {
          if (e.button !== 0) return;
          e.stopPropagation();
          onHoldStart();
        }}
        onMouseDown={(e) => {
          if (e.button !== 0) return;
          e.stopPropagation();
          onHoldStart();
        }}
        onPointerUp={(e) => {
          e.stopPropagation();
          onHoldEnd();
        }}
        onMouseUp={(e) => {
          e.stopPropagation();
          onHoldEnd();
        }}
        onPointerCancel={onHoldEnd}
        onKeyDown={(e) => {
          if ((e.key === ' ' || e.key === 'Enter') && !e.repeat) {
            e.preventDefault();
            onHoldStart();
          }
        }}
        onKeyUp={(e) => {
          if (e.key === ' ' || e.key === 'Enter') {
            e.preventDefault();
            onHoldEnd();
          }
        }}
        data-testid="pm-hold-original"
        title="按住查看原图，松开恢复效果图（快捷键 \\）"
        className={`h-8 min-w-[86px] px-3 rounded-lg border text-xs flex items-center justify-center gap-1.5 transition shadow-lg select-none ${
          compareMode === 'before'
            ? 'bg-pm-accent-soft border-pm-accent text-pm-accent font-medium'
            : 'bg-pm-surface-2/95 border-pm-border text-pm-text-1 hover:bg-pm-surface-3'
        }`}
      >
        {compareMode === 'before' ? (
          <Eye className="w-3.5 h-3.5" />
        ) : (
          <Square className="w-3.5 h-3.5 fill-current" />
        )}
        <span>{compareMode === 'before' ? '原图' : '按住原图'}</span>
      </button>
    </div>
  ),
);
