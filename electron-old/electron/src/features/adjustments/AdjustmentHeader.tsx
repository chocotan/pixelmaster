import { Layers } from 'lucide-react';
import { HistogramPanel } from '../../components/HistogramPanel';
import type { AdjustSubMode, RenderFrame } from '../../types/editor';
import type { MaskPanelProps } from '../masks/panelTypes';

export interface HeaderProps extends Pick<MaskPanelProps, 'customMaskUi' | 'onUpdateCustomMaskUi'> {
  frame: RenderFrame | null;
  globalHist?: MaskPanelProps['originalHist'];
  subMode: AdjustSubMode;
  onSubModeChange: (mode: AdjustSubMode) => void;
}

export function AdjustmentHeader({
  frame, globalHist, subMode, customMaskUi, onSubModeChange, onUpdateCustomMaskUi, totalMasks,
}: HeaderProps & { totalMasks: number }) {
  return (
    <div className="p-3 space-y-2.5 border-b border-pm-border">
      <div className="flex items-center justify-between">
        <h2 className="text-xs font-semibold text-pm-text-1">图像调整</h2>
        {frame && (
          <span className="text-[10px] font-mono text-pm-text-muted">{(frame.timings?.totalNativeMs ?? frame.gpuMs).toFixed(1)} ms</span>
        )}
      </div>

      <HistogramPanel
        histR={globalHist?.histR ?? frame?.histR ?? []}
        histG={globalHist?.histG ?? frame?.histG ?? []}
        histB={globalHist?.histB ?? frame?.histB ?? []}
        histLuma={globalHist?.histLuma ?? frame?.histLuma ?? []}
      />

      <div className="flex items-center gap-1.5">
        <div className="flex-1 grid grid-cols-2 bg-pm-stage border border-pm-border rounded p-0.5">
          {(['full', 'local'] as const).map((mode) => (
            <button
              key={mode}
              type="button"
              aria-pressed={subMode === mode}
              onClick={() => onSubModeChange(mode)}
              className={`py-1 rounded text-[11px] transition ${
                subMode === mode ? 'bg-pm-surface-3 text-pm-text-1 font-medium shadow-sm' : 'text-pm-text-3 hover:text-pm-text-1'
              }`}
            >
              {mode === 'full' ? '全图调色' : '局部调色'}
            </button>
          ))}
        </div>
        <button
          type="button"
          onClick={() => {
            if (subMode !== 'local') onSubModeChange('local');
            onUpdateCustomMaskUi((p) => ({ ...p, layersViewOpen: !p.layersViewOpen }), false);
          }}
          title="蒙版列表"
          className={`relative w-7 h-7 rounded border flex items-center justify-center transition ${
            subMode === 'local' && customMaskUi.layersViewOpen
              ? 'border-pm-accent bg-pm-accent-soft text-pm-accent'
              : 'border-pm-border bg-pm-surface-1 text-pm-text-3 hover:text-pm-text-1'
          }`}
        >
          <Layers className="w-3.5 h-3.5" />
          {totalMasks > 0 && (
            <span className="absolute -top-1.5 -right-1.5 min-w-[14px] h-[14px] px-0.5 rounded-full bg-pm-accent text-[9px] leading-[14px] text-white font-semibold text-center">
              {totalMasks}
            </span>
          )}
        </button>
      </div>
    </div>
  );
}
