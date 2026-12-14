import { Droplet, Eraser } from 'lucide-react';
import type { CanvasToolMode } from '../../../types/editor';
import type { CanvasViewportProps } from '../viewportProps';
import { LiquifyPanel } from './LiquifyPanel';
import { RepairPanel } from './RepairPanel';

type ManualToolsProps = React.ComponentProps<typeof RepairPanel> & Pick<CanvasViewportProps, 'onLiquifyAction'> & {
  canvasTool: CanvasToolMode;
  onClearHover?: () => void;
};

export function ManualTools({ canvasTool, onLiquifyAction, onClearHover, ...repair }: ManualToolsProps) {
  const { onCanvasToolChange, editorUi } = repair;
  return (
    <div
      onMouseDown={(e) => e.stopPropagation()}
      onMouseMove={(e) => {
        onClearHover?.();
        e.stopPropagation();
      }}
      onWheel={(e) => e.stopPropagation()}
      className="absolute top-3 left-3 bottom-14 z-20 flex flex-col items-start gap-2 pointer-events-none"
    >
      <div
        className="pointer-events-auto flex items-center bg-pm-surface-2/95 border border-pm-border rounded-lg p-1 gap-1 shadow-lg backdrop-blur"
      >
        <button
          type="button"
          onClick={() => onCanvasToolChange(canvasTool === 'liquify' ? 'none' : 'liquify')}
          title="手动液化 (支持推拉 / 向左推 / 重建 / 平滑 / 冻结)"
          className={`h-8 px-3 rounded-md flex items-center justify-center gap-1.5 text-xs font-medium transition ${
            canvasTool === 'liquify'
              ? 'bg-pm-accent text-white shadow-sm'
              : 'text-pm-text-2 hover:bg-pm-hover hover:text-pm-text-1'
          }`}
        >
          <Droplet className="w-4 h-4" />
          <span>液化</span>
        </button>
        <div className="w-px h-5 bg-pm-hover" />
        <button
          type="button"
          onClick={() => onCanvasToolChange(canvasTool === 'remove' ? 'none' : 'remove')}
          title="污点消除 / 修补画笔 / 仿制图章"
          className={`h-8 px-3 rounded-md flex items-center justify-center gap-1.5 text-xs font-medium transition ${
            canvasTool === 'remove'
              ? 'bg-pm-accent text-white shadow-sm'
              : 'text-pm-text-2 hover:bg-pm-hover hover:text-pm-text-1'
          }`}
        >
          <Eraser className="w-4 h-4" />
          <span>修补 / 图章</span>
        </button>
      </div>
      {canvasTool === 'liquify' && (
        <LiquifyPanel editorUi={editorUi} onCanvasToolChange={onCanvasToolChange} onLiquifyAction={onLiquifyAction} />
      )}
      {canvasTool === 'remove' && <RepairPanel {...repair} />}
    </div>
  );
}
