import { Droplet, Eraser, Stamp } from 'lucide-react';
import { editorActions } from '../../../store/editorStore';
import type { CanvasToolMode } from '../../../types/editor';
import type { CanvasViewportProps } from '../viewportProps';
import { LiquifyPanel } from './LiquifyPanel';
import { RepairPanel } from './RepairPanel';

type ManualToolsProps = React.ComponentProps<typeof RepairPanel> & Pick<CanvasViewportProps, 'onLiquifyAction'> & {
  canvasTool: CanvasToolMode;
};

const tools = [
  { id: 'liquify', label: '液化', icon: Droplet, title: '手动液化' },
  { id: 'remove', label: '修复', icon: Eraser, title: '污点修复 / 修补画笔' },
  { id: 'stamp', label: '图章', icon: Stamp, title: '仿制图章' },
] as const;

export function ManualTools({ canvasTool, onLiquifyAction, ...repair }: ManualToolsProps) {
  const { onCanvasToolChange, editorUi } = repair;
  const active = canvasTool === 'remove' && editorUi.repairMode === 'stamp' ? 'stamp' : canvasTool;
  return (
    <aside aria-label="手动工具" className={active === 'none'
      ? 'absolute top-3 left-3 z-20'
      : 'w-[252px] shrink-0 flex flex-col min-h-0 border-r border-pm-border bg-pm-surface-2'}>
      <div className={`grid grid-cols-3 gap-1 p-1 shrink-0 ${active === 'none'
        ? 'rounded-lg border border-pm-border bg-pm-surface-2/95 shadow-lg backdrop-blur'
        : 'm-2 rounded-lg bg-pm-surface-1'}`}>
        {tools.map(({ id, label, icon: Icon, title }) => (
          <button
            key={id}
            type="button"
            title={title}
            aria-pressed={active === id}
            onClick={() => {
              if (active === id) return onCanvasToolChange('none');
              if (id === 'stamp') editorActions.updateEditorUi({ repairMode: 'stamp' });
              if (id === 'remove' && editorUi.repairMode === 'stamp') editorActions.updateEditorUi({ repairMode: 'spot' });
              onCanvasToolChange(id === 'stamp' ? 'remove' : id);
            }}
            className={`h-8 px-2.5 rounded-md flex items-center justify-center gap-1.5 text-xs font-medium transition-colors ${
              active === id ? 'bg-pm-accent text-white shadow-sm' : 'text-pm-text-2 hover:bg-pm-hover hover:text-pm-text-1'
            }`}
          >
            <Icon className="size-4" />
            {label}
          </button>
        ))}
      </div>
      {canvasTool === 'liquify' && (
        <LiquifyPanel editorUi={editorUi} onCanvasToolChange={onCanvasToolChange} onLiquifyAction={onLiquifyAction} />
      )}
      {canvasTool === 'remove' && <RepairPanel key={editorUi.repairMode} {...repair} />}
    </aside>
  );
}
