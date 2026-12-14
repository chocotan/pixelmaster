import React from 'react';
import { ChevronDown, ChevronRight, Eraser, RotateCcw, Settings } from 'lucide-react';

interface AccordionSectionProps {
  title: string;
  open: boolean;
  onToggle: () => void;
  onReset?: () => void;
  badge?: string;
  rightSlot?: React.ReactNode;
  children: React.ReactNode;
}

export const AccordionSection: React.FC<AccordionSectionProps> = ({
  title,
  open,
  onToggle,
  onReset,
  badge,
  rightSlot,
  children,
}) => {
  return (
    <section data-acceptance-section={title} data-acceptance-open={open} className="border-b border-pm-border">
      <div
        onClick={onToggle}
        className="flex items-center justify-between px-3 py-2.5 cursor-pointer hover:bg-pm-surface-3 select-none transition-colors"
      >
        <div className="flex items-center gap-1.5 min-w-0">
          {open ? (
            <ChevronDown className="w-3.5 h-3.5 text-pm-text-3 shrink-0" />
          ) : (
            <ChevronRight className="w-3.5 h-3.5 text-pm-text-3 shrink-0" />
          )}
          <span className="text-[12px] font-medium text-pm-text-1 truncate">{title}</span>
          {badge && (
            <span className="px-1 py-[1px] text-[9px] leading-none rounded-[3px] border border-pm-border-strong text-pm-text-2 bg-pm-surface-1 shrink-0">
              {badge}
            </span>
          )}
        </div>
        <div className="flex items-center gap-1.5 shrink-0" onClick={(e) => e.stopPropagation()}>
          {rightSlot}
          {onReset && (
            <button
              type="button"
              onClick={onReset}
              title={`重置${title}`}
              className="text-pm-text-muted hover:text-pm-accent p-1 rounded transition-colors"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>
      {open && <div className="px-3 pb-3 pt-0.5 space-y-1">{children}</div>}
    </section>
  );
};

interface BottomPresetBarProps {
  hasPhoto: boolean;
  onSavePreset: (name: string) => void;
  onSyncSelected?: () => void;
}

export const BottomPresetBar: React.FC<BottomPresetBarProps> = ({
  hasPhoto,
  onSavePreset,
  onSyncSelected,
}) => {
  const [saving, setSaving] = React.useState(false);
  const [name, setName] = React.useState('');

  return (
    <div className="border-t border-pm-border bg-pm-surface-2 px-3 py-2 shrink-0 select-none">
      {saving ? (
        <form
          className="flex items-center gap-1.5"
          onSubmit={(e) => {
            e.preventDefault();
            if (!name.trim()) return;
            onSavePreset(name.trim());
            setName('');
            setSaving(false);
          }}
        >
          <input
            type="text"
            autoFocus
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="输入预设名称..."
            className="flex-1 min-w-0 h-7 bg-pm-surface-0 border border-pm-accent rounded px-2 text-xs text-pm-text-1 outline-none"
          />
          <button
            type="submit"
            className="h-7 px-2.5 rounded bg-pm-accent text-white text-[11px] font-medium"
          >
            确定
          </button>
          <button
            type="button"
            onClick={() => setSaving(false)}
            className="h-7 px-2 rounded bg-pm-surface-3 text-pm-text-2 text-[11px]"
          >
            取消
          </button>
        </form>
      ) : (
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={!hasPhoto}
            onClick={() => setSaving(true)}
            className="h-7 px-3 rounded bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 border border-pm-border-strong text-[11px] text-pm-text-1 transition shrink-0"
          >
            保存预设
          </button>
          <button
            type="button"
            disabled={!hasPhoto}
            onClick={onSyncSelected}
            title="同步当前参数到同项目照片"
            className="flex-1 h-7 px-2.5 rounded bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 border border-pm-border-strong text-[11px] text-pm-text-1 truncate transition"
          >
            同步到选中照片
          </button>
          <button
            type="button"
            disabled={!hasPhoto}
            onClick={onSyncSelected}
            title="同步选项"
            className="w-7 h-7 rounded bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 border border-pm-border-strong text-pm-text-2 hover:text-pm-text-1 flex items-center justify-center shrink-0"
          >
            <Settings className="w-3.5 h-3.5" />
          </button>
        </div>
      )}
    </div>
  );
};

export const ClearSectionIcon: React.FC<{ onClick: () => void; title?: string }> = ({
  onClick,
  title = '重置本模块',
}) => (
  <button
    type="button"
    onClick={onClick}
    title={title}
    className="text-pm-text-muted hover:text-pm-accent p-1 rounded transition-colors"
  >
    <Eraser className="w-3.5 h-3.5" />
  </button>
);
