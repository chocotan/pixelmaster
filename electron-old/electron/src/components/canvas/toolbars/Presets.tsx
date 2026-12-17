import React, { useState } from 'react';
import { ChevronLeft, ChevronRight, MoreHorizontal, Plus, Trash2 } from 'lucide-react';
import type { PresetItem } from '../../../types/editor';
import type { CanvasViewportProps } from '../viewportProps';

interface TopRightPresetsProps extends Pick<CanvasViewportProps, 'onApplyPreset' | 'onSavePreset' | 'onDeletePreset'> {
  presets: PresetItem[];
  onClearHover?: () => void;
}

export const TopRightPresets: React.FC<TopRightPresetsProps> = React.memo(
  ({ presets, onApplyPreset, onSavePreset, onDeletePreset, onClearHover }) => {
    const [presetOpen, setPresetOpen] = useState(false);
    const [presetName, setPresetName] = useState('');

    return (
      <div
        onMouseDown={(e) => e.stopPropagation()}
        onMouseMove={(e) => {
          onClearHover?.();
          e.stopPropagation();
        }}
        onWheel={(e) => e.stopPropagation()}
        className="absolute top-3 right-3 z-20 flex flex-col items-end"
      >
        <div className="h-8 px-2.5 rounded-md bg-pm-surface-2/95 border border-pm-border flex items-center gap-3 text-xs text-pm-text-1 shadow-lg">
          <button
            type="button"
            onClick={() => setPresetOpen((v) => !v)}
            className="hover:text-pm-accent font-medium"
          >
            预设
          </button>
          <button
            type="button"
            onClick={() => setPresetOpen((v) => !v)}
            className="text-pm-text-3 hover:text-pm-text-1"
            title="管理预设"
          >
            <MoreHorizontal className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setPresetOpen((v) => !v)}
            className="text-pm-text-3 hover:text-pm-text-1"
            title={presetOpen ? '收起预设面板' : '展开预设面板'}
          >
            {presetOpen ? (
              <ChevronRight className="w-3.5 h-3.5" />
            ) : (
              <ChevronLeft className="w-3.5 h-3.5" />
            )}
          </button>
        </div>

        {presetOpen && (
          <div className="mt-1.5 w-60 rounded-lg bg-pm-surface-2/95 border border-pm-border shadow-2xl p-2.5 space-y-2.5 backdrop-blur">
            <form
              className="flex gap-1"
              onSubmit={(e) => {
                e.preventDefault();
                if (!presetName.trim()) return;
                onSavePreset(presetName.trim());
                setPresetName('');
              }}
            >
              <input
                type="text"
                value={presetName}
                onChange={(e) => setPresetName(e.target.value)}
                placeholder="新预设名称..."
                className="flex-1 min-w-0 bg-pm-surface-0 border border-pm-border focus:border-pm-accent rounded px-2 py-1 text-xs outline-none text-pm-text-1"
              />
              <button
                type="submit"
                className="px-2 py-1 rounded bg-pm-accent hover:bg-pm-accent-hover text-white text-xs font-medium flex items-center gap-0.5 shrink-0"
              >
                <Plus className="w-3 h-3" />
                <span>保存</span>
              </button>
            </form>

            <div className="max-h-56 overflow-y-auto space-y-1">
              {presets.length === 0 ? (
                <div className="text-[11px] text-pm-text-muted text-center py-4">
                  暂无本地预设，可输入名称保存当前参数
                </div>
              ) : (
                presets.map((preset) => (
                  <div
                    key={preset.path}
                    className="flex items-center justify-between gap-1 bg-pm-surface-1 border border-pm-border hover:border-pm-accent/70 rounded px-2 py-1.5"
                  >
                    <button
                      type="button"
                      onClick={() => onApplyPreset(preset.path)}
                      className="flex-1 text-left text-xs text-pm-text-1 hover:text-pm-accent truncate"
                    >
                      {preset.name}
                    </button>
                    <button
                      type="button"
                      onClick={() => onDeletePreset(preset.path)}
                      className="text-pm-text-muted hover:text-pm-accent p-0.5"
                      title="删除预设"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>
        )}
      </div>
    );
  },
);
