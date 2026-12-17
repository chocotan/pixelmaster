import React, { useState } from 'react';
import { Image as ImageIcon, Sparkles, Plus, Trash2 } from 'lucide-react';
import type { LoadedPhotoInfo, PhotoRecord, PresetItem } from '../types/editor';
import { pathBasename } from '../utils/platform';

interface LeftSidebarProps {
  photos: PhotoRecord[];
  activeIndex: number;
  thumbnails: Record<string, string>;
  activeMeta: LoadedPhotoInfo | null;
  presets: PresetItem[];
  onSelectPhoto: (index: number) => void;
  onAddPhotos: () => void;
  onApplyPreset: (presetPath: string) => void;
  onSavePreset: (name: string) => void;
  onDeletePreset: (presetPath: string) => void;
}

export const LeftSidebar: React.FC<LeftSidebarProps> = ({
  photos,
  activeIndex,
  thumbnails,
  activeMeta,
  presets,
  onSelectPhoto,
  onAddPhotos,
  onApplyPreset,
  onSavePreset,
  onDeletePreset,
}) => {
  const [section, setSection] = useState<'gallery' | 'presets'>('gallery');
  const [presetName, setPresetName] = useState('');

  return (
    <aside className="w-60 bg-pm-surface-1 border-r border-pm-border flex flex-col shrink-0 select-none">
      <div className="grid grid-cols-2 border-b border-pm-border text-xs font-medium">
        <button
          type="button"
          onClick={() => setSection('gallery')}
          className={`py-2.5 flex items-center justify-center gap-1.5 border-b-2 transition ${
            section === 'gallery'
              ? 'border-pm-accent text-pm-accent bg-pm-surface-2'
              : 'border-transparent text-pm-text-3 hover:text-pm-text-1'
          }`}
        >
          <ImageIcon className="w-3.5 h-3.5" />
          <span>胶片库 ({photos.length})</span>
        </button>
        <button
          type="button"
          onClick={() => setSection('presets')}
          className={`py-2.5 flex items-center justify-center gap-1.5 border-b-2 transition ${
            section === 'presets'
              ? 'border-pm-accent text-pm-accent bg-pm-surface-2'
              : 'border-transparent text-pm-text-3 hover:text-pm-text-1'
          }`}
        >
          <Sparkles className="w-3.5 h-3.5" />
          <span>预设 ({presets.length})</span>
        </button>
      </div>

      {section === 'gallery' ? (
        <div className="flex-1 overflow-y-auto p-2.5 space-y-2">
          <button
            type="button"
            onClick={onAddPhotos}
            className="w-full py-1.5 rounded border border-dashed border-pm-border-strong hover:border-pm-accent text-xs text-pm-text-2 hover:text-pm-accent flex items-center justify-center gap-1 transition"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>导入照片到工作区</span>
          </button>

          <div className="space-y-1.5">
            {photos.map((photo, idx) => {
              const active = idx === activeIndex;
              const name = pathBasename(photo.path);
              const thumb = thumbnails[photo.path];
              return (
                <button
                  key={photo.path}
                  type="button"
                  onClick={() => onSelectPhoto(idx)}
                  className={`w-full text-left rounded-lg overflow-hidden border transition ${
                    active
                      ? 'border-pm-accent bg-pm-surface-3'
                      : 'border-pm-border bg-pm-surface-2 hover:border-pm-border-strong'
                  }`}
                >
                  <div className="h-28 bg-pm-surface-0 flex items-center justify-center overflow-hidden">
                    {thumb ? (
                      <img src={thumb} alt={name} className="w-full h-full object-cover" />
                    ) : (
                      <ImageIcon className="w-6 h-6 text-pm-text-muted" />
                    )}
                  </div>
                  <div className="px-2 py-1.5 flex items-center justify-between gap-1">
                    <span className="text-[11px] text-pm-text-1 truncate">{name}</span>
                    {active && <span className="w-1.5 h-1.5 rounded-full bg-pm-accent shrink-0" />}
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      ) : (
        <div className="flex-1 overflow-y-auto p-2.5 space-y-2.5">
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
              placeholder="输入新预设名称..."
              className="flex-1 min-w-0 bg-pm-stage border border-pm-border-strong focus:border-pm-accent rounded px-2 py-1 text-xs outline-none"
            />
            <button
              type="submit"
              className="px-2.5 py-1 rounded bg-pm-accent hover:bg-pm-accent-hover text-white text-xs font-medium shrink-0"
            >
              保存
            </button>
          </form>

          <div className="space-y-1.5">
            {presets.length === 0 ? (
              <div className="text-[11px] text-pm-text-muted text-center py-8">
                暂无预设，可保存当前全部调色与曲线配置
              </div>
            ) : (
              presets.map((preset) => (
                <div
                  key={preset.path}
                  className="flex items-center justify-between gap-1 bg-pm-surface-2 border border-pm-border hover:border-pm-accent/70 rounded px-2 py-1.5"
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
                    className="text-pm-text-muted hover:text-[#E06C6A] p-0.5"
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

      {activeMeta && (
        <div className="border-t border-pm-border p-2.5 text-[10px] text-pm-text-3 space-y-0.5 bg-pm-surface-1">
          <div className="text-pm-text-1 font-medium truncate">{activeMeta.format}</div>
          <div className="font-mono">
            {activeMeta.width} × {activeMeta.height}
          </div>
          <div className="truncate">
            {[activeMeta.focal, activeMeta.aperture, activeMeta.shutter, activeMeta.iso ? `ISO ${activeMeta.iso}` : '']
              .filter(Boolean)
              .join(' · ')}
          </div>
          {activeMeta.lens && <div className="truncate text-pm-text-muted">{activeMeta.lens}</div>}
        </div>
      )}
    </aside>
  );
};
