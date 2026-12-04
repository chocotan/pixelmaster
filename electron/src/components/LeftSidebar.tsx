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
    <aside className="w-60 bg-[#17171C] border-r border-[#2B2B35] flex flex-col shrink-0 select-none">
      <div className="grid grid-cols-2 border-b border-[#2B2B35] text-xs font-medium">
        <button
          type="button"
          onClick={() => setSection('gallery')}
          className={`py-2.5 flex items-center justify-center gap-1.5 border-b-2 transition ${
            section === 'gallery'
              ? 'border-[#FFDD4C] text-[#FFDD4C] bg-[#1E1E25]'
              : 'border-transparent text-[#8B8B98] hover:text-[#ECECEF]'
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
              ? 'border-[#FFDD4C] text-[#FFDD4C] bg-[#1E1E25]'
              : 'border-transparent text-[#8B8B98] hover:text-[#ECECEF]'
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
            className="w-full py-1.5 rounded border border-dashed border-[#3B3B48] hover:border-[#FFDD4C] text-xs text-[#A2A2AD] hover:text-[#FFDD4C] flex items-center justify-center gap-1 transition"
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
                      ? 'border-[#FFDD4C] bg-[#24242D]'
                      : 'border-[#272731] bg-[#1C1C22] hover:border-[#3D3D4D]'
                  }`}
                >
                  <div className="h-28 bg-[#111114] flex items-center justify-center overflow-hidden">
                    {thumb ? (
                      <img src={thumb} alt={name} className="w-full h-full object-cover" />
                    ) : (
                      <ImageIcon className="w-6 h-6 text-[#40404E]" />
                    )}
                  </div>
                  <div className="px-2 py-1.5 flex items-center justify-between gap-1">
                    <span className="text-[11px] text-[#ECECEF] truncate">{name}</span>
                    {active && <span className="w-1.5 h-1.5 rounded-full bg-[#FFDD4C] shrink-0" />}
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
              className="flex-1 min-w-0 bg-[#121215] border border-[#2F2F3B] focus:border-[#FFDD4C] rounded px-2 py-1 text-xs outline-none"
            />
            <button
              type="submit"
              className="px-2.5 py-1 rounded bg-[#FFDD4C] text-[#141418] text-xs font-medium shrink-0"
            >
              保存
            </button>
          </form>

          <div className="space-y-1.5">
            {presets.length === 0 ? (
              <div className="text-[11px] text-[#686873] text-center py-8">
                暂无预设，可保存当前全部调色与曲线配置
              </div>
            ) : (
              presets.map((preset) => (
                <div
                  key={preset.path}
                  className="flex items-center justify-between gap-1 bg-[#1D1D24] border border-[#2B2B36] hover:border-[#FFDD4C]/70 rounded px-2 py-1.5"
                >
                  <button
                    type="button"
                    onClick={() => onApplyPreset(preset.path)}
                    className="flex-1 text-left text-xs text-[#ECECEF] hover:text-[#FFDD4C] truncate"
                  >
                    {preset.name}
                  </button>
                  <button
                    type="button"
                    onClick={() => onDeletePreset(preset.path)}
                    className="text-[#686873] hover:text-[#E06C6A] p-0.5"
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
        <div className="border-t border-[#2B2B35] p-2.5 text-[10px] text-[#8B8B98] space-y-0.5 bg-[#141418]">
          <div className="text-[#D2D2DA] font-medium truncate">{activeMeta.format}</div>
          <div className="font-mono">
            {activeMeta.width} × {activeMeta.height}
          </div>
          <div className="truncate">
            {[activeMeta.focal, activeMeta.aperture, activeMeta.shutter, activeMeta.iso ? `ISO ${activeMeta.iso}` : '']
              .filter(Boolean)
              .join(' · ')}
          </div>
          {activeMeta.lens && <div className="truncate text-[#686873]">{activeMeta.lens}</div>}
        </div>
      )}
    </aside>
  );
};
