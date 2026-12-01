import React, { useMemo, useRef, useState } from 'react';
import {
  ArrowUpDown,
  ChevronDown,
  ChevronUp,
  Filter,
  FolderOpen,
  Image as ImageIcon,
  ImagePlus,
  Plus,
  Star,
  X,
} from 'lucide-react';
import type { LoadedPhotoInfo, PhotoMetaState, PhotoPickFlag, PhotoRecord } from '../types/editor';

interface BottomFilmstripProps {
  photos: PhotoRecord[];
  activeIndex: number;
  thumbnails: Record<string, string>;
  activeMeta: LoadedPhotoInfo | null;
  photoMetaMap: Record<string, PhotoMetaState>;
  onSelectPhoto: (idx: number) => void;
  onAddPhotos: () => void;
  onAddFolder: () => void;
  onRemovePhoto: (idx: number) => void;
  onSetPhotoMeta: (photoPath: string, patch: Partial<PhotoMetaState>) => void;
}

const FLAG_LABELS: Record<PhotoPickFlag, { text: string; color: string }> = {
  pending: { text: '待定', color: '#E5A93B' },
  picked: { text: '入选', color: '#4EC978' },
  rejected: { text: '淘汰', color: '#EE2B5B' },
};

export const BottomFilmstrip: React.FC<BottomFilmstripProps> = React.memo(({
  photos,
  activeIndex,
  thumbnails,
  activeMeta,
  photoMetaMap,
  onSelectPhoto,
  onAddPhotos,
  onAddFolder,
  onRemovePhoto,
  onSetPhotoMeta,
}) => {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const [importMenuOpen, setImportMenuOpen] = useState(false);
  const [filterMode, setFilterMode] = useState<'all' | 'starred' | PhotoPickFlag>('all');
  const [sortMode, setSortMode] = useState<'order' | 'name' | 'rating'>('name');
  const [filterMenuOpen, setFilterMenuOpen] = useState(false);
  const [sortMenuOpen, setSortMenuOpen] = useState(false);
  const [flagMenuOpen, setFlagMenuOpen] = useState(false);
  const [collapsed, setCollapsed] = useState(false);

  const activePhoto = photos[activeIndex] ?? null;
  const activeMetaState: PhotoMetaState = activePhoto
    ? photoMetaMap[activePhoto.path] ?? { rating: 0, flag: 'pending' }
    : { rating: 0, flag: 'pending' };

  const visibleIndices = useMemo(() => {
    const items = photos.map((p, idx) => ({
      idx,
      photo: p,
      name: p.path.split('/').pop() ?? p.path,
      meta: photoMetaMap[p.path] ?? { rating: 0, flag: 'pending' as PhotoPickFlag },
    }));
    const filtered = items.filter((item) => {
      if (filterMode === 'all') return true;
      if (filterMode === 'starred') return item.meta.rating > 0;
      return item.meta.flag === filterMode;
    });
    if (sortMode === 'name') {
      filtered.sort((a, b) => a.name.localeCompare(b.name));
    } else if (sortMode === 'rating') {
      filtered.sort((a, b) => b.meta.rating - a.meta.rating);
    }
    return filtered;
  }, [photos, photoMetaMap, filterMode, sortMode]);

  const activeName = activePhoto ? activePhoto.path.split('/').pop() ?? activePhoto.path : '';
  const activeFlag = FLAG_LABELS[activeMetaState.flag];

  return (
    <footer className="bg-[#18181A] border-t border-[#252529] shrink-0 select-none flex flex-col relative z-20">
      {/* Toolbar Row */}
      <div className="h-8 border-b border-[#232328] px-3 flex items-center justify-between gap-2 text-[11px] text-[#A6A6B2]">
        <div className="flex items-center gap-1.5">
          {/* + Import Choice Popover */}
          <div className="relative">
            <button
              type="button"
              onClick={() => setImportMenuOpen((v) => !v)}
              title="添加图片或文件夹"
              className={`h-5 w-6 rounded flex items-center justify-center border transition ${
                importMenuOpen
                  ? 'bg-[#2C2C33] border-[#EE2B5B] text-white'
                  : 'bg-[#242429] hover:bg-[#2E2E35] border-[#303038] text-[#D8D8E0]'
              }`}
            >
              <Plus className="w-3.5 h-3.5" />
            </button>

            {importMenuOpen && (
              <div
                className="absolute left-0 bottom-7 w-36 rounded-lg bg-[#232328] border border-[#34343E] shadow-2xl py-1 z-50"
                onMouseLeave={() => setImportMenuOpen(false)}
              >
                <button
                  type="button"
                  onClick={() => {
                    setImportMenuOpen(false);
                    onAddPhotos();
                  }}
                  className="w-full px-3 py-2 text-left text-xs text-[#ECECEF] hover:bg-[#303038] flex items-center gap-2"
                >
                  <ImagePlus className="w-3.5 h-3.5 text-[#EE2B5B]" />
                  <span>导入图片</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setImportMenuOpen(false);
                    onAddFolder();
                  }}
                  className="w-full px-3 py-2 text-left text-xs text-[#ECECEF] hover:bg-[#303038] flex items-center gap-2"
                >
                  <FolderOpen className="w-3.5 h-3.5 text-[#E5A93B]" />
                  <span>导入文件夹</span>
                </button>
              </div>
            )}
          </div>

          {/* Filter pill */}
          <div className="relative">
            <button
              type="button"
              onClick={() => setFilterMenuOpen((v) => !v)}
              className="h-5 px-2 rounded bg-[#242429] hover:bg-[#2E2E35] border border-[#303038] flex items-center gap-1 text-[11px] text-[#D2D2DA]"
            >
              <Filter className="w-2.5 h-2.5 text-[#8E8E98]" />
              <span>
                {filterMode === 'all'
                  ? '所有'
                  : filterMode === 'starred'
                    ? '已星标'
                    : FLAG_LABELS[filterMode].text}
              </span>
            </button>
            {filterMenuOpen && (
              <div
                className="absolute left-0 bottom-6 w-24 rounded bg-[#222226] border border-[#32323A] shadow-xl py-1 z-50"
                onMouseLeave={() => setFilterMenuOpen(false)}
              >
                {(
                  [
                    { id: 'all', label: '所有' },
                    { id: 'starred', label: '已星标' },
                    { id: 'picked', label: '入选' },
                    { id: 'pending', label: '待定' },
                    { id: 'rejected', label: '淘汰' },
                  ] as const
                ).map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => {
                      setFilterMode(opt.id);
                      setFilterMenuOpen(false);
                    }}
                    className={`w-full px-2.5 py-1 text-left text-[11px] hover:bg-[#2E2E35] ${
                      filterMode === opt.id ? 'text-[#EE2B5B]' : 'text-[#D2D2DA]'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Sort pill */}
          <div className="relative">
            <button
              type="button"
              onClick={() => setSortMenuOpen((v) => !v)}
              className="h-5 px-2 rounded bg-[#242429] hover:bg-[#2E2E35] border border-[#303038] flex items-center gap-1 text-[11px] text-[#D2D2DA]"
            >
              <ArrowUpDown className="w-2.5 h-2.5 text-[#8E8E98]" />
              <span>
                {sortMode === 'name' ? '文件名' : sortMode === 'rating' ? '评分' : '导入顺序'}
              </span>
            </button>
            {sortMenuOpen && (
              <div
                className="absolute left-0 bottom-6 w-24 rounded bg-[#222226] border border-[#32323A] shadow-xl py-1 z-50"
                onMouseLeave={() => setSortMenuOpen(false)}
              >
                {(
                  [
                    { id: 'name', label: '文件名' },
                    { id: 'order', label: '导入顺序' },
                    { id: 'rating', label: '评分' },
                  ] as const
                ).map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => {
                      setSortMode(opt.id);
                      setSortMenuOpen(false);
                    }}
                    className={`w-full px-2.5 py-1 text-left text-[11px] hover:bg-[#2E2E35] ${
                      sortMode === opt.id ? 'text-[#EE2B5B]' : 'text-[#D2D2DA]'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            )}
          </div>

          <span className="text-[11px] text-[#7E7E88] pl-1">
            已选 {activeIndex >= 0 ? 1 : 0} 张 / 总数{photos.length}张
          </span>
        </div>

        {/* Center 5-star rating */}
        <div className="flex items-center gap-0.5">
          {[1, 2, 3, 4, 5].map((star) => {
            const filled = star <= activeMetaState.rating;
            return (
              <button
                key={star}
                type="button"
                disabled={!activePhoto}
                onClick={() =>
                  activePhoto &&
                  onSetPhotoMeta(activePhoto.path, {
                    rating: activeMetaState.rating === star ? 0 : star,
                  })
                }
                className="p-0.5 disabled:opacity-30 hover:scale-110 transition-transform"
                title={`评分 ${star} 星`}
              >
                <Star
                  className={`w-3.5 h-3.5 ${
                    filled ? 'fill-[#E5A93B] text-[#E5A93B]' : 'text-[#555560]'
                  }`}
                />
              </button>
            );
          })}
        </div>

        {/* Right: Filename + 选片 flag + EXIF + collapse */}
        <div className="flex items-center gap-2 min-w-0">
          {activeMeta && (
            <span className="text-[10px] text-[#6E6E78] hidden xl:inline font-mono">
              {activeMeta.width}×{activeMeta.height}
              {activeMeta.iso ? ` · ISO ${activeMeta.iso}` : ''}
            </span>
          )}

          {activeName && (
            <span className="text-[11px] text-[#A6A6B2] truncate max-w-[150px]" title={activeName}>
              {activeName}
            </span>
          )}

          {activePhoto && (
            <div className="relative">
              <button
                type="button"
                onClick={() => setFlagMenuOpen((v) => !v)}
                className="h-5 px-2 rounded bg-[#222226] hover:bg-[#2B2B31] border border-[#303038] flex items-center gap-1 text-[10px]"
              >
                <span className="text-[#8E8E98]">选片</span>
                <span style={{ color: activeFlag.color }}>{activeFlag.text}</span>
              </button>
              {flagMenuOpen && (
                <div
                  className="absolute right-0 bottom-6 w-20 rounded bg-[#222226] border border-[#32323A] shadow-xl py-1 z-50"
                  onMouseLeave={() => setFlagMenuOpen(false)}
                >
                  {(['pending', 'picked', 'rejected'] as PhotoPickFlag[]).map((f) => (
                    <button
                      key={f}
                      type="button"
                      onClick={() => {
                        onSetPhotoMeta(activePhoto.path, { flag: f });
                        setFlagMenuOpen(false);
                      }}
                      className="w-full px-2.5 py-1 text-left text-[11px] hover:bg-[#2E2E35]"
                      style={{ color: FLAG_LABELS[f].color }}
                    >
                      {FLAG_LABELS[f].text}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}

          <button
            type="button"
            onClick={() => setCollapsed((v) => !v)}
            title={collapsed ? '展开底部缩略图栏' : '收起底部缩略图栏'}
            className="w-5 h-5 rounded hover:bg-[#26262C] flex items-center justify-center text-[#8E8E98] hover:text-white"
          >
            {collapsed ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>

      {/* Thumbnail Strip */}
      {!collapsed && (
        <div
          ref={scrollRef}
          onWheel={(e) => {
            if (!scrollRef.current || Math.abs(e.deltaY) <= Math.abs(e.deltaX)) return;
            scrollRef.current.scrollLeft += e.deltaY;
          }}
          className="h-[82px] px-3 flex items-center gap-2 overflow-x-auto overflow-y-hidden"
        >
          {visibleIndices.length === 0 ? (
            <div className="flex items-center gap-2 text-xs text-[#6C6C76]">
              <span>
                {photos.length === 0
                  ? '暂无照片，点击左侧「+」按钮导入图片或文件夹'
                  : '当前筛选条件下无匹配照片'}
              </span>
            </div>
          ) : (
            visibleIndices.map(({ idx, photo, name }, orderIdx) => {
              const thumb = thumbnails[photo.path];
              const active = idx === activeIndex;
              return (
                <div
                  key={photo.path}
                  className={`group relative w-[64px] h-[64px] shrink-0 rounded overflow-hidden border-2 transition ${
                    active
                      ? 'border-[#EE2B5B]'
                      : 'border-transparent hover:border-[#4A4A54]'
                  } bg-[#111113]`}
                >
                  <button
                    type="button"
                    onClick={() => onSelectPhoto(idx)}
                    title={name}
                    className="w-full h-full flex items-center justify-center overflow-hidden"
                  >
                    {thumb ? (
                      <img src={thumb} alt={name} className="w-full h-full object-cover" />
                    ) : (
                      <ImageIcon className="w-5 h-5 text-[#40404E]" />
                    )}
                  </button>
                  <span className="absolute bottom-0.5 left-1 text-[10px] font-mono text-white/90 drop-shadow">
                    {orderIdx + 1}
                  </span>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onRemovePhoto(idx);
                    }}
                    title="移除照片"
                    className="opacity-0 group-hover:opacity-100 absolute top-0.5 right-0.5 w-4 h-4 rounded-full bg-black/80 hover:bg-[#EE2B5B] text-white flex items-center justify-center transition"
                  >
                    <X className="w-2.5 h-2.5" />
                  </button>
                </div>
              );
            })
          )}
        </div>
      )}
    </footer>
  );
});
