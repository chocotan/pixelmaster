import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowUpDown, Check, Filter, FolderOpen, Image as ImageIcon, ImagePlus, Star, Trash2 } from 'lucide-react';
import type { PhotoMetaState, PhotoPickFlag, PhotoRecord } from '../types/editor';
import { computeGridWindow, type ThumbnailWindowRequest } from '../state/thumbnailViewport';
import { pathBasename } from '../utils/platform';

interface LibraryGridOverlayProps {
  photos: PhotoRecord[];
  activeIndex: number;
  selectedIndices?: ReadonlySet<number>;
  thumbnails: Record<string, string>;
  photoMetaMap: Record<string, PhotoMetaState>;
  onSelectPhoto: (
    idx: number,
    modifiers?: { ctrlKey?: boolean; shiftKey?: boolean; visibleOrder?: number[] },
  ) => void;
  onEnterRetouch: (idx: number) => void;
  onAddPhotos: () => void;
  onAddFolder: () => void;
  onRemovePhoto: (idx: number) => void;
  onSetPhotoMeta: (photoPath: string, patch: Partial<PhotoMetaState>) => void;
  onVisiblePathsChange?: (window: ThumbnailWindowRequest) => void;
}

export const LibraryGridOverlay: React.FC<LibraryGridOverlayProps> = ({
  photos,
  activeIndex,
  selectedIndices,
  thumbnails,
  photoMetaMap,
  onSelectPhoto,
  onEnterRetouch,
  onAddPhotos,
  onAddFolder,
  onRemovePhoto,
  onSetPhotoMeta,
  onVisiblePathsChange,
}) => {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const [filterMode, setFilterMode] = useState<'all' | 'starred' | PhotoPickFlag>('all');
  const [sortMode, setSortMode] = useState<'name' | 'order' | 'rating'>('name');

  const visibleItems = useMemo(() => {
    const items = photos.map((photo, idx) => ({
      idx,
      photo,
      name: pathBasename(photo.path),
      meta: photoMetaMap[photo.path] ?? { rating: 0, flag: 'pending' as PhotoPickFlag },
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

  const orderedPaths = useMemo(() => visibleItems.map((item) => item.photo.path), [visibleItems]);
  const visibleOrder = useMemo(() => visibleItems.map((item) => item.idx), [visibleItems]);

  useEffect(() => {
    if (!onVisiblePathsChange) return;
    const el = scrollRef.current;
    const emit = () => {
      const scrollTop = el?.scrollTop ?? 0;
      const clientHeight = el?.clientHeight || (typeof window !== 'undefined' ? window.innerHeight : 800);
      const clientWidth = el?.clientWidth || (typeof window !== 'undefined' ? window.innerWidth : 1200);
      const winW = typeof window !== 'undefined' ? window.innerWidth : clientWidth;
      const cols = winW >= 1280 ? 6 : winW >= 1024 ? 5 : winW >= 768 ? 4 : winW >= 640 ? 3 : 2;
      const gridWidth = Math.min(1280, Math.max(200, clientWidth - 48));
      const gap = 14;
      const cardW = Math.max(120, Math.floor((gridWidth - gap * (cols - 1)) / cols));
      const cardH = Math.round(cardW * 0.75) + 56;
      onVisiblePathsChange(computeGridWindow(orderedPaths, scrollTop, clientHeight, gridWidth, cardW, cardH, gap, 1));
    };
    let raf = 0;
    const scheduleEmit = () => {
      if (raf) return;
      raf = requestAnimationFrame(() => {
        raf = 0;
        emit();
      });
    };
    emit();
    if (!el) return () => onVisiblePathsChange({ visiblePaths: [], neighborPaths: [] });
    el.addEventListener('scroll', scheduleEmit, { passive: true });
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(scheduleEmit) : null;
    ro?.observe(el);
    return () => {
      el.removeEventListener('scroll', scheduleEmit);
      ro?.disconnect();
      if (raf) cancelAnimationFrame(raf);
      onVisiblePathsChange({ visiblePaths: [], neighborPaths: [] });
    };
  }, [onVisiblePathsChange, orderedPaths]);

  return (
    <div ref={scrollRef} className="flex-1 bg-pm-surface-0 overflow-y-auto p-6 select-none">
      <div className="max-w-7xl mx-auto space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-pm-text-1">
              图库视图（显示 {visibleItems.length} / 共 {photos.length} 张照片）
            </h2>
            <p className="text-[11px] text-pm-text-muted mt-0.5">
              单击选中，Ctrl/Shift 多选，双击照片卡片立即进入精修工作台
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex items-center gap-1 bg-pm-surface-2 border border-pm-border rounded-md p-0.5 text-[11px]">
              <Filter className="w-3 h-3 text-pm-text-3 ml-1.5 mr-0.5" />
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
                  onClick={() => setFilterMode(opt.id)}
                  className={`px-2 py-0.5 rounded transition ${
                    filterMode === opt.id
                      ? 'bg-pm-accent-soft text-pm-accent font-medium'
                      : 'text-pm-text-2 hover:text-pm-text-1'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
            <div className="flex items-center gap-1 bg-pm-surface-2 border border-pm-border rounded-md px-2 h-8 text-[11px] text-pm-text-2">
              <ArrowUpDown className="w-3 h-3 text-pm-text-3" />
              <select
                value={sortMode}
                onChange={(e) => setSortMode(e.target.value as 'name' | 'order' | 'rating')}
                aria-label="排序方式"
                className="bg-transparent text-pm-text-1 outline-none cursor-pointer"
              >
                <option value="name">按文件名</option>
                <option value="order">按导入顺序</option>
                <option value="rating">按评分</option>
              </select>
            </div>
            <button
              type="button"
              onClick={onAddFolder}
              className="h-8 px-3 rounded-md bg-pm-surface-3 hover:bg-pm-hover border border-pm-border text-xs text-pm-text-1 flex items-center gap-1.5"
            >
              <FolderOpen className="w-3.5 h-3.5 text-pm-gold" />
              <span>导入文件夹</span>
            </button>
            <button
              type="button"
              onClick={onAddPhotos}
              className="h-8 px-3.5 rounded-md bg-pm-accent hover:bg-pm-accent-hover text-white text-xs font-medium flex items-center gap-1.5"
            >
              <ImagePlus className="w-3.5 h-3.5" />
              <span>导入图片</span>
            </button>
          </div>
        </div>

        {visibleItems.length === 0 ? (
          <div className="rounded-xl border border-dashed border-pm-border bg-pm-surface-1 py-24 flex flex-col items-center justify-center gap-3 text-pm-text-muted">
            <ImageIcon className="w-10 h-10 opacity-50" />
            <p className="text-xs">
              {photos.length === 0
                ? '当前图库为空，请点击右上角导入图片或文件夹'
                : '当前筛选条件下无匹配照片'}
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6 gap-3.5">
            {visibleItems.map(({ photo, idx, name, meta }, orderIdx) => {
              const thumb = thumbnails[photo.path];
              const active = idx === activeIndex;
              const multiSelected = Boolean(selectedIndices?.has(idx) && !active);
              return (
                <div
                  key={photo.path}
                  onClick={(e) =>
                    onSelectPhoto(idx, {
                      ctrlKey: e.ctrlKey || e.metaKey,
                      shiftKey: e.shiftKey,
                      visibleOrder,
                    })
                  }
                  onDoubleClick={() => onEnterRetouch(idx)}
                  className={`group rounded-lg overflow-hidden border-2 bg-pm-surface-2 cursor-pointer transition flex flex-col ${
                    active
                      ? 'border-pm-accent'
                      : multiSelected
                        ? 'border-[#4A9EFF]'
                        : 'border-pm-border hover:border-pm-border-strong'
                  }`}
                >
                  <div className="relative aspect-[4/3] bg-pm-surface-0 flex items-center justify-center overflow-hidden">
                    {thumb ? (
                      <img src={thumb} alt={name} className="w-full h-full object-cover" />
                    ) : (
                      <ImageIcon className="w-6 h-6 text-pm-text-muted" />
                    )}
                    <span className="absolute top-1.5 left-1.5 px-1.5 py-0.5 rounded bg-black/70 text-[10px] font-mono text-white pm-keep-white">
                      {orderIdx + 1}
                    </span>
                    {multiSelected && (
                      <span className="pointer-events-none absolute bottom-1.5 left-1.5 w-4 h-4 rounded-full bg-[#4A9EFF] text-white flex items-center justify-center shadow">
                        <Check className="w-2.5 h-2.5 stroke-[3]" />
                      </span>
                    )}
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onRemovePhoto(idx);
                      }}
                      className="opacity-0 group-hover:opacity-100 absolute top-1.5 right-1.5 w-6 h-6 rounded-full bg-black/75 hover:bg-pm-accent text-white flex items-center justify-center transition"
                      title="移除"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  </div>
                  <div className="p-2 space-y-1">
                    <div className="text-[11px] text-pm-text-1 truncate" title={name}>
                      {name}
                    </div>
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-0.5">
                        {[1, 2, 3, 4, 5].map((star) => (
                          <button
                            key={star}
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              onSetPhotoMeta(photo.path, { rating: meta.rating === star ? 0 : star });
                            }}
                            className="p-0.5 hover:scale-110 transition-transform"
                            title={`评分 ${star} 星`}
                          >
                            <Star
                              className={`w-3.5 h-3.5 ${
                                star <= meta.rating ? 'fill-[#E5A93B] text-pm-gold' : 'text-pm-text-muted'
                              }`}
                            />
                          </button>
                        ))}
                      </div>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          const nextFlag =
                            meta.flag === 'pending'
                              ? 'picked'
                              : meta.flag === 'picked'
                                ? 'rejected'
                                : 'pending';
                          onSetPhotoMeta(photo.path, { flag: nextFlag });
                        }}
                        title="点击切换入选 / 淘汰 / 待定"
                        className={`px-1.5 py-0.5 rounded text-[10px] font-medium hover:bg-pm-hover transition ${
                          meta.flag === 'picked'
                            ? 'text-pm-success'
                            : meta.flag === 'rejected'
                              ? 'text-pm-accent'
                              : 'text-pm-gold'
                        }`}
                      >
                        {meta.flag === 'picked' ? '入选' : meta.flag === 'rejected' ? '淘汰' : '待定'}
                      </button>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
