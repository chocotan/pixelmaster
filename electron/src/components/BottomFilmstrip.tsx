import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowUpDown,
  Check,
  ChevronDown,
  ChevronUp,
  CopyCheck,
  Filter,
  FolderOpen,
  Image as ImageIcon,
  ImagePlus,
  Plus,
  Star,
  X,
} from 'lucide-react';
import type { LoadedPhotoInfo, PhotoMetaState, PhotoPickFlag, PhotoRecord } from '../types/editor';
import { computeHorizontalStripWindow, type ThumbnailWindowRequest } from '../state/thumbnailViewport';
import { MOD_KEY_LABEL, pathBasename } from '../utils/platform';

interface BottomFilmstripProps {
  photos: PhotoRecord[];
  activeIndex: number;
  selectedIndices: ReadonlySet<number>;
  autoSync: boolean;
  thumbnails: Record<string, string>;
  activeMeta: LoadedPhotoInfo | null;
  photoMetaMap: Record<string, PhotoMetaState>;
  onSelectPhoto: (
    idx: number,
    modifiers?: { ctrlKey?: boolean; shiftKey?: boolean; visibleOrder?: number[] },
  ) => void;
  onOpenSync: () => void;
  onAddPhotos: () => void;
  onAddFolder: () => void;
  onRemovePhoto: (idx: number) => void;
  onSetPhotoMeta: (photoPath: string, patch: Partial<PhotoMetaState>) => void;
  onVisiblePathsChange?: (window: ThumbnailWindowRequest) => void;
}

const FLAG_LABELS: Record<PhotoPickFlag, { text: string; color: string }> = {
  pending: { text: '待定', color: 'var(--pm-gold)' },
  picked: { text: '入选', color: 'var(--pm-success)' },
  rejected: { text: '淘汰', color: 'var(--pm-accent)' },
};

export const BottomFilmstrip: React.FC<BottomFilmstripProps> = React.memo(({
  photos,
  activeIndex,
  selectedIndices,
  autoSync,
  thumbnails,
  activeMeta,
  photoMetaMap,
  onSelectPhoto,
  onOpenSync,
  onAddPhotos,
  onAddFolder,
  onRemovePhoto,
  onSetPhotoMeta,
  onVisiblePathsChange,
}) => {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const menusRef = useRef<HTMLDivElement | null>(null);
  const [importMenuOpen, setImportMenuOpen] = useState(false);
  const [filterMode, setFilterMode] = useState<'all' | 'starred' | PhotoPickFlag>('all');
  const [sortMode, setSortMode] = useState<'order' | 'name' | 'rating'>('name');
  const [filterMenuOpen, setFilterMenuOpen] = useState(false);
  const [sortMenuOpen, setSortMenuOpen] = useState(false);
  const [collapsed, setCollapsed] = useState(false);

  const anyMenuOpen = importMenuOpen || filterMenuOpen || sortMenuOpen;
  useEffect(() => {
    if (!anyMenuOpen) return;
    const onDown = (e: MouseEvent) => {
      if (menusRef.current && !menusRef.current.contains(e.target as Node)) {
        setImportMenuOpen(false);
        setFilterMenuOpen(false);
        setSortMenuOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setImportMenuOpen(false);
        setFilterMenuOpen(false);
        setSortMenuOpen(false);
      }
    };
    document.addEventListener('mousedown', onDown);
    window.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [anyMenuOpen]);

  const activePhoto = photos[activeIndex] ?? null;
  const activeMetaState: PhotoMetaState = activePhoto
    ? photoMetaMap[activePhoto.path] ?? { rating: 0, flag: 'pending' }
    : { rating: 0, flag: 'pending' };

  const visibleIndices = useMemo(() => {
    const items = photos.map((p, idx) => ({
      idx,
      photo: p,
      name: pathBasename(p.path),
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

  const activeName = activePhoto ? pathBasename(activePhoto.path) : '';

  useEffect(() => {
    if (!onVisiblePathsChange) return;
    if (collapsed) {
      onVisiblePathsChange({ visiblePaths: [], neighborPaths: [] });
      return;
    }
    const orderedPaths = visibleIndices.map((item) => item.photo.path);
    const el = scrollRef.current;
    const emit = () => {
      const scrollLeft = el?.scrollLeft ?? 0;
      const clientWidth = el?.clientWidth || (typeof window !== 'undefined' ? window.innerWidth : 1024);
      onVisiblePathsChange(computeHorizontalStripWindow(orderedPaths, scrollLeft, clientWidth, 72, 4));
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
    if (!el) return;
    el.addEventListener('scroll', scheduleEmit, { passive: true });
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(scheduleEmit) : null;
    ro?.observe(el);
    return () => {
      el.removeEventListener('scroll', scheduleEmit);
      ro?.disconnect();
      if (raf) cancelAnimationFrame(raf);
    };
  }, [collapsed, onVisiblePathsChange, visibleIndices]);

  return (
    <footer className="bg-pm-surface-2 border-t border-pm-border shrink-0 select-none flex flex-col relative z-20">
      {/* Toolbar Row */}
      <div className="h-9 border-b border-pm-border px-3 flex items-center justify-between gap-2 text-[11px] text-pm-text-2">
        <div ref={menusRef} className="flex items-center gap-1.5">
          {/* + Import Choice Popover */}
          <div className="relative">
            <button
              type="button"
              onClick={() => {
                setFilterMenuOpen(false);
                setSortMenuOpen(false);
                setImportMenuOpen((v) => !v);
              }}
              title="添加图片或文件夹"
              className={`h-6 w-7 rounded flex items-center justify-center border transition ${
                importMenuOpen
                  ? 'bg-pm-hover border-pm-accent text-pm-text-1'
                  : 'bg-pm-surface-3 hover:bg-pm-hover border-pm-border-strong text-pm-text-1'
              }`}
            >
              <Plus className="w-4 h-4" />
            </button>

            {importMenuOpen && (
              <div className="absolute left-0 bottom-7 w-36 rounded-lg bg-pm-surface-3 border border-pm-border-strong shadow-2xl py-1 z-50">
                <button
                  type="button"
                  onClick={() => {
                    setImportMenuOpen(false);
                    onAddPhotos();
                  }}
                  className="w-full px-3 py-2 text-left text-xs text-pm-text-1 hover:bg-pm-hover flex items-center gap-2"
                >
                  <ImagePlus className="w-3.5 h-3.5 text-pm-accent" />
                  <span>导入图片</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setImportMenuOpen(false);
                    onAddFolder();
                  }}
                  className="w-full px-3 py-2 text-left text-xs text-pm-text-1 hover:bg-pm-hover flex items-center gap-2"
                >
                  <FolderOpen className="w-3.5 h-3.5 text-pm-gold" />
                  <span>导入文件夹</span>
                </button>
              </div>
            )}
          </div>

          {/* Filter pill */}
          <div className="relative">
            <button
              type="button"
              onClick={() => {
                setImportMenuOpen(false);
                setSortMenuOpen(false);
                setFilterMenuOpen((v) => !v);
              }}
              className="h-6 px-2.5 rounded bg-pm-surface-3 hover:bg-pm-hover border border-pm-border-strong flex items-center gap-1.5 text-[11px] text-pm-text-1"
            >
              <Filter className="w-3.5 h-3.5 text-pm-text-3" />
              <span>
                {filterMode === 'all'
                  ? '所有'
                  : filterMode === 'starred'
                    ? '已星标'
                    : FLAG_LABELS[filterMode].text}
              </span>
            </button>
            {filterMenuOpen && (
              <div className="absolute left-0 bottom-7 w-24 rounded bg-pm-surface-3 border border-pm-border-strong shadow-xl py-1 z-50">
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
                    className={`w-full px-2.5 py-1 text-left text-[11px] hover:bg-pm-hover ${
                      filterMode === opt.id ? 'text-pm-accent' : 'text-pm-text-1'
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
              onClick={() => {
                setImportMenuOpen(false);
                setFilterMenuOpen(false);
                setSortMenuOpen((v) => !v);
              }}
              className="h-6 px-2.5 rounded bg-pm-surface-3 hover:bg-pm-hover border border-pm-border-strong flex items-center gap-1.5 text-[11px] text-pm-text-1"
            >
              <ArrowUpDown className="w-3.5 h-3.5 text-pm-text-3" />
              <span>
                {sortMode === 'name' ? '文件名' : sortMode === 'rating' ? '评分' : '导入顺序'}
              </span>
            </button>
            {sortMenuOpen && (
              <div className="absolute left-0 bottom-7 w-24 rounded bg-pm-surface-3 border border-pm-border-strong shadow-xl py-1 z-50">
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
                    className={`w-full px-2.5 py-1 text-left text-[11px] hover:bg-pm-hover ${
                      sortMode === opt.id ? 'text-pm-accent' : 'text-pm-text-1'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            )}
          </div>

          <span className="text-[11px] text-pm-text-3 pl-1">
            已选 {selectedIndices.size > 0 ? selectedIndices.size : activeIndex >= 0 ? 1 : 0} 张 / 总数{photos.length}张
          </span>

          {photos.length > 1 && (
            <button
              type="button"
              onClick={onOpenSync}
              title={`将当前照片的修图配置同步至其他照片 (${MOD_KEY_LABEL}+Shift+S)`}
              className={`h-6 px-2.5 rounded border flex items-center gap-1 text-[11px] transition ${
                autoSync
                  ? 'bg-pm-success/15 border-pm-success/50 text-pm-success'
                  : 'bg-pm-surface-3 hover:bg-pm-hover border-pm-border-strong text-pm-text-1'
              }`}
            >
              <CopyCheck className="w-3.5 h-3.5" />
              <span>{autoSync ? '自动同步中' : '同步配置'}</span>
            </button>
          )}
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
                    filled ? 'fill-[#E5A93B] text-pm-gold' : 'text-pm-text-muted'
                  }`}
                />
              </button>
            );
          })}
        </div>

        {/* Right: Filename + 选片 flag + EXIF + collapse */}
        <div className="flex items-center gap-2 min-w-0">
          {activeMeta && (
            <span className="text-[10px] text-pm-text-muted hidden xl:inline font-mono">
              {activeMeta.width}×{activeMeta.height}
              {activeMeta.iso ? ` · ISO ${activeMeta.iso}` : ''}
            </span>
          )}

          {activeName && (
            <span className="text-[11px] text-pm-text-2 truncate max-w-[150px]" title={activeName}>
              {activeName}
            </span>
          )}

          {activePhoto && (
            <div className="flex items-center bg-pm-surface-1 border border-pm-border rounded p-0.5 gap-0.5">
              {(['picked', 'pending', 'rejected'] as PhotoPickFlag[]).map((f) => {
                const selected = activeMetaState.flag === f;
                return (
                  <button
                    key={f}
                    type="button"
                    onClick={() => onSetPhotoMeta(activePhoto.path, { flag: f })}
                    className={`h-4 px-2 rounded text-[10px] transition ${
                      selected
                        ? 'bg-pm-hover font-medium'
                        : 'text-pm-text-muted hover:text-pm-text-1'
                    }`}
                    style={selected ? { color: FLAG_LABELS[f].color } : undefined}
                  >
                    {FLAG_LABELS[f].text}
                  </button>
                );
              })}
            </div>
          )}

          <button
            type="button"
            onClick={() => setCollapsed((v) => !v)}
            title={collapsed ? '展开底部缩略图栏' : '收起底部缩略图栏'}
            className="w-6 h-6 rounded hover:bg-pm-surface-3 flex items-center justify-center text-pm-text-3 hover:text-pm-text-1"
          >
            {collapsed ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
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
            <div className="flex items-center gap-2 text-xs text-pm-text-muted">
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
              const multiSelected = selectedIndices.has(idx) && !active;
              return (
                <div
                  key={photo.path}
                  className={`group relative w-[64px] h-[64px] shrink-0 rounded overflow-hidden border-2 transition ${
                    active
                      ? 'border-pm-accent'
                      : multiSelected
                        ? 'border-[#4A9EFF]'
                        : 'border-transparent hover:border-pm-border-strong'
                  } bg-pm-surface-0`}
                >
                  <button
                    type="button"
                    onClick={(e) =>
                      onSelectPhoto(idx, {
                        ctrlKey: e.ctrlKey || e.metaKey,
                        shiftKey: e.shiftKey,
                        visibleOrder: visibleIndices.map((item) => item.idx),
                      })
                    }
                    title={`${name}（Ctrl/Shift 点击多选）`}
                    className="w-full h-full flex items-center justify-center overflow-hidden"
                  >
                    {thumb ? (
                      <img src={thumb} alt={name} className="w-full h-full object-cover" />
                    ) : (
                      <ImageIcon className="w-5 h-5 text-pm-text-muted" />
                    )}
                  </button>
                  {multiSelected && (
                    <span className="pointer-events-none absolute top-0.5 left-0.5 w-4 h-4 rounded-full bg-[#4A9EFF] text-white flex items-center justify-center shadow">
                      <Check className="w-2.5 h-2.5 stroke-[3]" />
                    </span>
                  )}
                  {(photo.manualLiquify || photo.manualRepair) && (
                    <span
                      title="包含手动液化/修补"
                      className="pointer-events-none absolute bottom-1 right-1 w-1.5 h-1.5 rounded-full bg-pm-gold"
                    />
                  )}
                  <span className="absolute bottom-0.5 left-0.5 px-1 py-px rounded bg-black/60 text-[10px] leading-none font-mono text-white pm-keep-white">
                    {orderIdx + 1}
                  </span>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onRemovePhoto(idx);
                    }}
                    title="移除照片"
                    className="opacity-0 group-hover:opacity-100 absolute top-0.5 right-0.5 w-5 h-5 rounded-full bg-black/80 hover:bg-pm-accent text-white flex items-center justify-center transition"
                  >
                    <X className="w-3 h-3" />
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
