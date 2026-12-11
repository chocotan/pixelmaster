import React, { useEffect, useMemo, useRef } from 'react';
import { FolderOpen, Image as ImageIcon, ImagePlus, Star, Trash2 } from 'lucide-react';
import type { PhotoMetaState, PhotoRecord } from '../types/editor';
import { computeGridWindow, type ThumbnailWindowRequest } from '../state/thumbnailViewport';
import { pathBasename } from '../utils/platform';

interface LibraryGridOverlayProps {
  photos: PhotoRecord[];
  activeIndex: number;
  thumbnails: Record<string, string>;
  photoMetaMap: Record<string, PhotoMetaState>;
  onSelectPhoto: (idx: number) => void;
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
  const orderedPaths = useMemo(() => photos.map((p) => p.path), [photos]);

  useEffect(() => {
    if (!onVisiblePathsChange) return;
    const el = scrollRef.current;
    const emit = () => {
      const scrollTop = el?.scrollTop ?? 0;
      const clientHeight = el?.clientHeight || (typeof window !== 'undefined' ? window.innerHeight : 800);
      const clientWidth = el?.clientWidth || (typeof window !== 'undefined' ? window.innerWidth : 1200);
      onVisiblePathsChange(computeGridWindow(orderedPaths, scrollTop, clientHeight, clientWidth - 48, 190, 200, 14, 1));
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
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold text-white">图库视图 · 共 {photos.length} 张照片</h2>
            <p className="text-[11px] text-pm-text-muted mt-0.5">单击选中照片，双击照片卡片立即进入精修工作台</p>
          </div>
          <div className="flex items-center gap-2">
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

        {photos.length === 0 ? (
          <div className="rounded-xl border border-dashed border-pm-border bg-pm-surface-1 py-24 flex flex-col items-center justify-center gap-3 text-pm-text-muted">
            <ImageIcon className="w-10 h-10 opacity-50" />
            <p className="text-xs">当前图库为空，请点击右上角导入图片或文件夹</p>
          </div>
        ) : (
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6 gap-3.5">
            {photos.map((photo, idx) => {
              const name = pathBasename(photo.path);
              const thumb = thumbnails[photo.path];
              const meta = photoMetaMap[photo.path] ?? { rating: 0, flag: 'pending' };
              const active = idx === activeIndex;
              return (
                <div
                  key={photo.path}
                  onClick={() => onSelectPhoto(idx)}
                  onDoubleClick={() => onEnterRetouch(idx)}
                  className={`group rounded-lg overflow-hidden border-2 bg-pm-surface-2 cursor-pointer transition flex flex-col ${
                    active ? 'border-pm-accent' : 'border-pm-border hover:border-pm-border-strong'
                  }`}
                >
                  <div className="relative aspect-[4/3] bg-pm-surface-0 flex items-center justify-center overflow-hidden">
                    {thumb ? (
                      <img src={thumb} alt={name} className="w-full h-full object-cover" />
                    ) : (
                      <ImageIcon className="w-6 h-6 text-pm-text-muted" />
                    )}
                    <span className="absolute top-1.5 left-1.5 px-1.5 py-0.5 rounded bg-black/70 text-[10px] font-mono text-white">
                      {idx + 1}
                    </span>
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
                          >
                            <Star
                              className={`w-2.5 h-2.5 ${
                                star <= meta.rating ? 'fill-[#E5A93B] text-pm-gold' : 'text-pm-text-muted'
                              }`}
                            />
                          </button>
                        ))}
                      </div>
                      <span
                        className={`text-[10px] ${
                          meta.flag === 'picked'
                            ? 'text-pm-success'
                            : meta.flag === 'rejected'
                              ? 'text-pm-accent'
                              : 'text-pm-gold'
                        }`}
                      >
                        {meta.flag === 'picked' ? '入选' : meta.flag === 'rejected' ? '淘汰' : '待定'}
                      </span>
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
