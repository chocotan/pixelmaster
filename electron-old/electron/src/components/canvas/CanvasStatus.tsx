import { useEffect, useState } from 'react';
import { FolderOpen, ImagePlus, Loader2, Sparkles } from 'lucide-react';
import { useEditorStore } from '../../store/editorStore';
import type { CanvasLayout } from './presentation/useCanvasLayout';
import type { CanvasViewportProps } from './viewportProps';

export function UpdatingStatus({
  processing,
  isOriginalProcessing,
  aiBusyHint,
}: Pick<CanvasLayout, 'processing' | 'isOriginalProcessing'> & { aiBusyHint?: string | null }) {
  const [updatingOverlayVisible, setUpdatingOverlayVisible] = useState(false);
  useEffect(() => {
    if (!processing) {
      setUpdatingOverlayVisible(false);
      return;
    }
    const timer = window.setTimeout(
      () => setUpdatingOverlayVisible(true),
      isOriginalProcessing ? 450 : 260,
    );
    return () => window.clearTimeout(timer);
  }, [processing, isOriginalProcessing]);
  if (aiBusyHint) {
    return (
      <div
        role="status"
        className="absolute bottom-14 left-1/2 -translate-x-1/2 z-30 px-3.5 py-2 rounded-lg bg-black/80 border border-white/15 shadow-xl text-xs text-white flex items-center gap-2 pointer-events-none"
      >
        <Loader2 className="w-3.5 h-3.5 text-pm-accent animate-spin shrink-0" />
        <span>{aiBusyHint}</span>
      </div>
    );
  }
  if (!updatingOverlayVisible) return null;
  return (
    <div role="status" className="absolute bottom-14 left-1/2 -translate-x-1/2 px-3 py-1.5 rounded-md bg-black/75 text-xs text-white pointer-events-none">
      {isOriginalProcessing ? '正在处理完整效果…' : '正在更新视图…'}
    </div>
  );
}

export function EmptyCanvas({ onAddPhotos, onAddFolder }: Pick<CanvasViewportProps, 'onAddPhotos' | 'onAddFolder'>) {
  const photoLoading = useEditorStore((s) => s.photoLoading);
  const photoStage = useEditorStore((s) => s.photoStage);
  const loadingThumbUrl = useEditorStore((s) => s.loadingThumbUrl);
  return photoLoading || photoStage === 'proxy_visible' ? (
    <div className="relative flex items-center justify-center w-full h-full p-6">
      {loadingThumbUrl && (
        <img
          src={loadingThumbUrl}
          alt=""
          draggable={false}
          className="max-w-full max-h-full object-contain pointer-events-none select-none shadow-lg"
        />
      )}
      <div role="status" className="absolute bottom-5 px-3 py-1.5 rounded-md bg-black/75 border border-white/15 text-xs text-white">
        正在显影照片...
      </div>
    </div>
  ) : (
    <div className="text-center space-y-4 max-w-sm px-6">
      <div className="w-16 h-16 mx-auto rounded-2xl bg-pm-surface-2 border border-pm-border flex items-center justify-center">
        <Sparkles className="w-8 h-8 text-pm-accent" />
      </div>
      <div>
        <h2 className="text-base font-semibold text-pm-text-1">打开 RAW 或图片开始精修</h2>
        <p className="text-xs text-pm-text-3 mt-1">
          支持 Sony ARW · Canon CR2/CR3 · Nikon NEF · DNG · JPG · PNG · TIFF
        </p>
      </div>
      <div className="flex items-center justify-center gap-2.5 pt-1">
        <button
          type="button"
          onClick={onAddPhotos}
          className="h-8 px-3.5 rounded-md bg-pm-accent hover:bg-pm-accent-hover text-white text-xs font-medium flex items-center gap-1.5 transition"
        >
          <ImagePlus className="w-3.5 h-3.5" />
          <span>导入图片</span>
        </button>
        <button
          type="button"
          onClick={onAddFolder}
          className="h-8 px-3.5 rounded-md bg-pm-surface-3 hover:bg-pm-hover border border-pm-border text-pm-text-1 text-xs flex items-center gap-1.5 transition"
        >
          <FolderOpen className="w-3.5 h-3.5 text-pm-gold" />
          <span>导入文件夹</span>
        </button>
      </div>
    </div>
  );
}
