import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { useEditorStore } from '../../../store/editorStore';
import { computeImageDisplayRect, croppedCanvasSize, uncroppedCanvasSize, type PixelSize } from '../../../viewport/viewMath';
import type { CanvasViewportProps } from '../viewportProps';

export type CanvasLayout = ReturnType<typeof useCanvasLayout>;

export function useCanvasLayout({ presenter, crop, compareMode, photoExtent, sourceDimensions, onViewportSize }: CanvasViewportProps) {
  const activeTab = useEditorStore((s) => s.tab);
  const zoom = useEditorStore((s) => s.zoom);
  const pan = useEditorStore((s) => s.pan);
  const containerRef = useRef<HTMLElement | null>(null);
  const [containerSize, setContainerSize] = useState<PixelSize | null>(null);
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    let previous: PixelSize | undefined;
    const notify = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        const next = { width: Math.round(rect.width), height: Math.round(rect.height) };
        if (previous?.width === next.width && previous.height === next.height) return;
        previous = next;
        setContainerSize(next);
        onViewportSize?.(next);
      }
    };
    notify();
    const ro = new ResizeObserver(notify);
    ro.observe(el);
    return () => ro.disconnect();
  }, [onViewportSize]);

  const presented = presenter.getPresented();
  const staged = presenter.getStaged();
  const displayCropEditing = presented.view?.cropEditing ?? activeTab === 'crop';
  const displayCompare = presented.view?.compareMode ?? compareMode;
  const afterDisplaySlot = presented.afterViewport;
  const neutralDisplaySlot = presented.neutralBefore;
  const primarySlot = displayCompare === 'before' ? neutralDisplaySlot
    : displayCropEditing ? presented.uncroppedOverview : afterDisplaySlot;
  const hasRenderablePhoto = Boolean(
    primarySlot || afterDisplaySlot || presented.uncroppedOverview || staged.after || staged.neutral || staged.uncropped,
  );
  const processing = useSyncExternalStore(presenter.subscribe, presenter.getProcessing);
  const isOriginalProcessing = primarySlot?.kind === 'original';
  const logicalSize = primarySlot?.fullSize ?? photoExtent ?? (sourceDimensions
    ? (activeTab === 'crop' ? uncroppedCanvasSize : croppedCanvasSize)(sourceDimensions, crop)
    : presenter.getTarget().canvasSize);
  const aspect = photoExtent && photoExtent.width > 0 && photoExtent.height > 0
    ? photoExtent : hasRenderablePhoto ? logicalSize : null;
  const computedImgRect = useMemo(() => aspect && containerSize
    ? computeImageDisplayRect(aspect, containerSize, zoom, pan)
    : null, [aspect?.width, aspect?.height, containerSize, zoom, pan.x, pan.y]);

  return {
    presenter, presented, staged, processing, hasRenderablePhoto, isOriginalProcessing,
    containerRef, containerSize, computedImgRect, logicalSize, sourceSize: sourceDimensions ?? logicalSize,
    displayCropEditing, activeTab, zoom, pan, crop, compareMode,
  };
}
