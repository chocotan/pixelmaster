import React, { useEffect, useRef, useState } from 'react';
import { Image as ImageIcon } from 'lucide-react';
import type { CropSettings, InspectorTab, RenderFrame } from '../types/editor';

interface CanvasViewportProps {
  afterFrame: RenderFrame | null;
  beforeFrame: RenderFrame | null;
  overlayFrame: { width: number; height: number; rgba: Uint8Array } | null;
  compareMode: 'none' | 'before' | 'split';
  activeTab: InspectorTab;
  pickingPointColor: boolean;
  crop: CropSettings;
  zoom: number;
  pan: { x: number; y: number };
  rendering: boolean;
  onZoomChange: (nextZoom: number) => void;
  onPanChange: (nextPan: { x: number; y: number }) => void;
  onCropRectChange: (rect: CropSettings['rect'], commit: boolean) => void;
  onRemoveClick: (nx: number, ny: number) => void;
  onPointColorPick: (nx: number, ny: number) => void;
}

export const CanvasViewport: React.FC<CanvasViewportProps> = ({
  afterFrame,
  beforeFrame,
  overlayFrame,
  compareMode,
  activeTab,
  pickingPointColor,
  crop,
  zoom,
  pan,
  rendering,
  onZoomChange,
  onPanChange,
  onCropRectChange,
  onRemoveClick,
  onPointColorPick,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [splitPos, setSplitPos] = useState(0.5);
  const [draggingSplit, setDraggingSplit] = useState(false);
  const [panDrag, setPanDrag] = useState<{ startX: number; startY: number; origX: number; origY: number } | null>(
    null,
  );
  const [cropDrag, setCropDrag] = useState<{
    mode: 'move' | 'nw' | 'ne' | 'sw' | 'se';
    startX: number;
    startY: number;
    origRect: CropSettings['rect'];
  } | null>(null);

  const primaryFrame = compareMode === 'before' && beforeFrame ? beforeFrame : afterFrame;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !primaryFrame) return;
    const { width, height, rgba } = primaryFrame;
    if (rgba.length !== width * height * 4) return;
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const toClamped = (src: Uint8Array): Uint8ClampedArray<ArrayBuffer> =>
      src.buffer instanceof ArrayBuffer
        ? new Uint8ClampedArray(src.buffer, src.byteOffset, src.byteLength)
        : new Uint8ClampedArray(src);

    const afterImg = new ImageData(toClamped(rgba), width, height);
    ctx.putImageData(afterImg, 0, 0);

    if (
      compareMode === 'split' &&
      beforeFrame &&
      beforeFrame.width === width &&
      beforeFrame.height === height &&
      beforeFrame.rgba.length === rgba.length
    ) {
      const splitPx = Math.round(width * splitPos);
      if (splitPx > 0) {
        const beforeImg = new ImageData(toClamped(beforeFrame.rgba), width, height);
        const tmp = document.createElement('canvas');
        tmp.width = width;
        tmp.height = height;
        tmp.getContext('2d')?.putImageData(beforeImg, 0, 0);
        ctx.drawImage(tmp, 0, 0, splitPx, height, 0, 0, splitPx, height);
      }
      ctx.fillStyle = '#FFDD4C';
      ctx.fillRect(splitPx - 1, 0, 2, height);
    }

    if (overlayFrame && overlayFrame.rgba.length === overlayFrame.width * overlayFrame.height * 4) {
      const tmp = document.createElement('canvas');
      tmp.width = overlayFrame.width;
      tmp.height = overlayFrame.height;
      tmp.getContext('2d')?.putImageData(
        new ImageData(toClamped(overlayFrame.rgba), overlayFrame.width, overlayFrame.height),
        0,
        0,
      );
      ctx.drawImage(tmp, 0, 0, width, height);
    }
  }, [primaryFrame, beforeFrame, overlayFrame, compareMode, splitPos]);

  const handleWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
    const nextZoom = Math.min(5, Math.max(0.2, zoom * factor));
    onZoomChange(nextZoom);
  };

  const handleCropPointerDown = (
    e: React.MouseEvent,
    mode: 'move' | 'nw' | 'ne' | 'sw' | 'se',
  ) => {
    e.stopPropagation();
    setCropDrag({
      mode,
      startX: e.clientX,
      startY: e.clientY,
      origRect: { ...crop.rect },
    });
  };

  const updateCropDrag = (clientX: number, clientY: number, commit: boolean) => {
    if (!cropDrag || !canvasRef.current) return;
    const box = canvasRef.current.getBoundingClientRect();
    const dx = (clientX - cropDrag.startX) / Math.max(box.width, 1);
    const dy = (clientY - cropDrag.startY) / Math.max(box.height, 1);
    const o = cropDrag.origRect;
    let { x, y, width, height } = o;

    if (cropDrag.mode === 'move') {
      x = Math.min(1 - width, Math.max(0, o.x + dx));
      y = Math.min(1 - height, Math.max(0, o.y + dy));
    } else if (cropDrag.mode === 'nw') {
      const nx = Math.min(o.x + o.width - 0.08, Math.max(0, o.x + dx));
      const ny = Math.min(o.y + o.height - 0.08, Math.max(0, o.y + dy));
      width = o.x + o.width - nx;
      height = o.y + o.height - ny;
      x = nx;
      y = ny;
    } else if (cropDrag.mode === 'ne') {
      const ny = Math.min(o.y + o.height - 0.08, Math.max(0, o.y + dy));
      width = Math.min(1 - o.x, Math.max(0.08, o.width + dx));
      height = o.y + o.height - ny;
      y = ny;
    } else if (cropDrag.mode === 'sw') {
      const nx = Math.min(o.x + o.width - 0.08, Math.max(0, o.x + dx));
      width = o.x + o.width - nx;
      height = Math.min(1 - o.y, Math.max(0.08, o.height + dy));
      x = nx;
    } else if (cropDrag.mode === 'se') {
      width = Math.min(1 - o.x, Math.max(0.08, o.width + dx));
      height = Math.min(1 - o.y, Math.max(0.08, o.height + dy));
    }
    onCropRectChange({ x, y, width, height }, commit);
  };

  return (
    <main
      ref={containerRef}
      onWheel={handleWheel}
      onMouseDown={(e) => {
        if ((pickingPointColor || activeTab === 'remove') && canvasRef.current && e.button === 0) {
          const box = canvasRef.current.getBoundingClientRect();
          if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
            const nx = (e.clientX - box.left) / box.width;
            const ny = (e.clientY - box.top) / box.height;
            if (pickingPointColor) {
              onPointColorPick(nx, ny);
            } else {
              onRemoveClick(nx, ny);
            }
            return;
          }
        }
        if (compareMode === 'split' && canvasRef.current) {
          const box = canvasRef.current.getBoundingClientRect();
          const splitClientX = box.left + box.width * splitPos;
          if (Math.abs(e.clientX - splitClientX) < 12) {
            setDraggingSplit(true);
            return;
          }
        }
        setPanDrag({ startX: e.clientX, startY: e.clientY, origX: pan.x, origY: pan.y });
      }}
      onMouseMove={(e) => {
        if (draggingSplit && canvasRef.current) {
          const box = canvasRef.current.getBoundingClientRect();
          setSplitPos(Math.min(0.98, Math.max(0.02, (e.clientX - box.left) / box.width)));
          return;
        }
        if (cropDrag) {
          updateCropDrag(e.clientX, e.clientY, false);
          return;
        }
        if (panDrag) {
          onPanChange({
            x: panDrag.origX + (e.clientX - panDrag.startX),
            y: panDrag.origY + (e.clientY - panDrag.startY),
          });
        }
      }}
      onMouseUp={(e) => {
        if (draggingSplit) setDraggingSplit(false);
        if (cropDrag) {
          updateCropDrag(e.clientX, e.clientY, true);
          setCropDrag(null);
        }
        if (panDrag) setPanDrag(null);
      }}
      className="flex-1 bg-[#0E0E11] relative overflow-hidden flex items-center justify-center select-none"
      style={{
        backgroundImage:
          'radial-gradient(circle at center, #18181E 0%, #0D0D10 100%)',
      }}
    >
      {!primaryFrame ? (
        <div className="flex flex-col items-center gap-3 text-[#686873]">
          <ImageIcon className="w-12 h-12 opacity-40" />
          <p className="text-sm">点击左上角「打开照片 / RAW」或从左侧胶片库选择一张照片开始修图</p>
        </div>
      ) : (
        <div
          className="relative shadow-2xl"
          style={{
            transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
            transformOrigin: 'center center',
            cursor: pickingPointColor || activeTab === 'remove' ? 'crosshair' : panDrag ? 'grabbing' : 'grab',
          }}
        >
          <canvas
            ref={canvasRef}
            className="max-w-[calc(100vw-600px)] max-h-[calc(100vh-110px)] block rounded-sm border border-[#24242E]"
          />

          {activeTab === 'crop' && (
            <div
              onMouseDown={(e) => handleCropPointerDown(e, 'move')}
              className="absolute border-2 border-[#FFDD4C] shadow-[0_0_0_9999px_rgba(0,0,0,0.48)] cursor-move"
              style={{
                left: `${crop.rect.x * 100}%`,
                top: `${crop.rect.y * 100}%`,
                width: `${crop.rect.width * 100}%`,
                height: `${crop.rect.height * 100}%`,
              }}
            >
              <div className="absolute inset-0 grid grid-cols-3 grid-rows-3 pointer-events-none">
                {Array.from({ length: 9 }).map((_, idx) => (
                  <div key={idx} className="border border-white/25" />
                ))}
              </div>
              {(['nw', 'ne', 'sw', 'se'] as const).map((corner) => (
                <div
                  key={corner}
                  onMouseDown={(e) => handleCropPointerDown(e, corner)}
                  className={`absolute w-3 h-3 bg-[#FFDD4C] border border-[#141418] ${
                    corner === 'nw'
                      ? '-top-1.5 -left-1.5 cursor-nwse-resize'
                      : corner === 'ne'
                        ? '-top-1.5 -right-1.5 cursor-nesw-resize'
                        : corner === 'sw'
                          ? '-bottom-1.5 -left-1.5 cursor-nesw-resize'
                          : '-bottom-1.5 -right-1.5 cursor-nwse-resize'
                  }`}
                />
              ))}
            </div>
          )}
        </div>
      )}

      {primaryFrame && (
        <div className="absolute bottom-3 left-3 flex items-center gap-2 px-2.5 py-1 rounded-full bg-[#16161B]/90 border border-[#2B2B35] text-[10px] text-[#A2A2AD] font-mono">
          <span>
            {primaryFrame.width} × {primaryFrame.height}
          </span>
          <span>·</span>
          <span className="text-[#7ED496]">{primaryFrame.gpuMs.toFixed(1)} ms</span>
          {compareMode !== 'none' && (
            <>
              <span>·</span>
              <span className="text-[#FFDD4C]">
                {compareMode === 'before' ? '原图对比中' : '分屏对比 (拖动黄线)'}
              </span>
            </>
          )}
          {rendering && (
            <>
              <span>·</span>
              <span className="text-[#9BD1F5]">渲染中...</span>
            </>
          )}
        </div>
      )}
    </main>
  );
};
