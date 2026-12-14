import React, { useEffect, useRef } from 'react';
import type { RepairStrokePayload } from '../../services/nativeClient';
import type { EditorUiState } from '../../state/editorUiState';

type CloneBlendMode = EditorUiState['repairBlendMode'];
import type { TextureSlotState } from '../../viewport/AtomicPresenter';
import { prepareCpu } from './presentation/cpuCanvas';
import type { RepairPath } from './tools/useRepairStroke';
import type { ClonePreviewParams } from './webglRenderer';

interface LiveRepairStrokeOverlayProps {
  afterSlot: TextureSlotState | null;
  overviewSlot: TextureSlotState | null;
  imageRect: { left: number; top: number; width: number; height: number };
  viewportSize: { width: number; height: number } | null;
  repairDrag: RepairPath | null;
  hoverPreview: ClonePreviewParams | null;
  pendingRepairStroke?: RepairStrokePayload | null;
  repairMode: 'patch' | 'stamp' | 'spot';
  blendMode: CloneBlendMode;
  radiusNorm: number;
  feather: number;
  opacity: number;
  visible: boolean;
}

/**
 * 60 FPS screen-space live pixel preview while dragging Clone Stamp / Patch strokes,
 * holding seamlessly until the exact native GPU repair frame settles.
 */
export const LiveRepairStrokeOverlay: React.FC<LiveRepairStrokeOverlayProps> = React.memo(
  ({
    afterSlot,
    overviewSlot,
    imageRect,
    viewportSize,
    repairDrag,
    hoverPreview,
    pendingRepairStroke,
    repairMode,
    blendMode,
    radiusNorm,
    feather,
    opacity,
    visible,
  }) => {
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const strokeCanvasRef = useRef<HTMLCanvasElement | null>(null);
    const dabCanvasRef = useRef<HTMLCanvasElement | null>(null);
    const pending = repairDrag ? null : pendingRepairStroke;
    const activeStroke = repairDrag ?? pending;
    const preview = activeStroke ? null : hoverPreview;
    const offset = activeStroke?.sourceOffset ?? preview?.offset ?? null;
    const points = activeStroke?.points ?? (preview ? [preview.hover] : null);
    const activeMode = pending?.mode ?? repairMode;
    const activeBlend = !preview && activeMode === 'stamp' ? pending?.blendMode ?? blendMode : 'normal';
    const activeRadius = pending?.radius ?? preview?.radius ?? radiusNorm;
    const activeFeather = pending?.feather ?? preview?.feather ?? feather;
    const activeOpacity = pending?.opacity ?? preview?.opacity ?? opacity;

    const shouldDraw = Boolean(
      visible &&
      viewportSize &&
      viewportSize.width > 0 &&
      viewportSize.height > 0 &&
      imageRect.width > 0 &&
      imageRect.height > 0 &&
      points &&
      points.length > 0 &&
      offset &&
      (activeMode === 'stamp' || activeMode === 'patch'),
    );

    useEffect(() => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      if (!shouldDraw || !viewportSize || !points || !offset) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        return;
      }
      const dpr = Math.min(2.5, Math.max(1, window.devicePixelRatio || 1));
      const cw = Math.max(1, Math.round(viewportSize.width * dpr));
      const ch = Math.max(1, Math.round(viewportSize.height * dpr));
      if (canvas.width !== cw) canvas.width = cw;
      if (canvas.height !== ch) canvas.height = ch;
      ctx.clearRect(0, 0, cw, ch);

      const primaryImg = afterSlot ? prepareCpu(afterSlot) : null;
      const fallbackImg = overviewSlot ? prepareCpu(overviewSlot) : null;
      if (!primaryImg && !fallbackImg) return;

      const rCss = Math.max(2, activeRadius * Math.min(imageRect.width, imageRect.height));
      const rPx = Math.max(2, rCss * dpr);
      const diam = Math.max(4, Math.ceil(rPx * 2) + 2);
      const dabCanvas = dabCanvasRef.current ?? (dabCanvasRef.current = document.createElement('canvas'));
      if (dabCanvas.width !== diam) dabCanvas.width = diam;
      if (dabCanvas.height !== diam) dabCanvas.height = diam;
      const dctx = dabCanvas.getContext('2d');
      if (!dctx) return;

      const innerFrac = Math.max(0.05, 1 - Math.max(0, Math.min(1, activeFeather)) * 0.85);
      const spacing = Math.max(2, rPx * 0.28);

      const sampleFromSlot = (
        slot: TextureSlotState,
        img: HTMLCanvasElement,
        srcNormX: number,
        srcNormY: number,
        radiusNormX: number,
        radiusNormY: number,
      ): boolean => {
        const vx0 = slot.validRect.x / slot.fullSize.width;
        const vy0 = slot.validRect.y / slot.fullSize.height;
        const vw = slot.validRect.width / slot.fullSize.width;
        const vh = slot.validRect.height / slot.fullSize.height;
        if (vw <= 1e-6 || vh <= 1e-6) return false;
        const sx0 = srcNormX - radiusNormX;
        const sy0 = srcNormY - radiusNormY;
        const sx1 = srcNormX + radiusNormX;
        const sy1 = srcNormY + radiusNormY;
        if (sx0 < vx0 || sy0 < vy0 || sx1 > vx0 + vw || sy1 > vy0 + vh) return false;
        const u0 = ((sx0 - vx0) / vw) * img.width;
        const v0 = ((sy0 - vy0) / vh) * img.height;
        const uw = ((2 * radiusNormX) / vw) * img.width;
        const vhPx = ((2 * radiusNormY) / vh) * img.height;
        if (uw <= 0.5 || vhPx <= 0.5) return false;
        dctx.clearRect(0, 0, diam, diam);
        dctx.globalCompositeOperation = 'source-over';
        dctx.drawImage(img, u0, v0, uw, vhPx, 1, 1, diam - 2, diam - 2);
        return true;
      };

      const strokeCanvas = strokeCanvasRef.current ?? (strokeCanvasRef.current = document.createElement('canvas'));
      if (strokeCanvas.width !== cw) strokeCanvas.width = cw;
      if (strokeCanvas.height !== ch) strokeCanvas.height = ch;
      const sctx = strokeCanvas.getContext('2d');
      if (!sctx) return;
      sctx.clearRect(0, 0, cw, ch);

      const radiusNormX = rCss / Math.max(1, imageRect.width);
      const radiusNormY = rCss / Math.max(1, imageRect.height);

      const stampDab = (nx: number, ny: number) => {
        const srcX = Math.min(1, Math.max(0, nx + offset[0]));
        const srcY = Math.min(1, Math.max(0, ny + offset[1]));
        let sampled = false;
        if (afterSlot && primaryImg) {
          sampled = sampleFromSlot(afterSlot, primaryImg, srcX, srcY, radiusNormX, radiusNormY);
        }
        if (!sampled && overviewSlot && fallbackImg) {
          sampled = sampleFromSlot(overviewSlot, fallbackImg, srcX, srcY, radiusNormX, radiusNormY);
        }
        if (!sampled) return;

        dctx.globalCompositeOperation = 'destination-in';
        const cx = diam * 0.5;
        const cy = diam * 0.5;
        const grad = dctx.createRadialGradient(cx, cy, 0, cx, cy, rPx);
        grad.addColorStop(innerFrac, 'rgba(255,255,255,1)');
        grad.addColorStop(1, 'rgba(255,255,255,0)');
        dctx.fillStyle = grad;
        dctx.fillRect(0, 0, diam, diam);

        const dstX = (imageRect.left + nx * imageRect.width) * dpr - cx;
        const dstY = (imageRect.top + ny * imageRect.height) * dpr - cy;
        sctx.drawImage(dabCanvas, dstX, dstY);
      };

      // Render union of full-opacity feathered dabs onto offscreen stroke canvas, then composite
      // ONCE at `activeOpacity` so overlapping dabs never double-accumulate opacity.
      sctx.save();
      sctx.globalAlpha = 1;
      sctx.globalCompositeOperation = 'source-over';
      sctx.beginPath();
      sctx.rect(imageRect.left * dpr, imageRect.top * dpr, imageRect.width * dpr, imageRect.height * dpr);
      sctx.clip();

      stampDab(points[0][0], points[0][1]);
      for (let i = 1; i < points.length; i++) {
        const [x0, y0] = points[i - 1];
        const [x1, y1] = points[i];
        const distPx = Math.hypot((x1 - x0) * imageRect.width * dpr, (y1 - y0) * imageRect.height * dpr);
        const steps = Math.max(1, Math.min(64, Math.ceil(distPx / spacing)));
        for (let k = 1; k <= steps; k++) {
          const t = k / steps;
          stampDab(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t);
        }
      }
      sctx.restore();

      ctx.save();
      ctx.globalAlpha = Math.max(0.01, Math.min(1, activeOpacity));
      ctx.globalCompositeOperation = 'source-over';
      ctx.drawImage(strokeCanvas, 0, 0);
      ctx.restore();
    }, [
      shouldDraw,
      afterSlot,
      overviewSlot,
      imageRect.left,
      imageRect.top,
      imageRect.width,
      imageRect.height,
      viewportSize?.width,
      viewportSize?.height,
      points,
      offset,
      activeMode,
      activeBlend,
      activeRadius,
      activeFeather,
      activeOpacity,
    ]);

    return (
      <canvas
        ref={canvasRef}
        data-testid="pm-repair-live-stroke"
        className="absolute inset-0 w-full h-full pointer-events-none"
        style={{
          opacity: shouldDraw ? 1 : 0,
          mixBlendMode: activeBlend,
        }}
      />
    );
  },
);
LiveRepairStrokeOverlay.displayName = 'LiveRepairStrokeOverlay';
