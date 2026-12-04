import React, { useEffect, useRef } from 'react';
import type { CanvasToolMode, RenderFrame } from '../../types/editor';
import type { TuringUiState } from '../../state/turingUiState';
import type { LiveGpuWarpGrid } from './webglRenderer';

interface LiveBrushPreviewCanvasProps {
  afterFrame: RenderFrame | null;
  frameWidth: number;
  frameHeight: number;
  canvasTool: CanvasToolMode;
  turingUi: TuringUiState;
  repairRadiusNorm: number;
  repairDrag: { points: Array<[number, number]>; offset?: [number, number] } | null;
  activeRepairOffset: [number, number] | null;
  toolHover: [number, number] | null;
  liquifyWarpGrid: LiveGpuWarpGrid | null;
}

function mapBlendMode(
  mode: TuringUiState['repairBlendMode'],
): GlobalCompositeOperation {
  switch (mode) {
    case 'multiply':
      return 'multiply';
    case 'screen':
      return 'screen';
    case 'darken':
      return 'darken';
    case 'lighten':
      return 'lighten';
    default:
      return 'source-over';
  }
}

function sampleWarpGrid(
  grid: LiveGpuWarpGrid,
  u: number,
  v: number,
): [number, number] {
  const gw = grid.width;
  const gh = grid.height;
  const fx = Math.max(0, Math.min(gw - 1, u * gw - 0.5));
  const fy = Math.max(0, Math.min(gh - 1, v * gh - 0.5));
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = Math.min(gw - 1, x0 + 1);
  const y1 = Math.min(gh - 1, y0 + 1);
  const tx = fx - x0;
  const ty = fy - y0;
  const i00 = (y0 * gw + x0) * 2;
  const i10 = (y0 * gw + x1) * 2;
  const i01 = (y1 * gw + x0) * 2;
  const i11 = (y1 * gw + x1) * 2;
  const d = grid.data;
  const du0 = d[i00] + (d[i10] - d[i00]) * tx;
  const du1 = d[i01] + (d[i11] - d[i01]) * tx;
  const dv0 = d[i00 + 1] + (d[i10 + 1] - d[i00 + 1]) * tx;
  const dv1 = d[i01 + 1] + (d[i11 + 1] - d[i01 + 1]) * tx;
  return [du0 + (du1 - du0) * ty, dv0 + (dv1 - dv0) * ty];
}

export const LiveBrushPreviewCanvas: React.FC<LiveBrushPreviewCanvasProps> = React.memo(
  ({
    afterFrame,
    frameWidth,
    frameHeight,
    canvasTool,
    turingUi,
    repairRadiusNorm,
    repairDrag,
    activeRepairOffset,
    toolHover,
    liquifyWarpGrid,
  }) => {
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const sourceCacheRef = useRef<{
      rgba: Uint8Array;
      width: number;
      height: number;
      canvas: HTMLCanvasElement;
    } | null>(null);
    const dabCanvasRef = useRef<HTMLCanvasElement | null>(null);

    const needsRepairLive =
      canvasTool === 'remove' &&
      Boolean(
        repairDrag ||
          (toolHover &&
            turingUi.repairShowOverlay &&
            (turingUi.repairMode === 'stamp' || turingUi.repairMode === 'patch') &&
            activeRepairOffset),
      );
    const needsLiquifyMesh = canvasTool === 'liquify' && turingUi.liquifyShowMesh;

    useEffect(() => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const cw = Math.max(1, frameWidth);
      const ch = Math.max(1, frameHeight);
      if (canvas.width !== cw || canvas.height !== ch) {
        canvas.width = cw;
        canvas.height = ch;
      }
      ctx.clearRect(0, 0, cw, ch);

      if (!needsRepairLive && !needsLiquifyMesh) return;

      // 1. Liquify deformed mesh overlay
      if (needsLiquifyMesh) {
        const cols = 28;
        const rows = Math.max(12, Math.round((cols * ch) / cw));
        const grid = liquifyWarpGrid;
        ctx.save();
        ctx.lineWidth = Math.max(1, Math.min(cw, ch) * 0.0014);

        const warpPt = (u: number, v: number): [number, number, number] => {
          if (!grid || grid.width === 0 || grid.height === 0) return [u * cw, v * ch, 0];
          const [du, dv] = sampleWarpGrid(grid, u, v);
          // Forward mesh visualization: displaced grid line follows inverse-pull visual shift
          return [(u - du) * cw, (v - dv) * ch, Math.hypot(du, dv)];
        };

        const drawGridLine = (pts: Array<[number, number, number]>) => {
          for (let i = 1; i < pts.length; i++) {
            const p0 = pts[i - 1];
            const p1 = pts[i];
            const disp = Math.max(p0[2], p1[2]);
            ctx.strokeStyle =
              disp > 0.003
                ? `rgba(238, 43, 91, ${Math.min(0.85, 0.32 + disp * 18)})`
                : 'rgba(56, 217, 245, 0.28)';
            ctx.beginPath();
            ctx.moveTo(p0[0], p0[1]);
            ctx.lineTo(p1[0], p1[1]);
            ctx.stroke();
          }
        };

        for (let r = 0; r <= rows; r++) {
          const v = r / rows;
          const pts: Array<[number, number, number]> = [];
          for (let c = 0; c <= cols; c++) pts.push(warpPt(c / cols, v));
          drawGridLine(pts);
        }
        for (let c = 0; c <= cols; c++) {
          const u = c / cols;
          const pts: Array<[number, number, number]> = [];
          for (let r = 0; r <= rows; r++) pts.push(warpPt(u, r / rows));
          drawGridLine(pts);
        }
        ctx.restore();
        return;
      }

      // 2. Ensure cached HTMLCanvasElement of `afterFrame` for zero-copy GPU-accelerated 2D blits
      if (!afterFrame || afterFrame.rgba.length !== afterFrame.width * afterFrame.height * 4) {
        return;
      }
      let srcEntry = sourceCacheRef.current;
      if (
        !srcEntry ||
        srcEntry.rgba !== afterFrame.rgba ||
        srcEntry.width !== afterFrame.width ||
        srcEntry.height !== afterFrame.height
      ) {
        const off = srcEntry?.canvas ?? document.createElement('canvas');
        off.width = afterFrame.width;
        off.height = afterFrame.height;
        const octx = off.getContext('2d');
        if (!octx) return;
        const clamped = new Uint8ClampedArray(afterFrame.rgba.length);
        clamped.set(afterFrame.rgba);
        const imgData = new ImageData(clamped, afterFrame.width, afterFrame.height);
        octx.putImageData(imgData, 0, 0);
        srcEntry = {
          rgba: afterFrame.rgba,
          width: afterFrame.width,
          height: afterFrame.height,
          canvas: off,
        };
        sourceCacheRef.current = srcEntry;
      }

      const minEdge = Math.min(cw, ch);
      const rPx = Math.max(3, repairRadiusNorm * minEdge);
      const feather = Math.max(0.05, 1 - turingUi.repairDensity / 100);
      const opacity = Math.max(0.05, turingUi.repairPressure / 100);
      const sxScale = srcEntry.width / cw;
      const syScale = srcEntry.height / ch;

      // Helper: draw one feathered circular sampled dab onto `ctx`
      const drawSampledDab = (
        dstX: number,
        dstY: number,
        offU: number,
        offV: number,
        dabAlpha: number,
        blendOp: GlobalCompositeOperation,
      ) => {
        const diam = Math.max(4, Math.ceil(rPx * 2 + 2));
        let dabCanvas = dabCanvasRef.current;
        if (!dabCanvas) {
          dabCanvas = document.createElement('canvas');
          dabCanvasRef.current = dabCanvas;
        }
        if (dabCanvas.width !== diam || dabCanvas.height !== diam) {
          dabCanvas.width = diam;
          dabCanvas.height = diam;
        }
        const dctx = dabCanvas.getContext('2d');
        if (!dctx) return;
        const half = diam * 0.5;
        dctx.clearRect(0, 0, diam, diam);
        dctx.globalCompositeOperation = 'source-over';
        dctx.globalAlpha = 1;

        const srcCenterX = (dstX + offU * cw) * sxScale;
        const srcCenterY = (dstY + offV * ch) * syScale;
        const srcR = rPx * sxScale;
        const srcRh = rPx * syScale;
        dctx.drawImage(
          srcEntry!.canvas,
          srcCenterX - srcR,
          srcCenterY - srcRh,
          srcR * 2,
          srcRh * 2,
          half - rPx,
          half - rPx,
          rPx * 2,
          rPx * 2,
        );

        // Apply soft radial alpha mask
        dctx.globalCompositeOperation = 'destination-in';
        const innerR = Math.max(0.5, rPx * (1 - feather * 0.85));
        const grad = dctx.createRadialGradient(half, half, innerR, half, half, rPx);
        grad.addColorStop(0, 'rgba(255,255,255,1)');
        grad.addColorStop(1, 'rgba(255,255,255,0)');
        dctx.fillStyle = grad;
        dctx.fillRect(0, 0, diam, diam);

        ctx.save();
        ctx.globalAlpha = dabAlpha;
        ctx.globalCompositeOperation = blendOp;
        ctx.drawImage(dabCanvas, dstX - half, dstY - half);
        ctx.restore();
      };

      // 2a. Real-time live stroke composite during mouse drag
      if (repairDrag && repairDrag.points.length > 0) {
        const fallbackSpotOffset: [number, number] = (() => {
          const p0 = repairDrag.points[0];
          const shift = Math.min(0.18, repairRadiusNorm * 2.4);
          return [p0[0] > 0.72 ? -shift : shift, p0[1] > 0.72 ? -shift * 0.5 : shift * 0.5];
        })();
        const [offU, offV] = repairDrag.offset ?? fallbackSpotOffset;
        const blendOp =
          turingUi.repairMode === 'stamp' ? mapBlendMode(turingUi.repairBlendMode) : 'source-over';
        const liveAlpha = turingUi.repairMode === 'stamp' ? opacity : Math.min(0.92, opacity);
        for (const pt of repairDrag.points) {
          drawSampledDab(pt[0] * cw, pt[1] * ch, offU, offV, liveAlpha, blendOp);
        }
        return;
      }

      // 2b. Brush-interior Clone Overlay Ghost on hover (before clicking!)
      if (
        toolHover &&
        turingUi.repairShowOverlay &&
        (turingUi.repairMode === 'stamp' || turingUi.repairMode === 'patch') &&
        activeRepairOffset
      ) {
        const ghostAlpha = Math.max(0.1, Math.min(0.95, turingUi.repairOverlayOpacity / 100));
        drawSampledDab(
          toolHover[0] * cw,
          toolHover[1] * ch,
          activeRepairOffset[0],
          activeRepairOffset[1],
          ghostAlpha,
          'source-over',
        );
      }
    }, [
      afterFrame,
      frameWidth,
      frameHeight,
      canvasTool,
      turingUi.repairMode,
      turingUi.repairBlendMode,
      turingUi.repairDensity,
      turingUi.repairPressure,
      turingUi.repairShowOverlay,
      turingUi.repairOverlayOpacity,
      turingUi.liquifyShowMesh,
      repairRadiusNorm,
      repairDrag,
      activeRepairOffset,
      toolHover,
      liquifyWarpGrid,
      needsRepairLive,
      needsLiquifyMesh,
    ]);

    if (!needsRepairLive && !needsLiquifyMesh) return null;

    return (
      <canvas
        ref={canvasRef}
        className="absolute inset-0 w-full h-full pointer-events-none"
      />
    );
  },
);
LiveBrushPreviewCanvas.displayName = 'LiveBrushPreviewCanvas';
