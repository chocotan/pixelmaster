import React, { useEffect, useRef } from 'react';
import type { LiveGpuWarpGrid } from './webglRenderer';

interface LiquifyMeshOverlayProps {
  frameWidth: number;
  frameHeight: number;
  displayWidth?: number;
  displayHeight?: number;
  grid: LiveGpuWarpGrid | null;
}

function sampleGrid(grid: LiveGpuWarpGrid, u: number, v: number): [number, number] {
  const fx = Math.max(0, Math.min(grid.width - 1, u * grid.width - 0.5));
  const fy = Math.max(0, Math.min(grid.height - 1, v * grid.height - 0.5));
  const x = Math.floor(fx), y = Math.floor(fy);
  const tx = fx - x, ty = fy - y;
  const index = (cx: number, cy: number) => (cy * grid.width + cx) * 2;
  const a = index(x, y), b = index(Math.min(grid.width - 1, x + 1), y);
  const c = index(x, Math.min(grid.height - 1, y + 1));
  const d = index(Math.min(grid.width - 1, x + 1), Math.min(grid.height - 1, y + 1));
  const sample = (channel: number) => {
    const top = grid.data[a + channel] * (1 - tx) + grid.data[b + channel] * tx;
    const bottom = grid.data[c + channel] * (1 - tx) + grid.data[d + channel] * tx;
    return top * (1 - ty) + bottom * ty;
  };
  return [sample(0), sample(1)];
}

/** Native deformation diagnostics only; photo pixels belong to the viewport snapshot. */
export const LiquifyMeshOverlay: React.FC<LiquifyMeshOverlayProps> = React.memo(({ frameWidth, frameHeight, displayWidth, displayHeight, grid }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const dpr = Math.min(2, Math.max(1, typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1));
    const cssW = displayWidth && displayWidth > 0 ? displayWidth : frameWidth;
    const cssH = displayHeight && displayHeight > 0 ? displayHeight : frameHeight;
    const scale = Math.min(1, 1920 / Math.max(1, cssW * dpr, cssH * dpr));
    const width = Math.max(1, Math.round(cssW * dpr * scale));
    const height = Math.max(1, Math.round(cssH * dpr * scale));
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    ctx.clearRect(0, 0, width, height);
    const validGrid = grid && grid.width > 0 && grid.height > 0 && grid.data.length === grid.width * grid.height * 2 ? grid : null;
    const cols = 28, rows = Math.max(12, Math.round(cols * height / width));
    ctx.lineWidth = Math.max(1, 1.15 * dpr * scale);
    const point = (u: number, v: number): [number, number, number] => {
      const [du, dv] = validGrid ? sampleGrid(validGrid, u, v) : [0, 0];
      return [(u - du) * width, (v - dv) * height, Math.hypot(du, dv)];
    };
    const line = (points: Array<[number, number, number]>) => {
      for (let i = 1; i < points.length; i++) {
        const a = points[i - 1], b = points[i], displacement = Math.max(a[2], b[2]);
        ctx.strokeStyle = displacement > 0.003
          ? `rgba(238, 43, 91, ${Math.min(0.85, 0.32 + displacement * 18)})`
          : 'rgba(56, 217, 245, 0.28)';
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
      }
    };
    for (let row = 0; row <= rows; row++) line(Array.from({ length: cols + 1 }, (_, col) => point(col / cols, row / rows)));
    for (let col = 0; col <= cols; col++) line(Array.from({ length: rows + 1 }, (_, row) => point(col / cols, row / rows)));
  }, [frameWidth, frameHeight, displayWidth, displayHeight, grid]);
  return <canvas ref={canvasRef} data-testid="pm-liquify-mesh" className="absolute inset-0 w-full h-full pointer-events-none" />;
});
LiquifyMeshOverlay.displayName = 'LiquifyMeshOverlay';
