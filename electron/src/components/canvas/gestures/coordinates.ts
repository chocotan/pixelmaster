import type { MouseEvent } from 'react';

export type Point = [number, number];
export interface ImagePointer {
  box: DOMRect;
  point: Point;
  inside: boolean;
}

// Brushes require an inside hit. Handles and drag endpoints clamp to the image edge.
export function imagePointer(image: HTMLElement | null, { clientX, clientY }: MouseEvent): ImagePointer | null {
  const box = image?.getBoundingClientRect();
  if (!box || box.width <= 0 || box.height <= 0) return null;
  const x = (clientX - box.left) / box.width;
  const y = (clientY - box.top) / box.height;
  return {
    box,
    inside: clientX >= box.left && clientX <= box.right && clientY >= box.top && clientY <= box.bottom,
    point: [Math.min(1, Math.max(0, x)), Math.min(1, Math.max(0, y))],
  };
}

export function strokePath(points: Point[], width: number, height: number, [dx, dy]: Point = [0, 0]) {
  if (points.length === 1) {
    const x = (points[0][0] + dx) * width;
    const y = (points[0][1] + dy) * height;
    return `M ${x} ${y} L ${x + 0.01} ${y}`;
  }
  return points.map(([x, y], i) => `${i === 0 ? 'M' : 'L'} ${(x + dx) * width} ${(y + dy) * height}`).join(' ');
}

export function shouldSample(points: Point[], [x, y]: Point, radius: number, minStep = 0.0025) {
  const last = points[points.length - 1];
  return !last || Math.hypot(x - last[0], y - last[1]) >= Math.max(minStep, radius * 0.25);
}
