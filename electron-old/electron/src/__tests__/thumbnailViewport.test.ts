import { describe, expect, it } from 'vitest';
import {
  buildPrioritizedThumbnailQueue,
  computeGridWindow,
  computeHorizontalStripWindow,
} from '../state/thumbnailViewport';

describe('lazy visible-window thumbnail selection', () => {
  const photos = Array.from({ length: 100 }, (_, i) => `/photos/img_${i}.arw`);

  it('selects only visible filmstrip cards plus a small neighbor overscan', () => {
    const win = computeHorizontalStripWindow(photos, 700, 350, 70, 3);
    // scrollLeft=700 -> starts at index 10; 350px fits through index 15
    expect(win.visiblePaths).toEqual(photos.slice(10, 16));
    expect(win.neighborPaths).toEqual([
      photos[16],
      photos[9],
      photos[17],
      photos[8],
      photos[18],
      photos[7],
    ]);
    expect(win.visiblePaths.length + win.neighborPaths.length).toBeLessThan(15);
  });

  it('computes grid visible rows + neighbor overscan without queuing the full folder', () => {
    const win = computeGridWindow(photos, 400, 400, 1200, 190, 200, 14, 1);
    expect(win.visiblePaths.length).toBeGreaterThan(0);
    expect(win.visiblePaths.length + win.neighborPaths.length).toBeLessThan(35);
    expect(win.visiblePaths).not.toContain(photos[0]);
    expect(win.visiblePaths).not.toContain(photos[99]);
  });

  it('deduplicates windows and prioritizes active and visible photos ahead of neighbors', () => {
    const strip = { visiblePaths: [photos[2], photos[3]], neighborPaths: [photos[4], photos[1]] };
    const grid = { visiblePaths: [photos[3], photos[5]], neighborPaths: [photos[6]] };
    const existing = { [photos[1]]: 'data:cached' };
    const queue = buildPrioritizedThumbnailQueue([strip, grid], existing, [photos[10]]);
    expect(queue).toEqual([photos[10], photos[2], photos[3], photos[5], photos[4], photos[6]]);
  });
});
