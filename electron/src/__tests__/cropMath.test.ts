import { describe, expect, it } from 'vitest';
import type { CropSettings } from '../types/editor';
import {
  constrainCrop,
  displayRectToSourceRect,
  dragCropInDisplaySpace,
  fitCropToAspect,
  isCropWithinImage,
  sourceRectToDisplayRect,
} from '../state/cropMath';

const defaultCrop = (): CropSettings => ({
  rect: { x: 0, y: 0, width: 1, height: 1 },
  aspect: { kind: 'free' },
  quarterTurns: 0,
  straighten: 0,
  flipH: false,
  flipV: false,
});

describe('cropMath 1:1 parity with Rust engine crop.rs', () => {
  it('fits custom 1-inch ID aspect ratio accurately and keeps corners inside image', () => {
    const fitted = fitCropToAspect(
      defaultCrop(),
      { kind: 'custom', width: 25, height: 35 },
      1280,
      896,
    );
    const outW = fitted.rect.width * 1280;
    const outH = fitted.rect.height * 896;
    expect(outW / outH).toBeCloseTo(25 / 35, 5);
    expect(isCropWithinImage(fitted, 1280, 896)).toBe(true);
  });

  it('auto-inscribes crop rect inside rotated bounds for any straighten angle', () => {
    for (const angle of [-30, -12.5, 8.3, 25, 45]) {
      const constrained = constrainCrop(
        { ...defaultCrop(), straighten: angle },
        1600,
        1066,
      );
      expect(isCropWithinImage(constrained, 1600, 1066)).toBe(true);
      expect(constrained.rect.width).toBeGreaterThan(0.1);
      expect(constrained.rect.height).toBeGreaterThan(0.1);
    }
  });

  it('round-trips sourceRectToDisplayRect and displayRectToSourceRect across all turns & flips', () => {
    const sample = { x: 0.12, y: 0.18, width: 0.55, height: 0.42 };
    for (const turns of [0, 1, 2, 3]) {
      for (const flipH of [false, true]) {
        for (const flipV of [false, true]) {
          const disp = sourceRectToDisplayRect(sample, turns, flipH, flipV);
          const back = displayRectToSourceRect(disp, turns, flipH, flipV);
          expect(back.x).toBeCloseTo(sample.x, 6);
          expect(back.y).toBeCloseTo(sample.y, 6);
          expect(back.width).toBeCloseTo(sample.width, 6);
          expect(back.height).toBeCloseTo(sample.height, 6);
        }
      }
    }
  });

  it('maintains locked 1:1 aspect ratio when dragging corners and edges even when rotated 90 deg', () => {
    const start = fitCropToAspect(
      { ...defaultCrop(), quarterTurns: 1, flipH: true },
      { kind: 'square' },
      1500,
      1000,
    );
    for (const handle of ['nw', 'ne', 'sw', 'se', 'n', 's', 'w', 'e'] as const) {
      const dragged = dragCropInDisplaySpace(start, handle, -0.05, 0.04, 1500, 1000);
      expect(isCropWithinImage(dragged, 1500, 1000)).toBe(true);
      // After 90 deg turn, native output W = rect.height * 1000, H = rect.width * 1500
      const outW = dragged.rect.height * 1000;
      const outH = dragged.rect.width * 1500;
      expect(outW / outH).toBeCloseTo(1, 5);
    }
  });
});
