import { describe, expect, it } from 'vitest';
import type { CropAspect, CropSettings } from '../types/editor';
import {
  aspectRatioValue,
  constrainCrop,
  displayRectToSourceRect,
  dragCropInDisplaySpace,
  fitCropToAspect,
  isCropWithinImage,
  rotateCropQuarter,
  sourceRectToDisplayRect,
  swapCropOrientation,
} from '../state/cropMath';

const defaultCrop = (): CropSettings => ({
  rect: { x: 0, y: 0, width: 1, height: 1 },
  aspect: { kind: 'free' },
  quarterTurns: 0,
  straighten: 0,
  flipH: false,
  flipV: false,
});

const outputRatio = (crop: CropSettings, w: number, h: number) => {
  const ratio = crop.rect.width * w / (crop.rect.height * h);
  return crop.quarterTurns % 2 === 0 ? ratio : 1 / ratio;
};

describe('cropMath 1:1 parity with Rust engine crop.rs', () => {
  it('swaps free crop pixel dimensions on portrait and landscape sources across rotations and flips', () => {
    for (const [w, h] of [[4688, 7032], [6000, 4000]]) {
      for (const quarterTurns of [0, 1, 2, 3]) {
        for (const flipH of [false, true]) {
          for (const flipV of [false, true]) {
            const start: CropSettings = {
              ...defaultCrop(), quarterTurns, flipH, flipV,
              rect: { x: 0.2, y: 0.2, width: 0.4, height: 0.35 },
            };
            const swapped = swapCropOrientation(start, w, h);
            expect(outputRatio(swapped, w, h)).toBeCloseTo(1 / outputRatio(start, w, h), 10);
            expect(swapped.aspect.kind).toBe('free');
            expect(swapped.rect.x + swapped.rect.width / 2).toBeCloseTo(0.4, 10);
            expect(swapped.rect.y + swapped.rect.height / 2).toBeCloseTo(0.375, 10);
            expect(isCropWithinImage(swapped, w, h)).toBe(true);
            const restored = swapCropOrientation(swapped, w, h);
            expect(restored.rect.width).toBeCloseTo(start.rect.width, 10);
            expect(restored.rect.height).toBeCloseTo(start.rect.height, 10);
          }
        }
      }
    }
  });

  it('fits swapped free crops into non-square source bounds without losing the reciprocal ratio', () => {
    for (const [w, h] of [[4688, 7032], [6000, 4000]]) {
      const start = defaultCrop();
      const swapped = swapCropOrientation(start, w, h);
      expect(outputRatio(swapped, w, h)).toBeCloseTo(h / w, 10);
      expect(Math.max(swapped.rect.width, swapped.rect.height)).toBeCloseTo(1, 10);
      expect(swapped.rect.x + swapped.rect.width / 2).toBeCloseTo(0.5, 10);
      expect(swapped.rect.y + swapped.rect.height / 2).toBeCloseTo(0.5, 10);
      expect(isCropWithinImage(swapped, w, h)).toBe(true);
    }
  });

  const aspects: CropAspect[] = [
    { kind: 'free' }, { kind: 'original' }, { kind: 'square' },
    { kind: 'fourThree' }, { kind: 'sixteenNine' },
    { kind: 'custom', width: 25, height: 35 },
    { kind: 'custom', width: 100, height: 1 },
  ];

  it('quarter turns preserve the selected source region and rotate fixed ratios in both directions', () => {
    for (const [w, h] of [[4688, 7032], [6000, 4000]]) {
      for (const quarterTurns of [0, 1, 2, 3]) {
        for (const aspect of aspects) {
          const start = fitCropToAspect(
            { ...defaultCrop(), quarterTurns, straighten: 17, flipH: true }, aspect, w, h,
          );
          for (const clockwise of [false, true]) {
            const rotated = rotateCropQuarter(start, clockwise, w, h);
            expect(rotated.rect).toEqual(start.rect);
            expect(rotated.straighten).toBe(start.straighten);
            expect(rotated.flipH).toBe(start.flipH);
            expect(outputRatio(rotated, w, h)).toBeCloseTo(1 / outputRatio(start, w, h), 8);
            const locked = aspectRatioValue(rotated.aspect, w, h, rotated.quarterTurns);
            if (locked !== null) expect(outputRatio(rotated, w, h)).toBeCloseTo(locked, 8);
            expect(isCropWithinImage(rotated, w, h)).toBe(true);
            expect(rotateCropQuarter(rotated, !clockwise, w, h).rect).toEqual(start.rect);
          }
        }
      }
    }
  });

  it('swaps fixed ratios using their exact value rather than rounded output dimensions', () => {
    for (const aspect of aspects.filter((a) => a.kind !== 'free')) {
      const start = fitCropToAspect({ ...defaultCrop(), quarterTurns: 1 }, aspect, 1280, 897);
      const swapped = swapCropOrientation(start, 1280, 897);
      expect(outputRatio(swapped, 1280, 897)).toBeCloseTo(1 / outputRatio(start, 1280, 897), 10);
      expect(isCropWithinImage(swapped, 1280, 897)).toBe(true);
    }
    const idPhoto = fitCropToAspect(defaultCrop(), { kind: 'custom', width: 25, height: 35 }, 4688, 7032);
    expect(swapCropOrientation(idPhoto, 4688, 7032).aspect).toEqual({ kind: 'custom', width: 35, height: 25 });
  });

  it('does not expand valid crops smaller than the handle drag minimum when reconstraining or swapping', () => {
    const narrow: CropSettings = {
      ...defaultCrop(), rect: { x: 0.97, y: 0.2, width: 0.02, height: 0.4 },
    };
    expect(constrainCrop(narrow, 4688, 7032).rect).toEqual(narrow.rect);
    const fitted = fitCropToAspect(defaultCrop(), { kind: 'custom', width: 100, height: 1 }, 4688, 7032);
    expect(constrainCrop(fitted, 4688, 7032).rect).toEqual(fitted.rect);
    const free: CropSettings = { ...fitted, aspect: { kind: 'free' } };
    expect(outputRatio(swapCropOrientation(free, 4688, 7032), 4688, 7032)).toBeCloseTo(0.01, 10);
  });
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
