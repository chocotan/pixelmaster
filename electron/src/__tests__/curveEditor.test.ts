import { describe, expect, it } from 'vitest';
import {
  buildSmoothCurvePath,
  evalMonotoneCubic,
  moveCurvePoint,
  removeInteriorCurvePoint,
} from '../components/CurveEditor';
import type { CurvePoint } from '../types/editor';

const identity: CurvePoint[] = [[0, 0], [1, 1]];

// The native CurveBank samples this same Hermite contract at i / (samples - 1).
function sampleLut(points: CurvePoint[], samples = 256) {
  return Array.from({ length: samples }, (_, i) => evalMonotoneCubic(points, i / (samples - 1)));
}

describe('point curve input black and white points', () => {
  it('moves the white point from input 255 to 192 and clips all higher LUT inputs', () => {
    const points = moveCurvePoint(identity, 1, [192 / 255, 1]);
    expect(points).toEqual([[0, 0], [192 / 255, 1]]);
    expect(identity).toEqual([[0, 0], [1, 1]]);
    const lut = sampleLut(points);
    expect(lut[96]).toBeCloseTo(0.5, 12);
    expect(lut.slice(192)).toEqual(Array(64).fill(1));
    expect(evalMonotoneCubic(points, 2)).toBe(1);
    expect(buildSmoothCurvePath(points)).toContain('L 256.00 0.00');
  });

  it('moves the black point to input 64 and clips the lower LUT inputs', () => {
    const points = moveCurvePoint(identity, 0, [64 / 255, 0]);
    expect(points).toEqual([[64 / 255, 0], [1, 1]]);
    const lut = sampleLut(points);
    expect(lut.slice(0, 65)).toEqual(Array(65).fill(0));
    expect(lut[255]).toBe(1);
    expect(evalMonotoneCubic(points, -1)).toBe(0);
  });

  it('extends each endpoint output value outside the control-point domain', () => {
    let points = moveCurvePoint(identity, 0, [64 / 255, 0.2]);
    points = moveCurvePoint(points, 1, [192 / 255, 0.8]);
    const lut = sampleLut(points);
    expect(lut.slice(0, 65)).toEqual(Array(65).fill(0.2));
    expect(lut.slice(192)).toEqual(Array(64).fill(0.8));
    expect(lut.every((y) => Number.isFinite(y) && y >= 0 && y <= 1)).toBe(true);
    expect(lut.every((y, i) => i === 0 || y >= lut[i - 1])).toBe(true);
    expect(removeInteriorCurvePoint(points, 0)).toBe(points);
    expect(removeInteriorCurvePoint(points, 1)).toBe(points);
  });

  it.each([0, 1, 2])('keeps dragged point %i between its neighbours', (idx) => {
    const points: CurvePoint[] = [[0, 0], [0.5, 0.6], [1, 1]];
    for (const x of [-1, 2]) {
      const moved = moveCurvePoint(points, idx, [x, 0.4]);
      expect(moved.every(([px, py]) => px >= 0 && px <= 1 && py >= 0 && py <= 1)).toBe(true);
      expect(moved.every(([px], i) => i === 0 || px > moved[i - 1][0])).toBe(true);
      points.forEach((point, i) => {
        if (i !== idx) expect(moved[i]).toBe(point);
      });
    }
  });

  it('preserves spacing for normal interior points and supports densely spaced presets', () => {
    const points: CurvePoint[] = [[0, 0], [0.5, 0.6], [1, 1]];
    expect(moveCurvePoint(points, 1, [-1, 0.4])[1][0]).toBe(0.01);
    expect(moveCurvePoint(points, 1, [2, 0.4])[1][0]).toBe(0.99);
    for (const dense of [
      [[0, 0], [0.002, 0.5], [0.004, 1]],
      [[0.996, 0], [0.998, 0.5], [1, 1]],
    ] as CurvePoint[][]) {
      for (let idx = 0; idx < dense.length; idx += 1) {
        for (const x of [-1, 2]) {
          const moved = moveCurvePoint(dense, idx, [x, 0.5]);
          expect(moved.every(([px]) => px >= 0 && px <= 1)).toBe(true);
          expect(moved.every(([px], i) => i === 0 || px > moved[i - 1][0])).toBe(true);
        }
      }
    }
  });

  it('clamps finite values and rejects nonfinite drag coordinates', () => {
    expect(moveCurvePoint(identity, 0, [-1, -1])[0]).toEqual([0, 0]);
    expect(moveCurvePoint(identity, 1, [2, 2])[1]).toEqual([1, 1]);
    for (const value of [NaN, Infinity, -Infinity]) {
      expect(moveCurvePoint(identity, 1, [value, 1])).toBe(identity);
      expect(moveCurvePoint(identity, 0, [0, value])).toBe(identity);
    }
  });
});
