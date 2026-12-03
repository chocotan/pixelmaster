import { describe, expect, it } from 'vitest';
import {
  classifyLiveDelta,
  shouldUseLiveGpuColorShader,
  wbLinearGains,
} from '../state/liveGpuPreview';
import type { AdjustParams } from '../types/editor';

function makeBase(): AdjustParams {
  return {
    crop: {
      rect: { x: 0, y: 0, width: 1, height: 1 },
      aspect: { kind: 'original' },
      quarterTurns: 0,
      straighten: 0,
      flipH: false,
      flipV: false,
    },
    exposure: 0,
    brightness: 0,
    contrast: 0,
    highlights: 0,
    shadows: 0,
    whites: 0,
    blacks: 0,
    kelvin: 0,
    temperature: 0,
    tint: 0,
    vibrance: 0,
    saturation: 0,
    vignette: 0,
    faceSlim: 32,
    hegu: 0,
    retouchTextured: 48,
    retouchCw: 92,
    clarity: 0,
  } as unknown as AdjustParams;
}

describe('classifyLiveDelta', () => {
  it('returns none when params are unchanged', () => {
    const base = makeBase();
    expect(classifyLiveDelta(base, { ...base })).toEqual({ kind: 'none' });
  });

  it('classifies pure basic color/tone slider drags with exact WB gains and OkLCh vib/sat bounds', () => {
    const base = makeBase();
    const res = classifyLiveDelta(base, {
      ...base,
      exposure: 0.5,
      brightness: 20,
      contrast: 12,
      temperature: 60,
      tint: -40,
      vibrance: 45,
      saturation: 30,
      vignette: -15,
    });
    expect(res.kind).toBe('color');
    if (res.kind === 'color') {
      expect(res.delta.baseExposure).toBeCloseTo(0);
      expect(res.delta.liveExposure).toBeCloseTo(0.5);
      expect(res.delta.brightness).toBe(20);
      expect(res.delta.baseContrast).toBe(0);
      expect(res.delta.liveContrast).toBe(12);
      expect(res.delta.vignette).toBe(-15);
      expect(res.delta.baseVibrance).toBe(0);
      expect(res.delta.liveVibrance).toBe(45);
      expect(res.delta.baseSaturation).toBe(0);
      expect(res.delta.liveSaturation).toBe(30);
      const expectedGains = wbLinearGains(60, -40);
      expect(res.delta.wbGains[0]).toBeCloseTo(expectedGains[0], 5);
      expect(res.delta.wbGains[1]).toBeCloseTo(expectedGains[1], 5);
      expect(res.delta.wbGains[2]).toBeCloseTo(expectedGains[2], 5);
      // Warm temperature increases R/B ratio and preserves neutral luminance
      expect(expectedGains[0]).toBeGreaterThan(expectedGains[2]);
      expect(
        0.2126 * expectedGains[0] + 0.7152 * expectedGains[1] + 0.0722 * expectedGains[2],
      ).toBeCloseTo(1.0, 5);
    }
  });

  it('falls back to Halide when lifting saturation out of near-grayscale settled frame', () => {
    const base = { ...makeBase(), saturation: -100 };
    expect(classifyLiveDelta(base, { ...base, saturation: 20 })).toEqual({ kind: 'other' });
  });

  it('classifies face/body warp drags for 0.6ms displacement-grid WebGL2 preview', () => {
    const base = makeBase();
    expect(classifyLiveDelta(base, { ...base, faceSlim: 65 })).toEqual({ kind: 'warp' });
    expect(classifyLiveDelta(base, { ...base, faceSlim: 65, hegu: 20 })).toEqual({ kind: 'warp' });
  });

  it('classifies single AI retouch strength drags for 2-endpoint GPU blend preview', () => {
    const base = makeBase();
    expect(classifyLiveDelta(base, { ...base, retouchTextured: 72 })).toEqual({
      kind: 'retouchSingle',
      field: 'retouchTextured',
      value: 72,
    });
  });

  it('falls back to other when non-GPU fields or mixed categories change', () => {
    const base = makeBase();
    expect(classifyLiveDelta(base, { ...base, clarity: 25 })).toEqual({ kind: 'other' });
    expect(classifyLiveDelta(base, { ...base, exposure: 0.4, faceSlim: 50 })).toEqual({
      kind: 'other',
    });
    expect(
      classifyLiveDelta(base, { ...base, retouchTextured: 60, retouchCw: 50 }),
    ).toEqual({ kind: 'other' });
  });

  it('bypasses post-sRGB WebGL2 color shader on GPU backends and RAW photos', () => {
    expect(shouldUseLiveGpuColorShader('cuda', false)).toBe(false);
    expect(shouldUseLiveGpuColorShader('cuda', true)).toBe(false);
    expect(shouldUseLiveGpuColorShader('opencl', false)).toBe(false);
    expect(shouldUseLiveGpuColorShader(undefined, false)).toBe(false);
    expect(shouldUseLiveGpuColorShader('cpu', true)).toBe(false);
    expect(shouldUseLiveGpuColorShader('cpu', false)).toBe(true);
  });
});
