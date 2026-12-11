import { describe, expect, it, vi } from 'vitest';
import {
  classifyLiveDelta,
  geometryChanged,
  warpParamsJson,
  shouldUseLiveGpuColorShader,
  wbLinearGains,
} from '../state/liveGpuPreview';
import { isSdkCancellationError } from '../state/renderHelpers';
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

describe('current backend capabilities', () => {
  it('serializes only native warp dependencies, without traversing local banks', () => {
    const bank=new Array(4070).fill(0);Object.assign(bank,{toJSON:()=>{throw new Error('large bank traversed');}});
    const params={...makeBase(),activeFace:2,face3dPitch:11,localAdjustBank:bank} as AdjustParams;
    const stringify=vi.spyOn(JSON,'stringify');
    const json=warpParamsJson(params);
    expect(warpParamsJson(params)).toBe(json);expect(stringify).toHaveBeenCalledTimes(1);stringify.mockRestore();
    const geometry=JSON.parse(json);expect(geometry).toMatchObject({activeFace:2,face3dPitch:11,faceSlim:32,crop:params.crop});
    expect(geometry.localAdjustBank).toBeUndefined();
  });
  it('always keeps WebGL2 live color shader active for wgpu and cpu backends even on fast cached base_hit', () => {
    expect(shouldUseLiveGpuColorShader('wgpu-vulkan',true,700,'Cpu')).toBe(true);
    expect(shouldUseLiveGpuColorShader('wgpu-dx12',false,20,'Cuda')).toBe(true);
    expect(shouldUseLiveGpuColorShader('wgpu-vulkan',false,1.5,'Cuda')).toBe(true);
    expect(shouldUseLiveGpuColorShader('wgpu-vulkan',false,90,'Cuda')).toBe(true);
  });
  it.each(['skinTexture', 'skinTemperature', 'retouchHairColorUnify'])(
    'keeps both signed branches of %s native', (field) => {
      const base = { ...makeBase(), [field]: 0 };
      for (const value of [-100, -1, 1, 100]) {
        expect(classifyLiveDelta(base, { ...base, [field]: value })).toEqual({ kind: 'other' });
      }
    },
  );
  it.each(['distortion', 'keystoneV', 'keystoneH', 'rotate', 'zoom'] as const)(
    'tracks %s in geometry and relative-grid identity, while its edits remain native', (field) => {
      const base = { ...makeBase(), rotate: 0, zoom: 1, distortion: 0, keystoneV: 0, keystoneH: 0 };
      const next = { ...base, [field]: 0.5 };
      expect(geometryChanged(base, next)).toBe(true);
      expect(warpParamsJson(base)).not.toBe(warpParamsJson(next));
      expect(JSON.parse(warpParamsJson(next))[field]).toBe(0.5);
      expect(classifyLiveDelta(base, next)).toEqual({ kind: 'other' });
    },
  );

  it('tracks 3D edits as geometry, while beauty changes leave geometry unchanged', () => {
    const base={...makeBase(),face3dPitch:0,face3dYaw:0,face3dRoll:0,smile3d:0};
    for(const field of ['face3dPitch','face3dYaw','face3dRoll','smile3d']) {
      const next={...base,[field]:20};expect(classifyLiveDelta(base,next)).toEqual({kind:'warp'});expect(geometryChanged(base,next)).toBe(true);
    }
    expect(geometryChanged(base,{...base,skinSmooth:20})).toBe(false);
  });
});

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

  it.each(['retouchTextured', 'retouchBlemish', 'retouchHairStrand', 'skinTonePresetAmount'])(
    'leaves %s strength changes to the native recipe', (field) => {
      const base = makeBase();
      expect(classifyLiveDelta(base, { ...base, [field]: 72 })).toEqual({ kind: 'other' });
    },
  );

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

  it('uses WebGL2 color shader on CPU for both RAW and raster while bypassing GPU backends', () => {
    expect(shouldUseLiveGpuColorShader('cuda', false)).toBe(false);
    expect(shouldUseLiveGpuColorShader('cuda', true)).toBe(false);
    expect(shouldUseLiveGpuColorShader('opencl', false)).toBe(false);
    expect(shouldUseLiveGpuColorShader(undefined, false)).toBe(false);
    expect(shouldUseLiveGpuColorShader('cpu', true)).toBe(true);
    expect(shouldUseLiveGpuColorShader('cpu', false)).toBe(true);
  });
});

describe('isSdkCancellationError', () => {
  it('matches wrapped IPC SDK cancellation errors while rejecting genuine codec errors', () => {
    expect(
      isSdkCancellationError(
        "Error: Error invoking remote method 'pm:renderPreview': Error: SDK operation cancelled (generation 13 -> 14)",
      ),
    ).toBe(true);
    expect(isSdkCancellationError(new Error('SDK operation cancelled (generation 0 -> 1)'))).toBe(
      true,
    );
    expect(isSdkCancellationError(Object.assign(new Error('cancelled'), { code: 'Cancelled' }))).toBe(
      true,
    );
    expect(
      isSdkCancellationError('codec failed: SDK operation cancelled text inside image metadata'),
    ).toBe(false);
    expect(isSdkCancellationError('AI 精修模型未配置')).toBe(false);
  });
});
