import type { AdjustParams } from '../types/editor';
import type { LiveGpuColorDelta } from '../components/CanvasViewport';

const GPU_COLOR_FIELDS = new Set<string>([
  'exposure',
  'brightness',
  'contrast',
  'highlights',
  'shadows',
  'whites',
  'blacks',
  'temperature',
  'tint',
  'vibrance',
  'saturation',
  'vignette',
]);

const COORDINATE_FIELDS = ['rotate', 'zoom', 'distortion', 'keystoneV', 'keystoneH'] as const;

const GPU_WARP_FIELDS = new Set<string>([
  'face3dPitch', 'face3dYaw', 'face3dRoll', 'smile3d',
  'faceSlim',
  'faceSlimLeft',
  'faceSlimRight',
  'faceFluency',
  'faceSmall',
  'vFace',
  'chinLen',
  'chinSharp',
  'eyeSize',
  'eyeDist',
  'noseSize',
  'mouthSize',
  'mouthWidth',
  'quangu',
  'hegu',
  'faceWidth',
  'temple',
  'dianxiaba',
  'shouxiaba',
  'eyeWidth',
  'eyeHeight',
  'eyeTilt',
  'eyeCornerIn',
  'eyeCornerOut',
  'eyeLidDown',
  'noseLen',
  'noseTip',
  'noseWing',
  'noseBridge',
  'noseRoot',
  'mouthPos',
  'upperLip',
  'lowerLip',
  'browHeight',
  'browThick',
  'browLen',
  'browTilt',
  'browTail',
  'hairline',
  'hairCrown',
  'hairVolume',
  'hairVolumeLeft',
  'hairVolumeRight',
  'gumReduce',
  'gumReduceLeft',
  'gumReduceRight',
  'eyeSym',
  'eyeSymHori',
  'eyeSymSize',
  'eyeSymRef',
  'symLiquify',
  'smile',
  'bodySlim',
  'bodySlimInc',
  'bodyHeight',
  'littleHead',
  'neckLen',
  'slimNeck',
  'swanNeck',
  'rightShoulder',
  'slimArm',
  'slimWaist',
  'hips',
  'thigh',
  'calf',
  'pregnantProtect',
  'longLegs',
  'vFaceLeft',
  'vFaceRight',
  'templeLeft',
  'templeRight',
  'faceWidthLeft',
  'faceWidthRight',
  'quanguLeft',
  'quanguRight',
  'heguLeft',
  'heguRight',
  'chinSharpLeft',
  'chinSharpRight',
  'shortFace',
  'chinTuck',
  'philtrum',
  'midFace',
  'lowerFace',
  'foreheadWidth',
  'foreheadHeight',
  'pupilSize',
  'eyePos',
  'noseShift',
  'mouthShift',
  'mouthM',
  'mouthTilt',
  'browDist',
  'browShape',
  'bodyFluency',
  'chestEnlarge',
  'chestLift',
  'shoulderWidth',
  'waistLen',
  'upperBodyLen',
  'longLegsThigh',
  'longLegsCalf',
  'eyeSizeLeft',
  'eyeSizeRight',
  'pupilSizeLeft',
  'pupilSizeRight',
  'eyeHeightLeft',
  'eyeHeightRight',
  'eyeWidthLeft',
  'eyeWidthRight',
  'eyePosLeft',
  'eyePosRight',
  'eyeCornerInLeft',
  'eyeCornerInRight',
  'eyeCornerOutLeft',
  'eyeCornerOutRight',
  'eyeLidDownLeft',
  'eyeLidDownRight',
  'eyeTiltLeft',
  'eyeTiltRight',
  'browThickLeft',
  'browThickRight',
  'browTiltLeft',
  'browTiltRight',
  'browHeightLeft',
  'browHeightRight',
  'browShapeLeft',
  'browShapeRight',
  'browLenLeft',
  'browLenRight',
  'browTailLeft',
  'browTailRight',
]);

export type LiveDeltaKind =
  | { kind: 'none' }
  | { kind: 'color'; delta: LiveGpuColorDelta }
  | { kind: 'warp' }
  | { kind: 'other' };

function sameValue(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (typeof a === 'number' && typeof b === 'number') {
    return Math.abs(a - b) <= 1e-6;
  }
  if (Array.isArray(a) && Array.isArray(b)) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (!sameValue(a[i], b[i])) return false;
    }
    return true;
  }
  if (a && b && typeof a === 'object' && typeof b === 'object') {
    const ka = Object.keys(a as Record<string, unknown>);
    const kb = Object.keys(b as Record<string, unknown>);
    if (ka.length !== kb.length) return false;
    for (const k of ka) {
      if (!sameValue((a as Record<string, unknown>)[k], (b as Record<string, unknown>)[k])) {
        return false;
      }
    }
    return true;
  }
  return false;
}

/**
 * Fast O(N_fields) classifier comparing the last settled frame's `AdjustParams`
 * against the live drag `AdjustParams` (zero JSON.stringify).
 * Determines whether the WebGL2 interactive shader can display the drag at 120 FPS
 * without a full 11 MB RGBA IPC round-trip.
 */
/** Exact JS mirror of Rust `pm_render_contract::color::wb_linear_gains` (legacy parity). */
export function wbLinearGains(temperature: number, tint: number): [number, number, number] {
  const t = Math.max(-1, Math.min(1, temperature / 100));
  const g = Math.max(-1, Math.min(1, tint / 100));
  const rr = Math.exp(0.62 * t + 0.30 * g);
  const gr = Math.exp(0.04 * t - 0.34 * g);
  const br = Math.exp(-0.88 * t + 0.28 * g);
  const norm = 1.0 / (0.2126 * rr + 0.7152 * gr + 0.0722 * br);
  return [rr * norm, gr * norm, br * norm];
}

const warpJsonCache=new WeakMap<AdjustParams,string>();
/** Native relative-warp evaluation consumes geometry, active face and crop only. */
export function warpParamsJson(params:AdjustParams):string {
  const cached=warpJsonCache.get(params);if(cached)return cached;
  const geometry:Record<string,unknown>={crop:params.crop,activeFace:params.activeFace};
  for(const field of [...GPU_WARP_FIELDS, ...COORDINATE_FIELDS])geometry[field]=params[field as keyof AdjustParams];
  const json=JSON.stringify(geometry);warpJsonCache.set(params,json);return json;
}

export function geometryChanged(base: AdjustParams, next: AdjustParams): boolean {
  if (!sameValue(base.crop,next.crop) || base.activeFace!==next.activeFace) return true;
  for (const field of [...GPU_WARP_FIELDS, ...COORDINATE_FIELDS]) {
    if (!sameValue(base[field as keyof AdjustParams],next[field as keyof AdjustParams])) return true;
  }
  return false;
}

export function classifyLiveDelta(base: AdjustParams, live: AdjustParams): LiveDeltaKind {
  let hasColor = false;
  let hasWarp = false;

  const baseRec = base as unknown as Record<string, unknown>;
  const liveRec = live as unknown as Record<string, unknown>;
  const keys = Object.keys(liveRec);

  for (let i = 0; i < keys.length; i++) {
    const k = keys[i];
    if (sameValue(baseRec[k], liveRec[k])) continue;
    if (GPU_COLOR_FIELDS.has(k)) {
      hasColor = true;
    } else if (GPU_WARP_FIELDS.has(k)) {
      hasWarp = true;
    } else {
      return { kind: 'other' };
    }
  }

  if (!hasColor && !hasWarp) {
    return { kind: 'none' };
  }
  if (hasColor && !hasWarp) {
    // If the settled frame is nearly grayscale (saturation <= -92), chroma was discarded in 8-bit;
    // fall back to Halide so raising saturation back up recovers exact colors cleanly.
    if (base.saturation <= -92 && live.saturation !== base.saturation) {
      return { kind: 'other' };
    }
    const baseTemp = base.kelvin > 0 ? 0 : base.temperature;
    const liveTemp = live.kelvin > 0 ? 0 : live.temperature;
    const gBase = wbLinearGains(baseTemp, base.tint);
    const gLive = wbLinearGains(liveTemp, live.tint);
    return {
      kind: 'color',
      delta: {
        baseExposure: base.exposure,
        liveExposure: live.exposure,
        brightness: live.brightness - base.brightness,
        baseContrast: base.contrast,
        liveContrast: live.contrast,
        highlights: live.highlights - base.highlights,
        shadows: live.shadows - base.shadows,
        whites: live.whites - base.whites,
        blacks: live.blacks - base.blacks,
        wbGains: [gLive[0] / gBase[0], gLive[1] / gBase[1], gLive[2] / gBase[2]],
        baseVibrance: base.vibrance,
        liveVibrance: live.vibrance,
        baseSaturation: base.saturation,
        liveSaturation: live.saturation,
        vignette: live.vignette - base.vignette,
      },
    };
  }
  if (hasWarp && !hasColor) {
    return { kind: 'warp' };
  }
  return { kind: 'other' };
}

/** Keep interactive color drags on the local WebGL2 shader for GPU/CPU backends. */
export function shouldUseLiveGpuColorShader(
  backendName: string | null | undefined,
  _isRaw?: boolean,
  _recentNativeMs?: number,
  _inferenceProvider?: string,
): boolean {
  const renderGpu = Boolean(backendName?.startsWith('wgpu-'));
  return renderGpu || backendName === 'cpu';
}
