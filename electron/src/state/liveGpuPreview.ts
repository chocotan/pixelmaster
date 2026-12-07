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

const GPU_WARP_FIELDS = new Set<string>([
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

const GPU_RETOUCH_BLEND_FIELDS = new Set<string>([
  // Halide portrait beauty sliders (real Halide f0/f100 WebGL2 mix = <0.5ms 120fps, 0 snap-back)
  'skinSmooth',
  'faceHlSmooth',
  'skinGlow',
  'skinWhiten',
  'skinRuddy',
  'faceBright',
  'faceSkinUniform',
  'bodySkinUniform',
  'teethBrightness',
  'eyeBright',
  'eyeBrightWhite',
  'eyeBrightHighlight',
  'eyeBrightPupil',
  'skinTranslucency',
  'faceMoisturize',
  'bodyMoisturize',
  'stereoHighlight',
  'neutralGrayStereoscopic',
  'retouchBlemish',
  'retouchAcne',
  'retouchSpot',
  'retouchBlemishTexture',
  'retouchTextured',
  'retouchNeutralGray',
  'retouchFlw',
  'retouchFaceSkinUnify',
  'retouchBodyHLSmooth',
  'retouchBodyNeutralGray',
  'retouchEyeHxs',
  'retouchBodyBlemish',
  'retouchBodyBlemishDeep',
  'retouchQuzhi',
  'retouchTtw',
  'retouchYzw',
  'darkCircle',
  'retouchQyd',
  'retouchWocanKeep',
  'retouchCw',
  'retouchJw',
  'retouchSxb',
  'retouchSxbCd',
  'retouchSxbYy',
  'retouchHuxu',
  'retouchQhq',
  'retouchQhz',
  'retouchMow',
  'retouchCzw',
  'retouchFuru',
  'retouchWg',
  'retouchLk',
  'retouchYcxc',
  'retouchYcby',
  'retouchQsf',
  'retouchHairSmooth',
  'retouchHairGloss',
  'retouchHairGray',
  'retouchHairPart',
  'retouchHairStrand',
  'retouchHairColorUnify',
  'retouchClothesDetail',
  'retouchClothesCoarse',
  'deoil',
  'retouchHandVeins',
  'retouchHandNeutral',
  'retouchBbw',
  'retouchLjw',
  'retouchZzw',
  'retouchYjfg',
  'retouchSypt',
  'retouchFlwLeft',
  'retouchFlwRight',
  'retouchSyptLeft',
  'retouchSyptRight',
  'retouchHuxuProtect',
  'retouchClothesTopCoarse',
  'retouchClothesTopDetail',
  'retouchClothesBottomCoarse',
  'retouchClothesBottomDetail',
  'retouchFootVeins',
  'retouchStretchMarks',
  'retouchToothRepair',
  'retouchEyelid',
  'retouchMakeupRemoval',
  'retouchClavicle',
  'retouchPlump',
  'retouchJawline',
  'retouchTattooRemove',
]);

export type LiveDeltaKind =
  | { kind: 'none' }
  | { kind: 'color'; delta: LiveGpuColorDelta }
  | { kind: 'warp' }
  | { kind: 'retouchSingle'; field: keyof AdjustParams; value: number }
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
/** Exact JS mirror of Rust `pm_engine::halide_params::wb_linear_gains`. */
export function wbLinearGains(temperature: number, tint: number): [number, number, number] {
  const t = Math.max(-1, Math.min(1, temperature / 100));
  const g = Math.max(-1, Math.min(1, tint / 100));
  const rr = Math.exp(0.62 * t + 0.30 * g);
  const gr = Math.exp(0.04 * t - 0.34 * g);
  const br = Math.exp(-0.88 * t + 0.28 * g);
  const norm = 1.0 / (0.2126 * rr + 0.7152 * gr + 0.0722 * br);
  return [rr * norm, gr * norm, br * norm];
}

export function classifyLiveDelta(base: AdjustParams, live: AdjustParams): LiveDeltaKind {
  let hasColor = false;
  let hasWarp = false;
  let retouchField: keyof AdjustParams | null = null;
  let retouchCount = 0;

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
    } else if (GPU_RETOUCH_BLEND_FIELDS.has(k)) {
      retouchField = k as keyof AdjustParams;
      retouchCount += 1;
    } else {
      return { kind: 'other' };
    }
  }

  if (!hasColor && !hasWarp && retouchCount === 0) {
    return { kind: 'none' };
  }
  if (hasColor && !hasWarp && retouchCount === 0) {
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
  if (hasWarp && !hasColor && retouchCount === 0) {
    return { kind: 'warp' };
  }
  if (retouchCount === 1 && retouchField && !hasColor && !hasWarp) {
    const val = liveRec[retouchField as string];
    if (typeof val === 'number' && val >= 0 && val <= 100) {
      return { kind: 'retouchSingle', field: retouchField, value: val };
    }
  }
  return { kind: 'other' };
}

/**
 * Use the post-sRGB WebGL2 color-delta shader only for slow CPU-only non-RAW
 * previews. GPU backends (CUDA/OpenCL) render real Halide interactive frames in
 * 4-10 ms, avoiding drag-vs-release color/tone snap-back from RAW sigmoid,
 * out-of-order stage stacking, and 8-bit gamut clipping.
 */
export function shouldUseLiveGpuColorShader(
  backendName: string | null | undefined,
  isRaw: boolean | undefined,
): boolean {
  return backendName === 'cpu' && !isRaw;
}
