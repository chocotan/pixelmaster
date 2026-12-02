import type { AdjustParams, PhotoRecord } from '../types/editor';

export interface SyncGroups {
  color: boolean;
  retouch: boolean;
  geometry: boolean;
  localMasks: boolean;
  crop: boolean;
  manual: boolean;
}

export type SyncScope = 'all' | 'selected' | 'following';

export const DEFAULT_SYNC_GROUPS: SyncGroups = {
  color: true,
  retouch: true,
  geometry: true,
  localMasks: true,
  crop: false,
  manual: false,
};

const COLOR_KEYS: ReadonlyArray<keyof AdjustParams> = [
  'exposure',
  'hdrEnabled',
  'hdrMaxEv',
  'sdrBrightness',
  'sdrContrast',
  'sdrHighlights',
  'sdrShadows',
  'sdrWhites',
  'sdrClarity',
  'contrast',
  'saturation',
  'vibrance',
  'highlights',
  'shadows',
  'whites',
  'blacks',
  'kelvin',
  'temperature',
  'tint',
  'levelsInBlack',
  'levelsInWhite',
  'levelsGamma',
  'levelsOutBlack',
  'levelsOutWhite',
  'brightness',
  'texture',
  'clarity',
  'dehaze',
  'calibRh',
  'calibRs',
  'calibGh',
  'calibGs',
  'calibBh',
  'calibBs',
  'sharpen',
  'noiseReduction',
  'sharpenRadius',
  'sharpenDetail',
  'colorNoise',
  'grainAmount',
  'grainSize',
  'vignette',
  'vignetteMid',
  'applyCurve',
  'hsl',
  'bwEnabled',
  'bwMix',
  'colorGrading',
  'gradingBlending',
  'gradingBalance',
  'profileId',
  'profileAmount',
  'pointCount',
  'pointColors',
  'vignetteStyle',
  'vignetteFeather',
  'vignetteRoundness',
  'vignetteHighlights',
  'grainRoughness',
  'parametricRegions',
  'parametricSplits',
  'noiseReductionDetail',
  'noiseReductionContrast',
  'colorNoiseDetail',
  'colorNoiseSmoothness',
  'sharpenMasking',
  'aiDenoiseAmount',
  'fade',
  'softGlow',
  'portraitBlur',
  'colorDispersion',
  'radialBlur',
];

const RETOUCH_KEYS: ReadonlyArray<keyof AdjustParams> = [
  'skinSmooth',
  'blemish',
  'keepTexture',
  'neutralGrayStereoscopic',
  'retouchTextured',
  'retouchNeutralGray',
  'retouchBlemish',
  'retouchFlw',
  'retouchFaceSkinUnify',
  'retouchBodyHLSmooth',
  'retouchBodyNeutralGray',
  'retouchEyeHxs',
  'retouchBodyBlemish',
  'retouchBodyBlemishDeep',
  'retouchQuzhi',
  'makeupProtect',
  'retouchTtw',
  'retouchYzw',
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
  'retouchHandVeins',
  'retouchHandNeutral',
  'deoil',
  'skinTexture',
  'skinGlow',
  'skinWhiten',
  'skinRuddy',
  'skinTemperature',
  'skinTint',
  'faceBright',
  'faceSkinUniform',
  'bodySkinUniform',
  'darkCircle',
  'teethWhite',
  'teethBrightness',
  'teethDesaturation',
  'eyeBright',
  'eyeRed',
  'silkworm',
];

const GEOMETRY_KEYS: ReadonlyArray<keyof AdjustParams> = [
  'faceSlim',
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
  'symLiquify',
  'smile',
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
  'bodySlim',
  'longLegs',
];

const LOCAL_MASK_KEYS: ReadonlyArray<keyof AdjustParams> = [
  'ltMask',
  'ltSemantic',
  'ltExposure',
  'ltContrast',
  'ltBrightness',
  'ltHighlights',
  'ltShadows',
  'ltWhites',
  'ltBlacks',
  'ltTexture',
  'ltClarity',
  'ltDehaze',
  'ltVibrance',
  'ltSaturation',
  'ltAdjustmentBank',
  'ltHslBank',
  'ltCurveActive',
];

const CROP_KEYS: ReadonlyArray<keyof AdjustParams> = [
  'crop',
  'distortion',
  'chromaticAberration',
  'keystoneV',
  'keystoneH',
  'rotate',
  'zoom',
  'panX',
  'panY',
];

function copyKeys(dst: AdjustParams, src: AdjustParams, keys: ReadonlyArray<keyof AdjustParams>) {
  const dstRec = dst as unknown as Record<string, unknown>;
  const srcRec = src as unknown as Record<string, unknown>;
  for (const key of keys) {
    if (key in srcRec) {
      dstRec[key as string] = structuredClone(srcRec[key as string]);
    }
  }
}

export function resolveSyncTargetIndices(
  totalCount: number,
  activeIndex: number,
  scope: SyncScope,
  selectedIndices: ReadonlySet<number>,
): number[] {
  const out: number[] = [];
  for (let i = 0; i < totalCount; i += 1) {
    if (i === activeIndex) continue;
    if (scope === 'all') {
      out.push(i);
    } else if (scope === 'following') {
      if (i > activeIndex) out.push(i);
    } else if (scope === 'selected') {
      if (selectedIndices.has(i)) out.push(i);
    }
  }
  return out;
}

export function applySyncSettings(
  source: PhotoRecord,
  target: PhotoRecord,
  groups: SyncGroups,
): PhotoRecord {
  const nextParams: AdjustParams = structuredClone(target.params);
  if (groups.color) {
    copyKeys(nextParams, source.params, COLOR_KEYS);
  }
  if (groups.retouch) {
    copyKeys(nextParams, source.params, RETOUCH_KEYS);
  }
  if (groups.geometry) {
    copyKeys(nextParams, source.params, GEOMETRY_KEYS);
  }
  if (groups.localMasks) {
    copyKeys(nextParams, source.params, LOCAL_MASK_KEYS);
  }
  if (groups.crop) {
    copyKeys(nextParams, source.params, CROP_KEYS);
  }

  return {
    ...target,
    params: nextParams,
    curves: groups.color ? structuredClone(source.curves) : target.curves,
    dcpProfilePath: groups.color ? (source.dcpProfilePath ?? null) : target.dcpProfilePath,
    localCurves: groups.localMasks
      ? structuredClone(source.localCurves ?? {})
      : target.localCurves,
    customMasks: groups.localMasks
      ? source.customMasks !== undefined
        ? structuredClone(source.customMasks)
        : undefined
      : target.customMasks,
    manualLiquify: groups.manual ? (source.manualLiquify ?? null) : target.manualLiquify,
    manualRepair: groups.manual ? (source.manualRepair ?? null) : target.manualRepair,
  };
}
