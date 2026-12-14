import type { AdjustParams } from "../../shared/recipe";
import type { NumericParamKey } from "./portraitSchema";

// Scheduling hint only. The SDK decides which providers and model stages actually run.
const retouchControls = [
  'retouchBlemish', 'retouchBlemishLegacy', 'retouchTextured',
  'retouchNeutralGray', 'retouchFlw', 'retouchFaceSkinUnify',
  'retouchBodyHLSmooth', 'retouchBodyNeutralGray', 'retouchEyeHxs',
  'retouchBodyBlemish', 'retouchBodyBlemishDeep', 'retouchQuzhi',
  'retouchTtw', 'retouchYzw', 'darkCircle',
  'retouchQyd', 'retouchCw', 'retouchJw',
  'retouchSxb', 'retouchSxbCd', 'retouchSxbYy',
  'retouchHuxu', 'retouchQhq', 'retouchQhz',
  'retouchMow', 'retouchCzw', 'retouchFuru',
  'retouchWg', 'retouchLk', 'retouchYcxc',
  'retouchYcby', 'retouchQsf', 'retouchHairSmooth',
  'retouchHairGloss', 'retouchHairGray', 'retouchHairPart',
  'retouchHairStrand', 'retouchHairColorUnify', 'retouchClothesDetail',
  'retouchClothesCoarse', 'deoil', 'retouchHandVeins',
  'retouchHandNeutral', 'retouchBbw', 'retouchLjw',
  'retouchZzw', 'retouchYjfg', 'retouchSypt',
  'retouchFlwLeft', 'retouchFlwRight', 'retouchSyptLeft',
  'retouchSyptRight', 'retouchClothesTopCoarse', 'retouchClothesTopDetail',
  'retouchClothesBottomCoarse', 'retouchClothesBottomDetail', 'retouchFootVeins',
  'retouchStretchMarks', 'retouchToothRepair', 'retouchEyelid',
  'retouchMakeupRemoval', 'retouchClavicle', 'retouchPlump',
  'retouchJawline', 'retouchTattooRemove', 'bodySkinUniform',
  'eyeRed',
] as const satisfies readonly NumericParamKey[];
const retouchModifiers = [
  'retouchBlemishTexture', 'retouchWocanKeep', 'retouchHuxuProtect',
  'makeupProtect',
] as const satisfies readonly NumericParamKey[];

export function hasAiRetouchParams(params: AdjustParams): boolean {
  return retouchControls.some(key => key === "retouchHairColorUnify"
    ? Math.abs(params[key]) > 0 : params[key] > 0);
}

export const warpKeys = [
  'faceSlim', 'faceSlimLeft', 'faceSlimRight',
  'faceFluency', 'faceSmall', 'vFace',
  'vFaceLeft', 'vFaceRight', 'chinLen',
  'chinSharp', 'chinSharpLeft', 'chinSharpRight',
  'eyeSize', 'eyeSizeLeft', 'eyeSizeRight',
  'eyeDist', 'noseSize', 'mouthSize',
  'mouthWidth', 'bodySlim', 'quangu',
  'quanguLeft', 'quanguRight', 'hegu',
  'heguLeft', 'heguRight', 'faceWidth',
  'faceWidthLeft', 'faceWidthRight', 'temple',
  'templeLeft', 'templeRight', 'dianxiaba',
  'shouxiaba', 'symLiquify', 'eyeWidth',
  'eyeWidthLeft', 'eyeWidthRight', 'eyeHeight',
  'eyeHeightLeft', 'eyeHeightRight', 'eyeTilt',
  'eyeTiltLeft', 'eyeTiltRight', 'eyeCornerIn',
  'eyeCornerInLeft', 'eyeCornerInRight', 'eyeCornerOut',
  'eyeCornerOutLeft', 'eyeCornerOutRight', 'eyeLidDown',
  'eyeLidDownLeft', 'eyeLidDownRight', 'pupilSize',
  'pupilSizeLeft', 'pupilSizeRight', 'eyePos',
  'eyePosLeft', 'eyePosRight', 'noseLen',
  'noseTip', 'noseWing', 'noseBridge',
  'noseRoot', 'noseShift', 'mouthPos',
  'upperLip', 'lowerLip', 'smile',
  'mouthShift', 'mouthM', 'mouthTilt',
  'browHeight', 'browHeightLeft', 'browHeightRight',
  'browThick', 'browThickLeft', 'browThickRight',
  'browLen', 'browLenLeft', 'browLenRight',
  'browTilt', 'browTiltLeft', 'browTiltRight',
  'browTail', 'browTailLeft', 'browTailRight',
  'browDist', 'browShape', 'browShapeLeft',
  'browShapeRight', 'hairline', 'hairCrown',
  'hairVolume', 'hairVolumeLeft', 'hairVolumeRight',
  'bodySlimInc', 'bodyHeight', 'longLegs',
  'littleHead', 'neckLen', 'slimNeck',
  'swanNeck', 'rightShoulder', 'slimArm',
  'slimWaist', 'hips', 'thigh',
  'calf', 'pregnantProtect', 'shortFace',
  'chinTuck', 'philtrum', 'midFace',
  'lowerFace', 'foreheadWidth', 'foreheadHeight',
  'bodyFluency', 'chestEnlarge', 'chestLift',
  'shoulderWidth', 'waistLen', 'upperBodyLen',
  'longLegsThigh', 'longLegsCalf', 'gumReduce',
  'gumReduceLeft', 'gumReduceRight', 'eyeSym',
  'eyeSymHori', 'eyeSymSize', 'eyeSymRef',
  'face3dPitch', 'face3dYaw', 'face3dRoll',
  'smile3d',
] as const satisfies readonly NumericParamKey[];

export function stripAiRetouchParams(params: AdjustParams): AdjustParams {
  const next = { ...params };
  for (const key of retouchControls) next[key] = 0;
  for (const key of retouchModifiers) next[key] = 0;
  return next;
}

export function stripAiColdPreviewParams(params: AdjustParams): AdjustParams {
  const next = stripAiRetouchParams(params);
  for (const key of warpKeys) next[key] = 0;
  next.eyeSymHori = next.eyeSymSize = 100;
  next.activeFace = -1;
  next.longLegs = next.bodyHeight = next.ltMask = 0;
  return next;
}
