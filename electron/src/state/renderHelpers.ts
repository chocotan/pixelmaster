import type {
  AdjustParams,
  LoadedPhotoInfo,
  PhotoRecord,
  RenderFrame,
} from '../types/editor';

/** Client/main queue, serialization and IPC overhead; native inference and lock waits stay native. */
export function renderIpcOverheadMs(frame:Pick<RenderFrame,'gpuMs'|'timings'>,wallMs:number):number {
  const native=frame.timings;
  return Math.max(0,wallMs-(native?native.totalNativeMs+native.lockWaitMs+(native.schedulerWaitMs??0):frame.gpuMs));
}

export function hasAuxiliaryPhotoState(photo: Pick<PhotoRecord, 'manualLiquify' | 'manualRepair' | 'customMasks'>): boolean {
  if (photo.manualLiquify || photo.manualRepair) return true;
  const masks = photo.customMasks;
  if (masks == null) return false;
  if (typeof masks !== 'object' || Array.isArray(masks)) return true;
  const state = masks as { active?: unknown; document?: { slots?: unknown } };
  if (!Array.isArray(state.active) || !Array.isArray(state.document?.slots)) return true;
  return state.active.some(Boolean) || state.document.slots.some((slot: unknown) => {
    if (!slot || typeof slot !== 'object') return true;
    const components = (slot as { components?: unknown }).components;
    return !Array.isArray(components) || components.length > 0;
  });
}

export const MAX_RENDERER_THUMBS = 160;

export function putBoundedThumbnail(
  prev: Record<string, string>,
  key: string,
  url: string,
): Record<string, string> {
  if (prev[key] === url) return prev;
  const keys = Object.keys(prev);
  if (keys.length < MAX_RENDERER_THUMBS) {
    return { ...prev, [key]: url };
  }
  const next: Record<string, string> = {};
  const dropCount = keys.length - MAX_RENDERER_THUMBS + 1;
  for (let i = dropCount; i < keys.length; i++) {
    next[keys[i]] = prev[keys[i]];
  }
  next[key] = url;
  return next;
}

export const isRawPhotoPath = (filePath: string): boolean =>
  /\.(arw|cr2|cr3|nef|nrw|dng|orf|raf|rw2|pef|srw|x3f|rwl|iiq)$/i.test(filePath);

export const defaultParamsForPhoto = (base: AdjustParams, filePath: string): AdjustParams => {
  const next = structuredClone(base);
  if (isRawPhotoPath(filePath)) {
    next.colorNoise = 25;
  }
  return next;
};

export const hasAiRetouchParams = (p: AdjustParams): boolean =>
  p.retouchBlemish > 0 ||
  p.retouchBlemishLegacy > 0 ||
  p.retouchTextured > 0 ||
  p.retouchNeutralGray > 0 ||
  p.retouchFlw > 0 ||
  p.retouchFaceSkinUnify > 0 ||
  p.retouchBodyHLSmooth > 0 ||
  p.retouchBodyNeutralGray > 0 ||
  p.retouchEyeHxs > 0 ||
  p.retouchBodyBlemish > 0 ||
  p.retouchBodyBlemishDeep > 0 ||
  p.retouchQuzhi > 0 ||
  p.retouchTtw > 0 ||
  p.retouchYzw > 0 ||
  p.darkCircle > 0 ||
  p.retouchQyd > 0 ||
  p.retouchCw > 0 ||
  p.retouchJw > 0 ||
  p.retouchSxb > 0 ||
  p.retouchSxbCd > 0 ||
  p.retouchSxbYy > 0 ||
  p.retouchHuxu > 0 ||
  p.retouchQhq > 0 ||
  p.retouchQhz > 0 ||
  p.retouchMow > 0 ||
  p.retouchCzw > 0 ||
  p.retouchFuru > 0 ||
  p.retouchWg > 0 ||
  p.retouchLk > 0 ||
  p.retouchYcxc > 0 ||
  p.retouchYcby > 0 ||
  p.retouchQsf > 0 ||
  p.retouchHairSmooth > 0 ||
  p.retouchHairGloss > 0 ||
  p.retouchHairGray > 0 ||
  p.retouchHairPart > 0 ||
  p.retouchHairStrand > 0 ||
  p.retouchHairColorUnify !== 0 ||
  p.retouchClothesDetail > 0 ||
  p.retouchClothesCoarse > 0 ||
  p.deoil > 0 ||
  p.retouchHandVeins > 0 ||
  p.retouchHandNeutral > 0 ||
  p.retouchBbw > 0 ||
  p.retouchLjw > 0 ||
  p.retouchZzw > 0 ||
  p.retouchYjfg > 0 ||
  p.retouchSypt > 0 ||
  p.retouchFlwLeft > 0 ||
  p.retouchFlwRight > 0 ||
  p.retouchSyptLeft > 0 ||
  p.retouchSyptRight > 0 ||
  p.retouchClothesTopCoarse > 0 ||
  p.retouchClothesTopDetail > 0 ||
  p.retouchClothesBottomCoarse > 0 ||
  p.retouchClothesBottomDetail > 0 ||
  p.retouchFootVeins > 0 ||
  p.retouchStretchMarks > 0 ||
  p.retouchToothRepair > 0 ||
  p.retouchEyelid > 0 ||
  p.retouchMakeupRemoval > 0 ||
  p.retouchClavicle > 0 ||
  p.retouchPlump > 0 ||
  p.retouchJawline > 0 ||
  p.retouchTattooRemove > 0;

const AI_RETOUCH_STRIP_KEYS: ReadonlyArray<keyof AdjustParams> = [
  'retouchBlemish',
  'retouchBlemishLegacy',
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
  'retouchHuxuProtect',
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
  'makeupProtect',
  'bodySkinUniform',
  'eyeRed',
];

/** Return a copy with heavy AI retouch models zeroed for fast progressive initial preview. */
export function stripAiRetouchParams(p: AdjustParams): AdjustParams {
  const next: AdjustParams = { ...p };
  const record = next as unknown as Record<string, unknown>;
  for (const key of AI_RETOUCH_STRIP_KEYS) {
    record[key as string] = 0;
  }
  return next;
}

const AI_GEOMETRY_RESET_VALUES: Readonly<Partial<Record<keyof AdjustParams, number>>> = {
  faceSlim: 0,
  faceSlimLeft: 0,
  faceSlimRight: 0,
  faceFluency: 0,
  faceSmall: 0,
  vFace: 0,
  vFaceLeft: 0,
  vFaceRight: 0,
  chinLen: 0,
  chinSharp: 0,
  chinSharpLeft: 0,
  chinSharpRight: 0,
  eyeSize: 0,
  eyeSizeLeft: 0,
  eyeSizeRight: 0,
  eyeDist: 0,
  noseSize: 0,
  mouthSize: 0,
  mouthWidth: 0,
  bodySlim: 0,
  quangu: 0,
  quanguLeft: 0,
  quanguRight: 0,
  hegu: 0,
  heguLeft: 0,
  heguRight: 0,
  faceWidth: 0,
  faceWidthLeft: 0,
  faceWidthRight: 0,
  temple: 0,
  templeLeft: 0,
  templeRight: 0,
  dianxiaba: 0,
  shouxiaba: 0,
  symLiquify: 0,
  eyeWidth: 0,
  eyeWidthLeft: 0,
  eyeWidthRight: 0,
  eyeHeight: 0,
  eyeHeightLeft: 0,
  eyeHeightRight: 0,
  eyeTilt: 0,
  eyeTiltLeft: 0,
  eyeTiltRight: 0,
  eyeCornerIn: 0,
  eyeCornerInLeft: 0,
  eyeCornerInRight: 0,
  eyeCornerOut: 0,
  eyeCornerOutLeft: 0,
  eyeCornerOutRight: 0,
  eyeLidDown: 0,
  eyeLidDownLeft: 0,
  eyeLidDownRight: 0,
  pupilSize: 0,
  pupilSizeLeft: 0,
  pupilSizeRight: 0,
  eyePos: 0,
  eyePosLeft: 0,
  eyePosRight: 0,
  noseLen: 0,
  noseTip: 0,
  noseWing: 0,
  noseBridge: 0,
  noseRoot: 0,
  noseShift: 0,
  mouthPos: 0,
  upperLip: 0,
  lowerLip: 0,
  smile: 0,
  mouthShift: 0,
  mouthM: 0,
  mouthTilt: 0,
  browHeight: 0,
  browHeightLeft: 0,
  browHeightRight: 0,
  browThick: 0,
  browThickLeft: 0,
  browThickRight: 0,
  browLen: 0,
  browLenLeft: 0,
  browLenRight: 0,
  browTilt: 0,
  browTiltLeft: 0,
  browTiltRight: 0,
  browTail: 0,
  browTailLeft: 0,
  browTailRight: 0,
  browDist: 0,
  browShape: 0,
  browShapeLeft: 0,
  browShapeRight: 0,
  hairline: 0,
  hairCrown: 0,
  hairVolume: 0,
  hairVolumeLeft: 0,
  hairVolumeRight: 0,
  bodySlimInc: 0,
  bodyHeight: 0,
  longLegs: 0,
  littleHead: 0,
  neckLen: 0,
  slimNeck: 0,
  swanNeck: 0,
  rightShoulder: 0,
  slimArm: 0,
  slimWaist: 0,
  hips: 0,
  thigh: 0,
  calf: 0,
  pregnantProtect: 0,
  shortFace: 0,
  chinTuck: 0,
  philtrum: 0,
  midFace: 0,
  lowerFace: 0,
  foreheadWidth: 0,
  foreheadHeight: 0,
  bodyFluency: 0,
  chestEnlarge: 0,
  chestLift: 0,
  shoulderWidth: 0,
  waistLen: 0,
  upperBodyLen: 0,
  longLegsThigh: 0,
  longLegsCalf: 0,
  gumReduce: 0,
  gumReduceLeft: 0,
  gumReduceRight: 0,
  eyeSym: 0,
  eyeSymHori: 100,
  eyeSymSize: 100,
  eyeSymRef: 0,
  face3dPitch: 0,
  face3dYaw: 0,
  face3dRoll: 0,
  smile3d: 0,
  activeFace: -1,
};

const AI_GEOMETRY_RESET_ENTRIES = Object.entries(AI_GEOMETRY_RESET_VALUES) as Array<
  [keyof AdjustParams, number]
>;

export function hasAiGeometryParams(p: AdjustParams): boolean {
  const record = p as unknown as Record<string, unknown>;
  for (const [key, baseline] of AI_GEOMETRY_RESET_ENTRIES) {
    const val = record[key as string];
    if (typeof val === 'number' && val !== baseline) return true;
  }
  return false;
}

/**
 * Strip AI retouch AND analysis-dependent geometry warps for an instant (~30ms) cold
 * progressive base preview before AI analysis finishes.
 */
export function stripAiColdPreviewParams(p: AdjustParams): AdjustParams {
  const next = stripAiRetouchParams(p);
  const record = next as unknown as Record<string, unknown>;
  for (const [key, baseline] of AI_GEOMETRY_RESET_ENTRIES) {
    record[key as string] = baseline;
  }
  // Remaining controls that make the native planner demand semantic analysis
  // (derive_sync_execution_plan: body warps and local-adjustment masks).
  next.longLegs = 0;
  next.bodyHeight = 0;
  next.ltMask = 0;
  return next;
}

export function retouchModelSig(
  p: AdjustParams,
  dcpPath: string | null,
): string {
  return JSON.stringify([
    p.crop,
    p.rotate,
    p.zoom,
    p.activeFace,
    p.faceSlim,
    p.faceSlimLeft,
    p.faceSlimRight,
    p.faceFluency,
    p.faceSmall,
    p.vFace,
    p.chinLen,
    p.chinSharp,
    p.eyeSize,
    p.eyeDist,
    p.noseSize,
    p.mouthSize,
    p.mouthWidth,
    p.quangu,
    p.hegu,
    p.faceWidth,
    p.temple,
    p.dianxiaba,
    p.shouxiaba,
    p.eyeWidth,
    p.eyeHeight,
    p.eyeTilt,
    p.eyeCornerIn,
    p.eyeCornerOut,
    p.eyeLidDown,
    p.noseLen,
    p.noseTip,
    p.noseWing,
    p.noseBridge,
    p.noseRoot,
    p.mouthPos,
    p.upperLip,
    p.lowerLip,
    p.browHeight,
    p.browThick,
    p.browLen,
    p.browTilt,
    p.browTail,
    p.hairline,
    p.hairCrown,
    p.hairVolume,
    p.hairVolumeLeft,
    p.hairVolumeRight,
    p.gumReduce,
    p.gumReduceLeft,
    p.gumReduceRight,
    p.eyeSym,
    p.eyeSymHori,
    p.eyeSymSize,
    p.eyeSymRef,
    p.hairColorPreset,
    p.hairColorAmount,
    p.eyelightPreset,
    p.eyelightAmount,
    p.eyelightLeft,
    p.eyelightRight,
    p.eyelightRotation,
    p.eyelightOffsetX,
    p.eyelightOffsetY,
    p.eyelightFlip,
    p.skinPickerAmount,
    p.skinPickerR,
    p.skinPickerG,
    p.skinPickerB,
    p.face3dPitch,
    p.face3dYaw,
    p.face3dRoll,
    p.smile3d,
    p.makeupLipColor,
    p.makeupLipAmount,
    p.makeupBlushColor,
    p.makeupBlushAmount,
    p.makeupContactPreset,
    p.makeupContactAmount,
    p.makeupTheme,
    p.makeupThemeAmount,
    p.symLiquify,
    p.smile,
    p.bodySlim,
    p.bodySlimInc,
    p.bodyHeight,
    p.littleHead,
    p.neckLen,
    p.slimNeck,
    p.swanNeck,
    p.rightShoulder,
    p.slimArm,
    p.slimWaist,
    p.hips,
    p.thigh,
    p.calf,
    p.pregnantProtect,
    p.longLegs,
    p.vFaceLeft,
    p.vFaceRight,
    p.templeLeft,
    p.templeRight,
    p.faceWidthLeft,
    p.faceWidthRight,
    p.quanguLeft,
    p.quanguRight,
    p.heguLeft,
    p.heguRight,
    p.chinSharpLeft,
    p.chinSharpRight,
    p.shortFace,
    p.chinTuck,
    p.philtrum,
    p.midFace,
    p.lowerFace,
    p.foreheadWidth,
    p.foreheadHeight,
    p.pupilSize,
    p.eyePos,
    p.noseShift,
    p.mouthShift,
    p.mouthM,
    p.mouthTilt,
    p.browDist,
    p.browShape,
    p.bodyFluency,
    p.chestEnlarge,
    p.chestLift,
    p.shoulderWidth,
    p.waistLen,
    p.upperBodyLen,
    p.longLegsThigh,
    p.longLegsCalf,
    p.retouchBlemish,
    p.retouchBlemishLegacy,
    p.retouchAcne,
    p.retouchSpot,
    p.retouchBlemishTexture,
    p.retouchTextured,
    p.retouchNeutralGray,
    p.retouchFlw,
    p.retouchFaceSkinUnify,
    p.retouchBodyHLSmooth,
    p.retouchBodyNeutralGray,
    p.retouchEyeHxs,
    p.retouchBodyBlemish,
    p.retouchBodyBlemishDeep,
    p.retouchQuzhi,
    p.makeupProtect,
    p.retouchTtw,
    p.retouchYzw,
    p.darkCircle,
    p.retouchQyd,
    p.retouchWocanKeep,
    p.retouchCw,
    p.retouchJw,
    p.retouchSxb,
    p.retouchSxbCd,
    p.retouchSxbYy,
    p.retouchHuxu,
    p.retouchQhq,
    p.retouchQhz,
    p.retouchMow,
    p.retouchCzw,
    p.retouchFuru,
    p.retouchWg,
    p.retouchLk,
    p.retouchYcxc,
    p.retouchYcby,
    p.retouchQsf,
    p.retouchHairSmooth,
    p.retouchHairGloss,
    p.retouchHairGray,
    p.retouchHairPart,
    p.retouchHairStrand,
    p.retouchHairColorUnify,
    p.retouchClothesDetail,
    p.retouchClothesCoarse,
    p.deoil,
    p.retouchHandVeins,
    p.retouchHandNeutral,
    p.retouchBbw,
    p.retouchLjw,
    p.retouchZzw,
    p.retouchYjfg,
    p.retouchSypt,
    p.retouchFlwLeft,
    p.retouchFlwRight,
    p.retouchSyptLeft,
    p.retouchSyptRight,
    p.retouchHuxuProtect,
    p.eyeSizeLeft,
    p.eyeSizeRight,
    p.pupilSizeLeft,
    p.pupilSizeRight,
    p.eyeHeightLeft,
    p.eyeHeightRight,
    p.eyeWidthLeft,
    p.eyeWidthRight,
    p.eyePosLeft,
    p.eyePosRight,
    p.eyeCornerInLeft,
    p.eyeCornerInRight,
    p.eyeCornerOutLeft,
    p.eyeCornerOutRight,
    p.eyeLidDownLeft,
    p.eyeLidDownRight,
    p.eyeTiltLeft,
    p.eyeTiltRight,
    p.browThickLeft,
    p.browThickRight,
    p.browTiltLeft,
    p.browTiltRight,
    p.browHeightLeft,
    p.browHeightRight,
    p.browShapeLeft,
    p.browShapeRight,
    p.browLenLeft,
    p.browLenRight,
    p.browTailLeft,
    p.browTailRight,
    p.retouchClothesTopCoarse,
    p.retouchClothesTopDetail,
    p.retouchClothesBottomCoarse,
    p.retouchClothesBottomDetail,
    p.retouchFootVeins,
    p.retouchStretchMarks,
    p.retouchToothRepair,
    p.retouchEyelid,
    p.retouchMakeupRemoval,
    p.retouchClavicle,
    p.retouchPlump,
    p.retouchJawline,
    p.retouchTattooRemove,
    dcpPath ?? '',
  ]);
}

export function toPreviewParams(p: AdjustParams, cropEditing: boolean): AdjustParams {
  if (!cropEditing) return p;
  return {
    ...p,
    crop: {
      rect: { x: 0, y: 0, width: 1, height: 1 },
      aspect: { kind: 'free' },
      quarterTurns: p.crop.quarterTurns,
      straighten: 0,
      flipH: p.crop.flipH,
      flipV: p.crop.flipV,
    },
  };
}

export function isDefaultUncroppedRect(crop: AdjustParams['crop']): boolean {
  return (
    Math.abs(crop.rect.x) < 1e-4 &&
    Math.abs(crop.rect.y) < 1e-4 &&
    Math.abs(crop.rect.width - 1) < 1e-4 &&
    Math.abs(crop.rect.height - 1) < 1e-4 &&
    Math.abs(crop.straighten) < 1e-4
  );
}

export function computePhotoExtent(
  activeMeta: LoadedPhotoInfo | null,
  params: AdjustParams | null,
): { width: number; height: number } | null {
  if (!activeMeta || !params) return null;
  const turns = ((params.crop.quarterTurns % 4) + 4) % 4;
  const rotW = turns % 2 === 1 ? activeMeta.height : activeMeta.width;
  const rotH = turns % 2 === 1 ? activeMeta.width : activeMeta.height;
  // `crop.rect` is in source coordinates (before quarterTurns), so swap width/height on 90°/270°.
  const rectW = turns % 2 === 1 ? params.crop.rect.height : params.crop.rect.width;
  const rectH = turns % 2 === 1 ? params.crop.rect.width : params.crop.rect.height;
  return {
    width: Math.max(1, Math.round(rotW * rectW)),
    height: Math.max(1, Math.round(rotH * rectH)),
  };
}

const SDK_CANCEL_PATTERN =
  /^(?:Error:\s*)*(?:Error invoking remote method '[^']+':\s*)?(?:Error:\s*)*SDK operation cancelled(?:\s*\(generation \d+ -> \d+\))?\s*$/i;

/** True when `error` represents an expected SDK generation cancellation rather than a failure. */
export function isSdkCancellationError(error: unknown): boolean {
  if (error && typeof error === 'object' && 'code' in error && (error as { code?: unknown }).code === 'Cancelled') {
    return true;
  }
  const msg = error instanceof Error ? error.message : String(error ?? '');
  return SDK_CANCEL_PATTERN.test(msg.trim());
}
