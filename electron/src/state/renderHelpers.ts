import type {
  AdjustParams,
  LoadedPhotoInfo,
  RenderFrame,
} from '../types/editor';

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

export interface RegionViewportInfo {
  estFullW: number;
  estFullH: number;
  afterTile: { x0: number; y0: number; w: number; h: number };
  dragTile: { x0: number; y0: number; w: number; h: number };
  visibleCells: Array<{ key: string; x0: number; y0: number; w: number; h: number }>;
  beforeTileRect: { x0: number; y0: number; w: number; h: number };
  visX0: number;
  visY0: number;
  visX1: number;
  visY1: number;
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

export function computeRegionViewport(
  photoExtent: { width: number; height: number } | null,
  refFrame: RenderFrame | null,
  params: AdjustParams | null,
  viewportSize: { width: number; height: number },
  zoom: number,
  pan: { x: number; y: number },
  dpr: number,
): RegionViewportInfo | null {
  if (!photoExtent || !refFrame || !params) {
    return null;
  }
  const { width: estFullW, height: estFullH } = photoExtent;
  if (estFullW <= refFrame.width * 1.12 && estFullH <= refFrame.height * 1.12) {
    return null;
  }
  const availW = Math.max(1, viewportSize.width - 24);
  const availH = Math.max(1, viewportSize.height - 24);
  const fitScale = Math.min(availW / estFullW, availH / estFullH);
  const baseW = estFullW * fitScale;
  const baseH = estFullH * fitScale;
  const needHighRes =
    zoom > 1.05 &&
    (baseW * zoom * dpr > refFrame.width * 1.12 ||
      baseH * zoom * dpr > refFrame.height * 1.12);
  if (!needHighRes) return null;

  const u0 = Math.max(0, Math.min(1, (-viewportSize.width / 2 - pan.x) / (baseW * zoom) + 0.5));
  const u1 = Math.max(0, Math.min(1, (viewportSize.width / 2 - pan.x) / (baseW * zoom) + 0.5));
  const v0 = Math.max(0, Math.min(1, (-viewportSize.height / 2 - pan.y) / (baseH * zoom) + 0.5));
  const v1 = Math.max(0, Math.min(1, (viewportSize.height / 2 - pan.y) / (baseH * zoom) + 0.5));
  if (u1 <= u0 || v1 <= v0) return null;

  const visX0 = Math.floor(u0 * estFullW);
  const visY0 = Math.floor(v0 * estFullH);
  const visX1 = Math.ceil(u1 * estFullW);
  const visY1 = Math.ceil(v1 * estFullH);

  const computeTileRect = (maxEdge: number, maxPixels: number, margin: number, grid: number) => {
    let x0 = Math.max(0, Math.floor((visX0 - margin) / grid) * grid);
    let y0 = Math.max(0, Math.floor((visY0 - margin) / grid) * grid);
    let x1 = Math.min(estFullW, Math.ceil((visX1 + margin) / grid) * grid);
    let y1 = Math.min(estFullH, Math.ceil((visY1 + margin) / grid) * grid);
    let capW = maxEdge;
    let capH = maxEdge;
    const rwClamped = Math.min(maxEdge, Math.max(64, x1 - x0));
    const rhClamped = Math.min(maxEdge, Math.max(64, y1 - y0));
    if (rwClamped * rhClamped > maxPixels) {
      const s = Math.sqrt(maxPixels / (rwClamped * rhClamped));
      capW = Math.min(maxEdge, Math.max(grid, Math.floor((rwClamped * s) / grid) * grid));
      capH = Math.min(maxEdge, Math.max(grid, Math.floor((rhClamped * s) / grid) * grid));
    }
    if (x1 - x0 > capW) {
      const cx = Math.round(((u0 + u1) * 0.5) * estFullW);
      x0 = Math.max(0, Math.min(estFullW - capW, Math.floor((cx - capW / 2) / grid) * grid));
      x1 = Math.min(estFullW, x0 + capW);
    }
    if (y1 - y0 > capH) {
      const cy = Math.round(((v0 + v1) * 0.5) * estFullH);
      y0 = Math.max(0, Math.min(estFullH - capH, Math.floor((cy - capH / 2) / grid) * grid));
      y1 = Math.min(estFullH, y0 + capH);
    }
    return { x0, y0, w: Math.max(64, x1 - x0), h: Math.max(64, y1 - y0) };
  };

  const retouchActive = hasAiRetouchParams(params);
  const gridStep = retouchActive ? 1024 : 1536;
  const cx = ((u0 + u1) * 0.5) * estFullW;
  const cy = ((v0 + v1) * 0.5) * estFullH;
  const gx0 = Math.max(0, Math.floor(visX0 / gridStep));
  const gy0 = Math.max(0, Math.floor(visY0 / gridStep));
  const gx1 = Math.max(gx0, Math.floor(Math.max(visX0, visX1 - 1) / gridStep));
  const gy1 = Math.max(gy0, Math.floor(Math.max(visY0, visY1 - 1) / gridStep));
  const visibleCells: Array<{ key: string; x0: number; y0: number; w: number; h: number; dist: number }> = [];
  for (let gy = gy0; gy <= gy1; gy++) {
    const y0 = gy * gridStep;
    const h = Math.min(gridStep, estFullH - y0);
    if (h <= 0) continue;
    for (let gx = gx0; gx <= gx1; gx++) {
      const x0 = gx * gridStep;
      const w = Math.min(gridStep, estFullW - x0);
      if (w <= 0) continue;
      const dx = x0 + w * 0.5 - cx;
      const dy = y0 + h * 0.5 - cy;
      visibleCells.push({
        key: `${x0},${y0},${w},${h}`,
        x0,
        y0,
        w,
        h,
        dist: dx * dx + dy * dy,
      });
    }
  }
  visibleCells.sort((a, b) => a.dist - b.dist);

  const dragTile = computeTileRect(1536, 1536 * 1536, 32, 32);
  const afterTile = visibleCells[0]
    ? { x0: visibleCells[0].x0, y0: visibleCells[0].y0, w: visibleCells[0].w, h: visibleCells[0].h }
    : computeTileRect(gridStep, gridStep * gridStep, 128, 128);
  return {
    estFullW,
    estFullH,
    afterTile,
    dragTile,
    visibleCells: visibleCells.map(({ key, x0, y0, w, h }) => ({ key, x0, y0, w, h })),
    beforeTileRect: computeTileRect(retouchActive ? 1536 : 2560, retouchActive ? 1536 * 1536 : 2560 * 2560, 192, 128),
    visX0,
    visY0,
    visX1,
    visY1,
  };
}

export function computeAdaptiveDraftEdge(
  viewportWidth: number,
  viewportHeight: number,
  dpr: number,
  hasAiRetouch: boolean,
  emaDraftWallMs: number,
): number {
  const safeDpr = Math.min(Math.max(dpr || 1, 1), 2);
  const vpEdge = Math.max(viewportWidth, viewportHeight) * safeDpr;
  // Target 60fps (<12ms) during active slider dragging: 1024px cuts GPU + IPC
  // bandwidth 2.25x vs 1536px while settling cleanly to 2560px on mouse release.
  const clampedEdge = Math.min(1024, Math.max(768, Math.ceil(vpEdge / 64) * 64));
  if (emaDraftWallMs > 60) {
    return 640;
  }
  if (emaDraftWallMs > 28) {
    return 768;
  }
  if (hasAiRetouch) {
    return Math.min(1024, clampedEdge);
  }
  return clampedEdge;
}
