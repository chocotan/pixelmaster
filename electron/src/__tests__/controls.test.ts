import { photoEditSnapshot } from '../features/history/photoEditSnapshot';
import { describe, expect, expectTypeOf, it } from 'vitest';
import { ADJUSTMENT_GROUPS, LOCAL_CONTROLS, PORTRAIT_GROUPS, defaultCurves, resetGroupDefaults } from '../schema/controls';
import { createInitialHistory, pushHistoryStep, stepRedo, stepUndo } from '../state/history';
import type { AdjustParams, PhotoRecord } from '../types/editor';
import type { Adjustments, SdkConfig } from '../../../sdk/node';

const RETOUCH_FIELDS = [
  'retouchBlemish', 'retouchTextured', 'retouchNeutralGray', 'retouchFlw',
  'retouchFaceSkinUnify', 'retouchBodyHLSmooth', 'retouchBodyNeutralGray', 'retouchEyeHxs',
] as const;

function makeStubParams(): AdjustParams {
  return {
    crop: {
      rect: { x: 0, y: 0, width: 1, height: 1 },
      aspect: { kind: 'free' },
      quarterTurns: 0,
      straighten: 0,
      flipH: false,
      flipV: false,
    },
    exposure: 0,
    hdrEnabled: false,
    hdrMaxEv: 3,
    sdrBrightness: 0,
    sdrContrast: 0,
    sdrHighlights: 0,
    sdrShadows: 0,
    sdrWhites: 0,
    sdrClarity: 0,
    contrast: 0,
    saturation: 0,
    vibrance: 0,
    highlights: 0,
    shadows: 0,
    whites: 0,
    blacks: 0,
    kelvin: 5500,
    temperature: 0,
    tint: 0,
    levelsInBlack: 0,
    levelsInWhite: 1,
    levelsGamma: 1,
    levelsOutBlack: 0,
    levelsOutWhite: 1,
    brightness: 0,
    texture: 0,
    clarity: 0,
    dehaze: 0,
    calibRh: 0,
    calibRs: 0,
    calibGh: 0,
    calibGs: 0,
    calibBh: 0,
    calibBs: 0,
    ltMask: 0,
    ltSemantic: 0,
    ltExposure: 0,
    ltContrast: 0,
    ltBrightness: 0,
    ltHighlights: 0,
    ltShadows: 0,
    ltWhites: 0,
    ltBlacks: 0,
    ltTexture: 0,
    ltClarity: 0,
    ltDehaze: 0,
    ltVibrance: 0,
    ltSaturation: 0,
    ltAdjustmentBank: [],
    ltHslBank: [],
    ltCurveActive: [],
    sharpen: 0,
    noiseReduction: 0,
    sharpenRadius: 1,
    sharpenDetail: 25,
    colorNoise: 0,
    grainAmount: 0,
    grainSize: 1,
    vignette: 0,
    vignetteMid: 50,
    distortion: 0,
    chromaticAberration: 0,
    keystoneV: 0,
    keystoneH: 0,
    rotate: 0,
    zoom: 1,
    panX: 0,
    panY: 0,
    applyCurve: 1,
    skinSmooth: 0,
    activeFace: -1,
    blemish: 0,
    keepTexture: 50,
    neutralGrayStereoscopic: 0,
    retouchTextured: 0,
    retouchNeutralGray: 0,
    retouchBlemish: 0,
    retouchBlemishLegacy: 0,
    retouchAcne: 100,
    retouchSpot: 100,
    retouchBlemishTexture: 0,
    retouchFlw: 0,
    retouchFaceSkinUnify: 0,
    retouchBodyHLSmooth: 0,
    retouchBodyNeutralGray: 0,
    retouchEyeHxs: 0,
    retouchBodyBlemish: 0,
    retouchBodyBlemishDeep: 0,
    retouchQuzhi: 0,
    makeupProtect: 0,
    retouchTtw: 0,
    retouchYzw: 0,
    retouchQyd: 0,
    retouchWocanKeep: 0,
    retouchCw: 0,
    retouchJw: 0,
    retouchSxb: 0,
    retouchSxbCd: 0,
    retouchSxbYy: 0,
    retouchHuxu: 0,
    retouchQhq: 0,
    retouchQhz: 0,
    retouchMow: 0,
    retouchCzw: 0,
    retouchFuru: 0,
    retouchWg: 0,
    retouchLk: 0,
    retouchYcxc: 0,
    retouchYcby: 0,
    retouchQsf: 0,
    retouchHairSmooth: 0,
    retouchHairGloss: 0,
    retouchHairGray: 0,
    retouchHairPart: 0,
    retouchHairStrand: 0,
    retouchHairColorUnify: 0,
    retouchClothesDetail: 0,
    retouchClothesCoarse: 0,
    retouchHandVeins: 0,
    retouchHandNeutral: 0,
    deoil: 0,
    skinTexture: 0,
    skinGlow: 0,
    skinWhiten: 0,
    skinRuddy: 0,
    skinTemperature: 0,
    skinTint: 0,
    faceBright: 0,
    faceSkinUniform: 0,
    bodySkinUniform: 0,
    darkCircle: 0,
    teethWhite: 0,
    teethBrightness: 70,
    teethDesaturation: 70,
    eyeBright: 0,
    eyeRed: 0,
    faceSlim: 0,
    faceSlimLeft: 0,
    faceSlimRight: 0,
    faceFluency: 0,
    faceSmall: 0,
    vFace: 0,
    chinLen: 0,
    chinSharp: 0,
    eyeSize: 0,
    eyeDist: 0,
    noseSize: 0,
    mouthSize: 0,
    mouthWidth: 0,
    quangu: 0,
    hegu: 0,
    faceWidth: 0,
    temple: 0,
    dianxiaba: 0,
    shouxiaba: 0,
    eyeWidth: 0,
    eyeHeight: 0,
    eyeTilt: 0,
    eyeCornerIn: 0,
    eyeCornerOut: 0,
    eyeLidDown: 0,
    noseLen: 0,
    noseTip: 0,
    noseWing: 0,
    noseBridge: 0,
    noseRoot: 0,
    mouthPos: 0,
    upperLip: 0,
    lowerLip: 0,
    browHeight: 0,
    browThick: 0,
    browLen: 0,
    browTilt: 0,
    browTail: 0,
    hairline: 0,
    hairCrown: 0,
    symLiquify: 0,
    smile: 0,
    bodySlimInc: 0,
    bodyHeight: 0,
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
    hsl: Array.from({ length: 8 }, () => [0, 0, 0]),
    bwEnabled: 0,
    bwMix: Array(8).fill(0),
    colorGrading: Array.from({ length: 4 }, () => [0, 0, 0]),
    gradingBlending: 50,
    gradingBalance: 0,
    profileId: 0,
    profileAmount: 100,
    pointCount: 0,
    pointColors: [],
    vignetteStyle: 0,
    vignetteFeather: 50,
    vignetteRoundness: 0,
    vignetteHighlights: 0,
    grainRoughness: 50,
    parametricRegions: [0, 0, 0, 0],
    parametricSplits: [25, 50, 75],
    noiseReductionDetail: 50,
    noiseReductionContrast: 0,
    colorNoiseDetail: 50,
    colorNoiseSmoothness: 50,
    sharpenMasking: 0,
    aiDenoiseAmount: 0,
    silkworm: 0,
    bodySlim: 0,
    longLegs: 0,
    fade: 0,
    softGlow: 0,
    portraitBlur: 0,
    colorDispersion: 0,
    radialBlur: 0,
    skinClarity: 0,
    skinTranslucency: 0,
    skinTonePreset: 0,
    skinTonePresetAmount: 0,
    faceHlSmooth: 0,
    faceHlHigh: 55,
    faceHlLow: 50,
    faceMoisturize: 0,
    bodyMoisturize: 0,
    stereoHighlight: 0,
    stereoShadow: 0,
    browEnhance: 0,
    eyeMakeupEnhance: 0,
    eyeMakeupSat: 0,
    eyeMakeupLuma: 0,
    eyeMakeupStereo: 0,
    lipEnhance: 0,
    lipSat: 0,
    lipLuma: 0,
    lipStereo: 0,
    eyeBrightWhite: 80,
    eyeBrightHighlight: 80,
    eyeBrightPupil: 100,
    vFaceLeft: 0,
    vFaceRight: 0,
    templeLeft: 0,
    templeRight: 0,
    faceWidthLeft: 0,
    faceWidthRight: 0,
    quanguLeft: 0,
    quanguRight: 0,
    heguLeft: 0,
    heguRight: 0,
    chinSharpLeft: 0,
    chinSharpRight: 0,
    shortFace: 0,
    chinTuck: 0,
    philtrum: 0,
    midFace: 0,
    lowerFace: 0,
    foreheadWidth: 0,
    foreheadHeight: 0,
    pupilSize: 0,
    eyePos: 0,
    noseShift: 0,
    mouthShift: 0,
    mouthM: 0,
    mouthTilt: 0,
    browDist: 0,
    browShape: 0,
    bodyFluency: 0,
    chestEnlarge: 0,
    chestLift: 0,
    shoulderWidth: 0,
    waistLen: 0,
    upperBodyLen: 0,
    longLegsThigh: 0,
    longLegsCalf: 0,
    retouchBbw: 0,
    retouchLjw: 0,
    retouchZzw: 0,
    retouchYjfg: 0,
    retouchSypt: 0,
    bodyHlHigh: 55,
    bodyHlLow: 50,
    retouchFlwLeft: 0,
    retouchFlwRight: 0,
    retouchSyptLeft: 0,
    retouchSyptRight: 0,
    retouchHuxuProtect: 0,
    eyeSizeLeft: 0,
    eyeSizeRight: 0,
    pupilSizeLeft: 0,
    pupilSizeRight: 0,
    eyeHeightLeft: 0,
    eyeHeightRight: 0,
    eyeWidthLeft: 0,
    eyeWidthRight: 0,
    eyePosLeft: 0,
    eyePosRight: 0,
    eyeCornerInLeft: 0,
    eyeCornerInRight: 0,
    eyeCornerOutLeft: 0,
    eyeCornerOutRight: 0,
    eyeLidDownLeft: 0,
    eyeLidDownRight: 0,
    eyeTiltLeft: 0,
    eyeTiltRight: 0,
    browThickLeft: 0,
    browThickRight: 0,
    browTiltLeft: 0,
    browTiltRight: 0,
    browHeightLeft: 0,
    browHeightRight: 0,
    browShapeLeft: 0,
    browShapeRight: 0,
    browLenLeft: 0,
    browLenRight: 0,
    browTailLeft: 0,
    browTailRight: 0,
    retouchClothesTopCoarse: 0,
    retouchClothesTopDetail: 0,
    retouchClothesBottomCoarse: 0,
    retouchClothesBottomDetail: 0,
    hairVolume: 0,
    hairVolumeLeft: 0,
    hairVolumeRight: 0,
    gumReduce: 0,
    gumReduceLeft: 0,
    gumReduceRight: 0,
    eyeSym: 0,
    eyeSymHori: 100,
    eyeSymSize: 100,
    eyeSymRef: 0,
    hairColorPreset: 0,
    hairColorAmount: 0,
    eyelightPreset: 0,
    eyelightAmount: 0,
    eyelightLeft: 100,
    eyelightRight: 100,
    eyelightRotation: 0,
    eyelightOffsetX: 0,
    eyelightOffsetY: 0,
    eyelightFlip: 0,
    skinPickerAmount: 0,
    skinPickerR: 226,
    skinPickerG: 184,
    skinPickerB: 162,
    face3dPitch: 0,
    face3dYaw: 0,
    face3dRoll: 0,
    smile3d: 0,
    makeupLipColor: 0,
    makeupLipAmount: 0,
    makeupBlushColor: 0,
    makeupBlushAmount: 0,
    makeupContactPreset: 0,
    makeupContactAmount: 0,
    makeupTheme: 0,
    makeupThemeAmount: 0,
    retouchFootVeins: 0,
    retouchStretchMarks: 0,
    retouchToothRepair: 0,
    retouchEyelid: 0,
    retouchMakeupRemoval: 0,
    retouchClavicle: 0,
    retouchPlump: 0,
    retouchJawline: 0,
    retouchTattooRemove: 0,
  };
}

describe('Electron control catalog and history state', () => {
  it('exposes unique controls covering all adjustment, portrait, and newly wired Halide FX fields', () => {
    const allIds = [
      ...ADJUSTMENT_GROUPS.flatMap((g) => g.controls),
      ...PORTRAIT_GROUPS.flatMap((g) => g.controls),
      ...LOCAL_CONTROLS,
    ].map((c) => c.id);

    expect(new Set(allIds).size).toBe(allIds.length);
    expect(PORTRAIT_GROUPS.flatMap((g) => g.controls)).toHaveLength(200);
    const legacyControls = PORTRAIT_GROUPS.filter((g) => g.id !== 'retouchSkin').flatMap((g) => g.controls);
    expect(legacyControls).toHaveLength(124);
    const base = makeStubParams();
    for (const ctrl of legacyControls) {
      expect(ctrl.get(base)).toBe(ctrl.defaultValue);
      const field = ctrl.id === 'faceRetouch' ? 'blemish' : ctrl.id;
      expect(ctrl.set(base, 37)).toEqual({ ...base, [field]: 37 });
    }
    for (const field of RETOUCH_FIELDS) expect(allIds).toContain(field);

    for (const id of ['faceRetouch', 'bodySlim', 'longLegs', 'silkworm', 'fade', 'softGlow', 'colorDispersion', 'radialBlur', 'aiDenoiseAmount', 'sharpen', 'vignette']) {
      expect(allIds).toContain(id);
    }
    for (const hiddenId of ['blemish', 'portraitBlur', 'makeupProtect']) {
      expect(allIds).not.toContain(hiddenId);
    }
  });

  it('declares numeric retouch parameters explicitly in Electron and Node types', () => {
    expectTypeOf<Pick<AdjustParams, typeof RETOUCH_FIELDS[number]>>().toEqualTypeOf<{
      retouchTextured: number;
      retouchNeutralGray: number;
      retouchBlemish: number;
      retouchFlw: number;
      retouchFaceSkinUnify: number;
      retouchBodyHLSmooth: number;
      retouchBodyNeutralGray: number;
      retouchEyeHxs: number;
    }>();
    expectTypeOf<Pick<Adjustments, typeof RETOUCH_FIELDS[number]>>().toEqualTypeOf<{
      retouchTextured?: number;
      retouchNeutralGray?: number;
      retouchBlemish?: number;
      retouchFlw?: number;
      retouchFaceSkinUnify?: number;
      retouchBodyHLSmooth?: number;
      retouchBodyNeutralGray?: number;
      retouchEyeHxs?: number;
    }>();
    expectTypeOf<SdkConfig['retouchModelsDir']>().toEqualTypeOf<string | undefined>();
  });

  it('exposes independent whole-image retouch controls with zero defaults', () => {
    const group = PORTRAIT_GROUPS.find((g) => g.id === 'retouchSkin')!;
    expect(group.title).toBe('AI 皮肤精修');
    expect(group.defaultOpen).toBe(true);
    expect(group.controls.slice(0, RETOUCH_FIELDS.length).map((ctrl) => ctrl.id)).toEqual(RETOUCH_FIELDS);
    const labels = [
      '祛斑祛痘', '质感磨皮', '面部中性灰', '祛法令纹',
      '面部肤色统一', '身体高低频磨皮', '身体中性灰', '祛眼睛红血丝',
    ];
    const defaults = makeStubParams();
    const base = {
      ...defaults, activeFace: 2, blemish: 80, skinSmooth: 35, neutralGrayStereoscopic: 20,
      faceSkinUniform: 45, bodySkinUniform: 65, eyeRed: 85,
      retouchTextured: 11, retouchNeutralGray: 22, retouchBlemish: 33, retouchFlw: 44,
      retouchFaceSkinUnify: 55, retouchBodyHLSmooth: 66, retouchBodyNeutralGray: 77, retouchEyeHxs: 88,
    };
    group.controls.slice(0, RETOUCH_FIELDS.length).forEach((ctrl, index) => {
      const field = RETOUCH_FIELDS[index];
      expect(ctrl).toMatchObject({
        id: field, label: labels[index], min: 0, max: 100, step: 1, defaultValue: 0, isAi: true,
      });
      expect(defaults[field]).toBe(0);
      expect(ctrl.get(defaults)).toBe(0);
      for (const value of [0, 37, 100]) {
        const changed = ctrl.set(base, value);
        expect(changed).toEqual({ ...base, [field]: value });
        expect(ctrl.get(changed)).toBe(value);
        expect(changed).not.toBe(base);
      }
      expect(base[field]).toBe([33, 11, 22, 44, 55, 66, 77, 88][index]);
    });
  });

  it('resets the retouch group independently of legacy groups and activeFace', () => {
    const retouchGroup = PORTRAIT_GROUPS.find((g) => g.id === 'retouchSkin')!;
    const base = {
      ...makeStubParams(), activeFace: 2, exposure: 0.5,
      blemish: 80, skinSmooth: 35, neutralGrayStereoscopic: 20, keepTexture: 65,
      faceSkinUniform: 45, bodySkinUniform: 65, eyeRed: 85,
    };
    const changed = {
      ...base, retouchTextured: 25, retouchNeutralGray: 50, retouchBlemish: 75, retouchFlw: 44,
      retouchFaceSkinUnify: 55, retouchBodyHLSmooth: 66, retouchBodyNeutralGray: 77, retouchEyeHxs: 88,
    };
    expect(resetGroupDefaults(changed, retouchGroup)).toEqual(base);
    for (const group of [...ADJUSTMENT_GROUPS, ...PORTRAIT_GROUPS].filter((g) => g.id !== retouchGroup.id)) {
      const reset = resetGroupDefaults(changed, group);
      for (const field of RETOUCH_FIELDS) expect(reset[field]).toBe(changed[field]);
      expect(reset.activeFace).toBe(2);
      for (const ctrl of group.controls) expect(ctrl.get(reset)).toBe(ctrl.defaultValue);
    }
    expect(changed).toMatchObject({
      retouchTextured: 25, retouchNeutralGray: 50, retouchBlemish: 75, retouchFlw: 44,
      retouchFaceSkinUnify: 55, retouchBodyHLSmooth: 66, retouchBodyNeutralGray: 77, retouchEyeHxs: 88,
    });
  });

  it.each([0, 3, RETOUCH_FIELDS.length])('replays project JSON and history with %i saved retouch fields', (savedRetouchCount) => {
    const defaults = makeStubParams();
    const saved: AdjustParams = {
      ...defaults, activeFace: 2, blemish: 80, skinSmooth: 35, neutralGrayStereoscopic: 20,
      faceSkinUniform: 45, bodySkinUniform: 65, eyeRed: 85,
      retouchTextured: 25, retouchNeutralGray: 50, retouchBlemish: 75, retouchFlw: 44,
      retouchFaceSkinUnify: 55, retouchBodyHLSmooth: 66, retouchBodyNeutralGray: 77, retouchEyeHxs: 88,
    };
    const savedParams: Partial<AdjustParams> = { ...saved };
    const omittedFields = RETOUCH_FIELDS.slice(savedRetouchCount);
    for (const field of omittedFields) delete savedParams[field];
    const curves = defaultCurves();
    curves[0] = [[0, 0], [0.5, 0.6], [1, 1]];
    const json = JSON.stringify({
      version: 2, current: 0, photos: [{ path: '/photos/portrait.jpg', params: savedParams, curves }],
    });
    const parsed = JSON.parse(json) as { current: number; photos: Array<Omit<PhotoRecord, 'params'> & { params: Partial<AdjustParams> }> };
    const photo = parsed.photos[parsed.current];
    // App restores project parameters by merging them over the native defaults.
    const restored = { ...defaults, ...photo.params };
    const expected = { ...saved };
    for (const field of omittedFields) expected[field] = 0;
    expect(restored).toEqual(expected);
    const group = PORTRAIT_GROUPS.find((g) => g.id === 'retouchSkin')!;
    group.controls.slice(0, RETOUCH_FIELDS.length).forEach((ctrl, index) => {
      expect(ctrl.get(restored)).toBe(expected[RETOUCH_FIELDS[index]]);
      expect(ctrl.get(photo.params as AdjustParams)).toBe(expected[RETOUCH_FIELDS[index]]);
    });
    expect(JSON.parse(JSON.stringify(restored))).toEqual(expected);
    expect(photo.curves).toEqual(curves);

    const initial = createInitialHistory(photoEditSnapshot({ params: restored, curves: photo.curves }));
    for (const ctrl of group.controls) {
      const edited = ctrl.set(restored, 90);
      const history = pushHistoryStep(initial, {
        label: ctrl.id, field: ctrl.id, ...photoEditSnapshot({ params: edited, curves: photo.curves }),
      });
      const undone = stepUndo(history);
      expect(undone.steps[undone.cursor].params).toEqual(expected);
      const redone = stepRedo(undone);
      expect(redone.steps[redone.cursor].params).toEqual({ ...expected, [ctrl.id]: 90 });
      expect(redone.steps[redone.cursor].curves).toEqual(curves);
    }
  });

  it('mutates, resets group defaults, and coalesces undo/redo history cleanly', () => {
    const base = makeStubParams();
    let hist = createInitialHistory(photoEditSnapshot({ params: base, curves: defaultCurves() }));

    const fxGroup = ADJUSTMENT_GROUPS.find((g) => g.id === 'fx')!;
    const fadeCtrl = fxGroup.controls.find((c) => c.id === 'fade')!;
    const s1 = fadeCtrl.set(base, 40);
    hist = pushHistoryStep(hist, { label: 'fade', field: 'fade', ...photoEditSnapshot({ params: s1, curves: defaultCurves() }) }, true);
    const s2 = fadeCtrl.set(s1, 75);
    hist = pushHistoryStep(hist, { label: 'fade', field: 'fade', ...photoEditSnapshot({ params: s2, curves: defaultCurves() }) }, true);

    expect(hist.steps).toHaveLength(2);
    expect(hist.steps[1].params.fade).toBe(75);

    const undone = stepUndo(hist);
    expect(undone.steps[undone.cursor].params.fade).toBe(0);
    const redone = stepRedo(undone);
    expect(redone.steps[redone.cursor].params.fade).toBe(75);

    const reset = resetGroupDefaults(s2, fxGroup);
    expect(reset.fade).toBe(0);
    expect(reset.vignetteMid).toBe(50);
  });

  it('maps grainSize and WB while keeping model repair independent of flattening and contour', () => {
    const base = makeStubParams();
    const fxGroup = ADJUSTMENT_GROUPS.find((g) => g.id === 'fx')!;
    const grainSizeCtrl = fxGroup.controls.find((c) => c.id === 'grainSize')!;
    const withGrain = grainSizeCtrl.set(base, 50);
    expect(withGrain.grainSize).toBeCloseTo(2.0, 5);
    expect(grainSizeCtrl.get(withGrain)).toBe(50);

    const basicGroup = ADJUSTMENT_GROUPS.find((g) => g.id === 'basic')!;
    const kelvinCtrl = basicGroup.controls.find((c) => c.id === 'kelvin')!;
    expect(kelvinCtrl.defaultValue).toBe(0);
    expect(kelvinCtrl.set(base, 5500).kelvin).toBe(5500);

    const beautyGroup = PORTRAIT_GROUPS.find((g) => g.id === 'beauty')!;
    const faceRetouchCtrl = beautyGroup.controls.find((c) => c.id === 'faceRetouch')!;
    expect(faceRetouchCtrl.label).toBe('脸部修图');
    const retouched = faceRetouchCtrl.set(base, 80);
    expect(retouched.blemish).toBe(80);
    expect(retouched.skinSmooth).toBe(0);
    expect(retouched.neutralGrayStereoscopic).toBe(0);
    expect(faceRetouchCtrl.get(retouched)).toBe(80);
    const flatten = beautyGroup.controls.find((c) => c.id === 'skinSmooth')!;
    const contour = beautyGroup.controls.find((c) => c.id === 'neutralGrayStereoscopic')!;
    const mixed = contour.set(flatten.set(retouched, 35), 20);
    expect(mixed.blemish).toBe(80);
    expect(mixed.skinSmooth).toBe(35);
    expect(mixed.neutralGrayStereoscopic).toBe(20);
    const modelOff = faceRetouchCtrl.set(mixed, 0);
    expect(modelOff.blemish).toBe(0);
    expect(modelOff.skinSmooth).toBe(35);
    expect(modelOff.neutralGrayStereoscopic).toBe(20);

    const resetBeauty = resetGroupDefaults(retouched, beautyGroup);
    expect(resetBeauty.blemish).toBe(0);
    expect(resetBeauty.skinSmooth).toBe(0);
    expect(resetBeauty.neutralGrayStereoscopic).toBe(0);
  });

  it('evaluates smooth monotone cubic curves rather than piecewise straight lines', async () => {
    const { evalMonotoneCubic, buildSmoothCurvePath } = await import('../components/CurveEditor');
    const pts: [number, number][] = [
      [0, 0],
      [0.25, 0.45],
      [0.75, 0.65],
      [1, 1],
    ];
    expect(evalMonotoneCubic(pts, 0.25)).toBeCloseTo(0.45, 6);
    expect(evalMonotoneCubic(pts, 0.75)).toBeCloseTo(0.65, 6);
    // Midpoint at 0.125 should bow smoothly above linear midpoint 0.225
    const mid = evalMonotoneCubic(pts, 0.125);
    expect(mid).toBeGreaterThan(0.225);
    // Monotone control points stay monotone across dense samples
    let prev = -1;
    for (let i = 0; i <= 64; i += 1) {
      const y = evalMonotoneCubic(pts, i / 64);
      expect(y).toBeGreaterThanOrEqual(prev - 1e-6);
      prev = y;
    }
    const path = buildSmoothCurvePath(pts);
    expect(path.startsWith('M 0.00 256.00')).toBe(true);
    expect(path.split('L ').length).toBeGreaterThan(100);

    const { removeInteriorCurvePoint, evalParametricCurve, buildParametricCurvePath } = await import(
      '../components/CurveEditor'
    );
    expect(removeInteriorCurvePoint(pts, 0)).toHaveLength(4);
    expect(removeInteriorCurvePoint(pts, 3)).toHaveLength(4);
    expect(removeInteriorCurvePoint(pts, 1)).toEqual([
      [0, 0],
      [0.75, 0.65],
      [1, 1],
    ]);

    const splits: [number, number, number] = [25, 50, 75];
    expect(evalParametricCurve([0, 0, 0, 0], splits, 0.37)).toBeCloseTo(0.37, 6);
    for (let r = 0; r < 4; r += 1) {
      const regions: [number, number, number, number] = [0, 0, 0, 0];
      regions[r] = 80;
      expect(evalParametricCurve(regions, splits, 0)).toBe(0);
      expect(evalParametricCurve(regions, splits, 1)).toBe(1);
      let prevP = -1;
      let maxDiff = 0;
      for (let i = 0; i <= 128; i += 1) {
        const x = i / 128;
        const y = evalParametricCurve(regions, splits, x);
        expect(y).toBeGreaterThanOrEqual(prevP - 1e-6);
        prevP = y;
        maxDiff = Math.max(maxDiff, Math.abs(y - x));
      }
      expect(maxDiff).toBeGreaterThan(0.03);
      expect(buildParametricCurvePath(regions, splits).startsWith('M 0.00 256.00')).toBe(true);
    }
  });

  it('always pads pointColors to length 8 while honoring pointCount', async () => {
    const {
      emptyPointColor,
      readActivePointColors,
      writeActivePointColors,
    } = await import('../components/PointColorPanel');
    const paddedEmpty = writeActivePointColors([]);
    expect(paddedEmpty).toHaveLength(8);
    expect(readActivePointColors({ pointCount: 0, pointColors: paddedEmpty })).toEqual([]);

    const picked = { ...emptyPointColor(), lum: 0.65, chroma: 0.2, hue: 28, hueShift: 15 };
    const paddedOne = writeActivePointColors([picked]);
    expect(paddedOne).toHaveLength(8);
    expect(readActivePointColors({ pointCount: 1, pointColors: paddedOne })).toEqual([picked]);
  });

  it('restores V 脸 label, widened bidirectional ranges, hidden face sculpt controls, preset philtrum signs, and separate body smooth controls', async () => {
    const { FACE_RESHAPE_TABS } = await import('../schema/portrait/shape');
    const { PORTRAIT_SECTIONS_TOP } = await import('../schema/portrait/skin');
    const { FACIAL_PRESET_KEYS, FACIAL_PRESETS, applyFacialPreset } = await import('../schema/facialPresets');

    const faceTab = FACE_RESHAPE_TABS.find((t) => t.id === 'face')!;
    const vFaceCtrl = faceTab.controls.find((c) => c.key === 'vFace')!;
    expect(vFaceCtrl.label).toBe('V 脸');
    expect(vFaceCtrl.children?.map((c) => c.label)).toEqual(['V 脸-左', 'V 脸-右']);
    expect(faceTab.controls.find((c) => c.key === 'shortFace')).toMatchObject({ min: -100, max: 100 });
    expect(faceTab.controls.find((c) => c.key === 'chinTuck')).toMatchObject({ min: -100, max: 100 });
    expect(faceTab.controls.find((c) => c.key === 'dianxiaba')).toMatchObject({ min: -100, max: 100 });
    expect(faceTab.controls.find((c) => c.key === 'shouxiaba')).toMatchObject({ min: -100, max: 100 });

    const eyesTab = FACE_RESHAPE_TABS.find((t) => t.id === 'eyes')!;
    for (const k of ['eyeCornerIn', 'eyeCornerOut', 'eyeLidDown'] as const) {
      expect(eyesTab.controls.find((c) => c.key === k)).toMatchObject({ min: -100, max: 100 });
    }
    const noseTab = FACE_RESHAPE_TABS.find((t) => t.id === 'nose')!;
    expect(noseTab.controls.find((c) => c.key === 'noseRoot')).toMatchObject({ min: -100, max: 100 });
    const mouthTab = FACE_RESHAPE_TABS.find((t) => t.id === 'mouth')!;
    expect(mouthTab.controls.find((c) => c.key === 'mouthM')).toMatchObject({ min: -100, max: 100 });

    expect(FACIAL_PRESET_KEYS).toContain('vFace');
    expect(FACIAL_PRESET_KEYS).toContain('dianxiaba');
    expect(FACIAL_PRESET_KEYS).toContain('shouxiaba');
    expect(FACIAL_PRESET_KEYS).toContain('noseRoot');
    for (const label of ['幼态', '少年', '长脸适用']) {
      const p = FACIAL_PRESETS.find((x) => x.label === label)!;
      expect(p.values.philtrum).toBeGreaterThan(0);
    }

    const base = makeStubParams();
    const withVFace = { ...base, vFace: 42, dianxiaba: 35, shouxiaba: 20, noseRoot: 15 };
    const cleared = applyFacialPreset(withVFace, 0, 100);
    expect(cleared.vFace).toBe(0);
    expect(cleared.dianxiaba).toBe(0);
    expect(cleared.shouxiaba).toBe(0);
    expect(cleared.noseRoot).toBe(0);

    const skinSection = PORTRAIT_SECTIONS_TOP.find((s) => s.id === 'skin')!;
    const smoothGroup = skinSection.subGroups.find((g) => g.title === '磨皮')!;
    expect(smoothGroup.controls.some((c) => c.key === 'retouchBodyHLSmooth')).toBe(true);
    expect(smoothGroup.controls.some((c) => c.key === 'retouchBodyNeutralGray')).toBe(false);
  });
});
