import { describe, expect, expectTypeOf, it } from 'vitest';
import { ADJUSTMENT_GROUPS, LOCAL_CONTROLS, PORTRAIT_GROUPS, defaultCurves, resetGroupDefaults } from '../schema/controls';
import { createInitialHistory, pushHistoryStep, stepRedo, stepUndo } from '../state/history';
import type { AdjustParams, PhotoRecord } from '../types/editor';
import type { Adjustments, SdkConfig } from '../../../sdk/node';

const STUDENT_FIELDS = [
  'studentBlemish', 'studentTextured', 'studentNeutralGray', 'studentFlw',
  'studentFaceSkinUnify', 'studentBodyHLSmooth', 'studentBodyNeutralGray', 'studentEyeHxs',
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
    studentTextured: 0,
    studentNeutralGray: 0,
    studentBlemish: 0,
    studentFlw: 0,
    studentFaceSkinUnify: 0,
    studentBodyHLSmooth: 0,
    studentBodyNeutralGray: 0,
    studentEyeHxs: 0,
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
    faceSmall: 0,
    vFace: 0,
    chinLen: 0,
    chinSharp: 0,
    eyeSize: 0,
    eyeDist: 0,
    noseSize: 0,
    mouthSize: 0,
    mouthWidth: 0,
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
    expect(PORTRAIT_GROUPS.flatMap((g) => g.controls)).toHaveLength(41);
    const legacyControls = PORTRAIT_GROUPS.filter((g) => g.id !== 'studentSkin').flatMap((g) => g.controls);
    expect(legacyControls).toHaveLength(33);
    const base = makeStubParams();
    for (const ctrl of legacyControls) {
      expect(ctrl.get(base)).toBe(ctrl.defaultValue);
      const field = ctrl.id === 'faceRetouch' ? 'blemish' : ctrl.id;
      expect(ctrl.set(base, 37)).toEqual({ ...base, [field]: 37 });
    }
    for (const field of STUDENT_FIELDS) expect(allIds).toContain(field);

    for (const id of ['faceRetouch', 'silkworm', 'bodySlim', 'longLegs', 'fade', 'softGlow', 'colorDispersion', 'radialBlur', 'aiDenoiseAmount', 'sharpen', 'vignette']) {
      expect(allIds).toContain(id);
    }
    for (const hiddenId of ['blemish', 'portraitBlur']) {
      expect(allIds).not.toContain(hiddenId);
    }
  });

  it('declares numeric student parameters explicitly in Electron and Node types', () => {
    expectTypeOf<Pick<AdjustParams, typeof STUDENT_FIELDS[number]>>().toEqualTypeOf<{
      studentTextured: number;
      studentNeutralGray: number;
      studentBlemish: number;
      studentFlw: number;
      studentFaceSkinUnify: number;
      studentBodyHLSmooth: number;
      studentBodyNeutralGray: number;
      studentEyeHxs: number;
    }>();
    expectTypeOf<Pick<Adjustments, typeof STUDENT_FIELDS[number]>>().toEqualTypeOf<{
      studentTextured?: number;
      studentNeutralGray?: number;
      studentBlemish?: number;
      studentFlw?: number;
      studentFaceSkinUnify?: number;
      studentBodyHLSmooth?: number;
      studentBodyNeutralGray?: number;
      studentEyeHxs?: number;
    }>();
    expectTypeOf<SdkConfig['studentModelsDir']>().toEqualTypeOf<string | undefined>();
  });

  it('exposes independent whole-image student controls with zero defaults', () => {
    const group = PORTRAIT_GROUPS.find((g) => g.id === 'studentSkin')!;
    expect(group.title).toBe('自训练皮肤精修');
    expect(group.defaultOpen).toBe(true);
    expect(group.controls.map((ctrl) => ctrl.id)).toEqual(STUDENT_FIELDS);
    const labels = [
      '祛斑祛痘', '质感磨皮', '面部中性灰', '祛法令纹',
      '面部肤色统一', '身体高低频磨皮', '身体中性灰', '祛眼睛红血丝',
    ];
    const defaults = makeStubParams();
    const base = {
      ...defaults, activeFace: 2, blemish: 80, skinSmooth: 35, neutralGrayStereoscopic: 20,
      faceSkinUniform: 45, bodySkinUniform: 65, eyeRed: 85,
      studentTextured: 11, studentNeutralGray: 22, studentBlemish: 33, studentFlw: 44,
      studentFaceSkinUnify: 55, studentBodyHLSmooth: 66, studentBodyNeutralGray: 77, studentEyeHxs: 88,
    };
    group.controls.forEach((ctrl, index) => {
      const field = STUDENT_FIELDS[index];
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

  it('resets the student group independently of legacy groups and activeFace', () => {
    const studentGroup = PORTRAIT_GROUPS.find((g) => g.id === 'studentSkin')!;
    const base = {
      ...makeStubParams(), activeFace: 2, exposure: 0.5,
      blemish: 80, skinSmooth: 35, neutralGrayStereoscopic: 20, keepTexture: 65,
      faceSkinUniform: 45, bodySkinUniform: 65, eyeRed: 85,
    };
    const changed = {
      ...base, studentTextured: 25, studentNeutralGray: 50, studentBlemish: 75, studentFlw: 44,
      studentFaceSkinUnify: 55, studentBodyHLSmooth: 66, studentBodyNeutralGray: 77, studentEyeHxs: 88,
    };
    expect(resetGroupDefaults(changed, studentGroup)).toEqual(base);
    for (const group of [...ADJUSTMENT_GROUPS, ...PORTRAIT_GROUPS].filter((g) => g.id !== studentGroup.id)) {
      const reset = resetGroupDefaults(changed, group);
      for (const field of STUDENT_FIELDS) expect(reset[field]).toBe(changed[field]);
      expect(reset.activeFace).toBe(2);
      for (const ctrl of group.controls) expect(ctrl.get(reset)).toBe(ctrl.defaultValue);
    }
    expect(changed).toMatchObject({
      studentTextured: 25, studentNeutralGray: 50, studentBlemish: 75, studentFlw: 44,
      studentFaceSkinUnify: 55, studentBodyHLSmooth: 66, studentBodyNeutralGray: 77, studentEyeHxs: 88,
    });
  });

  it.each([0, 3, STUDENT_FIELDS.length])('replays project JSON and history with %i saved student fields', (savedStudentCount) => {
    const defaults = makeStubParams();
    const saved: AdjustParams = {
      ...defaults, activeFace: 2, blemish: 80, skinSmooth: 35, neutralGrayStereoscopic: 20,
      faceSkinUniform: 45, bodySkinUniform: 65, eyeRed: 85,
      studentTextured: 25, studentNeutralGray: 50, studentBlemish: 75, studentFlw: 44,
      studentFaceSkinUnify: 55, studentBodyHLSmooth: 66, studentBodyNeutralGray: 77, studentEyeHxs: 88,
    };
    const savedParams: Partial<AdjustParams> = { ...saved };
    const omittedFields = STUDENT_FIELDS.slice(savedStudentCount);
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
    const group = PORTRAIT_GROUPS.find((g) => g.id === 'studentSkin')!;
    group.controls.forEach((ctrl, index) => {
      expect(ctrl.get(restored)).toBe(expected[STUDENT_FIELDS[index]]);
      expect(ctrl.get(photo.params as AdjustParams)).toBe(expected[STUDENT_FIELDS[index]]);
    });
    expect(JSON.parse(JSON.stringify(restored))).toEqual(expected);
    expect(photo.curves).toEqual(curves);

    const initial = createInitialHistory(restored, photo.curves);
    for (const ctrl of group.controls) {
      const edited = ctrl.set(restored, 90);
      const history = pushHistoryStep(initial, {
        label: ctrl.id, field: ctrl.id, params: edited, curves: photo.curves,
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
    let hist = createInitialHistory(base, defaultCurves());

    const fxGroup = ADJUSTMENT_GROUPS.find((g) => g.id === 'fx')!;
    const fadeCtrl = fxGroup.controls.find((c) => c.id === 'fade')!;
    const s1 = fadeCtrl.set(base, 40);
    hist = pushHistoryStep(hist, { label: 'fade', field: 'fade', params: s1, curves: defaultCurves() }, true);
    const s2 = fadeCtrl.set(s1, 75);
    hist = pushHistoryStep(hist, { label: 'fade', field: 'fade', params: s2, curves: defaultCurves() }, true);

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

    const { removeInteriorCurvePoint } = await import('../components/CurveEditor');
    expect(removeInteriorCurvePoint(pts, 0)).toHaveLength(4);
    expect(removeInteriorCurvePoint(pts, 3)).toHaveLength(4);
    expect(removeInteriorCurvePoint(pts, 1)).toEqual([
      [0, 0],
      [0.75, 0.65],
      [1, 1],
    ]);
  });
});
