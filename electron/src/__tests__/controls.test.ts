import { describe, expect, it } from 'vitest';
import { ADJUSTMENT_GROUPS, LOCAL_CONTROLS, PORTRAIT_GROUPS, defaultCurves, resetGroupDefaults } from '../schema/controls';
import { createInitialHistory, pushHistoryStep, stepRedo, stepUndo } from '../state/history';
import type { AdjustParams } from '../types/editor';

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
    expect(PORTRAIT_GROUPS.flatMap((g) => g.controls)).toHaveLength(33);

    for (const id of ['silkworm', 'bodySlim', 'longLegs', 'fade', 'softGlow', 'portraitBlur', 'colorDispersion', 'radialBlur', 'aiDenoiseAmount', 'sharpen', 'vignette', 'calibRh']) {
      expect(allIds).toContain(id);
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

  it('tracks PointColor selections and HDR controls cleanly', () => {
    const base = makeStubParams();
    const hdrGroup = ADJUSTMENT_GROUPS.find((g) => g.id === 'hdr')!;
    const hdrMaxCtrl = hdrGroup.controls.find((c) => c.id === 'hdrMaxEv')!;
    const withHdr = hdrMaxCtrl.set({ ...base, hdrEnabled: true }, 4.2);
    expect(withHdr.hdrEnabled).toBe(true);
    expect(withHdr.hdrMaxEv).toBe(4.2);

    const withPoint = {
      ...withHdr,
      pointCount: 1,
      pointColors: [
        {
          lum: 0.65,
          chroma: 0.12,
          hue: 28,
          hueShift: 15,
          satShift: -10,
          lumShift: 5,
          variance: 0,
          range: 50,
          hueRange: 50,
          satRange: 50,
          lumRange: 50,
        },
      ],
    };
    expect(withPoint.pointColors).toHaveLength(1);
    expect(withPoint.pointColors[0].hue).toBe(28);
  });
});
