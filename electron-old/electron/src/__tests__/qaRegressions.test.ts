import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  collectSectionDefaults,
  PORTRAIT_SECTIONS_BOTTOM,
} from '../schema/portraitSchema';
import { FACE_RESHAPE_TABS } from '../schema/portrait/shape';
import { PORTRAIT_GROUPS } from '../schema/controls';

const srcDir = path.resolve(__dirname, '..');

describe('QA regression contracts: atomic presenter, warp parity, and UI cleanup', () => {
  it('uses AtomicPresenter 4-slot off-draw GL swaps with neutral split isolation and half-texel alignment', () => {
    const glSrc = fs.readFileSync(path.join(srcDir, 'components/canvas/webglRenderer.ts'), 'utf8');
    const shaderSrc = fs.readFileSync(path.join(srcDir, 'components/canvas/webglShaders.ts'), 'utf8');
    const presenterSrc = fs.readFileSync(path.join(srcDir, 'viewport/AtomicPresenter.ts'), 'utf8');
    expect(glSrc).toContain('uploadStagedSlotsToGl');
    expect(glSrc).toContain('swapPromotedGlSlots');
    expect(glSrc).toContain('isGlSlotComplete');
    expect(glSrc).not.toContain('regionTiles');
    expect(shaderSrc).toContain('alignTexelUv');
    expect(shaderSrc).not.toContain('sampleCatmullRom');
    expect(shaderSrc).not.toContain('u_warpGrid');
    expect(shaderSrc).toContain('u_after');
    expect(shaderSrc).toContain('u_neutral');
    expect(shaderSrc).toContain('u_uncropped');
    expect(shaderSrc).toContain('u_overlay');
    expect(shaderSrc).toContain('sampleOriginal');
    expect(presenterSrc).toContain('uploadedToGl && slot.visibleRectCovered && slot.targetDensityMet');
  });

  it('removes CPU blur downgrades, automatic parameter prediction and legacy clearRegionTiles flashes', () => {
    const pipeSrc = fs.readFileSync(path.join(srcDir, 'hooks/useRenderPipeline.ts'), 'utf8');
    const ctrlSrc = fs.readFileSync(path.join(srcDir, 'viewport/ViewportController.ts'), 'utf8');
    const viewMathSrc = fs.readFileSync(path.join(srcDir, 'viewport/viewMath.ts'), 'utf8');

    expect(ctrlSrc).not.toContain('computeWarpGrid');
    expect(ctrlSrc).not.toContain('LegacyDisplayPrediction');
    expect(ctrlSrc).not.toContain('isCpuBackend');
    expect(viewMathSrc).not.toContain('isCpuBackend');
    expect(pipeSrc).not.toContain('clearRegionTiles');
    expect(pipeSrc).not.toContain('useRegionTilePump');
    expect(fs.existsSync(path.join(srcDir, 'hooks/useRegionTilePump.ts'))).toBe(false);
    expect(fs.existsSync(path.join(srcDir, 'state/livePreviewStore.ts'))).toBe(false);
    expect(fs.existsSync(path.join(srcDir, 'state/previewStrategies.ts'))).toBe(false);
  });

  it('keeps repair feedback geometric and leaves all photo framing to Native', () => {
    const overlay = fs.readFileSync(path.join(srcDir, 'components/canvas/MaskAndBrushOverlay.tsx'), 'utf8');
    const mesh = fs.readFileSync(path.join(srcDir, 'components/canvas/LiquifyMeshOverlay.tsx'), 'utf8');
    const shader = fs.readFileSync(path.join(srcDir, 'components/canvas/webglShaders.ts'), 'utf8');
    expect(fs.existsSync(path.join(srcDir, 'components/canvas/LiveBrushPreviewCanvas.tsx'))).toBe(false);
    for (const source of [overlay, mesh]) {
      expect(source).not.toMatch(/drawImage|putImageData|getImageData|globalCompositeOperation|afterFrame|afterViewport/);
    }
    expect(overlay).toContain('repairDrag ?? pendingRepairStroke');
    expect(overlay).toContain('repairShowGuides');
    expect(shader).not.toMatch(/cropEditorUv|cropPreview|straighten|sin\(|cos\(/);
  });

  it('eliminates unbacked UI stubs and fixes mislabeled controls', () => {
    // 1. LinkedPairSlider delegates cleanly to ResetSlider (no fake rightOffset unlink state)
    const sliderSrc = fs.readFileSync(path.join(srcDir, 'components/ResetSlider.tsx'), 'utf8');
    expect(sliderSrc).not.toContain('rightOffset');

    // 2. PortraitTab binds target person pills to real activeFace (no fake ROLE_BUTTONS stub)
    const portraitSrc = fs.readFileSync(path.join(srcDir, 'components/inspector/PortraitTab.tsx'), 'utf8');
    expect(portraitSrc).not.toContain('ROLE_BUTTONS');
    expect(portraitSrc).toContain('activeFace');
    expect(portraitSrc).not.toContain('border-[#ECECEF]');

    // 3. BackgroundTab keeps working 背景修复笔 and removes unwired stubs
    const bgSrc = fs.readFileSync(path.join(srcDir, 'components/inspector/ClothesAndBgTabs.tsx'), 'utf8');
    expect(bgSrc).toContain('背景修复笔');
    expect(bgSrc).toContain('规划中');
    expect(bgSrc).not.toContain('bgSolidLeak');
    expect(bgSrc).not.toContain('bgSkyId');

    // 4. noseSize is consistently labeled 大小 across portraitSchema & controls
    const noseTab = FACE_RESHAPE_TABS.find((t) => t.id === 'nose');
    const noseSizeDef = noseTab?.controls.find((c) => c.key === 'noseSize');
    expect(noseSizeDef?.label).toBe('大小');
    const reshapeControls = PORTRAIT_GROUPS.find((s) => s.id === 'reshape')?.controls ?? [];
    expect(reshapeControls.find((c) => c.id === 'noseSize')?.label).toBe('大小');

    // 5. Calibration primary hue sliders are labeled 色相 (not 色温)
    const calibSrc = fs.readFileSync(
      path.join(srcDir, 'components/inspector/AdjustDetailAndEffects.tsx'),
      'utf8',
    );
    const calibSection = calibSrc.slice(calibSrc.indexOf('title="校准"'));
    expect(calibSection).toContain('label="色相"');
    expect(calibSection).not.toContain('label="色温"');

    // 6. Body slim section exposes bodySlim, bodyHeight, longLegs and separates 瘦腿
    const bodySection = PORTRAIT_SECTIONS_BOTTOM.find((s) => s.id === 'body');
    expect(bodySection).toBeDefined();
    const bodyKeys = new Set(collectSectionDefaults(bodySection!).map(([k]) => k));
    expect(bodyKeys.has('bodySlim')).toBe(true);
    expect(bodyKeys.has('bodyHeight')).toBe(true);
    expect(bodyKeys.has('longLegs')).toBe(true);
    expect(bodyKeys.has('thigh')).toBe(true);
    expect(bodyKeys.has('calf')).toBe(true);
  });

  it('guards manual liquify exit against race and supports crop double-click confirm', () => {
    const manualSrc = fs.readFileSync(path.join(srcDir, 'hooks/useManualTools.ts'), 'utf8');
    expect(manualSrc).toContain('liquifySessionSeqRef');

    const cropSrc = fs.readFileSync(path.join(srcDir, 'components/canvas/CropOverlay.tsx'), 'utf8');
    expect(cropSrc).toContain('onDoubleClick');
  });

  it('selects explicit original comparison before photo sampling, and coordinates stray-hair labels', () => {
    const shaderSrc = fs.readFileSync(path.join(srcDir, 'components/canvas/webglShaders.ts'), 'utf8');
    const main = shaderSrc.slice(shaderSrc.indexOf('void main()', shaderSrc.indexOf('export const FRAG_SRC')));
    const compareIdx = main.indexOf('if (u_compareMode == 2)');
    const photoIdx = main.indexOf('samplePhoto(imgUv');
    expect(compareIdx).toBeGreaterThan(-1);
    expect(photoIdx).toBeGreaterThan(compareIdx);
    expect(shaderSrc).not.toContain('u_bgColor * 0.9 + vec3(0.03)');

    const hairSection = PORTRAIT_SECTIONS_BOTTOM.find((s) => s.id === 'hair');
    const hairControls = hairSection?.subGroups.flatMap((g) => g.controls) ?? [];
    expect(hairControls.find((c) => c.key === 'retouchHairStrand')?.label).toBe('祛碎发-人物区域');
    expect(hairControls.find((c) => c.key === 'retouchQsf')?.label).toBe('祛碎发-背景区域');
    const portraitControls = PORTRAIT_GROUPS.find((g) => g.id === 'retouchSkin')?.controls ?? [];
    expect(portraitControls.find((c) => c.id === 'retouchHairStrand')?.label).toBe('祛碎发-人物区域');
    expect(portraitControls.find((c) => c.id === 'retouchQsf')?.label).toBe('祛碎发-背景区域');
  });
});
