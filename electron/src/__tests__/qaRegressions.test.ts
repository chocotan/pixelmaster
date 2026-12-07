import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  collectSectionDefaults,
  PORTRAIT_SECTIONS_BOTTOM,
  FACE_RESHAPE_TABS,
} from '../schema/portraitSchema';
import { PORTRAIT_GROUPS } from '../schema/controls';

const srcDir = path.resolve(__dirname, '..');

describe('QA regression contracts: tile consistency, warp parity, and UI cleanup', () => {
  it('suppresses zoomed regionTiles in WebGL2 whenever live warpGrid is active (no 2x double-warp)', () => {
    const glSrc = fs.readFileSync(path.join(srcDir, 'components/canvas/webglRenderer.ts'), 'utf8');
    expect(glSrc).toMatch(/regionTiles\.length > 0 && !hasBlend && !useWarpBase && !hasWarp/);
  });

  it('prevents zoomed tile retouch splits in useRenderPipeline and useRegionTilePump', () => {
    const pipeSrc = fs.readFileSync(path.join(srcDir, 'hooks/useRenderPipeline.ts'), 'utf8');
    const warpSrc = fs.readFileSync(path.join(srcDir, 'hooks/render/useLiveWarpGrid.ts'), 'utf8');
    // Uses 192x192 warp grid for crisp facial accuracy
    expect(warpSrc).toContain('gridW: 192');
    expect(warpSrc).toContain('gridH: 192');
    // Settled render displays full-frame preview first and clears stale zoomed tiles atomically
    // so mixed gridStep / old-recipe tiles cannot coexist and Reset never blocks behind 12 tiles
    expect(pipeSrc).toContain('if (!skipRegionBump && regionTilesRef.current.length > 0)');
    expect(pipeSrc).toContain('clearRegionTiles()');

    // Background region tile pump always renders exact settled tiles (never interactive fast-drag)
    const pumpSrc = fs.readFileSync(path.join(srcDir, 'hooks/useRegionTilePump.ts'), 'utf8');
    expect(pumpSrc).toContain('interactive: false');
    expect(pumpSrc).not.toContain('interactive: useInteractive');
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
});
