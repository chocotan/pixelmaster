import { spawnSync } from 'node:child_process';
import { describe, expect, it } from 'vitest';
import { FRAG_SRC, VERT_SRC } from '../components/canvas/webglShaders';
const compiler = spawnSync('glslangValidator', ['--version'], { encoding: 'utf8' });

describe('single-source shader contract', () => {
  it.skipIf((compiler.error as NodeJS.ErrnoException | undefined)?.code === 'ENOENT')('compiles both ES shaders using the CPU GLSL compiler', () => {
    for (const [stage, source] of [['vert', VERT_SRC], ['frag', FRAG_SRC]]) {
      const result = spawnSync('glslangValidator', ['--stdin', '-S', stage], { input: source, encoding: 'utf8', timeout: 10_000 });
      expect(result.error).toBeUndefined(); expect(result.status, result.stdout + result.stderr).toBe(0);
    }
  });
  it('does not contain automatic color processing or any ROI-to-full fallback sampler', () => {
    expect(FRAG_SRC).not.toContain('applyLiveColorDelta');
    expect(FRAG_SRC).not.toContain('sampleAfterSide');
    expect(FRAG_SRC).not.toContain('u_useUncroppedForAfter');
    expect(FRAG_SRC).not.toContain('if (!sampled && u_hasUncropped');
    expect(FRAG_SRC).toContain('(baseUv - u_afterRect.xy)');
  });
  it('original comparison has no edited/Crop fallback', () => {
    const original = FRAG_SRC.slice(FRAG_SRC.indexOf('vec4 sampleOriginal('), FRAG_SRC.indexOf('void main()'));
    expect(original).toContain('u_neutral');
    expect(original).not.toContain('u_after');
    expect(original).not.toContain('u_uncropped');
  });
  it('has no manual displacement sampler or photo warp branch', () => {
    expect(FRAG_SRC).not.toContain('sampleWarp');
    expect(FRAG_SRC).not.toContain('u_warpGrid');
    expect(FRAG_SRC).not.toContain('u_hasWarp');
  });
  it('uses output coordinates for projected native overlays and confines overlays to a real image sample', () => {
    expect(FRAG_SRC).toContain('available && u_hasOverlay == 1');
    expect(FRAG_SRC).toContain('vec2 uv = imgUv;');
    expect(FRAG_SRC).not.toContain('u_overlayUsesBaseUv');
    expect(FRAG_SRC).toContain('alignTexelUv');
  });
});
