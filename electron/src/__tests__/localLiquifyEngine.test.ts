import { describe, expect, it } from 'vitest';
import { LocalLiquifyEngine } from '../components/canvas/localLiquifyEngine';

describe('LocalLiquifyEngine', () => {
  it('preserves portrait aspect ratio from fallbackDims and updates warpVersion on Push', () => {
    const eng = new LocalLiquifyEngine();
    eng.syncFromBackend(null, null, true, { width: 341, height: 512 });
    expect(eng.height).toBe(384);
    expect(eng.width).toBe(256);
    expect(eng.active).toBe(false);

    const v0 = eng.warpVersion;
    const res = eng.applyDabs([
      {
        mode: 'push',
        x: 0.5,
        y: 0.5,
        dx: 0.06,
        dy: -0.02,
        radius: 0.18,
        pressure: 0.8,
        rate: 0.8,
        direction: 1,
        pinEdges: true,
      },
    ]);
    expect(res.warpDirty).toBe(true);
    expect(res.active).toBe(true);
    expect(eng.warpVersion).toBe(v0 + 1);

    const cx = Math.floor(eng.width / 2);
    const cy = Math.floor(eng.height / 2);
    const off = (cy * eng.width + cx) * 2;
    expect(Math.abs(eng.grid[off])).toBeGreaterThan(0.005);
    expect(Math.abs(eng.grid[off + 1])).toBeGreaterThan(0.001);
  });

  it('maintains aspect-ratio symmetry for PushLeft on non-square portraits', () => {
    const engV = new LocalLiquifyEngine();
    engV.syncFromBackend(null, null, false, { width: 120, height: 180 });
    engV.applyDabs([
      {
        mode: 'pushLeft',
        x: 0.5,
        y: 0.5,
        dx: 0,
        dy: 0.1, // 18 px vertically
        radius: 0.2,
        pressure: 0.8,
        rate: 0.8,
        direction: 1,
        pinEdges: false,
      },
    ]);
    const cx = Math.floor(engV.width / 2);
    const cy = Math.floor(engV.height / 2);
    const pxFromVert = Math.abs(engV.grid[(cy * engV.width + cx) * 2]) * engV.width;

    const engH = new LocalLiquifyEngine();
    engH.syncFromBackend(null, null, false, { width: 120, height: 180 });
    engH.applyDabs([
      {
        mode: 'pushLeft',
        x: 0.5,
        y: 0.5,
        dx: 0.15, // 18 px horizontally
        dy: 0,
        radius: 0.2,
        pressure: 0.8,
        rate: 0.8,
        direction: 1,
        pinEdges: false,
      },
    ]);
    const pxFromHoriz = Math.abs(engH.grid[(cy * engH.width + cx) * 2 + 1]) * engH.height;
    expect(pxFromVert).toBeGreaterThan(2);
    expect(pxFromHoriz).toBeGreaterThan(2);
    expect(Math.abs(pxFromVert / pxFromHoriz - 1)).toBeLessThan(0.12);
  });

  it('paints freeze/thaw masks, blocks push on frozen regions, and reconstructs toward identity', () => {
    const eng = new LocalLiquifyEngine();
    eng.syncFromBackend(null, null, false, { width: 128, height: 128 });

    const ov0 = eng.overlayVersion;
    const freezeRes = eng.applyDabs([
      {
        mode: 'freeze',
        x: 0.3,
        y: 0.5,
        dx: 0,
        dy: 0,
        radius: 0.15,
        pressure: 1.0,
        rate: 1.0,
        direction: 1,
        pinEdges: false,
      },
    ]);
    expect(freezeRes.freezeDirty).toBe(true);
    expect(eng.hasFreeze).toBe(true);
    expect(eng.overlayVersion).toBe(ov0 + 1);
    const frozenIdx = Math.floor(0.5 * 128) * 128 + Math.floor(0.3 * 128);
    expect(eng.freeze[frozenIdx]).toBeLessThan(0.1);
    expect(eng.overlayRgba[frozenIdx * 4 + 3]).toBeGreaterThan(100);

    // Push on frozen area vs unfrozen area
    eng.applyDabs([
      {
        mode: 'push',
        x: 0.3,
        y: 0.5,
        dx: 0.08,
        dy: 0,
        radius: 0.12,
        pressure: 1.0,
        rate: 1.0,
        direction: 1,
        pinEdges: false,
      },
      {
        mode: 'push',
        x: 0.75,
        y: 0.5,
        dx: 0.08,
        dy: 0,
        radius: 0.12,
        pressure: 1.0,
        rate: 1.0,
        direction: 1,
        pinEdges: false,
      },
    ]);
    const freeIdx = Math.floor(0.5 * 128) * 128 + Math.floor(0.75 * 128);
    const frozenDisp = Math.hypot(eng.grid[frozenIdx * 2], eng.grid[frozenIdx * 2 + 1]);
    const freeDisp = Math.hypot(eng.grid[freeIdx * 2], eng.grid[freeIdx * 2 + 1]);
    expect(frozenDisp).toBeLessThan(freeDisp * 0.1);

    // Reconstruct reduces displacement at the unfrozen center
    eng.applyDabs([
      {
        mode: 'reconstruct',
        x: 0.75,
        y: 0.5,
        dx: 0,
        dy: 0,
        radius: 0.15,
        pressure: 1.0,
        rate: 1.0,
        direction: 1,
        pinEdges: false,
      },
    ]);
    const afterRecon = Math.hypot(eng.grid[freeIdx * 2], eng.grid[freeIdx * 2 + 1]);
    expect(afterRecon).toBeLessThan(freeDisp * 0.8);

    // Thaw removes freeze mask at (0.3, 0.5)
    eng.applyDabs([
      {
        mode: 'thaw',
        x: 0.3,
        y: 0.5,
        dx: 0,
        dy: 0,
        radius: 0.25,
        pressure: 1.0,
        rate: 1.0,
        direction: 1,
        pinEdges: false,
      },
    ]);
    expect(eng.freeze[frozenIdx]).toBeGreaterThan(0.9);
    expect(eng.overlayRgba[frozenIdx * 4 + 3]).toBeLessThan(20);
  });
});
