import { afterEach, describe, expect, it, vi } from 'vitest';
import { AtomicPresenter, type PresentationView, type StageTextureCandidate } from '../viewport/AtomicPresenter';
import { drawPresentedSnapshot, disposeViewportGl, type GlState } from '../components/canvas/webglRenderer';
import type { CropSettings } from '../types/editor';

const CROP: CropSettings = { rect: { x: 0, y: 0, width: 1, height: 1 }, aspect: { kind: 'free' },
  quarterTurns: 0, straighten: 0, flipH: false, flipV: false };
function harness(cropEditing = false) {
  vi.stubGlobal('window', { devicePixelRatio: 1 });
  const presenter = new AtomicPresenter();
  const version = { photoEpoch: 1, intentSeq: 1, geometryRevision: 1, viewportSeq: 1 };
  const view: PresentationView = { viewportSize: { width: 200, height: 150 }, dpr: 1,
    imageRect: { left: 0, top: 0, width: 200, height: 150 }, zoom: 1,
    cropEditing, compareMode: 'none', crop: CROP };
  const target = { version, view, canvasSize: { width: 400, height: 300 },
    visibleRect: { x: 0, y: 0, width: 400, height: 300 }, targetDensity: 0.5,
    needsNeutral: false, cropEditing, crop: CROP };
  presenter.setTarget(target);
  const candidate = (role: StageTextureCandidate['role'], value = 80): StageTextureCandidate => ({
    role, width: 200, height: 150, rgba: new Uint8Array(200 * 150 * 4).fill(value),
    fullSize: target.canvasSize, validRect: target.visibleRect, version, crop: CROP, quality: 'exact',
  });
  const canvas = { width: 0, height: 0, style: {}, dataset: {} as Record<string, string>, getContext: (_kind: string) => gl };
  const values: Record<string, any> = { canvas, TEXTURE0: 33984, TEXTURE4: 33988,
    isContextLost: () => false, isTexture: () => true,
    getShaderParameter: () => true, getProgramParameter: () => true,
    getUniformLocation: vi.fn((_program: unknown, name: string) => name),
  };
  const gl = new Proxy(values, { get: (object, key: string) => {
    if (!(key in object)) object[key] = /^[A-Z0-9_]+$/.test(key) ? Object.keys(object).length + 1000
      : vi.fn(() => key.startsWith('create') ? {} : null);
    return object[key];
  } });
  const state: { current: GlState | null } = { current: null };
  const draw = (override: Partial<Parameters<typeof drawPresentedSnapshot>[0]> = {}) => drawPresentedSnapshot({
    canvas: canvas as unknown as HTMLCanvasElement, glStateRef: state, glFailedRef: { current: false },
    snapshot: presenter.getPresented(), staged: presenter.getStaged(),
    markUploaded: (role, digest) => presenter.markUploadedToGl(role, digest),
    commitReady: () => presenter.commitReady(), getProcessing: presenter.getProcessing,
    cropEditing, compareMode: 'none', splitPos: 0.5,
    containerSize: view.viewportSize, computedImgRect: view.imageRect, crop: CROP, zoom: 1, ...override,
  });
  const uniform = (name: string) => (gl.uniform1i.mock.calls as Array<[string, number]>).filter(([key]) => key === name).at(-1)?.[1];
  return { presenter, target, view, version, candidate, draw, canvas, gl, state, uniform };
}
afterEach(() => vi.unstubAllGlobals());

describe('one committed native scene and actual camera', () => {
  it('uploads native pixels, preserves sampler units, and releases every allocated texture', () => {
    const h = harness(); h.presenter.stageTexture(h.candidate('after'));
    const timings = h.draw();
    expect(timings?.sources).toEqual([h.presenter.getPresented().afterViewport]);
    expect(h.gl.createTexture).toHaveBeenCalledTimes(8);
    expect(h.gl.uniform1i.mock.calls.slice(0, 4).map((call: unknown[]) => call[1])).toEqual([0, 1, 2, 3]);
    expect(h.state.current!.after.front.lastRef).toBe(h.presenter.getPresented().afterViewport!.rgba);
    disposeViewportGl(h.state.current!);
    expect(h.gl.deleteTexture).toHaveBeenCalledTimes(8);
  });

  it('does not enlarge or clear the old image for wanted zoom; commits a single new ROI and camera together', () => {
    const h = harness(); h.presenter.stageTexture(h.candidate('after')); h.draw();
    const old = h.presenter.getPresented();
    const newView = { ...h.view, zoom: 5.35, imageRect: { left: -435, top: -326.25, width: 1070, height: 802.5 } };
    const nextVersion = { ...h.version, viewportSeq: 2 };
    h.presenter.setTarget({ ...h.target, version: nextVersion, view: newView,
      visibleRect: { x: 162, y: 121, width: 76, height: 58 }, targetDensity: 1 });
    const waiting = h.draw({ computedImgRect: newView.imageRect, zoom: 5.35 });
    expect(waiting?.sources).toEqual([old.afterViewport]);
    expect(h.presenter.getPresented().view).toBe(old.view);
    const rects = () => h.gl.uniform4f.mock.calls.filter((call: unknown[]) => call[0] === 'u_imgRectCss').at(-1).slice(1);
    expect(rects()).toEqual([0, 0, 200, 150]);
    expect(h.canvas.width).toBe(200);
    h.presenter.stageTexture({ ...h.candidate('after', 90), version: nextVersion,
      width: 100, height: 100, rgba: new Uint8Array(40_000).fill(90),
      validRect: { x: 150, y: 100, width: 100, height: 100 } });
    const result = h.draw({ computedImgRect: newView.imageRect, zoom: 5.35 });
    expect(h.presenter.getDisplayTarget().camera?.zoom).toBe(5.35);
    expect(h.presenter.getPresented().afterViewport?.rgba[0]).toBe(90);
    expect(rects()).toEqual([-435, -326.25, 1070, 802.5]);
    expect(result?.sources).toEqual([h.presenter.getPresented().afterViewport]);
    expect(h.uniform('u_hasUncropped')).toBe(0);
  });

  it('does not fill missing ROI coverage from any full/uncropped texture, even with the same recipe', () => {
    const h = harness();
    h.presenter.stageTexture(h.candidate('after')); h.presenter.stageTexture(h.candidate('uncropped', 1)); h.draw();
    const original = h.presenter.getPresented();
    const invalid = { ...original, afterViewport: { ...original.afterViewport!,
      validRect: { x: 150, y: 100, width: 100, height: 100 } } };
    const result = h.draw({ snapshot: invalid, commitReady: () => ({ promotedRoles: [], snapshot: invalid }) });
    expect(result).toBeUndefined();
    expect(h.uniform('u_hasAfter')).toBe(0);
    expect(h.uniform('u_hasUncropped')).toBe(0);
  });

  it('does not use edited pixels when original is missing', () => {
    const h = harness(); h.presenter.stageTexture(h.candidate('after')); h.draw();
    const scene = h.presenter.getPresented();
    const before = { ...scene, view: { ...h.view, compareMode: 'before' as const } };
    expect(h.draw({ snapshot: before, commitReady: () => ({ promotedRoles: [], snapshot: before }) })).toBeUndefined();
    expect(h.uniform('u_hasAfter')).toBe(0);
    expect(h.uniform('u_hasNeutral')).toBe(0);
  });

  it('Crop waits for uncropped instead of sampling a cropped after or old-direction source', () => {
    const h = harness(true);
    h.presenter.stageTexture(h.candidate('after')); expect(h.draw()).toBeUndefined();
    h.presenter.stageTexture({ ...h.candidate('uncropped'), crop: { ...CROP, quarterTurns: 2 } });
    expect(h.draw()).toBeUndefined();
    h.presenter.stageTexture(h.candidate('uncropped', 90));
    const result = h.draw();
    expect(result?.sources).toEqual([h.presenter.getPresented().uncroppedOverview]);
    expect(h.uniform('u_hasAfter')).toBe(0);
    expect(h.uniform('u_hasUncropped')).toBe(1);
  });

  it('split comparison commits only when both resources cover the same camera', () => {
    const h = harness(); h.presenter.stageTexture(h.candidate('after')); h.draw();
    const old = h.presenter.getPresented();
    h.presenter.setTarget({ ...h.target, view: { ...h.view, compareMode: 'split' }, needsNeutral: true });
    h.draw(); expect(h.presenter.getPresented().view).toBe(old.view);
    h.presenter.stageTexture(h.candidate('neutral', 1)); const result = h.draw();
    expect(h.presenter.getPresented().view?.compareMode).toBe('split');
    expect(result?.sources).toEqual([h.presenter.getPresented().afterViewport, h.presenter.getPresented().neutralBefore]);
  });

  it('does not apply an overlay from a different actual geometry, and never tints a processing original', () => {
    const h = harness(); h.presenter.stageTexture(h.candidate('after')); h.presenter.stageTexture(h.candidate('overlay', 10)); h.draw();
    const scene = h.presenter.getPresented();
    const projected = { ...scene, overlayMask: { ...scene.overlayMask!, version: { ...h.version, geometryRevision: 2 } } };
    h.draw({ snapshot: projected, commitReady: () => ({ promotedRoles: [], snapshot: projected }) });
    expect(h.uniform('u_hasOverlay')).toBe(0);
    const processing = { ...scene, afterViewport: { ...scene.afterViewport!, kind: 'original' as const } };
    h.draw({ snapshot: processing, commitReady: () => ({ promotedRoles: [], snapshot: processing }) });
    expect(h.uniform('u_hasOverlay')).toBe(0);
  });

  it('reports presenter processing after failure even while the displayed frame remains original', () => {
    const h = harness(); h.presenter.stageTexture({ ...h.candidate('after'), kind: 'original' }); h.draw();
    expect(JSON.parse(h.canvas.dataset.pmDisplayTarget).processing).toBe(true);
    h.presenter.failTarget(h.version); h.draw();
    expect(JSON.parse(h.canvas.dataset.pmDisplayTarget)).toMatchObject({ kind: 'original', processing: false });
  });

  it('retains the current backend Crop pixels while a different straighten snapshot is pending', () => {
    const h = harness(true); h.presenter.stageTexture(h.candidate('uncropped')); h.draw();
    const current = h.presenter.getPresented();
    const crop = { ...CROP, straighten: 17 };
    const version = { ...h.version, intentSeq: 2, geometryRevision: 2 };
    h.presenter.setTarget({ ...h.target, crop, version, view: { ...h.view, crop } });
    expect(h.draw({ crop })?.sources).toEqual([current.uncroppedOverview]);
    expect(h.gl.getUniformLocation.mock.calls.some((call: unknown[]) => String(call[1]).includes('cropPreview'))).toBe(false);
    h.presenter.stageTexture({ ...h.candidate('uncropped', 90), version, crop: CROP });
    h.draw({ crop }); expect(h.presenter.getPresented()).toBe(current);
    h.presenter.stageTexture({ ...h.candidate('uncropped', 90), version, crop });
    h.draw({ crop });
    expect(h.presenter.getPresented().uncroppedOverview?.rgba[0]).toBe(90);
    expect(h.presenter.getPresented().view?.crop.straighten).toBe(17);
  });

  it('repeated draws sample only the committed native photo without mutating it', () => {
    const h = harness(); h.presenter.stageTexture(h.candidate('after')); h.draw();
    const after = h.presenter.getPresented().afterViewport!;
    for (let i = 0; i < 4; i++) {
      expect(h.draw()?.sources).toEqual([after]);
      expect(h.state.current!.after.front.lastRef).toBe(after.rgba);
      expect(after.rgba.every((channel) => channel === 80)).toBe(true);
    }
  });

  it('does not upload/promote/acknowledge while the context is lost', () => {
    const h = harness(); h.presenter.stageTexture(h.candidate('after')); h.draw();
    const current = h.presenter.getPresented(); h.gl.isContextLost = () => true;
    h.presenter.stageTexture({ ...h.candidate('after', 90), version: { ...h.version, intentSeq: 2 } });
    expect(h.draw()).toBeUndefined();
    expect(h.presenter.getPresented()).toBe(current);
  });
});
