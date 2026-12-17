import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { AdjustParams, CurveBank, LoadedPhotoInfo, RenderViewportFrame, RenderViewportRequest } from '../types/editor';
import { ViewportController, type ViewportControllerCallbacks } from '../viewport/ViewportController';
import { photoPreviewCache } from '../state/photoPreviewCache';
import { beginInteraction } from '../state/interactionTrace';

const CURVES = [] as unknown as CurveBank;
const META = { path: '/photos/a.jpg', width: 4688, height: 7032, isRaw: false } as LoadedPhotoInfo;
function params(patch: Record<string, unknown> = {}): AdjustParams {
  return { exposure: 0, contrast: 0, saturation: 0, bodyHeight: 0, longLegs: 0, retouchQsf: 0,
    retouchHairColorUnify: 0, rotate: 0, zoom: 1, distortion: 0, keystoneV: 0, keystoneH: 0,
    crop: { rect: { x: 0, y: 0, width: 1, height: 1 }, aspect: { kind: 'free' },
      quarterTurns: 0, straighten: 0, flipH: false, flipV: false }, ...patch } as unknown as AdjustParams;
}
function deferred<T>() {
  let resolve!: (value: T) => void, reject!: (error: Error) => void;
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}
async function flush() { for (let i = 0; i < 20; i++) await Promise.resolve(); }
function frame(req: RenderViewportRequest, value = 80, width = req.outputWidth, height = req.outputHeight): RenderViewportFrame {
  return { ...req, role: req.role ?? 'after', quality: req.quality ?? 'exact',
    originX: req.roi?.originX ?? 0, originY: req.roi?.originY ?? 0,
    width: req.roi?.width ?? req.fullWidth!, height: req.roi?.height ?? req.fullHeight!,
    fullWidth: req.fullWidth!, fullHeight: req.fullHeight!, pixelWidth: width, pixelHeight: height,
    rgba: new Uint8Array(width * height * 4).fill(value), gpuMs: 1 };
}
function draw(ctrl: ViewportController) {
  for (const role of ['after', 'neutral', 'uncropped', 'overlay'] as const) {
    const slot = ctrl.presenter.getStaged()[role]; if (slot) ctrl.presenter.markUploadedToGl(role, slot.contentDigest);
  }
  return ctrl.presenter.commitReady();
}
function harness(options: { callbacks?: ViewportControllerCallbacks; recipe?: AdjustParams; dpr?: number;
  cachedMaterial?: { width: number; height: number; rgba: Uint8Array } | null; cropEditing?: boolean } = {}) {
  const calls: Array<{ req: RenderViewportRequest; result: ReturnType<typeof deferred<RenderViewportFrame>> }> = [];
  const renderViewport = vi.fn((req: RenderViewportRequest) => {
    const result = deferred<RenderViewportFrame>(); calls.push({ req, result }); return result.promise;
  });
  const loadEffectPyramidPreview = vi.fn(async () => options.cachedMaterial ?? null);
  const computeWarpGrid = vi.fn(async () => { throw new Error('Automatic grid generation is retired'); });
  const computeGlobalHistogram = vi.fn(async (req) => ({ ...req, histR: [1], histG: [2], histB: [3], histLuma: [4] }));
  vi.stubGlobal('window', { devicePixelRatio: options.dpr ?? 1, pixelmaster: { renderViewport,
    loadEffectPyramidPreview, computeWarpGrid, computeGlobalHistogram, cancelRender: vi.fn(async () => true) } });
  const callbacks = { onBasePreviewReady: vi.fn(), onOriginalPreviewReady: vi.fn(), onExactPreviewReady: vi.fn(),
    onPhotoLoadingChange: vi.fn(), onError: vi.fn(), ...options.callbacks };
  const ctrl = new ViewportController(callbacks);
  ctrl.updateCamera({ viewportSize: { width: 1200, height: 800 }, dpr: options.dpr ?? 1,
    cropEditing: options.cropEditing ?? false });
  const epoch = ctrl.invalidatePhoto(META.path); ctrl.markNativeReady(epoch, META);
  const recipe = options.recipe ?? params();
  ctrl.scheduleRender(recipe, CURVES, 'none', {}, true);
  return { ctrl, calls, callbacks, recipe, loadEffectPyramidPreview, computeWarpGrid, computeGlobalHistogram };
}
type Harness = ReturnType<typeof harness>;
async function original(h: Harness) {
  await flush();
  expect(h.calls[0].req).toMatchObject({ role: 'neutral', neutralCompare: true, quality: 'exact' });
  h.calls[0].result.resolve(frame(h.calls[0].req, 1)); await flush(); draw(h.ctrl);
}
async function edited(h: Harness) {
  await original(h);
  expect(h.calls[1].req.neutralCompare).toBe(false);
  h.calls[1].result.resolve(frame(h.calls[1].req, 80)); await flush(); draw(h.ctrl);
}
beforeEach(() => { vi.useFakeTimers(); photoPreviewCache.clear(); });
afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); });

describe('single native preview startup', () => {
  it('shows a screen-density original as processing, then replaces it with the complete edited recipe only after upload', async () => {
    const recipe = params({ bodyHeight: 50, longLegs: 50, retouchQsf: 50, retouchSxb: 50, exposure: 0.5 });
    const h = harness({ recipe, dpr: 2 });
    await original(h);
    expect(h.ctrl.presenter.getPresented().afterViewport?.kind).toBe('original');
    expect(h.callbacks.onOriginalPreviewReady).toHaveBeenCalledOnce();
    expect(h.callbacks.onBasePreviewReady).not.toHaveBeenCalled();
    expect(h.callbacks.onExactPreviewReady).not.toHaveBeenCalled();
    expect(h.callbacks.onPhotoLoadingChange).not.toHaveBeenCalledWith(false);
    expect(JSON.parse(h.calls[1].req.paramsJson)).toEqual(recipe);
    expect(h.calls[1].req.outputHeight).toBe(1552);
    h.calls[1].result.resolve(frame(h.calls[1].req, 80)); await flush();
    expect(h.callbacks.onExactPreviewReady).not.toHaveBeenCalled();
    expect(h.ctrl.presenter.getPresented().afterViewport?.kind).toBe('original');
    draw(h.ctrl);
    expect(h.ctrl.presenter.getPresented().afterViewport?.kind).toBe('edited');
    expect(h.ctrl.presenter.getPresented().afterViewport?.rgba[0]).toBe(80);
    expect(h.callbacks.onExactPreviewReady).toHaveBeenCalledOnce();
    expect(h.callbacks.onPhotoLoadingChange).toHaveBeenCalledWith(false);
    expect(h.computeWarpGrid).not.toHaveBeenCalled();
  });

  it('reuses only the same photo/recipe edited frame on reopen, never a path-only thumbnail or another recipe', async () => {
    const h = harness(); await edited(h);
    h.calls.length = 0;
    const epoch = h.ctrl.invalidatePhoto(META.path); h.ctrl.markNativeReady(epoch, META);
    h.ctrl.scheduleRender(h.recipe, CURVES, 'none', {}, true); await flush(); draw(h.ctrl);
    expect(h.calls[0].req.role).toBe('after');
    expect(h.ctrl.presenter.getPresented().afterViewport?.kind).toBe('edited');
    expect(h.ctrl.presenter.getPresented().afterViewport?.rgba[0]).toBe(80);
    h.calls[0].result.resolve(frame(h.calls[0].req)); await flush(); draw(h.ctrl);
    h.calls.length = 0;
    const other = h.ctrl.invalidatePhoto(META.path); h.ctrl.markNativeReady(other, META);
    h.ctrl.scheduleRender(params({ retouchSxb: 50 }), CURVES, 'none', {}, true); await flush();
    expect(h.calls[0].req.role).toBe('neutral');
    expect(h.ctrl.presenter.getPresented().afterViewport).toBeNull();
  });

  it('skips empty-tool edited caches for unbound manual/source state and does not publish such frames into that cache', async () => {
    const h = harness(); await edited(h);
    const cleanCache = photoPreviewCache.get(META.path);
    expect(cleanCache).not.toBeNull();
    h.calls.length = 0; h.loadEffectPyramidPreview.mockClear();
    const epoch = h.ctrl.invalidatePhoto(META.path, false); h.ctrl.markNativeReady(epoch, META);
    h.ctrl.scheduleRender(h.recipe, CURVES, 'none', {}, true); await original(h);
    expect(h.loadEffectPyramidPreview).not.toHaveBeenCalled();
    expect(h.ctrl.presenter.getDisplayTarget()).toMatchObject({ kind: 'original', processing: true });
    h.calls[1].result.resolve(frame(h.calls[1].req, 93)); await flush(); draw(h.ctrl);
    expect(h.ctrl.presenter.getPresented().afterViewport?.rgba[0]).toBe(93);
    expect(h.ctrl.presenter.getDisplayTarget()).toMatchObject({ kind: 'edited', processing: false });
    expect(photoPreviewCache.get(META.path)).toBe(cleanCache);
    h.calls.length = 0;
    const cleanEpoch = h.ctrl.invalidatePhoto(META.path, true); h.ctrl.markNativeReady(cleanEpoch, META);
    h.ctrl.scheduleRender(h.recipe, CURVES, 'none', {}, true); await flush(); draw(h.ctrl);
    expect(h.calls[0].req.role).toBe('after');
    expect(h.ctrl.presenter.getPresented().afterViewport?.rgba[0]).toBe(80);
  });

  it('does not treat an undersized edited material level as a missing edited recipe and fall back to original', async () => {
    const h = harness({ cachedMaterial: { width: 2, height: 3, rgba: new Uint8Array(24) }, dpr: 2 });
    await flush(); draw(h.ctrl);
    expect(h.calls).toHaveLength(1);
    expect(h.calls[0].req.role).toBe('after');
    expect(h.ctrl.presenter.getPresented().afterViewport).toBeNull();
    h.calls[0].result.resolve(frame(h.calls[0].req)); await flush(); draw(h.ctrl);
    expect(h.ctrl.presenter.getPresented().afterViewport?.kind).toBe('edited');
  });

  it('does not confuse equal original/edited pixels or a reused content digest with an already committed new recipe', async () => {
    const h = harness(); await original(h);
    h.calls[1].result.resolve({ ...frame(h.calls[1].req, 1), contentDigest: 'same-native-pixels' });
    await flush(); expect(h.callbacks.onExactPreviewReady).not.toHaveBeenCalled(); draw(h.ctrl);
    expect(h.ctrl.presenter.getDisplayTarget()).toMatchObject({ kind: 'edited', processing: false, quality: 'exact' });
    h.calls.length = 0;
    h.ctrl.scheduleRender(params({ retouchSxb: 50 }), CURVES, 'none', {}, true); await flush();
    h.calls[0].result.resolve({ ...frame(h.calls[0].req, 1), contentDigest: 'same-native-pixels' });
    await flush(); expect(h.callbacks.onExactPreviewReady).toHaveBeenCalledTimes(1);
    draw(h.ctrl); expect(h.callbacks.onExactPreviewReady).toHaveBeenCalledTimes(2);
  });

  it('shows a sufficient same-recipe backend cached frame without original and completes that version only once', async () => {
    const h = harness({ cachedMaterial: { width: 520, height: 780, rgba: new Uint8Array(520 * 780 * 4).fill(80) } });
    await flush(); draw(h.ctrl);
    expect(h.calls).toHaveLength(1); expect(h.calls[0].req.role).toBe('after');
    expect(h.ctrl.presenter.getDisplayTarget()).toMatchObject({ kind: 'edited', processing: false });
    expect(h.callbacks.onOriginalPreviewReady).not.toHaveBeenCalled();
    expect(h.callbacks.onExactPreviewReady).toHaveBeenCalledTimes(1);
    h.calls[0].result.resolve(frame(h.calls[0].req, 80)); await flush(); draw(h.ctrl);
    expect(h.callbacks.onExactPreviewReady).toHaveBeenCalledTimes(1);
  });

  it('does not publish a canceled earlier photo when A/B/A requests are coalesced', async () => {
    const h = harness(); await flush();
    const b = h.ctrl.invalidatePhoto('/photos/b.jpg'); h.ctrl.markNativeReady(b, { ...META, path: '/photos/b.jpg' });
    h.ctrl.scheduleRender(h.recipe, CURVES, 'none', {}, true);
    const a = h.ctrl.invalidatePhoto(META.path); h.ctrl.markNativeReady(a, META);
    h.ctrl.scheduleRender(h.recipe, CURVES, 'none', {}, true);
    h.calls[0].result.resolve(frame(h.calls[0].req, 5)); await flush(); draw(h.ctrl);
    expect(h.ctrl.presenter.getPresented().afterViewport).toBeNull();
    expect(h.calls[1].req.photoEpoch).toBe(a);
    h.calls[1].result.resolve(frame(h.calls[1].req, 1)); await flush(); draw(h.ctrl);
    expect(h.ctrl.presenter.getDisplayTarget()).toMatchObject({ version: { photoEpoch: a }, kind: 'original', processing: true });
    h.calls[2].result.resolve(frame(h.calls[2].req, 80)); await flush(); draw(h.ctrl);
    expect(h.ctrl.presenter.getDisplayTarget()).toMatchObject({ version: { photoEpoch: a }, kind: 'edited', processing: false });
  });

  it.each(['photoEpoch', 'intentSeq', 'recipeRevision', 'geometryRevision', 'viewportSeq'] as const)(
    'rejects a startup original with mismatched %s', async (key) => {
      const h = harness(); await flush();
      h.calls[0].result.resolve({ ...frame(h.calls[0].req), [key]: -1 }); await flush(); draw(h.ctrl);
      expect(h.ctrl.presenter.getPresented().afterViewport).toBeNull();
      expect(h.callbacks.onOriginalPreviewReady).not.toHaveBeenCalled();
    },
  );
});

describe('exact viewport body support', () => {
  const support = { features: [{ featureKey: 'longLegs', status: 'notApplicable' as const,
    applied: false, reason: 'legs unavailable', requestedValue: 50 }] };

  it('publishes the exact accepted after report and clears absent reports from older backends', async () => {
    const publish = vi.fn(); const h = harness({ callbacks: { onBodySupportChange: publish } });
    await original(h); publish.mockClear();
    h.calls[1].result.resolve({ ...frame(h.calls[1].req), bodySupport: support }); await flush();
    expect(publish).toHaveBeenCalledExactlyOnceWith(support);
    expect(h.computeWarpGrid).not.toHaveBeenCalled();
    draw(h.ctrl); h.calls.length = 0;
    h.ctrl.scheduleRender(params({ longLegs: 30 }), CURVES, 'none'); await flush();
    h.calls[0].result.resolve(frame(h.calls[0].req)); await flush();
    expect(publish).toHaveBeenLastCalledWith(null);
  });

  it.each(['photoEpoch', 'intentSeq', 'recipeRevision', 'geometryRevision', 'viewportSeq', 'role', 'density', 'quality'] as const)(
    'preserves the latest report when a frame has invalid %s', async (reason) => {
      const publish = vi.fn(); const h = harness({ callbacks: { onBodySupportChange: publish } });
      await original(h);
      h.calls[1].result.resolve({ ...frame(h.calls[1].req), bodySupport: support }); await flush(); draw(h.ctrl);
      publish.mockClear(); h.calls.length = 0;
      h.ctrl.scheduleRender(params({ longLegs: 30 }), CURVES, 'none'); await flush();
      const value = { ...frame(h.calls[0].req, 5, reason === 'density' ? 1 : undefined,
        reason === 'density' ? 1 : undefined), bodySupport: { features: [] } };
      if (reason === 'role') value.role = 'neutral';
      else if (reason === 'quality') value.quality = 'interactive';
      else if (reason !== 'density') value[reason] = -1;
      h.calls[0].result.resolve(value); await flush();
      expect(publish).not.toHaveBeenCalled();
    });

  it('does not let comparison or uncropped reports overwrite after support', async () => {
    const publish = vi.fn(); const h = harness({ callbacks: { onBodySupportChange: publish } });
    await original(h);
    h.calls[1].result.resolve({ ...frame(h.calls[1].req), bodySupport: support }); await flush(); draw(h.ctrl);
    publish.mockClear(); h.calls.length = 0;
    h.ctrl.switchCompare('before'); await flush();
    h.calls[0].result.resolve({ ...frame(h.calls[0].req), bodySupport: { features: [] } }); await flush(); draw(h.ctrl);
    h.ctrl.switchCompare('none');
    h.ctrl.updateCamera({ cropEditing: true }); vi.advanceTimersByTime(75); await flush();
    h.calls[1].result.resolve({ ...frame(h.calls[1].req), bodySupport: { features: [] } }); await flush();
    expect(publish).not.toHaveBeenCalled();
  });

  it.each(['frame', 'failure'] as const)('ignores a stale %s after a new recipe and clears current failures', async (outcome) => {
    const publish = vi.fn(); const h = harness({ callbacks: { onBodySupportChange: publish } });
    await original(h); publish.mockClear();
    h.ctrl.scheduleRender(params({ longLegs: 30 }), CURVES, 'none');
    if (outcome === 'frame') h.calls[1].result.resolve({ ...frame(h.calls[1].req), bodySupport: support });
    else h.calls[1].result.reject(new Error('old prepare failed'));
    await flush(); expect(publish).not.toHaveBeenCalled();
    h.calls[2].result.reject(new Error('current prepare failed')); await flush();
    expect(publish).toHaveBeenCalledExactlyOnceWith(null);
  });

  it('clears photo and recipe resets and does not reuse bitmap cache evidence on reopen', async () => {
    const publish = vi.fn(); const h = harness({ callbacks: { onBodySupportChange: publish } });
    await original(h);
    h.calls[1].result.resolve({ ...frame(h.calls[1].req), bodySupport: support }); await flush(); draw(h.ctrl);
    publish.mockClear(); h.calls.length = 0;
    const epoch = h.ctrl.invalidatePhoto(META.path);
    expect(publish).toHaveBeenLastCalledWith(null);
    h.ctrl.markNativeReady(epoch, META); h.ctrl.scheduleRender(h.recipe, CURVES, 'none'); await flush();
    expect(h.calls[0].req.role).toBe('after');
    expect(publish.mock.calls.every(([value]) => value === null)).toBe(true);
    h.calls[0].result.resolve({ ...frame(h.calls[0].req), bodySupport: support }); await flush();
    h.ctrl.invalidateRecipeCaches(); expect(publish).toHaveBeenLastCalledWith(null);
  });
});

describe('atomic camera and same-recipe edited material', () => {
  it.each([2, 5.35, 16])('keeps the current image AND camera while zoom %s is pending, then commits them together', async (zoom) => {
    const h = harness({ recipe: params({ bodyHeight: 50, longLegs: 50, retouchSxb: 50 }), dpr: 2 });
    await edited(h);
    const current = h.ctrl.presenter.getPresented();
    h.calls.length = 0;
    beginInteraction('pointer_up', 'zoom', 'zoom');
    h.ctrl.updateCamera({ zoom, pan: { x: 40, y: -20 } });
    draw(h.ctrl);
    expect(h.ctrl.presenter.getPresented().view).toBe(current.view);
    expect(h.ctrl.presenter.getPresented().afterViewport).toBe(current.afterViewport);
    vi.advanceTimersByTime(75); await flush();
    expect(h.calls).toHaveLength(1);
    expect(h.calls[0].req).toMatchObject({ role: 'after', neutralCompare: false });
    expect(JSON.parse(h.calls[0].req.paramsJson)).toEqual(h.recipe);
    expect(h.loadEffectPyramidPreview).toHaveBeenCalledOnce();
    h.calls[0].result.resolve(frame(h.calls[0].req, 90)); await flush();
    expect(h.ctrl.presenter.getPresented().view).toBe(current.view);
    draw(h.ctrl);
    const next = h.ctrl.presenter.getPresented();
    expect(next.view?.zoom).toBe(zoom);
    expect(next.afterViewport?.rgba[0]).toBe(90);
    expect(next.afterViewport?.fullSize).toEqual({ width: META.width, height: META.height });
  });

  it('keeps current camera on failure and discards late camera results without falling back to original', async () => {
    const h = harness(); await edited(h); h.calls.length = 0;
    const current = h.ctrl.presenter.getPresented();
    beginInteraction('pointer_up', 'zoom', 'zoom'); h.ctrl.updateCamera({ zoom: 5.35 });
    vi.advanceTimersByTime(75); await flush();
    h.ctrl.updateCamera({ zoom: 16 }); vi.advanceTimersByTime(75);
    h.calls[0].result.resolve(frame(h.calls[0].req, 5)); await flush(); draw(h.ctrl);
    expect(h.ctrl.presenter.getPresented().afterViewport).toBe(current.afterViewport);
    expect(h.calls[1].req.role).toBe('after');
    h.calls[1].result.reject(new Error('native region failed')); await flush(); draw(h.ctrl);
    expect(h.ctrl.presenter.getPresented().view).toBe(current.view);
    expect(h.ctrl.presenter.getPresented().afterViewport).toBe(current.afterViewport);
    expect(h.ctrl.presenter.getProcessing()).toBe(false);
    expect(h.ctrl.presenter.getTarget().version.viewportSeq).not.toBe(current.version.viewportSeq);
    expect(h.callbacks.onError).toHaveBeenCalledWith('Error: native region failed');
  });

  it('retains current edited pixels during double-chin edits and cancellation instead of producing automatic grids or original flashes', async () => {
    const h = harness({ recipe: params({ bodyHeight: 50, longLegs: 50, retouchQsf: 50 }) });
    await edited(h); h.calls.length = 0;
    const current = h.ctrl.presenter.getPresented();
    const target = { ...h.recipe, retouchSxb: 50 };
    h.ctrl.scheduleRender(target, CURVES, 'none', {}, false); await flush(); draw(h.ctrl);
    expect(h.ctrl.presenter.getPresented().afterViewport).toBe(current.afterViewport);
    expect(JSON.parse(h.calls[0].req.paramsJson)).toEqual(target);
    h.calls[0].result.reject(new Error('SDK operation cancelled')); await flush(); draw(h.ctrl);
    expect(h.ctrl.presenter.getPresented().afterViewport).toBe(current.afterViewport);
    expect(h.computeWarpGrid).not.toHaveBeenCalled();
  });

  it.each(['photoEpoch', 'intentSeq', 'recipeRevision', 'geometryRevision', 'viewportSeq', 'role', 'density'] as const)(
    'rejects an edited frame with invalid %s and does not complete the edit', async (reason) => {
      const h = harness(); await edited(h); h.calls.length = 0;
      const current = h.ctrl.presenter.getPresented(); const ready = vi.fn();
      h.ctrl.scheduleRender(params({ retouchSxb: 50 }), CURVES, 'none', {}, true, ready); await flush();
      const value = reason === 'density' ? frame(h.calls[0].req, 5, 1, 1) : frame(h.calls[0].req, 5);
      if (reason === 'role') value.role = 'neutral';
      else if (reason !== 'density') value[reason] = -1;
      h.calls[0].result.resolve(value); await flush(); draw(h.ctrl);
      expect(h.ctrl.presenter.getPresented().afterViewport).toBe(current.afterViewport);
      expect(ready).not.toHaveBeenCalled();
    },
  );
});

describe('explicit original, Crop and projected masks', () => {
  it('does not switch to original until it exists, and a delayed original cannot replace edited after release', async () => {
    const h = harness(); await edited(h); h.calls.length = 0;
    const current = h.ctrl.presenter.getPresented();
    h.ctrl.switchCompare('before'); await flush(); draw(h.ctrl);
    expect(h.ctrl.presenter.getPresented().view?.compareMode).toBe('none');
    expect(h.ctrl.presenter.getPresented().afterViewport).toBe(current.afterViewport);
    h.ctrl.switchCompare('none');
    h.calls[0].result.resolve(frame(h.calls[0].req, 1)); await flush(); draw(h.ctrl);
    expect(h.ctrl.presenter.getPresented().view?.compareMode).toBe('none');
    expect(h.ctrl.presenter.getPresented().afterViewport).toBe(current.afterViewport);
    h.ctrl.switchCompare('before'); await flush(); draw(h.ctrl);
    expect(h.ctrl.presenter.getPresented().view?.compareMode).toBe('before');
    expect(h.ctrl.presenter.getPresented().neutralBefore?.rgba[0]).toBe(1);
    h.ctrl.switchCompare('none'); draw(h.ctrl);
    expect(h.ctrl.presenter.getPresented().view?.compareMode).toBe('none');
    expect(h.ctrl.presenter.getPresented().afterViewport).toBe(current.afterViewport);
  });

  it('requests only an explicit uncropped native scene for Crop, retaining the old scene until that source arrives', async () => {
    const h = harness(); await edited(h); h.calls.length = 0;
    const current = h.ctrl.presenter.getPresented();
    beginInteraction('pointer_up', 'crop', 'crop'); h.ctrl.updateCamera({ cropEditing: true });
    vi.advanceTimersByTime(75); await flush(); draw(h.ctrl);
    expect(h.ctrl.presenter.getPresented().view).toBe(current.view);
    expect(h.calls[0].req).toMatchObject({ role: 'uncropped', uncropped: true });
    h.calls[0].result.resolve(frame(h.calls[0].req, 90)); await flush(); draw(h.ctrl);
    expect(h.ctrl.presenter.getPresented().view?.cropEditing).toBe(true);
    expect(h.ctrl.presenter.getPresented().uncroppedOverview?.rgba[0]).toBe(90);
  });

  it('sends a legal selected Crop to Native and stamps its complete straightened preview, including startup originals', async () => {
    const crop = { ...params().crop, straighten: 17, quarterTurns: 1, flipH: true,
      rect: { x: 0.2, y: 0.3, width: 0.5, height: 0.4 } };
    const h = harness({ recipe: params({ crop, retouchSxb: 50 }), cropEditing: true });
    await original(h);
    expect(h.calls[0].req).toMatchObject({ uncropped: true, neutralCompare: true, interactive: false });
    expect(JSON.parse(h.calls[0].req.paramsJson).crop).toEqual(crop);
    expect(h.ctrl.presenter.getPresented().uncroppedOverview?.crop).toMatchObject({
      rect: { x: 0, y: 0, width: 1, height: 1 }, straighten: 17, quarterTurns: 1, flipH: true,
    });
    expect(h.calls[1].req).toMatchObject({ role: 'uncropped', uncropped: true, quality: 'exact' });
    expect(JSON.parse(h.calls[1].req.paramsJson)).toEqual(h.recipe);
    h.calls[1].result.resolve(frame(h.calls[1].req, 90)); await flush(); draw(h.ctrl);
    const current = h.ctrl.presenter.getPresented();
    h.calls.length = 0;
    h.ctrl.scheduleRender(params({ ...h.recipe, crop: { ...crop, straighten: -12 } }), CURVES, 'none'); await flush(); draw(h.ctrl);
    expect(h.ctrl.presenter.getPresented()).toBe(current);
    expect(JSON.parse(h.calls[0].req.paramsJson).crop.straighten).toBe(-12);
    h.calls[0].result.reject(new Error('crop preview failed')); await flush(); draw(h.ctrl);
    expect(h.ctrl.presenter.getPresented()).toBe(current);
    expect(h.ctrl.presenter.getProcessing()).toBe(false);
  });

  it('accepts older color revisions with identical real geometry, but rejects falsely labelled lens/leg geometry', async () => {
    const h = harness(); await edited(h);
    const geometry = h.recipe;
    h.ctrl.scheduleRender({ ...h.recipe, exposure: 0.5 }, CURVES, 'none', {}, true); await flush();
    const overlay = { width: 2, height: 3, rgba: new Uint8Array(24), paramsGeometry: geometry,
      photoEpoch: h.ctrl.photoEpoch, geometryRevision: h.ctrl.geometryRevision, recipeRevision: h.ctrl.intentSeq - 1 };
    h.ctrl.setOverlayMask(overlay);
    const accepted = h.ctrl.presenter.getStaged().overlay;
    expect(accepted).not.toBeNull();
    expect(accepted?.version.intentSeq).toBe(overlay.recipeRevision);
    expect(accepted?.fullSize).toEqual({ width: META.width, height: META.height });
    for (const patch of [{ distortion: 50 }, { keystoneV: 50 }, { bodyHeight: 50 }, { longLegs: 50 }]) {
      h.ctrl.setOverlayMask({ ...overlay, paramsGeometry: { ...geometry, ...patch } });
      expect(h.ctrl.presenter.getStaged().overlay).toBe(accepted);
    }
  });

  it('preserves the complete half-strength recipe through repeated zoom, compare hold and release', async () => {
    const recipe = params({ bodyHeight: 50, longLegs: 50, retouchQsf: 50, retouchSxb: 50, contrast: 50 });
    const h = harness({ recipe }); await edited(h); h.calls.length = 0;
    let cursor = 0;
    const complete = async () => {
      for (let count = 0; cursor < h.calls.length && count < 20; count++) {
        const call = h.calls[cursor++]; expect(JSON.parse(call.req.paramsJson)).toEqual(recipe);
        call.result.resolve(frame(call.req, call.req.neutralCompare ? 1 : 80)); await flush(); draw(h.ctrl);
      }
    };
    for (const zoom of [2.26, 5.35, 16, 1]) {
      beginInteraction('pointer_up', 'zoom', 'zoom'); h.ctrl.updateCamera({ zoom });
      vi.advanceTimersByTime(75); await flush(); await complete();
      const current = h.ctrl.presenter.getPresented().afterViewport;
      h.ctrl.switchCompare('before'); await flush(); await complete();
      expect(h.ctrl.presenter.getPresented().view?.compareMode).toBe('before');
      h.ctrl.switchCompare('none'); draw(h.ctrl);
      expect(h.ctrl.presenter.getPresented().afterViewport).toBe(current);
      expect(h.ctrl.params).toEqual(recipe);
    }
    expect(h.computeWarpGrid).not.toHaveBeenCalled();
  });
});
