import { describe, expect, it } from 'vitest';
import { AtomicPresenter, type VersionBarrier } from '../viewport/AtomicPresenter';

function makeRgba(width: number, height: number, value: number): Uint8Array {
  const out = new Uint8Array(width * height * 4);
  out.fill(value);
  return out;
}

describe('AtomicPresenter 4-slot independence, barriers, and two-stage promotion', () => {
  it.each(['after', 'neutral', 'uncropped', 'overlay'] as const)(
    'publishes a new staged snapshot when only the %s texture changes',
    (role) => {
      const presenter = new AtomicPresenter();
      const version = { photoEpoch: 0, intentSeq: 1, geometryRevision: 0, viewportSeq: 0 };
      const initial = presenter.getStaged();
      const candidate = {
        role, width: 1, height: 1, rgba: makeRgba(1, 1, 10),
        validRect: { x: 0, y: 0, width: 1, height: 1 },
        fullSize: { width: 1, height: 1 }, quality: 'exact' as const, version,
      };
      const first = presenter.stageTexture(candidate);
      expect(first.accept).toBe(true);
      const staged = presenter.getStaged();
      expect(staged).not.toBe(initial);
      expect(initial[role]).toBeNull();
      presenter.stageTexture({ ...candidate, rgba: makeRgba(1, 1, 20) });
      expect(presenter.getStaged()).not.toBe(staged);
      expect(staged[role]?.rgba[0]).toBe(10);
      expect(presenter.getStaged()[role]?.rgba[0]).toBe(20);
      expect(presenter.getPresented().afterViewport).toBeNull();
    },
  );

  it('publishes changed readiness without mutating the previous staged snapshot', () => {
    const presenter = new AtomicPresenter();
    const target = {
      version: { photoEpoch: 1, intentSeq: 1, geometryRevision: 0, viewportSeq: 1 },
      canvasSize: { width: 4, height: 4 },
      visibleRect: { x: 0, y: 0, width: 4, height: 4 },
      targetDensity: 1, needsNeutral: false, cropEditing: false,
    };
    presenter.setTarget(target);
    const candidate = presenter.stageTexture({
      role: 'after', width: 2, height: 2, rgba: makeRgba(2, 2, 80),
      validRect: target.visibleRect, fullSize: target.canvasSize,
      quality: 'exact', version: target.version,
    });
    expect(candidate.accept).toBe(true);
    if (!candidate.accept) return;
    const beforeUpload = presenter.getStaged();
    presenter.markUploadedToGl('after', candidate.slot.contentDigest);
    expect(beforeUpload.after?.uploadedToGl).toBe(false);
    const waiting = presenter.getStaged();
    expect(presenter.commitReady().promotedRoles).toEqual([]);
    const presented = presenter.getPresented();
    presenter.setTarget({ ...target, targetDensity: 0.5 });
    expect(presenter.getStaged()).not.toBe(waiting);
    expect(waiting.after?.targetDensityMet).toBe(false);
    expect(presenter.getStaged().after?.targetDensityMet).toBe(true);
    expect(presenter.getPresented()).toBe(presented);
    const ready = presenter.getStaged();
    expect(presenter.commitReady().promotedRoles).toEqual(['after']);
    expect(presenter.getStaged()).not.toBe(ready);
    expect(ready.after).not.toBeNull();
    expect(presenter.getStaged().after).toBeNull();
  });

  it('notifies when clearing a staged-only neutral texture', () => {
    const presenter = new AtomicPresenter();
    presenter.stageTexture({
      role: 'neutral', width: 1, height: 1, rgba: makeRgba(1, 1, 50),
      validRect: { x: 0, y: 0, width: 1, height: 1 }, fullSize: { width: 1, height: 1 },
      quality: 'exact', version: presenter.getTarget().version,
    });
    const staged = presenter.getStaged();
    let notified = 0;
    presenter.subscribe(() => { notified += 1; });
    presenter.clearNeutralBefore();
    expect(notified).toBe(1);
    expect(presenter.getStaged()).not.toBe(staged);
    expect(staged.neutral).not.toBeNull();
    expect(presenter.getStaged().neutral).toBeNull();
    presenter.clearNeutralBefore();
    expect(notified).toBe(1);
  });

  it('promotes staged after/neutral/uncropped/overlay atomically once uploaded & coverage/density met', () => {
    const presenter = new AtomicPresenter();
    const ver: VersionBarrier = { photoEpoch: 1, intentSeq: 3, geometryRevision: 2, viewportSeq: 4 };
    presenter.setTarget({
      version: ver,
      canvasSize: { width: 4000, height: 3000 },
      visibleRect: { x: 1000, y: 500, width: 1200, height: 900 },
      targetDensity: 0.2,
      needsNeutral: true,
      cropEditing: false,
    });

    const a = presenter.stageTexture({
      role: 'after',
      width: 1200,
      height: 900,
      rgba: makeRgba(1200, 900, 200),
      validRect: { x: 1000, y: 500, width: 1200, height: 900 },
      fullSize: { width: 4000, height: 3000 },
      quality: 'exact',
      version: ver,
    });
    const n = presenter.stageTexture({
      role: 'neutral',
      width: 1200,
      height: 900,
      rgba: makeRgba(1200, 900, 50),
      validRect: { x: 1000, y: 500, width: 1200, height: 900 },
      fullSize: { width: 4000, height: 3000 },
      quality: 'exact',
      version: ver,
    });
    const u = presenter.stageTexture({
      role: 'uncropped',
      width: 800,
      height: 600,
      rgba: makeRgba(800, 600, 77),
      validRect: { x: 0, y: 0, width: 4000, height: 3000 },
      fullSize: { width: 4000, height: 3000 },
      quality: 'exact',
      version: ver,
    });
    const o = presenter.stageTexture({
      role: 'overlay',
      width: 400,
      height: 300,
      rgba: makeRgba(400, 300, 99),
      validRect: { x: 0, y: 0, width: 4000, height: 3000 },
      fullSize: { width: 4000, height: 3000 },
      quality: 'exact',
      version: ver,
    });

    expect(a.accept && n.accept && u.accept && o.accept).toBe(true);
    // Before GL upload finishes, presented snapshot remains completely empty
    expect(presenter.commitReady().promotedRoles).toEqual([]);

    if (a.accept) presenter.markUploadedToGl('after', a.slot.contentDigest);
    if (n.accept) presenter.markUploadedToGl('neutral', n.slot.contentDigest);
    if (u.accept) presenter.markUploadedToGl('uncropped', u.slot.contentDigest);
    if (o.accept) presenter.markUploadedToGl('overlay', o.slot.contentDigest);

    const committed = presenter.commitReady();
    expect(committed.promotedRoles).toEqual(['after', 'neutral', 'uncropped', 'overlay']);
    expect(committed.snapshot.afterViewport?.rgba[0]).toBe(200);
    expect(committed.snapshot.neutralBefore?.rgba[0]).toBe(50);
    expect(committed.snapshot.uncroppedOverview?.rgba[0]).toBe(77);
    expect(committed.snapshot.overlayMask?.rgba[0]).toBe(99);
  });

  it('rejects out-of-order late low-res / lower-density packets arriving after a sharp zoomed packet', () => {
    const presenter = new AtomicPresenter();
    const ver: VersionBarrier = { photoEpoch: 1, intentSeq: 10, geometryRevision: 1, viewportSeq: 5 };
    presenter.setTarget({
      version: ver,
      canvasSize: { width: 4000, height: 3000 },
      visibleRect: { x: 1000, y: 1000, width: 800, height: 600 },
      targetDensity: 1,
      needsNeutral: false,
      cropEditing: false,
    });

    const sharp = presenter.stageTexture({
      role: 'after',
      width: 1000,
      height: 750,
      rgba: makeRgba(1000, 750, 210),
      validRect: { x: 900, y: 925, width: 1000, height: 750 },
      fullSize: { width: 4000, height: 3000 },
      quality: 'exact',
      version: ver,
    });
    expect(sharp.accept).toBe(true);
    if (sharp.accept) presenter.markUploadedToGl('after', sharp.slot.contentDigest);
    presenter.commitReady();

    // Late proxy / low-density same-seq packet must be rejected
    const lateProxy = presenter.stageTexture({
      role: 'after',
      width: 500,
      height: 375,
      rgba: makeRgba(500, 375, 11),
      validRect: { x: 0, y: 0, width: 4000, height: 3000 },
      fullSize: { width: 4000, height: 3000 },
      quality: 'proxy',
      version: ver,
    });
    expect(lateProxy).toEqual({ accept: false, reason: 'quality_downgrade' });

    const lateLowDensity = presenter.stageTexture({
      role: 'after',
      width: 1000,
      height: 750,
      rgba: makeRgba(1000, 750, 22),
      validRect: { x: 0, y: 0, width: 4000, height: 3000 },
      fullSize: { width: 4000, height: 3000 },
      quality: 'exact',
      version: ver,
    });
    expect(lateLowDensity).toEqual({ accept: false, reason: 'density_downgrade' });
    expect(presenter.getPresented().afterViewport?.rgba[0]).toBe(210);
  });

  it('retains the current scene on geometry changes, while rejecting mismatched new neutral packets', () => {
    const presenter = new AtomicPresenter();
    const v1: VersionBarrier = { photoEpoch: 3, intentSeq: 1, geometryRevision: 1, viewportSeq: 1 };
    presenter.setTarget({
      version: v1,
      canvasSize: { width: 1000, height: 1000 },
      visibleRect: { x: 0, y: 0, width: 1000, height: 1000 },
      targetDensity: 1,
      needsNeutral: true,
      cropEditing: false,
    });
    const a1 = presenter.stageTexture({
      role: 'after',
      width: 1000,
      height: 1000,
      rgba: makeRgba(1000, 1000, 200),
      validRect: { x: 0, y: 0, width: 1000, height: 1000 },
      fullSize: { width: 1000, height: 1000 },
      quality: 'exact',
      version: v1,
    });
    const n1 = presenter.stageTexture({
      role: 'neutral',
      width: 1000,
      height: 1000,
      rgba: makeRgba(1000, 1000, 40),
      validRect: { x: 0, y: 0, width: 1000, height: 1000 },
      fullSize: { width: 1000, height: 1000 },
      quality: 'exact',
      version: v1,
    });
    if (a1.accept) presenter.markUploadedToGl('after', a1.slot.contentDigest);
    if (n1.accept) presenter.markUploadedToGl('neutral', n1.slot.contentDigest);
    presenter.commitReady();
    expect(presenter.getPresented().neutralBefore?.rgba[0]).toBe(40);

    // A wanted crop cannot clear the currently displayed original before its replacement is ready.
    presenter.setTarget({
      version: { photoEpoch: 3, intentSeq: 2, geometryRevision: 2, viewportSeq: 1 },
      canvasSize: { width: 800, height: 800 },
      visibleRect: { x: 0, y: 0, width: 800, height: 800 },
      targetDensity: 1,
      needsNeutral: true,
      cropEditing: false,
    });
    expect(presenter.getPresented().neutralBefore?.rgba[0]).toBe(40);
    expect(
      presenter.stageTexture({
        role: 'neutral',
        width: 1000,
        height: 1000,
        rgba: makeRgba(1000, 1000, 40),
        validRect: { x: 0, y: 0, width: 1000, height: 1000 },
        fullSize: { width: 1000, height: 1000 },
        quality: 'exact',
        version: v1,
      }),
    ).toEqual({ accept: false, reason: 'geometry_mismatch' });
  });

  it('rejects proxy bootstrap and still accepts a correctly sized exact frame', () => {
    const presenter = new AtomicPresenter();
    const v1: VersionBarrier = { photoEpoch: 1, intentSeq: 0, geometryRevision: 1, viewportSeq: 1 };
    presenter.setTarget({
      version: v1,
      canvasSize: { width: 1024, height: 768 },
      visibleRect: { x: 0, y: 0, width: 1024, height: 768 },
      targetDensity: 0.5,
      needsNeutral: false,
      cropEditing: false,
    });
    const proxy = presenter.stageTexture({
      role: 'after',
      width: 1024,
      height: 768,
      rgba: makeRgba(1024, 768, 30),
      validRect: { x: 0, y: 0, width: 1024, height: 768 },
      fullSize: { width: 1024, height: 768 },
      quality: 'proxy',
      version: v1,
    });
    expect(proxy).toEqual({ accept: false, reason: 'proxy_not_displayable' });
    expect(presenter.commitReady().promotedRoles).toEqual([]);
    expect(presenter.getPresented().afterViewport).toBeNull();

    // Exact render arrives at 2560x1920 covering full 4000x3000 canvas (same intentSeq=0)
    presenter.setTarget({
      version: v1,
      canvasSize: { width: 4000, height: 3000 },
      visibleRect: { x: 0, y: 0, width: 4000, height: 3000 },
      targetDensity: 0.6,
      needsNeutral: false,
      cropEditing: false,
    });
    const exact = presenter.stageTexture({
      role: 'after',
      width: 2560,
      height: 1920,
      rgba: makeRgba(2560, 1920, 240),
      validRect: { x: 0, y: 0, width: 4000, height: 3000 },
      fullSize: { width: 4000, height: 3000 },
      quality: 'exact',
      version: v1,
    });
    expect(exact.accept).toBe(true);
  });

  it.each(['after', 'neutral', 'uncropped'] as const)('does not promote a 5%% undersized %s frame, even in crop editing', (role) => {
    const presenter = new AtomicPresenter();
    const version = { photoEpoch: 1, intentSeq: 1, geometryRevision: 1, viewportSeq: 1 };
    const target = {
      version, canvasSize: { width: 100, height: 100 },
      visibleRect: { x: 0, y: 0, width: 100, height: 100 },
      targetDensity: 1, needsNeutral: true, cropEditing: true,
    };
    presenter.setTarget(target);
    const frame = presenter.stageTexture({
      role, width: 95, height: 100, rgba: makeRgba(95, 100, 10),
      validRect: target.visibleRect, fullSize: target.canvasSize, version, quality: 'exact',
    });
    expect(frame.accept).toBe(true);
    if (frame.accept) presenter.markUploadedToGl(role, frame.slot.contentDigest);
    expect(presenter.commitReady().promotedRoles).toEqual([]);
  });

  it.each(['after', 'neutral', 'uncropped'] as const)('retains the sharp staged %s packet when a smaller same-recipe packet arrives before the GL draw', (role) => {
    const presenter = new AtomicPresenter();
    const version = { photoEpoch: 1, intentSeq: 1, geometryRevision: 1, viewportSeq: 1 };
    const target = {
      version, canvasSize: { width: 100, height: 100 },
      visibleRect: { x: 0, y: 0, width: 100, height: 100 },
      targetDensity: 1, needsNeutral: true, cropEditing: role === 'uncropped',
    };
    presenter.setTarget(target);
    const candidate = {
      role, width: 100, height: 100, rgba: makeRgba(100, 100, 210),
      validRect: target.visibleRect, fullSize: target.canvasSize, version, quality: 'exact' as const,
    };
    const sharp = presenter.stageTexture(candidate);
    expect(sharp.accept).toBe(true);
    const staged = presenter.getStaged()[role];
    expect(presenter.stageTexture({ ...candidate, width: 95, rgba: makeRgba(95, 100, 10) }))
      .toEqual({ accept: false, reason: 'density_downgrade' });
    expect(presenter.getStaged()[role]).toBe(staged);
    presenter.markUploadedToGl(role, staged!.contentDigest);
    expect(presenter.commitReady().promotedRoles).toEqual([role]);
  });

  it('rechecks target identity before promoting a texture uploaded before a newer edit/camera target', () => {
    const presenter = new AtomicPresenter();
    const version = { photoEpoch: 1, intentSeq: 1, geometryRevision: 1, viewportSeq: 1 };
    const target = { version, canvasSize: { width: 10, height: 10 },
      visibleRect: { x: 0, y: 0, width: 10, height: 10 }, targetDensity: 1,
      needsNeutral: false, cropEditing: false };
    presenter.setTarget(target);
    const candidate = { role: 'after' as const, width: 10, height: 10, rgba: makeRgba(10, 10, 10),
      validRect: target.visibleRect, fullSize: target.canvasSize, quality: 'exact' as const, version };
    const old = presenter.stageTexture(candidate);
    if (old.accept) presenter.markUploadedToGl('after', old.slot.contentDigest);
    const next = { ...version, intentSeq: 2, viewportSeq: 2 };
    presenter.setTarget({ ...target, version: next });
    expect(presenter.commitReady().promotedRoles).toEqual([]);
    expect(presenter.getPresented().afterViewport).toBeNull();
    const fresh = presenter.stageTexture({ ...candidate, version: next });
    expect(fresh.accept).toBe(true);
    if (fresh.accept) presenter.markUploadedToGl('after', fresh.slot.contentDigest);
    expect(presenter.commitReady().promotedRoles).toEqual(['after']);
  });

  it('keeps immutable native pixels while a new native result is pending or failed', () => {
    const presenter = new AtomicPresenter();
    const version = { photoEpoch: 1, intentSeq: 1, geometryRevision: 1, viewportSeq: 1 };
    const target = { version, canvasSize: { width: 4, height: 4 },
      visibleRect: { x: 0, y: 0, width: 4, height: 4 }, targetDensity: 1,
      needsNeutral: false, cropEditing: false };
    presenter.setTarget(target);
    const rgba = makeRgba(4, 4, 44);
    const candidate = { role: 'after' as const, width: 4, height: 4, rgba,
      fullSize: target.canvasSize, validRect: target.visibleRect, quality: 'exact' as const, version };
    const base = presenter.stageTexture(candidate);
    if (base.accept) presenter.markUploadedToGl('after', base.slot.contentDigest);
    presenter.commitReady();
    const scene = presenter.getPresented();
    const next = { ...version, intentSeq: 2, geometryRevision: 2 };
    presenter.setTarget({ ...target, version: next });
    expect(presenter.getProcessing()).toBe(true);
    presenter.failTarget(version);
    expect(presenter.getProcessing()).toBe(true);
    presenter.failTarget(next);
    expect(presenter.getProcessing()).toBe(false);
    expect(presenter.getPresented()).toBe(scene);
    expect(presenter.getTarget().version).toEqual(next);
    const retry = { ...next, intentSeq: 3 };
    presenter.setTarget({ ...target, version: retry });
    expect(presenter.getProcessing()).toBe(true);
    const replacement = presenter.stageTexture({ ...candidate, version: retry, rgba: makeRgba(4, 4, 88) });
    if (replacement.accept) presenter.markUploadedToGl('after', replacement.slot.contentDigest);
    presenter.commitReady();
    expect(presenter.getProcessing()).toBe(false);
    expect(presenter.getPresented().afterViewport?.rgba[0]).toBe(88);
    expect(rgba.every((pixel) => pixel === 44)).toBe(true);
  });

  it('does not promote an old cropped texture into the full-source Crop target', () => {
    const presenter = new AtomicPresenter();
    const crop = { rect: { x: 0.1, y: 0.2, width: 0.5, height: 0.5 },
      aspect: { kind: 'free' as const }, quarterTurns: 0, straighten: 3, flipH: false, flipV: false };
    const version = { photoEpoch: 1, intentSeq: 1, geometryRevision: 1, viewportSeq: 1 };
    const target = { version, crop, canvasSize: { width: 10, height: 10 },
      visibleRect: { x: 0, y: 0, width: 10, height: 10 }, targetDensity: 1,
      needsNeutral: false, cropEditing: true };
    presenter.setTarget(target);
    const candidate = { role: 'uncropped' as const, width: 10, height: 10,
      rgba: makeRgba(10, 10, 10), crop, validRect: target.visibleRect, fullSize: target.canvasSize,
      version, quality: 'exact' as const };
    const wrong = presenter.stageTexture(candidate);
    expect(wrong.accept).toBe(true);
    if (wrong.accept) presenter.markUploadedToGl('uncropped', wrong.slot.contentDigest);
    expect(presenter.commitReady().promotedRoles).toEqual([]);
    const correct = presenter.stageTexture({ ...candidate,
      crop: { ...crop, rect: { x: 0, y: 0, width: 1, height: 1 } },
    });
    expect(correct.accept).toBe(true);
    if (correct.accept) presenter.markUploadedToGl('uncropped', correct.slot.contentDigest);
    expect(presenter.commitReady().promotedRoles).toEqual(['uncropped']);
  });

  it('retains the complete current scene across wanted Crop extent changes until a legal new scene commits', () => {
    const presenter = new AtomicPresenter();
    const v1: VersionBarrier = { photoEpoch: 4, intentSeq: 1, geometryRevision: 1, viewportSeq: 1 };
    presenter.setTarget({
      version: v1,
      canvasSize: { width: 1000, height: 1500 },
      visibleRect: { x: 0, y: 0, width: 1000, height: 1500 },
      targetDensity: 1,
      needsNeutral: true,
      cropEditing: false,
    });
    const n1 = presenter.stageTexture({
      role: 'neutral',
      width: 1000,
      height: 1500,
      rgba: makeRgba(1000, 1500, 55),
      validRect: { x: 0, y: 0, width: 1000, height: 1500 },
      fullSize: { width: 1000, height: 1500 },
      quality: 'exact',
      version: v1,
    });
    if (n1.accept) presenter.markUploadedToGl('neutral', n1.slot.contentDigest);
    presenter.commitReady();
    expect(presenter.getPresented().neutralBefore?.rgba[0]).toBe(55);

    // Same extent when entering Crop tab -> neutralBefore stays cached
    presenter.setTarget({
      version: { ...v1, viewportSeq: 2 },
      canvasSize: { width: 1000, height: 1500 },
      visibleRect: { x: 0, y: 0, width: 1000, height: 1500 },
      targetDensity: 1,
      needsNeutral: true,
      cropEditing: true,
    });
    expect(presenter.getPresented().neutralBefore?.rgba[0]).toBe(55);

    // The divergent wanted extent still cannot destroy the current original.
    presenter.setTarget({
      version: { ...v1, viewportSeq: 3 },
      canvasSize: { width: 1000, height: 1000 },
      visibleRect: { x: 0, y: 0, width: 1000, height: 1000 },
      targetDensity: 1,
      needsNeutral: true,
      cropEditing: false,
    });
    expect(presenter.getPresented().neutralBefore?.rgba[0]).toBe(55);
  });
});
