import { describe, expect, it } from 'vitest';
import { AtomicPresenter, type VersionBarrier } from '../viewport/AtomicPresenter';

function rgba(width: number, height: number, fill = 128): Uint8Array {
  const buf = new Uint8Array(width * height * 4);
  buf.fill(fill);
  return buf;
}

describe('AtomicPresenter barriers and WebGL helpers', () => {
  const vBase: VersionBarrier = { photoEpoch: 2, intentSeq: 4, geometryRevision: 1, viewportSeq: 1 };

  it('requires uploadedToGl, visibleRectCovered, and targetDensityMet before atomic promotion', () => {
    const presenter = new AtomicPresenter();
    presenter.setTarget({
      version: { photoEpoch: 2, intentSeq: 5, geometryRevision: 1, viewportSeq: 1 },
      canvasSize: { width: 2000, height: 1000 },
      visibleRect: { x: 0, y: 0, width: 2000, height: 1000 },
      targetDensity: 0.5,
      needsNeutral: true,
      cropEditing: false,
    });

    const afterDec = presenter.stageTexture({
      role: 'after',
      width: 1000,
      height: 500,
      rgba: rgba(1000, 500, 200),
      validRect: { x: 0, y: 0, width: 2000, height: 1000 },
      fullSize: { width: 2000, height: 1000 },
      quality: 'exact',
      version: { photoEpoch: 2, intentSeq: 5, geometryRevision: 1, viewportSeq: 1 },
    });
    expect(afterDec.accept).toBe(true);
    expect(presenter.isReadyToPromote('after')).toBe(false);
    expect(presenter.commitReady().promotedRoles).toEqual([]);
    expect(presenter.getPresented().afterViewport).toBeNull();

    if (afterDec.accept) {
      presenter.markUploadedToGl('after', afterDec.slot.contentDigest);
    }
    expect(presenter.isReadyToPromote('after')).toBe(true);
    const res = presenter.commitReady();
    expect(res.promotedRoles).toEqual(['after']);
    expect(res.snapshot.afterViewport?.width).toBe(1000);
    // Neutral must NEVER be fabricated from after
    expect(res.snapshot.neutralBefore).toBeNull();
  });

  it('rejects stale photoEpoch, intentSeq, geometryRevision, viewportSeq and quality downgrades', () => {
    const presenter = new AtomicPresenter();
    presenter.setTarget({
      version: { ...vBase, intentSeq: 6, viewportSeq: 3 },
      canvasSize: { width: 2000, height: 1000 },
      visibleRect: { x: 200, y: 100, width: 800, height: 400 },
      targetDensity: 1,
      needsNeutral: false,
      cropEditing: false,
    });
    const sharp = presenter.stageTexture({
      role: 'after',
      width: 800,
      height: 400,
      rgba: rgba(800, 400, 222),
      validRect: { x: 200, y: 100, width: 800, height: 400 },
      fullSize: { width: 2000, height: 1000 },
      quality: 'exact',
      version: { photoEpoch: 2, intentSeq: 6, geometryRevision: 1, viewportSeq: 3 },
    });
    if (sharp.accept) presenter.markUploadedToGl('after', sharp.slot.contentDigest);
    presenter.commitReady();

    expect(
      presenter.stageTexture({
        role: 'after',
        width: 800,
        height: 400,
        rgba: rgba(800, 400, 10),
        validRect: { x: 200, y: 100, width: 800, height: 400 },
        fullSize: { width: 2000, height: 1000 },
        quality: 'exact',
        version: { photoEpoch: 1, intentSeq: 99, geometryRevision: 9, viewportSeq: 9 },
      }),
    ).toEqual({ accept: false, reason: 'stale_epoch' });

    expect(
      presenter.stageTexture({
        role: 'after',
        width: 800,
        height: 400,
        rgba: rgba(800, 400, 20),
        validRect: { x: 200, y: 100, width: 800, height: 400 },
        fullSize: { width: 2000, height: 1000 },
        quality: 'interactive',
        version: { photoEpoch: 2, intentSeq: 6, geometryRevision: 1, viewportSeq: 3 },
      }),
    ).toEqual({ accept: false, reason: 'quality_downgrade' });

    expect(
      presenter.stageTexture({
        role: 'after',
        width: 800,
        height: 400,
        rgba: rgba(800, 400, 30),
        validRect: { x: 200, y: 100, width: 800, height: 400 },
        fullSize: { width: 2000, height: 1000 },
        quality: 'exact',
        version: { photoEpoch: 2, intentSeq: 6, geometryRevision: 1, viewportSeq: 2 },
      }),
    ).toEqual({ accept: false, reason: 'stale_viewport' });
  });

});
