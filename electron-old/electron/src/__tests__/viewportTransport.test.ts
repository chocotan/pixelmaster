import { afterEach, describe, expect, it, vi } from 'vitest';
import type { RenderViewportFrame, RenderViewportRequest } from '../types/editor';
import { requestViewportRender } from '../viewport/viewportTransport';

afterEach(() => vi.unstubAllGlobals());

const req: RenderViewportRequest = {
  photoEpoch: 4, recipeRevision: 7, intentSeq: 7, geometryRevision: 3, viewportSeq: 9,
  paramsJson: '{}', curvesJson: null, localCurvesJson: null, neutralCompare: false,
  quality: 'exact', outputWidth: 1200, outputHeight: 800, fullWidth: 6000, fullHeight: 4000,
};

describe('viewport transport preserves actual pixel provenance', () => {
  it('does not relabel an old legacy preview as the current photo or recipe', async () => {
    vi.stubGlobal('window', { pixelmaster: { renderPreview: vi.fn(async () => ({
      photoEpoch: 1, recipeRevision: 2, geometryRevision: 1,
      width: 672, height: 448, rgba: new Uint8Array(672 * 448 * 4), gpuMs: 0,
    })) } });
    const frame = await requestViewportRender(req);
    expect(frame).toMatchObject({ photoEpoch: 1, recipeRevision: 2, geometryRevision: 1,
      pixelWidth: 672, pixelHeight: 448, width: 6000, height: 4000 });
  });

  it('retains a small ROI pixel size and source rectangle independently of full image dimensions', async () => {
    vi.stubGlobal('window', { pixelmaster: { renderRegion: vi.fn(async () => ({
      photoEpoch: 4, recipeRevision: 7, geometryRevision: 3,
      originX: 2400, originY: 1600, width: 672, height: 448, pixelWidth: 672, pixelHeight: 448,
      fullWidth: 6000, fullHeight: 4000, rgba: new Uint8Array(672 * 448 * 4), gpuMs: 0,
    })) } });
    const frame = await requestViewportRender({ ...req,
      roi: { originX: 2400, originY: 1600, width: 672, height: 448 }, outputWidth: 672, outputHeight: 448,
    });
    expect(frame).toMatchObject({ originX: 2400, originY: 1600, width: 672, height: 448,
      pixelWidth: 672, pixelHeight: 448, fullWidth: 6000, fullHeight: 4000 });
  });

  it('preserves transfer quality, identity and actual dimensions instead of upgrading metadata to the requested quality', async () => {
    let message!: (event: MessageEvent) => void;
    const rgba = new Uint8Array(16);
    const meta: Omit<RenderViewportFrame, 'rgba'> = {
      photoEpoch: 1, recipeRevision: 2, intentSeq: 2, geometryRevision: 1, viewportSeq: 1,
      role: 'after', quality: 'proxy', pixelWidth: 2, pixelHeight: 2,
      originX: 0, originY: 0, width: 6000, height: 4000, fullWidth: 6000, fullHeight: 4000, gpuMs: 0,
    };
    vi.stubGlobal('window', { addEventListener: (_name: string, listener: typeof message) => { message = listener; },
      pixelmaster: { requestViewportTransfer: (requestId: number) => {
        message({ source: window, data: { __pmViewportFrame: true, requestId, ok: true, meta, buffer: rgba.buffer } } as unknown as MessageEvent);
        return true;
      } },
    });
    const frame = await requestViewportRender(req);
    expect(frame).toMatchObject(meta);
    expect(frame.rgba).toEqual(rgba);
  });
});
