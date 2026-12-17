import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useLocalMasks, type UseLocalMasksOptions } from '../hooks/useLocalMasks';
import { editorStore } from '../store/editorStore';
import type { AdjustParams, LocalOverlayFrame, LocalOverlayRequest } from '../types/editor';

function params(): AdjustParams {
  return { crop: { rect: { x: 0, y: 0, width: 1, height: 1 }, aspect: { kind: 'original' },
    quarterTurns: 0, straighten: 0, flipH: false, flipV: false }, longLegs: 0,
    distortion: 0, keystoneV: 0, keystoneH: 0, exposure: 0 } as AdjustParams;
}
const pixels = { width: 1, height: 1, rgba: new Uint8Array([200, 0, 0, 120]) };
function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}
const getLocalOverlay = vi.fn();
let geometryRevision: number;
let options: UseLocalMasksOptions;
let handlers: ReturnType<typeof useLocalMasks>;
function renderHook() {
  renderToStaticMarkup(React.createElement(() => { handlers = useLocalMasks(options); return null; }));
}
function reply(request: LocalOverlayRequest): LocalOverlayFrame {
  return { ...pixels, paramsJson: request.paramsJson, photoEpoch: request.photoEpoch,
    recipeRevision: request.recipeRevision, geometryRevision: request.geometryRevision };
}
async function flush() { await Promise.resolve(); await Promise.resolve(); await Promise.resolve(); }

beforeEach(() => {
  editorStore.reset(); getLocalOverlay.mockReset(); geometryRevision = 3;
  const base = params();
  editorStore.setState({ params: base, photos: [{ path: 'source.jpg', params: base, curves: editorStore.getState().curves }], activeIndex: 0 });
  vi.stubGlobal('window', { pixelmaster: { getLocalOverlay } });
  options = { afterFrame: null, compareMode: 'none', compareModeRef: { current: 'none' },
    photoEpoch: { current: 4 }, getOverlayVersion: () => ({ photoEpoch: 4, recipeRevision: 7, geometryRevision }),
    localCurvesRef: { current: {} }, customMaskUiRef: { current: editorStore.getState().customMaskUi },
    hoverPreviewSeqRef: { current: 0 }, runAiRef: { current: null }, setCustomMaskUi: vi.fn(),
    commitState: vi.fn(), scheduleRender: vi.fn() };
  renderHook();
});
afterEach(() => { vi.unstubAllGlobals(); editorStore.reset(); });

describe('local mask projection request identity', () => {
  it.each(['longLegs', 'distortion', 'keystoneV', 'crop'] as const)(
    'rejects delayed overlays after %s changes even before the viewport revision catches up', async field => {
      const pending = deferred<LocalOverlayFrame>(); getLocalOverlay.mockReturnValueOnce(pending.promise);
      handlers.handlePreviewAiMaskOverlay({ kind: 'ai', personSlot: 1, semanticId: 12 });
      const request = getLocalOverlay.mock.calls[0][2] as LocalOverlayRequest;
      const before = editorStore.getState().params!;
      editorStore.setState({ params: field === 'crop'
        ? { ...before, crop: { ...before.crop, rect: { x: 0.2, y: 0, width: 0.8, height: 1 } } }
        : { ...before, [field]: 50 } });
      const valid = { ...pixels, rgba: new Uint8Array([0, 200, 0, 120]) };
      editorStore.setState({ overlayFrame: valid });
      pending.resolve(reply(request)); await flush();
      expect(editorStore.getState().overlayFrame).toBe(valid);
      expect(JSON.parse(request.paramsJson)).toEqual(before);
      expect(request).toMatchObject({ sourcePath: 'source.jpg', photoEpoch: 4, geometryRevision: 3 });
    },
  );

  it('keeps matching projection pixels and their true base geometry across color edits', async () => {
    const pending = deferred<LocalOverlayFrame>(); getLocalOverlay.mockReturnValueOnce(pending.promise);
    const base = editorStore.getState().params!;
    handlers.handlePreviewAiMaskOverlay({ kind: 'bg' });
    const request = getLocalOverlay.mock.calls[0][2] as LocalOverlayRequest;
    editorStore.setState({ params: { ...base, exposure: 2 } });
    pending.resolve(reply(request)); await flush();
    const frame = editorStore.getState().overlayFrame!;
    expect(frame).toMatchObject({ photoEpoch: 4, geometryRevision: 3, paramsGeometry: base });
    expect(frame.paramsGeometry).not.toBe(base);
    expect(frame.rgba).toBe(pixels.rgba);
    expect(getLocalOverlay).toHaveBeenCalledExactlyOnceWith(1, 11, request);
  });

  it('rejects a version that changed away and back to the same parameters', async () => {
    const pending = deferred<LocalOverlayFrame>(); getLocalOverlay.mockReturnValueOnce(pending.promise);
    handlers.handlePreviewAiMaskOverlay({ kind: 'bg' });
    const request = getLocalOverlay.mock.calls[0][2] as LocalOverlayRequest;
    geometryRevision += 2;
    pending.resolve(reply(request)); await flush();
    expect(editorStore.getState().overlayFrame).toBeNull();
  });

  it('does not let an older failed request clear a newer valid overlay', async () => {
    const old = deferred<LocalOverlayFrame>();
    getLocalOverlay.mockReturnValueOnce(old.promise).mockImplementationOnce((_mask, _semantic, request) => Promise.resolve(reply(request)));
    handlers.handlePreviewAiMaskOverlay({ kind: 'bg' });
    handlers.handlePreviewAiMaskOverlay({ kind: 'ai', personSlot: 2, semanticId: 0 });
    await flush(); const valid = editorStore.getState().overlayFrame;
    expect(valid).not.toBeNull();
    old.reject(new Error('cancelled')); await flush();
    expect(editorStore.getState().overlayFrame).toBe(valid);
  });

  it('rejects a previous photo response and a backend that does not confirm explicit params', async () => {
    const old = deferred<LocalOverlayFrame>(); getLocalOverlay.mockReturnValueOnce(old.promise);
    handlers.handlePreviewAiMaskOverlay({ kind: 'bg' });
    const request = getLocalOverlay.mock.calls[0][2] as LocalOverlayRequest;
    options.photoEpoch.current++;
    old.resolve(reply(request)); await flush();
    expect(editorStore.getState().overlayFrame).toBeNull();
    getLocalOverlay.mockResolvedValueOnce(pixels);
    handlers.handlePreviewAiMaskOverlay({ kind: 'bg' }); await flush();
    expect(editorStore.getState().overlayFrame).toBeNull();
  });
});
