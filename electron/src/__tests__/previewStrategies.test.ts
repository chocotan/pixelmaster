import { describe, expect, it, vi } from 'vitest';
import { selectPreviewStrategy, type PreviewRoutingContext } from '../state/previewStrategies';
import { EditorEventBus, type EditorDomainEvent } from '../state/eventBus';
import type { AdjustParams, BackendInfo, LoadedPhotoInfo } from '../types/editor';

function baseParams(overrides: Partial<AdjustParams> = {}): AdjustParams {
  return {
    exposure: 0,
    contrast: 0,
    highlights: 0,
    shadows: 0,
    whites: 0,
    blacks: 0,
    temperature: 0,
    tint: 0,
    vibrance: 0,
    saturation: 0,
    skinSmooth: 0,
    faceSlim: 0,
    retouchBlemish: 0,
    ...overrides,
  } as unknown as AdjustParams;
}

function makeCtx(overrides: Partial<PreviewRoutingContext> = {}): PreviewRoutingContext {
  const base = baseParams();
  return {
    settled: false,
    canUseLiveGpu: true,
    settledBase: base,
    nextParams: base,
    backend: { backend: 'cuda', deviceName: 'RTX 5090', workerPath: '', ptxTarget: '' } as BackendInfo,
    activeMeta: { isRaw: true } as LoadedPhotoInfo,
    hasRegionTiles: false,
    zoomed: false,
    canDragTiles: false,
    ...overrides,
  };
}

describe('selectPreviewStrategy', () => {
  it('returns noop_unchanged when interactive delta is empty', () => {
    const decision = selectPreviewStrategy(makeCtx());
    expect(decision.strategy).toBe('noop_unchanged');
    expect(decision.shortCircuit).toBe(true);
    expect(decision.needsSettle).toBe(false);
  });

  it('routes face warp drag to webgl_warp_grid with shortCircuit', () => {
    const base = baseParams({ faceSlim: 0 });
    const next = baseParams({ faceSlim: 45 });
    const decision = selectPreviewStrategy(makeCtx({ settledBase: base, nextParams: next }));
    expect(decision.strategy).toBe('webgl_warp_grid');
    expect(decision.shortCircuit).toBe(true);
    expect(decision.needsSettle).toBe(true);
  });

  it('routes warp on settled commit with AI retouch without shortCircuit', () => {
    const base = baseParams({ faceSlim: 0, retouchBlemish: 50 });
    const next = baseParams({ faceSlim: 45, retouchBlemish: 50 });
    const decision = selectPreviewStrategy(
      makeCtx({ settled: true, settledBase: base, nextParams: next }),
    );
    expect(decision.strategy).toBe('webgl_warp_grid');
    expect(decision.shortCircuit).toBe(false);
    expect(decision.needsSettle).toBe(false);
  });

  it('routes color drag on CUDA/RAW directly to Halide (never approximate shader)', () => {
    const base = baseParams({ exposure: 0 });
    const next = baseParams({ exposure: 1.2 });
    const decision = selectPreviewStrategy(makeCtx({ settledBase: base, nextParams: next }));
    expect(decision.strategy).toBe('halide_draft_preview');
    expect(decision.shortCircuit).toBe(false);
  });

  it('routes color drag on CPU non-RAW to webgl_color_delta', () => {
    const base = baseParams({ exposure: 0 });
    const next = baseParams({ exposure: 1.2 });
    const decision = selectPreviewStrategy(
      makeCtx({
        settledBase: base,
        nextParams: next,
        backend: { backend: 'cpu', deviceName: 'CPU', workerPath: '', ptxTarget: '' } as BackendInfo,
        activeMeta: { isRaw: false } as LoadedPhotoInfo,
      }),
    );
    expect(decision.strategy).toBe('webgl_color_delta');
    expect(decision.shortCircuit).toBe(true);
  });

  it('routes single beauty/retouch slider drag to webgl_retouch_blend when unzoomed', () => {
    const base = baseParams({ skinSmooth: 0 });
    const next = baseParams({ skinSmooth: 60 });
    const decision = selectPreviewStrategy(makeCtx({ settledBase: base, nextParams: next }));
    expect(decision.strategy).toBe('webgl_retouch_blend');
    expect(decision.shortCircuit).toBe(true);
  });

  it('routes zoomed drag with drag tiles enabled to halide_single_roi_zoom', () => {
    const base = baseParams({ exposure: 0 });
    const next = baseParams({ exposure: 0.8 });
    const decision = selectPreviewStrategy(
      makeCtx({
        settledBase: base,
        nextParams: next,
        zoomed: true,
        canDragTiles: true,
      }),
    );
    expect(decision.strategy).toBe('halide_single_roi_zoom');
    expect(decision.shortCircuit).toBe(false);
  });

  it('routes settled render to halide_settled_preview', () => {
    const base = baseParams({ exposure: 0 });
    const next = baseParams({ exposure: 0.8 });
    const decision = selectPreviewStrategy(
      makeCtx({ settled: true, settledBase: base, nextParams: next }),
    );
    expect(decision.strategy).toBe('halide_settled_preview');
    expect(decision.needsSettle).toBe(false);
  });
});

describe('EditorEventBus', () => {
  it('delivers events to subscribers, isolates thrown errors, and supports unsubscribe', () => {
    const bus = new EditorEventBus();
    const received: EditorDomainEvent[] = [];
    const bad = vi.fn(() => {
      throw new Error('subscriber failure');
    });
    const unsubBad = bus.subscribe(bad);
    const unsubGood = bus.subscribe((ev) => received.push(ev));

    bus.emit({ type: 'compare:changed', mode: 'split' });
    expect(bad).toHaveBeenCalledTimes(1);
    expect(received).toHaveLength(1);
    expect(received[0]).toEqual({ type: 'compare:changed', mode: 'split' });

    unsubBad();
    unsubGood();
    bus.emit({ type: 'compare:changed', mode: 'none' });
    expect(received).toHaveLength(1);
  });
});
