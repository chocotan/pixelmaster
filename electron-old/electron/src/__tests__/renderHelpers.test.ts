import { describe, expect, it, vi } from 'vitest';
import type { AdjustParams } from '../types/editor';
import { EditorEventBus } from '../state/eventBus';
import { hasAuxiliaryPhotoState } from '../state/renderHelpers';
import { stripAiColdPreviewParams, stripAiRetouchParams } from '../schema/retouchCapabilities';
import { createDefaultCustomMaskUiState } from '../state/customMasks';

function makeParams(): AdjustParams {
  return {
    exposure: 0.4,
    contrast: 12,
    retouchBlemish: 48,
    retouchTextured: 30,
    retouchHairColorUnify: 20,
    faceSlim: 25,
    bodySlim: 40,
    crop: {
      rect: { x: 0.1, y: 0.1, width: 0.8, height: 0.8 },
      aspect: { kind: 'free' },
      quarterTurns: 0,
      straighten: 0,
      flipH: false,
      flipV: false,
    },
  } as unknown as AdjustParams;
}

describe('render helpers & event bus', () => {
  it('strips AI retouch and cold geometry params cleanly while preserving exposure and crop', () => {
    const p = makeParams();
    const retouchStripped = stripAiRetouchParams(p);
    expect(retouchStripped.retouchBlemish).toBe(0);
    expect(retouchStripped.retouchTextured).toBe(0);
    expect(retouchStripped.retouchHairColorUnify).toBe(0);
    expect(retouchStripped.exposure).toBe(0.4);
    expect(retouchStripped.faceSlim).toBe(25);

    const coldStripped = stripAiColdPreviewParams(p);
    expect(coldStripped.retouchBlemish).toBe(0);
    expect(coldStripped.faceSlim).toBe(0);
    expect(coldStripped.bodySlim).toBe(0);
    expect(coldStripped.exposure).toBe(0.4);
    expect(coldStripped.crop.rect.width).toBe(0.8);
  });

  it('keeps empty custom-mask targets cacheable and rejects manual or unverified target state', () => {
    expect(hasAuxiliaryPhotoState({})).toBe(false);
    expect(hasAuxiliaryPhotoState({ customMasks: createDefaultCustomMaskUiState() })).toBe(false);
    expect(hasAuxiliaryPhotoState({ manualLiquify: JSON.stringify({ version: 2 }) })).toBe(true);
    expect(hasAuxiliaryPhotoState({ manualRepair: JSON.stringify({ strokes: [{}] }) })).toBe(true);
    expect(hasAuxiliaryPhotoState({ customMasks: { active: [true], document: { slots: [] } } })).toBe(true);
    expect(hasAuxiliaryPhotoState({ customMasks: { active: [], document: { slots: [{ components: [{}] }] } } })).toBe(true);
    expect(hasAuxiliaryPhotoState({ customMasks: {} })).toBe(true);
    expect(hasAuxiliaryPhotoState({ customMasks: { active: [], document: { slots: [null] } } })).toBe(true);
  });

  it('publishes and unsubscribes typed events on EditorEventBus cleanly', () => {
    const bus = new EditorEventBus();
    const listener = vi.fn();
    const unsub = bus.subscribe(listener);
    bus.emit({ type: 'photo:selected', photoPath: '/tmp/a.arw', cacheHit: false });
    bus.emit({ type: 'compare:changed', mode: 'split' });
    expect(listener).toHaveBeenCalledTimes(2);
    unsub();
    bus.emit({ type: 'render:invalidated', epoch: 9 });
    expect(listener).toHaveBeenCalledTimes(2);
  });
});
