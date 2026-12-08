import { describe, expect, it } from 'vitest';
import type { AdjustParams } from '../types/editor';
import {
  clearRecord,
  createDefaultCustomMaskUiState,
  listActiveAiMaskRecords,
  readRecordValues,
  resolveActiveLocalRecord,
  serializeCustomMaskDocumentForCrop,
  EDITOR_ALL_PEOPLE_SEMANTICS,
  EDITOR_SINGLE_FACE_SEMANTICS,
  writeRecordValue,
} from '../state/customMasks';

function stubLocalParams(): AdjustParams {
  return {
    crop: {
      rect: { x: 0, y: 0, width: 1, height: 1 },
      aspect: { kind: 'free' },
      quarterTurns: 0,
      straighten: 0,
      flipH: false,
      flipV: false,
    },
    ltMask: 0,
    ltSemantic: 0,
    ltExposure: 0,
    ltContrast: 0,
    ltBrightness: 0,
    ltHighlights: 0,
    ltShadows: 0,
    ltWhites: 0,
    ltBlacks: 0,
    ltTexture: 0,
    ltClarity: 0,
    ltDehaze: 0,
    ltVibrance: 0,
    ltSaturation: 0,
    ltAdjustmentBank: [],
    ltCurveActive: [],
  } as unknown as AdjustParams;
}

describe('customMasks Reference alignment & engine mapping', () => {
  it('exposes Reference 13 all-people parts and 12 single-face parts', () => {
    expect(EDITOR_ALL_PEOPLE_SEMANTICS).toHaveLength(13);
    expect(EDITOR_SINGLE_FACE_SEMANTICS).toHaveLength(12);
    expect(EDITOR_ALL_PEOPLE_SEMANTICS[0]).toEqual({ semantic: 0, label: '所有人' });
    expect(EDITOR_SINGLE_FACE_SEMANTICS[0]).toEqual({ semantic: 0, label: '整个人' });
  });

  it('maps main/other/custom selections to expected Halide record indices', () => {
    const ui = createDefaultCustomMaskUiState();
    expect(resolveActiveLocalRecord({ ...ui, areaScope: 'main', personSlot: 0, semanticId: 12 })).toEqual({
      record: 12,
      ltMask: 1,
      ltSemantic: 12,
    });
    expect(resolveActiveLocalRecord({ ...ui, areaScope: 'main', personSlot: 1, semanticId: 0 })).toEqual({
      record: 34,
      ltMask: 3,
      ltSemantic: 0,
    });
    expect(resolveActiveLocalRecord({ ...ui, areaScope: 'main', personSlot: 4, semanticId: 8 })).toEqual({
      record: 93,
      ltMask: 6,
      ltSemantic: 8,
    });
    expect(resolveActiveLocalRecord({ ...ui, areaScope: 'other', otherTarget: 'bg' })).toEqual({
      record: 17,
      ltMask: 2,
      ltSemantic: 0,
    });

    const customActive = { ...ui, areaScope: 'custom' as const, selectedSlot: 2 };
    customActive.active[2] = true;
    expect(resolveActiveLocalRecord(customActive)).toEqual({
      record: 104,
      ltMask: 9,
      ltSemantic: 0,
    });
  });

  it('writes/reads/clears local record bank values and lists active AI records', () => {
    let params = stubLocalParams();
    params = writeRecordValue(params, 17, 'ltExposure', 1.25, 2, 0);
    params = writeRecordValue(params, 34, 'ltContrast', -20, 3, 0);
    expect(readRecordValues(params, 17).ltExposure).toBe(1.25);
    expect(readRecordValues(params, 34).ltContrast).toBe(-20);
    expect(params.ltMask).toBe(3);

    expect(listActiveAiMaskRecords(params, {})).toEqual([17, 34]);
    expect(listActiveAiMaskRecords(params, {}, [12, 17])).toEqual([12, 17, 34]);

    params = clearRecord(params, 17);
    expect(readRecordValues(params, 17).ltExposure).toBe(0);
    expect(listActiveAiMaskRecords(params, {})).toEqual([34]);
  });

  it('serializes custom mask color-range using Rust snake_case color_space', () => {
    const ui = createDefaultCustomMaskUiState();
    ui.document.slots[0].components.push({
      operation: 'add',
      geometry: {
        kind: 'color-range',
        colorSpace: 'linear-srgb',
        rgb: [0.4, 0.2, 0.1],
        tolerance: 0.25,
        feather: 0.5,
        density: 1.0,
      },
    });
    const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(ui.document, null);
    expect(cropJson).toBeNull();
    const parsed = JSON.parse(docJson);
    expect(parsed.version).toBe(1);
    expect(parsed.slots).toHaveLength(8);
    expect(parsed.slots[0].components[0].geometry).toEqual({
      kind: 'color-range',
      color_space: 'linear-srgb',
      rgb: [0.4, 0.2, 0.1],
      tolerance: 0.25,
      feather: 0.5,
      density: 1.0,
    });
  });
});
