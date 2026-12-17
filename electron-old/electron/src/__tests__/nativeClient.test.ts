import { describe, expect, it } from 'vitest';
import { parseLiquifyResult, parseRepairResult } from '../services/nativeClient';

describe('nativeClient DTO parsers', () => {
  it('normalizes liquify command payload including optional warning and exported state', () => {
    const parsed = parseLiquifyResult(
      JSON.stringify({
        active: 1,
        hasFreeze: true,
        canUndo: true,
        canRedo: false,
        revision: 7,
        state: '{"version":1,"dabs":[]}',
        warning: '未检测到人脸',
      }),
    );
    expect(parsed).toEqual({
      active: true,
      hasFreeze: true,
      canUndo: true,
      canRedo: false,
      revision: 7,
      state: '{"version":1,"dabs":[]}',
      warning: '未检测到人脸',
    });
  });

  it('normalizes repair command payload with safe defaults', () => {
    const parsed = parseRepairResult(
      JSON.stringify({ active: true, count: 3, canUndo: true, canRedo: false }),
    );
    expect(parsed).toEqual({
      active: true,
      count: 3,
      canUndo: true,
      canRedo: false,
      revision: 0,
      state: undefined,
    });
  });
});
