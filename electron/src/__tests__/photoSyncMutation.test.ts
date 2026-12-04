import { describe, expect, it } from 'vitest';
import { updateActivePhotoWithSync } from '../state/photoSyncMutation';
import { defaultCurves } from '../schema/controls';
import { DEFAULT_SYNC_GROUPS } from '../utils/syncSettings';
import type { AdjustParams, PhotoRecord } from '../types/editor';

function makePhoto(path: string, exposure = 0): PhotoRecord {
  return {
    path,
    params: { exposure } as AdjustParams,
    curves: defaultCurves(),
    manualLiquify: null,
    manualRepair: null,
  };
}

describe('updateActivePhotoWithSync', () => {
  it('updates only the active photo when autoSync is disabled', () => {
    const photos = [makePhoto('/a.arw'), makePhoto('/b.arw')];
    const next = updateActivePhotoWithSync(
      photos,
      0,
      { manualLiquify: '{"version":1}' },
      {
        autoSync: false,
        syncScope: 'all',
        syncGroups: DEFAULT_SYNC_GROUPS,
        selectedIndices: new Set([0, 1]),
      },
      {
        requiredGroup: 'manual',
        applyToTarget: (_src, dst) => ({ ...dst, manualLiquify: '{"version":1}' }),
      },
    );
    expect(next[0].manualLiquify).toBe('{"version":1}');
    expect(next[1].manualLiquify).toBeNull();
  });

  it('propagates manual patch to selected targets when autoSync & manual group are enabled', () => {
    const photos = [makePhoto('/a.arw'), makePhoto('/b.arw'), makePhoto('/c.arw')];
    const next = updateActivePhotoWithSync(
      photos,
      0,
      { manualRepair: '{"version":2}' },
      {
        autoSync: true,
        syncScope: 'selected',
        syncGroups: { ...DEFAULT_SYNC_GROUPS, manual: true },
        selectedIndices: new Set([0, 2]),
      },
      {
        requiredGroup: 'manual',
        applyToTarget: (src, dst) => ({ ...dst, manualRepair: src.manualRepair }),
      },
    );
    expect(next[0].manualRepair).toBe('{"version":2}');
    expect(next[1].manualRepair).toBeNull();
    expect(next[2].manualRepair).toBe('{"version":2}');
  });

  it('does not propagate when requiredGroup is disabled', () => {
    const photos = [makePhoto('/a.arw'), makePhoto('/b.arw')];
    const next = updateActivePhotoWithSync(
      photos,
      0,
      { manualRepair: '{"version":2}' },
      {
        autoSync: true,
        syncScope: 'all',
        syncGroups: { ...DEFAULT_SYNC_GROUPS, manual: false },
        selectedIndices: new Set([0, 1]),
      },
      {
        requiredGroup: 'manual',
        applyToTarget: (src, dst) => ({ ...dst, manualRepair: src.manualRepair }),
      },
    );
    expect(next[0].manualRepair).toBe('{"version":2}');
    expect(next[1].manualRepair).toBeNull();
  });
});
