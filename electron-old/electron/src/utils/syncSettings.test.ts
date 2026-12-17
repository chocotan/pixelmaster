import { describe, expect, it } from 'vitest';
import type { AdjustParams, PhotoRecord } from '../types/editor';
import { defaultCurves } from '../schema/controls';
import {
  applySyncSettings,
  DEFAULT_SYNC_GROUPS,
  resolveSyncTargetIndices,
} from './syncSettings';

function makePhoto(path: string, overrides: Partial<AdjustParams> = {}): PhotoRecord {
  const params = {
    crop: {
      rect: { x: 0, y: 0, width: 1, height: 1 },
      aspect: { kind: 'original' },
      quarterTurns: 0,
      straighten: 0,
      flipH: false,
      flipV: false,
    },
    exposure: 0,
    contrast: 0,
    retouchFlw: 0,
    faceSlim: 0,
    ltExposure: 0,
    ...overrides,
  } as AdjustParams;
  return {
    path,
    params,
    curves: defaultCurves(),
    localCurves: {},
    dcpProfilePath: null,
    manualLiquify: null,
    manualRepair: null,
  };
}

describe('syncSettings', () => {
  it('resolves all, following, and selected scopes excluding active photo', () => {
    const sel = new Set([0, 2, 4]);
    expect(resolveSyncTargetIndices(5, 1, 'all', sel)).toEqual([0, 2, 3, 4]);
    expect(resolveSyncTargetIndices(5, 1, 'following', sel)).toEqual([2, 3, 4]);
    expect(resolveSyncTargetIndices(5, 1, 'selected', sel)).toEqual([0, 2, 4]);
    expect(resolveSyncTargetIndices(5, 2, 'selected', sel)).toEqual([0, 4]);
  });

  it('copies selected categories without clobbering excluded crop or manual edits', () => {
    const source = makePhoto('/a.jpg', {
      exposure: 0.75,
      retouchFlw: 65,
      faceSlim: 40,
      ltExposure: 0.3,
    });
    source.params.crop.straighten = 3.5;
    source.dcpProfilePath = '/profiles/film.dcp';
    source.manualLiquify = '{"version":1,"pinEdges":true,"dabs":[]}';
    source.manualRepair = '{"version":1,"strokes":[]}';

    const target = makePhoto('/b.jpg', {
      exposure: -0.2,
      retouchFlw: 10,
      faceSlim: 5,
      ltExposure: 0,
    });
    target.params.crop.straighten = -2.0;
    target.manualLiquify = '{"version":1,"pinEdges":false,"dabs":[{"mode":"push"}]}';

    const synced = applySyncSettings(source, target, DEFAULT_SYNC_GROUPS);
    expect(synced.params.exposure).toBe(0.75);
    expect(synced.params.retouchFlw).toBe(65);
    expect(synced.params.faceSlim).toBe(40);
    expect(synced.params.ltExposure).toBe(0.3);
    expect(synced.dcpProfilePath).toBe('/profiles/film.dcp');
    // Excluded by default: crop & manual edits stay untouched on target
    expect(synced.params.crop.straighten).toBe(-2.0);
    expect(synced.manualLiquify).toBe(target.manualLiquify);
    expect(synced.manualRepair).toBeNull();

    // When manual & crop are enabled, they sync too
    const syncedAll = applySyncSettings(source, target, {
      ...DEFAULT_SYNC_GROUPS,
      crop: true,
      manual: true,
    });
    expect(syncedAll.params.crop.straighten).toBe(3.5);
    expect(syncedAll.manualLiquify).toBe(source.manualLiquify);
    expect(syncedAll.manualRepair).toBe(source.manualRepair);
  });
});
