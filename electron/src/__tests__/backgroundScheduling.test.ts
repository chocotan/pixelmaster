import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  BackgroundCoordinator,
  type BackgroundWorkerPort,
  type SyncPlanResult,
} from '../../electron-src/backgroundCoordinator';
import { PostFirstPaintScheduler } from '../state/postFirstPaintScheduler';

function createDeferred<T>() {
  let resolve!: (val: T) => void;
  let reject!: (err: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

describe('PostFirstPaintScheduler', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it('schedules RAW window + thumbs at 500ms and speculative ORT warmup at 2000ms idle', () => {
    vi.useFakeTimers();
    const onWindow = vi.fn();
    const onWarmup = vi.fn();
    const sched = new PostFirstPaintScheduler({
      onWindowAndThumbsReady: onWindow,
      onStartupPrewarmIdle: onWarmup,
    });

    sched.onPhotoChanged(1);
    sched.onFirstPaintSettled(1, '/p/a.arw');

    vi.advanceTimersByTime(499);
    expect(onWindow).not.toHaveBeenCalled();
    expect(onWarmup).not.toHaveBeenCalled();

    vi.advanceTimersByTime(1);
    expect(onWindow).toHaveBeenCalledExactlyOnceWith('/p/a.arw');
    expect(onWarmup).not.toHaveBeenCalled();

    vi.advanceTimersByTime(1499);
    expect(onWarmup).not.toHaveBeenCalled();

    vi.advanceTimersByTime(1);
    expect(onWarmup).toHaveBeenCalledExactlyOnceWith('/p/a.arw');

    // Interactive drag before timer cancels pending speculative warmup
    sched.onPhotoChanged(2);
    sched.onFirstPaintSettled(2, '/p/b.arw');
    sched.setInteractivePaused(true);
    vi.advanceTimersByTime(3000);
    expect(onWindow).toHaveBeenCalledTimes(1);
    expect(onWarmup).toHaveBeenCalledTimes(1);
    sched.dispose();
  });
});

describe('BackgroundCoordinator', () => {
  it.each([
    [false, false, false],
    [true, false, true],
    [false, true, true],
  ])('passes manual=%s custom=%s eligibility to the worker', async (manual, custom, expected) => {
    const prebakeTargetPhoto = vi.fn(async () => true);
    const coord = new BackgroundCoordinator({
      planSyncPrebake: async () => ({ kind: 'fastPalette', needsAnalysis: false, activeStageCount: 0, heavyGpuConcurrency: 0 }),
      prebakeTargetPhoto,
      prepareSinglePhoto: async () => true,
      loadProjectPrepState: async () => null,
    });
    await coord.enqueueSyncPrebake({
      projectEpoch: 1, sourceParamsJson: '{}', sourceCurvesJson: null,
      sourceLocalCurvesJson: null, sourceDcpProfilePath: null,
      hasManualTools: manual, hasCustomMasks: custom,
      targets: [{ photoPath: '/synthetic.fixture', targetEpoch: 1, paramsJson: '{}', curvesJson: null,
        localCurvesJson: null, dcpProfilePath: null }],
    });
    expect(prebakeTargetPhoto).toHaveBeenCalledWith('/synthetic.fixture', '{}', null, null, null, null, 1, expected);
  });

  it('routes pure palette vs full portrait sync, invalidates epochs, and resumes project prep', async () => {
    const prebaked: string[] = [];
    const prepared: string[] = [];
    const prepStates = new Map<string, { targetEpoch: number; stateJson: string }>();
    prepStates.set('/p/skip.arw', {
      targetEpoch: 1,
      stateJson: JSON.stringify({ rawReady: true, thumbReady: true, analysisReady: true }),
    });

    let planKind: SyncPlanResult['kind'] = 'fastPalette';
    const firstGate = createDeferred<boolean>();
    let releaseFirst = false;

    const port: BackgroundWorkerPort = {
      planSyncPrebake: vi.fn(async () => ({
        kind: planKind,
        needsAnalysis: planKind === 'fullPortrait',
        activeStageCount: planKind === 'fullPortrait' ? 3 : 0,
        heavyGpuConcurrency: planKind === 'fullPortrait' ? 1 : 0,
      })),
      prebakeTargetPhoto: vi.fn(async (path, _p, _c, _l, _d, _m, targetEpoch) => {
        if (!releaseFirst && path === '/p/t1.arw') {
          await firstGate.promise;
        }
        prebaked.push(`${path}@${targetEpoch}`);
        return true;
      }),
      prepareSinglePhoto: vi.fn(async (path) => {
        prepared.push(path);
        return true;
      }),
      loadProjectPrepState: vi.fn(async (_projEpoch, path) => prepStates.get(path) ?? null),
    };

    const coord = new BackgroundCoordinator(port);

    // Enqueue fullPortrait prebake and invalidate t1/t2 before t1 commits -> stale t1 skipped after finish!
    planKind = 'fullPortrait';
    await coord.enqueueSyncPrebake({
      projectEpoch: 1,
      sourceParamsJson: '{}',
      sourceCurvesJson: null,
      sourceLocalCurvesJson: null,
      sourceDcpProfilePath: null,
      hasCustomMasks: false,
      hasManualTools: false,
      targets: [
        {
          photoPath: '/p/t1.arw',
          targetEpoch: 1,
          paramsJson: '{}',
          curvesJson: null,
          localCurvesJson: null,
          dcpProfilePath: null,
        },
        {
          photoPath: '/p/t2.arw',
          targetEpoch: 1,
          paramsJson: '{}',
          curvesJson: null,
          localCurvesJson: null,
          dcpProfilePath: null,
        },
      ],
    });

    coord.invalidateTargets(['/p/t2.arw']);
    releaseFirst = true;
    firstGate.resolve(true);
    await new Promise((r) => setTimeout(r, 60));

    expect(prebaked).toContain('/p/t1.arw@1');
    expect(prebaked).not.toContain('/p/t2.arw@1');

    // Resumable project prep skips `/p/skip.arw` and prepares `/p/new.arw`
    await coord.startPrepareProject({
      projectEpoch: 1,
      photoPaths: ['/p/skip.arw', '/p/new.arw'],
      includeAnalysis: true,
    });
    await new Promise((r) => setTimeout(r, 40));

    expect(prepared).toEqual(['/p/new.arw']);
    expect(coord.getPrepSnapshot().skipped).toBe(1);
    expect(coord.getPrepSnapshot().completed).toBe(2);
  });
});
