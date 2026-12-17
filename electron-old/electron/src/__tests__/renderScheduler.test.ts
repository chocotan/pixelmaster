import { afterEach, describe, expect, it, vi } from 'vitest';
import { setPointerActive } from '../state/interactionTrace';
import { createRenderScheduler } from '../state/renderScheduler';
import { renderIpcOverheadMs } from '../state/renderHelpers';
import { computeScreenMatchedEdge } from '../viewport/viewMath';

import type { RenderStageTimings } from '../types/editor';

function deferred() {
  let resolve!: () => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<void>((yes, no) => {
    resolve = yes;
    reject = no;
  });
  return { promise, resolve, reject };
}

async function flush() {
  // Drain request continuations and the scheduler's next dispatch.
  await Promise.resolve();
  await Promise.resolve();
  await Promise.resolve();
}

afterEach(() => { setPointerActive(false); vi.useRealTimers(); });

describe('render scheduler', () => {
  it('does not count ORT or native lock waits as IPC overhead', () => {
    const frame={gpuMs:20,timings:{totalNativeMs:720,lockWaitMs:30} as RenderStageTimings};
    expect(renderIpcOverheadMs(frame,760)).toBe(10);
    expect(renderIpcOverheadMs({...frame,timings:{...frame.timings,schedulerWaitMs:8}},760)).toBe(2);
    expect(renderIpcOverheadMs({gpuMs:20},25)).toBe(5);
    expect(renderIpcOverheadMs(frame,749)).toBe(0);
  });
  it('runs only one native request and retains only the newest pending region', async () => {
    const queue = createRenderScheduler(() => 0, vi.fn());
    const first = deferred();
    const latest = deferred();
    const calls: string[] = [];
    let active = 0;
    let maxActive = 0;
    const request = (name: string, promise: Promise<void>) => ({
      kind: 'region' as const,
      epoch: 0,
      run: async () => {
        calls.push(name);
        maxActive = Math.max(maxActive, ++active);
        await promise;
        active -= 1;
      },
    });
    queue.enqueue(request('first', first.promise));
    for (let i = 0; i < 100; i++) {
      queue.enqueue(request(`pan-${i}`, latest.promise));
    }
    expect(calls).toEqual(['first']);
    first.resolve();
    await flush();
    expect(calls).toEqual(['first', 'pan-99']);
    expect(maxActive).toBe(1);
    latest.resolve();
    await flush();
    expect(active).toBe(0);
  });

  it('prioritizes the latest preview over queued regions without overlapping the active tile', async () => {
    const queue = createRenderScheduler(() => 0, vi.fn());
    const activeTile = deferred();
    const calls: string[] = [];
    const request = (kind: 'preview' | 'region', name: string) => ({
      kind,
      epoch: 0,
      run: async () => { calls.push(name); },
    });
    queue.enqueue({ kind: 'region', epoch: 0, run: () => activeTile.promise });
    queue.enqueue(request('region', 'old tile'));
    queue.enqueue(request('preview', 'old preview'));
    queue.enqueue(request('region', 'new tile'));
    queue.enqueue(request('preview', 'latest preview'));
    queue.enqueue(request('region', 'even newer tile'));
    expect(calls).toEqual([]);
    activeTile.resolve();
    await flush();
    expect(calls).toEqual(['latest preview']);
  });

  it('drains the new photo immediately after an old request finishes, without a further enqueue', async () => {
    let epoch = 0;
    const onIdle = vi.fn();
    const queue = createRenderScheduler(() => epoch, onIdle);
    const oldPhoto = deferred();
    const oldPending = vi.fn(async () => {});
    const newPhoto = vi.fn(async () => {});
    queue.enqueue({ kind: 'preview', epoch, run: () => oldPhoto.promise });
    queue.enqueue({ kind: 'region', epoch, run: oldPending });
    epoch += 1;
    queue.clear();
    queue.enqueue({ kind: 'preview', epoch, run: newPhoto });
    expect(newPhoto).not.toHaveBeenCalled();
    oldPhoto.resolve();
    await flush();
    expect(oldPending).not.toHaveBeenCalled();
    expect(newPhoto).toHaveBeenCalledOnce();
    expect(onIdle).toHaveBeenCalledOnce();
  });

  it('checks each request epoch at both enqueue and dispatch', async () => {
    let epoch = 0;
    const queue = createRenderScheduler(() => epoch, vi.fn());
    const active = deferred();
    const stalePending = vi.fn(async () => {});
    const staleEnqueue = vi.fn(async () => {});
    queue.enqueue({ kind: 'region', epoch, run: () => active.promise });
    queue.enqueue({ kind: 'preview', epoch, run: stalePending });
    epoch += 1;
    queue.enqueue({ kind: 'preview', epoch: 0, run: staleEnqueue });
    active.resolve();
    await flush();
    expect(stalePending).not.toHaveBeenCalled();
    expect(staleEnqueue).not.toHaveBeenCalled();
    const current = vi.fn(async () => {});
    queue.enqueue({ kind: 'preview', epoch, run: current });
    await flush();
    expect(current).toHaveBeenCalledOnce();
  });

  it('continues after a failure and reports errors only for the current photo', async () => {
    let epoch = 0;
    const queue = createRenderScheduler(() => epoch, vi.fn());
    const oldPhoto = deferred();
    const onError = vi.fn();
    const current = vi.fn(async () => { throw new Error('current'); });
    queue.enqueue({ kind: 'preview', epoch, run: () => oldPhoto.promise, onError });
    epoch += 1;
    queue.clear();
    queue.enqueue({ kind: 'preview', epoch, run: current, onError });
    oldPhoto.reject(new Error('old'));
    await flush();
    expect(current).toHaveBeenCalledOnce();
    expect(onError).toHaveBeenCalledExactlyOnceWith(new Error('current'));
    const next = vi.fn(async () => {});
    queue.enqueue({ kind: 'preview', epoch, run: next });
    await flush();
    expect(next).toHaveBeenCalledOnce();
  });

  it('cancels the old settle timer and pending work on photo change', async () => {
    vi.useFakeTimers();
    let epoch = 0;
    const queue = createRenderScheduler(() => epoch, vi.fn());
    const active = deferred();
    const oldPending = vi.fn(async () => {});
    const oldSettled = vi.fn();
    queue.enqueue({ kind: 'preview', epoch, run: () => active.promise });
    queue.enqueue({ kind: 'preview', epoch, run: oldPending });
    queue.settle(epoch, oldSettled);
    epoch += 1;
    queue.clear();
    expect(vi.getTimerCount()).toBe(0);
    vi.advanceTimersByTime(1000);
    active.resolve();
    await flush();
    expect(oldSettled).not.toHaveBeenCalled();
    expect(oldPending).not.toHaveBeenCalled();
  });

  it('guards settle by its creation epoch even if cancellation is missed', () => {
    vi.useFakeTimers();
    let epoch = 0;
    const queue = createRenderScheduler(() => epoch, vi.fn());
    const oldSettled = vi.fn();
    const currentSettled = vi.fn();
    queue.settle(epoch, oldSettled);
    epoch += 1;
    vi.advanceTimersByTime(550);
    expect(oldSettled).not.toHaveBeenCalled();
    queue.settle(epoch, currentSettled);
    queue.settle(epoch - 1, oldSettled);
    vi.advanceTimersByTime(549);
    expect(currentSettled).not.toHaveBeenCalled();
    vi.advanceTimersByTime(1);
    expect(currentSettled).toHaveBeenCalledOnce();
  });

  it('coalesces draft settle timers and allows an explicit preview to cancel settling', () => {
    vi.useFakeTimers();
    const queue = createRenderScheduler(() => 0, vi.fn());
    const first = vi.fn();
    const latest = vi.fn();
    queue.settle(0, first);
    vi.advanceTimersByTime(100);
    queue.settle(0, latest);
    vi.advanceTimersByTime(550);
    expect(first).not.toHaveBeenCalled();
    expect(latest).toHaveBeenCalledOnce();
    queue.settle(0, first);
    queue.cancelSettled();
    vi.advanceTimersByTime(140);
    expect(first).not.toHaveBeenCalled();
  });

  it('invokes onDrop whenever a queued request is displaced, rejected, or cleared', async () => {
    const first = deferred();
    let epoch = 0;
    const queue = createRenderScheduler(() => epoch, vi.fn());
    const regionDropped = vi.fn();
    const previewDropped = vi.fn();
    const staleDropped = vi.fn();

    queue.enqueue({ kind: 'preview', epoch, run: () => first.promise });
    queue.enqueue({ kind: 'region', epoch, run: async () => {}, onDrop: regionDropped });
    // Preview supersedes pending region -> region must receive onDrop
    queue.enqueue({ kind: 'preview', epoch, run: async () => {}, onDrop: previewDropped });
    expect(regionDropped).toHaveBeenCalledOnce();

    // Region behind pending preview is rejected -> receives onDrop immediately
    const rejectedRegionDropped = vi.fn();
    queue.enqueue({ kind: 'region', epoch, run: async () => {}, onDrop: rejectedRegionDropped });
    expect(rejectedRegionDropped).toHaveBeenCalledOnce();

    // Clearing pending preview notifies onDrop
    queue.clear();
    expect(previewDropped).toHaveBeenCalledOnce();

    // Stale epoch enqueue notifies onDrop
    epoch += 1;
    queue.enqueue({ kind: 'region', epoch: epoch - 1, run: async () => {}, onDrop: staleDropped });
    expect(staleDropped).toHaveBeenCalledOnce();

    first.resolve();
    await flush();
  });

  it('does not cancel an in-flight preview on the same photo, only on clear() or preemptible heavy settle', async () => {
    const first = deferred();
    const cancelSpy = vi.fn();
    let epoch = 0;
    const queue = createRenderScheduler(() => epoch, vi.fn(), cancelSpy);

    queue.enqueue({ kind: 'preview', epoch, run: () => first.promise });
    queue.enqueue({ kind: 'preview', epoch, run: async () => {} });
    // Same-photo coalescing must NOT cancel fast interactive Halide work
    expect(cancelSpy).not.toHaveBeenCalled();

    const heavy = deferred();
    first.resolve();
    await flush();

    // Heavy preemptible background settled work IS preempted when a new interactive drag arrives
    queue.enqueue({ kind: 'preview', epoch, preemptible: true, run: () => heavy.promise });
    queue.enqueue({ kind: 'preview', epoch, run: async () => {} });
    expect(cancelSpy).toHaveBeenCalledTimes(1);

    heavy.resolve();
    await flush();

    queue.enqueue({ kind: 'preview', epoch, preemptible: true, run: () => deferred().promise });
    queue.clear();
    expect(cancelSpy).toHaveBeenCalledTimes(2);
  });

  it('preempts an in-flight background region tile when a settled foreground preview arrives', async () => {
    const cancelSpy = vi.fn();
    const queue = createRenderScheduler(() => 0, vi.fn(), cancelSpy);
    const tileJob = deferred();
    let previewRan = false;
    queue.enqueue({ kind: 'region', epoch: 0, preemptible: true, run: () => tileJob.promise });
    queue.enqueue({
      kind: 'preview',
      epoch: 0,
      preemptible: true,
      run: async () => {
        previewRan = true;
      },
    });
    expect(cancelSpy).toHaveBeenCalledTimes(1);
    tileJob.reject(new Error('SDK operation cancelled'));
    await flush();
    expect(previewRan).toBe(true);
  });

  it('never settles while a pointer is held, even across a long pause', () => {
    vi.useFakeTimers();
    const queue=createRenderScheduler(()=>0,vi.fn());
    const settle=vi.fn();
    setPointerActive(true);queue.settle(0,settle);
    vi.advanceTimersByTime(2000);expect(settle).not.toHaveBeenCalled();
    setPointerActive(false);vi.advanceTimersByTime(80);expect(settle).toHaveBeenCalledOnce();
  });

  it('matches physical screen edge from viewport and DPR without CPU blur degradation', () => {
    expect(computeScreenMatchedEdge({ width: 1200, height: 800 }, 2, false)).toBe(2560);
    expect(computeScreenMatchedEdge({ width: 1200, height: 800 }, 2, true)).toBe(2048);
    expect(computeScreenMatchedEdge({ width: 800, height: 600 }, 1, false)).toBe(1280);
  });

  it('cancels an in-flight preemptible render when preemptInFlight is explicitly set', async () => {
    const first = deferred();
    const cancelSpy = vi.fn();
    const queue = createRenderScheduler(() => 0, vi.fn(), cancelSpy);

    queue.enqueue({ kind: 'preview', epoch: 0, preemptible: true, run: () => first.promise });
    queue.enqueue({ kind: 'preview', epoch: 0, preemptible: true, preemptInFlight: true, run: async () => {} });
    expect(cancelSpy).toHaveBeenCalledTimes(1);
    first.resolve();
    await flush();
  });

  it('retains an in-flight producer when a priority replacement explicitly disables preemption', async () => {
    const first = deferred();
    const cancelSpy = vi.fn();
    const replaced = vi.fn();
    const latest = vi.fn(async () => {});
    const queue = createRenderScheduler(() => 0, vi.fn(), cancelSpy);
    queue.enqueue({ kind: 'preview', epoch: 0, preemptible: true, run: () => first.promise });
    queue.enqueue({ kind: 'compare', epoch: 0, preemptInFlight: false, run: replaced });
    queue.enqueue({ kind: 'compare', epoch: 0, preemptInFlight: false, run: latest });
    expect(cancelSpy).not.toHaveBeenCalled();
    first.resolve();
    await flush();
    expect(replaced).not.toHaveBeenCalled();
    expect(latest).toHaveBeenCalledOnce();
  });

  it('drops an obsolete pending compare before applying priority to the current preview', async () => {
    const first = deferred();
    const dropped = vi.fn();
    const obsoleteRun = vi.fn(async () => {});
    const latest = vi.fn(async () => {});
    let compareCurrent = true;
    const queue = createRenderScheduler(() => 0, vi.fn());
    queue.enqueue({ kind: 'preview', epoch: 0, run: () => first.promise });
    queue.enqueue({
      kind: 'compare', epoch: 0, isCurrent: () => compareCurrent,
      run: obsoleteRun, onDrop: dropped,
    });
    compareCurrent = false;
    queue.enqueue({ kind: 'preview', epoch: 0, run: latest });
    expect(dropped).toHaveBeenCalledOnce();
    first.resolve();
    await flush();
    expect(obsoleteRun).not.toHaveBeenCalled();
    expect(latest).toHaveBeenCalledOnce();
  });

  it('prevents previews and region tiles from displacing pending interactive compare requests', async () => {
    const cancelSpy = vi.fn();
    const queue = createRenderScheduler(() => 0, vi.fn(), cancelSpy);
    const heavy = deferred();
    const droppedPreview = vi.fn();
    let compareRan = false;
    queue.enqueue({ kind: 'preview', epoch: 0, preemptible: true, run: () => heavy.promise });
    queue.enqueue({
      kind: 'compare',
      epoch: 0,
      run: async () => {
        compareRan = true;
      },
    });
    queue.enqueue({ kind: 'preview', epoch: 0, run: async () => {}, onDrop: droppedPreview });
    expect(cancelSpy).toHaveBeenCalledOnce();
    expect(droppedPreview).toHaveBeenCalledOnce();
    heavy.reject(new Error('SDK operation cancelled'));
    await flush();
    expect(compareRan).toBe(true);
  });
});
