import { afterEach, describe, expect, it, vi } from 'vitest';
import { createRenderScheduler } from '../state/renderScheduler';
import { computeAdaptiveDraftEdge } from '../state/renderHelpers';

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

afterEach(() => vi.useRealTimers());

describe('render scheduler', () => {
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
    vi.advanceTimersByTime(140);
    expect(oldSettled).not.toHaveBeenCalled();
    queue.settle(epoch, currentSettled);
    queue.settle(epoch - 1, oldSettled);
    vi.advanceTimersByTime(139);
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
    vi.advanceTimersByTime(140);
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

  it('does not cancel an in-flight preview on the same photo, only on clear()', async () => {
    const first = deferred();
    const cancelSpy = vi.fn();
    let epoch = 0;
    const queue = createRenderScheduler(() => epoch, vi.fn(), cancelSpy);

    queue.enqueue({ kind: 'preview', epoch, run: () => first.promise });
    queue.enqueue({ kind: 'preview', epoch, run: async () => {} });
    // Same-photo coalescing must NOT cancel in-flight Halide work (avoids 0 FPS starvation)
    expect(cancelSpy).not.toHaveBeenCalled();

    queue.clear();
    expect(cancelSpy).toHaveBeenCalledOnce();

    first.resolve();
    await flush();
  });

  it('adapts interactive draft maxEdge cleanly to end-to-end wall-clock latency', () => {
    // Fast GPU (<= 28ms): 1024px draft edge for 60fps interactive drag
    expect(computeAdaptiveDraftEdge(1200, 800, 2, false, 18)).toBe(1024);
    expect(computeAdaptiveDraftEdge(1200, 800, 2, true, 18)).toBe(1024);
    // Medium latency (28-60ms): drop to 768px
    expect(computeAdaptiveDraftEdge(1200, 800, 2, false, 40)).toBe(768);
    // Slow / CPU fallback (> 60ms): drop to 640px to keep drag responsive
    expect(computeAdaptiveDraftEdge(1200, 800, 2, false, 85)).toBe(640);
  });
});
