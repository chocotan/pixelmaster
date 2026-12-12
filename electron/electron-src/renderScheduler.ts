type Job = {
  key?: string;
  priority: number;
  preemptible?: boolean;
  run: () => Promise<unknown>;
  resolve: (value: unknown) => void;
  reject: (reason: unknown) => void;
};

/** One native Session call at a time; foreground edits outrank background histogram, neutral, and analysis. */
export function createNativeRenderScheduler(cancel: () => void) {
  const pending: Job[] = [];
  let active: Job | undefined;
  let cancelled = false;
  async function drain() {
    if (active) return;
    while (pending.length) {
      pending.sort((a, b) => a.priority - b.priority);
      active = pending.shift()!;
      cancelled = false;
      try {
        active.resolve(await active.run());
      } catch (error) {
        active.reject(error);
      } finally {
        active = undefined;
      }
    }
  }
  return {
    invalidate() {
      for (const job of pending.splice(0)) {
        job.reject(new Error('SDK operation cancelled: photo epoch changed'));
      }
      if (active && !cancelled) {
        cancelled = true;
        cancel();
      }
    },
    submit<T>(options: { key?: string; priority: number; preemptible?: boolean }, run: () => Promise<T>): Promise<T> {
      return new Promise<T>((resolve, reject) => {
        if (options.key) {
          const index = pending.findIndex((job) => job.key === options.key);
          if (index >= 0) {
            pending.splice(index, 1)[0].reject(new Error('SDK operation cancelled: superseded pending request'));
          }
        }
        pending.push({ ...options, run, resolve: (value) => resolve(value as T), reject });
        // F0->F100 can arrive between settled dispatches; priming must not abort its exact consumer.
        const warmDuringSettle = options.key?.startsWith('blend:') && (active?.key === 'settled' || active?.key === 'viewport-settled');
        if (active?.preemptible && options.priority < active.priority && !warmDuringSettle && !cancelled) {
          cancelled = true;
          cancel();
        }
        void drain();
      });
    },
  };
}

function parseManualCommandAction(raw: unknown): string | null {
  if (typeof raw !== 'string') return null;
  try {
    const parsed = JSON.parse(raw) as { action?: unknown };
    return typeof parsed.action === 'string' ? parsed.action : null;
  } catch {
    return null;
  }
}

/** Native method routing describes lock ownership, not renderer backend names. */
export function nativeRequestPolicy(
  method: string,
  args: unknown[],
): { key?: string; priority: number; preemptible?: boolean } {
  if (method === 'loadPhoto' || method === 'close') return { priority: -10 };
  if (method === 'renderCropPreview') {
    return args[5] ? { key: 'viewport-neutral', priority: 55, preemptible: true }
      : { key: 'viewport-settled', priority: 25, preemptible: true };
  }
  if (method === 'renderViewport') {
    if (args[9]) {
      return args[10]
        ? { key: 'viewport-neutral', priority: 5 }
        : { key: 'viewport-neutral', priority: 55, preemptible: true };
    }
    return args[10] ? { key: 'viewport-draft', priority: 0 } : { key: 'viewport-settled', priority: 25, preemptible: true };
  }
  if (method === 'computeGlobalHistogram') {
    return { key: 'global-histogram', priority: 65, preemptible: true };
  }
  if (method === 'renderPreview') {
    if (args[5]) {
      return args[6]
        ? { key: 'before', priority: 5 }
        : { key: 'before', priority: 70, preemptible: true };
    }
    if (args[7]) return { key: `blend:${String(args[0])}`, priority: 20 };
    return args[6] ? { key: 'draft', priority: 0 } : { key: 'settled', priority: 30, preemptible: true };
  }
  if (method === 'renderRegion') {
    return args[8] ? { key: 'region-draft', priority: 0 } : { key: 'region-tile', priority: 40, preemptible: true };
  }
  if (method === 'analyzeCurrentPhoto') return { key: 'analyze', priority: 60, preemptible: true };
  if (method === 'getLocalOverlay') return { key: 'local-overlay', priority: 35, preemptible: true };
  if (method === 'liquifyFreezeOverlay' || method === 'liquifyWarpGrid') {
    return { priority: 45, preemptible: true };
  }
  if (method === 'liquifyCommand' || method === 'repairCommand') {
    const action = parseManualCommandAction(args[0]);
    if (action === 'exportState' || action === 'status') {
      return { priority: 50, preemptible: true };
    }
  }
  if (method === 'applyCustomMasks' || method === 'setDcpProfile') return { priority: 15 };
  if (method === 'planSyncPrebake') return { priority: 55, preemptible: true };
  if (method === 'prebakeTargetPhoto') return { key: 'prebake', priority: 75, preemptible: true };
  if (method === 'prewarmStartupModels') return { key: 'warmup', priority: 80, preemptible: true };
  if (method === 'trimIdleResources') return { key: 'trim', priority: 85, preemptible: true };
  if (method === 'scheduleRawWindow' || method === 'cancelRawWindow' || method === 'readThumbnailCached' || method === 'loadEffectPyramidPreview') {
    return { priority: 90, preemptible: true };
  }
  return { priority: 10 };
}
