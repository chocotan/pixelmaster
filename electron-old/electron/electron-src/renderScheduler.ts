import type { NativeOperationIntent } from '../shared/renderProtocol';

type SerialPolicy = {
  mode?: 'serial';
  key?: string;
  priority: number;
  preemptible?: boolean;
  boundary?: 'photo' | 'close';
  idleTrim?: boolean;
};

// Session ownership is serial by default. Only serial calls enter the priority queue.
export type NativeOperationPolicy =
  | SerialPolicy
  | { mode: 'independent'; priority: number; preemptible?: never }
  | { mode: 'tracked'; priority: number; preemptible?: never };

type Job = SerialPolicy & {
  run: () => Promise<unknown>;
  resolve: (value: unknown) => void;
  reject: (reason: unknown) => void;
};

/** Serial Session calls only; invalidation also cancels concurrent snapshot analysis. */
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
      // Analysis runs outside this queue but shares the submitted operation generation.
      cancelled = true;
      cancel();
    },
    submit<T>(options: SerialPolicy, run: () => Promise<T>): Promise<T> {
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

const independent = new Set([
  'cancel', 'cancelModelWork', 'resetCancellation', 'getProgress', 'clearProgress',
  'cancellationState', 'setProgressCallback', 'capabilitiesJson', 'revisionSnapshotJson',
  'computeWarpGrid', 'prepareSinglePhoto', 'loadProjectPrepState', 'gpuBudgetSnapshotJson',
  'scheduleRawWindow', 'cancelRawWindow', 'readThumbnailCached', 'loadEffectPyramidPreview',
]);

/**
 * Pure intent-based scheduling policy.
 * Routes priority, preemption, coalescing key, and lifecycle boundaries strictly from named intent fields.
 */
export function policyForOperationIntent(intent: NativeOperationIntent): NativeOperationPolicy {
  switch (intent.kind) {
    case 'independent':
      return { mode: 'independent', priority: 90 };
    case 'analyze':
      // Snapshot analysis shares cancellation and idle accounting, but not the serial queue.
      return { mode: 'tracked', priority: 60 };
    case 'loadPhoto':
      return { priority: -10, boundary: 'photo' };
    case 'close':
      return { priority: -10, boundary: 'close' };
    case 'renderCropPreview':
      return intent.neutralCompare
        ? { key: 'viewport-neutral', priority: 55, preemptible: true }
        : { key: 'viewport-settled', priority: 25, preemptible: true };
    case 'renderViewport':
      if (intent.cameraOverview) return { key: 'camera-overview', priority: 60, preemptible: true };
      if (intent.neutralCompare) {
        return intent.interactive
          ? { key: 'viewport-neutral', priority: 5 }
          : { key: 'viewport-neutral', priority: 55, preemptible: true };
      }
      return intent.interactive
        ? { key: 'viewport-draft', priority: 0 }
        : { key: 'viewport-settled', priority: 25, preemptible: true };
    case 'computeGlobalHistogram':
      return { key: 'global-histogram', priority: 65, preemptible: true };
    case 'renderPreview':
      if (intent.neutralCompare) {
        return intent.interactive
          ? { key: 'before', priority: 5 }
          : { key: 'before', priority: 70, preemptible: true };
      }
      if (intent.skipHistogram) {
        return { key: `blend:${intent.blendKey ?? ''}`, priority: 20 };
      }
      return intent.interactive
        ? { key: 'draft', priority: 0 }
        : { key: 'settled', priority: 30, preemptible: true };
    case 'renderRegion':
      return intent.interactive
        ? { key: 'region-draft', priority: 0 }
        : { key: 'region-tile', priority: 40, preemptible: true };
    case 'localOverlay':
      return { key: 'local-overlay', priority: 35, preemptible: true };
    case 'liquifyOverlay':
      return { priority: 45, preemptible: true };
    case 'manualCommand':
      if (intent.action === 'status') {
        return { priority: 50, preemptible: true };
      }
      if (intent.action === 'exportState') {
        return { priority: 30 };
      }
      return { priority: 10 };
    case 'applyDocumentState':
      return { priority: 15 };
    case 'planSyncPrebake':
      return { priority: 55, preemptible: true };
    case 'prebakeTargetPhoto':
      return { key: 'prebake', priority: 75, preemptible: true };
    case 'prewarmStartupModels':
      return { key: 'warmup', priority: 80, preemptible: true };
    case 'trimIdleResources':
      return { key: 'trim', priority: 85, preemptible: true, idleTrim: true };
    case 'serialDefault':
      return { priority: 10 };
  }
}

/**
 * Translate legacy positional N-API method calls into named `NativeOperationIntent`.
 * Used by `nativeBridge` proxy calls and preserved for compatibility with existing policy tests.
 */
export function intentFromNativeCall(method: string, args: unknown[]): NativeOperationIntent {
  if (independent.has(method)) return { kind: 'independent', method };
  if (method === 'analyzeCurrentPhoto') return { kind: 'analyze' };
  if (method === 'loadPhoto') return { kind: 'loadPhoto' };
  if (method === 'close') return { kind: 'close' };
  if (method === 'renderCropPreview') {
    return { kind: 'renderCropPreview', neutralCompare: Boolean(args[5]) };
  }
  if (method === 'renderViewport') {
    return {
      kind: 'renderViewport',
      neutralCompare: Boolean(args[9]),
      interactive: Boolean(args[10]),
    };
  }
  if (method === 'computeGlobalHistogram') return { kind: 'computeGlobalHistogram' };
  if (method === 'renderPreview') {
    return {
      kind: 'renderPreview',
      neutralCompare: Boolean(args[5]),
      interactive: Boolean(args[6]),
      skipHistogram: Boolean(args[7]),
      blendKey: String(args[0] ?? ''),
    };
  }
  if (method === 'renderRegion') {
    return { kind: 'renderRegion', interactive: Boolean(args[8]) };
  }
  if (method === 'getLocalOverlay' || method === 'getCustomMaskOverlay') return { kind: 'localOverlay' };
  if (method === 'liquifyFreezeOverlay' || method === 'liquifyWarpGrid') return { kind: 'liquifyOverlay' };
  if (method === 'liquifyCommand' || method === 'repairCommand') {
    return { kind: 'manualCommand', action: parseManualCommandAction(args[0]) };
  }
  if (method === 'applyCustomMasks' || method === 'setDcpProfile') return { kind: 'applyDocumentState' };
  if (method === 'planSyncPrebake') return { kind: 'planSyncPrebake' };
  if (method === 'prebakeTargetPhoto') return { kind: 'prebakeTargetPhoto' };
  if (method === 'prewarmStartupModels') return { kind: 'prewarmStartupModels' };
  if (method === 'trimIdleResources') return { kind: 'trimIdleResources' };
  return { kind: 'serialDefault' };
}

/** Native method routing describes lock ownership, not renderer backend names. */
export function nativeRequestPolicy(method: string, args: unknown[]): NativeOperationPolicy {
  return policyForOperationIntent(intentFromNativeCall(method, args));
}
