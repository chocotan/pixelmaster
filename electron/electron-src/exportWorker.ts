import { createBridgeInstance } from './nativeBridge';

export type WorkerBridge = ReturnType<typeof createBridgeInstance>;
export type WorkerBridgeState =
  | 'Dormant' | 'Initializing' | 'Ready' | 'Preparing' | 'Exporting' | 'IdleTrimmed'
  | 'DeviceLost' | 'Rebuilding' | 'Draining' | 'Closed' | 'Failed';

export function cancellationError() {
  return Object.assign(new Error('SDK operation cancelled'), { code: 'Cancelled' });
}

export function isExportCancellation(error: unknown): boolean {
  if (error && typeof error === 'object' && 'code' in error && error.code === 'Cancelled') return true;
  return String(error).trim().replace(/^Error:\s*/, '').trim() === 'SDK operation cancelled';
}

function isRecoverableDeviceLostError(error: unknown): boolean {
  if (isExportCancellation(error)) return false;
  const msg = String(error);
  if (/(cuda|onnx|ort|alloc|out of memory|hdr|enoent|eexist|eacces|enospc)/i.test(msg)) {
    return false;
  }
  return /(GpuDeviceLost|RendererUnavailable|DeviceLost|device\s+is\s+lost|surface\s+lost|wgpu\s+device\s+lost)/i.test(msg);
}

/** The queue grants exclusive access; this owner handles bridge lifetime across tasks. */
export class ExportWorker {
  private bridge: WorkerBridge | null = null;
  private idleTimer?: ReturnType<typeof setTimeout>;
  private idleGeneration = 0;
  private prefetchedPath: string | null = null;
  trimming?: Promise<void>;
  state: WorkerBridgeState = 'Dormant';

  get stopping() {
    return this.state === 'Draining' || this.state === 'Closed';
  }

  wake() {
    this.idleGeneration++;
    clearTimeout(this.idleTimer);
  }

  async idle() {
    if (!this.bridge || this.state !== 'Ready') return;
    const generation = this.idleGeneration;
    let pressure = false;
    try {
      const budget = JSON.parse(await this.bridge.gpuBudgetSnapshotJson());
      pressure = budget.pressureTrimRequested || budget.pressureActive || budget.pressure_active;
    } catch {
      // Optional telemetry must not prevent the normal idle timer.
    }
    if (generation !== this.idleGeneration) return;
    if (pressure) {
      await this.trim(this.bridge, generation);
    } else {
      this.idleTimer = setTimeout(() => {
        if (this.bridge && generation === this.idleGeneration) {
          this.trimming = this.trim(this.bridge, generation);
        }
      }, 30_000);
    }
  }

  private async trim(bridge: WorkerBridge, generation: number) {
    this.prefetchedPath = null;
    try {
      await bridge.trimIdleResources(true);
      if (generation === this.idleGeneration) this.state = 'IdleTrimmed';
    } catch {
      // Non-fatal idle trim error; persistent bridge stays reusable.
    } finally {
      this.trimming = undefined;
    }
  }

  private open(): WorkerBridge {
    if (this.bridge) return this.bridge;
    this.state = this.state === 'DeviceLost' ? 'Rebuilding' : 'Initializing';
    try {
      this.bridge = createBridgeInstance();
      this.state = 'Ready';
      return this.bridge;
    } catch (error) {
      this.state = 'Failed';
      throw error;
    }
  }

  prefetch(photoPath: string) {
    if (this.prefetchedPath === photoPath) return;
    try {
      if (this.bridge?.scheduleRawWindow([photoPath], 0)) this.prefetchedPath = photoPath;
    } catch {
      // Optional prefetch must never disrupt active export.
    }
  }

  cancel() {
    this.bridge?.cancel();
  }

  async run<T>(
    kind: 'Preparing' | 'Exporting',
    execute: (bridge: WorkerBridge) => Promise<T>,
    requestRetry?: () => boolean,
  ): Promise<T> {
    try {
      for (let attempt = 0; ; attempt++) {
        if (this.stopping) throw cancellationError();
        const bridge = this.open();
        this.state = kind;
        try {
          bridge.resetCancellation();
          return await execute(bridge);
        } catch (error) {
          if (this.stopping || !isRecoverableDeviceLostError(error)) throw error;
          const retry = attempt === 0 && requestRetry?.();
          this.state = 'DeviceLost';
          await this.release();
          if (this.stopping) throw error;
          if (retry) continue;
          if (kind === 'Preparing') {
            try { this.open(); } catch { /* Preserve the original task failure. */ }
          } else {
            this.state = 'Failed';
          }
          throw error;
        }
      }
    } finally {
      if (!this.stopping && this.bridge) this.state = 'Ready';
    }
  }

  beginShutdown() {
    this.wake();
    this.state = 'Draining';
    this.cancel();
  }

  private async release() {
    const bridge = this.bridge;
    this.bridge = null;
    this.prefetchedPath = null;
    try {
      await bridge?.close();
    } catch (error) {
      console.error('Export worker close failed:', error);
    }
  }

  async close() {
    await this.trimming;
    await this.release();
    this.state = 'Closed';
  }
}
