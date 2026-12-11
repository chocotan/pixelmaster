import { BrowserWindow } from 'electron';
import fs from 'node:fs';
import path from 'node:path';
import { createBridgeInstance, type NativeAddon } from './nativeBridge';
import {
  EXR_HDR_REQUIREMENT,
  hasActiveHdr,
  isExportFormat,
  type ExportFormat,
  type ExportJobInput,
} from './exportTypes';

export type { ExportJobInput } from './exportTypes';

export type WorkerBridgeState =
  | 'Dormant'
  | 'Initializing'
  | 'Ready'
  | 'Preparing'
  | 'Exporting'
  | 'IdleTrimmed'
  | 'DeviceLost'
  | 'Rebuilding'
  | 'Draining'
  | 'Closed'
  | 'Failed';

export type WorkerBridge = InstanceType<NativeAddon['PixelMasterBridge']>;

export interface ExportQueueItem {
  id: string;
  photoPath: string;
  fileName: string;
  outDir: string;
  outPath: string;
  format: ExportFormat;
  status: 'queued' | 'running' | 'done' | 'error' | 'canceled';
  progress: number;
  stage: string;
  detail: string;
  width?: number;
  height?: number;
  ms?: number;
  bytesWritten?: number;
  createdAt: number;
}

export interface ExportQueueSnapshot {
  items: ExportQueueItem[];
  activeCount: number;
  doneCount: number;
  errorCount: number;
  workerState?: WorkerBridgeState;
  batchCompleted?: {
    succeeded: number;
    failed: number;
    canceled: number;
    lastOutDir: string | null;
  } | null;
}

interface InternalJob {
  item: ExportQueueItem;
  input: ExportJobInput;
  canceled: boolean;
}

interface BackgroundTaskEntry<T = unknown> {
  fn: (bridge: WorkerBridge) => Promise<T>;
  resolve: (value: T) => void;
  reject: (reason?: unknown) => void;
}

const STAGE_LABELS: Record<string, string> = {
  prepare: '准备显影参数',
  render: '全分辨率渲染',
  finish: '局部精修合成',
  encode: '编码写入文件',
  ready: '导出完成',
};

const MAX_HISTORY_ITEMS = 60;
export const WORKER_IDLE_TRIM_MS = 30_000;

function isExportCancellation(error: unknown): boolean {
  if (error && typeof error === 'object' && 'code' in error && error.code === 'Cancelled') return true;
  return String(error).trim().replace(/^Error:\s*/, '').trim() === 'SDK operation cancelled';
}

function isRecoverableDeviceLostError(error: unknown): boolean {
  if (isExportCancellation(error)) return false;
  const msg = String(error);
  if (/(cuda|onnx|ort|alloc|out of memory|hdr|enoent|eexist|eacces|enospc)/i.test(msg)) {
    return false;
  }
  return /(GpuDeviceLost|RendererUnavailable|DeviceLost|device\s+is\s+lost|surface\s+lost|wgpu\s+device\s+lost)/i.test(
    msg,
  );
}

function resolveUniqueOutPath(
  outDir: string,
  photoPath: string,
  format: ExportFormat,
  reserved: Set<string>,
): { outPath: string; fileName: string } {
  const parsed = path.parse(photoPath);
  const stem = parsed.name || 'photo';
  const ext = `.${format}`;
  for (let idx = 1; idx < 10_000; idx += 1) {
    const suffix = idx === 1 ? '_pm' : `_pm_${idx}`;
    const fileName = `${stem}${suffix}${ext}`;
    const candidate = path.join(outDir, fileName);
    const key = process.platform === 'win32' ? candidate.toLowerCase() : candidate;
    if (!reserved.has(key) && !fs.existsSync(candidate)) {
      reserved.add(key);
      return { outPath: candidate, fileName };
    }
  }
  const fallbackName = `${stem}_pm_${Date.now()}${ext}`;
  const fallbackPath = path.join(outDir, fallbackName);
  reserved.add(fallbackPath);
  return { outPath: fallbackPath, fileName: fallbackName };
}

class BackgroundExportQueue {
  private jobs: InternalJob[] = [];
  private bgQueue: BackgroundTaskEntry[] = [];
  private running = false;
  private currentJob: InternalJob | null = null;
  private workerBridge: WorkerBridge | null = null;
  private workerState: WorkerBridgeState = 'Dormant';
  private pumpPromise: Promise<void> | null = null;
  private idleTimer: ReturnType<typeof setTimeout> | null = null;
  private idleGeneration = 0;
  private prefetchedNextPath: string | null = null;
  private shutdownRequested = false;
  private preemptBgRequested = false;
  private seqCounter = 1;
  private batchStats = { succeeded: 0, failed: 0, canceled: 0, lastOutDir: null as string | null };

  getWorkerState(): WorkerBridgeState {
    return this.workerState;
  }

  hasPendingExportWork(): boolean {
    return (
      this.currentJob !== null ||
      this.jobs.some((j) => j.item.status === 'queued' || j.item.status === 'running')
    );
  }

  private clearIdleTimer() {
    if (this.idleTimer !== null) {
      clearTimeout(this.idleTimer);
      this.idleTimer = null;
    }
  }

  private bumpIdleGeneration() {
    this.idleGeneration += 1;
    this.clearIdleTimer();
  }

  private scheduleIdleTrim() {
    this.clearIdleTimer();
    if (
      this.shutdownRequested ||
      this.running ||
      this.workerBridge === null ||
      this.workerState !== 'Ready' ||
      this.hasPendingExportWork() ||
      this.bgQueue.length > 0
    ) {
      return;
    }
    const gen = this.idleGeneration;
    this.idleTimer = setTimeout(() => {
      this.idleTimer = null;
      if (
        this.shutdownRequested ||
        this.running ||
        gen !== this.idleGeneration ||
        this.workerState !== 'Ready' ||
        this.workerBridge === null ||
        this.hasPendingExportWork() ||
        this.bgQueue.length > 0
      ) {
        return;
      }
      void this.trimWorkerIdleNow(gen);
    }, WORKER_IDLE_TRIM_MS);
  }

  private async trimWorkerIdleNow(expectedGen?: number): Promise<void> {
    if (this.shutdownRequested || this.running || !this.workerBridge) return;
    if (expectedGen !== undefined && expectedGen !== this.idleGeneration) return;
    if (this.workerState !== 'Ready' && this.workerState !== 'Preparing' && this.workerState !== 'Exporting') {
      return;
    }
    try {
      await this.workerBridge.trimIdleResources?.(true);
    } catch {
      // Non-fatal idle trim error; persistent bridge stays reusable.
    }
    if (
      !this.shutdownRequested &&
      !this.running &&
      (expectedGen === undefined || expectedGen === this.idleGeneration) &&
      this.workerBridge !== null
    ) {
      this.prefetchedNextPath = null;
      this.workerState = 'IdleTrimmed';
    }
  }

  private async checkPressureAndTrim(): Promise<void> {
    const bridge = this.workerBridge;
    if (!bridge || this.running || this.shutdownRequested) return;
    try {
      const json = await bridge.gpuBudgetSnapshotJson?.();
      if (!json) return;
      const parsed = JSON.parse(json) as {
        pressureTrimRequested?: boolean;
        pressure_active?: boolean;
        pressureActive?: boolean;
      };
      if (parsed.pressureTrimRequested || parsed.pressure_active || parsed.pressureActive) {
        this.bumpIdleGeneration();
        await this.trimWorkerIdleNow();
      }
    } catch {
      // Ignore optional telemetry parsing failures.
    }
  }

  private ensureWorkerBridgeSync(): WorkerBridge {
    if (this.workerBridge && this.workerState !== 'Failed' && this.workerState !== 'Closed') {
      if (this.workerState === 'IdleTrimmed' || this.workerState === 'Dormant') {
        this.workerState = 'Ready';
      }
      return this.workerBridge;
    }
    this.workerState = this.workerState === 'Rebuilding' ? 'Rebuilding' : 'Initializing';
    try {
      const created = createBridgeInstance({ pipelineCacheSlot: 'worker' });
      this.workerBridge = created;
      this.workerState = 'Ready';
      return created;
    } catch (err) {
      this.workerBridge = null;
      this.workerState = 'Failed';
      throw err;
    }
  }

  private async ensureWorkerBridge(): Promise<WorkerBridge> {
    return this.ensureWorkerBridgeSync();
  }

  private async rebuildWorkerBridge(): Promise<WorkerBridge> {
    this.workerState = 'DeviceLost';
    this.prefetchedNextPath = null;
    const prev = this.workerBridge;
    this.workerBridge = null;
    if (prev) {
      try {
        await prev.close();
      } catch (err) {
        console.error('Export worker close during rebuild failed:', err);
      }
    }
    this.workerState = 'Rebuilding';
    return this.ensureWorkerBridge();
  }

  private trimHistory() {
    if (this.jobs.length <= MAX_HISTORY_ITEMS) return;
    const active = this.jobs.filter(
      (j) => j.item.status === 'queued' || j.item.status === 'running',
    );
    const finished = this.jobs.filter(
      (j) => j.item.status !== 'queued' && j.item.status !== 'running',
    );
    const keepFinished = Math.max(0, MAX_HISTORY_ITEMS - active.length);
    this.jobs = [...active, ...finished.slice(0, keepFinished)];
  }

  getSnapshot(batchCompleted: ExportQueueSnapshot['batchCompleted'] = null): ExportQueueSnapshot {
    const items = this.jobs.map((j) => ({ ...j.item }));
    const activeCount = items.filter(
      (i) => i.status === 'queued' || i.status === 'running',
    ).length;
    const doneCount = items.filter((i) => i.status === 'done').length;
    const errorCount = items.filter((i) => i.status === 'error').length;
    return {
      items,
      activeCount,
      doneCount,
      errorCount,
      workerState: this.workerState,
      batchCompleted,
    };
  }

  private broadcast(batchCompleted: ExportQueueSnapshot['batchCompleted'] = null) {
    const snapshot = this.getSnapshot(batchCompleted);
    for (const win of BrowserWindow.getAllWindows()) {
      if (!win.isDestroyed()) {
        win.webContents.send('pm:export:event', snapshot);
      }
    }
  }

  /**
   * Run a background SyncPrebake / project-prep operation on the shared persistent `worker`
   * Bridge, strictly yielding priority whenever export jobs are pending or running.
   */
  runBackgroundWorkerTask<T>(fn: (bridge: WorkerBridge) => Promise<T>): Promise<T> {
    if (this.shutdownRequested) {
      return Promise.reject(Object.assign(new Error('Worker shut down'), { code: 'Cancelled' }));
    }
    this.bumpIdleGeneration();
    return new Promise<T>((resolve, reject) => {
      this.bgQueue.push({
        fn: fn as (bridge: WorkerBridge) => Promise<unknown>,
        resolve: resolve as (v: unknown) => void,
        reject,
      });
      this.kickPump();
    });
  }

  enqueue(inputs: ExportJobInput[]): ExportQueueSnapshot {
    if (
      this.shutdownRequested ||
      !Array.isArray(inputs) ||
      inputs.some(
        (input) =>
          !input ||
          typeof input.photoPath !== 'string' ||
          !input.photoPath ||
          typeof input.outDir !== 'string' ||
          !isExportFormat(input.format) ||
          !Number.isInteger(input.quality) ||
          input.quality < 1 ||
          input.quality > 100 ||
          typeof input.paramsJson !== 'string' ||
          [
            'curvesJson',
            'localCurvesJson',
            'dcpProfilePath',
            'customMasksDocJson',
            'customMasksCropJson',
            'manualLiquify',
            'manualRepair',
          ].some(
            (key) =>
              input[key as keyof ExportJobInput] !== null &&
              typeof input[key as keyof ExportJobInput] !== 'string',
          ),
      )
    ) {
      throw new Error('无效的导出任务：请检查文件、格式和保存参数。');
    }
    this.bumpIdleGeneration();
    const reserved = new Set<string>();
    for (const j of this.jobs) {
      if (j.item.status === 'queued' || j.item.status === 'running') {
        const key = process.platform === 'win32' ? j.item.outPath.toLowerCase() : j.item.outPath;
        reserved.add(key);
      }
    }

    const hadActive = this.hasPendingExportWork();
    if (!hadActive) {
      this.batchStats = { succeeded: 0, failed: 0, canceled: 0, lastOutDir: null };
    }

    const now = Date.now();
    const added: InternalJob[] = inputs.map((input) => {
      const resolvedDir =
        input.outDir && input.outDir.trim().length > 0
          ? input.outDir.trim()
          : path.join(path.dirname(input.photoPath), 'pixelmaster_export');
      const { outPath, fileName } = resolveUniqueOutPath(
        resolvedDir,
        input.photoPath,
        input.format,
        reserved,
      );
      const id = `exp-${now}-${this.seqCounter++}`;
      return {
        input: { ...input, outDir: resolvedDir },
        canceled: false,
        item: {
          id,
          photoPath: input.photoPath,
          fileName,
          outDir: resolvedDir,
          outPath,
          format: input.format,
          status: 'queued',
          progress: 0,
          stage: '排队中',
          detail: '等待后台导出...',
          createdAt: now,
        },
      };
    });

    // Put newest queued jobs at the top for visibility while preserving FIFO execution order.
    this.jobs = [...added.reverse(), ...this.jobs];
    this.trimHistory();

    // Preempt active background SyncPrebake/Prep immediately when export arrives (`Export > SyncPrebake`).
    if (this.workerState === 'Preparing') {
      this.preemptBgRequested = true;
      this.workerBridge?.cancel();
    }

    this.broadcast();
    this.kickPump();
    return this.getSnapshot();
  }

  cancel(id: string): ExportQueueSnapshot {
    const job = this.jobs.find((j) => j.item.id === id);
    if (!job) return this.getSnapshot();
    if (job.item.status === 'queued') {
      job.canceled = true;
      job.item.status = 'canceled';
      job.item.stage = '已取消';
      job.item.detail = '已从队列取消';
      this.batchStats.canceled += 1;
      this.broadcast();
    } else if (job.item.status === 'running' && this.currentJob === job) {
      job.canceled = true;
      job.item.stage = '正在取消...';
      job.item.detail = '正在中止渲染...';
      this.workerBridge?.cancel();
      this.broadcast();
    }
    return this.getSnapshot();
  }

  cancelAll(): ExportQueueSnapshot {
    for (const job of this.jobs) {
      if (job.item.status === 'queued') {
        job.canceled = true;
        job.item.status = 'canceled';
        job.item.stage = '已取消';
        job.item.detail = '已取消';
        this.batchStats.canceled += 1;
      } else if (job.item.status === 'running') {
        job.canceled = true;
        job.item.stage = '正在取消...';
        job.item.detail = '正在中止渲染...';
      }
    }
    this.workerBridge?.cancel();
    this.broadcast();
    return this.getSnapshot();
  }

  clearFinished(): ExportQueueSnapshot {
    this.jobs = this.jobs.filter(
      (j) => j.item.status === 'queued' || j.item.status === 'running',
    );
    this.broadcast();
    return this.getSnapshot();
  }

  private pickNextQueued(): InternalJob | null {
    for (let i = this.jobs.length - 1; i >= 0; i -= 1) {
      const job = this.jobs[i];
      if (job.item.status === 'queued' && !job.canceled) {
        return job;
      }
    }
    return null;
  }

  private maybePrefetchNextSource(current: InternalJob, bridge: WorkerBridge) {
    const next = this.pickNextQueued();
    if (!next || next.input.photoPath === current.input.photoPath) return;
    if (this.prefetchedNextPath === next.input.photoPath) return;
    this.prefetchedNextPath = next.input.photoPath;
    try {
      bridge.scheduleRawWindow?.([next.input.photoPath], 0);
    } catch {
      // Optional prefetch must never disrupt active export.
    }
  }

  private kickPump() {
    if (this.pumpPromise || this.running || this.shutdownRequested) return;
    const p = this.drain().finally(() => {
      if (this.pumpPromise === p) {
        this.pumpPromise = null;
      }
      if (!this.shutdownRequested && (this.hasPendingExportWork() || this.bgQueue.length > 0)) {
        this.kickPump();
      }
    });
    this.pumpPromise = p;
  }

  private async drain(): Promise<void> {
    if (this.running) return;
    this.running = true;
    let ranExports = false;
    try {
      while (!this.shutdownRequested) {
        // Strict priority: ALL FIFO export jobs execute before any background SyncPrebake/Prep task.
        const exportJob = this.pickNextQueued();
        if (exportJob) {
          ranExports = true;
          this.bumpIdleGeneration();
          await this.runJob(exportJob);
          continue;
        }
        if (this.bgQueue.length > 0) {
          if (
            ranExports &&
            (this.batchStats.succeeded > 0 ||
              this.batchStats.failed > 0 ||
              this.batchStats.canceled > 0)
          ) {
            const summary = { ...this.batchStats };
            this.batchStats = { succeeded: 0, failed: 0, canceled: 0, lastOutDir: null };
            ranExports = false;
            this.broadcast(summary);
            if (this.pickNextQueued()) continue;
          }
          this.bumpIdleGeneration();
          const bgTask = this.bgQueue.shift()!;
          await this.runBgTask(bgTask);
          continue;
        }
        break;
      }
    } finally {
      this.running = false;
      this.currentJob = null;
      if (this.workerBridge && !this.shutdownRequested && this.workerState !== 'Failed') {
        this.workerState = 'Ready';
      }
      await this.checkPressureAndTrim();
      this.scheduleIdleTrim();
      if (
        ranExports ||
        this.batchStats.succeeded > 0 ||
        this.batchStats.failed > 0 ||
        this.batchStats.canceled > 0
      ) {
        const summary =
          this.batchStats.succeeded > 0 ||
          this.batchStats.failed > 0 ||
          this.batchStats.canceled > 0
            ? { ...this.batchStats }
            : null;
        this.batchStats = { succeeded: 0, failed: 0, canceled: 0, lastOutDir: null };
        this.broadcast(summary);
      } else {
        this.broadcast();
      }
    }
  }

  private async runBgTask(task: BackgroundTaskEntry): Promise<void> {
    this.preemptBgRequested = false;
    try {
      const bridge = await this.ensureWorkerBridge();
      this.workerState = 'Preparing';
      bridge.resetCancellation();
      const result = await task.fn(bridge);
      task.resolve(result);
    } catch (err) {
      if (isRecoverableDeviceLostError(err)) {
        try {
          await this.rebuildWorkerBridge();
        } catch {
          this.workerState = 'Failed';
        }
      }
      task.reject(err);
    } finally {
      this.preemptBgRequested = false;
      if (this.workerBridge && !this.shutdownRequested && this.workerState === 'Preparing') {
        this.workerState = 'Ready';
      }
    }
  }

  private async runJob(job: InternalJob) {
    this.currentJob = job;
    job.item.status = 'running';
    job.item.progress = 0.04;
    job.item.stage = '加载原图';
    job.item.detail = '正在解码与准备素材...';
    this.broadcast();

    let attempt = 0;
    while (attempt <= 1) {
      let pollTimer: ReturnType<typeof setInterval> | null = null;
      let committed = false;
      try {
        const params = JSON.parse(job.input.paramsJson) as Record<string, unknown>;
        if (!params || typeof params !== 'object' || Array.isArray(params)) {
          throw new Error('无效的导出调色参数');
        }
        if (job.input.format === 'exr' && !hasActiveHdr(params)) {
          throw new Error(EXR_HDR_REQUIREMENT);
        }

        const bridge = this.ensureWorkerBridgeSync();
        this.workerState = 'Exporting';
        bridge.resetCancellation();
        bridge.clearProgress();

        // Prefetch at most 1 next distinct source in FIFO order off the Session lock.
        this.maybePrefetchNextSource(job, bridge);

        let lastSeq = 0;
        pollTimer = setInterval(() => {
          if (!this.workerBridge || job.item.status !== 'running' || job.canceled) return;
          const p = this.workerBridge.getProgress();
          if (p && p.seq !== lastSeq) {
            lastSeq = p.seq;
            const mapped = Math.max(0.08, Math.min(0.98, 0.1 + p.fraction * 0.88));
            if (mapped > job.item.progress) {
              job.item.progress = mapped;
            }
            job.item.stage = STAGE_LABELS[p.stage] ?? p.stage;
            job.item.detail = `${job.item.stage} (${Math.round(job.item.progress * 100)}%)`;
            this.broadcast();
          }
        }, 120);

        await bridge.loadPhoto(job.input.photoPath);
        if (job.canceled) {
          throw Object.assign(new Error('SDK operation cancelled'), { code: 'Cancelled' });
        }
        await bridge.setDcpProfile(
          job.input.dcpProfilePath,
          typeof params.profileAmount === 'number' ? params.profileAmount : 100,
        );

        if (job.input.customMasksDocJson) {
          await bridge.applyCustomMasks(job.input.customMasksDocJson, job.input.customMasksCropJson);
        }
        await bridge.liquifyCommand(
          JSON.stringify({ action: 'importState', state: job.input.manualLiquify ?? null }),
        );
        await bridge.repairCommand(
          JSON.stringify({ action: 'importState', state: job.input.manualRepair ?? null }),
        );

        if (job.canceled) {
          throw Object.assign(new Error('SDK operation cancelled'), { code: 'Cancelled' });
        }

        job.item.progress = Math.max(job.item.progress, 0.12);
        job.item.stage = '全分辨率渲染';
        job.item.detail = '正在渲染成片...';
        this.broadcast();

        fs.mkdirSync(job.item.outDir, { recursive: true });
        const res = (await bridge.exportPhoto(
          job.item.outPath,
          job.input.paramsJson,
          job.input.curvesJson,
          job.input.localCurvesJson,
          job.input.format,
          job.input.quality,
          job.input.dcpProfilePath,
        )) as {
          outPath: string;
          width: number;
          height: number;
          ms: number;
          bytesWritten: number;
        };
        // Atomic output commit point: late cancellation after this never reverts success.
        committed = true;

        job.item.status = 'done';
        job.item.progress = 1;
        job.item.stage = '已完成';
        job.item.width = res.width;
        job.item.height = res.height;
        job.item.ms = res.ms;
        job.item.bytesWritten = res.bytesWritten;
        const mb = (res.bytesWritten / (1024 * 1024)).toFixed(1);
        job.item.detail = `${res.width}×${res.height} · ${mb} MB · ${(res.ms / 1000).toFixed(1)}s`;
        this.batchStats.succeeded += 1;
        this.batchStats.lastOutDir = job.item.outDir;
        break;
      } catch (err) {
        if (!committed && attempt === 0 && !job.canceled && isRecoverableDeviceLostError(err)) {
          attempt += 1;
          job.item.stage = '重建 GPU 渲染器';
          job.item.detail = '检测到设备重置，正在重试导出 (1/1)...';
          this.broadcast();
          try {
            await this.rebuildWorkerBridge();
            continue;
          } catch (rebuildErr) {
            err = rebuildErr;
          }
        }
        const msg = String(err);
        if (isExportCancellation(err)) {
          job.item.status = 'canceled';
          job.item.stage = '已取消';
          job.item.detail = '已取消导出';
          this.batchStats.canceled += 1;
        } else {
          job.item.status = 'error';
          job.item.stage = '导出失败';
          job.item.detail = msg.replace(/^Error:\s*/i, '');
          this.batchStats.failed += 1;
          if (isRecoverableDeviceLostError(err)) {
            this.workerState = 'Failed';
            const broken = this.workerBridge;
            this.workerBridge = null;
            if (broken) {
              try {
                await broken.close();
              } catch {
                // Best-effort cleanup of failed worker bridge.
              }
            }
          }
        }
        break;
      } finally {
        if (pollTimer) clearInterval(pollTimer);
      }
    }
    this.currentJob = null;
    if (this.workerBridge && !this.shutdownRequested && this.workerState === 'Exporting') {
      this.workerState = 'Ready';
    }
    this.broadcast();
  }

  /**
   * Synchronously clear idle timers & request cancellation, then asynchronously await
   * drain completion and tear down the single persistent worker Bridge cleanly on exit.
   */
  shutdown(): Promise<void> {
    this.shutdownRequested = true;
    this.bumpIdleGeneration();
    if (this.workerState !== 'Closed') {
      this.workerState = 'Draining';
    }
    this.cancelAll();
    while (this.bgQueue.length > 0) {
      const pending = this.bgQueue.shift()!;
      pending.reject(Object.assign(new Error('SDK operation cancelled'), { code: 'Cancelled' }));
    }
    return (async () => {
      if (this.pumpPromise) {
        try {
          await this.pumpPromise;
        } catch {
          // Pump cleanup error handled.
        }
      }
      const bridge = this.workerBridge;
      this.workerBridge = null;
      if (bridge) {
        try {
          await bridge.close();
        } catch (err) {
          console.error('Export worker close failed on shutdown:', err);
        }
      }
      this.workerState = 'Closed';
    })();
  }
}

export const exportQueue = new BackgroundExportQueue();
