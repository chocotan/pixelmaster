import { BrowserWindow } from 'electron';
import type { ExportJobInput } from '../shared/exportTypes';
import type { ExportQueueSnapshot as QueueSnapshot } from '../shared/tasks';
import { createExportJobs, isActive, runExportJob, type ExportJob } from './exportJob';
import { cancellationError, ExportWorker, type WorkerBridge, type WorkerBridgeState } from './exportWorker';

export type { ExportJobInput } from '../shared/exportTypes';
export type { WorkerBridge } from './exportWorker';

export interface ExportQueueSnapshot extends QueueSnapshot {
  items: ExportJob['item'][];
  workerState: WorkerBridgeState;
}

type Batch = NonNullable<QueueSnapshot['batchCompleted']>;
interface BackgroundTask {
  run: () => Promise<void>;
  reject: (reason: unknown) => void;
}

const MAX_HISTORY_ITEMS = 60;

class BackgroundExportQueue {
  private readonly worker = new ExportWorker();
  private jobs: ExportJob[] = [];
  private readonly bgQueue: BackgroundTask[] = [];
  private pumpPromise: Promise<void> | null = null;
  private shutdownPromise?: Promise<void>;
  private readonly batches: Batch[] = [];

  getWorkerState(): WorkerBridgeState {
    return this.worker.state;
  }

  hasPendingExportWork(): boolean {
    return this.jobs.some(({ item }) => isActive(item));
  }

  getSnapshot(batchCompleted: Batch | null = null): ExportQueueSnapshot {
    const items = this.jobs.map(({ item }) => ({ ...item }));
    const batch = this.batches[0] ?? batchCompleted ?? this.jobs[0]?.batch;
    return {
      items,
      activeCount: items.filter(isActive).length,
      doneCount: batch?.succeeded ?? 0,
      errorCount: batch?.failed ?? 0,
      workerState: this.getWorkerState(),
      batchCompleted,
    };
  }

  private broadcast(batchCompleted: Batch | null = null) {
    const snapshot = this.getSnapshot(batchCompleted);
    for (const win of BrowserWindow.getAllWindows()) {
      if (!win.isDestroyed()) win.webContents.send('pm:export:event', snapshot);
    }
    return snapshot;
  }

  runBackgroundWorkerTask<T>(fn: (bridge: WorkerBridge) => Promise<T>): Promise<T> {
    if (this.worker.stopping) return Promise.reject(cancellationError());
    this.worker.wake();
    return new Promise<T>((resolve, reject) => {
      this.bgQueue.push({
        run: () => this.worker.run('Preparing', fn).then(resolve, reject),
        reject,
      });
      this.kickPump();
    });
  }

  enqueue(inputs: ExportJobInput[]): ExportQueueSnapshot {
    if (this.worker.stopping) throw cancellationError();
    const added = createExportJobs(inputs, this.jobs);
    if (!added.length) return this.getSnapshot();
    this.worker.wake();
    this.batches.push(added[0].batch);
    // Display newest first, execute from the tail in FIFO order.
    this.jobs = [...added.reverse(), ...this.jobs];
    if (this.jobs.length > MAX_HISTORY_ITEMS) {
      const active = this.jobs.filter(({ item }) => isActive(item));
      const finished = this.jobs.filter(({ item }) => !isActive(item));
      this.jobs = [...active, ...finished.slice(0, Math.max(0, MAX_HISTORY_ITEMS - active.length))];
    }
    if (this.worker.state === 'Preparing') this.worker.cancel();
    this.broadcast();
    this.kickPump();
    return this.getSnapshot();
  }

  private cancelJob(job: ExportJob) {
    if (job.canceled || !isActive(job.item)) return;
    job.canceled = true;
    if (job.item.status === 'queued') {
      job.item.status = 'canceled';
      job.item.stage = '已取消';
      job.item.detail = '已从队列取消';
      job.batch.canceled++;
    } else {
      job.item.stage = '正在取消...';
      job.item.detail = '正在中止渲染...';
      if (!this.worker.stopping) this.worker.cancel();
    }
  }

  cancel(id: string): ExportQueueSnapshot {
    const job = this.jobs.find(({ item }) => item.id === id);
    if (!job) return this.getSnapshot();
    this.cancelJob(job);
    return this.broadcast();
  }

  cancelAll(): ExportQueueSnapshot {
    for (const job of this.jobs) this.cancelJob(job);
    if (this.worker.state === 'Preparing') this.worker.cancel();
    return this.broadcast();
  }

  clearFinished(): ExportQueueSnapshot {
    this.jobs = this.jobs.filter(({ item }) => isActive(item));
    return this.broadcast();
  }

  private pickNextQueued(before = this.jobs.length): ExportJob | undefined {
    for (let i = before - 1; i >= 0; i--) {
      if (this.jobs[i].item.status === 'queued') return this.jobs[i];
    }
  }

  private kickPump() {
    if (this.pumpPromise || this.worker.stopping) return;
    this.pumpPromise = this.drain().finally(() => {
      this.pumpPromise = null;
      if (this.batches.length || this.bgQueue.length) this.kickPump();
    });
  }

  private async drain() {
    // Select only after trim completes: exports may have arrived while waiting.
    if (this.worker.trimming) await this.worker.trimming;
    while (!this.worker.stopping) {
      const job = this.pickNextQueued();
      if (job && job.batch === this.batches[0]) {
        const next = this.pickNextQueued(this.jobs.indexOf(job));
        await runExportJob(job, this.worker, next?.input.photoPath, () => this.broadcast(), () => this.jobs);
        const { batch } = job;
        if (job.item.status === 'done') {
          batch.succeeded++;
          batch.lastOutDir = job.item.outDir;
        } else if (job.item.status === 'canceled') {
          batch.canceled++;
        } else {
          batch.failed++;
        }
        this.broadcast();
        continue;
      }

      // Retain a summary even when every queued item was canceled and cleared.
      const completed = this.batches.shift() ?? null;
      if (!this.batches.length && !this.bgQueue.length) {
        await this.worker.idle();
        this.broadcast(completed);
        return;
      }
      if (completed) {
        this.broadcast(completed);
        continue;
      }
      await this.bgQueue.shift()!.run();
    }
  }

  shutdown(): Promise<void> {
    if (this.shutdownPromise) return this.shutdownPromise;
    this.worker.beginShutdown();
    this.cancelAll();
    for (const task of this.bgQueue.splice(0)) task.reject(cancellationError());
    this.shutdownPromise = (async () => {
      try {
        await this.pumpPromise;
      } finally {
        await this.worker.close();
      }
    })();
    return this.shutdownPromise;
  }
}

export const exportQueue = new BackgroundExportQueue();
