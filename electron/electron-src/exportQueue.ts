import { BrowserWindow } from 'electron';
import fs from 'node:fs';
import path from 'node:path';
import { createBridgeInstance, type NativeAddon } from './nativeBridge';

export interface ExportJobInput {
  photoPath: string;
  outDir: string;
  format: 'jpg' | 'png' | 'tiff';
  quality: number;
  paramsJson: string;
  curvesJson: string | null;
  localCurvesJson: string | null;
  dcpProfilePath: string | null;
  customMasksDocJson: string | null;
  customMasksCropJson: string | null;
  manualLiquify: string | null;
  manualRepair: string | null;
}

export interface ExportQueueItem {
  id: string;
  photoPath: string;
  fileName: string;
  outDir: string;
  outPath: string;
  format: 'jpg' | 'png' | 'tiff';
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

const STAGE_LABELS: Record<string, string> = {
  prepare: '准备显影参数',
  render: '全分辨率渲染',
  finish: '局部精修合成',
  encode: '编码写入文件',
  ready: '导出完成',
};

const IDLE_CLOSE_MS = 20_000;
const MAX_HISTORY_ITEMS = 60;

function resolveUniqueOutPath(
  outDir: string,
  photoPath: string,
  format: 'jpg' | 'png' | 'tiff',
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
  private running = false;
  private currentJob: InternalJob | null = null;
  private exportBridge: InstanceType<NativeAddon['PixelMasterBridge']> | null = null;
  private lastLoadedPhotoPath: string | null = null;
  private idleTimer: ReturnType<typeof setTimeout> | null = null;
  private seqCounter = 1;
  private batchStats = { succeeded: 0, failed: 0, canceled: 0, lastOutDir: null as string | null };

  private ensureExportBridge() {
    if (this.idleTimer) {
      clearTimeout(this.idleTimer);
      this.idleTimer = null;
    }
    if (!this.exportBridge) {
      this.exportBridge = createBridgeInstance();
      this.lastLoadedPhotoPath = null;
    }
    return this.exportBridge;
  }

  private scheduleIdleClose() {
    if (this.idleTimer) clearTimeout(this.idleTimer);
    this.idleTimer = setTimeout(() => {
      this.idleTimer = null;
      if (!this.running && this.exportBridge) {
        const b = this.exportBridge;
        this.exportBridge = null;
        this.lastLoadedPhotoPath = null;
        void b.close().catch(() => {});
      }
    }, IDLE_CLOSE_MS);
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
    return { items, activeCount, doneCount, errorCount, batchCompleted };
  }

  private broadcast(batchCompleted: ExportQueueSnapshot['batchCompleted'] = null) {
    const snapshot = this.getSnapshot(batchCompleted);
    for (const win of BrowserWindow.getAllWindows()) {
      if (!win.isDestroyed()) {
        win.webContents.send('pm:export:event', snapshot);
      }
    }
  }

  enqueue(inputs: ExportJobInput[]): ExportQueueSnapshot {
    const reserved = new Set<string>();
    for (const j of this.jobs) {
      if (j.item.status === 'queued' || j.item.status === 'running') {
        const key = process.platform === 'win32' ? j.item.outPath.toLowerCase() : j.item.outPath;
        reserved.add(key);
      }
    }

    const hadActive = this.jobs.some(
      (j) => j.item.status === 'queued' || j.item.status === 'running',
    );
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

    // Put newest queued jobs at the top for visibility while preserving FIFO execution order
    this.jobs = [...added, ...this.jobs];
    this.trimHistory();
    this.broadcast();
    void this.drain();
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
      this.exportBridge?.cancel();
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
    this.exportBridge?.cancel();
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
    // Execute queued jobs in FIFO order (oldest createdAt / lowest seq first)
    for (let i = this.jobs.length - 1; i >= 0; i -= 1) {
      const job = this.jobs[i];
      if (job.item.status === 'queued' && !job.canceled) {
        return job;
      }
    }
    return null;
  }

  private async drain() {
    if (this.running) return;
    this.running = true;
    try {
      while (true) {
        const job = this.pickNextQueued();
        if (!job) break;
        await this.runJob(job);
      }
    } finally {
      this.running = false;
      this.currentJob = null;
      this.scheduleIdleClose();
      if (
        this.batchStats.succeeded > 0 ||
        this.batchStats.failed > 0 ||
        this.batchStats.canceled > 0
      ) {
        const summary = { ...this.batchStats };
        this.batchStats = { succeeded: 0, failed: 0, canceled: 0, lastOutDir: null };
        this.broadcast(summary);
      } else {
        this.broadcast();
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

    let pollTimer: ReturnType<typeof setInterval> | null = null;
    try {
      const bridge = this.ensureExportBridge();
      bridge.resetCancellation();
      bridge.clearProgress();

      let lastSeq = 0;
      pollTimer = setInterval(() => {
        if (!this.exportBridge || job.item.status !== 'running') return;
        const p = this.exportBridge.getProgress();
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

      if (this.lastLoadedPhotoPath !== job.input.photoPath) {
        await bridge.loadPhoto(job.input.photoPath);
        this.lastLoadedPhotoPath = job.input.photoPath;
      }
      if (job.canceled) {
        throw new Error('SDK operation cancelled');
      }

      if (job.input.customMasksDocJson) {
        await bridge
          .applyCustomMasks(job.input.customMasksDocJson, job.input.customMasksCropJson)
          .catch(() => {});
      }
      await bridge
        .liquifyCommand(JSON.stringify({ action: 'importState', state: job.input.manualLiquify ?? null }))
        .catch(() => {});
      await bridge
        .repairCommand(JSON.stringify({ action: 'importState', state: job.input.manualRepair ?? null }))
        .catch(() => {});

      if (job.canceled) {
        throw new Error('SDK operation cancelled');
      }

      job.item.progress = Math.max(job.item.progress, 0.12);
      job.item.stage = '全分辨率渲染';
      job.item.detail = '正在渲染成片...';
      this.broadcast();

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
    } catch (err) {
      const msg = String(err);
      if (job.canceled || msg.toLowerCase().includes('cancelled')) {
        job.item.status = 'canceled';
        job.item.stage = '已取消';
        job.item.detail = '已取消导出';
        this.batchStats.canceled += 1;
      } else {
        job.item.status = 'error';
        job.item.stage = '导出失败';
        job.item.detail = msg.replace(/^Error:\s*/i, '');
        this.batchStats.failed += 1;
      }
    } finally {
      if (pollTimer) clearInterval(pollTimer);
      this.currentJob = null;
      this.broadcast();
    }
  }

  shutdown() {
    if (this.idleTimer) {
      clearTimeout(this.idleTimer);
      this.idleTimer = null;
    }
    this.exportBridge?.cancel();
    if (this.exportBridge) {
      const b = this.exportBridge;
      this.exportBridge = null;
      void b.close().catch(() => {});
    }
  }
}

export const exportQueue = new BackgroundExportQueue();
