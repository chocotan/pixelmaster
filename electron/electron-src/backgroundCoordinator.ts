import type { SyncPrebakeTargetInput, SyncPrebakeRequest, PrepareProjectRequest } from "../shared/tasks";
import type { PrepProgressSnapshot, SyncPrebakeSnapshot } from '../shared/tasks';

export interface SyncPlanResult {
  kind: 'fastPalette' | 'fullPortrait';
  needsAnalysis: boolean;
  activeStageCount: number;
  heavyGpuConcurrency: number;
}

export interface BackgroundWorkerPort {
  planSyncPrebake: (
    paramsJson: string,
    curvesJson: string | null,
    localCurvesJson: string | null,
    dcpProfilePath: string | null,
    hasCustomMasks: boolean,
    hasManualTools: boolean,
  ) => Promise<SyncPlanResult>;
  prebakeTargetPhoto: (
    photoPath: string,
    paramsJson: string,
    curvesJson: string | null,
    localCurvesJson: string | null,
    dcpProfilePath: string | null,
    customMaskDigestHex: string | null,
    targetEpoch: number,
    hasAuxiliaryState?: boolean,
  ) => Promise<boolean>;
  prepareSinglePhoto: (
    photoPath: string,
    includeAnalysis: boolean,
    projectEpoch: number,
    targetEpoch: number,
  ) => Promise<boolean>;
  loadProjectPrepState: (
    projectEpoch: number,
    photoPath: string,
  ) => Promise<{ targetEpoch: number; stateJson: string } | null>;
  isForegroundBusy?: () => boolean;
}

type VoidListener<T> = (snapshot: T) => void;

// A replacement at the same cache epoch must also supersede an in-flight plan.
interface TargetGeneration { epoch: number }
interface SyncJob {
  generation: TargetGeneration;
  target: SyncPrebakeTargetInput;
  mode: SyncPlanResult['kind'];
  completed?: boolean;
}

function prepProgress(projectEpoch: number, total = 0): PrepProgressSnapshot {
  return { projectEpoch, running: total > 0, total, completed: 0, skipped: 0, failed: 0, currentPhoto: null };
}

function isPrepared(stateJson: string, includeAnalysis: boolean): boolean {
  const state = JSON.parse(stateJson) as {
    rawReady?: boolean;
    thumbReady?: boolean;
    analysisReady?: boolean;
  };
  return Boolean(state.rawReady && state.thumbReady && (!includeAnalysis || state.analysisReady));
}

function delay(ms: number) {
  return new Promise<void>((resolve) => setTimeout(resolve, ms));
}

/**
 * Coordinates background `SyncPrebake` (`fastPalette` vs serial `fullPortrait` capped at
 * `heavy_gpu_concurrency=1`) and resumable `"准备整个项目"` project preparation while
 * guarding commits by `(projectEpoch, targetEpoch)` and yielding to foreground P0 / exports.
 */
export class BackgroundCoordinator {
  private readonly port: BackgroundWorkerPort;
  private projectEpoch = 1;
  private readonly targets = new Map<string, TargetGeneration>();
  private syncQueue: SyncJob[] = [];
  private pumping = false;
  private activeSync: SyncJob | null = null;
  private syncCompleted = 0;
  private prep = prepProgress(this.projectEpoch);

  private readonly syncListeners = new Set<VoidListener<SyncPrebakeSnapshot>>();
  private readonly prepListeners = new Set<VoidListener<PrepProgressSnapshot>>();

  constructor(port: BackgroundWorkerPort) {
    this.port = port;
  }

  onSyncEvent(listener: VoidListener<SyncPrebakeSnapshot>): () => void {
    this.syncListeners.add(listener);
    return () => this.syncListeners.delete(listener);
  }

  onPrepEvent(listener: VoidListener<PrepProgressSnapshot>): () => void {
    this.prepListeners.add(listener);
    return () => this.prepListeners.delete(listener);
  }

  private getTargetEpoch(photoPath: string): number {
    return this.targets.get(photoPath)?.epoch ?? 1;
  }

  private isCurrent(job: SyncJob): boolean {
    return this.targets.get(job.target.photoPath) === job.generation;
  }

  private discardSuperseded() {
    this.syncQueue = this.syncQueue.filter((job) => this.isCurrent(job));
    if (this.activeSync && !this.isCurrent(this.activeSync)) this.activeSync = null;
    if (!this.activeSync && !this.syncQueue.length) this.syncCompleted = 0;
  }

  invalidateTargets(photoPaths: string[]): number {
    for (const path of photoPaths) {
      this.targets.set(path, { epoch: this.getTargetEpoch(path) + 1 });
    }
    this.discardSuperseded();
    this.emitSync();
    return photoPaths.length;
  }

  private advanceProject(epoch: number) {
    if (epoch <= this.projectEpoch) return;
    this.projectEpoch = epoch;
    this.targets.clear();
    this.discardSuperseded();
    this.prep = prepProgress(epoch);
    this.emitPrep();
    this.emitSync();
  }

  invalidateProject(): number {
    this.advanceProject(this.projectEpoch + 1);
    return this.projectEpoch;
  }

  getSyncSnapshot(): SyncPrebakeSnapshot {
    const current = this.activeSync ?? this.syncQueue[0];
    return {
      projectEpoch: this.projectEpoch,
      running: Boolean(current),
      mode: current?.mode ?? 'idle',
      total: this.syncCompleted + this.syncQueue.length + (this.activeSync ? 1 : 0),
      completed: this.syncCompleted + (this.activeSync?.completed ? 1 : 0),
    };
  }

  getPrepSnapshot(): PrepProgressSnapshot {
    return { ...this.prep };
  }

  async enqueueSyncPrebake(req: SyncPrebakeRequest): Promise<SyncPrebakeSnapshot> {
    if (!req.targets.length || req.projectEpoch < this.projectEpoch) return this.getSyncSnapshot();
    this.advanceProject(req.projectEpoch);
    const pending = [];
    for (const target of req.targets) {
      if (target.targetEpoch < this.getTargetEpoch(target.photoPath)) continue;
      const generation = { epoch: target.targetEpoch };
      this.targets.set(target.photoPath, generation);
      pending.push({
        generation,
        target: {
          ...target,
          hasAuxiliaryState: target.hasAuxiliaryState || req.hasManualTools || req.hasCustomMasks,
        },
      });
    }
    if (!pending.length) return this.getSyncSnapshot();
    this.discardSuperseded();
    this.emitSync();
    const plan = await this.port.planSyncPrebake(
      req.sourceParamsJson,
      req.sourceCurvesJson,
      req.sourceLocalCurvesJson,
      req.sourceDcpProfilePath,
      req.hasCustomMasks,
      req.hasManualTools,
    );
    const jobs = pending.map((entry) => ({ ...entry, mode: plan.kind })).filter((job) => this.isCurrent(job));
    if (jobs.length) {
      this.syncQueue.push(...jobs);
      this.emitSync();
      void this.pumpSyncQueue();
    }
    return this.getSyncSnapshot();
  }

  private async pumpSyncQueue(): Promise<void> {
    if (this.pumping) return;
    this.pumping = true;
    try {
      while (this.syncQueue.length > 0) {
        if (this.port.isForegroundBusy?.()) {
          await delay(80);
          continue;
        }
        const job = this.syncQueue.shift()!;
        this.activeSync = job;
        try {
          await this.port.prebakeTargetPhoto(
            job.target.photoPath,
            job.target.paramsJson,
            job.target.curvesJson,
            job.target.localCurvesJson,
            job.target.dcpProfilePath,
            job.target.customMaskDigestHex ?? null,
            job.generation.epoch,
            job.target.hasAuxiliaryState ?? false,
          );
          job.completed = true;
        } catch {
          // Non-fatal background prebake error (e.g. cancelled on P0 preemption or source changed).
        }
        if (this.activeSync !== job) continue;
        this.emitSync();
        await delay(job.mode === 'fastPalette' ? 5 : 20);
        if (this.activeSync !== job) continue;
        this.activeSync = null;
        if (job.completed) this.syncCompleted++;
        if (!this.syncQueue.length) {
          this.syncCompleted = 0;
          this.emitSync();
        }
      }
    } finally {
      this.pumping = false;
    }
  }

  async startPrepareProject(req: PrepareProjectRequest): Promise<PrepProgressSnapshot> {
    if (req.projectEpoch < this.projectEpoch) return this.getPrepSnapshot();
    this.advanceProject(req.projectEpoch);
    const run = prepProgress(req.projectEpoch, req.photoPaths.length);
    this.prep = run;
    this.emitPrep();
    if (run.running) void this.runPrepareProjectLoop(req, run);
    return this.getPrepSnapshot();
  }

  cancelPrepareProject(): PrepProgressSnapshot {
    this.prep = { ...this.prep, running: false, currentPhoto: null };
    this.emitPrep();
    return this.getPrepSnapshot();
  }

  private async runPrepareProjectLoop(req: PrepareProjectRequest, run: PrepProgressSnapshot): Promise<void> {
    // The progress object is the run identity, even for restarts in the same project epoch.
    try {
      for (const photoPath of req.photoPaths) {
        while (this.prep === run && this.port.isForegroundBusy?.()) await delay(80);
        if (this.prep !== run) return;
        run.currentPhoto = photoPath;
        this.emitPrep();
        if (this.prep !== run) return;
        const targetEpoch = this.getTargetEpoch(photoPath);
        const current = () => this.prep === run && this.getTargetEpoch(photoPath) === targetEpoch;
        let skipped = false;
        let failed = false;
        try {
          const existing = await this.port.loadProjectPrepState(run.projectEpoch, photoPath);
          if (!current()) continue;
          skipped = existing?.targetEpoch === targetEpoch && isPrepared(existing.stateJson, req.includeAnalysis);
          if (!skipped) {
            await this.port.prepareSinglePhoto(photoPath, req.includeAnalysis, run.projectEpoch, targetEpoch);
          }
        } catch {
          failed = true;
        }
        if (!current()) continue;
        if (failed) run.failed++;
        else run.completed++;
        if (skipped) run.skipped++;
        this.emitPrep();
      }
    } finally {
      if (this.prep === run) {
        run.running = false;
        run.currentPhoto = null;
        this.emitPrep();
      }
    }
  }

  private emitSync() {
    const snap = this.getSyncSnapshot();
    for (const l of this.syncListeners) l(snap);
  }

  private emitPrep() {
    const snap = this.getPrepSnapshot();
    for (const l of this.prepListeners) l(snap);
  }
}
