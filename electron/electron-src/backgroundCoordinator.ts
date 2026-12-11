export interface SyncPrebakeTargetInput {
  photoPath: string;
  targetEpoch: number;
  paramsJson: string;
  curvesJson: string | null;
  localCurvesJson: string | null;
  dcpProfilePath: string | null;
  customMaskDigestHex?: string | null;
  hasAuxiliaryState?: boolean;
}

export interface SyncPrebakeRequest {
  projectEpoch: number;
  sourceParamsJson: string;
  sourceCurvesJson: string | null;
  sourceLocalCurvesJson: string | null;
  sourceDcpProfilePath: string | null;
  hasCustomMasks: boolean;
  hasManualTools: boolean;
  targets: SyncPrebakeTargetInput[];
}

export interface PrepareProjectRequest {
  projectEpoch: number;
  photoPaths: string[];
  includeAnalysis: boolean;
}

export interface PrepProgressSnapshot {
  projectEpoch: number;
  running: boolean;
  total: number;
  completed: number;
  skipped: number;
  failed: number;
  currentPhoto: string | null;
}

export interface SyncPrebakeSnapshot {
  projectEpoch: number;
  running: boolean;
  mode: 'idle' | 'fastPalette' | 'fullPortrait';
  total: number;
  completed: number;
}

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

/**
 * Coordinates background `SyncPrebake` (`fastPalette` vs serial `fullPortrait` capped at
 * `heavy_gpu_concurrency=1`) and resumable `"准备整个项目"` project preparation while
 * guarding commits by `(projectEpoch, targetEpoch)` and yielding to foreground P0 / exports.
 */
export class BackgroundCoordinator {
  private readonly port: BackgroundWorkerPort;
  private projectEpoch = 1;
  private readonly targetEpochs = new Map<string, number>();

  private syncQueue: Array<{
    projectEpoch: number;
    targetEpoch: number;
    mode: 'fastPalette' | 'fullPortrait';
    target: SyncPrebakeTargetInput;
  }> = [];
  private syncRunning = false;
  private syncMode: SyncPrebakeSnapshot['mode'] = 'idle';
  private syncTotal = 0;
  private syncCompleted = 0;

  private prepRunning = false;
  private prepCancelRequested = false;
  private prepTotal = 0;
  private prepCompleted = 0;
  private prepSkipped = 0;
  private prepFailed = 0;
  private prepCurrent: string | null = null;
  private prepProjectEpoch = 1;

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

  getTargetEpoch(photoPath: string): number {
    return this.targetEpochs.get(photoPath) ?? 1;
  }

  invalidateTargets(photoPaths: string[]): number {
    let bumped = 0;
    for (const p of photoPaths) {
      const next = this.getTargetEpoch(p) + 1;
      this.targetEpochs.set(p, next);
      this.syncQueue = this.syncQueue.filter((item) => item.target.photoPath !== p);
      bumped += 1;
    }
    this.emitSync();
    return bumped;
  }

  invalidateProject(): number {
    this.projectEpoch += 1;
    this.syncQueue = [];
    this.prepCancelRequested = true;
    this.emitSync();
    return this.projectEpoch;
  }

  getSyncSnapshot(): SyncPrebakeSnapshot {
    return {
      projectEpoch: this.projectEpoch,
      running: this.syncRunning,
      mode: this.syncMode,
      total: this.syncTotal,
      completed: this.syncCompleted,
    };
  }

  getPrepSnapshot(): PrepProgressSnapshot {
    return {
      projectEpoch: this.prepProjectEpoch,
      running: this.prepRunning,
      total: this.prepTotal,
      completed: this.prepCompleted,
      skipped: this.prepSkipped,
      failed: this.prepFailed,
      currentPhoto: this.prepCurrent,
    };
  }

  async enqueueSyncPrebake(req: SyncPrebakeRequest): Promise<SyncPrebakeSnapshot> {
    if (!req.targets.length) {
      return this.getSyncSnapshot();
    }
    const plan = await this.port.planSyncPrebake(
      req.sourceParamsJson,
      req.sourceCurvesJson,
      req.sourceLocalCurvesJson,
      req.sourceDcpProfilePath,
      req.hasCustomMasks,
      req.hasManualTools,
    );
    const activeProjectEpoch = Math.max(this.projectEpoch, req.projectEpoch);
    this.projectEpoch = activeProjectEpoch;

    // Supersede queued items for incoming targets cleanly before enqueueing new epoch targets.
    const incomingPaths = new Set(req.targets.map((t) => t.photoPath));
    this.syncQueue = this.syncQueue.filter((item) => !incomingPaths.has(item.target.photoPath));

    for (const target of req.targets) {
      const nextEpoch = Math.max(this.getTargetEpoch(target.photoPath), target.targetEpoch);
      this.targetEpochs.set(target.photoPath, nextEpoch);
      this.syncQueue.push({
        projectEpoch: activeProjectEpoch,
        targetEpoch: nextEpoch,
        mode: plan.kind,
        target: { ...target, hasAuxiliaryState: target.hasAuxiliaryState || req.hasManualTools || req.hasCustomMasks },
      });
    }
    this.syncMode = plan.kind;
    this.syncTotal = this.syncCompleted + this.syncQueue.length;
    this.emitSync();
    void this.pumpSyncQueue();
    return this.getSyncSnapshot();
  }

  private async pumpSyncQueue(): Promise<void> {
    if (this.syncRunning) return;
    this.syncRunning = true;
    this.emitSync();
    try {
      while (this.syncQueue.length > 0) {
        if (this.port.isForegroundBusy?.()) {
          await new Promise((r) => setTimeout(r, 80));
          continue;
        }
        const job = this.syncQueue.shift()!;
        if (
          job.projectEpoch !== this.projectEpoch ||
          job.targetEpoch !== this.getTargetEpoch(job.target.photoPath)
        ) {
          continue;
        }
        try {
          await this.port.prebakeTargetPhoto(
            job.target.photoPath,
            job.target.paramsJson,
            job.target.curvesJson,
            job.target.localCurvesJson,
            job.target.dcpProfilePath,
            job.target.customMaskDigestHex ?? null,
            job.targetEpoch,
            job.target.hasAuxiliaryState ?? false,
          );
          if (
            job.projectEpoch === this.projectEpoch &&
            job.targetEpoch === this.getTargetEpoch(job.target.photoPath)
          ) {
            this.syncCompleted += 1;
          }
        } catch {
          // Non-fatal background prebake error (e.g. cancelled on P0 preemption or source changed).
        }
        this.emitSync();
        await new Promise((r) => setTimeout(r, job.mode === 'fastPalette' ? 5 : 20));
      }
    } finally {
      this.syncRunning = false;
      if (this.syncQueue.length === 0) {
        this.syncMode = 'idle';
        this.syncTotal = 0;
        this.syncCompleted = 0;
      }
      this.emitSync();
    }
  }

  async startPrepareProject(req: PrepareProjectRequest): Promise<PrepProgressSnapshot> {
    if (this.prepRunning) {
      this.prepCancelRequested = true;
    }
    this.prepCancelRequested = false;
    this.prepRunning = true;
    this.prepProjectEpoch = req.projectEpoch;
    this.prepTotal = req.photoPaths.length;
    this.prepCompleted = 0;
    this.prepSkipped = 0;
    this.prepFailed = 0;
    this.prepCurrent = null;
    this.emitPrep();

    void this.runPrepareProjectLoop(req);
    return this.getPrepSnapshot();
  }

  cancelPrepareProject(): PrepProgressSnapshot {
    this.prepCancelRequested = true;
    this.prepRunning = false;
    this.prepCurrent = null;
    this.emitPrep();
    return this.getPrepSnapshot();
  }

  private async runPrepareProjectLoop(req: PrepareProjectRequest): Promise<void> {
    try {
      for (const photoPath of req.photoPaths) {
        if (this.prepCancelRequested || req.projectEpoch !== this.prepProjectEpoch) {
          break;
        }
        while (this.port.isForegroundBusy?.()) {
          if (this.prepCancelRequested) break;
          await new Promise((r) => setTimeout(r, 80));
        }
        if (this.prepCancelRequested) break;

        this.prepCurrent = photoPath;
        this.emitPrep();

        try {
          const targetEpoch = this.getTargetEpoch(photoPath);
          const existing = await this.port.loadProjectPrepState(req.projectEpoch, photoPath);
          if (existing && existing.targetEpoch === targetEpoch) {
            const parsed = JSON.parse(existing.stateJson) as {
              rawReady?: boolean;
              thumbReady?: boolean;
              analysisReady?: boolean;
            };
            const complete =
              Boolean(parsed.rawReady) &&
              Boolean(parsed.thumbReady) &&
              (!req.includeAnalysis || Boolean(parsed.analysisReady));
            if (complete) {
              this.prepSkipped += 1;
              this.prepCompleted += 1;
              this.emitPrep();
              continue;
            }
          }
          await this.port.prepareSinglePhoto(
            photoPath,
            req.includeAnalysis,
            req.projectEpoch,
            targetEpoch,
          );
          this.prepCompleted += 1;
        } catch {
          this.prepFailed += 1;
        }
        this.emitPrep();
      }
    } finally {
      this.prepRunning = false;
      this.prepCurrent = null;
      this.emitPrep();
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
