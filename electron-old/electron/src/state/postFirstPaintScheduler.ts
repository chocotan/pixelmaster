export interface PostFirstPaintCallbacks {
  onWindowAndThumbsReady: (photoPath: string) => void;
  onStartupPrewarmIdle?: (photoPath: string) => void;
}

export interface PostFirstPaintConfig {
  rawWindowDelayMs?: number;
  startupWarmupDelayMs?: number;
}

/**
 * Schedules the caller's RAW window once per photo and optional idle model warmup,
 * strictly after the active photo finishes its first settled paint so startup & first-open
 * edits never compete for CPU/GPU/I/O.
 */
export class PostFirstPaintScheduler {
  private readonly rawWindowDelayMs: number;
  private readonly startupWarmupDelayMs: number;
  private readonly callbacks: PostFirstPaintCallbacks;

  private windowTimer: ReturnType<typeof setTimeout> | null = null;
  private warmupTimer: ReturnType<typeof setTimeout> | null = null;
  private activeEpoch = -1;
  private settledPath: string | null = null;
  private windowSent = false;
  private warmupSentOnce = false;
  private interactivePaused = false;

  constructor(callbacks: PostFirstPaintCallbacks, config: PostFirstPaintConfig = {}) {
    this.callbacks = callbacks;
    this.rawWindowDelayMs = config.rawWindowDelayMs ?? 500;
    this.startupWarmupDelayMs = config.startupWarmupDelayMs ?? 2000;
  }

  setInteractivePaused(paused: boolean): void {
    this.interactivePaused = paused;
    if (paused) {
      this.clearTimers();
    } else if (this.settledPath) {
      this.onFirstPaintSettled(this.activeEpoch, this.settledPath);
    }
  }

  onPhotoChanged(epoch: number): void {
    this.activeEpoch = epoch;
    this.settledPath = null;
    this.windowSent = false;
    this.clearTimers();
  }

  onFirstPaintSettled(epoch: number, photoPath: string): void {
    if (epoch !== this.activeEpoch) return;
    this.settledPath = photoPath;
    if (this.interactivePaused) return;
    if (!this.windowSent && this.windowTimer === null) this.windowTimer = setTimeout(() => {
      this.windowTimer = null;
      if (epoch !== this.activeEpoch || this.interactivePaused) return;
      this.windowSent = true;
      this.callbacks.onWindowAndThumbsReady(photoPath);
    }, this.rawWindowDelayMs);

    const prewarm = this.callbacks.onStartupPrewarmIdle;
    if (prewarm && !this.warmupSentOnce && this.warmupTimer === null) {
      this.warmupTimer = setTimeout(() => {
        if (epoch !== this.activeEpoch || this.interactivePaused || this.warmupSentOnce) return;
        this.warmupSentOnce = true;
        prewarm(photoPath);
      }, this.startupWarmupDelayMs);
    }
  }

  dispose(): void {
    this.settledPath = null;
    this.clearTimers();
  }

  private cancelWarmupTimer(): void {
    if (this.warmupTimer !== null) {
      clearTimeout(this.warmupTimer);
      this.warmupTimer = null;
    }
  }

  private clearTimers(): void {
    if (this.windowTimer !== null) {
      clearTimeout(this.windowTimer);
      this.windowTimer = null;
    }
    this.cancelWarmupTimer();
  }
}
