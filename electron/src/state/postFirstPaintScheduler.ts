export interface PostFirstPaintCallbacks {
  onWindowAndThumbsReady: (photoPath: string) => void;
  onStartupPrewarmIdle: (photoPath: string) => void;
}

export interface PostFirstPaintConfig {
  rawWindowDelayMs?: number;
  startupWarmupDelayMs?: number;
}

/**
 * Pure state machine scheduling background RAW `±15 / ±4` predecode + `VisibleIds`
 * thumbnails (`500ms` post-first-paint) and speculative ORT model warmup (`2000ms` idle),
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
      this.cancelWarmupTimer();
    }
  }

  onPhotoChanged(epoch: number): void {
    this.activeEpoch = epoch;
    this.clearTimers();
  }

  onFirstPaintSettled(epoch: number, photoPath: string): void {
    if (epoch !== this.activeEpoch) return;
    this.clearTimers();

    this.windowTimer = setTimeout(() => {
      if (epoch !== this.activeEpoch || this.interactivePaused) return;
      this.callbacks.onWindowAndThumbsReady(photoPath);
    }, this.rawWindowDelayMs);

    if (!this.warmupSentOnce) {
      this.warmupTimer = setTimeout(() => {
        if (epoch !== this.activeEpoch || this.interactivePaused || this.warmupSentOnce) return;
        this.warmupSentOnce = true;
        this.callbacks.onStartupPrewarmIdle(photoPath);
      }, this.startupWarmupDelayMs);
    }
  }

  dispose(): void {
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
