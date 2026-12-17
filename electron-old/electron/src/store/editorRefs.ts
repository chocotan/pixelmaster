/**
 * Non-reactive runtime coordination handles shared across editor hooks
 * (epoch counters, timers, and lazily-bound callbacks).
 * Centralizing these eliminates passing 10+ MutableRefObjects through App.tsx.
 */
export const editorRefs = {
  /** Monotonic photo-selection epoch; stale async IPC completions check `epoch === editorRefs.photoEpoch`. */
  photoEpoch: 0,
  /** Last epoch for which native `loadPhoto` has completed. */
  nativeReadyEpoch: 0,
  /** Debounce timer for DCP camera profile amount slider. */
  dcpAmountTimer: null as number | null,
  /** Monotonic sequence counter for hover mask preview cancellation. */
  hoverPreviewSeq: 0,
  /** Late-bound callback to trigger AI analysis from mask/portrait interactions. */
  runAiAnalysis: null as ((force?: boolean) => Promise<void>) | null,
};
