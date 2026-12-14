import type { MainProcessTiming, RenderVersion } from '../../shared/renderProtocol';
import { logClientEvent } from '../utils/clientLogger';
import { buildRequestChain, type RequestChain } from './requestChain';

export type InteractionTrigger = 'pointer_down' | 'drag_input' | 'pointer_up' | 'click_reset' | 'preset' | 'wheel';
export type TraceTerminalOutcome = 'cancelled' | 'error' | 'stale_discarded';
export interface InteractionTrace {
  traceId: number;
  parentTraceId?: number;
  transactionId?: number;
  nativeTraceId?: number;
  field?: string;
  label?: string;
  trigger: InteractionTrigger;
  tClickMs: number;
  tInputMs?: number;
  tInputEventMs?: number;
  tFirstInputMs?: number;
  tCommitMs?: number;
  tReleaseMs?: number;
  releaseToExactMs?: number;
  viewportSeq?: number;
  viewportRole?: 'after' | 'uncropped';
  tStrategyMs?: number;
  tViewportQueuedMs?: number;
  tViewportDequeuedMs?: number;
  tIpcStartMs?: number;
  tIpcEndMs?: number;
  tReactCommitMs?: number;
  tGlDrawMs?: number;
  tUiPaintMs?: number;
  recipeRevision?: number;
  photoEpoch?: number;
  geometryRevision?: number;
  renderMode?: string;
  viewportExact?: boolean;
  zoomed?: boolean;
  texUploadMs?: number;
  glDrawMs?: number;
  cacheStatus?: string;
  clickToUiMs?: number;
  inputToUiMs?: number;
  inputEventToUiMs?: number;
  inputQueueMs?: number;
  dispatchMs?: number;
  ipcWallMs?: number;
  firstFeedbackMs?: number;
  releaseToCommitMs?: number;
  fullViewportExactMs?: number;
  mainProcess?: MainProcessTiming;
  terminalOutcome?: TraceTerminalOutcome;
  terminalReason?: string;
  timings?: Record<string, unknown>;
  requestChain?: RequestChain;
}

export interface EditTransaction {
  transactionId: number;
  field?: string;
  label?: string;
  photoEpoch?: number;
  trigger: InteractionTrigger;
  startedAtMs: number;
  firstInputAtMs?: number;
  firstFeedbackAtMs?: number;
  committedAtMs?: number;
  releasedAtMs?: number;
  releasedExactAtMs?: number;
  exactViewportAtMs?: number;
  cancelled: boolean;
  committed: boolean;
  initialValue?: number;
  finalValue?: number;
  lastTraceId?: number;
}

declare global {
  interface Window {
    __pmPerfTraces?: ReadonlyArray<Readonly<InteractionTrace>>;
    __pmPerfLastTrace?: Readonly<InteractionTrace>;
    __pmPerfRequestChains?: ReadonlyArray<Readonly<RequestChain>>;
  }
}

let sequence = 0;
let txSequence = 0;
let activeTransactionId: number | undefined;
let activePhotoEpoch:number|undefined;
let current: InteractionTrace | undefined;
let pointerActive = false;
let pointerStart = 0;
const pending = new Map<number, InteractionTrace>();
const transactions = new Map<number, EditTransaction>();
const visualTraces = new WeakMap<object, number>();
const startObservers = new Set<(trace: Readonly<InteractionTrace>) => void>();
const observers = new Set<(trace: Readonly<InteractionTrace>) => void>();
const pointerObservers = new Set<(active: boolean) => void>();

function trimMap<K, V>(map: Map<K, V>, limit: number): void {
  while (map.size > limit) map.delete(map.keys().next().value!);
}

/** Coordinates input, asynchronous work and the visual that actually reaches the canvas. */
export function beginInteraction(
  trigger: InteractionTrigger,
  label?: string,
  field?: string,
  transactionId?: number,
): number {
  const now = performance.now();
  if (trigger === 'pointer_down') {
    pointerStart = now;
    setPointerActive(true);
  }
  const clickMs = trigger !== 'pointer_down' && pointerActive ? pointerStart : now;
  const resolvedTxId = transactionId ?? (
    activeTransactionId !== undefined && transactions.get(activeTransactionId)?.field === field
      ? activeTransactionId
      : undefined
  );
  current = {
    traceId: ++sequence,
    transactionId: resolvedTxId,
    trigger,
    label,
    field,
    photoEpoch: activePhotoEpoch,
    tClickMs: clickMs,
  };
  if (trigger === 'drag_input' || trigger === 'pointer_up' || trigger === 'click_reset') current.tInputMs = now;
  pending.set(sequence, current);
  trimMap(pending, 300);
  const tx = resolvedTxId !== undefined ? transactions.get(resolvedTxId) : undefined;
  if (tx) tx.lastTraceId = sequence;
  for (const observer of startObservers) observer(current);
  return sequence;
}

/** Starts an explicit slider/control edit transaction for 1-undo grouping and latency attribution. */
export function beginEdit(
  trigger: InteractionTrigger,
  label?: string,
  field?: string,
  initialValue?: number,
): number {
  const now = performance.now();
  const txId = ++txSequence;
  const tx: EditTransaction = {
    transactionId: txId,
    field,
    label,
    photoEpoch: activePhotoEpoch,
    trigger,
    startedAtMs: now,
    cancelled: false,
    committed: false,
    initialValue,
    finalValue: initialValue,
  };
  transactions.set(txId, tx);
  trimMap(transactions, 200);
  activeTransactionId = txId;
  beginInteraction(trigger, label, field, txId);
  return txId;
}

/** Records a live value update within an existing edit transaction. */
export function updateEdit(
  transactionId: number | undefined,
  value?: number,
  trigger: InteractionTrigger = 'drag_input',
  inputEventMs?: number,
): number {
  const tx = transactionId === undefined ? undefined : transactions.get(transactionId);
  if (!tx || tx.cancelled || tx.committed) {
    const id = beginInteraction(trigger, tx?.label, tx?.field);
    markInteraction(id, { tInputEventMs: inputEventMs });
    return id;
  }
  const now = performance.now();
  if (tx.firstInputAtMs === undefined) tx.firstInputAtMs = inputEventMs ?? now;
  if (value !== undefined) tx.finalValue = value;
  tx.trigger = trigger;
  const id = beginInteraction(trigger, tx.label, tx.field, tx.transactionId);
  markInteraction(id, { tInputEventMs: inputEventMs });
  return id;
}

/** Commits an edit transaction once; repeated calls for the same transaction return undefined. */
export function commitEdit(
  transactionId: number | undefined,
  finalValue?: number,
  trigger: InteractionTrigger = 'pointer_up',
  releasedAtMs?: number,
): number | undefined {
  const tx = transactionId === undefined ? undefined : transactions.get(transactionId);
  if (!tx || tx.cancelled || tx.committed) return undefined;
  const isCurrentTx = activeTransactionId === undefined || activeTransactionId === transactionId;
  const now = performance.now();
  tx.committed = true;
  tx.committedAtMs = now;
  if (trigger === 'pointer_up' && releasedAtMs !== undefined && Number.isFinite(releasedAtMs) &&
      releasedAtMs > 0 && releasedAtMs <= now) {
    tx.releasedAtMs = releasedAtMs;
  }
  if (tx.firstInputAtMs === undefined) tx.firstInputAtMs = tx.startedAtMs;
  if (finalValue !== undefined) tx.finalValue = finalValue;
  tx.trigger = trigger;
  if (activeTransactionId === transactionId) activeTransactionId = undefined;
  if (isCurrentTx) setPointerActive(false);
  return beginInteraction(trigger, tx.label, tx.field, tx.transactionId);
}

/** Cancels an active edit transaction without creating a commit trace. */
export function cancelEdit(
  transactionId: number | undefined,
): { cancelled: boolean; initialValue?: number } {
  const isCurrentTx =
    transactionId !== undefined &&
    (activeTransactionId === undefined || activeTransactionId === transactionId);
  const tx = transactionId === undefined ? undefined : transactions.get(transactionId);
  if (!tx || tx.cancelled || tx.committed) {
    if (isCurrentTx) setPointerActive(false);
    return { cancelled: false };
  }
  tx.cancelled = true;
  if (activeTransactionId === transactionId) activeTransactionId = undefined;
  if (isCurrentTx) setPointerActive(false);
  return { cancelled: true, initialValue: tx.initialValue };
}

export const getEditTransaction = (id: number | undefined): Readonly<EditTransaction> | undefined =>
  id === undefined ? undefined : transactions.get(id);
export const activeEditTransaction = (): Readonly<EditTransaction> | undefined =>
  activeTransactionId === undefined ? undefined : transactions.get(activeTransactionId);

export function setPointerActive(active: boolean): void {
  if (pointerActive === active) return;
  pointerActive = active;
  for (const observer of pointerObservers) observer(active);
}
export const isPointerActive = () => pointerActive;
export const isInteractionActive = () => pointerActive || (current?.trigger==='drag_input' && current.tInputMs!==undefined && performance.now()-current.tInputMs<550);
export const currentInteractionTrigger = () => current?.trigger;
export const currentTraceId = () => current && pending.has(current.traceId) ? current.traceId : undefined;
export const isTracePending = (id:number|undefined) => id!==undefined && pending.has(id);
/** Forks a child render trace linked to current revision context without inheriting stale user-gesture timestamps. */
export function forkRenderTrace(
  renderMode?: string,
  epoch?: number,
  options?: { transactionId?: number; viewportExact?: boolean; inputTraceId?: number },
): number | undefined {
  if (!current || (epoch !== undefined && current.photoEpoch !== undefined && current.photoEpoch !== epoch)) return undefined;
  const txId = options?.transactionId ?? current.transactionId;
  const tx = txId === undefined ? undefined : transactions.get(txId);
  if (tx?.cancelled) return undefined;
  const input = options?.inputTraceId === current.traceId ? current : undefined;
  const now = performance.now();
  const trace: InteractionTrace = {
    traceId: ++sequence,
    parentTraceId: current.traceId,
    transactionId: tx?.transactionId,
    field: current.field,
    label: current.label,
    trigger: current.trigger,
    tClickMs: input?.tClickMs ?? now,
    tInputMs: input?.tInputMs,
    tInputEventMs: input?.tInputEventMs,
    tStrategyMs: now,
    photoEpoch: epoch ?? current.photoEpoch,
    recipeRevision: current.recipeRevision,
    geometryRevision: current.geometryRevision,
    zoomed: current.zoomed,
    renderMode,
    viewportExact: options?.viewportExact,
  };
  pending.set(trace.traceId, trace);
  trimMap(pending, 300);
  return trace.traceId;
}
export function observePointer(observer: (active: boolean) => void): () => void {
  pointerObservers.add(observer);
  return () => { pointerObservers.delete(observer); };
}
export function observeInteractionStart(observer: (trace: Readonly<InteractionTrace>) => void): () => void {
  startObservers.add(observer);
  return () => { startObservers.delete(observer); };
}
export function observeInteractions(observer: (trace: Readonly<InteractionTrace>) => void): () => void {
  observers.add(observer);
  return () => { observers.delete(observer); };
}
export const interactionPhotoEpoch = () => activePhotoEpoch;
export function invalidateTraceEpoch(epoch: number): void {
  activePhotoEpoch = epoch;
  for (const [id, trace] of pending) if (trace.photoEpoch !== undefined && trace.photoEpoch !== epoch) pending.delete(id);
  for (const [id, tx] of transactions) {
    if (tx.photoEpoch !== undefined && tx.photoEpoch !== epoch) {
      tx.cancelled = true;
      transactions.delete(id);
    }
  }
  activeTransactionId = undefined;
  setPointerActive(false);
}
export function interactionVersion(id: number | undefined): RenderVersion {
  const trace=id===undefined?undefined:pending.get(id);
  return {traceId:id,photoEpoch:trace?.photoEpoch,recipeRevision:trace?.recipeRevision,geometryRevision:trace?.geometryRevision};
}
export function markInteraction(id: number | undefined, fields: Partial<InteractionTrace>): void {
  const trace = id === undefined ? undefined : pending.get(id);
  if (trace) Object.assign(trace, fields);
}
export function traceVisual<T extends object>(visual: T, id = currentTraceId()): T {
  if (id !== undefined) visualTraces.set(visual, id);
  return visual;
}
export function visualTraceId(visual: object | null | undefined): number | undefined {
  if (!visual) return undefined;
  const explicit = (visual as { traceId?: number }).traceId;
  return visualTraces.get(visual) ?? (typeof explicit === 'number' ? explicit : undefined);
}

function recordRequestChain(chain: RequestChain): void {
  if (typeof window !== 'undefined') {
    window.__pmPerfRequestChains = [...(window.__pmPerfRequestChains ?? []).slice(-299), chain];
  }
}

/** Finalizes a pending trace that ended without presenting (cancelled, errored, or stale-discarded). */
export function finishTraceOutcome(
  id: number | undefined,
  outcome: TraceTerminalOutcome,
  reason?: string,
): RequestChain | undefined {
  const trace = id === undefined ? undefined : pending.get(id);
  if (!trace) return undefined;
  trace.terminalOutcome = outcome;
  trace.terminalReason = reason;
  const chain = buildRequestChain(trace);
  trace.requestChain = chain;
  pending.delete(trace.traceId);
  recordRequestChain(chain);
  logClientEvent('UI_TIMING', 'request_chain_terminal', { ...chain });
  return chain;
}

/** Measures IPC wall time on the request's trace, never on a newer interaction. */
export async function traceIpc<T>(id: number | undefined, run: () => Promise<T>): Promise<T> {
  const trace = id === undefined ? undefined : pending.get(id);
  if (trace?.tIpcStartMs === undefined) markInteraction(id, { tIpcStartMs: performance.now() });
  try {
    const result = await run();
    markInteraction(id, { tIpcEndMs: performance.now() });
    if (result && typeof result === 'object') {
      traceVisual(result, id);
      const timings = (result as { timings?: Record<string, unknown> }).timings;
      const mainProcess = (result as { mainProcess?: MainProcessTiming }).mainProcess;
      if (timings || mainProcess) markInteraction(id, { ...(timings ? { timings } : {}), ...(mainProcess ? { mainProcess } : {}) });
    }
    return result;
  } catch (error) {
    markInteraction(id, { tIpcEndMs: performance.now() });
    const msg = error instanceof Error ? error.message : String(error);
    const isCancel = /cancel|superseded/i.test(msg);
    finishTraceOutcome(id, isCancel ? 'cancelled' : 'error', msg);
    throw error;
  }
}

export function markViewportExact(id: number | undefined): void {
  const trace = id === undefined ? undefined : pending.get(id);
  if (trace) trace.viewportExact = true;
}

/** Called on the animation frame after canvas submission; rAF is a presentation opportunity, not a hardware scanout fence. */
export function markTraceUiPaint(id: number | undefined): void {
  const trace = id === undefined ? undefined : pending.get(id);
  if (!trace || trace.tGlDrawMs === undefined) return;
  const paintMs = performance.now();
  trace.tUiPaintMs = paintMs;
  const tx = trace.transactionId === undefined ? undefined : transactions.get(trace.transactionId);
  let firstFeedbackMs: number | undefined;
  let releaseToCommitMs: number | undefined;
  let fullViewportExactMs: number | undefined;
  let releaseToExactMs: number | undefined;
  if (tx && !tx.cancelled) {
    if (tx.firstFeedbackAtMs === undefined) {
      tx.firstFeedbackAtMs = paintMs;
      firstFeedbackMs = Math.max(0, paintMs - (tx.firstInputAtMs ?? tx.startedAtMs));
    }
    if (tx.committed && tx.committedAtMs !== undefined && trace.parentTraceId === undefined && trace.trigger === 'pointer_up') {
      releaseToCommitMs = Math.max(0, paintMs - tx.committedAtMs);
    }
    // An Exact frame can arrive during the drag. Only a child of this commit counts here.
    if (tx.releasedAtMs !== undefined && tx.releasedExactAtMs === undefined &&
        trace.viewportExact && trace.viewportRole === 'after' && trace.trigger === 'pointer_up' &&
        trace.parentTraceId !== undefined && trace.parentTraceId === tx.lastTraceId &&
        trace.photoEpoch === tx.photoEpoch && trace.photoEpoch === activePhotoEpoch &&
        trace.recipeRevision !== undefined && trace.geometryRevision !== undefined && trace.viewportSeq !== undefined &&
        trace.tGlDrawMs >= tx.releasedAtMs && paintMs >= trace.tGlDrawMs) {
      tx.releasedExactAtMs = paintMs;
      releaseToExactMs = paintMs - tx.releasedAtMs;
    }
    if (trace.viewportExact && tx.exactViewportAtMs === undefined) {
      tx.exactViewportAtMs = paintMs;
      fullViewportExactMs = Math.max(0, paintMs - (tx.committedAtMs ?? tx.startedAtMs));
    }
  }
  const summary: InteractionTrace = {
    ...trace,
    clickToUiMs: paintMs - trace.tClickMs,
    inputToUiMs: trace.tInputMs === undefined ? undefined : paintMs - trace.tInputMs,
    inputEventToUiMs: trace.tInputEventMs === undefined ? undefined : paintMs - trace.tInputEventMs,
    inputQueueMs: trace.tInputEventMs === undefined || trace.tInputMs === undefined ? undefined : trace.tInputMs - trace.tInputEventMs,
    dispatchMs: trace.tStrategyMs === undefined ? undefined : trace.tStrategyMs - (trace.tInputMs ?? trace.tClickMs),
    ipcWallMs: trace.tIpcStartMs === undefined || trace.tIpcEndMs === undefined ? undefined : trace.tIpcEndMs - trace.tIpcStartMs,
    tFirstInputMs: tx?.firstInputAtMs,
    tCommitMs: tx?.committedAtMs,
    firstFeedbackMs,
    releaseToCommitMs,
    fullViewportExactMs,
    ...trace.timings,
    tReleaseMs: tx?.releasedAtMs,
    releaseToExactMs,
    cacheStatus: trace.cacheStatus ?? (typeof trace.timings?.cacheStatus==='string' ? trace.timings.cacheStatus : undefined),
  };
  summary.requestChain = buildRequestChain(summary);
  pending.delete(trace.traceId);
  recordRequestChain(summary.requestChain);
  if (typeof window !== 'undefined') {
    window.__pmPerfTraces = [...(window.__pmPerfTraces ?? []).slice(-299), summary];
    window.__pmPerfLastTrace = summary;
  }
  logClientEvent('UI_TIMING', 'ui_paint_complete', { ...summary });
  for (const observer of observers) observer(summary);
}
