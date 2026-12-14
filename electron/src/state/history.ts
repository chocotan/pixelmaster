import { samePhotoEdit, type PhotoEditSnapshot } from '../features/history/photoEditSnapshot';

export type HistoryStepKind = 'params' | 'repair' | 'liquify';

export interface ManualState {
  manualLiquify: string | null;
  manualRepair: string | null;
}

export interface HistorySnapshot extends PhotoEditSnapshot {
  manualSync?: { before: Partial<ManualState>; after: Partial<ManualState> };
  /** Tool kinds whose `manualSync` snapshot was evicted due to the history memory budget. */
  evictedManualKinds?: Array<'liquify' | 'repair'>;
  label: string;
  field?: string;
  kind?: HistoryStepKind;
}

export interface EditorHistoryState {
  steps: HistorySnapshot[];
  cursor: number;
}

export const MAX_HISTORY_STEPS = 80;
/** Per-photo retained UTF-16 byte budget for manual tool snapshots (~30-35 full 512x341 liquify warp fields). */
export const MAX_HISTORY_MANUAL_BYTES = 160 * 1024 * 1024;
/** Cross-photo aggregate UTF-16 byte budget across all photos in a project session. */
export const MAX_TOTAL_HISTORY_MANUAL_BYTES = 320 * 1024 * 1024;

function cloneHistorySnapshot(snapshot: HistorySnapshot, kind: HistoryStepKind): HistorySnapshot {
  const { manualSync, evictedManualKinds, ...rest } = snapshot;
  const cloned: HistorySnapshot = {
    ...structuredClone(rest),
    kind,
  };
  if (manualSync) {
    // Share immutable warp/repair strings by reference instead of deep-cloning megabyte payloads.
    cloned.manualSync = {
      before: { ...manualSync.before },
      after: { ...manualSync.after },
    };
  }
  if (evictedManualKinds?.length) {
    cloned.evictedManualKinds = [...evictedManualKinds];
  }
  return cloned;
}

function collectManualStrings(steps: HistorySnapshot[], seen: Set<string>): number {
  let bytes = 0;
  for (const step of steps) {
    if (!step.manualSync) continue;
    for (const group of [step.manualSync.before, step.manualSync.after]) {
      for (const field of ['manualLiquify', 'manualRepair'] as const) {
        const val = group[field];
        if (typeof val === 'string' && val.length > 0 && !seen.has(val)) {
          seen.add(val);
          bytes += val.length * 2;
        }
      }
    }
  }
  return bytes;
}

/** Estimate unique retained UTF-16 bytes held by manual tool snapshots in one photo's history. */
export function estimateHistoryManualBytes(history: EditorHistoryState | undefined): number {
  if (!history) return 0;
  return collectManualStrings(history.steps, new Set<string>());
}

/** Estimate total unique retained UTF-16 bytes across all photos in `historyByPhoto`. */
export function estimateTotalHistoryManualBytes(
  historyByPhoto: Record<string, EditorHistoryState>,
): number {
  const seen = new Set<string>();
  let total = 0;
  for (const history of Object.values(historyByPhoto)) {
    total += collectManualStrings(history.steps, seen);
  }
  return total;
}

function evictStepManualSync(step: HistorySnapshot): HistorySnapshot {
  if (!step.manualSync) return step;
  const evicted = new Set<'liquify' | 'repair'>(step.evictedManualKinds ?? []);
  if ('manualLiquify' in step.manualSync.before || 'manualLiquify' in step.manualSync.after) {
    evicted.add('liquify');
  }
  if ('manualRepair' in step.manualSync.before || 'manualRepair' in step.manualSync.after) {
    evicted.add('repair');
  }
  const { manualSync: _removed, ...rest } = step;
  return {
    ...rest,
    evictedManualKinds: evicted.size ? Array.from(evicted) : undefined,
  };
}

/**
 * Enforce the per-photo byte budget by evicting manual snapshots farthest from `cursor` first.
 * Evicted steps keep `evictedManualKinds` so UI reachability shrinks accurately without
 * breaking ordinary color steps or claiming unreachable states can be replayed.
 */
export function enforceHistoryManualByteBudget(
  history: EditorHistoryState,
  maxBytes = MAX_HISTORY_MANUAL_BYTES,
): EditorHistoryState {
  if (estimateHistoryManualBytes(history) <= maxBytes) return history;
  const steps = history.steps.slice();
  // Evict oldest steps before cursor first, then farthest redo steps if still over budget.
  const candidates: number[] = [];
  for (let i = 0; i <= history.cursor; i++) {
    if (steps[i]?.manualSync) candidates.push(i);
  }
  for (let i = steps.length - 1; i > history.cursor; i--) {
    if (steps[i]?.manualSync) candidates.push(i);
  }
  for (const idx of candidates) {
    if (estimateHistoryManualBytes({ steps, cursor: history.cursor }) <= maxBytes) break;
    // Never evict the single step immediately at cursor if there are still other steps to reclaim.
    if (idx === history.cursor && candidates.some((other) => other !== idx && steps[other]?.manualSync)) {
      continue;
    }
    steps[idx] = evictStepManualSync(steps[idx]);
  }
  return { ...history, steps };
}

/**
 * Enforce the aggregate manual history byte budget across all photos, reclaiming inactive photos first.
 */
export function enforceTotalHistoryManualByteBudget(
  historyByPhoto: Record<string, EditorHistoryState>,
  activePhotoPath?: string | null,
  maxTotalBytes = MAX_TOTAL_HISTORY_MANUAL_BYTES,
): Record<string, EditorHistoryState> {
  if (estimateTotalHistoryManualBytes(historyByPhoto) <= maxTotalBytes) {
    return historyByPhoto;
  }
  const next: Record<string, EditorHistoryState> = { ...historyByPhoto };
  const paths = Object.keys(next).sort((a, b) => {
    if (a === activePhotoPath) return 1;
    if (b === activePhotoPath) return -1;
    return 0;
  });
  for (const path of paths) {
    if (estimateTotalHistoryManualBytes(next) <= maxTotalBytes) break;
    const hist = next[path];
    if (!hist) continue;
    const steps = hist.steps.slice();
    let changed = false;
    for (let i = 0; i < steps.length; i++) {
      if (!steps[i]?.manualSync) continue;
      if (path === activePhotoPath && i === hist.cursor) continue;
      steps[i] = evictStepManualSync(steps[i]);
      changed = true;
      next[path] = { ...hist, steps };
      if (estimateTotalHistoryManualBytes(next) <= maxTotalBytes) break;
    }
    if (changed) next[path] = { ...hist, steps };
  }
  return next;
}

export function createInitialHistory(snapshot: PhotoEditSnapshot): EditorHistoryState {
  return {
    steps: [{ ...structuredClone(snapshot), label: '原始状态', kind: 'params' }],
    cursor: 0,
  };
}

export function pushHistoryStep(
  history: EditorHistoryState,
  snapshot: HistorySnapshot,
  mergeGesture = false,
  maxManualBytes = MAX_HISTORY_MANUAL_BYTES,
): EditorHistoryState {
  const active = history.steps.slice(0, history.cursor + 1);
  const current = active[active.length - 1];
  const kind = snapshot.kind ?? 'params';

  // Only deduplicate pure parameter snapshots; repair/liquify steps mutate native stacks.
  if (
    kind === 'params' &&
    current &&
    (current.kind ?? 'params') === 'params' &&
    !snapshot.manualSync &&
    samePhotoEdit(current, snapshot)
  ) {
    return history;
  }

  if (
    kind === 'params' &&
    mergeGesture &&
    snapshot.field &&
    current &&
    (current.kind ?? 'params') === 'params' &&
    !snapshot.manualSync && !current.manualSync &&
    current.field === snapshot.field &&
    current.dcpProfilePath === snapshot.dcpProfilePath &&
    active.length > 1
  ) {
    active[active.length - 1] = cloneHistorySnapshot(snapshot, kind);
    return { steps: active, cursor: active.length - 1 };
  }

  const bounded =
    active.length >= MAX_HISTORY_STEPS
      ? active.slice(active.length - (MAX_HISTORY_STEPS - 1))
      : active;
  bounded.push(cloneHistorySnapshot(snapshot, kind));
  return enforceHistoryManualByteBudget({ steps: bounded, cursor: bounded.length - 1 }, maxManualBytes);
}

export function stepUndo(history: EditorHistoryState): EditorHistoryState {
  if (history.cursor <= 0) return history;
  return { ...history, cursor: history.cursor - 1 };
}

export function stepRedo(history: EditorHistoryState): EditorHistoryState {
  if (history.cursor >= history.steps.length - 1) return history;
  return { ...history, cursor: history.cursor + 1 };
}

/** Count net native steps of `kind` crossed when moving from `fromCursor` to `toCursor`. */
export function countNativeStepsCrossed(
  steps: HistorySnapshot[],
  fromCursor: number,
  toCursor: number,
  kind: HistoryStepKind,
): number {
  if (toCursor === fromCursor) return 0;
  let delta = 0;
  if (toCursor > fromCursor) {
    for (let i = fromCursor + 1; i <= toCursor; i++) {
      if (steps[i]?.kind === kind) delta += 1;
    }
  } else {
    for (let i = fromCursor; i > toCursor; i--) {
      if (steps[i]?.kind === kind) delta -= 1;
    }
  }
  return delta;
}

export interface ToolStackDepths {
  undoDepth: number;
  redoDepth: number;
}

export interface NativeHistoryDepths {
  liquify: ToolStackDepths;
  repair: ToolStackDepths;
}

export interface ManualReplayPlan {
  kind: 'repair' | 'liquify';
  field: 'manualRepair' | 'manualLiquify';
  replacement: string | null | undefined;
  delta: number;
  evictedBoundary: boolean;
}

export interface HistoryReachability {
  reachable: boolean;
  reason?: string;
}

export function nativeDepthsFromStatus(
  liquifyStatus: { canUndo: boolean; canRedo: boolean; undoDepth?: number; redoDepth?: number },
  repairStatus: { canUndo: boolean; canRedo: boolean; undoDepth?: number; redoDepth?: number },
): NativeHistoryDepths {
  return {
    liquify: {
      undoDepth:
        typeof liquifyStatus.undoDepth === 'number'
          ? Math.max(0, liquifyStatus.undoDepth)
          : liquifyStatus.canUndo
            ? 1
            : 0,
      redoDepth:
        typeof liquifyStatus.redoDepth === 'number'
          ? Math.max(0, liquifyStatus.redoDepth)
          : liquifyStatus.canRedo
            ? 1
            : 0,
    },
    repair: {
      undoDepth:
        typeof repairStatus.undoDepth === 'number'
          ? Math.max(0, repairStatus.undoDepth)
          : repairStatus.canUndo
            ? 1
            : 0,
      redoDepth:
        typeof repairStatus.redoDepth === 'number'
          ? Math.max(0, repairStatus.redoDepth)
          : repairStatus.canRedo
            ? 1
            : 0,
    },
  };
}

/**
 * Compute exact manual tool replay actions (optional state import + native stack delta)
 * required to transition from `cursor` to `target`.
 */
export function planManualHistoryReplay(
  steps: HistorySnapshot[],
  cursor: number,
  target: number,
): ManualReplayPlan[] {
  if (target === cursor) return [];
  const direction = target > cursor ? 1 : -1;
  const plans: ManualReplayPlan[] = [];
  for (const kind of ['repair', 'liquify'] as const) {
    const field = kind === 'repair' ? 'manualRepair' : 'manualLiquify';
    let from = cursor;
    let replacement: string | null | undefined;
    let evictedBoundary = false;
    for (let i = cursor; i !== target; i += direction) {
      const step = steps[direction > 0 ? i + 1 : i];
      const sync = step?.manualSync;
      const value = (direction > 0 ? sync?.after : sync?.before)?.[field];
      if (value !== undefined) {
        replacement = value;
        from = i + direction;
        evictedBoundary = false;
      } else if (step?.evictedManualKinds?.includes(kind)) {
        evictedBoundary = true;
      }
    }
    const delta = countNativeStepsCrossed(steps, from, target, kind);
    if (replacement === undefined && delta === 0 && !evictedBoundary) continue;
    plans.push({ kind, field, replacement, delta, evictedBoundary });
  }
  return plans;
}

/**
 * Single reachability predicate shared by TopBar buttons, keyboard shortcuts, and HistoryTab.
 * Ensures UI never advances or rewinds history across native steps whose backing stack or snapshot is absent.
 */
export function checkHistoryCursorReachability(
  history: EditorHistoryState | undefined,
  targetCursor: number,
  nativeDepths: NativeHistoryDepths,
): HistoryReachability {
  if (!history || !Number.isInteger(targetCursor) || targetCursor < 0 || targetCursor >= history.steps.length) {
    return { reachable: false, reason: '目标历史步骤不存在' };
  }
  if (targetCursor === history.cursor) {
    return { reachable: true };
  }
  const plans = planManualHistoryReplay(history.steps, history.cursor, targetCursor);
  for (const plan of plans) {
    const toolLabel = plan.kind === 'liquify' ? '液化' : '修复';
    if (plan.evictedBoundary) {
      return {
        reachable: false,
        reason: `历史内存预算已回收较早的${toolLabel}状态快照，无法直接跳转到此步骤`,
      };
    }
    if (plan.delta === 0) continue;
    if (plan.replacement !== undefined) {
      return {
        reachable: false,
        reason: `${toolLabel}历史跨越状态导入边界且缺少后续快照，无法直接跳转`,
      };
    }
    const depths = nativeDepths[plan.kind];
    if (plan.delta < 0 && Math.abs(plan.delta) > depths.undoDepth) {
      return {
        reachable: false,
        reason: `${toolLabel}原生撤销栈不足（需要 ${Math.abs(plan.delta)} 步，当前仅余 ${depths.undoDepth} 步）`,
      };
    }
    if (plan.delta > 0 && plan.delta > depths.redoDepth) {
      return {
        reachable: false,
        reason: `${toolLabel}原生重做栈不足（需要 ${plan.delta} 步，当前仅余 ${depths.redoDepth} 步）`,
      };
    }
  }
  return { reachable: true };
}

export function canReachHistoryCursor(
  history: EditorHistoryState | undefined,
  targetCursor: number,
  nativeDepths: NativeHistoryDepths,
): boolean {
  return checkHistoryCursorReachability(history, targetCursor, nativeDepths).reachable;
}
