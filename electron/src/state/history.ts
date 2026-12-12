import type { AdjustParams, CurveBank } from '../types/editor';
import type { CustomMaskUiState } from './customMasks';
import { defaultCurves } from '../schema/controls';

export type HistoryStepKind = 'params' | 'repair' | 'liquify';

export interface HistorySnapshot {
  label: string;
  field?: string;
  kind?: HistoryStepKind;
  params: AdjustParams;
  curves: CurveBank;
  customMasks?: CustomMaskUiState;
  localCurves?: Record<string, CurveBank>;
}

export interface EditorHistoryState {
  steps: HistorySnapshot[];
  cursor: number;
}

export const MAX_HISTORY_STEPS = 80;

export function createInitialHistory(
  params: AdjustParams,
  curves: CurveBank = defaultCurves(),
  customMasks?: CustomMaskUiState,
  localCurves?: Record<string, CurveBank>,
): EditorHistoryState {
  return {
    steps: [{ label: '原始状态', kind: 'params', params, curves, customMasks, localCurves }],
    cursor: 0,
  };
}

export function pushHistoryStep(
  history: EditorHistoryState,
  snapshot: HistorySnapshot,
  mergeGesture = false,
): EditorHistoryState {
  const active = history.steps.slice(0, history.cursor + 1);
  const current = active[active.length - 1];
  const kind = snapshot.kind ?? 'params';

  // Only deduplicate pure parameter snapshots; repair/liquify steps mutate native stacks.
  if (
    kind === 'params' &&
    current &&
    (current.kind ?? 'params') === 'params' &&
    JSON.stringify(current.params) === JSON.stringify(snapshot.params) &&
    JSON.stringify(current.curves) === JSON.stringify(snapshot.curves) &&
    JSON.stringify(current.customMasks ?? null) === JSON.stringify(snapshot.customMasks ?? null) &&
    JSON.stringify(current.localCurves ?? {}) === JSON.stringify(snapshot.localCurves ?? {})
  ) {
    return history;
  }

  if (
    kind === 'params' &&
    mergeGesture &&
    snapshot.field &&
    current &&
    (current.kind ?? 'params') === 'params' &&
    current.field === snapshot.field &&
    active.length > 1
  ) {
    active[active.length - 1] = { ...snapshot, kind };
    return { steps: active, cursor: active.length - 1 };
  }

  const bounded =
    active.length >= MAX_HISTORY_STEPS
      ? active.slice(active.length - (MAX_HISTORY_STEPS - 1))
      : active;
  bounded.push({ ...snapshot, kind });
  return { steps: bounded, cursor: bounded.length - 1 };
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
