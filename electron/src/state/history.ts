import type { AdjustParams, CurveBank } from '../types/editor';
import { defaultCurves } from '../schema/controls';

export interface HistorySnapshot {
  label: string;
  field?: string;
  params: AdjustParams;
  curves: CurveBank;
}

export interface EditorHistoryState {
  steps: HistorySnapshot[];
  cursor: number;
}

export function createInitialHistory(params: AdjustParams, curves: CurveBank = defaultCurves()): EditorHistoryState {
  return {
    steps: [{ label: '原始状态', params, curves }],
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
  if (
    current &&
    JSON.stringify(current.params) === JSON.stringify(snapshot.params) &&
    JSON.stringify(current.curves) === JSON.stringify(snapshot.curves)
  ) {
    return history;
  }
  if (mergeGesture && snapshot.field && current && current.field === snapshot.field && active.length > 1) {
    active[active.length - 1] = snapshot;
    return { steps: active, cursor: active.length - 1 };
  }
  const bounded = active.length >= 200 ? active.slice(active.length - 199) : active;
  bounded.push(snapshot);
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
