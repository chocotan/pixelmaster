import { photoEditSnapshot } from '../features/history/photoEditSnapshot';
import { describe, expect, it } from 'vitest';
import type { AdjustParams } from '../types/editor';
import {
  countNativeStepsCrossed,
  createInitialHistory,
  MAX_HISTORY_STEPS,
  pushHistoryStep,
  stepRedo,
  stepUndo,
} from '../state/history';
import { defaultCurves } from '../schema/controls';
import { pathBasename, pathStem } from '../utils/platform';

const fakeParams = (exposure = 0) => ({ exposure }) as unknown as AdjustParams;

describe('unified history timeline', () => {
  it('tracks params and native repair steps chronologically and computes undo/redo deltas', () => {
    let h = createInitialHistory(photoEditSnapshot({ params: fakeParams(0), curves: defaultCurves() }));
    h = pushHistoryStep(h, { label: '曝光', field: 'exposure', ...photoEditSnapshot({ params: fakeParams(0.5), curves: [[], [], [], []] }) }, true);
    h = pushHistoryStep(h, { label: 'AI 去路人', kind: 'repair', ...photoEditSnapshot({ params: fakeParams(0.5), curves: [[], [], [], []] }) }, false);
    h = pushHistoryStep(h, { label: 'AI 去杂物', kind: 'repair', ...photoEditSnapshot({ params: fakeParams(0.5), curves: [[], [], [], []] }) }, false);
    expect(h.steps.length).toBe(4);
    expect(h.cursor).toBe(3);

    const h1 = stepUndo(h);
    expect(countNativeStepsCrossed(h.steps, h.cursor, h1.cursor, 'repair')).toBe(-1);

    const h0 = stepUndo(stepUndo(h1));
    expect(countNativeStepsCrossed(h.steps, h.cursor, h0.cursor, 'repair')).toBe(-2);

    const redoAll = stepRedo(stepRedo(stepRedo(h0)));
    expect(countNativeStepsCrossed(h.steps, h0.cursor, redoAll.cursor, 'repair')).toBe(2);
  });

  it('bounds history memory to MAX_HISTORY_STEPS', () => {
    let h = createInitialHistory(photoEditSnapshot({ params: fakeParams(0), curves: defaultCurves() }));
    for (let i = 1; i <= MAX_HISTORY_STEPS + 40; i++) {
      h = pushHistoryStep(h, { label: `s${i}`, ...photoEditSnapshot({ params: fakeParams(i), curves: [[], [], [], []] }) }, false);
    }
    expect(h.steps.length).toBe(MAX_HISTORY_STEPS);
    expect(h.cursor).toBe(MAX_HISTORY_STEPS - 1);
  });
});

describe('cross-platform path helpers', () => {
  it('handles POSIX and Windows paths identically', () => {
    expect(pathBasename('/home/user/photos/DSC08947.ARW')).toBe('DSC08947.ARW');
    expect(pathBasename('C:\\Users\\Alice\\Pictures\\DSC08947.ARW')).toBe('DSC08947.ARW');
    expect(pathStem('D:\\Shoot\\001.JPG')).toBe('001');
    expect(pathStem('/tmp/portrait.png')).toBe('portrait');
  });
});
