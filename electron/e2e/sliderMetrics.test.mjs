import assert from 'node:assert/strict';
import { test } from 'vitest';
import { summarizePresentationGaps, summarizeSliderTraces } from './sliderMetrics.mjs';

test('keeps DOM feedback, sampled feedback and inference-excluded native work separate', () => {
  const [group] = summarizeSliderTraces([
    { field: 'retouchTextured', renderMode: 'viewport_exact', trigger: 'pointer_up', inputToUiMs: 50, inputEventToUiMs: 63, totalNativeMs: 40, ortRunMs: 34 },
    { field: 'retouchTextured', renderMode: 'viewport_exact', trigger: 'pointer_up', inputToUiMs: 20, totalNativeMs: 12, ortRunMs: 5 },
  ]);
  assert.equal(group.sampledFeedbackMs.mean, 35);
  assert.equal(group.rawInputFeedbackMs.mean, 63);
  assert.equal(group.rawInputFeedbackMs.count, 1);
  assert.equal(group.nativeWithoutInferenceMs.mean, 6.5);
  assert.equal(group.nativeMs.mean, 26);
});

test('includes native preflight and keeps nonzero repeats separate from initial sweeps', () => {
  const groups = summarizeSliderTraces([
    { field: 'exposure', renderMode: 'viewport_exact', trigger: 'pointer_up', totalNativeMs: 4, preflightMs: 2, ortRunMs: 0 },
    { field: 'exposure', renderMode: 'viewport_exact', trigger: 'pointer_up', measurement: 'nonzero_repeat', totalNativeMs: 3, preflightMs: 1, ortRunMs: 0 },
  ]);
  assert.equal(groups.length, 2);
  assert.equal(groups[0].sdkRenderMs.mean, 4);
  assert.equal(groups[0].nativeMs.mean, 6);
  assert.equal(groups[1].measurement, 'nonzero_repeat');
  assert.equal(groups[1].nativeWithoutInferenceMs.mean, 4);
});

test('does not mix isolated and combined model scenarios', () => {
  const groups = summarizeSliderTraces([
    { field: 'retouchQsf', renderMode: 'viewport_exact', trigger: 'pointer_up', measurement: 'nonzero_repeat', scenario: 'isolated_model', totalNativeMs: 8, ortRunMs: 0 },
    { field: 'retouchQsf', renderMode: 'viewport_exact', trigger: 'pointer_up', measurement: 'nonzero_repeat', scenario: 'combined_model', totalNativeMs: 108, ortRunMs: 80 },
  ]);
  assert.equal(groups.length, 2);
  assert.equal(groups[0].nativeWithoutInferenceMs.mean, 8);
  assert.equal(groups[1].nativeWithoutInferenceMs.mean, 28);
});

test('measures confirmed draw gaps without counting idle time or pre-commit exact as final', () => {
  const [complete, incomplete] = summarizePresentationGaps([
    { transactionId: 1, photoEpoch: 2, field: 'exposure', tFirstInputMs: 100, tUiPaintMs: 110 },
    { transactionId: 1, photoEpoch: 2, tFirstInputMs: 100, tUiPaintMs: 140, viewportExact: true },
    { transactionId: 1, photoEpoch: 2, tFirstInputMs: 100, tCommitMs: 160, tUiPaintMs: 200, viewportExact: true },
    { transactionId: 1, photoEpoch: 2, tFirstInputMs: 100, tCommitMs: 160, tUiPaintMs: 200 },
    { transactionId: 2, photoEpoch: 2, tFirstInputMs: 400, tUiPaintMs: 500 },
    { transactionId: 3, photoEpoch: 2, tUiPaintMs: 900 },
  ]);
  assert.equal(complete.confirmedDraws, 3);
  assert.equal(complete.maxNoUpdateGapMs, 60);
  assert.equal(complete.firstFeedbackMs, 10);
  assert.equal(complete.releaseToExactMs, 40);
  assert.equal(complete.exactObserved, true);
  assert.equal(incomplete.maxNoUpdateGapMs, 100);
  assert.equal(incomplete.observationIncomplete, true);
  assert.equal(incomplete.releaseToExactMs, null);
  assert.deepEqual(summarizePresentationGaps([]), []);
});

test('never reports missing native measurements as zero or subtracts inconsistent timings', () => {
  const [live, invalid] = summarizeSliderTraces([
    { field: 'exposure', renderMode: 'webgl_color', trigger: 'drag_input', inputToUiMs: 4 },
    { field: 'exposure', renderMode: 'viewport_exact', trigger: 'pointer_up', totalNativeMs: 5, ortRunMs: 9 },
  ]);
  assert.equal(live.nativeMs.count, 0);
  assert.equal(live.nativeMs.mean, null);
  assert.equal(live.nativeWithoutInferenceMs.p95, null);
  assert.equal(invalid.invalidTimingCount, 1);
  assert.equal(invalid.nativeWithoutInferenceMs.count, 0);
  assert.deepEqual(summarizeSliderTraces([]), []);
});
