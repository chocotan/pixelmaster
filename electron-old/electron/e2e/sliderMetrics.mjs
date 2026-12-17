function distribution(values) {
  const samples = values.filter((value) => Number.isFinite(value) && value >= 0).sort((a, b) => a - b);
  const at = (p) => samples.length ? samples[Math.min(samples.length - 1, Math.ceil(samples.length * p) - 1)] : null;
  return {
    count: samples.length,
    mean: samples.length ? samples.reduce((sum, value) => sum + value, 0) / samples.length : null,
    p50: at(0.5),
    p95: at(0.95),
    max: samples.at(-1) ?? null,
  };
}

/** Native service time and visible feedback have different boundaries; never substitute one for the other. */
export function summarizeSliderTraces(traces) {
  const groups = new Map();
  for (const trace of traces) {
    if (!trace.field) continue;
    const measurement = trace.measurement ?? 'sweep';
    const scenario = trace.scenario ?? 'sweep_state';
    const key = `${trace.field}:${trace.renderMode ?? 'unknown'}:${trace.trigger}:${measurement}:${scenario}`;
    let group = groups.get(key);
    if (!group) {
      group = { field: trace.field, mode: trace.renderMode, trigger: trace.trigger, measurement, scenario, sampled: [], raw: [], sdk: [], preflight: [], native: [], inference: [], nonInference: [], invalidTimingCount: 0 };
      groups.set(key, group);
    }
    group.sampled.push(trace.inputToUiMs ?? trace.clickToUiMs);
    group.raw.push(trace.inputEventToUiMs);
    const timing = trace.timings ?? {};
    const sdk = trace.totalNativeMs ?? timing.totalNativeMs;
    const preflight = trace.preflightMs ?? timing.preflightMs;
    const native = Number.isFinite(sdk) ? sdk + (Number.isFinite(preflight) ? preflight : 0) : undefined;
    const inference = trace.ortRunMs ?? trace.ortMs ?? timing.ortRunMs ?? timing.ortMs;
    group.sdk.push(sdk);
    group.preflight.push(preflight);
    group.native.push(native);
    group.inference.push(inference);
    if (Number.isFinite(native) && Number.isFinite(inference)) {
      if (inference >= 0 && inference <= native) group.nonInference.push(native - inference);
      else group.invalidTimingCount += 1;
    }
  }
  return [...groups.values()].map((group) => ({
    field: group.field,
    mode: group.mode,
    trigger: group.trigger,
    measurement: group.measurement,
    scenario: group.scenario,
    sampledFeedbackMs: distribution(group.sampled),
    rawInputFeedbackMs: distribution(group.raw),
    sdkRenderMs: distribution(group.sdk),
    preflightMs: distribution(group.preflight),
    nativeMs: distribution(group.native),
    inferenceMs: distribution(group.inference),
    nativeWithoutInferenceMs: distribution(group.nonInference),
    invalidTimingCount: group.invalidTimingCount,
  }));
}

/** Gaps between confirmed draws; an incomplete transaction is only a lower bound. */
export function summarizePresentationGaps(traces) {
  const transactions = new Map();
  for (const trace of traces) {
    if (trace.transactionId === undefined || !Number.isFinite(trace.tUiPaintMs)) continue;
    const key = `${trace.photoEpoch ?? 'unknown'}:${trace.transactionId}`;
    const rows = transactions.get(key) ?? [];
    rows.push(trace);
    transactions.set(key, rows);
  }
  return [...transactions.values()].flatMap((rows) => {
    const inputs = rows.map((row) => row.tFirstInputMs ?? row.tInputEventMs ?? row.tInputMs)
      .filter(Number.isFinite);
    if (!inputs.length) return [];
    const firstInput = Math.min(...inputs);
    const paints = [...new Set(rows.map((row) => row.tUiPaintMs).filter((time) => time >= firstInput))]
      .sort((a, b) => a - b);
    if (!paints.length) return [];
    const commits = rows.map((row) => row.tCommitMs).filter(Number.isFinite);
    const committedAt = commits.length ? Math.min(...commits) : undefined;
    const exact = rows.filter((row) => row.viewportExact && row.tUiPaintMs >= (committedAt ?? firstInput))
      .map((row) => row.tUiPaintMs).sort((a, b) => a - b)[0];
    let previous = firstInput;
    let maxGap = 0;
    for (const paint of paints) {
      maxGap = Math.max(maxGap, paint - previous);
      previous = paint;
    }
    return [{
      transactionId: rows[0].transactionId, photoEpoch: rows[0].photoEpoch,
      field: rows[0].field, confirmedDraws: paints.length,
      firstFeedbackMs: paints[0] - firstInput, maxNoUpdateGapMs: maxGap,
      exactObserved: Number.isFinite(exact),
      releaseToExactMs: Number.isFinite(exact) && committedAt !== undefined ? exact - committedAt : null,
      observationIncomplete: !Number.isFinite(exact),
    }];
  });
}
