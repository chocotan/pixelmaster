import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildCatalog, featureId, pendingStates, plannedCases, validateDiscovery } from './acceptanceCatalog.mjs';
import { runCollectorAsyncChecks } from './acceptanceCollector.selftest.mjs';
import { acceptanceEntries, assertPixelContract, assertRecipeContract, expandConditions, locateControl, newCaseReport, orderedEvidenceEntries, performanceSummary, reviewedSample, rgbaDiff, traceMetrics } from './acceptanceProfile.mjs';

export function runAcceptanceSelfChecks() {
  const catalog = buildCatalog();
  const real = catalog.entries.filter((e) => e.presence !== 'schema_only');
  assert.equal(new Set(catalog.entries.map((e) => e.id)).size, catalog.entries.length);
  assert.ok(catalog.schemaIdentity.sha256 && catalog.uiSourceIdentity.sha256);
  assert.equal(catalog.artifactIdentity, null);
  assert.equal(catalog.realSampleCount, 0);
  assert.ok(catalog.entries.every((e) => e.realSampleCount === 0 && Object.values(e.state).every((v) => v === 'pending')));
  assert.equal(catalog.contract.nonModelNativeMs.value, 5);
  assert.equal(catalog.contract.modelNonInferenceMs.value, 10);
  const faceHigh = real.find((e) => e.featureKey === 'faceHlHigh');
  const bodyHigh = real.find((e) => e.featureKey === 'bodyHlHigh');
  assert.equal(faceHigh.label, bodyHigh.label);
  assert.equal(locateControl([bodyHigh, faceHigh], faceHigh).featureKey, 'faceHlHigh');
  assert.throws(() => locateControl([faceHigh, faceHigh], faceHigh), /found 2/);
  const duplicateKeys = [{ tab: 'portrait', parent: 'face', featureKey: 'high' }, { tab: 'portrait', parent: 'body', featureKey: 'high' }, { tab: 'local', parent: 'face', featureKey: 'high' }];
  assert.equal(locateControl(duplicateKeys, duplicateKeys[1]).parent, 'body');
  assert.throws(() => validateDiscovery(catalog, real.slice(1)), /never rendered/);
  assert.throws(() => validateDiscovery({ entries: real.slice(1) }, real), /absent from catalog/);
  const absent = { [real[0].id]: { reason: 'Not visible for this verified sample condition', positivePlan: 'Review a matching positive sample and rerun' } };
  assert.equal(validateDiscovery(catalog, real.slice(1), absent).missing.length, 1);
  assert.throws(() => validateDiscovery(catalog, real.slice(1), { [real[0].id]: { reason: 'No sample' } }), /never rendered/);
  assert.throws(() => reviewedSample({}, faceHigh), /No reviewed sample/);
  assert.throws(() => reviewedSample({ features: { [faceHigh.id]: { applicable: false, reason: 'No positive evidence' } } }, faceHigh), /positivePlan/);
  assert.equal(reviewedSample({ features: { [faceHigh.id]: { applicable: false, reason: 'No visible face in reviewed image', positivePlan: 'Review a portrait before positive replay' } } }, faceHigh).sample, null);
  const signed = real.find((e) => e.featureKey === 'faceSmall');
  assert.deepEqual(plannedCases(signed).map((c) => c.value), [-50, -100, 0, 50, 100]);
  assert.deepEqual(plannedCases(faceHigh).map((c) => c.value), [0, 50, 100]);
  const radius = real.find((e) => e.featureKey === 'sharpenRadius');
  assert.ok(plannedCases(radius).every((c) => c.value >= radius.min && c.value <= radius.max));
  const eyelight = real.find((e) => e.featureKey === 'eyelightRotation');
  assert.equal(eyelight.prerequisites[0].featureKey, 'eyelightPreset');
  assert.equal(eyelight.prerequisites[0].value, 1);
  assert.ok(real.find((e) => e.featureKey === 'skinTonePresetAmount').prerequisites.some((c) => c.featureKey === 'skinTonePreset'));
  assert.equal(real.filter((e) => e.tab === 'adjust' && e.kind === 'slider').length, 74);
  assert.equal(real.filter((e) => e.tab === 'local' && e.kind === 'slider').length, 36);
  assert.equal(real.filter((e) => e.tab === 'portrait' && e.section === '全身美型').length, 23);
  const ordered = orderedEvidenceEntries(real);
  assert.ok(ordered.slice(0, real.filter((entry) => entry.tab === 'adjust').length).every((entry) => entry.tab === 'adjust'));
  assert.equal(ordered.filter((entry) => entry.section === '全身美型').length, 23);
  const startId = 'portrait/blemish/retouchTattooRemove';
  const resumed = acceptanceEntries({ acceptancePhase: 'evidence', acceptanceStart: startId });
  assert.equal(resumed[0].id, startId);
  assert.equal(resumed.length, 273);
  assert.equal(resumed.reduce((sum, entry) => sum + plannedCases(entry).length, 0), 1184);
  for (const acceptancePhase of ['discovery', 'evidence', 'function', 'performance']) {
    const entries = acceptanceEntries({ acceptancePhase });
    assert.deepEqual(acceptanceEntries({ acceptancePhase, acceptanceStart: startId }), entries.slice(entries.findIndex((entry) => entry.id === startId)));
    assert.deepEqual(acceptanceEntries({ acceptancePhase, acceptanceFeature: startId }), [real.find((entry) => entry.id === startId)]);
  }
  assert.throws(() => acceptanceEntries({ acceptanceStart: 'retouchTattooRemove' }), /Unknown acceptance start/);
  assert.throws(() => acceptanceEntries({ acceptanceStart: startId, acceptanceFeature: startId }), /cannot be combined/);
  const frame = { width: 2, height: 1, rgba: Buffer.from([10, 20, 30, 255, 40, 50, 60, 255]) };
  const output = { ...frame, rgba: Buffer.from([20, 30, 40, 255, 40, 50, 60, 255]) };
  const target = rgbaDiff(frame, output, { x: 0, y: 0, width: 1, height: 1 });
  const protection = rgbaDiff(frame, output, { x: 1, y: 0, width: 1, height: 1 });
  assert.equal(target.meanAbsRgb, 10); assert.equal(protection.maxAbsRgb, 0);
  assert.throws(() => rgbaDiff(frame, output, { x: 1, y: 0, width: 2, height: 1 }), /exceeds/);
  const report = newCaseReport(faceHigh, { name: 'value-50', value: 50 });
  assertPixelContract(report, { semanticExpectation: 'Reviewed target change and unchanged protected pixel', minTargetMean: 1, maxTargetMean: 12, maxProtectedMean: 0, maxProtectedPixel: 0, maxAlphaChange: 0 }, { target, protected: [protection] }, false);
  assert.equal(report.state.visual, 'pending', 'Pixel change must never auto-pass visual');
  assert.equal(report.state.function, 'pending', 'Pixel assertion alone is not complete functional acceptance');
  assert.throws(() => assertPixelContract(report, { minTargetMean: 0, maxProtectedMean: 0, maxProtectedPixel: 0, maxAlphaChange: 0 }, { target, protected: [] }, false), /semantic/);
  assert.throws(() => assertPixelContract(report, { semanticExpectation: 'Candidate pixel change is not an approved effect range', minTargetMean: 0, maxTargetMean: 255, maxProtectedMean: 0, maxProtectedPixel: 0, maxAlphaChange: 0 }, { target, protected: [] }, false), /reviewed bounded/);
  assert.throws(() => assertPixelContract(report, { semanticExpectation: 'Missing upper bound', minTargetMean: 1, maxProtectedMean: 0, maxProtectedPixel: 0, maxAlphaChange: 0 }, { target, protected: [] }, false), /reviewed bounded/);
  assertRecipeContract({ params: { exposure: 2, contrast: 0 } }, { recipe: { 'params.exposure': 2 } }, { params: { exposure: 0, contrast: 0 } });
  assert.throws(() => assertRecipeContract({ params: { exposure: 2, contrast: 1 } }, { recipe: { 'params.exposure': 2 } }, { params: { exposure: 0, contrast: 0 } }), /Unexpected recipe writes/);
  assert.throws(() => assertRecipeContract({ params: { exposure: 2 } }, { recipe: { 'params.exposure': 3 } }), /mismatch/);
  assert.equal(traceMetrics(null).ortMs, null, 'Unmeasured ORT is not zero');
  assert.equal(traceMetrics({ totalNativeMs: 4, ortMs: 5 }).nonOrtMs, null, 'Inconsistent inference interval must stay missing');
  const metrics = traceMetrics({ totalNativeMs: 4, ortMs: 1, inputToUiMs: 7, inputQueueMs: 0.2, texUploadMs: 0.1, glDrawMs: 0.3, ipcWallMs: 4.5, tGlDrawMs: 6, tUiPaintMs: 7, timings: { lockWaitMs: 0.5, l3TransferMs: 0.4 } });
  assert.equal(metrics.nonOrtMs, 3); assert.equal(metrics.presentationMs, 1);
  const summary = performanceSummary([{ temperature: 'cold', metrics }, { temperature: 'warm', metrics: { ...metrics, nativeMs: 8, ortMs: 0 } }]);
  assert.equal(summary[0].nativeMs.count, 1); assert.equal(summary[0].nativeMs.p95, 4);
  assert.equal(summary[1].nonModelNativeViolations, 1);
  assert.equal(summary[0].modelNonInferenceTargetViolations, 0);
  assert.equal(summary[2].ortMs.count, 0); assert.equal(summary[2].ortMs.p50, null);
  return { ok: true, catalogEntries: catalog.entries.length, renderedDeclarations: real.length,
    checked: ['duplicate labels/keys across tab+parent', 'conditional preset/parent expansion', 'missing and unknown catalog entries fail', 'explicit absence follow-up', 'signed values', 'inclusive start/exact ID and phase ordering', 'original-pixel ROI/alpha/protection', 'expected/unaffected recipe', 'visual never auto-pass', 'independent cold/warm timing and missing metrics'] };
}
export async function runAcceptanceAsyncChecks() {
  const catalog = buildCatalog();
  const applied = [];
  const entry = catalog.entries.find((e) => e.featureKey === 'eyelightLeft');
  await expandConditions(entry, async (condition) => applied.push(condition));
  assert.deepEqual(applied.map((c) => [c.featureKey, c.value]), [['eyelightPreset', 1]]);
  const high = catalog.entries.find((e) => e.featureKey === 'bodyHlHigh');
  const order = [];
  await expandConditions(high, async (condition) => order.push(featureId(condition)));
  assert.deepEqual(order, ['portrait/skin/retouchBodyHLSmooth']);
  await runCollectorAsyncChecks();
}
const entrypoint = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (entrypoint) {
  const result = runAcceptanceSelfChecks();
  await runAcceptanceAsyncChecks();
  console.log(JSON.stringify(result, null, 2));
}
