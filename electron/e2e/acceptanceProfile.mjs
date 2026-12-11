import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { acceptanceCatalogSourceSHA, acceptanceRoot, buildCatalog, featureId, fileIdentity, pendingStates, plannedCases, projectRoot, sha256, validateDiscovery } from './acceptanceCatalog.mjs';
import { decodePng } from './cdp_client.mjs';
import { assertScreenshotMatchesSlot, sampleCommittedPixels } from './mixedPreviewChecks.mjs';

export const acceptanceProfileSourceSHA = sha256(fs.readFileSync(fileURLToPath(import.meta.url)));
export const loadedAcceptanceSources = { acceptanceProfile: acceptanceProfileSourceSHA, acceptanceCatalog: acceptanceCatalogSourceSHA };
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const save = (filename, value) => fs.writeFileSync(filename, JSON.stringify(value, null, 2) + '\n');
export function locateControl(controls, entry) {
  const matches = controls.filter((c) => c.featureKey === entry.featureKey && c.tab === entry.tab && c.parent === entry.parent);
  assert.equal(matches.length, 1, `Expected one real control for ${featureId(entry)}, found ${matches.length}`);
  return matches[0];
}
export async function expandConditions(entry, apply) {
  for (const condition of entry.prerequisites ?? []) await apply({ ...condition, tab: entry.tab, section: entry.section, faceTab: entry.faceTab });
}

// Runs in the inspected page; no state writes or React callback invocation.
export function pageControls() {
  return Array.from(document.querySelectorAll('aside [data-feature-key]')).filter((el) => el.getClientRects().length > 0).map((el) => {
    const input = el.matches('input') ? el : el.querySelector('input[type="range"], [role="switch"]');
    const local = el.closest('[data-local-record]');
    return { tab: el.closest('[data-acceptance-tab]')?.dataset.acceptanceTab,
      parent: el.closest('[data-feature-parent]')?.dataset.featureParent ?? el.closest('[data-acceptance-section]')?.dataset.acceptanceSection ?? 'root',
      featureKey: el.dataset.featureKey, kind: el.dataset.featureKind, label: el.dataset.featureLabel,
      min: input?.min === undefined ? null : Number(input.min), max: input?.max === undefined ? null : Number(input.max),
      step: input?.step === undefined ? null : Number(input.step),
      value: el.dataset.featureValue !== undefined ? Number(el.dataset.featureValue) : input?.getAttribute('role') === 'switch' ? (input.getAttribute('aria-checked') === 'true' ? 100 : 0) : input?.value === undefined ? null : Number(input.value),
      defaultValue: el.dataset.featureDefault === undefined ? null : Number(el.dataset.featureDefault),
      disabled: Boolean(input?.disabled), localRecord: local ? Number(local.dataset.localRecord) : null,
      points: el.dataset.curvePoints ? JSON.parse(el.dataset.curvePoints) : null,
    };
  });
}
// All element lookup uses the exact same tab + parent + key triple as the catalog.
function pageFind(entry) {
  return Array.from(document.querySelectorAll('aside [data-feature-key]')).find((el) => {
    const parent = el.closest('[data-feature-parent]')?.dataset.featureParent ?? el.closest('[data-acceptance-section]')?.dataset.acceptanceSection ?? 'root';
    return el.getClientRects().length > 0 && el.dataset.featureKey === entry.featureKey && parent === entry.parent
      && el.closest('[data-acceptance-tab]')?.dataset.acceptanceTab === entry.tab;
  });
}
const pageExpr = (fn, ...args) => `(${fn.toString()})(${args.map((a) => JSON.stringify(a)).join(',')})`;
async function clickText(cdp, text, optional = false) {
  const clicked = await cdp.evaluate(`(() => { const button = Array.from(document.querySelectorAll('aside button')).find((el) => el.getClientRects().length && !el.disabled && el.textContent.trim() === ${JSON.stringify(text)}); if (!button) return false; button.click(); return true; })()`);
  assert.ok(clicked || optional, `UI button missing: ${text}`);
  await pause(35);
  return clicked;
}
async function clickMarked(cdp, attribute, value) {
  const selector = `[${attribute}=${JSON.stringify(String(value))}]`;
  const clicked = await cdp.evaluate(`(() => { const el = document.querySelector(${JSON.stringify(selector)}); if (!el || !el.getClientRects().length) return false; el.click(); return true; })()`);
  assert.ok(clicked, `Conditional UI selector missing: ${selector}`);
  await pause(35);
}
async function expandAll(cdp) {
  for (let round = 0; round < 40; round += 1) {
    const count = await cdp.evaluate(`(() => {
      const closed = Array.from(document.querySelectorAll('aside section[data-acceptance-open="false"]'));
      closed.forEach((section) => section.firstElementChild.click());
      const children = Array.from(document.querySelectorAll('aside button[title="展开子项"]')).filter((el) => el.getClientRects().length);
      children.forEach((button) => button.click());
      return closed.length + children.length;
    })()`);
    if (count === 0) return;
    await pause(35);
  }
  throw new Error('Conditional control expansion did not converge');
}
async function selectTab(cdp, tab) {
  const title = { portrait: '人像美化', adjust: '图像调整', local: '图像调整', clothes: '衣服调整' }[tab];
  const clicked = await cdp.evaluate(`(() => { const el = document.querySelector(${JSON.stringify(`button[title="${title}"]`)}); if (!el) return false; el.click(); return true; })()`);
  assert.ok(clicked, `Inspector tab missing: ${title}`);
  await pause(40);
  if (tab === 'adjust') await clickText(cdp, '全图调色');
  if (tab === 'local') {
    await clickText(cdp, '局部调色');
    // The existing background scope creates a real local record without inventing a mask.
    await clickText(cdp, '其他');
    await clickText(cdp, '背景');
  }
  await expandAll(cdp);
}
async function activateBuiltinProfile(cdp) {
  const index = await cdp.evaluate(`(() => { const el = document.querySelector('[data-acceptance-profile-select]'); if (!el) return -1; el.focus(); return Array.from(el.options).findIndex((option) => option.value === 'builtin:1'); })()`);
  assert.ok(index >= 0, 'Built-in profile selector/choice is missing');
  for (const key of ['Home', ...Array(index).fill('ArrowDown')]) {
    await cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', key, code: key });
    await cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', key, code: key });
  }
  await pause(40);
}
async function prepareEntry(cdp, entry) {
  await selectTab(cdp, entry.tab);
  if (entry.faceTab) { await clickMarked(cdp, 'data-acceptance-face-tab', entry.faceTab); await expandAll(cdp); }
  if (entry.hslAxis !== undefined) await clickMarked(cdp, 'data-acceptance-hsl-axis', entry.hslAxis);
  if (entry.kind === 'curve' || entry.curveTab) await clickMarked(cdp, 'data-acceptance-curve-channel', entry.curveTab ?? entry.channel);
  if (entry.featureKey === 'profileAmount') await activateBuiltinProfile(cdp);
}
async function setControl(cdp, entry, value) {
  const controls = await cdp.evaluate(pageExpr(pageControls));
  const control = locateControl(controls, entry);
  assert.equal(control.disabled, false, `Control is disabled: ${featureId(entry)}`);
  await cdp.evaluate(`(${pageExpr(pageFind, entry)}).scrollIntoView({ block: 'center' })`);
  await pause(30);
  if (control.value === value) return { inputChanged: false };
  if (entry.kind === 'preset') {
    const choice = entry.choices?.find((c) => c.value === value);
    assert.ok(choice, `Preset choice missing for ${featureId(entry)}=${value}`);
    const clicked = await cdp.evaluate(`(() => { const el = ${pageExpr(pageFind, entry)}; const button = Array.from(el?.querySelectorAll('button') ?? []).find((b) => b.closest('[data-feature-key]') === el && b.textContent.trim() === ${JSON.stringify(choice.label)}); if (!button) return false; button.click(); return true; })()`);
    assert.ok(clicked, `Real preset button missing: ${entry.featureKey}=${value}`);
  } else if (entry.kind === 'switch') {
    if (control.value === value) return { inputChanged: false };
    await cdp.evaluate(`(${pageExpr(pageFind, entry)}).querySelector('[role="switch"]').click()`);
  } else if (entry.kind === 'slider') {
    if (control.value === value) return { inputChanged: false };
    assert.ok(value >= control.min && value <= control.max, `Requested value outside live range: ${value}`);
    // Enter through the existing numeric editor so signed/extreme values are exact, not a guessed drag fraction.
    const opened = await cdp.evaluate(`(() => { const el = ${pageExpr(pageFind, entry)}; el.scrollIntoView({block:'center'}); const button = Array.from(el.querySelectorAll('button')).find((b) => !b.title && /tabular-nums/.test(b.className)); if (!button) return false; button.click(); return true; })()`);
    assert.ok(opened, `Numeric editor missing: ${featureId(entry)}`);
    await pause(20);
    const input = await cdp.evaluate(`(() => { const el = (${pageExpr(pageFind, entry)}).querySelector('input[type="text"]'); if (!el) return false; el.focus(); el.select(); return true; })()`);
    assert.ok(input, `Numeric input missing: ${featureId(entry)}`);
    await cdp.send('Input.insertText', { text: String(value) });
    await cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 });
    await cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 });
  } else throw new Error(`Unsupported scalar input: ${entry.kind}`);
  await pause(35);
  const after = locateControl(await cdp.evaluate(pageExpr(pageControls)), entry);
  assert.equal(after.value, value, `UI did not commit exact requested value: ${featureId(entry)}`);
  return { inputChanged: true };
}
async function applyPrerequisites(cdp, catalog, entry) {
  await expandConditions(entry, async (condition) => {
    const target = catalog.entries.find((e) => e.tab === condition.tab && e.parent === condition.parent && e.featureKey === condition.featureKey);
    assert.ok(target, `Prerequisite missing from catalog: ${featureId(condition)}`);
    await prepareEntry(cdp, target);
    await setControl(cdp, target, condition.value);
    await expandAll(cdp);
  });
  await prepareEntry(cdp, entry);
}

// Read-only mounted filmstrip props provide full copied paths; input still uses the real button.
export function pagePhotoPaths() {
  const footer = document.querySelector('footer');
  const key = footer && Object.keys(footer).find((name) => name.startsWith('__reactFiber$'));
  for (let fiber = key ? footer[key] : null; fiber; fiber = fiber.return) {
    if (Array.isArray(fiber.memoizedProps?.photos)) return fiber.memoizedProps.photos.map((photo) => photo.path);
  }
  return [];
}
export async function waitForSampleExact(helpers, targetPath, previousSource, timeoutMs = 120000) {
  const started = performance.now();
  let last, reason = 'no_observation';
  do {
    last = await helpers.readExact();
    const source = last?.source;
    if (!source) reason = last?.reason ?? 'no_source';
    else if (source.path !== targetPath) reason = `wrong_source_path: ${source.path}`;
    else if (!source.meta || source.meta.path !== targetPath) reason = 'target_metadata_not_ready';
    else if (!Number.isFinite(source.photoEpoch) || source.nativeReadyEpoch !== source.photoEpoch) reason = 'target_native_epoch_not_ready';
    else if (previousSource?.path !== targetPath && Number.isFinite(previousSource?.photoEpoch) && source.photoEpoch <= previousSource.photoEpoch) reason = 'target_photo_epoch_not_advanced';
    else if (last.analysis?.path !== targetPath) reason = 'target_analysis_source_mismatch';
    else if (last.analysis.photoEpoch !== source.photoEpoch) reason = 'target_analysis_epoch_mismatch';
    else if (last.analysis.pending !== false) reason = 'target_analysis_pending';
    else if (last.analysis.readyEpoch !== source.photoEpoch || !last.analysis.summary) reason = 'target_analysis_not_ready';
    else if (last.current?.version?.photoEpoch !== source.photoEpoch) reason = 'target_current_epoch_mismatch';
    else if (last.current?.version?.geometryRevision !== last.geometryRevision) reason = 'target_geometry_not_ready';
    else if (!last.ready || last.slot?.quality !== 'exact' || !['uploaded', 'covered', 'densityMet'].every((field) => last.slot[field])
      || !['photoEpoch', 'intentSeq', 'geometryRevision', 'viewportSeq'].every((field) => Number.isFinite(last.current?.version?.[field]) && last.slot?.version?.[field] === last.current.version[field])) reason = last.reason ?? 'target_exact_slot_not_ready';
    else return last;
    if (performance.now() - started >= timeoutMs) break;
    await pause(Math.min(60, Math.max(0, timeoutMs - (performance.now() - started))));
  } while (performance.now() - started < timeoutMs);
  throw new Error(`Timed out after ${timeoutMs}ms waiting for exact sample ${targetPath}: ${reason}; last=${JSON.stringify(last)}`);
}
export async function selectSample(cdp, helpers, sample, timeoutMs = 120000) {
  const photos = await cdp.evaluate(pageExpr(pagePhotoPaths));
  const matches = photos.includes(sample.path) ? [sample.path] : photos.filter((photo) => path.basename(photo) === path.basename(sample.path));
  assert.equal(matches.length, 1, `Expected one copied sample path for ${sample.path}, found ${matches.length}`);
  const targetPath = matches[0];
  const previous = await helpers.readExact();
  const title = `${path.basename(targetPath)}（Ctrl/Shift 点击多选）`;
  const selected = await cdp.evaluate(`(() => { const buttons = Array.from(document.querySelectorAll('footer button[title*="多选"]')).filter((el) => el.title === ${JSON.stringify(title)}); if (buttons.length !== 1) return false; buttons[0].click(); return true; })()`);
  assert.ok(selected, `Reviewed sample is not uniquely selectable in the copied project: ${targetPath}`);
  const loaded = await waitForSampleExact(helpers, targetPath, previous?.source, timeoutMs);
  if (sample.sha256) assert.equal(sha256(fs.readFileSync(targetPath)), sample.sha256, 'Loaded copied source is not the reviewed sample');
  return loaded;
}

export async function discoverControls(cdp, catalog, directory, absent = {}, helpers, timeoutMs = 120000, scopeIds = null) {
  const inScope = (entry) => !scopeIds || scopeIds.has(entry.id);
  const observations = new Map();
  const collect = async (context) => {
    await expandAll(cdp);
    const rows = await cdp.evaluate(pageExpr(pageControls));
    for (const row of rows) observations.set(featureId(row), { ...row, context });
    save(path.join(directory, 'rendered-controls.partial.json'), [...observations.values()]);
  };
  for (const tab of ['adjust', 'local', 'clothes', 'portrait']) {
    await selectTab(cdp, tab);
    if (tab === 'adjust') await activateBuiltinProfile(cdp);
    await collect({ tab });
    if (tab === 'adjust' || tab === 'local') {
      for (let axis = 0; axis < 3; axis += 1) { await clickMarked(cdp, 'data-acceptance-hsl-axis', axis); await collect({ tab, hslAxis: axis }); }
      for (const channel of [0, 1, 2, 3, ...(tab === 'adjust' ? ['param'] : [])]) {
        await clickMarked(cdp, 'data-acceptance-curve-channel', channel); await collect({ tab, curveChannel: channel });
      }
      if (tab === 'adjust') {
        const hdr = catalog.entries.find((e) => e.featureKey === 'hdrEnabled');
        await setControl(cdp, hdr, 100); await collect({ tab, hdrEnabled: true });
        await setControl(cdp, hdr, 0);
      }
    }
    if (tab === 'portrait') {
      for (const faceTab of ['face', 'eyes', 'nose', 'mouth', 'eyebrow']) {
        await clickMarked(cdp, 'data-acceptance-face-tab', faceTab); await collect({ tab, faceTab });
      }
      for (const key of ['eyelightPreset', 'facialPreset']) {
        const entry = catalog.entries.find((e) => e.featureKey === key);
        await setControl(cdp, entry, 1); await collect({ tab, prerequisite: `${key}=1` });
        await setControl(cdp, entry, 0);
      }
    }
  }
  // Retry catalog-declared activation through real controls, including linked parents.
  for (const entry of catalog.entries) {
    if (entry.presence === 'schema_only' || observations.has(entry.id) || !entry.prerequisites?.length) continue;
    await applyPrerequisites(cdp, catalog, entry);
    await collect({ tab: entry.tab, prerequisites: entry.prerequisites });
  }
  // RAW as-shot WB and JPEG relative temperature are mutually exclusive UI branches.
  const sampleEntries = catalog.entries.filter((entry) => entry.sampleCondition && entry.presence !== 'schema_only' && inScope(entry));
  const photos = await cdp.evaluate(pageExpr(pagePhotoPaths));
  for (const [keys, extension] of [
    [['temperature'], /\.(jpe?g|png|tiff?|webp)$/i],
    [['kelvin', 'aiDenoiseAmount'], /\.(arw|nef|cr2|cr3|dng|raf|orf|rw2)$/i],
  ]) {
    if (!sampleEntries.some((entry) => keys.includes(entry.featureKey) && !observations.has(entry.id))) continue;
    const candidate = photos.find((photo) => extension.test(photo));
    if (!candidate) continue;
    const loaded = await selectSample(cdp, helpers, { path: candidate }, timeoutMs);
    await resetBaseline(cdp, helpers);
    await selectTab(cdp, 'adjust');
    await collect({ tab: 'adjust', source: loaded.source, sampleCondition: keys });
  }
  const rows = [...observations.values()];
  save(path.join(directory, 'rendered-controls.json'), rows);
  // Keep every expected identity and unresolved condition; absence plans remain caller-owned.
  const observedIds = new Set(rows.map(featureId));
  const expected = catalog.entries.filter((entry) => entry.presence !== 'schema_only' && inScope(entry));
  const missing = expected.filter((entry) => !observedIds.has(entry.id));
  const conditional = missing.filter((entry) => (entry.prerequisites?.length || entry.sampleCondition) && (!absent[entry.id]?.reason || !absent[entry.id]?.positivePlan))
    .map((entry) => ({ id: entry.id, state: 'needs_review', prerequisites: entry.prerequisites, sampleCondition: entry.sampleCondition,
      observedPrerequisites: (entry.prerequisites ?? []).map((condition) => observations.get(featureId({ ...condition, tab: entry.tab })) ?? null),
      reason: 'Not observed after available real UI activation/sample branches; this does not establish absence.' }));
  save(path.join(directory, 'catalog-difference.json'), { observed: observedIds.size, expected: expected.length, missing: missing.map((entry) => entry.id),
    unknown: rows.filter((row) => !catalog.entries.some((entry) => entry.id === featureId(row))), absent, conditional,
    state: conditional.length ? 'needs_review' : 'needs_validation' });
  assert.equal(conditional.length, 0, `Conditional discovery needs review (not absent or passed): ${conditional.map((entry) => entry.id).join(', ')}; see catalog-difference.json`);
  const difference = validateDiscovery(catalog, rows, absent, scopeIds);
  save(path.join(directory, 'catalog-difference.json'), difference);
  return { observations: rows, difference };
}

function distribution(values) {
  const sorted = values.filter((v) => Number.isFinite(v) && v >= 0).sort((a, b) => a - b);
  const at = (q) => sorted.length ? sorted[Math.ceil(q * sorted.length) - 1] : null;
  return { count: sorted.length, p50: at(0.5), p95: at(0.95), max: sorted.at(-1) ?? null };
}
export function performanceSummary(rows) {
  return ['cold', 'warm', 'identity'].map((temperature) => {
    const group = rows.filter((r) => r.temperature === temperature);
    const metric = (name) => distribution(group.map((r) => r.metrics?.[name]));
    return { temperature, sampleCount: group.length, nativeMs: metric('nativeMs'), ortMs: metric('ortMs'), nonOrtMs: metric('nonOrtMs'),
      uiMs: metric('uiMs'), inputQueueMs: metric('inputQueueMs'), nativeLockWaitMs: metric('nativeLockWaitMs'),
      ipcMs: metric('ipcMs'), transferMs: metric('transferMs'), textureUploadMs: metric('textureUploadMs'),
      presentationMs: metric('presentationMs'), glDrawMs: metric('glDrawMs'),
      nonModelNativeViolations: group.filter((r) => r.metrics?.ortMs === 0 && r.metrics.nativeMs >= 5).length,
      modelNonInferenceTargetViolations: group.filter((r) => r.metrics?.ortMs > 0 && r.metrics.nonOrtMs >= 10).length,
      missingMetrics: group.filter((r) => Object.values(r.metrics ?? {}).some((v) => v === null)).length,
    };
  });
}
export function traceMetrics(trace) {
  const t = trace?.timings ?? {};
  const valid = (v) => Number.isFinite(v) && v >= 0 ? v : null;
  const sdk = trace?.totalNativeMs ?? t.totalNativeMs;
  const preflight = trace?.preflightMs ?? t.preflightMs;
  const native = Number.isFinite(sdk) ? sdk + (Number.isFinite(preflight) ? preflight : 0) : null;
  const ort = trace?.ortRunMs ?? trace?.ortMs ?? t.ortRunMs ?? t.ortMs;
  return { nativeMs: valid(native), sdkMs: valid(sdk), preflightMs: valid(preflight), ortMs: valid(ort),
    nonOrtMs: native !== null && Number.isFinite(ort) && ort >= 0 && ort <= native ? native - ort : null,
    uiMs: valid(trace?.inputEventToUiMs ?? trace?.inputToUiMs ?? trace?.clickToUiMs),
    inputQueueMs: valid(trace?.inputQueueMs ?? trace?.acceptanceInputQueueMs), nativeLockWaitMs: valid(t.lockWaitMs), ipcMs: valid(trace?.ipcWallMs),
    transferMs: valid(t.l3TransferMs), textureUploadMs: valid(trace?.texUploadMs), glDrawMs: valid(trace?.glDrawMs),
    presentationMs: valid(Number.isFinite(trace?.tUiPaintMs) && Number.isFinite(trace?.tGlDrawMs) ? trace.tUiPaintMs - trace.tGlDrawMs : null) };
}
export function newCaseReport(entry, testCase) {
  return { id: entry.id, featureKey: entry.featureKey, case: testCase, state: pendingStates(), assertions: [], evidence: [] };
}
export function reviewedSample(manifest, entry) {
  const assignment = manifest?.features?.[entry.id];
  assert.ok(assignment, `No reviewed sample assignment for ${entry.id}; absence needs a reason and positivePlan.`);
  if (assignment.applicable === false) {
    assert.ok(assignment.reason && assignment.positivePlan, `Non-applicable control needs reason and positivePlan: ${entry.id}`);
    return { assignment, sample: null };
  }
  assert.equal(assignment.applicable, true, `Applicability is unreviewed for ${entry.id}`);
  const sample = manifest.samples?.find((s) => s.id === assignment.sampleId);
  assert.ok(sample?.reviewedBy && sample.reviewedAt && sample.sha256 && sample.path, `Sample must be explicitly reviewed: ${entry.id}`);
  assert.equal(sha256(fs.readFileSync(path.resolve(projectRoot, sample.path))), sample.sha256, `Sample SHA changed: ${sample.path}`);
  assert.ok(assignment.targetRoi && Array.isArray(assignment.protectedRois), `Reviewed target/protected regions required: ${entry.id}`);
  assert.ok(assignment.protectedRois.length || assignment.protectionReason, `Empty protected-region list needs an explicit reason: ${entry.id}`);
  assert.ok(assignment.assertions && Object.keys(assignment.assertions).length, `Per-value functional assertions required: ${entry.id}`);
  return { assignment, sample };
}

export function evidenceSample(manifest, entry) {
  assert.equal(manifest.purpose, 'evidence_only', 'Evidence needs an explicitly evidence_only input plan');
  const assignment = manifest.features?.[entry.id];
  assert.ok(assignment, `No evidence input plan for ${entry.id}`);
  const sample = manifest.samples?.find((candidate) => candidate.id === assignment.sampleId);
  assert.ok(sample?.path && /^[a-f0-9]{64}$/.test(sample.sha256), `Evidence input needs a path and declared SHA: ${entry.id}`);
  assert.equal(sha256(fs.readFileSync(path.resolve(projectRoot, sample.path))), sample.sha256, `Evidence source SHA changed: ${sample.path}`);
  assert.ok(assignment.semanticExpectationCandidate && assignment.inputApplicability && assignment.positivePlan, `Evidence needs independent semantic/applicability/follow-up notes: ${entry.id}`);
  return { assignment, sample };
}

export function resolveEvidenceRegions(assignment, frame) {
  const space = assignment.roiCoordinateSpace;
  assert.ok(['committed-rgba-pixels', 'committed-rgba-normalized'].includes(space), 'Evidence ROI must explicitly use committed RGBA coordinates, never source coordinates');
  const resolve = (roi) => {
    if (!roi) return null;
    if (space === 'committed-rgba-pixels') { rgbaDiff(frame, frame, roi); return { ...roi }; }
    assert.ok([roi.x, roi.y, roi.width, roi.height].every(Number.isFinite) && roi.x >= 0 && roi.y >= 0 && roi.width > 0 && roi.height > 0 && roi.x + roi.width <= 1 && roi.y + roi.height <= 1, 'Normalized committed ROI must be within [0,1]');
    // Do not include a neighboring pixel solely because of floating-point noise at an integer boundary.
    const x = Math.floor(roi.x * frame.width + 1e-9), y = Math.floor(roi.y * frame.height + 1e-9);
    const resolved = { x, y, width: Math.ceil((roi.x + roi.width) * frame.width - 1e-9) - x, height: Math.ceil((roi.y + roi.height) * frame.height - 1e-9) - y };
    rgbaDiff(frame, frame, resolved); return resolved;
  };
  return { width: frame.width, height: frame.height, coordinateSpace: 'committed-rgba-pixels', inputCoordinateSpace: space,
    targetRoi: resolve(assignment.targetRoi), protectedRois: (assignment.protectedRois ?? []).map(resolve),
    observationRoi: { x: 0, y: 0, width: frame.width, height: frame.height },
    note: 'Resolved once at baseline committed RGBA dimensions; reused without source-coordinate mapping. Missing ROIs remain needs_review; full-frame observations are not semantic target assertions.' };
}

export function orderedEvidenceEntries(entries) {
  const rank = (entry) => entry.tab === 'adjust' ? 0 : entry.tab === 'portrait' ? 1 : 2;
  return [...entries].sort((a, b) => rank(a) - rank(b));
}

export function assertRecipeContract(actual, contract, baseline) {
  assert.ok(contract?.recipe && Object.keys(contract.recipe).length, 'Per-value expected recipe paths are required for functional acceptance');
  for (const [recipePath, expected] of Object.entries(contract.recipe)) {
    const value = recipePath.split('.').reduce((object, key) => object?.[key], actual);
    if (typeof expected === 'number') assert.ok(Number.isFinite(value) && Math.abs(value - expected) <= 1e-6, `Committed recipe mismatch at ${recipePath}: ${value} != ${expected}`);
    else assert.deepEqual(value, expected, `Committed recipe mismatch at ${recipePath}`);
  }
  const changed = [];
  const compare = (a, b, prefix) => {
    if (JSON.stringify(a) === JSON.stringify(b)) return;
    if (a && b && typeof a === 'object' && typeof b === 'object') {
      for (const key of new Set([...Object.keys(a), ...Object.keys(b)])) compare(a[key], b[key], prefix ? `${prefix}.${key}` : key);
    } else changed.push(prefix);
  };
  if (baseline) compare(baseline, actual, '');
  const allowed = Object.keys(contract.recipe);
  assert.ok(changed.every((key) => allowed.some((path) => key === path || key.startsWith(`${path}.`))), `Unexpected recipe writes: ${changed.filter((key) => !allowed.some((path) => key === path || key.startsWith(`${path}.`))).join(', ')}`);
  return changed;
}

export function rgbaDiff(before, after, roi) {
  assert.equal(before.width, after.width); assert.equal(before.height, after.height);
  assert.ok(roi && [roi.x, roi.y, roi.width, roi.height].every(Number.isInteger), 'ROI must use integer committed RGBA pixels');
  assert.ok(roi.x >= 0 && roi.y >= 0 && roi.width > 0 && roi.height > 0 && roi.x + roi.width <= before.width && roi.y + roi.height <= before.height, 'ROI exceeds committed RGBA; review coordinates at the actual output size');
  let total = 0, max = 0, changed = 0, alphaMax = 0;
  for (let y = roi.y; y < roi.y + roi.height; y += 1) for (let x = roi.x; x < roi.x + roi.width; x += 1) {
    const offset = (y * before.width + x) * 4;
    let pixelMax = 0;
    for (let c = 0; c < 3; c += 1) { const delta = Math.abs(after.rgba[offset + c] - before.rgba[offset + c]); total += delta; max = Math.max(max, delta); pixelMax = Math.max(pixelMax, delta); }
    if (pixelMax > 0) changed += 1;
    alphaMax = Math.max(alphaMax, Math.abs(after.rgba[offset + 3] - before.rgba[offset + 3]));
  }
  return { meanAbsRgb: total / (roi.width * roi.height * 3), maxAbsRgb: max, changedPixels: changed, alphaMax, pixels: roi.width * roi.height };
}
function cropPng(frame, roi, scale, encodePng) {
  rgbaDiff(frame, frame, roi);
  return encodePng(roi.width * scale, roi.height * scale, (x, y) => {
    const i = ((roi.y + Math.floor(y / scale)) * frame.width + roi.x + Math.floor(x / scale)) * 4;
    return [...frame.rgba.subarray(i, i + 4)];
  });
}
export function assertPixelContract(report, contract, diff, baselineIdentity) {
  assert.ok(contract && typeof contract === 'object', `Reviewed assertion missing for ${report.case.name}`);
  assert.ok(Number.isFinite(contract.maxAlphaChange), 'Explicit alpha tolerance required');
  assert.ok(Number.isFinite(contract.maxProtectedMean) && Number.isFinite(contract.maxProtectedPixel), 'Explicit protected-region tolerances required');
  assert.ok(contract.semanticExpectation && typeof contract.semanticExpectation === 'string', 'Reviewed functional/semantic expectation is required');
  assert.ok(baselineIdentity || (Number.isFinite(contract.minTargetMean) && contract.minTargetMean > 0 && Number.isFinite(contract.maxTargetMean)), 'A reviewed bounded effect expectation is required; pixel change alone is incomplete');
  if (baselineIdentity) assert.equal(diff.target.maxAbsRgb, 0, 'Default/zero request must restore the activated baseline exactly');
  if (Number.isFinite(contract.minTargetMean)) assert.ok(diff.target.meanAbsRgb >= contract.minTargetMean, 'Target effect below reviewed expectation');
  if (Number.isFinite(contract.maxTargetMean)) assert.ok(diff.target.meanAbsRgb <= contract.maxTargetMean, 'Target effect exceeds reviewed expectation');
  assert.ok(diff.target.alphaMax <= contract.maxAlphaChange, 'Target alpha changed');
  for (const region of diff.protected) {
    assert.ok(region.meanAbsRgb <= contract.maxProtectedMean && region.maxAbsRgb <= contract.maxProtectedPixel, 'Protected region changed beyond reviewed tolerance');
    assert.ok(region.alphaMax <= contract.maxAlphaChange, 'Protected alpha changed');
  }
  report.assertions.push('exact UI value / current snapshot / reviewed target effect / protected pixels / alpha / reset restoration');
}
export function artifactIdentity(qaAddon = process.env.PM_QA_NATIVE_ADDON) {
  const files = [];
  let nativePath = 'electron/native/pm_napi.node';
  if (qaAddon) {
    assert.ok(path.isAbsolute(qaAddon) && path.extname(qaAddon) === '.node' && fs.statSync(qaAddon).isFile(),
      'PM_QA_NATIVE_ADDON must be an existing absolute .node file');
    nativePath = path.relative(projectRoot, fs.realpathSync(qaAddon));
  }
  function walk(relative) {
    const filename = path.join(projectRoot, relative);
    if (!fs.existsSync(filename)) return;
    if (fs.statSync(filename).isDirectory()) for (const child of fs.readdirSync(filename).sort()) walk(`${relative}/${child}`);
    else files.push(fileIdentity(relative));
  }
  for (const relative of ['electron/dist', 'electron/dist-electron', nativePath, 'config/model-manifest.json', 'config/model-paths.json']) walk(relative);
  return { capturedAt: new Date().toISOString(), sha256: sha256(JSON.stringify(files)), files,
    nativeAddon: { ...files.find(file => file.path === nativePath), qaOverride: Boolean(qaAddon) },
    modelWeights: null, note: 'Build bytes and model-config identity. Actual model-weight/device identities must come from the native run ledger; not inferred from schema SHA.' };
}
export async function readSlotRgba(cdp, helpers, state) {
  const retained = await cdp.send('Runtime.evaluate', { expression: `(() => {
    const ctx = (${helpers.pageViewportContext.toString()})();
    if (!ctx?.slot?.rgba || ctx.slot.contentDigest !== ${JSON.stringify(state.slot.contentDigest)}) return null;
    return ctx.slot;
  })()`, returnByValue: false });
  assert.ok(!retained.exceptionDetails && retained.result?.objectId, 'Exact current RGBA slot disappeared during capture');
  const objectId = retained.result.objectId;
  try {
    // Keep each compressed CDP response below Node WebSocket's 4 MiB inflation limit.
    const chunks = [], chunkBytes = 192 * 1024;
    let raw;
    for (let offset = 0; !raw || offset < raw.width * raw.height * 4; offset += chunkBytes) {
      const response = await cdp.send('Runtime.callFunctionOn', { objectId, returnByValue: true,
        functionDeclaration: `function(offset, count) {
          const bytes = new Uint8Array(this.rgba.buffer, this.rgba.byteOffset, this.rgba.byteLength);
          let data = ''; for (let i = offset; i < Math.min(offset + count, bytes.length); i += 24576)
            data += String.fromCharCode(...bytes.subarray(i, Math.min(i + 24576, offset + count, bytes.length)));
          return { width: this.width, height: this.height, length: bytes.length, offset,
            base64: btoa(data), digest: this.contentDigest, version: this.version };
        }`, arguments: [{ value: offset }, { value: chunkBytes }] });
      assert.ok(!response.exceptionDetails && response.result?.value, 'Retained RGBA chunk read failed');
      const chunk = response.result.value;
      assert.ok(Number.isSafeInteger(chunk.width) && chunk.width > 0 && Number.isSafeInteger(chunk.height) && chunk.height > 0, 'Invalid committed RGBA dimensions');
      assert.equal(chunk.width, state.slot.width, 'Retained frame width differs from exact slot');
      assert.equal(chunk.height, state.slot.height, 'Retained frame height differs from exact slot');
      assert.equal(chunk.length, chunk.width * chunk.height * 4, 'Committed pixels must be packed RGBA8');
      assert.equal(chunk.digest, state.slot.contentDigest, 'Retained frame digest changed during capture');
      assert.deepEqual(chunk.version, state.slot.version, 'Retained frame version changed during capture');
      assert.equal(chunk.offset, offset, 'RGBA chunk offset mismatch');
      if (raw) { assert.equal(chunk.width, raw.width); assert.equal(chunk.height, raw.height); }
      else raw = { width: chunk.width, height: chunk.height, digest: chunk.digest, version: chunk.version };
      const bytes = Buffer.from(chunk.base64, 'base64');
      assert.equal(bytes.length, Math.min(chunkBytes, chunk.length - offset), 'RGBA chunk byte count mismatch');
      chunks.push(bytes);
    }
    const after = await helpers.readExact();
    assert.equal(after.ready, true, 'Exact slot lost readiness during RGBA transfer');
    assert.deepEqual(after.current, state.current, 'Current snapshot/camera changed during RGBA transfer');
    assert.deepEqual(after.source, state.source, 'Native source changed during RGBA transfer');
    assert.deepEqual(after.slot, state.slot, 'Committed slot changed during RGBA transfer');
    return { ...raw, rgba: Buffer.concat(chunks) };
  } finally {
    await cdp.send('Runtime.releaseObject', { objectId });
  }
}
export async function captureRaw(cdp, helpers, directory, name, fastOpts = null) {
  const state = await helpers.waitExact();
  assert.ok(state.source?.meta && state.source.nativeReadyEpoch === state.source.photoEpoch, 'Exact capture needs current native source metadata');
  const raw = await readSlotRgba(cdp, helpers, state);
  const rgba = raw.rgba;
  assert.equal(rgba.length, raw.width * raw.height * 4, 'Committed pixels must be packed RGBA8');
  const rawMetadata = { width: raw.width, height: raw.height, digest: raw.digest, version: raw.version, sha256: sha256(rgba) };
  assert.equal(state.ready, true, 'Capture needs a ready current snapshot');
  assert.equal(state.slot.quality, 'exact');
  for (const field of ['uploaded', 'covered', 'densityMet']) assert.equal(state.slot[field], true, `Exact capture requires ${field}`);
  for (const field of ['photoEpoch', 'intentSeq', 'geometryRevision', 'viewportSeq']) assert.equal(raw.version[field], state.current.version[field], `Raw/current version mismatch: ${field}`);
  assert.equal(state.source.photoEpoch, state.current.version.photoEpoch, 'Capture source epoch differs from current snapshot');
  if (fastOpts?.fast) {
    if (fastOpts.writePng) {
      fs.writeFileSync(path.join(directory, `${name}.png`), helpers.encodePng(raw.width, raw.height, (x, y) => {
        const i = (y * raw.width + x) * 4; return [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]];
      }));
    }
    let projection = null;
    if (fastOpts.checkScreen) {
      const activeBox = await helpers.imageBox();
      const clip = { x: Math.ceil(activeBox.x + 48), y: Math.ceil(activeBox.y + 48), width: Math.floor(activeBox.width - 96), height: Math.floor(activeBox.height - 96) };
      assert.ok(clip.width > 32 && clip.height > 32, 'Screenshot needs a visible image region clear of toolbars');
      const imagePng = await cdp.captureScreenshot({ clip, maxDim: 0 });
      const pixels = decodePng(imagePng);
      const points = await cdp.evaluate(`(() => { const ctx = (${helpers.pageViewportContext.toString()})(); return (${sampleCommittedPixels.toString()})(ctx.slot, ctx.current.view, ${JSON.stringify(state.canvasBox)}, ${JSON.stringify(clip)}, ${pixels.width}, ${pixels.height}); })()`);
      projection = assertScreenshotMatchesSlot(pixels, points);
    }
    const after = await helpers.readExact();
    assert.deepEqual(after.current, state.current, 'Current snapshot/camera changed during capture');
    assert.deepEqual(after.source, state.source, 'Native source changed during capture');
    assert.equal(after.slot.contentDigest, raw.digest, 'Committed frame changed during capture');
    return { width: raw.width, height: raw.height, rgba, sha256: rawMetadata.sha256, state, projection };
  }
  fs.writeFileSync(path.join(directory, `${name}.rgba`), rgba);
  fs.writeFileSync(path.join(directory, `${name}.png`), helpers.encodePng(raw.width, raw.height, (x, y) => {
    const i = (y * raw.width + x) * 4; return [...rgba.subarray(i, i + 4)];
  }));
  save(path.join(directory, `${name}.json`), { state, raw: rawMetadata, projection: null, captureState: 'needs_validation', coordinateSpace: 'committed viewport RGBA8 pixels; not source coordinates' });
  fs.writeFileSync(path.join(directory, `${name}-screen.png`), await cdp.captureScreenshot({ maxDim: 0 }));
  const activeBox = await helpers.imageBox();
  const clip = { x: Math.ceil(activeBox.x + 48), y: Math.ceil(activeBox.y + 48), width: Math.floor(activeBox.width - 96), height: Math.floor(activeBox.height - 96) };
  assert.ok(clip.width > 32 && clip.height > 32, 'Screenshot needs a visible image region clear of toolbars');
  const imagePng = await cdp.captureScreenshot({ clip, maxDim: 0 });
  const pixels = decodePng(imagePng);
  fs.writeFileSync(path.join(directory, `${name}-image-screen.png`), imagePng);
  const points = await cdp.evaluate(`(() => { const ctx = (${helpers.pageViewportContext.toString()})(); return (${sampleCommittedPixels.toString()})(ctx.slot, ctx.current.view, ${JSON.stringify(state.canvasBox)}, ${JSON.stringify(clip)}, ${pixels.width}, ${pixels.height}); })()`);
  const projection = assertScreenshotMatchesSlot(pixels, points);
  const after = await helpers.readExact();
  assert.deepEqual(after.current, state.current, 'Current snapshot/camera changed during capture');
  assert.deepEqual(after.source, state.source, 'Native source changed during capture');
  assert.equal(after.slot.contentDigest, raw.digest, 'Committed frame changed during capture');
  save(path.join(directory, `${name}.json`), { state, projection, raw: rawMetadata, captureState: 'validated',
    coordinateSpace: 'committed viewport RGBA8 pixels; use state.slot.validRect/fullSize/current.view for source mapping' });
  return { width: raw.width, height: raw.height, rgba, sha256: sha256(rgba), state };
}
async function resetBaseline(cdp, helpers) {
  // Use the product reset action. A pristine baseline legitimately has no enabled reset button.
  await cdp.evaluate(`(() => { const button = document.querySelector('button[title="撤销 / 重做 / 重置操作"]'); if (!button) throw new Error('reset menu missing'); button.click(); })()`);
  const reset = await cdp.evaluate(`(() => { const button = Array.from(document.querySelectorAll('button')).find((el) => el.textContent.trim() === '全部重置'); if (!button) throw new Error('reset-all missing'); if (button.disabled) return false; button.click(); return true; })()`);
  if (!reset) await cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 });
  await helpers.waitExact();
  // Face-preset strength is component-local UI state, so explicitly restore its real selector too.
  await selectTab(cdp, 'portrait');
  const preset = buildCatalog().entries.find((e) => e.featureKey === 'facialPreset');
  await setControl(cdp, preset, 0);
  await helpers.waitExact();
}
async function setCurve(cdp, entry, name) {
  const box = await cdp.evaluate(`(() => { const el = ${pageExpr(pageFind, entry)}; if (!el) return null; el.scrollIntoView({block:'center'}); const r=el.getBoundingClientRect(); return {x:r.x,y:r.y,width:r.width,height:r.height}; })()`);
  assert.ok(box, `Curve not rendered: ${entry.id}`);
  const points = { black_endpoint: [[0, 0], [0, 0.2]], white_endpoint: [[1, 1], [1, 0.8]],
    interior_positive: [[0.5, 0.5], [0.5, 0.7]], interior_negative: [[0.5, 0.5], [0.5, 0.3]] }[name];
  assert.ok(points, `Unknown curve operation: ${name}`);
  const screen = ([x, y]) => [box.x + Math.max(1, Math.min(box.width - 1, x * box.width)), box.y + Math.max(1, Math.min(box.height - 1, (1 - y) * box.height))];
  await cdp.drag(...screen(points[0]), ...screen(points[1]), { steps: 5, stepDelayMs: 20 });
  const actual = locateControl(await cdp.evaluate(pageExpr(pageControls)), entry).points;
  assert.ok(actual.some(([x, y]) => Math.abs(x - points[1][0]) < 0.015 && Math.abs(y - points[1][1]) < 0.015), 'Curve point did not reach intended position');
}

export async function runAcceptanceProfile(cdp, opts, sessionDir, helpers) {
  const directory = path.join(sessionDir, 'acceptance'); fs.mkdirSync(directory, { recursive: true });
  const catalog = buildCatalog();
  const manifestBytes = opts.acceptanceSamples ? fs.readFileSync(opts.acceptanceSamples) : null;
  const manifest = manifestBytes ? JSON.parse(manifestBytes.toString('utf8')) : {};
  if (manifestBytes) save(path.join(directory, 'sample-review.loaded.json'), manifest);
  save(path.join(directory, 'catalog.loaded.json'), catalog);
  if (opts.acceptanceSamples) assert.equal(manifest.schemaSha256, catalog.schemaIdentity.sha256, 'Reviewed sample manifest belongs to a different schema; review before replay');
  const evidenceOnly = opts.acceptancePhase === 'evidence';
  const report = { mode: 'acceptance_profile', phase: opts.acceptancePhase, state: pendingStates(), ok: false,
    runnerSourceSHA: opts.runnerSourceSHA, loadedAcceptanceSources,
    collectionState: evidenceOnly ? 'collecting' : undefined, collectionFinished: false,
    schemaIdentity: catalog.schemaIdentity, uiSourceIdentity: catalog.uiSourceIdentity, artifactIdentity: opts.acceptanceArtifactIdentity ?? artifactIdentity(),
    realSampleCount: 0, observedInputCount: 0, cases: [], blocked: [], coverage: {}, coldScope: 'Fresh Electron process + private user-data/SDK cache; OS/driver caches are not claimed cold. Analysis/prerequisite work is retained in logs.',
    performanceContract: catalog.contract, fixtureManifestSha256: manifestBytes ? sha256(manifestBytes) : null };
  const checkpoint = () => save(path.join(directory, 'report.json'), report); checkpoint();
  try {
    if (evidenceOnly) {
      const coldDir = path.join(directory, 'userCold'); fs.mkdirSync(coldDir, { recursive: true });
      report.userCold = { state: pendingStates(), note: 'First already-open exact frame before discovery/reset/setup. Startup timings are in open-quality.json; this is not an inference or visual pass.' };
      try { const cold = await captureRaw(cdp, helpers, coldDir, 'original'); report.userCold.source = cold.state.source; }
      catch (error) { report.userCold.error = error.stack ?? String(error); }
      checkpoint();
    }
    if (!opts.acceptanceDiscoveryAlready || opts.acceptancePhase === 'discovery') {
      try { report.discovery = await discoverControls(cdp, catalog, directory, manifest.absent ?? {}, helpers, opts.timeoutMs,
        opts.acceptanceFeature ? new Set(acceptanceEntries(opts).map((entry) => entry.id)) : null); }
      catch (error) { if (!evidenceOnly) throw error; report.discoveryError = error.stack ?? String(error); }
      try { await resetBaseline(cdp, helpers); }
      catch (error) { if (!evidenceOnly) throw error; report.discoveryResetError = error.stack ?? String(error); }
      checkpoint();
    }
    if (opts.acceptancePhase === 'discovery') { report.ok = true; checkpoint(); return { result: report, checkpoint }; }
    const entries = acceptanceEntries(opts);
    for (const entry of entries) report.coverage[entry.id] = { plannedCases: plannedCases(entry).length, recordedCases: 0, state: pendingStates() };
    const rows = [];
    const samples = new Set();
    let firstMeasuredEdit = true;
    for (const entry of entries) {
      let assignment, sample;
      try { ({ assignment, sample } = evidenceOnly ? evidenceSample(manifest, entry) : reviewedSample(manifest, entry)); }
      catch (error) { report.blocked.push({ id: entry.id, reason: error.message, positivePlan: 'Review suitable existing local sample and complete per-value effect/protection assertions.' }); checkpoint(); continue; }
      if (!sample) { report.blocked.push({ id: entry.id, reason: assignment.reason, positivePlan: assignment.positivePlan }); checkpoint(); continue; }
      let analysisPreparation;
      try {
        const started = performance.now();
        const loaded = await selectSample(cdp, helpers, sample, opts.timeoutMs);
        analysisPreparation = { measuredAfterAnalysis: true, waitMs: performance.now() - started, ...loaded.analysis,
          version: loaded.current.version };
      } catch (error) {
        if (!evidenceOnly) throw error;
        report.blocked.push({ id: entry.id, reason: error.stack ?? String(error), positivePlan: assignment.positivePlan }); checkpoint(); continue;
      }
      samples.add(sample.id); report.observedInputCount = samples.size;
      if (!evidenceOnly) report.realSampleCount = samples.size;
      const tests = plannedCases(entry);
      // Performance/function keep their nonzero-first activation; evidence follows the explicit signed/0/50/100 plan.
      if (!evidenceOnly) tests.sort((a, b) => Number(a.value === 0 || a.value === entry.defaultValue) - Number(b.value === 0 || b.value === entry.defaultValue));
      for (const testCase of tests) for (let repeat = 0; repeat < (opts.acceptancePhase === 'performance' ? opts.acceptanceRepeats : 1); repeat += 1) {
        const item = newCaseReport(entry, testCase); item.sampleId = sample.id; item.repeat = repeat;
        item.analysisPreparation = analysisPreparation;
        item.label = entry.label; item.group = `${entry.tab}/${entry.section ?? entry.parent}`;
        if (evidenceOnly) {
          item.collectionState = 'collecting'; item.inputApplicability = assignment.inputApplicability;
          item.semanticExpectationCandidate = assignment.semanticExpectationCandidate;
          item.positivePlan = assignment.positivePlan; item.runtimeApplicability = 'needs_review';
          item.baselineRole = 'Activated reset baseline for the same input and prerequisites; not a gold output or approved target';
        }
        item.directory = `${entry.id.replaceAll('/', '__').replaceAll(':', '-')}/${testCase.name}-${repeat}`;
        const caseDir = path.join(directory, item.directory); fs.mkdirSync(caseDir, { recursive: true });
        report.cases.push(item); if (!opts.acceptanceFastCapture) checkpoint();
        const fastCap = opts.acceptanceFastCapture ? { fast: true, writePng: false, checkScreen: false } : null;
        const fastOut = opts.acceptanceFastCapture ? { fast: true, writePng: true, checkScreen: false } : null;
        const hasPrereqs = Boolean((entry.prerequisites?.length ?? 0) + (assignment.prerequisites?.length ?? 0));
        let original = null;
        try {
          await resetBaseline(cdp, helpers);
          original = evidenceOnly ? await captureRaw(cdp, helpers, caseDir, 'original', fastCap) : null;
          await prepareEntry(cdp, entry);
          await applyPrerequisites(cdp, catalog, entry);
          for (const condition of assignment.prerequisites ?? []) {
            const target = catalog.entries.find((e) => e.id === condition.id); assert.ok(target, `Unknown reviewed prerequisite: ${condition.id}`);
            await prepareEntry(cdp, target); await setControl(cdp, target, condition.value);
          }
          await prepareEntry(cdp, entry); await helpers.waitExact();
          const baseline = (!hasPrereqs && opts.acceptanceFastCapture && original)
            ? (fs.writeFileSync(path.join(caseDir, 'baseline.png'), helpers.encodePng(original.width, original.height, (x, y) => {
                const i = (y * original.width + x) * 4; return [original.rgba[i], original.rgba[i + 1], original.rgba[i + 2], original.rgba[i + 3]];
              })), original)
            : await captureRaw(cdp, helpers, caseDir, 'baseline', fastOut);
          const regions = evidenceOnly ? resolveEvidenceRegions(assignment, baseline) : assignment;
          save(path.join(caseDir, 'resolved-regions.json'), regions);
          if (original) assert.deepEqual(baseline.state.source, original.state.source, 'Source changed during prerequisites');
          const baselineControl = locateControl(await cdp.evaluate(pageExpr(pageControls)), entry);
          // Observe the real DOM event timestamp; this does not alter product handlers or native state.
          await cdp.evaluate(`(() => { window.__pmAcceptanceInput = null; if (!window.__pmAcceptanceListening) { window.__pmAcceptanceListening = true; for (const type of ['keydown','click','mousedown']) document.addEventListener(type, (event) => { if (event.target?.closest('aside')) window.__pmAcceptanceInput = { type, eventMs: event.timeStamp, observedMs: performance.now() }; }, true); } })()`);
          const beforeTrace = await cdp.evaluate('window.__pmPerfLastTrace?.traceId ?? 0');
          const beforeVersion = baseline.state.current.version;
          const action = entry.kind === 'curve' ? (await setCurve(cdp, entry, testCase.value), { inputChanged: true }) : await setControl(cdp, entry, testCase.value);
          const state = await helpers.waitExact();
          if (action.inputChanged) assert.notDeepEqual(state.current.version, beforeVersion, 'Input never committed a new current snapshot');
          const trace = action.inputChanged ? await helpers.waitTrace(beforeTrace, entry) : null;
          const inputEvent = await cdp.evaluate('window.__pmAcceptanceInput');
          if (trace && inputEvent && trace.tClickMs >= inputEvent.eventMs) {
            trace.acceptanceInputQueueMs = trace.tClickMs - inputEvent.eventMs;
            trace.acceptanceInputQueueBoundary = 'DOM input event timestamp to recorded interaction start (numeric editor/preset/curve)';
          }
          item.trace = trace; save(path.join(caseDir, 'trace.json'), trace);
          const requestChain = await cdp.evaluate('window.__pmPerfRequestChains?.at(-1) ?? null');
          if (requestChain) { item.requestChain = requestChain; save(path.join(caseDir, 'request-chain.json'), requestChain); }
          if (evidenceOnly) {
            item.runtimeSupportReport = await cdp.evaluate(`(() => {
              const aside = document.querySelector('aside'); const key = aside && Object.keys(aside).find((name) => name.startsWith('__reactFiber$'));
              const stack = key ? [aside[key]] : [], seen = new Set(), features = [];
              while (stack.length && seen.size < 30000) { const fiber = stack.pop(); if (!fiber || seen.has(fiber)) continue; seen.add(fiber);
                const feature = fiber.memoizedProps?.feature;
                if (feature?.featureKey && feature.status && feature.reason !== undefined) features.push(feature);
                if (fiber.child) stack.push(fiber.child); if (fiber.sibling) stack.push(fiber.sibling);
              }
              return { status: features.length ? 'needs_review' : 'missing', features, provenance: 'Read-only mounted BodySupportHint props from native bodySupport; model source/device identity still requires native ledger', visibleStatusText: Array.from(aside?.querySelectorAll('[role="status"]') ?? []).map((el) => el.textContent) };
            })()`);
            save(path.join(caseDir, 'runtime-support.json'), item.runtimeSupportReport);
          }
          const output = await captureRaw(cdp, helpers, caseDir, 'output', fastOut);
          assert.deepEqual(output.state.source, baseline.state.source, 'Input changed the active native source');
          item.evidence = ['baseline.png', 'output.png', 'trace.json', 'resolved-regions.json'];
          if (!opts.acceptanceFastCapture) item.evidence.push('baseline.rgba', 'baseline-screen.png', 'output.rgba', 'output-screen.png');
          if (evidenceOnly) item.evidence.push('runtime-support.json');
          item.diff = { target: regions.targetRoi ? rgbaDiff(baseline, output, regions.targetRoi) : null, protected: regions.protectedRois.map((roi) => rgbaDiff(baseline, output, roi)) };
          if (evidenceOnly) {
            item.diff.observation = rgbaDiff(baseline, output, regions.observationRoi);
            item.diff.prerequisites = rgbaDiff(original, baseline, regions.observationRoi);
            item.diff.fromOriginal = rgbaDiff(original, output, regions.observationRoi);
          }
          const scale = assignment.roiZoom ?? 4;
          assert.ok(Number.isInteger(scale) && scale > 0 && scale <= 16, 'ROI zoom must be an integer from 1 to 16');
          if (!opts.acceptanceFastCapture) {
            if (regions.targetRoi) for (const [name, frame] of [['baseline', baseline], ['output', output]]) fs.writeFileSync(path.join(caseDir, `${name}-target-${scale}x.png`), cropPng(frame, regions.targetRoi, scale, helpers.encodePng));
            for (const [index, roi] of regions.protectedRois.entries()) for (const [name, frame] of [['baseline', baseline], ['output', output]]) fs.writeFileSync(path.join(caseDir, `${name}-protected-${index}-${scale}x.png`), cropPng(frame, roi, scale, helpers.encodePng));
          }
          fs.writeFileSync(path.join(caseDir, 'pixel-difference-8x.png'), helpers.encodePng(output.width, output.height, (x, y) => {
            const i = (y * output.width + x) * 4; return [Math.min(255, Math.abs(output.rgba[i] - baseline.rgba[i]) * 8), Math.min(255, Math.abs(output.rgba[i + 1] - baseline.rgba[i + 1]) * 8), Math.min(255, Math.abs(output.rgba[i + 2] - baseline.rgba[i + 2]) * 8), 255];
          }));
          item.roiZoom = scale; item.differenceGain = 8; item.trace = trace;
          if (opts.acceptancePhase === 'performance') item.metrics = traceMetrics(trace);
          item.temperature = !action.inputChanged ? 'identity' : firstMeasuredEdit ? 'cold' : 'warm';
          if (action.inputChanged) firstMeasuredEdit = false;
          rows.push(item);
          if (opts.acceptancePhase === 'function') {
            assertRecipeContract(output.state.recipe, assignment.assertions[testCase.name], baseline.state.recipe);
          }
          await resetBaseline(cdp, helpers);
          let restored = null;
          if (hasPrereqs) {
            await prepareEntry(cdp, entry); await applyPrerequisites(cdp, catalog, entry);
            for (const condition of assignment.prerequisites ?? []) {
              const target = catalog.entries.find((e) => e.id === condition.id); await prepareEntry(cdp, target); await setControl(cdp, target, condition.value);
            }
            await prepareEntry(cdp, entry);
            restored = await captureRaw(cdp, helpers, caseDir, 'restored', fastCap);
          } else {
            restored = await captureRaw(cdp, helpers, caseDir, 'restored', fastCap);
          }
          assert.equal(restored.sha256, baseline.sha256, 'Reset did not restore the exact activated baseline pixels');
          assert.deepEqual(restored.state.recipe, baseline.state.recipe, 'Reset did not restore baseline recipe/curves/local state');
          assert.deepEqual(restored.state.source, baseline.state.source, 'Reset changed source identity');
          if (!opts.acceptanceFastCapture) item.evidence.push('restored.rgba', 'restored.png', 'restored-screen.png');
          if (evidenceOnly) {
            for (const name of ['observation', 'prerequisites', 'fromOriginal']) assert.equal(item.diff[name].alphaMax, 0, `Evidence requires zero full-frame alpha error: ${name}`);
            if (entry.kind !== 'curve' && testCase.value === baselineControl.value) assert.equal(item.diff.observation.maxAbsRgb, 0, 'Default/zero evidence must exactly match activated baseline');
            item.invariants = 'pass'; item.collectionState = 'needs_review';
            item.assertions.push('exact density/version/source / full-frame zero alpha error / identity pixels / reset restoration; no semantic or visual acceptance');
          }
          const identity = entry.kind !== 'curve' && testCase.value === baselineControl.value;
          if (opts.acceptancePhase === 'function') {
            assertPixelContract(item, assignment.assertions[testCase.name], item.diff, identity);
            item.state.function = 'pass';
          }
          // Visual always remains pending. Performance is a separate measurement, never a side effect of functional replay.
          if (opts.acceptancePhase === 'performance' && action.inputChanged && Object.entries(item.metrics).every(([key, value]) => key === 'preflightMs' || value !== null)) {
            item.state.performance = item.metrics.ortMs === 0 && item.metrics.nativeMs >= 5 ? 'fail' : 'measured';
          }
          save(path.join(caseDir, 'result.json'), item); if (!opts.acceptanceFastCapture) checkpoint();
        } catch (error) {
          if (evidenceOnly) { item.collectionState = 'failed'; item.invariants = 'fail'; }
          else item.state[opts.acceptancePhase] = 'fail';
          item.error = error.stack ?? String(error);
          if (evidenceOnly && !fs.existsSync(path.join(caseDir, 'output.rgba'))) {
            item.failureObservation = 'failed-output (unvalidated current slot, not an accepted output)';
            try { await captureRaw(cdp, { ...helpers, waitExact: helpers.readExact }, caseDir, 'failed-output', fastOut); }
            catch (captureError) { item.failureObservationError = captureError.message; }
          }
          try { fs.writeFileSync(path.join(caseDir, 'failed-screen.png'), await cdp.captureScreenshot({ maxDim: 0 })); }
          catch (captureError) { item.failureCaptureError = captureError.message; }
          save(path.join(caseDir, 'result.json'), item); checkpoint(); if (!evidenceOnly) throw error;
        } finally {
          if (evidenceOnly) {
            try {
              if (!opts.acceptanceFastCapture || hasPrereqs || item.error) {
                await resetBaseline(cdp, helpers);
                const reset = await captureRaw(cdp, helpers, caseDir, 'reset', fastCap);
                if (original) {
                  assert.equal(reset.sha256, original.sha256, 'Cleanup reset did not restore pristine original pixels');
                  assert.deepEqual(reset.state.recipe, original.state.recipe, 'Cleanup reset did not restore pristine recipe');
                  assert.deepEqual(reset.state.source, original.state.source, 'Cleanup reset changed source identity');
                }
              }
              item.cleanupState = original ? 'restored_exactly' : 'captured_without_original';
            }
            catch (error) { item.cleanupError = error.stack ?? String(error); item.collectionState = 'failed'; item.invariants = 'fail'; }
            save(path.join(caseDir, 'result.json'), item); if (!opts.acceptanceFastCapture) checkpoint();
          }
        }
      }
      report.coverage[entry.id] = { plannedCases: tests.length, recordedCases: report.cases.filter((c) => c.id === entry.id).length,
        collectedCases: report.cases.filter((c) => c.id === entry.id && c.collectionState === 'needs_review').length,
        failedCases: report.cases.filter((c) => c.id === entry.id && (c.error || c.cleanupError)).length, state: pendingStates() };
      checkpoint();
    }
    if (opts.acceptancePhase === 'performance') report.metrics = entries.map((entry) => ({ id: entry.id, distributions: performanceSummary(rows.filter((row) => row.id === entry.id)),
      cases: plannedCases(entry).map((test) => ({ name: test.name, distributions: performanceSummary(rows.filter((row) => row.id === entry.id && row.case.name === test.name)) })) }));
    if (evidenceOnly) {
      report.collectionFinished = true;
      report.collectionState = report.blocked.length || report.discoveryError || report.discoveryResetError || report.userCold?.error || report.cases.some((item) => item.collectionState !== 'needs_review') ? 'incomplete' : 'needs_review';
      report.review = 'Function/visual/performance remain pending. Input suitability, runtime model source, protected ROIs and semantics need parent review; a pixel change is never acceptance.';
      assert.equal(report.artifactIdentity.sha256, artifactIdentity().sha256, 'Built app/model configuration changed during evidence collection');
      checkpoint(); return { result: report, checkpoint };
    }
    assert.equal(report.blocked.length, 0, `Acceptance incomplete: ${report.blocked.length} controls need suitable samples or positive follow-up; see report.json`);
    if (opts.acceptancePhase === 'function') report.state.function = report.cases.every((item) => item.state.function === 'pass') ? 'pass' : 'pending';
    else {
      const measured = report.cases.filter((item) => item.temperature !== 'identity');
      report.state.performance = measured.some((item) => item.state.performance === 'fail') ? 'fail'
        : measured.length && measured.every((item) => item.state.performance === 'measured') ? 'measured' : 'pending';
      assert.notEqual(report.state.performance, 'fail', 'Non-model native latency violates <5ms contract');
    }
    assert.equal(report.artifactIdentity.sha256, artifactIdentity().sha256, 'Built app/model configuration changed during acceptance; evidence must bind to one artifact');
    report.ok = true; checkpoint(); return { result: report, checkpoint };
  } catch (error) { report.error = error.stack ?? String(error); checkpoint(); throw error; }
  finally { await resetBaseline(cdp, helpers).catch((error) => { report.resetError = error.message; if (evidenceOnly) report.collectionState = 'incomplete'; checkpoint(); }); }
}

export function acceptanceEntries(opts) {
  assert.ok(opts.acceptanceStart == null || opts.acceptanceFeature == null,
    '--acceptance-start cannot be combined with --acceptance-feature');
  const catalog = buildCatalog();
  const requested = opts.acceptanceFeature
    ? opts.acceptanceFeature.split(',').map((s) => s.trim()).filter(Boolean)
    : null;
  const requestedSet = requested ? new Set(requested) : null;
  const entries = catalog.entries.filter((e) => e.presence !== 'schema_only' && (!requestedSet || requestedSet.has(e.id)));
  if (requested) {
    const found = new Set(entries.map((e) => e.id));
    for (const id of requested) assert.ok(found.has(id), `Unknown acceptance feature: ${id}`);
  } else {
    assert.ok(entries.length, `Unknown acceptance feature: ${opts.acceptanceFeature}`);
  }
  const ordered = opts.acceptancePhase === 'evidence' ? orderedEvidenceEntries(entries) : entries;
  if (opts.acceptanceStart == null) return ordered;
  const start = ordered.findIndex((entry) => entry.id === opts.acceptanceStart);
  assert.ok(start >= 0, `Unknown acceptance start: ${opts.acceptanceStart}; expected an exact rendered entry.id`);
  return ordered.slice(start);
}
export { acceptanceRoot };
