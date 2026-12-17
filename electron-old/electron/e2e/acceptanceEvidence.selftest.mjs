import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { acceptanceRoot, buildCatalog, pendingStates, projectRoot, sha256 } from './acceptanceCatalog.mjs';
import { artifactIdentity, evidenceSample, resolveEvidenceRegions, runAcceptanceProfile } from './acceptanceProfile.mjs';
import { buildSyntheticPng, pageReadonlyAnalysis, parseCliArgs, runnerSourceSHA } from './run_gui_e2e.mjs';

const catalog = buildCatalog();
const entry = catalog.entries.find((candidate) => candidate.featureKey === 'skinGlow');
const preset = catalog.entries.find((candidate) => candidate.featureKey === 'facialPreset');
const directory = fs.mkdtempSync(path.join(acceptanceRoot, 'evidence-cpu-selftest-'));
const source = path.join(directory, 'synthetic-source.txt'); fs.writeFileSync(source, 'synthetic test source, not a user image');
const plan = { purpose: 'evidence_only', schemaSha256: catalog.schemaIdentity.sha256,
  samples: [{ id: 'synthetic', path: path.relative(projectRoot, source), sha256: sha256(fs.readFileSync(source)) }],
  features: { [entry.id]: { applicable: false, sampleId: 'synthetic', inputApplicability: { status: 'needs_review', positiveEvidence: 'missing_confirmed_positive' },
    semanticExpectationCandidate: 'Synthetic negative observation, never semantic acceptance', positivePlan: 'Parent reviews real positive input',
    roiCoordinateSpace: 'committed-rgba-normalized', targetRoi: null, protectedRois: [], assertions: {} } } };
const manifest = path.join(directory, 'input-plan.json'); fs.writeFileSync(manifest, JSON.stringify(plan));
assert.equal(evidenceSample(plan, entry).sample.id, 'synthetic', 'Explicit missing-positive negative observations must still collect');
assert.throws(() => evidenceSample({ ...plan, purpose: 'function' }, entry), /evidence_only/);
const frame = { width: 7, height: 5, rgba: Buffer.alloc(7 * 5 * 4) };
const regions = resolveEvidenceRegions({ roiCoordinateSpace: 'committed-rgba-normalized', targetRoi: { x: 0.25, y: 0.2, width: 0.5, height: 0.4 }, protectedRois: [{ x: 0, y: 0, width: 1 / 7, height: 1 / 5 }] }, frame);
assert.deepEqual(regions.targetRoi, { x: 1, y: 1, width: 5, height: 2 });
assert.deepEqual(regions.protectedRois, [{ x: 0, y: 0, width: 1, height: 1 }]);
assert.equal(resolveEvidenceRegions(plan.features[entry.id], frame).targetRoi, null, 'No fabricated full-frame semantic target');
assert.throws(() => resolveEvidenceRegions({ roiCoordinateSpace: 'source-normalized', protectedRois: [] }, frame), /never source/);
assert.throws(() => resolveEvidenceRegions({ roiCoordinateSpace: 'committed-rgba-normalized', targetRoi: { x: 0.8, y: 0, width: 0.5, height: 1 } }, frame), /within/);
assert.throws(() => resolveEvidenceRegions({ roiCoordinateSpace: 'committed-rgba-pixels', targetRoi: { x: 0.5, y: 0, width: 1, height: 1 } }, frame), /integer/);
assert.equal(parseCliArgs(['--dry-run', '--acceptance-profile', '--acceptance-phase=evidence']).acceptancePhase, 'evidence');
assert.throws(() => parseCliArgs(['--dry-run', '--acceptance-profile', '--output-dir=/tmp/invalid-qa-root']), /inside native-v8/);
assert.throws(() => parseCliArgs(['--dry-run', '--mixed-preview-profile', '--open-dir=.', '--output-dir=/tmp/invalid-qa-root']), /inside ml\/qa/);

const controller = { activePhotoPath: source, photoEpoch: 2 };
const summary = { sourceWidth: 16, facesCount: 0, hasMasks: false };
const props = { children: [{ props: { aiBusy: true } }, { props: { photos: [{ path: source }], activeIndex: 0 } }] };
const app = { memoizedState: { memoizedState: summary } };
const canvas = { __reactFiber$cpu: { return: { memoizedProps: props, return: app } } };
assert.equal(pageReadonlyAnalysis(canvas, controller).readyEpoch, null);
props.children[0].props.aiBusy = false;
assert.equal(pageReadonlyAnalysis(canvas, controller).readyEpoch, 2, 'Zero detected faces/masks is still completed analysis');
props.children[1].props.photos[0].path = 'different-source.jpg';
assert.equal(pageReadonlyAnalysis(canvas, controller).readyEpoch, null, 'Another source cannot lend its React analysis to the target');
props.children[1].props.photos[0].path = source; app.memoizedState.memoizedState = null;
assert.equal(pageReadonlyAnalysis(canvas, controller).readyEpoch, null, 'Not busy without a result is not ready');

function mockSession(failure) {
  let value = 0, version = 1;
  const rgba = () => Buffer.from(Array.from({ length: 16 * 16 }, () => [20 + value, 20 + value, 20 + value, failure === 'alpha' && value === 50 ? 254 : 255]).flat());
  const state = () => ({ ready: true, current: { version: { photoEpoch: 1, intentSeq: version, geometryRevision: 1, viewportSeq: 1 }, view: { zoom: 1 } },
    source: { path: source, meta: { path: source, width: 16, height: 16 }, photoEpoch: 1, nativeReadyEpoch: 1 }, recipe: { params: { skinGlow: value }, curves: [], localCurves: [] },
    analysis: { path: source, photoEpoch: 1, readyEpoch: 1, pending: false, summary: { sourceWidth: 16, facesCount: 0, hasMasks: false } }, geometryRevision: 1,
    canvasBox: { x: 0, y: 0, width: 160, height: 160 },
    slot: { width: 16, height: 16, version: { photoEpoch: 1, intentSeq: version, geometryRevision: 1, viewportSeq: 1 }, contentDigest: sha256(rgba()), quality: 'exact', uploaded: true, covered: true, densityMet: !(failure === 'density' && value === 50) } });
  const cdp = {
    async evaluate(expression) {
      if (expression.startsWith('(function pagePhotoPaths(')) return [source];
      if (expression.includes('(function sampleCommittedPixels(')) {
        const points = [];
        for (let y = 1; y <= 12; y++) for (let x = 1; x <= 12; x++) points.push({ x, y, rgb: [20 + value, 20 + value, 20 + value] });
        return points;
      }
      if (expression.startsWith('(function pageControls(')) return [{ ...entry, value, disabled: false }, { ...preset, value: 0, disabled: false }];
      if (expression.includes('全部重置')) { value = 0; version++; return true; }
      if (expression.includes('return closed.length + children.length')) return 0;
      if (expression.includes('Read-only mounted BodySupportHint')) return { status: 'missing', features: [] };
      if (expression === 'window.__pmAcceptanceInput') return null;
      if (expression === 'window.__pmPerfLastTrace?.traceId ?? 0') return version;
      return true;
    },
    async send(method, parameters) {
      if (method === 'Runtime.evaluate') { this.retained = { width: 16, height: 16, rgba: rgba(), contentDigest: sha256(rgba()), version: state().current.version }; return { result: { objectId: 'slot' } }; }
      if (method === 'Runtime.callFunctionOn') {
        const read = vm.runInNewContext(`(${parameters.functionDeclaration})`, { Uint8Array, btoa });
        return { result: { value: read.apply(this.retained, parameters.arguments.map((arg) => arg.value)) } };
      }
      if (method === 'Runtime.releaseObject') { this.retained = null; return {}; }
      if (method === 'Input.insertText') { value = Number(parameters.text); if (!(failure === 'version' && value === 50)) version++; }
    },
    async captureScreenshot() { return buildSyntheticPng(16, 16, (x, y) => [...rgba().subarray((y * 16 + x) * 4, (y * 16 + x) * 4 + 4)]); },
  };
  return { cdp, helpers: { encodePng: buildSyntheticPng, pageViewportContext() {}, imageBox: async () => ({ x: 0, y: 0, width: 160, height: 160 }),
    waitExact: async () => state(), readExact: async () => state(), waitTrace: async () => { if (failure === 'trace' && value === 50) throw new Error('synthetic missing trace'); return { traceId: version, totalNativeMs: 2, ortMs: 0 }; } } };
}
const artifacts = artifactIdentity();
const candidate = path.join(directory, 'synthetic-candidate.node');
fs.writeFileSync(candidate, 'synthetic addon identity; never loaded');
const candidateArtifacts = artifactIdentity(candidate);
assert.equal(candidateArtifacts.nativeAddon.sha256, sha256(fs.readFileSync(candidate)));
assert.equal(candidateArtifacts.nativeAddon.qaOverride, true);
assert.equal(candidateArtifacts.files.some(file => file.path === 'electron/native/pm_napi.node'), false);
assert.notEqual(candidateArtifacts.sha256, artifacts.sha256);
fs.appendFileSync(candidate, ' changed');
assert.notEqual(artifactIdentity(candidate).sha256, candidateArtifacts.sha256, 'Changed candidate bytes must invalidate the artifact identity');
const previousOverride = process.env.PM_QA_NATIVE_ADDON;
try {
  process.env.PM_QA_NATIVE_ADDON = candidate;
  assert.equal(artifactIdentity().nativeAddon.sha256, sha256(fs.readFileSync(candidate)), 'Seal the addon selected by the child environment');
} finally {
  if (previousOverride === undefined) delete process.env.PM_QA_NATIVE_ADDON;
  else process.env.PM_QA_NATIVE_ADDON = previousOverride;
}
assert.throws(() => artifactIdentity('relative.node'), /absolute/);
assert.throws(() => artifactIdentity(source), /absolute .node/);
assert.throws(() => artifactIdentity(path.join(directory, 'missing.node')));
for (const failure of ['alpha', 'density', 'version', 'trace', null]) {
  const session = path.join(directory, failure ?? 'complete'); fs.mkdirSync(session);
  const mock = mockSession(failure);
  const { result } = await runAcceptanceProfile(mock.cdp, { acceptancePhase: 'evidence', acceptanceSamples: manifest, acceptanceFeature: entry.id,
    acceptanceDiscoveryAlready: true, acceptanceArtifactIdentity: artifacts, runnerSourceSHA }, session, mock.helpers);
  assert.equal(result.cases.length, 3, 'One failed value must not abort remaining values');
  assert.deepEqual(result.cases.map((item) => item.case.value), [0, 50, 100]);
  assert.deepEqual(result.state, pendingStates()); assert.equal(result.ok, false, 'Evidence must never report acceptance passed');
  assert.equal(result.collectionFinished, true); assert.equal(result.runnerSourceSHA, runnerSourceSHA);
  assert.ok(result.cases.every((item) => item.analysisPreparation.measuredAfterAnalysis && item.analysisPreparation.readyEpoch === 1));
  assert.equal(result.userCold.source.path, source, 'First original remains captured before sample-analysis preparation');
  assert.ok(result.cases.every((item) => Object.values(item.state).every((value) => value === 'pending')));
  const failed = result.cases[1], last = result.cases[2];
  assert.equal(last.collectionState, 'needs_review', 'Final value still collected after prior failure');
  assert.equal(last.cleanupState, 'restored_exactly');
  assert.ok(fs.existsSync(path.join(session, 'acceptance', last.directory, 'output.rgba')));
  assert.ok(fs.existsSync(path.join(session, 'acceptance', last.directory, 'restored.rgba')));
  if (failure) {
    assert.equal(result.collectionState, 'incomplete'); assert.equal(failed.collectionState, 'failed');
    assert.match(failed.error, { alpha: /zero full-frame alpha/, density: /densityMet/, version: /never committed a new/, trace: /missing trace/ }[failure]);
    const failedFrame = ['version', 'trace'].includes(failure) ? 'failed-output.rgba' : 'output.rgba';
    assert.ok(fs.existsSync(path.join(session, 'acceptance', failed.directory, failedFrame)), 'Failed raw frame is preserved without claiming validation');
    assert.ok(fs.existsSync(path.join(session, 'acceptance', failed.directory, 'failed-screen.png')));
    assert.equal(failed.cleanupState, 'restored_exactly');
  } else {
    assert.equal(result.collectionState, 'needs_review');
    assert.ok(result.cases.every((item) => item.diff.target === null && item.invariants === 'pass'));
  }
}
console.log(JSON.stringify({ ok: true, type: 'synthetic CDP / CPU only, no app or models', directory, runnerSourceSHA,
  checked: ['negative candidate collection without numeric spec', 'normalized committed ROI resolved once', 'source ROI rejection', 'QA root guards retained', 'alpha/density/version/trace failures preserve raw and continue', 'exact reset after every value', 'all acceptance states pending', 'process-loaded runner SHA'] }, null, 2));
