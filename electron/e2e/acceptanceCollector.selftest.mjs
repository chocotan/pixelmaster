import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';
import { acceptanceRoot, buildCatalog, featureId, plannedCases, sha256 } from './acceptanceCatalog.mjs';
import { discoverControls, selectSample, waitForSampleExact } from './acceptanceProfile.mjs';

function exactState(sourcePath, epoch = 2) {
  const version = { photoEpoch: epoch, intentSeq: 7, geometryRevision: 3, viewportSeq: 4 };
  return { ready: true, source: { path: sourcePath, meta: { path: sourcePath }, photoEpoch: epoch, nativeReadyEpoch: epoch },
    analysis: { path: sourcePath, photoEpoch: epoch, readyEpoch: epoch, pending: false, summary: { sourceWidth: 16, facesCount: 0, hasMasks: false } },
    geometryRevision: version.geometryRevision,
    current: { version }, slot: { version: { ...version }, quality: 'exact', uploaded: true, covered: true, densityMet: true } };
}

export async function runCollectorAsyncChecks() {
  const directory = fs.mkdtempSync(path.join(acceptanceRoot, 'collector-cpu-selftest-'));
  const targetPath = path.join(directory, 'picked.jpg');
  fs.writeFileSync(targetPath, 'Synthetic CPU test bytes; not a photograph');
  const old = exactState(path.join(directory, 'old', 'picked.jpg'), 1);
  const good = exactState(targetPath);
  const staleSlot = structuredClone(good); staleSlot.slot.version.photoEpoch = 1;
  const loading = structuredClone(good); loading.source.nativeReadyEpoch = -1;
  const wrongMeta = structuredClone(good); wrongMeta.source.meta.path = old.source.path;
  const pending = structuredClone(good); pending.analysis.pending = true; pending.analysis.readyEpoch = null;
  const wrongAnalysis = structuredClone(good); wrongAnalysis.analysis = old.analysis;
  const oldAnalysisEpoch = structuredClone(good); oldAnalysisEpoch.analysis.photoEpoch = 1;
  const notAnalyzed = structuredClone(good); notAnalyzed.analysis.readyEpoch = null; notAnalyzed.analysis.summary = null;
  const staleGeometry = structuredClone(good); staleGeometry.geometryRevision++;
  const newFrame = structuredClone(good); newFrame.current.version.geometryRevision++; newFrame.current.version.intentSeq += 2;
  newFrame.slot.version = { ...newFrame.current.version }; newFrame.geometryRevision++;
  const sequence = [old, { ready: false, reason: 'no_presenter' }, { ready: false, reason: 'no_source', source: null }, wrongMeta, loading, pending, wrongAnalysis, oldAnalysisEpoch, notAnalyzed, staleGeometry, staleSlot, newFrame];
  let clicked = false, reads = 0;
  const footer = { __reactFiber$cpu: { return: { memoizedProps: { photos: [{ path: targetPath }], onSelectPhoto() { throw new Error('React callbacks must not be invoked'); } } } } };
  const buttons = [{ title: 'picked.jpg（Ctrl/Shift 点击多选）', click() { clicked = true; } },
    { title: 'prefix-picked.jpg（Ctrl/Shift 点击多选）', click() { throw new Error('Substring selection is forbidden'); } }];
  const document = { querySelector: (selector) => selector === 'footer' ? footer : null,
    querySelectorAll: (selector) => selector.startsWith('footer button') ? buttons : [] };
  const cdp = { evaluate: async (expression) => vm.runInNewContext(expression, { document }) };
  const loaded = await selectSample(cdp, {
    readExact: async () => { await Promise.resolve(); return clicked ? sequence[reads++] : old; },
    waitExact: async () => { throw new Error('An arbitrary ready viewport must not settle a sample switch'); },
  }, { path: targetPath, sha256: sha256(fs.readFileSync(targetPath)) }, 2000);
  assert.equal(loaded, newFrame, 'Return the matching post-analysis exact observation without a racy second read');
  assert.equal(reads, sequence.length, 'Old ready / target pending / wrong-photo completion / stale epoch and geometry / old slot must all be rejected');
  assert.equal(await waitForSampleExact({ readExact: async () => good }, targetPath, good.source, 20), good, 'Reselecting the same ready photo needs no fictitious epoch increment');
  for (const [state, reason] of [
    [old, /wrong_source_path/], [{ ready: false, reason: 'no_presenter' }, /no_presenter/],
    [{ ready: false, reason: 'no_source' }, /no_source/], [wrongMeta, /target_metadata_not_ready/],
    [loading, /target_native_epoch_not_ready/], [exactState(targetPath, 1), /target_photo_epoch_not_advanced/],
    [pending, /target_analysis_pending/], [wrongAnalysis, /target_analysis_source_mismatch/],
    [oldAnalysisEpoch, /target_analysis_epoch_mismatch/], [notAnalyzed, /target_analysis_not_ready/],
    [staleGeometry, /target_geometry_not_ready/], [staleSlot, /target_exact_slot_not_ready/],
    [{ ...good, slot: { ...good.slot, densityMet: false } }, /target_exact_slot_not_ready/],
  ]) {
    await assert.rejects(waitForSampleExact({ readExact: async () => state }, targetPath, old.source, 3), (error) => {
      assert.match(error.message, /Timed out.*picked.jpg/); assert.match(error.message, reason);
      assert.doesNotMatch(error.message, /TypeError/); return true;
    });
  }
  await assert.rejects(waitForSampleExact({ readExact: async () => { throw new Error('CDP read failed'); } }, targetPath, old.source, 20), /CDP read failed/);
  await assert.rejects(selectSample(cdp, { readExact: async () => old }, { path: targetPath, sha256: '0'.repeat(64) }, 3), /Timed out/);
  await assert.rejects(selectSample(cdp, { readExact: async () => good }, { path: targetPath, sha256: '0'.repeat(64) }, 20), /not the reviewed sample/);

  const catalog = buildCatalog();
  const real = catalog.entries.filter((entry) => entry.presence !== 'schema_only');
  assert.equal(catalog.entries.length, 402); assert.equal(real.length, 383);
  assert.equal(real.reduce((count, entry) => count + plannedCases(entry).length, 0), 1621);
  const children = real.filter((entry) => entry.parent === 'eyeBright');
  assert.deepEqual(children.map((entry) => entry.featureKey), ['eyeBrightWhite', 'eyeBrightHighlight', 'eyeBrightPupil']);
  assert.ok(children.every((entry) => entry.prerequisites.some((condition) => condition.featureKey === 'eyeBright' && condition.parent === 'eye' && condition.value === 50)));
  for (const options of [{}, { jpeg: false }, { linkedExpander: true }, { linkedExpander: true, missing: 'faceSmall' }]) {
    const session = path.join(directory, `discovery-${Object.keys(options).length}-${options.jpeg ?? options.missing ?? options.linkedExpander ?? 'default'}`);
    fs.mkdirSync(session);
    const mock = discoverySession(real, options);
    const absent = {};
    if (options.linkedExpander && !options.missing) {
      const result = await discoverControls(mock.cdp, catalog, session, absent, mock.helpers, 1000);
      assert.equal(result.difference.observed, 383); assert.equal(result.difference.expected, 383);
      assert.deepEqual(result.difference.missing, []);
    } else {
      await assert.rejects(discoverControls(mock.cdp, catalog, session, absent, mock.helpers, 1000), options.missing ? /never rendered.*faceSmall/ : /Conditional discovery needs review/);
      const difference = JSON.parse(fs.readFileSync(path.join(session, 'catalog-difference.json')));
      assert.equal(difference.expected, 383);
      if (!options.missing) {
        assert.equal(difference.state, 'needs_review');
        assert.deepEqual(difference.missing, [...children.map((entry) => entry.id), ...(options.jpeg === false ? ['adjust/颜色/temperature'] : [])]);
        assert.ok(difference.conditional.every((entry) => entry.state === 'needs_review'));
        for (const entry of difference.conditional.filter((entry) => entry.prerequisites.length)) assert.equal(entry.observedPrerequisites[0].value, 50);
      }
    }
    assert.deepEqual(absent, {}, 'Discovery must never author absence plans');
    const rows = JSON.parse(fs.readFileSync(path.join(session, 'rendered-controls.json')));
    assert.equal(rows.some((row) => row.featureKey === 'temperature'), options.jpeg !== false);
    assert.equal(rows.some((row) => row.featureKey === 'kelvin'), true, 'RAW observations survive a later JPEG branch');
    assert.equal(rows.some((row) => row.featureKey === 'aiDenoiseAmount'), true);
    if (options.jpeg !== false) {
      const temperature = rows.find((row) => row.featureKey === 'temperature');
      assert.equal(temperature.context.source.path, '/copied/sample.jpg');
      assert.equal(temperature.context.source.meta.asShotWb, null);
    }
    assert.ok(mock.inputs.includes('eyeBright=50'), 'Missing children must try their actual schema prerequisite via Input');
  }
  return { directory, checked: ['target-bound async switch with old same-basename ready frame and missing presenter/source', 'native/meta/version/density/epoch rejection and readable timeout',
    'same-photo reselection and SHA boundary', 'real eyeBright schema activation via Input', 'RAW/JPEG discovery union', 'unreachable linked children remain needs_review', 'missing controls still fail and absence plans stay unchanged', '402/383/1621 coverage retained'] };
}

function discoverySession(real, { jpeg = true, linkedExpander = false, missing } = {}) {
  let tab = 'adjust', sourcePath = '/copied/initial.ARW', editing, epoch = 1;
  const values = new Map(), inputs = [];
  const state = () => {
    const result = exactState(sourcePath, epoch);
    result.source.meta.asShotWb = sourcePath.endsWith('.ARW') ? [6500, 0] : null;
    return result;
  };
  const cdp = {
    async evaluate(expression) {
      if (expression.startsWith('(function pagePhotoPaths(')) return ['/copied/initial.ARW', ...(jpeg ? ['/copied/sample.jpg'] : [])];
      if (expression.startsWith('(function pageControls(')) return real.filter((entry) => entry.tab === tab && entry.featureKey !== missing
        && (entry.parent !== 'eyeBright' || (linkedExpander && values.get('eyeBright') === 50))
        && (entry.featureKey !== 'temperature' || sourcePath.endsWith('.jpg'))
        && (!['kelvin', 'aiDenoiseAmount'].includes(entry.featureKey) || sourcePath.endsWith('.ARW')))
        .map((entry) => ({ ...entry, value: values.get(entry.featureKey) ?? entry.defaultValue ?? 0, disabled: false }));
      if (expression.includes('return closed.length + children.length')) return 0;
      if (expression.includes('footer button')) { sourcePath = expression.includes('sample.jpg') ? '/copied/sample.jpg' : '/copied/initial.ARW'; epoch++; return true; }
      if (expression.includes('全部重置')) { values.clear(); return true; }
      if (expression.includes('button[title=')) {
        if (expression.includes('人像美化')) tab = 'portrait';
        else if (expression.includes('衣服调整')) tab = 'clothes';
        else if (expression.includes('图像调整')) tab = 'adjust';
      }
      if (expression.includes('textContent.trim() === "局部调色"')) tab = 'local';
      if (expression.includes('builtin:1')) return 1;
      if (expression.includes('function pageFind(')) {
        editing = JSON.parse(expression.match(/\)\((\{"tab":.*?\})\)/)[1]);
        if (expression.includes('button.click(); return true;') && editing.kind === 'preset') values.set(editing.featureKey, expression.includes('=== "无"') ? 0 : 1);
        if (expression.includes("querySelector('[role=\"switch\"]').click()")) values.set(editing.featureKey, values.get(editing.featureKey) ? 0 : 100);
      }
      return true;
    },
    async send(method, parameters) {
      if (method === 'Input.insertText') { assert.ok(editing); values.set(editing.featureKey, Number(parameters.text)); inputs.push(`${editing.featureKey}=${parameters.text}`); }
    },
  };
  return { cdp, inputs, helpers: { readExact: async () => state(), waitExact: async () => state() } };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) console.log(JSON.stringify({ ok: true, ...await runCollectorAsyncChecks() }, null, 2));
