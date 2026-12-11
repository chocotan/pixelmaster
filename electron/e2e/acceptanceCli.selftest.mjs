import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import { acceptanceRoot, buildCatalog, pendingStates, plannedCases } from './acceptanceCatalog.mjs';
import { acceptanceEntries } from './acceptanceProfile.mjs';
import { parseCliArgs, runAcceptanceSessions } from './run_gui_e2e.mjs';

const startId = 'portrait/blemish/retouchTattooRemove';
const phases = ['discovery', 'evidence', 'function', 'performance'];
const catalog = buildCatalog();
const real = catalog.entries.filter((entry) => entry.presence !== 'schema_only');
const parse = (...args) => parseCliArgs(['--dry-run', '--acceptance-profile', ...args]);
const planned = (entries) => entries.reduce((sum, entry) => sum + plannedCases(entry).length, 0);

test('full catalog and original targets remain 402 / 383 / 1621', () => {
  assert.equal(catalog.entries.length, 402);
  assert.equal(real.length, 383);
  for (const acceptancePhase of phases) {
    const entries = acceptanceEntries(parse(`--acceptance-phase=${acceptancePhase}`));
    assert.equal(entries.length, 383);
    assert.equal(planned(entries), 1621);
  }
});

test('evidence resumes at Tattoo inclusively with 273 entries / 1184 planned values', () => {
  const opts = parse('--acceptance-phase=evidence', `--acceptance-start=${startId}`);
  const entries = acceptanceEntries(opts);
  assert.equal(entries[0].id, startId);
  assert.equal(entries.length, 273);
  assert.equal(planned(entries), 1184);
  assert.deepEqual(entries, acceptanceEntries({ acceptancePhase: 'evidence' }).slice(110));
});

for (const acceptancePhase of ['function', 'performance', 'discovery']) {
  test(`${acceptancePhase} start slices its existing order`, () => {
    const opts = parse(`--acceptance-phase=${acceptancePhase}`, `--acceptance-start=${startId}`);
    assert.deepEqual(acceptanceEntries(opts), real.slice(31));
  });
}

test('first entry start keeps the full existing phase order', () => {
  for (const acceptancePhase of phases) {
    const entries = acceptanceEntries({ acceptancePhase });
    assert.deepEqual(acceptanceEntries({ acceptancePhase, acceptanceStart: entries[0].id }), entries);
  }
});

test('last entry start includes that final entry', () => {
  for (const acceptancePhase of phases) {
    const entry = acceptanceEntries({ acceptancePhase }).at(-1);
    assert.deepEqual(acceptanceEntries({ acceptancePhase, acceptanceStart: entry.id }), [entry]);
  }
});

test('original exact feature filtering still returns exactly the selected entry', () => {
  for (const acceptancePhase of phases) {
    assert.deepEqual(acceptanceEntries(parse(`--acceptance-phase=${acceptancePhase}`, `--acceptance-feature=${startId}`)), [real[31]]);
  }
});

for (const [label, id] of [
  ['unknown ID', 'portrait/blemish/missing'],
  ['schema-only ID', catalog.entries.find((entry) => entry.presence === 'schema_only').id],
  ['short feature key', 'retouchTattooRemove'],
  ['empty start', ''],
]) {
  test(`${label} is rejected by CLI and shared selector`, () => {
    assert.throws(() => parse(`--acceptance-start=${id}`), /Unknown acceptance start/);
    assert.throws(() => acceptanceEntries({ acceptanceStart: id }), /Unknown acceptance start/);
  });
}

for (const [label, feature] of [['same feature', startId], ['different feature', real[0].id], ['empty feature', '']]) {
  test(`start combined with ${label} is ambiguous and rejected`, () => {
    assert.throws(() => parse(`--acceptance-start=${startId}`, `--acceptance-feature=${feature}`), /cannot be combined/);
    assert.throws(() => acceptanceEntries({ acceptanceStart: startId, acceptanceFeature: feature }), /cannot be combined/);
  });
}

test('start requires acceptance-profile instead of silently affecting unrelated scenarios', () => {
  assert.throws(() => parseCliArgs(['--dry-run', `--acceptance-start=${startId}`]), /requires --acceptance-profile/);
});

test('dry-run CLI accepts start in every acceptance phase', () => {
  for (const acceptancePhase of phases) {
    const opts = parse(`--acceptance-phase=${acceptancePhase}`, `--acceptance-start=${startId}`);
    assert.equal(opts.acceptanceStart, startId);
    assert.equal(opts.dryRun, true);
  }
});

test('live CLI accepts start with an explicit input plan without launching', () => {
  for (const acceptancePhase of phases) {
    const opts = parseCliArgs(['--acceptance-profile', `--acceptance-phase=${acceptancePhase}`,
      `--acceptance-start=${startId}`, '--open-dir=.', '--acceptance-samples=cpu-unused-plan.json']);
    assert.equal(opts.acceptanceStart, startId);
    assert.equal(opts.dryRun, false);
  }
});

test('unknown exact feature still fails without falling back to the full list', () => {
  assert.throws(() => parse('--acceptance-feature=retouchTattooRemove'), /Unknown acceptance feature/);
});

test('unsupported acceptance flags and start without an equals value fail explicitly', () => {
  for (const flag of ['--acceptance-start', '--acceptance-strat=anything']) {
    assert.throws(() => parse(flag), /Unsupported acceptance option/);
  }
});

test('performance dispatch consumes start before exact per-feature sessions and retains discovery', async (t) => {
  const outputDir = fs.mkdtempSync(path.join(acceptanceRoot, 'cli-cpu-selftest-'));
  t.after(() => fs.rmSync(outputDir, { recursive: true, force: true }));
  const opts = parse('--acceptance-phase=performance', `--acceptance-start=${startId}`, `--output-dir=${outputDir}`);
  const calls = [];
  await runAcceptanceSessions(opts, async (sessionOpts) => {
    calls.push(sessionOpts);
    if (sessionOpts.acceptancePhase !== 'discovery') {
      assert.equal(sessionOpts.acceptanceStart, null);
      assert.equal(sessionOpts.acceptanceDiscoveryAlready, true);
      assert.equal(acceptanceEntries(sessionOpts).length, 1);
    }
    return { sessionDir: `mock-${calls.length}`, result: { state: pendingStates(), metrics: [] } };
  });
  assert.equal(calls[0].acceptancePhase, 'discovery');
  assert.equal(calls.length, 353);
  assert.deepEqual(calls.slice(1).map((call) => call.acceptanceFeature), real.slice(31).map((entry) => entry.id));
  assert.equal(opts.acceptanceStart, startId, 'Dispatch must not mutate caller options');
  assert.equal(JSON.parse(fs.readFileSync(path.join(outputDir, 'performance-sessions.json'))).runs.length, 353);
});

test('evidence continuation stays in one session with its start unchanged', async () => {
  const opts = parse('--acceptance-phase=evidence', `--acceptance-start=${startId}`);
  let calls = 0;
  const result = await runAcceptanceSessions(opts, async (sessionOpts) => {
    calls++;
    assert.equal(sessionOpts, opts);
    assert.equal(acceptanceEntries(sessionOpts).length, 273);
    return 'collected';
  });
  assert.equal(calls, 1);
  assert.equal(result, 'collected');
});
