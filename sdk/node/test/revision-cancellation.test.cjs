'use strict';
require('./interface-contract.test.cjs');
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { execFileSync } = require('node:child_process');
const { createHash } = require('node:crypto');
const run = process.env.PM_NATIVE_CLOSURE_RUN;
const settled = promise => promise.then(value => ({ value }), error => ({ error }));
function cancelled(result) { assert.ok(result.error); assert.equal(result.error.code, 'Cancelled'); assert.match(result.error.message, /SDK operation cancelled/); }

test('real submission generations, backend snapshot and cancel-reset', { skip: !run }, async t => {
  const host = process.versions.electron ? 'electron-node' : 'node';
  const pins = JSON.parse(fs.readFileSync(path.join(run, 'fixed-inputs.json')));
  const image = path.join(run, 'fixtures/small-photo.jpg');
  const report = { host, checks: [], executionControl: 'UV_THREADPOOL_SIZE=1 FIFO gate; own Halide child SIGSTOP/CONT; no sleeps' };
  for (const feature of ['default', 'wgpu']) {
    const addon = require(path.join(run, 'native', feature, 'pm_napi.node'));
    const bridge = new addon.PixelMasterBridge(JSON.stringify({ renderBackend: feature === 'wgpu' ? 'wgpu' : 'halide',
      backend: 'cpu', workerPath: pins.worker.path, cacheDir: null }));
    try {
      await t.test(`${feature}: lazy None and stable actual backend-scoped readout`, async () => {
        assert.equal(JSON.parse(await bridge.revisionSnapshotJson()), null);
        assert.deepEqual(bridge.cancellationState(), { generation: '0', cancelled: false });
        await bridge.loadPhoto(image);
        const snapshot = JSON.parse(await bridge.revisionSnapshotJson());
        assert.deepEqual(JSON.parse(await bridge.revisionSnapshotJson()), snapshot);
        assert.equal(snapshot.sdk.raw, null); assert.equal(snapshot.sdk.analysisPayloadKey, null);
        assert.equal(snapshot.backend.backend, feature === 'wgpu' ? 'wgpu' : 'halide');
        if (feature === 'wgpu') {
          assert.equal(typeof snapshot.backend.source_content[0], 'string');
          assert.equal('aot_revision' in snapshot.backend, false);
        } else assert.equal(typeof snapshot.backend.accepted.source_id, 'string');
        report.checks.push({ feature, snapshot });
      });
      await t.test(`${feature}: same-tick Promise/cancel/reset retains submission stamp`, async () => {
        assert.equal(process.env.UV_THREADPOOL_SIZE, '1');
        const fifo = path.join(run, host, `submission-${feature}.fifo`);
        execFileSync('mkfifo', [fifo]);
        // fs.open occupies the sole libuv worker until the synchronous writer releases it.
        const reader = new Promise((resolve, reject) => fs.open(fifo, 'r', (error, fd) => error ? reject(error) : resolve(fd)));
        const before = bridge.cancellationState().generation;
        const request = settled(bridge.renderRecipe(addon.defaultRecipeJson(), '{"maxWidth":101,"maxHeight":79}'));
        bridge.cancel(); bridge.resetCancellation();
        const future = settled(bridge.renderRecipe(addon.defaultRecipeJson(), '{"maxWidth":97,"maxHeight":73}'));
        const writer = fs.openSync(fifo, 'w');
        fs.closeSync(writer); fs.closeSync(await reader); fs.unlinkSync(fifo);
        cancelled(await request);
        const next = await future; assert.ifError(next.error); assert.ok(next.value.rgba.length > 0);
        assert.equal(BigInt(bridge.cancellationState().generation), BigInt(before) + 1n);
        report.checks.push({ feature, immediateCancelReset: true, futureAllowed: true });
      });
      await t.test(`${feature}: unknown original error retains GenericFailure`, async () => {
        await assert.rejects(bridge.renderRecipe('{', null), error => error.code === 'GenericFailure' && !/SDK operation cancelled/.test(error.message));
      });
      await t.test(`${feature}: current profile source replacement changes the actual witness`, async () => {
        await bridge.loadPhoto(path.join(run, 'fixtures/raw-derived.png'));
        const before = JSON.parse(await bridge.revisionSnapshotJson());
        const profile = path.join(run, 'fixtures/profile-a.dcp');
        assert.equal(await bridge.setDcpProfile(profile, 100), true);
        const after = JSON.parse(await bridge.revisionSnapshotJson());
        assert.notDeepEqual(after, before);
        assert.equal(await bridge.setDcpProfile(profile, 100), false);
        assert.deepEqual(JSON.parse(await bridge.revisionSnapshotJson()), after);
        await assert.rejects(bridge.applyCustomMasks('{', null), error => error.code === 'GenericFailure');
        assert.deepEqual(JSON.parse(await bridge.revisionSnapshotJson()), after);
        report.checks.push({ feature, profileSourceWitnessChanged: true, failedPublicationStable: true });
      });
      if (feature === 'default') await t.test('halide: queued behind a real occupied Session mutex does not revive', async () => {
        const children = execFileSync('pgrep', ['-P', String(process.pid)], { encoding: 'utf8' }).trim().split(/\s+/).map(Number);
        const worker = children.find(pid => {
          const command = fs.readFileSync(`/proc/${pid}/cmdline`, 'utf8');
          return command.includes('serve') && createHash('sha256').update(fs.readFileSync(`/proc/${pid}/exe`)).digest('hex') === pins.worker.sha256;
        });
        assert.ok(worker, 'must identify our own retained worker child');
        process.kill(worker, 'SIGSTOP');
        let queued, future;
        const target = path.join(run, host, 'queued-target-sentinel.png'); fs.writeFileSync(target, 'old target sentinel');
        const recipe = JSON.parse(addon.defaultRecipeJson()); recipe.params.exposure = 0.731;
        recipe.dcpProfilePath = path.join(run, 'fixtures/profile-a.dcp');
        bridge.setProgressCallback((error, event) => {
          assert.ifError(error);
          if (event.operation === 'render' && event.stage === 'prepare' && !queued) {
            queued = settled(bridge.exportRecipe(JSON.stringify(recipe), JSON.stringify({ path: target, format: 'png', quality: 95 })));
            bridge.cancel(); bridge.resetCancellation();
            future = settled(bridge.renderRecipe(addon.defaultRecipeJson(), '{"maxWidth":31,"maxHeight":23}'));
            process.kill(worker, 'SIGCONT');
          }
        });
        try {
          cancelled(await settled(bridge.renderRecipe(JSON.stringify(recipe), '{"maxWidth":113,"maxHeight":89}')));
          assert.ok(queued); cancelled(await queued);
          assert.ifError((await future).error);
          assert.equal(fs.readFileSync(target, 'utf8'), 'old target sentinel');
          report.checks.push({ feature, queuedBehindSession: true, targetSentinelPreserved: true });
        } finally { process.kill(worker, 'SIGCONT'); bridge.setProgressCallback(null); }
      });
    } finally {
      fs.writeFileSync(path.join(run, host, `runtime-${feature}-maps.txt`), fs.readFileSync('/proc/self/maps'));
      await bridge.close();
    }
  }
  fs.writeFileSync(path.join(run, host, 'revision-cancellation-report.json'), JSON.stringify(report, null, 2) + '\n');
});
