'use strict';
// Re-run all original seven real-addon checks in the same frozen runtime.
require('./native-addon.test.cjs');
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const run = process.env.PM_NATIVE_CLOSURE_RUN;

test('real additive capabilities, actual HDR metadata and public Photo callbacks', { skip: !run }, async (t) => {
  const host = process.versions.electron ? 'electron-node' : 'node';
  const out = path.join(run, host); fs.mkdirSync(out, { recursive: true });
  const { PixelMaster } = require(path.join(run, 'snapshot/sdk/node/index.cjs'));
  const pins = JSON.parse(fs.readFileSync(path.join(run, 'fixed-inputs.json')));
  const image = path.join(run, 'fixtures/small-photo.jpg');
  const report = { host, checks: [], exports: [] };
  for (const feature of ['default', 'wgpu']) {
    const addon = require(path.join(run, 'native', feature, 'pm_napi.node'));
    const config = { renderBackend: feature === 'wgpu' ? 'wgpu' : 'halide', backend: 'cpu',
      workerPath: feature === 'wgpu' ? path.join(run, 'must-not-spawn') : pins.worker.path, cacheDir: null };
    await t.test(`${feature}: lazy/observed identity and bounded capability scopes`, async () => {
      const bridge = new addon.PixelMasterBridge(JSON.stringify(config));
      try {
        const lazy = JSON.parse(await bridge.capabilitiesJson());
        assert.equal(lazy.rendererIdentity, null);
        assert.deepEqual(lazy.exportFormats, ['jpg', 'png', 'tiff', 'exr']);
        assert.equal(lazy.pixelFormat, 'rgba8'); assert.equal(lazy.colorSpace, 'srgb');
        assert.deepEqual(Object.fromEntries(['pixelFormat', 'colorSpace', 'referenceWhiteNits', 'alphaMode', 'sourceDecodePixelFormat', 'preview'].map(k => [k, lazy.hdrExport[k]])),
          { pixelFormat: 'rgba-f32', colorSpace: 'linear-rec709-d65', referenceWhiteNits: 100, alphaMode: 'straight', sourceDecodePixelFormat: 'rgba-f16', preview: false });
        const gpu = lazy.renderBackends.find(b => b.backend === 'wgpu');
        assert.equal(gpu.compiled, feature === 'wgpu');
        assert.equal(gpu.supportedScopes.length > 0, gpu.compiled);
        assert.ok(lazy.hdrExport.limitations.some(s => /overlays.*AI retouch.*manual/.test(s)));
        const observed = await bridge.probeBackend();
        const actual = JSON.parse(await bridge.capabilitiesJson()).rendererIdentity;
        assert.equal(actual.backend, observed.backend); assert.equal(actual.name, observed.deviceName);
        assert.equal(actual.ptx_target, observed.ptxTarget);
        assert.ok('uuid' in actual && 'device_vendor' in actual);
        await bridge.close(); assert.equal(JSON.parse(await bridge.capabilitiesJson()).rendererIdentity, null);
        report.checks.push({ feature, lazy, observed, actual });
      } finally { await bridge.close(); }
    });
    const sdk = new PixelMaster(addon, config);
    try {
      await t.test(`${feature}: returned frame metadata EV .5 / 3, SDR None and both export methods`, async () => {
        const photo = await sdk.open(image);
        assert.equal((await photo.capabilities()).rendererIdentity.backend, report.checks.at(-1).actual.backend);
        for (const format of ['jpg', 'png', 'tiff']) {
          const result = await photo.export({ path: path.join(out, `contract-${feature}.${format}`) });
          assert.equal(result.hdrColorMetadata ?? null, null);
          const reopened = await sdk.open(result.outPath);
          assert.deepEqual([reopened.info.width, reopened.info.height], [result.width, result.height]);
          await reopened.close(); report.exports.push({ feature, format, result });
        }
        for (const ev of [0.5, 3]) {
          photo.setAdjustments({ hdrEnabled: true, hdrMaxEv: ev, exposure: 2.25 });
          const filename = path.join(out, `contract-${feature}-ev${ev}.exr`);
          const result = ev === 0.5 ? await photo.export({ path: filename }) :
            await photo.bridge.exportPhoto(filename, JSON.stringify(photo.getRecipe().params), null, null, 'exr', 95, null);
          assert.ok(result.bytesWritten > 0);
          const metadata = result.hdrColorMetadata;
          assert.ok(Math.abs(metadata.peakLinear - 2 ** ev) < 1e-6);
          assert.equal(metadata.referenceWhiteNits, 100); assert.equal(metadata.transfer, 'linear');
          assert.equal(metadata.primaries.length, 3); assert.equal(metadata.whiteXy.length, 2);
          assert.deepEqual(Object.keys(metadata).sort(), ['primaries', 'whiteXy', 'referenceWhiteNits', 'peakLinear', 'transfer'].sort());
          report.exports.push({ feature, format: 'exr', ev, result });
        }
        await photo.close();
      });
      await t.test(`${feature}: public Photo set/replace/clear/close callback and polling`, async () => {
        const photo = await sdk.open(image), events = [], replaced = [];
        photo.onProgress((error, event) => { assert.ifError(error); replaced.push(event); });
        photo.onProgress((error, event) => {
          assert.ifError(error); events.push(event);
          if (event.operation === 'render' && event.stage === 'prepare') photo.cancel();
        });
        photo.setAdjustments({ exposure: 0.731 });
        await assert.rejects(photo.renderPreview({ maxWidth: 117, maxHeight: 91 }), error => {
          assert.equal(error.code, 'Cancelled'); assert.match(error.message, /SDK operation cancelled/); return true;
        });
        assert.equal(replaced.length, 0);
        assert.ok(events.some(e => e.stage === 'prepare'));
        assert.ok(photo.bridge.getProgress().seq > 0);
        photo.onProgress(null); photo.resetCancellation();
        const count = events.length;
        await photo.renderPreview({ maxWidth: 73, maxHeight: 61 });
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(events.length, count);
        photo.onProgress((error, event) => { assert.ifError(error); events.push(event); });
        const recipe = photo.getRecipe();
        await photo.close();
        const afterClose = events.length;
        await photo.bridge.loadPhoto(image);
        await photo.bridge.renderRecipe(JSON.stringify(recipe), '{"maxWidth":23,"maxHeight":19}');
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(events.length, afterClose);
        await photo.bridge.close();
        report.checks.push({ feature, publicCallbackEvents: events, pollingRetained: true, clearAndClose: true, cancellationCode: 'Cancelled' });
      });
    } finally { await sdk.close(); }
  }
  fs.writeFileSync(path.join(out, 'interface-contract-report.json'), JSON.stringify(report, null, 2) + '\n');
});
