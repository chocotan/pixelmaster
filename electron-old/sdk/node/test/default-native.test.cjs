'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const retiredEnvironment = ['PM_RUNTIME_DIR', 'PM_HALIDE_WORKER'];

const addonPath = process.env.PM_SDK_NATIVE_ADDON;
test('default native addon is lazy wgpu and rejects retired config without devices', {
  skip: !addonPath,
}, async () => {
  const addon = require(path.resolve(addonPath));
  const prior = Object.fromEntries(['PM_RENDER_BACKEND', ...retiredEnvironment].map(name => [name, process.env[name]]));
  const bridges = [];
  const bridge = config => {
    const value = new addon.PixelMasterBridge(config === undefined ? undefined : JSON.stringify(config));
    bridges.push(value);
    return value;
  };
  try {
    for (const name of Object.keys(prior)) delete process.env[name];
    for (const config of [undefined, {}, { backend: 'cpu' }, { backend: 'auto', renderBackend: 'wgpu' }, {
      modelsDir: '/missing/models', retouchModelsDir: '/missing/retouch', ortLibrary: '/missing/libonnxruntime.so',
    }]) {
      const session = bridge(config);
      const caps = JSON.parse(await session.capabilitiesJson());
      assert.equal(caps.sdkAbiVersion, 1);
      assert.equal(caps.rendererIdentity, null);
      assert.equal(JSON.parse(await session.revisionSnapshotJson()), null);
      const wgpu = caps.renderBackends.find(b => b.backend === 'wgpu');
      const halide = caps.renderBackends.find(b => b.backend === 'halide');
      assert.equal(wgpu.compiled, true);
      assert.ok(wgpu.supportedScopes.includes('sdr-preview'));
      assert.equal(halide.compiled, false);
      assert.deepEqual(halide.supportedScopes, []);
      session.cancel();
      await assert.rejects(() => session.probeBackend(), /cancelled/);
      session.resetCancellation();
      assert.equal(JSON.parse(await session.capabilitiesJson()).rendererIdentity, null);
    }
    for (const field of ['runtimeDir', 'workerPath', 'runtime_dir', 'worker_path']) {
      for (const value of [null, '/missing/retired-resource']) {
        assert.throws(() => bridge({ [field]: value }), new RegExp(`unknown field .${field}.`));
      }
    }
    for (const name of retiredEnvironment) {
      for (const value of ['', '/missing/retired-resource']) {
        process.env[name] = value;
        for (const config of [undefined, {}, { renderBackend: 'wgpu' }]) {
          assert.throws(() => bridge(config), new RegExp(`${name} is retired`));
        }
      }
      delete process.env[name];
    }
    for (const config of [
      { renderBackend: 'halide' },
      ...['cuda', 'metal', 'opencl'].map(backend => ({ backend })),
    ]) assert.throws(() => bridge(config), /retired/);
    process.env.PM_RENDER_BACKEND = 'halide';
    assert.throws(() => bridge({}), /halide is retired/);
    assert.equal(JSON.parse(await bridge({ renderBackend: 'wgpu' }).capabilitiesJson()).rendererIdentity, null);
    process.env.PM_RENDER_BACKEND = 'invalid';
    assert.throws(() => bridge({}), /PM_RENDER_BACKEND/);
    assert.equal(JSON.parse(await bridge({ renderBackend: 'wgpu' }).capabilitiesJson()).rendererIdentity, null);
  } finally {
    for (const [name, value] of Object.entries(prior)) {
      if (value === undefined) delete process.env[name];
      else process.env[name] = value;
    }
    await Promise.all(bridges.map(session => session.close()));
  }
});
