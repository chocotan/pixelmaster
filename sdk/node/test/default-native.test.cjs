'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');

const addonPath = process.env.PM_SDK_NATIVE_ADDON;
test('default native addon is lazy wgpu and rejects retired config without devices', {
  skip: !addonPath,
}, async () => {
  const addon = require(path.resolve(addonPath));
  const prior = process.env.PM_RENDER_BACKEND;
  const bridges = [];
  const bridge = config => {
    const value = new addon.PixelMasterBridge(config === undefined ? undefined : JSON.stringify(config));
    bridges.push(value);
    return value;
  };
  try {
    delete process.env.PM_RENDER_BACKEND;
    for (const config of [undefined, {}, { backend: 'cpu', runtimeDir: '/missing/retired-runtime', workerPath: '/missing/must-not-spawn' }]) {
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
    if (prior === undefined) delete process.env.PM_RENDER_BACKEND;
    else process.env.PM_RENDER_BACKEND = prior;
    await Promise.all(bridges.map(session => session.close()));
  }
});
