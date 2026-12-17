'use strict';
const assert = require('node:assert/strict');
const path = require('node:path');

// Load a separately built addon; no photo, renderer, model, or GPU is opened.
async function main() {
  assert.ok(process.argv[2], 'pass an absolute .node candidate path');
  const candidate = path.resolve(process.argv[2]);
  assert.equal(path.extname(candidate), '.node');
  const addon = require(candidate);
  assert.equal(typeof addon.PixelMasterBridge, 'function');
  const bridge = new addon.PixelMasterBridge(JSON.stringify({ backend: 'cpu' }));
  const capabilities = JSON.parse(await bridge.capabilitiesJson());
  assert.equal(typeof capabilities.sdkVersion, 'string');
  assert.ok(Number.isInteger(capabilities.sdkAbiVersion));
  assert.equal(capabilities.rendererIdentity, null);
  assert.equal(await bridge.computeWarpGrid('{}', '{}', 16, 16), null);
  console.log(JSON.stringify({
    status: 'passed', node: process.version, napi: process.versions.napi,
    sdkVersion: capabilities.sdkVersion, sdkAbiVersion: capabilities.sdkAbiVersion,
    checks: ['addon load', 'lazy CPU bridge', 'capability DTO', 'empty-analysis async warp'],
    photoOrModelOrGpuOpened: false,
  }));
}
main().catch((error) => { console.error(error); process.exitCode = 1; });
