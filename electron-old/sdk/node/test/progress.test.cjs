'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { PixelMaster } = require('..');

function setup(Bridge) {
  return new PixelMaster({ PixelMasterBridge: Bridge, defaultRecipeJson: () => '{"params":{}}' }, {});
}

test('Photo onProgress preserves error-first callback, replacement, clear and close', async () => {
  const callbacks = [], failure = Object.assign(new Error('native failure'), { code: 'GenericFailure' });
  class Bridge {
    async loadPhoto() { return {}; }
    setProgressCallback(callback) { this.callback = callback; callbacks.push(callback); }
    async capabilitiesJson() { return '{"rendererIdentity":{"backend":"observed"}}'; }
    async close() { assert.equal(this.callback, null); }
  }
  const sdk = setup(Bridge), photo = await sdk.open('photo.jpg');
  const received = [];
  const first = (error, event) => received.push([error, event]);
  photo.onProgress(first);
  assert.equal(photo.bridge.callback, first);
  photo.bridge.callback(failure, undefined);
  assert.equal(received[0][0], failure);
  const next = () => {};
  photo.onProgress(next); assert.equal(photo.bridge.callback, next);
  photo.onProgress(null); assert.equal(photo.bridge.callback, null);
  assert.throws(() => photo.onProgress(undefined), TypeError);
  assert.equal((await photo.capabilities()).rendererIdentity.backend, 'observed');
  photo.onProgress(first);
  await photo.close(); await photo.close();
  assert.deepEqual(callbacks, [first, next, null, first, null]);
  assert.equal(sdk.photos.size, 0);
  assert.throws(() => photo.onProgress(first), /closed/);
  await sdk.close();
});

test('Photo onProgress reports old addon unsupported and propagates native setter errors', async () => {
  class OldBridge { async loadPhoto() { return {}; } async close() {} }
  const old = setup(OldBridge), photo = await old.open('photo.jpg');
  assert.throws(() => photo.onProgress(() => {}), /unsupported/);
  await old.close();
  const failure = new Error('callback registration failed'); let closed = false;
  class BrokenBridge extends OldBridge {
    setProgressCallback() { throw failure; }
    async close() { closed = true; }
  }
  const sdk = setup(BrokenBridge), broken = await sdk.open('photo.jpg');
  assert.throws(() => broken.onProgress(() => {}), error => error === failure);
  await assert.rejects(broken.close(), error => error === failure);
  assert.equal(closed, true); assert.equal(sdk.photos.size, 0);
  await sdk.close();
});
