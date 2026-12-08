'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { PixelMaster } = require('..');

test('EXR format inference preserves HDR recipe and native errors', async () => {
  const calls = [];
  class Bridge {
    async loadPhoto(file) { return { path: file }; }
    async exportRecipe(recipe, options) {
      calls.push({ recipe: JSON.parse(recipe), options: JSON.parse(options) });
      if (calls.length === 2) throw new Error('HDR active overlay unsupported');
      return { outPath: JSON.parse(options).path, bytesWritten: 1034 };
    }
    async close() {}
  }
  const sdk = new PixelMaster({ PixelMasterBridge: Bridge, defaultRecipeJson: () => JSON.stringify({ params: {} }) }, {});
  try {
    const photo = await sdk.open('photo.dng');
    photo.setAdjustments({ hdrEnabled: true, hdrMaxEv: 3, exposure: 0.5 });
    const result = await photo.export({ path: 'result.EXR' });
    assert.equal(result.outPath, path.resolve('result.EXR'));
    assert.deepEqual(calls[0], {
      recipe: { params: { hdrEnabled: true, hdrMaxEv: 3, exposure: 0.5 } },
      options: { path: path.resolve('result.EXR'), format: 'exr', quality: 95 },
    });
    await assert.rejects(photo.export({ path: 'second.exr' }), /HDR active overlay unsupported/);
    assert.equal(calls[1].options.format, 'exr');
    await assert.rejects(photo.export({ path: 'no-extension' }), /Specify export format/);
    assert.equal(calls.length, 2);
  } finally {
    await sdk.close();
  }
});
