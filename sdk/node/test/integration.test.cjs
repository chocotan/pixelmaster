const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { PixelMaster } = require('..');

test('headless SDK owns independent sessions, frames, cache and cancellation', {
  skip: !process.env.PM_SDK_TEST_CONFIG || !process.env.PM_SDK_TEST_RAW,
}, async () => {
  const file = path.resolve(process.env.PM_SDK_TEST_CONFIG);
  const config = JSON.parse(fs.readFileSync(file,'utf8'));
  for (const field of ['runtimeDir','workerPath','modelsDir','cacheDir','ortLibrary','nativeAddonPath']) {
    if (config[field]) config[field] = path.resolve(path.dirname(file),config[field]);
  }
  const sdk = await PixelMaster.create(config);
  try {
    const caps = await sdk.capabilities();
    assert.equal(caps.sdkAbiVersion,1);
    const a = await sdk.open(process.env.PM_SDK_TEST_RAW);
    const b = await sdk.open(process.env.PM_SDK_TEST_RAW);
    if (config.modelsDir) {
      const analysis = await a.analyze();
      assert.equal(typeof analysis.hasRetouchPatches,'boolean');
      assert(Array.isArray(analysis.warnings));
    }
    const before = await a.renderPreview({maxWidth:512,maxHeight:512});
    assert.equal(before.rgba.length,before.width*before.height*4);
    assert.equal(before.rowStride,before.width*4);
    assert.equal(before.colorSpace,'srgb');
    b.setAdjustments({exposure:1});
    const adjusted = await b.renderPreview({maxWidth:512,maxHeight:512});
    assert(!Buffer.from(before.rgba).equals(Buffer.from(adjusted.rgba)));
    assert(Buffer.from(before.rgba).equals(Buffer.from((await a.renderPreview({maxWidth:512,maxHeight:512})).rgba)));
    a.cancel();await assert.rejects(()=>a.renderPreview(),/cancelled/);a.resetCancellation();
    await a.renderPreview({maxWidth:128,maxHeight:128});
    await a.close();
    assert.equal(before.rgba.length,before.width*before.height*4);
    await assert.rejects(()=>a.renderPreview(),/closed/);
    assert(Buffer.from(adjusted.rgba).equals(Buffer.from((await b.renderPreview({maxWidth:512,maxHeight:512})).rgba)));
    await assert.rejects(()=>b.export({path:process.env.PM_SDK_TEST_RAW,format:'png'}),/overwrite/);
  } finally {await sdk.close();}
  await assert.rejects(()=>sdk.open(process.env.PM_SDK_TEST_RAW),/closed/);
});
