'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const run = process.env.PM_NATIVE_CLOSURE_RUN;
const hash = (v) => crypto.createHash('sha256').update(v).digest('hex');

test('real isolated default/wgpu NAPI closure (explicit local opt-in)', { skip: !run }, async (t) => {
  const host = process.versions.electron ? 'electron-node' : 'node';
  const out = path.join(run, host); fs.mkdirSync(out, { recursive: true });
  const { PixelMaster } = require(path.join(run, 'snapshot/sdk/node/index.cjs'));
  const addons = Object.fromEntries(['default', 'wgpu'].map((f) => [f, path.join(run, 'native', f, 'pm_napi.node')]));
  const native = require(addons.wgpu);
  const pins = JSON.parse(fs.readFileSync(path.join(run, 'fixed-inputs.json')));
  const worker = pins.worker.path;
  const image = path.join(run, 'fixtures/small-photo.jpg');
  const report = { host, versions: process.versions, executable: process.execPath, executableSha256: hash(fs.readFileSync(process.execPath)),
    addonSha256: Object.fromEntries(Object.entries(addons).map(([f, p]) => [f, hash(fs.readFileSync(p))])), checks: [], errors: [], frames: [],
    notVerified: ['Electron GUI', 'RawAI/model inference', 'advanced unsupported Float combinations (Task8/9)', 'physical VRAM/performance', 'cross-platform', 'exporter queue integration', 'structured SDK cancellation epoch'] };
  const save = () => fs.writeFileSync(path.join(out, 'report.json'), JSON.stringify(report, null, 2) + '\n');
  async function check(name, fn) { await t.test(name, async () => { try { const value = await fn(); report.checks.push({ name, passed: true, value }); } catch (e) { report.checks.push({ name, passed: false, error: String(e) }); throw e; } finally { save(); } }); }
  async function error(name, fn, expected) { let caught; try { await fn(); } catch (e) { caught = e; } assert.ok(caught, `${name}: expected rejection`); assert.match(caught.message, expected); const detail = { name, message: caught.message, code: caught.code ?? null, epoch: caught.epoch ?? null }; report.errors.push(detail); return detail; }
  function children() { return [...new Set(fs.readdirSync('/proc/self/task').flatMap(id => { try { return fs.readFileSync(`/proc/self/task/${id}/children`, 'utf8').trim().split(/\s+/).filter(Boolean); } catch { return []; } }))].sort(); }
  function parity(name, a, b, minimum = 54) {
    assert.deepEqual([a.width, a.height, a.rgba.length], [b.width, b.height, b.rgba.length]);
    let rgb = 0, alpha = 0, square = 0;
    for (let i = 0; i < a.rgba.length; i++) { const d = Math.abs(a.rgba[i] - b.rgba[i]); if (i % 4 === 3) alpha = Math.max(alpha, d); else { rgb = Math.max(rgb, d); square += d * d; } }
    const psnr = square ? 10 * Math.log10(255 ** 2 / (square / (a.width * a.height * 3))) : Infinity;
    const entry = { name, width: b.width, height: b.height, maxRgbLsb: rgb, maxAlphaLsb: alpha, psnr: Number.isFinite(psnr) ? psnr : 'Infinity', gate: minimum, referenceSha256: hash(a.rgba), wgpuSha256: hash(b.rgba) };
    report.frames.push(entry);
    for (const [suffix, frame] of [['native', a], ['wgpu', b]]) fs.writeFileSync(path.join(out, `${name}.${suffix}.rgba8`), frame.rgba);
    assert.ok(rgb <= 1 && alpha === 0 && psnr >= minimum, JSON.stringify(entry));
  }
  const gpuConfig = { nativeAddonPath: addons.wgpu, renderBackend: 'wgpu', workerPath: path.join(run, 'worker-must-not-spawn'), cacheDir: null };
  await check('feature selection, explicit precedence and actual Vulkan identity', async () => {
    const missing = new (require(addons.default).PixelMasterBridge)(JSON.stringify({ renderBackend: 'wgpu', workerPath: worker }));
    try { await error('default-feature-wgpu', () => missing.probeBackend(), /wgpu-backend Cargo feature/); } finally { await missing.close(); }
    assert.throws(() => new native.PixelMasterBridge('{"renderBackend":"unknown"}'), /unknown variant/);
    const old = process.env.PM_RENDER_BACKEND;
    try {
      process.env.PM_RENDER_BACKEND = 'unknown';
      const invalid = new native.PixelMasterBridge('{}');
      try { await error('unknown-environment', () => invalid.probeBackend(), /PM_RENDER_BACKEND must be halide or wgpu/); } finally { await invalid.close(); }
      const explicit = new native.PixelMasterBridge(JSON.stringify(gpuConfig, (k, v) => k === 'nativeAddonPath' ? undefined : v));
      try { const before = children(); report.identity = await explicit.probeBackend(); assert.match(report.identity.backend, /wgpu/); assert.match(report.identity.deviceName, /5090/); assert.equal(report.identity.backend, 'wgpu-vulkan'); assert.equal(report.identity.workerPath, ''); assert.deepEqual(children(), before); report.wgpuChildren = before; } finally { await explicit.close(); }
      process.env.PM_RENDER_BACKEND = 'wgpu';
      const environment = new native.PixelMasterBridge('{}');
      try { assert.match((await environment.probeBackend()).backend, /wgpu/); } finally { await environment.close(); }
      const halide = new (require(addons.default).PixelMasterBridge)(JSON.stringify({ renderBackend: 'halide', backend: 'cpu', workerPath: worker }));
      try { report.defaultIdentity = await halide.probeBackend(); assert.equal(report.defaultIdentity.workerPath, worker); } finally { await halide.close(); }
      delete process.env.PM_RENDER_BACKEND;
      const implicit = new (require(addons.default).PixelMasterBridge)(JSON.stringify({ backend: 'cpu', workerPath: worker }));
      try { report.implicitDefaultIdentity = await implicit.probeBackend(); assert.deepEqual(report.implicitDefaultIdentity, report.defaultIdentity); } finally { await implicit.close(); }
    } finally { if (old === undefined) delete process.env.PM_RENDER_BACKEND; else process.env.PM_RENDER_BACKEND = old; }
    const sdk = await PixelMaster.create(gpuConfig);
    try { report.capabilities = await sdk.capabilities(); assert.equal(report.capabilities.sdkAbiVersion, 1); report.capabilityGaps = ['rendererIdentity', 'exportFormats', 'hdrMetadata', 'cancellationEpoch'].filter(k => !(k in report.capabilities)); } finally { await sdk.close(); }
  });
  for (const fixture of ['small-photo.jpg', 'raw-derived.png', 'transparent-photo.png']) {
    await check(`${fixture}: preview/region/crop/exposure/curves/custom mask/repair`, async () => {
      const reference = await PixelMaster.create({ nativeAddonPath: addons.default, renderBackend: 'halide', backend: 'cpu', workerPath: worker, cacheDir: null });
      const candidate = await PixelMaster.create(gpuConfig);
      try {
        const file = path.join(run, 'fixtures', fixture), a = await reference.open(file);
        const beforeGpuOpen = children(), b = await candidate.open(file); assert.deepEqual(children(), beforeGpuOpen);
        assert.ok(b.info.height > 0); report.sourceHeights ??= {}; report.sourceHeights[fixture] = b.info.height;
        const base = b.getRecipe(); let preserved;
        for (const name of ['neutral', 'exposure', 'curves', 'crop', 'custom-mask', 'repair']) {
          const recipe = structuredClone(base);
          if (name === 'exposure') recipe.params.exposure = 0.65;
          if (name === 'curves') { recipe.params.exposure = 0.3; recipe.curves[0] = [[0, 0], [0.4, 0.53], [1, 1]]; }
          if (name === 'crop') { recipe.params.crop.rect = { x: 0.1, y: 0.15, width: 0.7, height: 0.65 }; recipe.params.crop.flipH = true; }
          if (name === 'custom-mask') {
            const doc = { version: 1, slots: Array.from({ length: 8 }, () => ({ visible: true, invert: false, amount: 1, components: [] })) };
            doc.slots[0].components.push({ operation: 'add', geometry: { kind: 'radial', center: [0.5, 0.5], radii: [0.25, 0.3], feather: 0.25, density: 1 } });
            await a.applyCustomMasks(doc); await b.applyCustomMasks(doc); recipe.params.ltAdjustmentBank[102 * 12] = 0.6;
            fs.writeFileSync(path.join(out, `${fixture}.masks.json`), JSON.stringify(doc));
          }
          if (name === 'repair') { const cmd = JSON.stringify({ action: 'addStroke', stroke: { mode: 'stamp', points: [[0.5, 0.5]], radius: 0.07, sourceOffset: [0.12, 0], opacity: 0.8, feather: 0.4 } }); await a.bridge.repairCommand(cmd); await b.bridge.repairCommand(cmd); }
          a.setRecipe(recipe); b.setRecipe(recipe);
          const options = { maxWidth: 127, maxHeight: 97 };
          const x = await a.renderPreview(options), beforeGpuRender = children(), y = await b.renderPreview(options); assert.deepEqual(children(), beforeGpuRender);
          parity(`${fixture}-${name}`, x, y, name === 'neutral' ? 65 : 54);
          fs.writeFileSync(path.join(out, `${fixture}-${name}.recipe.json`), JSON.stringify(recipe));
          if (name === 'neutral') preserved = { frame: y, sha: hash(y.rgba) };
          if (name === 'exposure') { assert.notEqual(hash(y.rgba), preserved.sha); const regionA = await a.renderRegion({ x: 3, y: 5, width: 31, height: 23 }), regionB = await b.renderRegion({ x: 3, y: 5, width: 31, height: 23 }); assert.deepEqual([regionB.originX, regionB.originY, regionB.width, regionB.height, regionB.fullWidth, regionB.fullHeight], [3, 5, 31, 23, b.info.width, b.info.height]); parity(`${fixture}-region`, regionA, regionB); }
        }
        await b.bridge.loadPhoto(image); assert.equal(hash(preserved.frame.rgba), preserved.sha);
        await b.close(); assert.equal(hash(preserved.frame.rgba), preserved.sha);
        await error('closed-photo', () => b.renderPreview(), /closed/);
      } finally { await reference.close(); await candidate.close(); }
    });
  }
  await check('independent sessions, real callback cancellation, reset and error propagation', async () => {
    const sdk = await PixelMaster.create(gpuConfig);
    try {
      const a = await sdk.open(image), b = await sdk.open(image);
      const before = await a.renderPreview({ maxWidth: 100, maxHeight: 80 }), beforeSha = hash(before.rgba);
      b.setAdjustments({ exposure: 1.0 }); await b.renderPreview({ maxWidth: 100, maxHeight: 80 });
      assert.equal(hash((await a.renderPreview({ maxWidth: 100, maxHeight: 80 })).rgba), hash(before.rgba));
      const events = []; b.bridge.setProgressCallback((err, event) => { assert.ifError(err); events.push(event); if (event.operation === 'render' && event.stage === 'prepare') b.cancel(); });
      b.setAdjustments({ exposure: 0.731 });
      await error('callback-cancel', () => b.renderPreview({ maxWidth: 117, maxHeight: 91 }), /cancelled/);
      b.bridge.setProgressCallback(null); b.resetCancellation(); await b.renderPreview({ maxWidth: 117, maxHeight: 91 });
      assert.ok(events.some(e => e.operation === 'render' && e.stage === 'prepare')); report.callbackEvents = events;
      a.cancel(); await error('pre-cancel', () => a.renderRegion({ x: 1, y: 2, width: 7, height: 9 }), /cancelled/); a.resetCancellation();
      const invalid = a.getRecipe(); invalid.version = 999; a.setRecipe(invalid);
      await error('recipe-version', () => a.renderPreview(), /version/);
      await error('missing-source', () => sdk.open(path.join(run, 'missing.jpg')), /open|No such file/);
      await a.close(); assert.equal(hash(before.rgba), beforeSha); await b.renderPreview({ maxWidth: 23, maxHeight: 19 });
    } finally { await sdk.close(); } await error('closed-sdk', () => sdk.open(image), /closed/);
  });
  await check('real JPG/PNG/TIFF/EXR exports and consecutive independent job snapshots', async () => {
    const sdk = await PixelMaster.create(gpuConfig);
    try {
      const a = await sdk.open(path.join(run, 'fixtures/transparent-photo.png')), b = await sdk.open(image);
      const recipeA = a.getRecipe(); recipeA.params.exposure = 0.45; recipeA.curves[0] = [[0, 0], [0.4, 0.5], [1, 1]]; recipeA.dcpProfilePath = path.join(run, 'fixtures/profile-a.dcp'); recipeA.params.ltAdjustmentBank[102 * 12] = 0.35; a.setRecipe(recipeA);
      const recipeB = b.getRecipe(); recipeB.params.exposure = -0.5; recipeB.dcpProfilePath = path.join(run, 'fixtures/profile-b.dcp'); recipeB.params.ltAdjustmentBank[102 * 12] = -0.2; b.setRecipe(recipeB);
      report.jobSnapshots = [];
      for (const [index, photo] of [a, b].entries()) {
        await photo.renderPreview({ maxWidth: 89, maxHeight: 71 });
        const masks = { version: 1, slots: Array.from({ length: 8 }, () => ({ visible: true, invert: false, amount: 1, components: [] })) };
        masks.slots[0].components.push({ operation: 'add', geometry: { kind: 'radial', center: [0.3 + index * 0.4, 0.5], radii: [0.2, 0.3], feather: 0.3, density: 1 } });
        await photo.applyCustomMasks(masks);
        await photo.bridge.repairCommand(JSON.stringify({ action: 'addStroke', stroke: { mode: 'stamp', points: [[0.4 + index * 0.2, 0.5]], radius: 0.07, sourceOffset: [0.12, 0] } }));
        report.jobSnapshots.push({ recipe: photo.getRecipe(), masks, manualEdit: JSON.parse(await photo.bridge.repairCommand('{"action":"exportState"}')) });
      }
      const jobs = [a.export({ path: path.join(out, 'job-a.png') }), b.export({ path: path.join(out, 'job-b.png') })];
      a.setAdjustments({ exposure: -1.5 }); b.setAdjustments({ exposure: 2 });
      report.jobs = await Promise.all(jobs); a.setRecipe(recipeA); b.setRecipe(recipeB);
      for (const [name, photo] of [['a', a], ['b', b]]) { await photo.export({ path: path.join(out, `job-${name}-reference.png`) }); assert.equal(hash(fs.readFileSync(path.join(out, `job-${name}.png`))), hash(fs.readFileSync(path.join(out, `job-${name}-reference.png`)))); }
      for (const format of ['jpg', 'png', 'tiff']) { const filename = path.join(out, `export.${format}`); const result = await a.export({ path: filename }); assert.ok(result.bytesWritten > 0); const reopened = await sdk.open(filename); assert.deepEqual([reopened.info.width, reopened.info.height], [a.info.width, a.info.height]); await reopened.close(); }
      for (const photo of [a, b]) { await photo.bridge.repairCommand('{"action":"clear"}'); await photo.applyCustomMasks({ version: 1, slots: Array.from({ length: 8 }, () => ({ visible: true, invert: false, amount: 1, components: [] })) }); }
      for (const [name, photo] of [['alpha', a], ['opaque', b]]) {
        photo.setAdjustments({ hdrEnabled: true, hdrMaxEv: 3, exposure: 2.25, sdrBrightness: 12, sdrContrast: 9 });
        const result = await photo.export({ path: path.join(out, `hdr-${name}.exr`) }); assert.ok(result.bytesWritten > 0);
        fs.writeFileSync(path.join(out, `hdr-${name}.recipe.json`), JSON.stringify(photo.getRecipe()));
        const reference = await PixelMaster.create({ nativeAddonPath: addons.default, renderBackend: 'halide', backend: 'cpu', workerPath: worker, cacheDir: null });
        try { const source = await reference.open(photo.info.path); source.setRecipe(photo.getRecipe()); await source.export({ path: path.join(out, `hdr-${name}-native.exr`) }); }
        finally { await reference.close(); }
      }
      const target = path.join(out, 'preserve.exr'); fs.writeFileSync(target, 'preserve destination');
      a.setAdjustments({ hdrEnabled: false }); await error('hdr-required', () => a.export({ path: target }), /HDR enabled/); assert.equal(fs.readFileSync(target, 'utf8'), 'preserve destination');
      for (const [name, params, expected] of [['AI', { hdrEnabled: true, retouchBlemish: 30 }, /active AI retouch/], ['overlay', { hdrEnabled: true, retouchBlemish: 0, skinPickerAmount: 20 }, /active overlays/]]) { a.setAdjustments(params); await error(`HDR-unsupported-${name}`, () => a.export({ path: target }), expected); assert.equal(fs.readFileSync(target, 'utf8'), 'preserve destination'); }
      a.setAdjustments({ skinPickerAmount: 0 }); await a.bridge.repairCommand(JSON.stringify({ action: 'addStroke', stroke: { mode: 'stamp', points: [[0.5, 0.5]], radius: 0.1, sourceOffset: [0.1, 0] } }));
      await error('HDR-unsupported-manual', () => a.export({ path: target }), /active manual tool/); assert.equal(fs.readFileSync(target, 'utf8'), 'preserve destination');
      await error('replay-error', () => a.bridge.repairCommand('{"action":"importState","state":"invalid"}'), /parse|invalid|expected/); assert.equal(fs.readFileSync(target, 'utf8'), 'preserve destination');
      assert.ok(!fs.readdirSync(out).some(n => n.endsWith('.tmp')), 'atomic temporary exports must be removed');
    } finally { await sdk.close(); }
  });
  report.passed = report.checks.every(c => c.passed); save();
});
