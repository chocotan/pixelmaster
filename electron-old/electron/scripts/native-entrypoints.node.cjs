const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const ts = require('typescript');

const repo = path.resolve(__dirname, '../..');

for (const backend of [undefined, 'cpu', 'auto', 'invalid']) test(`native bridges preserve SDK configuration (PM_BACKEND=${backend})`, () => {
  const file = path.join(repo, 'electron/electron-src/nativeBridge.ts');
  const code = ts.transpileModule(fs.readFileSync(file, 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, esModuleInterop: true },
  }).outputText;
  const env = {
    ORT_DYLIB_PATH: '/local/ort', PM_MODELS: '/local/models', PM_RETOUCH_MODELS: '/local/retouch',
    PM_RENDER_BACKEND: 'wgpu',
  };
  if (backend !== undefined) env.PM_BACKEND = backend;
  const originalEnv = { ...env };
  const calls = [];
  const addon = { PixelMasterBridge: class { constructor(...args) { calls.push(args); } } };
  const exports = {};
  vm.runInNewContext(code, {
    exports, __dirname: path.dirname(file), console,
    process: { env, platform: 'linux', cwd: () => repo },
    require(name) {
      if (name === 'electron') return { app: { isPackaged: false } };
      if (name === 'node:path') return path;
      if (name === 'node:fs') return { existsSync: () => true };
      if (name === './renderScheduler') {
        return {
          createNativeRenderScheduler: () => ({ invalidate() {}, submit: (_p, fn) => fn() }),
          nativeRequestPolicy: () => ({ priority: 0 }),
        };
      }
      if (name.endsWith('pm_napi.node')) return addon;
      throw new Error(`unexpected import: ${name}`);
    },
  }, { filename: file });
  const foreground = exports.ensureBridge().bridge;
  assert.equal(exports.ensureBridge().bridge, foreground);
  assert.notEqual(exports.createBridgeInstance(), foreground);
  assert.deepEqual(
    calls.map((args) => JSON.parse(args[0])),
    ['ui', 'worker'].map((pipelineCacheSlot) => ({
      backend: 'auto',
      pipelineCacheSlot,
      modelsDir: '/local/models',
      retouchModelsDir: '/local/retouch',
      ortLibrary: '/local/ort',
    })),
  );
  assert.deepEqual(env, originalEnv);
});

test('N-API copier preserves the previous inode and honors the Cargo target directory', () => {
  const buildTmp = path.join(repo, 'build/tmp');
  fs.mkdirSync(buildTmp, { recursive: true });
  const fixture = fs.mkdtempSync(path.join(buildTmp, 'native-copy-test-'));
  const script = path.join(repo, 'electron/scripts/copy-napi.cjs');
  const scriptDir = path.join(fixture, 'electron/scripts');
  const target = path.join(fixture, 'cargo-target');
  const source = path.join(target, 'x86_64-unknown-linux-gnu/release/libpm_napi.so');
  const dest = path.join(fixture, 'electron/native/pm_napi.node');
  fs.mkdirSync(path.dirname(source), { recursive: true });
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  fs.writeFileSync(source, 'new addon');
  fs.writeFileSync(dest, 'previous addon');
  const previous = fs.openSync(dest, 'r');
  try {
    vm.runInNewContext(fs.readFileSync(script, 'utf8'), {
      __dirname: scriptDir, require, console: { log() {} },
      process: {
        env: { CARGO_TARGET_DIR: target, CARGO_BUILD_TARGET: 'x86_64-unknown-linux-gnu' },
        platform: 'linux', pid: process.pid,
        exit(code) { throw new Error(`unexpected copier exit: ${code}`); },
      },
    }, { filename: script });
    assert.equal(fs.readFileSync(dest, 'utf8'), 'new addon');
    assert.equal(fs.readFileSync(previous, 'utf8'), 'previous addon');
    assert.deepEqual(fs.readdirSync(path.dirname(dest)), ['pm_napi.node']);
  } finally {
    fs.closeSync(previous);
    fs.rmSync(fixture, { recursive: true, force: true });
  }
});
