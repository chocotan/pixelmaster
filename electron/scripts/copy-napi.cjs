const fs = require('node:fs');
const path = require('node:path');

if (process.env.CARGO_TARGET_DIR === '') throw new Error('CARGO_TARGET_DIR must not be empty');
const targetTriple = process.env.CARGO_BUILD_TARGET || '';
const targetDir = process.env.CARGO_TARGET_DIR
  ? path.resolve(process.env.CARGO_TARGET_DIR)
  : path.resolve(__dirname, '../../rust/target');
const releaseDir = path.join(targetDir, targetTriple, 'release');

const libName =
  process.platform === 'darwin'
    ? 'libpm_napi.dylib'
    : process.platform === 'win32'
      ? 'pm_napi.dll'
      : 'libpm_napi.so';

const src = path.join(releaseDir, libName);
const dstDir = path.resolve(__dirname, '../native');
const dst = path.join(dstDir, 'pm_napi.node');

if (!fs.existsSync(src)) {
  console.error(`Missing built native addon: ${src}`);
  process.exit(1);
}
fs.mkdirSync(dstDir, { recursive: true });
// Electron may still map the previous inode. Publish a new file atomically
// instead of truncating a live native addon underneath the running process.
const staged = `${dst}.${process.pid}.tmp`;
fs.copyFileSync(src, staged);
fs.renameSync(staged, dst);
console.log(`Copied ${src} -> ${dst}`);
