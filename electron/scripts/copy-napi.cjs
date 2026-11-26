const fs = require('node:fs');
const path = require('node:path');

const src = path.resolve(__dirname, '../../src-tauri/target/release/libpm_napi.so');
const dstDir = path.resolve(__dirname, '../native');
const dst = path.join(dstDir, 'pm_napi.node');

if (!fs.existsSync(src)) {
  console.error(`Missing built native addon: ${src}`);
  process.exit(1);
}
fs.mkdirSync(dstDir, { recursive: true });
fs.copyFileSync(src, dst);
console.log(`Copied ${src} -> ${dst}`);
