#!/usr/bin/env node
/**
 * Measure exact per-process CUDA VRAM footprint of PixelMaster (`pm-halide-worker-cuda`
 * + Node/ORT `pm_napi.node`) at each lifecycle milestone on DSC08947.ARW.
 */
import { execSync } from 'node:child_process';
import path from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const ROOT = '/home/choco/Downloads/pixelmaster';

process.env.PM_RUNTIME_DIR ||= path.join(ROOT, 'build/backend-workers-v50');
process.env.PM_RETOUCH_MODELS ||= path.join(ROOT, 'ml/exports');
process.env.PM_MODELS ||= path.join(ROOT, 'models');
process.env.ORT_DYLIB_PATH ||= path.join(ROOT, 'build/onnxruntime-gpu/lib/libonnxruntime.so.1.29.0');
process.env.PM_AI_CPU ||= '1';

const addon = require(path.join(ROOT, 'electron/native/pm_napi.node'));
const photoPath = process.argv[2] || path.join(ROOT, 'example-arw/DSC08947.ARW');

function queryPmVram(label) {
  try {
    const out = execSync(
      'nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits',
      { encoding: 'utf8' },
    );
    const lines = out
      .trim()
      .split('\n')
      .filter((l) => l.includes('pm-halide-worker') || l.includes(String(process.pid)));
    console.log(`[VRAM] ${label}: ${lines.length ? lines.join(' | ') : '0 MiB'}`);
  } catch (e) {
    console.log(`[VRAM] ${label}: query failed (${e.message})`);
  }
}

async function main() {
  const bridge = new addon.PixelMasterBridge();
  await bridge.probeBackend();
  queryPmVram('1. After probeBackend');

  await bridge.loadPhoto(photoPath);
  queryPmVram('2. After loadPhoto (33MP RAW)');

  const baseParams = JSON.parse(addon.defaultAdjustParamsJson());
  await bridge.renderPreview(JSON.stringify({ ...baseParams, exposure: 0.2 }), null, null, 1024, 1024, false, true);
  queryPmVram('3. After 1024px draft drag');

  await bridge.renderPreview(JSON.stringify({ ...baseParams, exposure: 0.4 }), null, null, 2560, 2560, false, false);
  queryPmVram('4. After 2560px settled frame');

  await bridge.renderPreview(JSON.stringify({ ...baseParams, faceSmooth: 60 }), null, null, 1536, 1536, false, true);
  queryPmVram('5. After 1536px beauty drag');

  await bridge.renderRegion(JSON.stringify({ ...baseParams, exposure: 0.3 }), null, null, 1500, 2000, 1024, 1024, false, true);
  queryPmVram('6. After 100% zoomed 1024x1024 ROI');

  await bridge.close();
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
