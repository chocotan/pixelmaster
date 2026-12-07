#!/usr/bin/env node
/**
 * Real end-to-end interactive latency profiler for PixelMaster native stack
 * (Node NAPI -> pm-sdk -> pm-engine -> Unix socket/memfd -> pm-halide-worker).
 *
 * Usage:
 *   node ml/tools/bench_interactive_latency.mjs [photo_path]
 */
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { performance } from 'node:perf_hooks';

const require = createRequire(import.meta.url);
const ROOT = '/home/choco/Downloads/pixelmaster';

process.env.PM_RUNTIME_DIR ||= path.join(ROOT, 'build/backend-workers-v50');
process.env.PM_RETOUCH_MODELS ||= path.join(ROOT, 'ml/exports');
process.env.PM_MODELS ||= path.join(ROOT, 'models');
process.env.ORT_DYLIB_PATH ||= path.join(ROOT, 'build/onnxruntime-gpu/lib/libonnxruntime.so.1.29.0');
// Keep ONNX on CPU so active GPU training is never disturbed.
process.env.PM_AI_CPU ||= '1';

const addon = require(path.join(ROOT, 'electron/native/pm_napi.node'));
const photoPath = process.argv[2] || path.join(ROOT, 'example-arw/DSC08947.ARW');

function fmt(ms) {
  return `${ms.toFixed(1)}ms`;
}

function stats(arr) {
  const sorted = [...arr].sort((a, b) => a - b);
  const avg = arr.reduce((a, b) => a + b, 0) / arr.length;
  const p50 = sorted[Math.floor(sorted.length * 0.5)];
  const p95 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))];
  return { avg, p50, p95, min: sorted[0], max: sorted[sorted.length - 1] };
}

async function main() {
  console.log(`=== PixelMaster Real Interactive Latency Benchmark ===`);
  console.log(`Photo: ${photoPath}`);
  console.log(`PM_RUNTIME_DIR=${process.env.PM_RUNTIME_DIR} PM_HALIDE_BACKEND=${process.env.PM_HALIDE_BACKEND || 'auto'}`);

  const bridge = new addon.PixelMasterBridge();
  const tProbe0 = performance.now();
  const backend = await bridge.probeBackend();
  console.log(`probeBackend (${fmt(performance.now() - tProbe0)}):`, JSON.stringify(backend));

  const tLoad0 = performance.now();
  const meta = await bridge.loadPhoto(photoPath);
  console.log(`loadPhoto (${fmt(performance.now() - tLoad0)}):`, JSON.stringify({
    width: meta.width, height: meta.height, isRaw: meta.isRaw, format: meta.format,
  }));

  const baseParams = JSON.parse(addon.defaultAdjustParamsJson());

  // 1. Cold settled preview (2560px)
  {
    const t0 = performance.now();
    const f = await bridge.renderPreview(JSON.stringify(baseParams), null, null, 2560, 2560, false, false);
    const wall = performance.now() - t0;
    console.log(`[1] Cold settled 2560px: ${f.width}x${f.height} | wall=${fmt(wall)} | gpuMs=${fmt(f.gpuMs)} | overhead=${fmt(wall - f.gpuMs)}`);
  }

  // 2. Interactive exposure drag @ 1536px (10 ticks)
  {
    const walls = [], gpus = [], ovhs = [];
    for (let i = 1; i <= 10; i++) {
      const p = { ...baseParams, exposure: i * 0.15 };
      const t0 = performance.now();
      const f = await bridge.renderPreview(JSON.stringify(p), null, null, 1536, 1536, false, true);
      const wall = performance.now() - t0;
      walls.push(wall); gpus.push(f.gpuMs); ovhs.push(wall - f.gpuMs);
    }
    const ws = stats(walls), gs = stats(gpus), os = stats(ovhs);
    console.log(`[2] Color drag 1536px (10x): wall avg=${fmt(ws.avg)} p50=${fmt(ws.p50)} max=${fmt(ws.max)} | gpu avg=${fmt(gs.avg)} | overhead avg=${fmt(os.avg)}`);
  }

  // 3. Interactive exposure drag @ 1024px (10 ticks)
  {
    const walls = [], gpus = [], ovhs = [];
    for (let i = 1; i <= 10; i++) {
      const p = { ...baseParams, exposure: -0.5 + i * 0.12 };
      const t0 = performance.now();
      const f = await bridge.renderPreview(JSON.stringify(p), null, null, 1024, 1024, false, true);
      const wall = performance.now() - t0;
      walls.push(wall); gpus.push(f.gpuMs); ovhs.push(wall - f.gpuMs);
    }
    const ws = stats(walls), gs = stats(gpus), os = stats(ovhs);
    console.log(`[3] Color drag 1024px (10x): wall avg=${fmt(ws.avg)} p50=${fmt(ws.p50)} max=${fmt(ws.max)} | gpu avg=${fmt(gs.avg)} | overhead avg=${fmt(os.avg)}`);
  }

  // 4. Interactive exposure drag @ 768px (10 ticks)
  {
    const walls = [], gpus = [], ovhs = [];
    for (let i = 1; i <= 10; i++) {
      const p = { ...baseParams, exposure: -0.3 + i * 0.09 };
      const t0 = performance.now();
      const f = await bridge.renderPreview(JSON.stringify(p), null, null, 768, 768, false, true);
      const wall = performance.now() - t0;
      walls.push(wall); gpus.push(f.gpuMs); ovhs.push(wall - f.gpuMs);
    }
    const ws = stats(walls), gs = stats(gpus), os = stats(ovhs);
    console.log(`[4] Color drag  768px (10x): wall avg=${fmt(ws.avg)} p50=${fmt(ws.p50)} max=${fmt(ws.max)} | gpu avg=${fmt(gs.avg)} | overhead avg=${fmt(os.avg)}`);
  }

  // 5. After 3.5s idle pause (triggers IDLE_TRIM=3s!)
  {
    await new Promise((r) => setTimeout(r, 3600));
    const p = { ...baseParams, exposure: 0.42 };
    const t0 = performance.now();
    const f = await bridge.renderPreview(JSON.stringify(p), null, null, 1536, 1536, false, true);
    const wall = performance.now() - t0;
    console.log(`[5] First drag after 3.6s pause (1536px): wall=${fmt(wall)} | gpuMs=${fmt(f.gpuMs)} | overhead=${fmt(wall - f.gpuMs)}`);
  }

  // 6. Settled 2560px drag comparison
  {
    const walls = [], gpus = [], ovhs = [];
    for (let i = 1; i <= 5; i++) {
      const p = { ...baseParams, contrast: i * 10 };
      const t0 = performance.now();
      const f = await bridge.renderPreview(JSON.stringify(p), null, null, 2560, 2560, false, false);
      const wall = performance.now() - t0;
      walls.push(wall); gpus.push(f.gpuMs); ovhs.push(wall - f.gpuMs);
    }
    const ws = stats(walls), gs = stats(gpus), os = stats(ovhs);
    console.log(`[6] Settled 2560px (5x): wall avg=${fmt(ws.avg)} p50=${fmt(ws.p50)} max=${fmt(ws.max)} | gpu avg=${fmt(gs.avg)} | overhead avg=${fmt(os.avg)}`);
  }

  // 7. Beauty slider drag (faceSmooth via Halide portraiture) @ 1536px
  {
    const walls = [], gpus = [], ovhs = [];
    for (let i = 1; i <= 5; i++) {
      const p = { ...baseParams, faceSmooth: i * 15 };
      const t0 = performance.now();
      const f = await bridge.renderPreview(JSON.stringify(p), null, null, 1536, 1536, false, true);
      const wall = performance.now() - t0;
      walls.push(wall); gpus.push(f.gpuMs); ovhs.push(wall - f.gpuMs);
    }
    const ws = stats(walls), gs = stats(gpus), os = stats(ovhs);
    console.log(`[7] Beauty drag (faceSmooth, 1536px, 5x): wall avg=${fmt(ws.avg)} max=${fmt(ws.max)} | gpu avg=${fmt(gs.avg)} | overhead avg=${fmt(os.avg)}`);
  }

  // 8. Zoomed 100% region tiles: 4x sequential vs 1x darktable-style viewport ROI
  {
    const p = { ...baseParams, exposure: 0.35 };
    const pJson = JSON.stringify(p);
    const t0 = performance.now();
    let gpuSum = 0;
    const tiles = [
      [0, 0, 1024, 1024],
      [1024, 0, 1024, 1024],
      [0, 1024, 1024, 1024],
      [1024, 1024, 1024, 1024],
    ];
    for (const [ox, oy, w, h] of tiles) {
      const r = await bridge.renderRegion(pJson, null, null, ox, oy, w, h, false, true);
      gpuSum += r.gpuMs;
    }
    const wall = performance.now() - t0;
    console.log(`[8a] Zoomed 4x 1024px tiles sequential: wall=${fmt(wall)} | gpuSum=${fmt(gpuSum)} (${fmt(gpuSum / 4)}/tile) | overhead=${fmt(wall - gpuSum)}`);

    const rWalls = [], rGpus = [];
    for (let i = 1; i <= 5; i++) {
      const rp = JSON.stringify({ ...baseParams, exposure: 0.1 * i });
      const ts = performance.now();
      const r = await bridge.renderRegion(rp, null, null, 1500, 2000, 1024, 1024, false, true);
      rWalls.push(performance.now() - ts);
      rGpus.push(r.gpuMs);
    }
    const rws = stats(rWalls), rgs = stats(rGpus);
    console.log(`[8b] Zoomed 1x 1024px viewport ROI (5x): wall avg=${fmt(rws.avg)} p50=${fmt(rws.p50)} max=${fmt(rws.max)} | gpu avg=${fmt(rgs.avg)}`);
  }

  // 9. AI analysis + AI retouch active while dragging exposure
  {
    const tAn = performance.now();
    try {
      const an = await bridge.analyzeCurrentPhoto(false);
      console.log(`[9a] analyzeCurrentPhoto (${fmt(performance.now() - tAn)}): faces=${an.faces?.length ?? an.faceCount ?? '?'}`);
      // Warm one settled retouch frame first
      const retP = { ...baseParams, retouchBlemish: 60 };
      const tWarm = performance.now();
      const fw = await bridge.renderPreview(JSON.stringify(retP), null, null, 2048, 2048, false, false);
      console.log(`[9b] AI retouch warm settled 2048px: wall=${fmt(performance.now() - tWarm)} | gpuMs=${fmt(fw.gpuMs)}`);

      const walls = [], gpus = [], ovhs = [];
      for (let i = 1; i <= 6; i++) {
        const p = { ...retP, exposure: i * 0.2 };
        const t0 = performance.now();
        const f = await bridge.renderPreview(JSON.stringify(p), null, null, 1024, 1024, false, true);
        const wall = performance.now() - t0;
        walls.push(wall); gpus.push(f.gpuMs); ovhs.push(wall - f.gpuMs);
      }
      const steadyW = stats(walls.slice(1)), steadyG = stats(gpus.slice(1)), steadyO = stats(ovhs.slice(1));
      console.log(`[9c] Exposure drag WITH AI retouch (req 1024px): 1st=${fmt(walls[0])} | steady(5x) wall avg=${fmt(steadyW.avg)} p50=${fmt(steadyW.p50)} | gpu avg=${fmt(steadyG.avg)} | ovh avg=${fmt(steadyO.avg)}`);

      // 10. Local adjustment slider drag (subject mask exposure) @ 1024px
      const lwalls = [], lgpus = [];
      for (let i = 1; i <= 5; i++) {
        const lp = {
          ...baseParams,
          localMask: 1,
          localSemantic: 0,
          localExposure: i * 0.25,
        };
        const t0 = performance.now();
        const f = await bridge.renderPreview(JSON.stringify(lp), null, null, 1024, 1024, false, true);
        lwalls.push(performance.now() - t0);
        lgpus.push(f.gpuMs);
      }
      const lws = stats(lwalls), lgs = stats(lgpus);
      console.log(`[10] Local adjustment drag (1024px, 5x): wall avg=${fmt(lws.avg)} p50=${fmt(lws.p50)} max=${fmt(lws.max)} | gpu avg=${fmt(lgs.avg)}`);
    } catch (err) {
      console.log(`[9] AI retouch skipped: ${err?.message || err}`);
    }
  }

  await bridge.close();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
