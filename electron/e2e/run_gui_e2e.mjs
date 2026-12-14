import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';
import { summarizePresentationGaps, summarizeSliderTraces } from './sliderMetrics.mjs';
import {
  MIXED_BODY_FIELDS, MIXED_REQUIRED_FIELDS, MIXED_ZOOMS, assertSameCamera, assertSameCanvasRegion,
  assertSamePixels, assertScreenshotMatchesSlot, halfStrength, pixelHash, sampleCommittedPixels,
  workingViewportStatus,
} from './mixedPreviewChecks.mjs';
import { runAcceptanceProfile, acceptanceEntries, acceptanceRoot, artifactIdentity } from './acceptanceProfile.mjs';
import { buildCatalog } from './acceptanceCatalog.mjs';
import { runAcceptanceSelfChecks } from './acceptanceProfile.selftest.mjs';
import { runMixedPreviewSelfChecks } from './mixedPreviewChecks.selftest.mjs';
import {
  CdpClient,
  decodePng,
  diffDecodedRgbaStats,
  findFreePort,
  meanPixelAbsDiff,
  summarizeRgbaRegion,
  waitForCdpTargets,
} from './cdp_client.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
export const runnerSourceSHA = createHash('sha256').update(fs.readFileSync(__filename)).digest('hex');
const electronRoot = path.resolve(__dirname, '..');
const nativeV8Root = path.resolve(electronRoot, '../ml/qa/ui_preview_performance/20261210_slider_latency_v1/native-v8');

export function parseCliArgs(argv) {
  const opts = {
    dryRun: false,
    keepLogs: false,
    profileOnly: false,
    adjustOnly: false,
    twoPhotoProfile: false,
    mixedPreviewProfile: false,
    acceptanceProfile: false,
    acceptancePhase: 'function',
    acceptanceSamples: null,
    acceptanceFeature: null,
    acceptanceStart: null,
    acceptanceRepeats: 1,
    outputDir: null,
    openDir: process.env.PM_E2E_PROJECT_DIR || null,
    electronBin: path.join(electronRoot, 'node_modules/.bin/electron'),
    timeoutMs: 120000,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === '--dry-run') opts.dryRun = true;
    else if (a === '--keep-logs') opts.keepLogs = true;
    else if (a === '--profile-only') opts.profileOnly = true;
    else if (a === '--adjust-only') opts.adjustOnly = true;
    else if (a === '--two-photo-profile') opts.twoPhotoProfile = true;
    else if (a === '--mixed-preview-profile') opts.mixedPreviewProfile = true;
    else if (a === '--acceptance-profile') opts.acceptanceProfile = true;
    else if (a.startsWith('--acceptance-phase=')) opts.acceptancePhase = a.slice('--acceptance-phase='.length);
    else if (a.startsWith('--acceptance-samples=')) opts.acceptanceSamples = path.resolve(a.slice('--acceptance-samples='.length));
    else if (a.startsWith('--acceptance-feature=')) opts.acceptanceFeature = a.slice('--acceptance-feature='.length);
    else if (a.startsWith('--acceptance-start=')) opts.acceptanceStart = a.slice('--acceptance-start='.length);
    else if (a === '--acceptance-discovery-already') opts.acceptanceDiscoveryAlready = true;
    else if (a === '--acceptance-fast-capture') opts.acceptanceFastCapture = true;
    else if (a.startsWith('--acceptance-repeats=')) opts.acceptanceRepeats = Number(a.slice('--acceptance-repeats='.length));
    else if (a.startsWith('--acceptance-')) throw new Error(`Unsupported acceptance option: ${a}`);
    else if (a.startsWith('--output-dir=')) opts.outputDir = path.resolve(a.slice('--output-dir='.length));
    else if (a.startsWith('--open-dir=')) opts.openDir = a.slice('--open-dir='.length);
    else if (a === '--open-dir' && argv[i + 1]) opts.openDir = argv[++i];
    else if (a.startsWith('--electron=')) opts.electronBin = a.slice('--electron='.length);
    else if (a.startsWith('--timeout-ms=')) opts.timeoutMs = Number(a.slice('--timeout-ms='.length)) || 120000;
  }
  if (!opts.openDir) {
    const sampleDir = path.resolve(electronRoot, '../example-arw');
    if (fs.existsSync(sampleDir)) opts.openDir = sampleDir;
  }
  if (opts.mixedPreviewProfile) {
    assert.ok(!opts.twoPhotoProfile && !opts.profileOnly && !opts.adjustOnly,
      '--mixed-preview-profile is an independent scenario');
    opts.outputDir ??= path.join(nativeV8Root, 'mixed-preview-profile');
    const relativeOutput = path.relative(nativeV8Root, opts.outputDir);
    assert.ok(relativeOutput !== '..' && !relativeOutput.startsWith(`..${path.sep}`) && !path.isAbsolute(relativeOutput),
      '--mixed-preview-profile evidence must be inside ml/qa/ui_preview_performance/20261210_slider_latency_v1/native-v8');
    assert.ok(opts.openDir, '--mixed-preview-profile requires --open-dir (sources are copied before launch)');
  }
  assert.ok(opts.acceptanceStart === null || opts.acceptanceProfile, '--acceptance-start requires --acceptance-profile');
  if (opts.acceptanceProfile) {
    assert.ok(!opts.mixedPreviewProfile && !opts.twoPhotoProfile && !opts.profileOnly && !opts.adjustOnly,
      '--acceptance-profile is an independent scenario');
    assert.ok(['discovery', 'evidence', 'function', 'performance'].includes(opts.acceptancePhase), 'Unknown acceptance phase');
    assert.ok(Number.isInteger(opts.acceptanceRepeats) && opts.acceptanceRepeats > 0, '--acceptance-repeats must be a positive integer (no fixed quota)');
    assert.ok(opts.dryRun || opts.openDir, '--acceptance-profile requires --open-dir; sources are copied before launch');
    assert.ok(opts.dryRun || opts.acceptancePhase === 'discovery' || opts.acceptanceSamples,
      'Evidence/function/performance needs --acceptance-samples=<explicit local input plan.json>');
    opts.outputDir ??= path.join(acceptanceRoot, 'runs');
    const relativeOutput = path.relative(acceptanceRoot, opts.outputDir);
    assert.ok(relativeOutput !== '..' && !relativeOutput.startsWith(`..${path.sep}`) && !path.isAbsolute(relativeOutput),
      'Acceptance evidence must remain inside native-v8/acceptance');
    if (opts.acceptanceFeature || opts.acceptanceStart !== null) acceptanceEntries(opts);
  }
  return opts;
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

function percentile(values, p) {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx];
}

/**
 * Build a minimal uncompressed/zlib RGBA PNG buffer in pure Node for --dry-run tests.
 */
export function buildSyntheticPng(width, height, fillFn) {
  const crcTable = new Uint32Array(256);
  for (let n = 0; n < 256; n += 1) {
    let c = n;
    for (let k = 0; k < 8; k += 1) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    crcTable[n] = c >>> 0;
  }
  const crc32 = (buf) => {
    let c = 0xffffffff;
    for (let i = 0; i < buf.length; i += 1) {
      c = crcTable[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
    }
    return (c ^ 0xffffffff) >>> 0;
  };
  const chunk = (type, data) => {
    const out = Buffer.alloc(12 + data.length);
    out.writeUInt32BE(data.length, 0);
    out.write(type, 4, 4, 'ascii');
    data.copy(out, 8);
    out.writeUInt32BE(crc32(out.subarray(4, 8 + data.length)), 8 + data.length);
    return out;
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bitDepth
  ihdr[9] = 6; // RGBA
  const raw = Buffer.alloc(height * (1 + width * 4));
  for (let y = 0; y < height; y += 1) {
    const row = y * (1 + width * 4);
    raw[row] = 0; // None filter
    for (let x = 0; x < width; x += 1) {
      const [r, g, b, a] = fillFn(x, y);
      const o = row + 1 + x * 4;
      raw[o] = r;
      raw[o + 1] = g;
      raw[o + 2] = b;
      raw[o + 3] = a;
    }
  }
  const sig = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  return Buffer.concat([sig, chunk('IHDR', ihdr), chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
}

/**
 * Parse a PixelMaster Electron log file and validate performance/GPU invariants.
 */
export function assertSessionLogClean(logText) {
  const lines = logText.split(/\r?\n/).filter(Boolean);
  const cpuFallbacks = [];
  const neutralGrayDraws = [];
  const slowHistograms = [];
  const cudaOomErrors = [];

  for (const line of lines) {
    if (
      /"provider":"Cpu"/i.test(line) ||
      /\bprovider=Cpu\b/i.test(line) ||
      /"transientCpuStageFallbacks":[1-9]\d*/.test(line) ||
      /\btransientCpuStageFallbacks=[1-9]\d*/.test(line) ||
      /using CPU:/i.test(line)
    ) {
      cpuFallbacks.push(line);
    }
    if (/u_hasNeutral=0/i.test(line)) {
      neutralGrayDraws.push(line);
    }
    if (/\bglobal_histogram\b/.test(line)) {
      const m = /\bdurationMs=([0-9.]+)/.exec(line);
      if (m && Number(m[1]) > 50) {
        slowHistograms.push({ durationMs: Number(m[1]), line });
      }
    }
    if (/CUDA VRAM exhausted|GPU session init failed|CPU fallback disabled/i.test(line)) {
      cudaOomErrors.push(line);
    }
  }

  return {
    lineCount: lines.length,
    cpuFallbacks,
    neutralGrayDraws,
    slowHistograms,
    cudaOomErrors,
    ok:
      cpuFallbacks.length === 0 &&
      neutralGrayDraws.length === 0 &&
      slowHistograms.length === 0 &&
      cudaOomErrors.length === 0,
  };
}

function runDryCheck(opts) {
  runMixedPreviewSelfChecks();
  runAcceptanceSelfChecks();
  // 1. Verify Node 22+ built-in WebSocket and fetch
  assert.equal(typeof WebSocket, 'function', 'Node built-in WebSocket must exist');
  assert.equal(typeof fetch, 'function', 'Node built-in fetch must exist');

  // 2. Verify PNG decoder & RGBA region sampler
  const pngA = buildSyntheticPng(16, 16, (x, y) => [x * 15, y * 15, 140, 255]);
  const decA = decodePng(pngA);
  assert.equal(decA.width, 16);
  assert.equal(decA.height, 16);
  const sumA = summarizeRgbaRegion(decA, 5);
  assert.equal(sumA.isNonBlack, true);
  assert.equal(sumA.isFlatGray84, false);

  const grayPng = buildSyntheticPng(16, 16, () => [84, 84, 84, 255]);
  const sumGray = summarizeRgbaRegion(decodePng(grayPng), 5);
  assert.equal(sumGray.isFlatGray84, true);
  assert.ok(meanPixelAbsDiff(sumA, sumGray) > 10);

  // 3. Verify log parser detects violations and accepts clean logs
  const cleanRes = assertSessionLogClean([
    '2026-12-10T01:00:00.000+08:00 [INFO] [BACKEND] probe durationMs=120.00 backend=wgpu-vulkan device="NVIDIA RTX A4000"',
    '2026-12-10T01:00:01.000+08:00 [INFO] [RENDER] global_histogram durationMs=8.40 bins=256 neutral=false',
    '2026-12-10T01:00:02.000+08:00 [INFO] [UI_TIMING] ui_paint_complete traceId=1 timings={"provider":"Cuda","transientCpuStageFallbacks":0}',
  ].join('\n'));
  assert.equal(cleanRes.ok, true);

  const badRes = assertSessionLogClean([
    '2026-12-10T01:00:01.000+08:00 [WARN] [RENDER] global_histogram durationMs=189.29 slow=true',
    '2026-12-10T01:00:02.000+08:00 [INFO] [UI_TIMING] ui_paint_complete traceId=2 timings={"provider":"Cpu","transientCpuStageFallbacks":1}',
    '2026-12-10T01:00:03.000+08:00 [WARN] [WEBGL] u_hasNeutral=0 gray draw',
  ].join('\n'));
  assert.equal(badRes.ok, false);
  assert.equal(badRes.cpuFallbacks.length, 1);
  assert.equal(badRes.neutralGrayDraws.length, 1);
  assert.equal(badRes.slowHistograms.length, 1);

  // 4. Verify Electron binary & build files readiness
  const checks = {
    electronBin: fs.existsSync(opts.electronBin),
    mainJs: fs.existsSync(path.join(electronRoot, 'dist-electron/main.js')),
    indexHtml: fs.existsSync(path.join(electronRoot, 'dist/index.html')),
    nativeAddon: fs.existsSync(path.join(electronRoot, 'native/pm_napi.node')),
    openDir: opts.openDir ? fs.existsSync(opts.openDir) : false,
  };
  console.log(JSON.stringify({ mode: 'dry-run', ok: true, runnerSourceSHA, opts, checks }, null, 2));
}

async function waitForSelector(cdp, selector, timeoutMs = 20000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const found = await cdp.evaluate(`Boolean(document.querySelector(${JSON.stringify(selector)}))`);
    if (found) return;
    await sleep(100);
  }
  throw new Error(`Timed out waiting for selector: ${selector}`);
}

async function getElementBox(cdp, selector) {
  return cdp.evaluate(`(() => {
    const el = document.querySelector(${JSON.stringify(selector)});
    if (!el) return null;
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return null;
    return { x: r.left, y: r.top, width: r.width, height: r.height };
  })()`);
}

async function clickSelector(cdp, selector) {
  const box = await getElementBox(cdp, selector);
  assert.ok(box, `Expected clickable element: ${selector}`);
  await cdp.click(box.x + box.width / 2, box.y + box.height / 2);
}

async function waitForNativePhoto(cdp, photoTitle, timeoutMs = 10000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const ready = await cdp.evaluate(`(() => {
      const canvas = document.querySelector('canvas');
      const key = canvas && Object.keys(canvas).find((name) => name.startsWith('__reactFiber$'));
      let fiber = key ? canvas[key] : null;
      while (fiber) {
        let hook = fiber.memoizedState;
        while (hook) {
          const value = hook.memoizedState;
          const candidate = Array.isArray(value) ? value[0] : value?.current ?? value;
          if (candidate && typeof candidate.nativeReadyEpoch === 'number' && candidate.presenter) {
            const name = candidate.activePhotoPath?.split(String.fromCharCode(92)).join('/').split('/').pop();
            return Boolean(name && ${JSON.stringify(photoTitle)}.includes(name)
              && candidate.nativeReadyEpoch === candidate.photoEpoch && candidate.activeMeta);
          }
          hook = hook.next;
        }
        fiber = fiber.return;
      }
      return false;
    })()`);
    if (ready) return;
    await sleep(60);
  }
  throw new Error(`Timed out waiting for native metadata: ${photoTitle}`);
}

async function getActiveImageSampleBox(cdp, pendingPhoto = false) {
  const box = await cdp.evaluate(`(() => {
    const canvas = document.querySelector('[data-testid="pm-viewport-canvas"]');
    if (!canvas) return null;
    const cr = canvas.getBoundingClientRect();
    const imgBox = document.querySelector('[data-testid="pm-image-box"]') || canvas.nextElementSibling;
    const ir = imgBox ? imgBox.getBoundingClientRect() : cr;
    const x0 = Math.max(cr.left, ir.left);
    const y0 = Math.max(cr.top, ir.top);
    const x1 = Math.min(cr.right, ir.right);
    const y1 = Math.min(cr.bottom, ir.bottom);
    if (x1 - x0 < 8 || y1 - y0 < 8) return { x: cr.left, y: cr.top, width: cr.width, height: cr.height };
    return { x: x0, y: y0, width: x1 - x0, height: y1 - y0, imageBox: { width: ir.width, height: ir.height } };
  })()`);
  if (pendingPhoto && !box) return null;
  assert.ok(box && box.width > 8 && box.height > 8, 'Canvas/image box not visible');
  return box;
}

async function waitForNonBlackCanvas(cdp, timeoutMs = 20000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const box = await getActiveImageSampleBox(cdp, true);
    if (box) {
      const sample = await cdp.sampleRegionPixels(box, 7);
      if (sample.isNonBlack) return { box, sample };
    }
    await sleep(100);
  }
  throw new Error('Timed out waiting for non-black <canvas> render');
}

// Read-only React inspection; all edits below still enter through real controls.
function pageViewportContext() {
  const canvas = document.querySelector('[data-testid="pm-viewport-canvas"]');
  const key = canvas && Object.keys(canvas).find((name) => name.startsWith('__reactFiber$'));
  let fiber = key ? canvas[key] : null;
  let props = null;
  let controller = null;
  while (fiber) {
    if (!props && fiber.memoizedProps?.presenter) props = fiber.memoizedProps;
    let hook = fiber.memoizedState;
    while (hook) {
      const value = hook.memoizedState;
      const candidate = Array.isArray(value) ? value[0] : value?.current ?? value;
      if (candidate?.presenter && typeof candidate.nativeReadyEpoch === 'number') controller = candidate;
      hook = hook.next;
    }
    fiber = fiber.return;
  }
  if (!props) return null;
  const presenter = props.presenter;
  const current = typeof presenter.getCurrent === 'function' ? presenter.getCurrent() : presenter.getPresented();
  const mode = current.view?.compareMode ?? props.compareMode;
  const slot = mode === 'before' ? current.neutralBefore
    : (current.view?.cropEditing ?? props.activeTab === 'crop') ? current.uncroppedOverview : current.afterViewport;
  return { canvas, props, presenter, current, slot, controller, mode };
}

// Mounted App hook snapshots and child props only; no callbacks or state writes.
export function pageReadonlyAnalysis(canvas, controller) {
  const key = canvas && Object.keys(canvas).find((name) => name.startsWith('__reactFiber$'));
  let summary = null, busy = null, photoPath = null;
  for (let fiber = key ? canvas[key] : null; fiber; fiber = fiber.return) {
    for (let hook = fiber.memoizedState; hook; hook = hook.next) {
      const value = hook.memoizedState;
      if (value && Number.isFinite(value.sourceWidth) && Number.isFinite(value.facesCount) && typeof value.hasMasks === 'boolean') summary = value;
    }
    const children = fiber.memoizedProps?.children;
    for (const child of Array.isArray(children) ? children.flat() : [children]) {
      const props = child?.props;
      if (typeof props?.aiBusy === 'boolean') busy = props.aiBusy;
      if (Array.isArray(props?.photos) && Number.isInteger(props.activeIndex)) photoPath = props.photos[props.activeIndex]?.path ?? null;
    }
  }
  const photoEpoch = photoPath && photoPath === controller?.activePhotoPath ? controller.photoEpoch : null;
  return { path: photoPath, photoEpoch, pending: busy, summary,
    readyEpoch: summary && busy === false ? photoEpoch : null };
}

async function readWorkingViewport(cdp, exact = false, kind = 'edited') {
  const value = await cdp.evaluate(`(() => {
    const ctx = (${pageViewportContext.toString()})();
    if (!ctx) return { ready: false, reason: 'no_presenter' };
    const { presenter, current, slot, controller, props, canvas } = ctx;
    const rect = canvas.getBoundingClientRect();
    return { target: presenter.getTarget(), current: { version: current.version, view: current.view },
      currentGetter: typeof presenter.getCurrent === 'function' ? 'getCurrent' : 'getPresented',
      displayTarget: presenter.getDisplayTarget?.() ?? null,
      mode: current.view?.compareMode ?? props.compareMode, activeTab: props.activeTab,
      source: controller ? { path: controller.activePhotoPath, meta: controller.activeMeta,
        nativeReadyEpoch: controller.nativeReadyEpoch, photoEpoch: controller.photoEpoch } : null,
      analysis: (${pageReadonlyAnalysis.toString()})(canvas, controller),
      requestedCamera: controller?.camera ?? null, geometryRevision: controller?.geometryRevision ?? null,
      recipe: controller ? { params: controller.params, curves: controller.curves, localCurves: controller.localCurves } : null,
      rendering: controller?.rendering ?? null,
      processingText: Array.from(canvas.parentElement?.querySelectorAll('div') ?? [])
        .map((el) => el.childElementCount === 0 ? el.textContent : '').filter((text) => /正在处理|正在更新视图/.test(text)).join(' '),
      canvasBox: { x: rect.x, y: rect.y, width: rect.width, height: rect.height },
      backing: { width: canvas.width, height: canvas.height }, dpr: devicePixelRatio,
      slot: slot ? { role: slot.role, kind: ctx.mode === 'before' ? 'original' : slot.kind, rawKind: slot.kind, quality: slot.quality, width: slot.width, height: slot.height,
        validRect: slot.validRect, fullSize: slot.fullSize, version: slot.version, crop: slot.crop,
        contentDigest: slot.contentDigest, timings: slot.timings,
        uploaded: slot.uploadedToGl, covered: slot.visibleRectCovered, densityMet: slot.targetDensityMet } : null };
  })()`);
  return value.target ? { ...value, ...workingViewportStatus(value, { exact, kind }) } : value;
}

async function waitForScreenMatchedViewport(cdp, timeoutMs = 20000, exact = false, kind = 'edited') {
  const started = performance.now();
  let last;
  while (performance.now() - started < timeoutMs) {
    last = await readWorkingViewport(cdp, exact, kind);
    if (last.ready) return { ...last, waitMs: performance.now() - started };
    await sleep(60);
  }
  throw new Error(`Timed out waiting for ${exact ? 'exact' : 'screen-matched'} ${kind} working viewport: ${JSON.stringify(last)}`);
}

async function waitForCropAspect(cdp, label, expected) {
  const deadline = Date.now() + 10000;
  let last;
  while (Date.now() < deadline) {
    last = await cdp.evaluate(`(() => {
      const frame = document.querySelector('[data-testid="pm-crop-frame"]');
      if (!frame) return null;
      const r = frame.getBoundingClientRect();
      return { width: r.width, height: r.height, ratio: r.width / r.height };
    })()`);
    if (last && last.width > 10 && last.height > 10 && Math.abs(last.width - last.height * expected) <= 2) {
      return { label, expected, ...last };
    }
    await sleep(60);
  }
  throw new Error(`Crop ${label} must have pixel ratio ${expected}, got ${JSON.stringify(last)}`);
}

async function selectCropAspect(cdp, label, expected) {
  const clicked = await cdp.evaluate(`(() => {
    const button = Array.from(document.querySelectorAll('aside button')).find((node) => node.textContent?.trim() === ${JSON.stringify(label)});
    if (!button) return false;
    button.click();
    return true;
  })()`);
  assert.ok(clicked, `Crop aspect button missing: ${label}`);
  return waitForCropAspect(cdp, label, expected);
}

async function waitForTraceAfter(cdp, prevTraceId, timeoutMs = 15000, predicateExpr = 'true') {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const match = await cdp.evaluate(`(() => {
      const errBanner = document.querySelector('.bg-\\\\[\\\\#381A22\\\\]')?.textContent?.trim() || null;
      if (errBanner) return { errBanner };
      const list = window.__pmPerfTraces || [];
      for (let idx = list.length - 1; idx >= 0; idx -= 1) {
        const t = list[idx];
        if (t && t.traceId > ${prevTraceId} && (${predicateExpr})) {
          return { trace: t };
        }
      }
      return null;
    })()`);
    if (match?.errBanner) {
      throw new Error(`UI error banner appeared during render: ${match.errBanner}`);
    }
    if (match?.trace) return match.trace;
    await sleep(60);
  }
  throw new Error(`Timed out after ${timeoutMs}ms waiting for trace > ${prevTraceId}`);
}

async function resetSliderByLabel(cdp, label) {
  const prevTraceId = await cdp.evaluate(`window.__pmPerfLastTrace?.traceId || 0`);
  const clicked = await cdp.evaluate(`(() => {
    const el = Array.from(document.querySelectorAll('input[type="range"][aria-label]'))
      .find((node) => node.getAttribute('aria-label') === ${JSON.stringify(label)} && node.offsetParent !== null);
    const btn = el?.closest('.group')?.querySelector('button[title="重置"]');
    if (!btn) return false;
    btn.click();
    return true;
  })()`);
  if (clicked) {
    await waitForTraceAfter(cdp, prevTraceId, 6000).catch(() => null);
    await sleep(60);
  }
}

async function resetAllParameters(cdp) {
  const before = await cdp.evaluate('window.__pmPerfLastTrace?.traceId || 0');
  await clickSelector(cdp, 'button[title="撤销 / 重做 / 重置操作"]');
  const clicked = await cdp.evaluate(`(() => {
    const button = Array.from(document.querySelectorAll('button')).find((node) => node.textContent?.trim() === '全部重置');
    if (!button || button.disabled) return false;
    button.click();
    return true;
  })()`);
  assert.ok(clicked, 'Expected enabled reset-all action');
  await waitForTraceAfter(cdp, before, 20000,
    `t.viewportExact === true && Array.isArray(t.executionContract?.stageProviders) && t.executionContract.stageProviders.length === 0`);
}

async function expandSections(cdp, titles) {
  for (const title of titles) {
    await cdp.evaluate(`(() => {
      const spans = Array.from(document.querySelectorAll('section span'));
      const headerSpan = spans.find((s) => s.textContent?.trim() === ${JSON.stringify(title)});
      const header = headerSpan?.closest('div.cursor-pointer');
      const section = header?.closest('section');
      if (section && !section.querySelector('input[type="range"]')) header.click();
    })()`);
    await sleep(120);
  }
}

async function sweepSlidersInActiveTab(
  cdp,
  tabName,
  { expandSectionTitles = [], verifyDiffLabels = [], keepActiveLabels = [], interactiveDragLabels = [] } = {},
) {
  await expandSections(cdp, expandSectionTitles);

  const sliders = await cdp.evaluate(`(() => {
    return Array.from(document.querySelectorAll('input[type="range"][aria-label]'))
      .filter((el) => !el.disabled && el.offsetParent !== null)
      .map((el) => ({
        label: el.getAttribute('aria-label') || '',
        min: Number(el.min),
        max: Number(el.max),
        value: Number(el.value),
      }));
  })()`);

  const isDiffSlider = (label) =>
    verifyDiffLabels.some((pat) => (typeof pat === 'string' ? label === pat : pat.test(label)));
  const orderedSliders = [
    ...sliders.filter((s) => isDiffSlider(s.label)),
    ...sliders.filter((s) => !isDiffSlider(s.label)),
  ];

  const traceIdStart = await cdp.evaluate(`window.__pmPerfLastTrace?.traceId || 0`);
  const collectedTraces = new Map();
  const diffResults = [];
  let resetKeptDone = false;

  for (const s of orderedSliders) {
    const needsDiffCheck = isDiffSlider(s.label);
    if (!needsDiffCheck && !resetKeptDone) {
      resetKeptDone = true;
      for (const kept of keepActiveLabels) {
        await resetSliderByLabel(cdp, kept);
      }
    }
    let beforeSample = null;
    if (needsDiffCheck) {
      await sleep(80);
      const box = await getActiveImageSampleBox(cdp);
      beforeSample = await cdp.captureRgbaRegion(box, 512);
    }

    const pos = await cdp.evaluate(`(() => {
      const el = Array.from(document.querySelectorAll('input[type="range"][aria-label]'))
        .find((node) => node.getAttribute('aria-label') === ${JSON.stringify(s.label)} && node.offsetParent !== null);
      if (!el) return null;
      el.scrollIntoView({ block: 'center' });
      const r = el.getBoundingClientRect();
      return { left: r.left, top: r.top, width: r.width, height: r.height };
    })()`);
    if (!pos || pos.width < 10) continue;

    const isInteractiveDrag = interactiveDragLabels.some((pat) =>
      typeof pat === 'string' ? s.label === pat : pat.test(s.label),
    );
    const traceIdBeforeDrag = await cdp.evaluate(`window.__pmPerfLastTrace?.traceId || 0`);
    const span = Math.max(1e-6, s.max - s.min);
    const curRatio = Math.min(1, Math.max(0, (s.value - s.min) / span));
    const targetRatio = (needsDiffCheck || isInteractiveDrag) && s.max === 100 && s.min === 0 ? 0.98 : curRatio > 0.65 ? 0.25 : 0.78;
    const x1 = pos.left + 4 + curRatio * (pos.width - 8);
    const x2 = pos.left + 4 + targetRatio * (pos.width - 8);
    const y = pos.top + pos.height / 2;
    await cdp.drag(x1, y, x2, y, {
      steps: isInteractiveDrag ? 10 : 5,
      stepDelayMs: isInteractiveDrag ? 36 : 12,
    });

    if (needsDiffCheck) {
      const settleTrace = await waitForTraceAfter(
        cdp,
        traceIdBeforeDrag,
        20000,
        `t.viewportExact === true`,
      );
      await sleep(60);
      const box = await getActiveImageSampleBox(cdp);
      const afterSample = await cdp.captureRgbaRegion(box, 512);
      const stats = diffDecodedRgbaStats(beforeSample, afterSample);
      diffResults.push({
        label: s.label,
        diff: stats.meanDiff,
        maxDiff: stats.maxDiff,
        changedGt2: stats.changedGt2,
        totalPixels: stats.totalPixels,
        renderMode: settleTrace.renderMode || null,
        clickToUiMs: settleTrace.clickToUiMs ?? null,
      });
      if (!keepActiveLabels.includes(s.label)) {
        await resetSliderByLabel(cdp, s.label);
      }
    } else {
      await sleep(30);
    }

    const errBanner = await cdp.evaluate(
      `document.querySelector('.bg-\\\\[\\\\#381A22\\\\]')?.textContent?.trim() || null`,
    );
    assert.equal(errBanner, null, `Unexpected UI error banner after slider ${s.label}: ${errBanner}`);

    const batch = await cdp.evaluate(
      `(window.__pmPerfTraces || []).filter((t) => t.traceId > ${traceIdStart} && typeof t.clickToUiMs === 'number').map((t) => ({ ...t }))`,
    );
    for (const t of batch) collectedTraces.set(t.traceId, t);
  }

  await sleep(250);
  const finalBatch = await cdp.evaluate(
    `(window.__pmPerfTraces || []).filter((t) => t.traceId > ${traceIdStart} && typeof t.clickToUiMs === 'number').map((t) => ({ ...t }))`,
  );
  for (const t of finalBatch) collectedTraces.set(t.traceId, t);
  return { tabName, sliderCount: sliders.length, traces: Array.from(collectedTraces.values()), diffResults };
}

async function measureWarmSliders(cdp, labels, checkpointPath = null, { dragFirst = false, verifyPixels = false } = {}) {
  const traces = [];
  for (const label of labels) {
    await resetSliderByLabel(cdp, label);
    const beforePixels = verifyPixels ? await cdp.captureRgbaRegion(await getActiveImageSampleBox(cdp), 512) : null;
    for (const [index, ratio] of [0.23, 0.71, 0.43].entries()) {
      const pos = await cdp.evaluate(`(() => {
        const el = Array.from(document.querySelectorAll('input[type="range"][aria-label]'))
          .find((node) => node.getAttribute('aria-label') === ${JSON.stringify(label)} && node.offsetParent !== null);
        if (!el || el.disabled) return null;
        el.scrollIntoView({ block: 'center' });
        const r = el.getBoundingClientRect();
        const start = Math.max(0, Math.min(1, (Number(el.value) - Number(el.min)) / (Number(el.max) - Number(el.min))));
        return { x: r.left + 4 + (r.width - 8) * ${ratio}, startX: r.left + 4 + (r.width - 8) * start, y: r.top + r.height / 2 };
      })()`);
      assert.ok(pos, `Expected enabled warm-cache control: ${label}`);
      const before = await cdp.evaluate('({ traceId: window.__pmPerfLastTrace?.traceId || 0, inputStartedAt: performance.now() })');
      if (dragFirst && index === 0) {
        await cdp.drag(pos.startX, pos.y, pos.x, pos.y, { steps: 10, stepDelayMs: 36 });
      } else {
        await cdp.click(pos.x, pos.y);
      }
      const trace = await waitForTraceAfter(cdp, before.traceId, 20000,
        `t.label === ${JSON.stringify(label)} && t.trigger === 'pointer_up' && t.viewportExact === true && t.tClickMs >= ${before.inputStartedAt}`);
      const requestedValue = await cdp.evaluate(`Array.from(document.querySelectorAll('input[type="range"][aria-label]')).find((el) => el.getAttribute('aria-label') === ${JSON.stringify(label)})?.value`);
      assert.ok(Number(requestedValue) > 0, `Warm-cache measurement must keep ${label} active`);
      const stages = trace.executionContract?.stageProviders ?? trace.timings?.executionContract?.stageProviders ?? [];
      let pixelChange;
      if (beforePixels && index === 1) {
        pixelChange = diffDecodedRgbaStats(beforePixels, await cdp.captureRgbaRegion(await getActiveImageSampleBox(cdp), 512));
        assert.ok(pixelChange.meanDiff > 0.25 || (pixelChange.maxDiff >= 5 && pixelChange.changedGt2 >= 20), `Expected visible model effect: ${label}`);
      }
      traces.push({ ...trace, requestedValue: Number(requestedValue), measurement: index === 0 ? 'activation_after_reset' : 'nonzero_repeat',
        scenario: 'single_control_after_reset', activeStageIds: [...new Set(stages.filter((stage) => stage.cacheOutcome !== 'identity').map((stage) => stage.stageId))], pixelChange });
      if (checkpointPath) fs.writeFileSync(checkpointPath, JSON.stringify(traces, null, 2));
    }
    await resetSliderByLabel(cdp, label);
  }
  return traces;
}

async function clickMixedElement(cdp, expression) {
  const box = await cdp.evaluate(`(() => {
    const el = ${expression};
    if (!el || el.disabled) return null;
    el.scrollIntoView({ block: 'center', inline: 'nearest' });
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0 ? { x: r.x + r.width / 2, y: r.y + r.height / 2 } : null;
  })()`);
  assert.ok(box, `Expected enabled mixed-profile control: ${expression}`);
  await cdp.click(box.x, box.y);
}

async function openMixedSliderPanels(cdp) {
  const titles = await cdp.evaluate(`Array.from(document.querySelectorAll('aside section'))
    .filter((section) => section.children.length === 1).map((section) => section.querySelector('span')?.textContent?.trim()).filter(Boolean)`);
  for (const title of titles) await clickMixedElement(cdp,
    `Array.from(document.querySelectorAll('aside section > div.cursor-pointer')).find((node) => node.textContent?.includes(${JSON.stringify(title)}))`);
  for (let pass = 0; pass < 8; pass += 1) {
    const count = await cdp.evaluate(`document.querySelectorAll('aside button[title="展开子项"]').length`);
    if (!count) return;
    for (let i = 0; i < count; i += 1) await clickMixedElement(cdp, `document.querySelector('aside button[title="展开子项"]')`);
  }
  throw new Error('Mixed-profile subpanels did not finish expanding');
}

async function readMixedSliders(cdp) {
  return cdp.evaluate(`Array.from(document.querySelectorAll('aside input[type="range"][aria-label]'))
    .filter((el) => el.offsetParent !== null).map((el, index) => {
      const label = el.getAttribute('aria-label');
      const key = Object.keys(el).find((name) => name.startsWith('__reactFiber$'));
      let fiber = key ? el[key] : null;
      let field = null;
      while (fiber) {
        if (fiber.memoizedProps?.label === label && fiber.memoizedProps?.field) { field = fiber.memoizedProps.field; break; }
        fiber = fiber.return;
      }
      const id = field || label + '-' + index;
      el.setAttribute('data-pm-e2e-mixed-id', id);
      return { id, field, label, min: Number(el.min), max: Number(el.max), step: Number(el.step) || 1,
        value: Number(el.value), disabled: el.disabled };
    })`);
}

async function dragMixedSlider(cdp, slider, value) {
  const selector = `input[data-pm-e2e-mixed-id=${JSON.stringify(slider.id)}]`;
  const position = await cdp.evaluate(`(() => {
    const el = document.querySelector(${JSON.stringify(selector)});
    if (!el || el.disabled) return null;
    el.scrollIntoView({ block: 'center' });
    const r = el.getBoundingClientRect();
    const ratio = (Number(el.value) - Number(el.min)) / (Number(el.max) - Number(el.min));
    return { x: r.x + 4 + ratio * (r.width - 8), y: r.y + r.height / 2,
      target: r.x + 4 + (${value} - Number(el.min)) / (Number(el.max) - Number(el.min)) * (r.width - 8) };
  })()`);
  assert.ok(position, `Mixed-profile slider is unavailable: ${slider.label}`);
  if (slider.value !== value) await cdp.drag(position.x, position.y, position.target, position.y, { steps: 6, stepDelayMs: 20 });
  // Keyboard correction uses the focused native range when thumb rounding misses a step.
  let actual = await cdp.evaluate(`Number(document.querySelector(${JSON.stringify(selector)})?.value)`);
  for (let i = 0; actual !== value && i < 6; i += 1) {
    await cdp.evaluate(`document.querySelector(${JSON.stringify(selector)}).focus()`);
    const key = actual < value ? 'ArrowRight' : 'ArrowLeft';
    const code = actual < value ? 39 : 37;
    await cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', key, code: key, windowsVirtualKeyCode: code });
    await cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', key, code: key, windowsVirtualKeyCode: code });
    await sleep(30);
    actual = await cdp.evaluate(`Number(document.querySelector(${JSON.stringify(selector)})?.value)`);
  }
  assert.equal(actual, value, `Mixed-profile slider must reach exact half strength: ${slider.label}`);
  return actual;
}

async function mixedBodyGuard(cdp) {
  const report = await cdp.evaluate(`(async () => {
    const ctx = (${pageViewportContext.toString()})();
    const base = ctx?.controller?.params;
    if (!base || typeof window.pixelmaster?.computeWarpGrid !== 'function') return null;
    const live = { ...base };
    for (const field of ${JSON.stringify(MIXED_BODY_FIELDS)}) if (field in live) live[field] = 50;
    const output = await window.pixelmaster.computeWarpGrid({ baseParamsJson: JSON.stringify(base),
      liveParamsJson: JSON.stringify(live), gridW: 16, gridH: 16 });
    return output?.bodySupport ?? null;
  })()`);
  assert.ok(report?.features?.length, 'Mixed profile needs native body applicability evidence before enabling body deformation');
  return report;
}

async function prepareMixedRecipe(cdp, result, checkpoint, timeoutMs) {
  await clickSelector(cdp, 'button[title="人像美化"]');
  const deadline = Date.now() + timeoutMs;
  let ai;
  while (Date.now() < deadline) {
    ai = await cdp.evaluate(`(() => {
      const input = document.querySelector('aside input[type="range"]');
      const key = input && Object.keys(input).find((name) => name.startsWith('__reactFiber$'));
      let fiber = key ? input[key] : null;
      while (fiber) {
        const p = fiber.memoizedProps;
        if (p?.aiSummary && typeof p.aiBusy === 'boolean') return { summary: p.aiSummary, busy: p.aiBusy };
        fiber = fiber.return;
      }
      return null;
    })()`);
    if (ai?.summary?.facesCount > 0 && !ai.busy) break;
    await sleep(100);
  }
  assert.ok(ai?.summary?.facesCount > 0 && !ai.busy, 'Mixed profile requires an analyzed face, not an unverified non-black proxy');
  result.analysis = ai;
  result.bodyGuard = await mixedBodyGuard(cdp);
  const done = new Set();
  for (const [tab, title] of [['adjust', '图像调整'], ['portrait', '人像美化'], ['clothes', '衣服调整']]) {
    await clickSelector(cdp, `button[title="${title}"]`);
    await openMixedSliderPanels(cdp);
    const faceTabs = tab === 'portrait' ? ['脸型', '眼睛', '鼻子', '嘴巴', '眉毛'] : [null];
    for (const faceTab of faceTabs) {
      if (faceTab) {
        await clickMixedElement(cdp, `Array.from(document.querySelectorAll('aside button')).find((el) => el.textContent?.trim() === ${JSON.stringify(faceTab)})`);
        await openMixedSliderPanels(cdp);
      }
      const sliders = await readMixedSliders(cdp);
      assert.ok(sliders.length, `Mixed profile found no sliders in ${tab}`);
      for (const slider of sliders) {
        const id = `${tab}/${slider.id}`;
        if (done.has(id)) continue;
        done.add(id);
        const body = MIXED_BODY_FIELDS.includes(slider.field);
        const support = body ? result.bodyGuard.features.find((feature) => feature.featureKey === slider.field) : null;
        const value = halfStrength(slider);
        const skipReason = slider.disabled ? 'disabled'
          : body && support?.status !== 'applied' ? support?.reason || 'no_native_applicability'
          : tab === 'portrait' && !result.analysis.summary.facesCount ? 'no_face' : null;
        const entry = { tab, ...slider, targetValue: value, support, skipReason };
        result.sliders.push(entry);
        if (!skipReason) entry.actualValue = await dragMixedSlider(cdp, slider, value);
        checkpoint();
      }
    }
    await waitForScreenMatchedViewport(cdp, timeoutMs, true);
  }
  await clickSelector(cdp, 'button[title="人像美化"]');
  await clickSelector(cdp, 'button[title="适应窗口"]');
  const ready = await waitForScreenMatchedViewport(cdp, timeoutMs, true);
  for (const field of MIXED_REQUIRED_FIELDS) {
    assert.equal(ready.recipe.params[field], 50, `Required mixed effect must remain enabled at half strength: ${field}`);
    assert.ok(result.sliders.some((slider) => slider.field === field && slider.actualValue === 50), `Required effect must be set through its GUI slider: ${field}`);
  }
  const enabledBody = result.sliders.filter((slider) => MIXED_BODY_FIELDS.includes(slider.field) && !slider.skipReason);
  const faceWarp = result.sliders.some((slider) => slider.field === 'faceSlim' && slider.actualValue > 0);
  assert.ok(enabledBody.length > 0 || faceWarp, 'Mixed profile requires at least one applicable deformation');
  result.recipe = ready.recipe;
  result.recipeHash = createHash('sha256').update(JSON.stringify(result.recipe)).digest('hex');
  checkpoint();
}

async function setMixedZoom(cdp, requested) {
  if (requested === 'Fit') {
    await clickSelector(cdp, 'button[title="适应窗口"]');
    return 'cdp_fit_button';
  }
  await clickMixedElement(cdp, `document.querySelector('button[title="适应窗口"]').nextElementSibling`);
  await clickMixedElement(cdp, `Array.from(document.querySelectorAll('button')).find((el) => el.textContent?.trim() === '100%' && el.classList.contains('w-full'))`);
  if (requested === 100) return 'cdp_zoom_menu';
  if (requested === 1600) {
    const box = await getElementBox(cdp, '[data-testid="pm-viewport-canvas"]');
    for (let i = 0; i < 22; i += 1) {
      await cdp.send('Input.dispatchMouseEvent', { type: 'mouseWheel', x: box.x + box.width / 2,
        y: box.y + box.height / 2, deltaX: 0, deltaY: -120 });
      await sleep(25);
    }
    return 'cdp_wheel_to_1600';
  }
  // shortcut: the menu lacks arbitrary percentages; replace with DOM input if the UI gains one.
  const applied = await cdp.evaluate(`(() => {
    const button = document.querySelector('button[title="适应窗口"]').nextElementSibling;
    const key = Object.keys(button).find((name) => name.startsWith('__reactFiber$'));
    let fiber = key ? button[key] : null;
    while (fiber) {
      const props = fiber.memoizedProps;
      if (props && typeof props.onZoomFit === 'function' && typeof props.onZoomChange === 'function') {
        props.onZoomChange(${requested / 100});
        return true;
      }
      fiber = fiber.return;
    }
    return false;
  })()`);
  assert.ok(applied, `Exact ${requested}% requires the existing BottomZoomPill onZoomChange handler`);
  return 'zoom_control_callback_no_arbitrary_dom_input';
}

async function captureMixedFrame(cdp, sessionDir, name, kind, timeoutMs) {
  const state = await waitForScreenMatchedViewport(cdp, timeoutMs, true, kind);
  assert.ok(state.source?.meta && state.source.nativeReadyEpoch === state.source.photoEpoch, 'Source-ready requires current native source metadata');
  assert.ok(state.current.view, 'Mixed profile needs the actual committed camera');
  assert.equal(state.mode, kind === 'original' ? 'before' : 'none', `Actual comparison mode for ${name}`);
  const active = await getActiveImageSampleBox(cdp);
  // Exclude toolbars and the processing/status badges from image-only hashes.
  const box = { x: Math.ceil(active.x + 48), y: Math.ceil(active.y + 48),
    width: Math.floor(active.width - 96), height: Math.floor(active.height - 96) };
  assert.ok(box.width > 32 && box.height > 32, 'Mixed profile needs a visible image region');
  const png = await cdp.captureScreenshot({ clip: box, maxDim: 0 });
  const pixels = decodePng(png);
  const sample = summarizeRgbaRegion(pixels, 12);
  const evidence = await cdp.evaluate(`(async () => {
    const ctx = (${pageViewportContext.toString()})();
    if (!ctx?.slot || ctx.slot.contentDigest !== ${JSON.stringify(state.slot.contentDigest)}) return null;
    const bytes = ctx.slot.rgba;
    const digest = await crypto.subtle.digest('SHA-256', bytes);
    const slotPixelHash = Array.from(new Uint8Array(digest), (v) => v.toString(16).padStart(2, '0')).join('');
    return { slotPixelHash, points: (${sampleCommittedPixels.toString()})(ctx.slot, ctx.current.view,
      ${JSON.stringify(state.canvasBox)}, ${JSON.stringify(box)}, ${pixels.width}, ${pixels.height}) };
  })()`);
  assert.ok(evidence, `Committed frame changed during capture: ${name}`);
  const after = await readWorkingViewport(cdp, true, kind);
  assert.deepEqual(after.current, state.current, `Camera/version changed during capture: ${name}`);
  assert.equal(after.slot?.contentDigest, state.slot.contentDigest, `Pixels changed during capture: ${name}`);
  const screen = await cdp.captureScreenshot({ maxDim: 0 });
  const frame = { name, kind, state, canvasBox: state.canvasBox, box, pixels,
    pixelHash: pixelHash(pixels), slotPixelHash: evidence.slotPixelHash, sample,
    screenshot: `${name}.png`, imageScreenshot: `${name}-image.png`, projectionPoints: evidence.points };
  fs.writeFileSync(path.join(sessionDir, frame.screenshot), screen);
  fs.writeFileSync(path.join(sessionDir, frame.imageScreenshot), png);
  fs.writeFileSync(path.join(sessionDir, `${name}.json`), JSON.stringify({ ...frame, pixels: undefined }, null, 2));
  assert.equal(sample.isNonBlack, true, `${name}: current source must be visible`);
  assert.equal(sample.isFlatGray84, false, `${name}: gray placeholder is not a completed frame`);
  frame.projection = assertScreenshotMatchesSlot(pixels, evidence.points);
  return frame;
}

async function runMixedPreviewProfile(cdp, opts, sessionDir) {
  const result = { mode: 'mixed_preview_profile', ok: false, sliders: [], frames: [], comparisons: [], zooms: MIXED_ZOOMS,
    thresholds: { exactRepeat: 'sha256_equal', screenshotProjection: { meanDiff: 2, maxDiff: 8 }, sameCanvasRegionMeanDiff: 5 } };
  const checkpoint = () => fs.writeFileSync(path.join(sessionDir, 'mixed-preview-measurements.json'), JSON.stringify(result, null, 2));
  const record = (frame) => { result.frames.push({ ...frame, pixels: undefined }); checkpoint(); };
  checkpoint();
  await prepareMixedRecipe(cdp, result, checkpoint, opts.timeoutMs);
  const baseline = new Map();
  let fit = null;
  for (let round = 1; round <= 2; round += 1) {
    for (const [index, zoom] of MIXED_ZOOMS.entries()) {
      const method = await setMixedZoom(cdp, zoom);
      const name = `round-${round}-${index + 1}-${String(zoom).toLowerCase()}`;
      const edited = await captureMixedFrame(cdp, sessionDir, `${name}-edited`, 'edited', opts.timeoutMs);
      edited.requestedZoom = zoom;
      edited.inputMethod = method;
      record(edited);
      assert.ok(Math.abs(edited.state.current.view.zoom - (zoom === 'Fit' ? 1 : zoom / 100)) < 1e-6, `Actual zoom must match requested ${zoom}`);
      assert.deepEqual(edited.state.recipe, result.recipe, 'Zoom must preserve the complete mixed recipe');
      if (!fit) fit = edited;
      result.comparisons.push({ name, check: 'same_canvas_region_as_fit', regions: assertSameCanvasRegion(fit, edited) });
      if (baseline.has(zoom)) {
        const before = baseline.get(zoom);
        assertSameCamera(before, edited);
        result.comparisons.push({ name, check: 'same_recipe_camera_repeat', regions: assertSamePixels(before.pixels, edited.pixels) });
        assert.equal(edited.slotPixelHash, before.slotPixelHash, 'Repeated camera must return identical native slot RGBA');
      } else baseline.set(zoom, edited);
      const compare = await getElementBox(cdp, '[data-testid="pm-hold-original"]');
      assert.ok(compare, 'Mixed profile needs original hold/release');
      const x = compare.x + compare.width / 2, y = compare.y + compare.height / 2;
      await cdp.mouseMove(x, y);
      await cdp.mouseDown(x, y);
      let original;
      try {
        original = await captureMixedFrame(cdp, sessionDir, `${name}-original`, 'original', opts.timeoutMs);
        record(original);
        assertSameCamera(edited, original);
        assert.deepEqual(original.state.recipe, result.recipe, 'Original hold must preserve the mixed recipe');
        assert.notEqual(original.pixelHash, edited.pixelHash, 'Original hold must visibly change this mixed recipe');
      } finally {
        await cdp.mouseUp(x, y);
      }
      const released = await captureMixedFrame(cdp, sessionDir, `${name}-released`, 'edited', opts.timeoutMs);
      record(released);
      assertSameCamera(edited, released);
      assert.deepEqual(released.state.recipe, result.recipe, 'Release must preserve the complete mixed recipe');
      result.comparisons.push({ name, check: 'hold_release_same_edited', regions: assertSamePixels(edited.pixels, released.pixels) });
      assert.equal(released.slotPixelHash, edited.slotPixelHash, 'Release must recover identical edited native RGBA');
      checkpoint();
    }
  }
  return { result, checkpoint };
}

function copyMixedFixtures(sourceDir, sessionDir) {
  const source = fs.realpathSync(sourceDir);
  const destination = path.join(sessionDir, 'source-copy');
  assert.ok(!fs.realpathSync(sessionDir).startsWith(`${source}${path.sep}`), 'Mixed output must not be nested inside source directory');
  const originals = [];
  let photos = 0;
  const extensions = new Set(['.arw', '.nef', '.cr2', '.cr3', '.dng', '.raf', '.orf', '.rw2', '.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp', '.xmp']);
  const copy = (directory, relative = '') => {
    for (const entry of fs.readdirSync(directory, { withFileTypes: true })) {
      if (entry.name.startsWith('.')) continue;
      const from = path.join(directory, entry.name);
      const rel = path.join(relative, entry.name);
      if (entry.isDirectory()) { copy(from, rel); continue; }
      if (!entry.isFile() || !extensions.has(path.extname(entry.name).toLowerCase())) continue;
      const to = path.join(destination, rel);
      fs.mkdirSync(path.dirname(to), { recursive: true });
      fs.copyFileSync(from, to, fs.constants.COPYFILE_FICLONE);
      if (path.extname(entry.name).toLowerCase() === '.xmp') originals.push({ path: from,
        sha256: createHash('sha256').update(fs.readFileSync(from)).digest('hex') });
      else photos += 1;
    }
  };
  copy(source);
  assert.ok(photos > 0, 'Mixed profile needs copied photo fixtures');
  fs.writeFileSync(path.join(sessionDir, 'fixture-copy.json'), JSON.stringify({ source, destination, photos, originals }, null, 2));
  return { destination, verify: () => {
    for (const original of originals) assert.equal(createHash('sha256').update(fs.readFileSync(original.path)).digest('hex'), original.sha256,
      `User XMP changed during mixed profile: ${original.path}`);
    fs.writeFileSync(path.join(sessionDir, 'original-xmp-preserved.json'), JSON.stringify({ ok: true, originals }, null, 2));
  } };
}

async function closeElectron(cdp, child) {
  cdp?.close();
  if (child.exitCode !== null || child.signalCode !== null) return;
  child.kill('SIGTERM');
  await new Promise((resolve) => {
    const timer = setTimeout(() => {
      try { child.kill('SIGKILL'); } catch { /* already exited */ }
      resolve();
    }, 5000);
    child.once('exit', () => { clearTimeout(timer); resolve(); });
  });
}

async function runLiveE2E(opts) {
  assert.ok(!opts.twoPhotoProfile || opts.outputDir, '--two-photo-profile requires --output-dir for model evidence');
  assert.ok(fs.existsSync(opts.electronBin), `Electron binary not found: ${opts.electronBin}`);
  assert.ok(fs.existsSync(path.join(electronRoot, 'dist-electron/main.js')), 'Built dist-electron/main.js missing; run npm run build');
  assert.ok(fs.existsSync(path.join(electronRoot, 'dist/index.html')), 'Built dist/index.html missing; run npm run build');

  const debugPort = await findFreePort();
  if (opts.outputDir) fs.mkdirSync(opts.outputDir, { recursive: true });
  const sessionDir = fs.mkdtempSync(opts.outputDir
    ? path.join(opts.outputDir, 'session-')
    : path.join(os.tmpdir(), 'pm-cdp-e2e-'));
  const userDataDir = opts.outputDir ? path.join(sessionDir, 'user-data') : sessionDir;
  fs.mkdirSync(userDataDir, { recursive: true });
  const mixedFixtures = opts.mixedPreviewProfile || opts.acceptanceProfile ? copyMixedFixtures(opts.openDir, sessionDir) : null;
  const acceptanceArtifactIdentity = opts.acceptanceProfile ? artifactIdentity() : null;
  const electronArgs = [
    path.join(electronRoot, 'dist-electron/main.js'),
    `--remote-debugging-port=${debugPort}`,
    `--user-data-dir=${userDataDir}`,
    '--no-sandbox',
  ];
  if (process.env.PM_E2E_SOFTWARE_GL === '1') {
    electronArgs.push('--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader');
  }
  if (opts.openDir) electronArgs.push(`--open-dir=${mixedFixtures?.destination ?? opts.openDir}`);

  const env = {
    ...process.env,
    // Virtual-display focus events must not reset the desktop's input method.
    GTK_IM_MODULE: 'gtk-im-context-simple',
    XMODIFIERS: '@im=none',
    PM_GPU_INDEX: '1',
    PM_CUDA_DEVICE_ID: '1',
    PM_AI_CACHE_DIR: opts.acceptanceProfile ? path.join(userDataDir, 'sdk-cache') : process.env.PM_AI_CACHE_DIR || path.join(userDataDir, 'sdk-cache'),
  };
  delete env.ELECTRON_RUN_AS_NODE;

  const launchStartedAt = performance.now();
  const child = spawn(opts.electronBin, electronArgs, {
    cwd: electronRoot,
    env,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  if (opts.outputDir) {
    fs.writeFileSync(path.join(sessionDir, 'session-info.json'), JSON.stringify({
      debugPort, pid: child.pid, runnerSourceSHA, userDataDir, openDir: mixedFixtures ?? opts.openDir,
    }, null, 2));
    child.stdout.pipe(fs.createWriteStream(path.join(sessionDir, 'native-stdout.log')));
    child.stderr.pipe(fs.createWriteStream(path.join(sessionDir, 'native-stderr.log')));
  }

  let cdp = null;
  const stdoutLines = [];
  const stderrLines = [];
  child.stdout?.on('data', (d) => stdoutLines.push(d.toString()));
  child.stderr?.on('data', (d) => stderrLines.push(d.toString()));

  try {
    const targets = await waitForCdpTargets(debugPort, 25000);
    cdp = await CdpClient.connect(targets[0].webSocketDebuggerUrl, 20000);
    cdp.on('Inspector.targetCrashed', () => {
      console.error('[E2E CDP TARGET CRASHED]');
    });
    cdp.on('Runtime.exceptionThrown', (p) => {
      console.error('[E2E RENDERER EXCEPTION]', JSON.stringify(p));
    });

    // 1. Wait for workspace (if --open-dir was passed, wait for canvas transition out of ProjectHome)
    await waitForSelector(cdp, 'body', 15000);
    if (opts.openDir) {
      const enterDeadline = Date.now() + 20000;
      while (Date.now() < enterDeadline) {
        const ready = await cdp.evaluate(
          `Boolean(document.querySelector('canvas') || !document.querySelector('h1')?.textContent?.includes('PixelMaster Studio'))`,
        );
        if (ready) break;
        await sleep(100);
      }
    } else {
      const inHome = await cdp.evaluate(`Boolean(document.querySelector('h1')?.textContent?.includes('PixelMaster Studio'))`);
      if (inHome) {
        const opened = await cdp.evaluate(`(() => {
          const cardBtn = Array.from(document.querySelectorAll('main section button')).find((b) => b.querySelector('img') || b.textContent?.includes('张'));
          if (!cardBtn) return false;
          cardBtn.click();
          return true;
        })()`);
        assert.ok(opened, 'No project card found on ProjectHome and no --open-dir passed');
      }
    }

    // 2. Open first photo, wait for ready, verify <canvas> non-black pixels & native source ready
    await waitForSelector(cdp, 'canvas', 30000);
    const firstReady = await waitForNonBlackCanvas(cdp, 30000);
    assert.equal(firstReady.sample.isNonBlack, true, 'First photo <canvas> must have non-black pixels');
    const firstNonBlackFromLaunchMs = performance.now() - launchStartedAt;
    const firstWorkingViewport = await waitForScreenMatchedViewport(cdp, 30000);
    const firstScreenMatchedFromLaunchMs = performance.now() - launchStartedAt;
    const firstExactViewport = await waitForScreenMatchedViewport(cdp, 30000, true);
    if (opts.outputDir) fs.writeFileSync(path.join(sessionDir, 'open-quality.json'), JSON.stringify({
      firstNonBlackFromLaunchMs, firstScreenMatchedFromLaunchMs,
      firstExactFromLaunchMs: performance.now() - launchStartedAt,
      firstWorkingViewport, firstExactViewport,
    }, null, 2));
    const sourceDeadline = Date.now() + 10000;
    while (Date.now() < sourceDeadline) {
      const stageTxt = await cdp.evaluate(`document.querySelector('header')?.textContent || ''`);
      if (!stageTxt.includes('代理预览')) break;
      await sleep(80);
    }
    await sleep(150);

    if (opts.acceptanceProfile) {
      const { result, checkpoint } = await runAcceptanceProfile(cdp, { ...opts, runnerSourceSHA, acceptanceArtifactIdentity }, sessionDir, {
        pageViewportContext, encodePng: buildSyntheticPng,
        imageBox: () => getActiveImageSampleBox(cdp),
        waitExact: () => waitForScreenMatchedViewport(cdp, opts.timeoutMs, true),
        readExact: () => readWorkingViewport(cdp, true),
        waitTrace: async (before) => {
          const state = await readWorkingViewport(cdp, true);
          const version = state.current.version;
          return waitForTraceAfter(cdp, before, opts.timeoutMs,
            `t.viewportExact === true && t.photoEpoch === ${version.photoEpoch} && t.recipeRevision === ${version.intentSeq} && t.geometryRevision === ${version.geometryRevision}`);
        },
      });
      await closeElectron(cdp, child); cdp = null;
      const logsDir = path.join(userDataDir, 'logs');
      const logs = fs.existsSync(logsDir) ? fs.readdirSync(logsDir).filter((file) => file.endsWith('.log')) : [];
      result.logCheck = assertSessionLogClean(logs.map((file) => fs.readFileSync(path.join(logsDir, file), 'utf8')).join('\n') + stderrLines.join(''));
      checkpoint();
      assert.ok(logs.length && result.logCheck.ok, 'Acceptance must retain native GPU/log gates; see saved session logs');
      mixedFixtures.verify();
      console.log(JSON.stringify({ mode: result.mode, phase: result.phase, ok: result.ok, state: result.state, collectionState: result.collectionState, runnerSourceSHA, sessionDir, cases: result.cases.length }, null, 2));
      assert.ok(result.phase !== 'evidence' || result.collectionState === 'needs_review', 'Evidence collection retained failures/blocked inputs; review every saved result. No acceptance state was passed.');
      return { result, sessionDir };
    }

    if (opts.mixedPreviewProfile) {
      const { result, checkpoint } = await runMixedPreviewProfile(cdp, opts, sessionDir);
      result.traces = await cdp.evaluate('window.__pmPerfTraces || []');
      result.metrics = summarizeSliderTraces(result.traces);
      checkpoint();
      await closeElectron(cdp, child);
      cdp = null;
      const logsDir = path.join(userDataDir, 'logs');
      const logs = fs.existsSync(logsDir) ? fs.readdirSync(logsDir).filter((file) => file.endsWith('.log')) : [];
      assert.ok(logs.length, `Expected mixed-profile session logs in ${logsDir}`);
      result.logCheck = assertSessionLogClean(logs.map((file) => fs.readFileSync(path.join(logsDir, file), 'utf8')).join('\n') + stderrLines.join(''));
      checkpoint();
      assert.equal(result.logCheck.ok, true, `Mixed profile must retain all existing GPU/log acceptance gates: ${JSON.stringify(result.logCheck)}`);
      mixedFixtures.verify();
      result.ok = true;
      checkpoint();
      console.log(JSON.stringify({ mode: result.mode, ok: true, sessionDir, sliders: result.sliders.length,
        frames: result.frames.length, comparisons: result.comparisons.length }, null, 2));
      return;
    }

    if (opts.twoPhotoProfile) {
      const photos = await cdp.evaluate(`Array.from(document.querySelectorAll('footer button[title*="多选"]')).map((button) => button.title)`);
      assert.ok(photos.length >= 2, 'Two-photo profile requires two independent source files');
      const result = { mode: 'two_photo_profile', ok: false, photos: [] };
      for (const [index, title] of photos.slice(0, 2).entries()) {
        const selected = await cdp.evaluate(`(() => {
          const button = Array.from(document.querySelectorAll('footer button[title*="多选"]')).find((node) => node.title === ${JSON.stringify(title)});
          if (!button) return false;
          button.click();
          return true;
        })()`);
        assert.ok(selected, `Expected source button: ${title}`);
        await waitForNativePhoto(cdp, title, 30000);
        await waitForNonBlackCanvas(cdp, 30000);
        await clickSelector(cdp, 'button[title="人像美化"]');
        const analysisDeadline = Date.now() + 30000;
        let analysisReady = false;
        while (Date.now() < analysisDeadline) {
          analysisReady = await cdp.evaluate(`(() => {
            const analyzed = Array.from(document.querySelectorAll('aside button')).some((button) => button.textContent?.trim() === '重新分析' && !button.disabled);
            if (!analyzed) return false;
            const canvas = document.querySelector('canvas');
            const key = canvas && Object.keys(canvas).find((name) => name.startsWith('__reactFiber$'));
            let fiber = key ? canvas[key] : null;
            while (fiber && !fiber.memoizedProps?.presenter) fiber = fiber.return;
            const presenter = fiber?.memoizedProps.presenter;
            const slot = presenter?.getPresented().afterViewport;
            const target = presenter?.getTarget();
            return Boolean(slot && target && slot.quality === 'exact' && slot.uploadedToGl
              && ['photoEpoch', 'intentSeq', 'geometryRevision', 'viewportSeq'].every((field) => slot.version[field] === target.version[field]));
          })()`);
          if (analysisReady) break;
          await sleep(80);
        }
        assert.ok(analysisReady, `Expected current photo analysis before model profile: ${title}`);
        await expandSections(cdp, ['头发调整']);
        const traces = await measureWarmSliders(cdp, ['祛斑祛痘', '祛碎发-人物区域'],
          path.join(sessionDir, `photo-${index + 1}.partial.json`), { dragFirst: true, verifyPixels: true });
        assert.ok(traces.every((trace) => trace.activeStageIds.length === 1), 'Two-photo profile must isolate one model stage');
        result.photos.push({ index: index + 1, title, traces, metrics: summarizeSliderTraces(traces) });
        fs.writeFileSync(path.join(sessionDir, 'two-photo-measurements.json'), JSON.stringify(result, null, 2));
      }
      result.ok = true;
      fs.writeFileSync(path.join(sessionDir, 'two-photo-measurements.json'), JSON.stringify(result, null, 2));
      console.log(JSON.stringify({ mode: result.mode, ok: result.ok, photos: result.photos.map((photo) => ({ title: photo.title, traces: photo.traces.length })) }, null, 2));
      await closeElectron(cdp, child);
      cdp = null;
      return;
    }

    // 3. Test Compare hold (adjust exposure first so edited differs clearly from original)
    await clickSelector(cdp, 'button[title="图像调整"]');
    await waitForSelector(cdp, 'input[type="range"][aria-label="曝光"]', 10000);
    const expBox = await getElementBox(cdp, 'input[type="range"][aria-label="曝光"]');
    assert.ok(expBox, 'Exposure slider not found');
    const expTraceBefore = await cdp.evaluate(`window.__pmPerfLastTrace?.traceId || 0`);
    await cdp.drag(expBox.x + expBox.width * 0.5, expBox.y + expBox.height / 2, expBox.x + expBox.width * 0.78, expBox.y + expBox.height / 2, {
      steps: 6,
      stepDelayMs: 16,
    });
    await waitForTraceAfter(cdp, expTraceBefore, 6000, `t.trigger === 'pointer_up' || t.viewportExact === true`);
    await sleep(100);

    const editedSample = await cdp.sampleRegionPixels(await getActiveImageSampleBox(cdp), 9);
    const compareBtnBox = await getElementBox(cdp, '[data-testid="pm-hold-original"]');
    assert.ok(compareBtnBox, 'Compare hold button not found');
    await cdp.mouseMove(compareBtnBox.x + compareBtnBox.width / 2, compareBtnBox.y + compareBtnBox.height / 2, 0);
    await cdp.mouseDown(compareBtnBox.x + compareBtnBox.width / 2, compareBtnBox.y + compareBtnBox.height / 2, 'left');
    await sleep(220);
    const compareSample = await cdp.sampleRegionPixels(await getActiveImageSampleBox(cdp), 9);
    await cdp.mouseUp(compareBtnBox.x + compareBtnBox.width / 2, compareBtnBox.y + compareBtnBox.height / 2, 'left');
    await sleep(160);

    const compareDiff = meanPixelAbsDiff(editedSample, compareSample);
    assert.ok(compareDiff > 3.0, `Compare hold RGB must differ from edited image (diff=${compareDiff.toFixed(2)})`);
    assert.equal(compareSample.isFlatGray84, false, 'Compare hold must never render flat gray [84,84,84]');

    // 4. Verify actual crop-frame pixel ratios, including rotation of a fixed selection.
    await clickSelector(cdp, 'button[title="构图调整"]');
    await sleep(300);
    const cropAspects = [];
    for (const [label, expected] of [['4:3', 4 / 3], ['3:2', 3 / 2], ['2:3', 2 / 3]]) {
      cropAspects.push(await selectCropAspect(cdp, label, expected));
    }
    await selectCropAspect(cdp, '4:3', 4 / 3);
    await clickSelector(cdp, 'button[title="顺时针旋转 90°"]');
    cropAspects.push(await waitForCropAspect(cdp, '4:3 rotated clockwise', 3 / 4));
    await clickSelector(cdp, 'button[title="逆时针旋转 90°"]');
    cropAspects.push(await waitForCropAspect(cdp, '4:3 rotated back', 4 / 3));
    cropAspects.push(await selectCropAspect(cdp, '1:1', 1));
    await waitForScreenMatchedViewport(cdp, 20000, true);
    if (opts.outputDir) fs.writeFileSync(path.join(sessionDir, 'crop-aspects.json'), JSON.stringify(cropAspects, null, 2));
    await sleep(250);

    const cropEditedSample = await cdp.sampleRegionPixels(await getActiveImageSampleBox(cdp), 9);
    const cmpBtn2 = await getElementBox(cdp, '[data-testid="pm-hold-original"]');
    assert.ok(cmpBtn2, 'Compare hold button missing in Crop tab');
    await cdp.mouseMove(cmpBtn2.x + cmpBtn2.width / 2, cmpBtn2.y + cmpBtn2.height / 2, 0);
    await cdp.mouseDown(cmpBtn2.x + cmpBtn2.width / 2, cmpBtn2.y + cmpBtn2.height / 2, 'left');
    await sleep(220);
    const cropCompareSample = await cdp.sampleRegionPixels(await getActiveImageSampleBox(cdp), 9);
    await cdp.mouseUp(cmpBtn2.x + cmpBtn2.width / 2, cmpBtn2.y + cmpBtn2.height / 2, 'left');
    await sleep(160);

    const cropCompareDiff = meanPixelAbsDiff(cropEditedSample, cropCompareSample);
    assert.ok(cropCompareDiff > 3.0, `Crop tab compare hold must change <canvas> pixels back cleanly (diff=${cropCompareDiff.toFixed(2)})`);
    assert.equal(cropCompareSample.isFlatGray84, false, 'Crop tab compare hold must not render flat gray');

    // Restore uncropped original aspect & reset exposure before switching photos / sweeping sliders
    await cdp.evaluate(`(() => {
      const btn = Array.from(document.querySelectorAll('aside button')).find((b) => b.textContent?.trim() === '原图');
      if (btn) btn.click();
    })()`);
    await sleep(250);

    // 5. Switch back to Adjust tab, click Photo #2 (DSC08947.ARW or 2nd filmstrip button), sample every 50ms
    await clickSelector(cdp, 'button[title="图像调整"]');
    await sleep(200);
    await resetSliderByLabel(cdp, '曝光');

    const filmstripButtons = await cdp.evaluate(`(() => {
      return Array.from(document.querySelectorAll('footer button[title*="多选"]')).map((b, i) => {
        const r = b.getBoundingClientRect();
        return { index: i, title: b.getAttribute('title') || '', x: r.left + r.width / 2, y: r.top + r.height / 2 };
      });
    })()`);
    assert.ok(filmstripButtons.length >= 2, 'Need at least 2 photos in filmstrip to test photo switching');

    const activeTitle = await cdp.evaluate(`document.querySelector('footer span[title]')?.getAttribute('title') || ''`);
    let targetPhotoBtn =
      filmstripButtons.find((b) => b.title.includes('DSC08947.ARW') && !activeTitle.includes('DSC08947.ARW')) ||
      filmstripButtons[1];

    // If active photo was already DSC08947.ARW, switch away first so clicking DSC08947.ARW tests cold transition onto it
    if (activeTitle.includes('DSC08947.ARW')) {
      const otherBtn = filmstripButtons.find((b) => !b.title.includes('DSC08947.ARW')) || filmstripButtons[1];
      await cdp.click(otherBtn.x, otherBtn.y);
      await waitForNonBlackCanvas(cdp, 25000);
      await sleep(300);
      targetPhotoBtn = filmstripButtons.find((b) => b.title.includes('DSC08947.ARW')) || filmstripButtons[1];
    }

    const tSwitch = performance.now();
    await cdp.click(targetPhotoBtn.x, targetPhotoBtn.y);

    let nonBlackAtMs = null;
    while (performance.now() - tSwitch < 500) {
      const box = await getActiveImageSampleBox(cdp, true);
      if (box) {
        const s = await cdp.sampleRegionPixels(box, 5);
        const current = await readWorkingViewport(cdp);
        const file = current.source?.path?.split(/[\\/]/).pop();
        if (s.isNonBlack && current.ready && file && targetPhotoBtn.title.startsWith(file)) {
          nonBlackAtMs = performance.now() - tSwitch;
          break;
        }
      }
      await sleep(50);
    }
    assert.ok(nonBlackAtMs !== null && nonBlackAtMs < 500, `Photo #2 <canvas> must paint non-black in <500ms (got ${nonBlackAtMs}ms)`);
    await waitForNativePhoto(cdp, targetPhotoBtn.title);

    // Wait for portrait aspect ratio settled check
    let portraitBox = await getActiveImageSampleBox(cdp);
    let ib = portraitBox.imageBox || portraitBox;
    const aspectDeadline = Date.now() + 3000;
    while (Date.now() < aspectDeadline && ib.height <= ib.width) {
      await sleep(100);
      portraitBox = await getActiveImageSampleBox(cdp);
      ib = portraitBox.imageBox || portraitBox;
    }
    assert.ok(ib.height > ib.width, `Expected portrait aspect ratio (height > width), got ${ib.width.toFixed(1)}x${ib.height.toFixed(1)}`);

    // 6. Sweep ALL visible <input type="range" aria-label="..."> across Adjust, Portrait, Clothes tabs
    await clickSelector(cdp, 'button[title="图像调整"]');
    await sleep(200);
    const adjustSweep = opts.profileOnly ? { traces: [], diffResults: [] } : await sweepSlidersInActiveTab(cdp, 'adjust', {
      verifyDiffLabels: [/^色温/, '曝光'],
      interactiveDragLabels: [/^色温/, '曝光'],
    });

    if (opts.adjustOnly) {
      for (const diff of adjustSweep.diffResults) {
        assert.ok(diff.diff > 0.25 || (diff.maxDiff >= 5 && diff.changedGt2 >= 20), `Expected visible ${diff.label} change`);
      }
      const result = { mode: 'adjust_only', ok: true, traces: adjustSweep.traces, pixelChecks: adjustSweep.diffResults };
      if (opts.outputDir) fs.writeFileSync(path.join(sessionDir, 'adjust-measurements.json'), JSON.stringify(result, null, 2));
      console.log(JSON.stringify({ mode: result.mode, ok: result.ok, traces: result.traces.length, pixelChecks: result.pixelChecks }, null, 2));
      await closeElectron(cdp, child);
      cdp = null;
      return;
    }

    await clickSelector(cdp, 'button[title="人像美化"]');
    await sleep(400);
    // Ensure AI analysis is ready before testing retouch sliders
    const deadlineAi = Date.now() + 25000;
    while (Date.now() < deadlineAi) {
      const aiDone = await cdp.evaluate(`(() => {
        const txt = document.querySelector('aside')?.textContent || '';
        return txt.includes('已识别') && !txt.includes('分析中...');
      })()`);
      if (aiDone) break;
      await sleep(250);
    }
    const portraitSweep = opts.profileOnly ? { traces: [], diffResults: [] } : await sweepSlidersInActiveTab(cdp, 'portrait', {
      expandSectionTitles: ['面部重塑', '头发调整'],
      verifyDiffLabels: [
        '祛斑祛痘',
        '质感磨皮',
        '祛法令纹',
        '祛眼周纹',
        '祛碎发-背景区域',
        '祛碎发-人物区域',
      ],
      interactiveDragLabels: ['瘦脸', '祛斑祛痘'],
      keepActiveLabels: ['祛法令纹'],
    });

    await clickSelector(cdp, 'button[title="衣服调整"]');
    await sleep(200);
    const clothesSweep = opts.profileOnly ? { traces: [], diffResults: [] } : await sweepSlidersInActiveTab(cdp, 'clothes');

    await clickSelector(cdp, 'button[title="人像美化"]');
    await resetAllParameters(cdp);
    await expandSections(cdp, ['头发调整']);
    await resetSliderByLabel(cdp, '祛法令纹');
    const warmTraces = await measureWarmSliders(cdp, [
      '祛斑祛痘', '祛法令纹', '祛眼周纹', '质感磨皮', '祛碎发-人物区域', '祛碎发-背景区域',
    ], opts.outputDir ? path.join(sessionDir, 'warm-measurements.partial.json') : null);
    const allTraces = [
      ...adjustSweep.traces,
      ...portraitSweep.traces,
      ...clothesSweep.traces,
      ...warmTraces,
    ];
    const allLatencies = allTraces.map((t) => t.clickToUiMs);
    const dragLatencies = allTraces
      .filter((t) => t.trigger === 'drag_input' && typeof t.inputToUiMs === 'number')
      .map((t) => t.inputToUiMs);
    const settledLatencies = allTraces
      .filter((t) => t.trigger === 'pointer_up')
      .map((t) => t.clickToUiMs);
    const p50 = percentile(allLatencies, 50);
    const p95 = percentile(allLatencies, 95);

    const allDiffs = [...adjustSweep.diffResults, ...portraitSweep.diffResults];
    for (const d of allDiffs) {
      const visible = d.diff > 0.25 || (d.maxDiff >= 5 && d.changedGt2 >= 20);
      assert.ok(
        visible,
        `Expected visible pixel diff for slider ${d.label}, got mean=${d.diff.toFixed(3)} max=${d.maxDiff} changedGt2=${d.changedGt2}/${d.totalPixels}`,
      );
    }

    if (opts.outputDir) {
      const display = await cdp.evaluate(`(() => {
        const canvas = document.querySelector('canvas');
        const image = document.querySelector('[data-testid="pm-image-box"]');
        const rect = (el) => el ? { width: el.getBoundingClientRect().width, height: el.getBoundingClientRect().height } : null;
        return { dpr: devicePixelRatio, viewport: { width: innerWidth, height: innerHeight }, canvasCss: rect(canvas), backing: canvas ? { width: canvas.width, height: canvas.height } : null, imageCss: rect(image) };
      })()`);
      fs.writeFileSync(path.join(sessionDir, 'measurements.json'), JSON.stringify({ display, cropAspects, traces: allTraces, metrics: summarizeSliderTraces(allTraces), presentationGaps: summarizePresentationGaps(allTraces), pixelChecks: allDiffs }, null, 2));
    }

    // Close Electron cleanly so log file flushes
    await closeElectron(cdp, child);
    cdp = null;

    // 7. Parse session log file
    const logsDir = path.join(userDataDir, 'logs');
    const logFiles = fs.existsSync(logsDir)
      ? fs.readdirSync(logsDir).filter((f) => f.endsWith('.log')).map((f) => path.join(logsDir, f))
      : [];
    assert.ok(logFiles.length > 0, `Expected session log in ${logsDir}`);
    const logText = fs.readFileSync(logFiles[0], 'utf8');
    const logCheck = assertSessionLogClean(`${logText}\n${stderrLines.join('')}`);
    assert.equal(logCheck.cpuFallbacks.length, 0, `Foreground Cpu ORT fallbacks found: ${logCheck.cpuFallbacks[0]}`);
    assert.equal(logCheck.cudaOomErrors.length, 0, `CUDA OOM / GPU init failures found: ${logCheck.cudaOomErrors[0]}`);
    assert.equal(logCheck.neutralGrayDraws.length, 0, `u_hasNeutral=0 gray draws found: ${logCheck.neutralGrayDraws[0]}`);
    assert.equal(logCheck.slowHistograms.length, 0, `Slow global_histogram (>50ms) found: ${JSON.stringify(logCheck.slowHistograms[0])}`);

    console.log(
      JSON.stringify(
        {
          mode: opts.profileOnly ? 'profile_only' : 'live',
          ok: true,
          compareDiff: +compareDiff.toFixed(2),
          cropCompareDiff: +cropCompareDiff.toFixed(2),
          photo2NonBlackMs: +nonBlackAtMs.toFixed(1),
          photo2Box: { width: +ib.width.toFixed(1), height: +ib.height.toFixed(1) },
          clickToUiMs: { count: allLatencies.length, p50: +p50.toFixed(2), p95: +p95.toFixed(2) },
          dragInputToUiMs: {
            count: dragLatencies.length,
            p50: +percentile(dragLatencies, 50).toFixed(2),
            p95: +percentile(dragLatencies, 95).toFixed(2),
            modes: [...new Set(allTraces.filter((t) => t.trigger === 'drag_input').map((t) => t.renderMode).filter(Boolean))],
          },
          settledClickToUiMs: {
            count: settledLatencies.length,
            p50: +percentile(settledLatencies, 50).toFixed(2),
            p95: +percentile(settledLatencies, 95).toFixed(2),
          },
          sliderDiffs: allDiffs.map((d) => ({
            label: d.label,
            diff: +d.diff.toFixed(3),
            maxDiff: d.maxDiff,
            changedGt2: d.changedGt2,
            totalPixels: d.totalPixels,
            renderMode: d.renderMode,
            clickToUiMs: d.clickToUiMs !== null ? +d.clickToUiMs.toFixed(1) : null,
          })),
          logLines: logCheck.lineCount,
          metrics: summarizeSliderTraces(allTraces),
        },
        null,
        2,
      ),
    );
  } catch (err) {
    await sleep(300);
    let targetsAfter = null;
    let uiDebug = null;
    try {
      const r = await fetch(`http://127.0.0.1:${debugPort}/json/list`);
      if (r.ok) targetsAfter = await r.json();
    } catch {
      // ignore
    }
    try {
      if (cdp) {
        if (opts.outputDir) {
          const traces = await cdp.evaluate('window.__pmPerfTraces || []');
          fs.writeFileSync(path.join(sessionDir, 'failed-measurements.json'), JSON.stringify(traces, null, 2));
          const presentation = await cdp.evaluate(`(() => {
            const canvas = document.querySelector('canvas');
            if (!canvas) return { error: 'no canvas' };
            const key = Object.keys(canvas).find((name) => name.startsWith('__reactFiber$'));
            let fiber = key ? canvas[key] : null;
            while (fiber && !fiber.memoizedProps?.presenter) fiber = fiber.return;
            if (!fiber) return { error: 'no presenter fiber' };
            const props = fiber.memoizedProps;
            const presenter = props.presenter;
            const describe = (slot) => slot ? { traceId: slot.traceId, version: slot.version,
              quality: slot.quality, width: slot.width, height: slot.height, fullSize: slot.fullSize,
              validRect: slot.validRect, uploaded: slot.uploadedToGl,
              covered: slot.visibleRectCovered, density: slot.targetDensityMet } : null;
            const value = presenter.getPresented();
            const staged = presenter.getStaged();
            const graphics = [];
            let hook = fiber.memoizedState;
            while (hook) {
              const ref = hook.memoizedState?.current;
              if (ref?.gl) graphics.push({ lost: ref.gl.isContextLost(), error: ref.gl.getError(), renderer: ref.gl.getParameter(ref.gl.RENDERER) });
              hook = hook.next;
            }
            return { visibility: document.visibilityState, focused: document.hasFocus(), canvasConnected: canvas.isConnected,
              activeTab: props.activeTab, compareMode: props.compareMode,
              target: presenter.getTarget(), after: describe(value.afterViewport),
              neutral: describe(value.neutralBefore), uncropped: describe(value.uncroppedOverview),
              live: value.live, stagedAfter: describe(staged.after), stagedLive: presenter.getStagedLive(), graphics };
          })()`);
          fs.writeFileSync(path.join(sessionDir, 'failed-presentation.json'), JSON.stringify(presentation, null, 2));
          const screenshot = await cdp.send('Page.captureScreenshot', { format: 'png' });
          fs.writeFileSync(path.join(sessionDir, 'failed-screen.png'), Buffer.from(screenshot.data, 'base64'));
        }
        uiDebug = await cdp.evaluate(`(() => ({
          errorText: document.querySelector('.bg-\\\\[\\\\#381A22\\\\]')?.textContent || null,
          tracesLen: (window.__pmPerfTraces || []).length,
          lastTraces: (window.__pmPerfTraces || []).slice(-6),
        }))()`);
      }
    } catch {
      // ignore
    }
    console.error('[E2E CHILD EXIT]', {
      exitCode: child.exitCode,
      signalCode: child.signalCode,
      targetsAfter: targetsAfter?.map((t) => ({ id: t.id, type: t.type, url: t.url })),
      uiDebug,
    });
    if (stderrLines.length) console.error('[E2E CHILD STDERR]\n' + stderrLines.join(''));
    if (stdoutLines.length) console.error('[E2E CHILD STDOUT]\n' + stdoutLines.slice(-20).join(''));
    throw err;
  } finally {
    cdp?.close();
    if (!child.killed && child.exitCode === null) {
      child.kill('SIGKILL');
    }
    mixedFixtures?.verify();
    if (!opts.keepLogs && !opts.outputDir) {
      fs.rmSync(userDataDir, { recursive: true, force: true });
    }
  }
}

export async function runAcceptanceSessions(opts, runSession = runLiveE2E) {
  if (opts.acceptancePhase !== 'performance') return runSession(opts);
  // Discovery is separate; each measured feature gets a new process and SDK cache.
  const results = [];
  const discovery = await runSession({ ...opts, acceptancePhase: 'discovery' });
  results.push({ phase: 'discovery', sessionDir: discovery.sessionDir });
  for (const entry of acceptanceEntries(opts)) {
    const run = await runSession({ ...opts, acceptanceStart: null, acceptanceFeature: entry.id, acceptanceDiscoveryAlready: true });
    results.push({ featureId: entry.id, sessionDir: run.sessionDir, state: run.result.state, metrics: run.result.metrics });
    fs.writeFileSync(path.join(opts.outputDir, 'performance-sessions.json'), JSON.stringify({ schemaIdentity: buildCatalog().schemaIdentity,
      state: { function: 'pending', visual: 'pending', performance: 'pending' }, runs: results }, null, 2));
  }
}

const isEntrypoint = process.argv[1] && path.resolve(process.argv[1]) === __filename;
if (isEntrypoint) {
  const opts = parseCliArgs(process.argv.slice(2));
  if (opts.dryRun) {
    runDryCheck(opts);
  } else {
    (opts.acceptanceProfile ? runAcceptanceSessions(opts) : runLiveE2E(opts)).catch((err) => {
      console.error('[E2E FAIL]', err);
      process.exit(1);
    });
  }
}
