import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  MIXED_ZOOMS, assertSameCamera, assertSameCanvasRegion, assertSamePixels,
  assertScreenshotMatchesSlot, halfStrength, pixelHash, sampleCommittedPixels, workingViewportStatus,
} from './mixedPreviewChecks.mjs';

export function runMixedPreviewSelfChecks() {
  assert.deepEqual(MIXED_ZOOMS, ['Fit', 100, 226, 535, 1600, 'Fit']);
  assert.equal(halfStrength({ min: 0, max: 100 }), 50);
  assert.equal(halfStrength({ min: -100, max: 100 }), 50);
  assert.equal(halfStrength({ min: 2000, max: 50000, step: 50 }), 26000);

  const version = { photoEpoch: 3, intentSeq: 8, geometryRevision: 4, viewportSeq: 7 };
  const view = { viewportSize: { width: 128, height: 128 }, dpr: 1,
    imageRect: { left: 0, top: 0, width: 128, height: 128 }, zoom: 1, compareMode: 'none', cropEditing: false };
  const valid = { target: { version, view, visibleRect: { x: 0, y: 0, width: 512, height: 512 },
    targetDensity: 0.25, canvasSize: { width: 512, height: 512 } }, current: { version, view },
  slot: { version, kind: 'edited', quality: 'exact', uploaded: true, covered: true, densityMet: true,
    width: 128, height: 128, validRect: { x: 0, y: 0, width: 512, height: 512 }, fullSize: { width: 512, height: 512 } } };
  const ready = (state) => workingViewportStatus(state, { exact: true, kind: 'edited' }).ready;
  assert.equal(ready(valid), true);
  for (const patch of [{ quality: 'proxy' }, { kind: 'original' }, { uploaded: false },
    { covered: false }, { densityMet: false }, { width: 32, height: 32 },
    { validRect: { x: 100, y: 100, width: 512, height: 512 } },
    { version: { ...version, intentSeq: 7 } }]) {
    assert.equal(ready({ ...valid, slot: { ...valid.slot, ...patch } }), false,
      `Must reject low-density, stale, processing-original and unregistered slots: ${JSON.stringify(patch)}`);
  }
  assert.equal(ready({ ...valid, current: { version, view: { ...view, zoom: 2.26 } } }), false);
  assert.equal(ready({ ...valid, current: { view, version: { ...version, viewportSeq: 6 } } }), false);
  assert.equal(ready({ ...valid, displayTarget: { version, camera: view, kind: 'original' } }), false);
  assert.equal(ready({ ...valid, displayTarget: { version, camera: view, kind: 'edited' } }), true);

  const makeImage = (width, height, fn) => {
    const rgba = new Uint8Array(width * height * 4);
    for (let y = 0; y < height; y += 1) for (let x = 0; x < width; x += 1) rgba.set([...fn(x, y), 255], (y * width + x) * 4);
    return { width, height, rgba };
  };
  const image = makeImage(128, 128, (x, y) => [x + 30, y + 40, (x + y) / 2 + 25]);
  const copy = { ...image, rgba: image.rgba.slice() };
  assert.equal(assertSamePixels(image, copy).length, 5);
  copy.rgba[0] += 1;
  assert.notEqual(pixelHash(copy), pixelHash(image));
  assert.throws(() => assertSamePixels(image, copy), /identical edited pixels/);
  assert.throws(() => assertSamePixels(image, { ...copy, width: 127 }), /pixel width/);

  const box = { x: 0, y: 0, width: 128, height: 128 };
  const slot = { ...valid.slot, width: 128, height: 128, rgba: image.rgba };
  const points = sampleCommittedPixels(slot, view, box, box, 128, 128);
  assert.equal(assertScreenshotMatchesSlot(image, points).length, 5);
  const checker = makeImage(4, 4, (x, y) => [(x + y) % 2 ? 255 : 0, x * 70, y * 70]);
  const inspection = makeImage(128, 128, (x, y) => {
    const i = (Math.floor((y + 0.5) * 4 / 128) * 4 + Math.floor((x + 0.5) * 4 / 128)) * 4;
    return [...checker.rgba.slice(i, i + 3)];
  });
  const inspectionSlot = { ...slot, ...checker, validRect: { x: 0, y: 0, width: 4, height: 4 }, fullSize: { width: 4, height: 4 } };
  const inspectionView = { ...view, zoom: 16 };
  assert.equal(assertScreenshotMatchesSlot(inspection, sampleCommittedPixels(inspectionSlot, inspectionView, box, box, 128, 128)).length, 5);
  assert.throws(() => assertScreenshotMatchesSlot(inspection, sampleCommittedPixels(inspectionSlot, view, box, box, 128, 128)), /registration failed/);
  const quadrantSwap = makeImage(128, 128, (x, y) => {
    const index = (((y + 64) % 128) * 128 + (x + 64) % 128) * 4;
    return [...image.rgba.slice(index, index + 3)];
  });
  assert.throws(() => assertScreenshotMatchesSlot(quadrantSwap, points), /registration failed/);
  const roiShift = makeImage(128, 128, (x, y) => [x + 55, y + 65, (x + y) / 2 + 50]);
  assert.throws(() => assertScreenshotMatchesSlot(roiShift, points), /registration failed/);

  const makeFrame = (zoom, shift = 0) => {
    const origin = (128 - 128 * zoom) / 2;
    const camera = { ...view, zoom, imageRect: { left: origin, top: origin, width: 128 * zoom, height: 128 * zoom } };
    const pixels = makeImage(128, 128, (x, y) => {
      const wx = (x + 0.5 - origin) / zoom, wy = (y + 0.5 - origin) / zoom;
      return [Math.round(wx + shift), Math.round(wy + shift), Math.round((wx + wy) / 2 + shift)];
    });
    return { pixels, box, canvasBox: box, state: { current: { view: camera }, slot: { fullSize: { width: 512, height: 512 } } } };
  };
  const fit = makeFrame(1);
  for (const zoom of [1, 2.26, 5.35, 16]) {
    assert.equal(assertSameCanvasRegion(fit, makeFrame(zoom)).length, 5);
    assert.throws(() => assertSameCanvasRegion(fit, makeFrame(zoom, 40)), /same-region mismatch/);
  }
  const held = { ...fit, state: { ...fit.state, current: { view: { ...view, compareMode: 'before' } } } };
  assertSameCamera(fit, held);
  assert.throws(() => assertSameCamera(fit, makeFrame(2.26)), /same actual camera/);
  return { ok: true, checks: ['readiness', 'half_strength', 'pixel_hash', 'native_pixel_magnification', 'quadrants', 'roi_shift', 'same_canvas_regions', 'hold_camera'] };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  console.log(JSON.stringify(runMixedPreviewSelfChecks(), null, 2));
}
