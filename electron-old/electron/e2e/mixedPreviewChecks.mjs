import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';

export const MIXED_ZOOMS = ['Fit', 100, 226, 535, 1600, 'Fit'];
export const MIXED_REQUIRED_FIELDS = ['faceHlSmooth', 'retouchBodyHLSmooth', 'retouchSxb', 'retouchQsf', 'retouchHairStrand'];
export const MIXED_BODY_FIELDS = ['bodySlim', 'bodySlimInc', 'bodyFluency', 'bodyHeight', 'upperBodyLen', 'waistLen',
  'longLegs', 'longLegsThigh', 'longLegsCalf', 'littleHead', 'neckLen', 'slimNeck', 'swanNeck',
  'rightShoulder', 'shoulderWidth', 'chestEnlarge', 'chestLift', 'slimArm', 'slimWaist', 'hips', 'thigh', 'calf'];

export function pixelHash(decoded) {
  return createHash('sha256').update(`${decoded.width}x${decoded.height}:`).update(decoded.rgba).digest('hex');
}

// Signed controls use half positive strength, so available deformation stays active.
export function halfStrength({ min, max, step = 1 }) {
  const raw = min < 0 && max > 0 ? max / 2 : (min + max) / 2;
  return Math.min(max, Math.max(min, min + Math.round((raw - min) / step) * step));
}

export function workingViewportStatus(value, { exact = false, kind = null } = {}) {
  const { target, current, slot, displayTarget } = value;
  if (!target || !current || !slot) return { ready: false, reason: 'missing_current_slot' };
  const fields = exact ? ['photoEpoch', 'intentSeq', 'geometryRevision', 'viewportSeq']
    : ['photoEpoch', 'geometryRevision', 'viewportSeq'];
  const versionsMatch = fields.every((field) => Number.isFinite(target.version?.[field])
    && slot.version?.[field] === target.version[field] && current.version?.[field] === target.version[field]);
  const cameraMatches = !target.view || JSON.stringify(current.view) === JSON.stringify(target.view);
  const camera = current.view;
  const rect = slot.validRect;
  const visible = target.visibleRect;
  const density = target.targetDensity;
  const coverage = rect && visible && rect.x <= visible.x + 2 && rect.y <= visible.y + 2
    && rect.x + rect.width + 2 >= visible.x + visible.width && rect.y + rect.height + 2 >= visible.y + visible.height;
  const densityMet = density > 0 && slot.width + 1 >= rect?.width * density && slot.height + 1 >= rect?.height * density;
  const displayMatches = !displayTarget || (fields.every((field) => displayTarget.version?.[field] === current.version?.[field])
    && JSON.stringify(displayTarget.camera) === JSON.stringify(camera) && displayTarget.kind === slot.kind);
  const ready = Boolean(slot.uploaded && slot.covered && slot.densityMet && coverage && densityMet
    && slot.quality !== 'proxy' && (!exact || slot.quality === 'exact') && (!kind || slot.kind === kind)
    && versionsMatch && cameraMatches && displayMatches);
  return { ready, reason: ready ? null : 'current_kind_camera_version_coverage_or_density_mismatch' };
}

export function assertSameCamera(a, b) {
  const view = (frame) => {
    const { compareMode, ...camera } = frame.state.current.view;
    return camera;
  };
  assert.deepEqual(view(b), view(a), 'Hold/release and repeat must keep the same actual camera');
  assert.deepEqual(b.box, a.box, 'Screenshot must cover the same screen region');
}

function regionStats(a, b, rect) {
  let sum = 0;
  let maxDiff = 0;
  let count = 0;
  for (let y = rect.y; y < rect.y + rect.height; y += 1) {
    for (let x = rect.x; x < rect.x + rect.width; x += 1) {
      for (let c = 0; c < 3; c += 1) {
        const diff = Math.abs(a.rgba[(y * a.width + x) * 4 + c] - b.rgba[(y * b.width + x) * 4 + c]);
        sum += diff;
        maxDiff = Math.max(maxDiff, diff);
        count += 1;
      }
    }
  }
  return { meanDiff: sum / count, maxDiff, pixels: count / 3 };
}

export function imageRegions(width, height) {
  const w = Math.floor(width / 2);
  const h = Math.floor(height / 2);
  return [
    { name: 'top-left', x: 0, y: 0, width: w, height: h },
    { name: 'top-right', x: w, y: 0, width: width - w, height: h },
    { name: 'bottom-left', x: 0, y: h, width: w, height: height - h },
    { name: 'bottom-right', x: w, y: h, width: width - w, height: height - h },
    { name: 'center-roi', x: Math.floor(width / 4), y: Math.floor(height / 4), width: w, height: h },
  ];
}

export function assertSamePixels(a, b) {
  assert.equal(b.width, a.width, 'Repeated camera pixel width');
  assert.equal(b.height, a.height, 'Repeated camera pixel height');
  const regions = imageRegions(a.width, a.height).map((rect) => ({ ...rect, ...regionStats(a, b, rect) }));
  assert.equal(pixelHash(b), pixelHash(a), `Same recipe/camera must return identical edited pixels: ${JSON.stringify(regions)}`);
  return regions;
}

// Run in the page against actual committed RGBA; never call the renderer or alter a store.
export function sampleCommittedPixels(slot, camera, canvasBox, captureBox, width, height) {
  const points = [];
  const dpr = camera.dpr || 1;
  const texelsPerScreenPixel = Math.max(
    slot.width * slot.fullSize.width / (slot.validRect.width * camera.imageRect.width * dpr),
    slot.height * slot.fullSize.height / (slot.validRect.height * camera.imageRect.height * dpr),
  );
  // The renderer keeps LINEAR minification and uses NEAREST only for magnified pixel inspection.
  const nearest = camera.zoom >= 4 && texelsPerScreenPixel <= 1;
  for (let gy = 1; gy <= 12; gy += 1) {
    for (let gx = 1; gx <= 12; gx += 1) {
      const x = Math.floor(gx * width / 13);
      const y = Math.floor(gy * height / 13);
      const cx = (captureBox.x + (x + 0.5) * captureBox.width / width - canvasBox.x - camera.imageRect.left)
        / camera.imageRect.width * slot.fullSize.width;
      const cy = (captureBox.y + (y + 0.5) * captureBox.height / height - canvasBox.y - camera.imageRect.top)
        / camera.imageRect.height * slot.fullSize.height;
      const tx = Math.min(slot.width - 1, Math.max(0, (cx - slot.validRect.x) / slot.validRect.width * slot.width - 0.5));
      const ty = Math.min(slot.height - 1, Math.max(0, (cy - slot.validRect.y) / slot.validRect.height * slot.height - 0.5));
      const x0 = Math.floor(tx), y0 = Math.floor(ty);
      const x1 = Math.min(x0 + 1, slot.width - 1), y1 = Math.min(y0 + 1, slot.height - 1);
      const fx = tx - x0, fy = ty - y0;
      const rgb = [0, 1, 2].map((c) => {
        const at = (px, py) => slot.rgba[(py * slot.width + px) * 4 + c];
        if (nearest) return at(Math.min(slot.width - 1, Math.floor(tx + 0.5)), Math.min(slot.height - 1, Math.floor(ty + 0.5)));
        return (at(x0, y0) * (1 - fx) + at(x1, y0) * fx) * (1 - fy)
          + (at(x0, y1) * (1 - fx) + at(x1, y1) * fx) * fy;
      });
      points.push({ x, y, canvas: { x: cx, y: cy }, rgb });
    }
  }
  return points;
}

export function assertScreenshotMatchesSlot(decoded, points) {
  const regions = imageRegions(decoded.width, decoded.height).map((rect) => {
    const inside = points.filter(({ x, y }) => x >= rect.x && x < rect.x + rect.width && y >= rect.y && y < rect.y + rect.height);
    assert.ok(inside.length >= 4, `Missing screenshot samples in ${rect.name}`);
    const errors = inside.flatMap(({ x, y, rgb }) => rgb.map((value, c) => Math.abs(decoded.rgba[(y * decoded.width + x) * 4 + c] - value)));
    return { name: rect.name, samples: inside.length, meanDiff: errors.reduce((a, b) => a + b, 0) / errors.length, maxDiff: Math.max(...errors) };
  });
  for (const region of regions) assert.ok(region.meanDiff <= 2 && region.maxDiff <= 8,
    `Actual screenshot/committed slot registration failed: ${JSON.stringify(region)}`);
  return regions;
}

// Compare screenshot footprints in canvas coordinates, averaging zoomed pixels to Fit's scale.
export function assertSameCanvasRegion(fit, zoomed) {
  const geometry = (frame) => {
    const view = frame.state.current.view;
    const full = frame.state.slot.fullSize;
    return { x: frame.canvasBox.x + view.imageRect.left, y: frame.canvasBox.y + view.imageRect.top,
      sx: view.imageRect.width / full.width, sy: view.imageRect.height / full.height };
  };
  const a = geometry(fit), b = geometry(zoomed);
  const reference = fit.pixels, actual = zoomed.pixels;
  const regions = imageRegions(actual.width, actual.height).map((region) => {
    let sum = 0, samples = 0, maxDiff = 0;
    const canvasPoints = [];
    for (let gy = 1; gy <= 6; gy += 1) {
      for (let gx = 1; gx <= 6; gx += 1) {
        const screenX = zoomed.box.x + (region.x + region.width * gx / 7) * zoomed.box.width / actual.width;
        const screenY = zoomed.box.y + (region.y + region.height * gy / 7) * zoomed.box.height / actual.height;
        const canvasX = (screenX - b.x) / b.sx, canvasY = (screenY - b.y) / b.sy;
        const px = Math.floor((a.x + canvasX * a.sx - fit.box.x) * reference.width / fit.box.width);
        const py = Math.floor((a.y + canvasY * a.sy - fit.box.y) * reference.height / fit.box.height);
        if (px < 0 || py < 0 || px >= reference.width || py >= reference.height) continue;
        const left = (fit.box.x + px * fit.box.width / reference.width - a.x) / a.sx;
        const top = (fit.box.y + py * fit.box.height / reference.height - a.y) / a.sy;
        const right = left + fit.box.width / reference.width / a.sx;
        const bottom = top + fit.box.height / reference.height / a.sy;
        const x0 = Math.ceil((b.x + left * b.sx - zoomed.box.x) * actual.width / zoomed.box.width - 0.5);
        const y0 = Math.ceil((b.y + top * b.sy - zoomed.box.y) * actual.height / zoomed.box.height - 0.5);
        const x1 = Math.ceil((b.x + right * b.sx - zoomed.box.x) * actual.width / zoomed.box.width - 0.5);
        const y1 = Math.ceil((b.y + bottom * b.sy - zoomed.box.y) * actual.height / zoomed.box.height - 0.5);
        if (x0 < 0 || y0 < 0 || x1 > actual.width || y1 > actual.height || x1 <= x0 || y1 <= y0) continue;
        for (let c = 0; c < 3; c += 1) {
          let total = 0;
          for (let y = y0; y < y1; y += 1) for (let x = x0; x < x1; x += 1) total += actual.rgba[(y * actual.width + x) * 4 + c];
          const diff = Math.abs(reference.rgba[(py * reference.width + px) * 4 + c] - total / ((x1 - x0) * (y1 - y0)));
          sum += diff;
          maxDiff = Math.max(maxDiff, diff);
        }
        samples += 1;
        canvasPoints.push({ x: canvasX, y: canvasY });
      }
    }
    return { name: region.name, samples, meanDiff: samples ? sum / (samples * 3) : null, maxDiff, canvasPoints };
  });
  for (const region of regions) assert.ok(region.samples >= 9 && region.meanDiff <= 5,
    `Fit/zoom actual screenshot same-region mismatch: ${JSON.stringify(region)}`);
  return regions;
}
