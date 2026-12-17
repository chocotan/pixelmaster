import type { CropAspect, CropSettings } from '../types/editor';

export type CropRect = CropSettings['rect'];
export type CropDragHandle = 'move' | 'nw' | 'n' | 'ne' | 'e' | 'se' | 's' | 'sw' | 'w';

const EPS = 1e-9;
const MIN_CROP_SPAN = 0.05;

export function aspectRatioValue(
  aspect: CropAspect,
  sourceW: number,
  sourceH: number,
  quarterTurns: number,
): number | null {
  const turns = ((quarterTurns % 4) + 4) % 4;
  switch (aspect.kind) {
    case 'free':
      return null;
    case 'original':
      return turns % 2 === 0 ? sourceW / Math.max(1, sourceH) : sourceH / Math.max(1, sourceW);
    case 'square':
      return 1;
    case 'fourThree':
      return 4 / 3;
    case 'fourFive':
      return 4 / 5;
    case 'eightFiveEleven':
      return 8.5 / 11;
    case 'fiveSeven':
      return 5 / 7;
    case 'threeTwo':
      return 3 / 2;
    case 'sixteenNine':
      return 16 / 9;
    case 'sixteenTen':
      return 16 / 10;
    case 'custom': {
      const w = Number.isFinite(aspect.width) && aspect.width > 0 ? aspect.width : 1;
      const h = Number.isFinite(aspect.height) && aspect.height > 0 ? aspect.height : 1;
      return Math.min(100, Math.max(0.01, w / h));
    }
  }
}

/** 1:1 TypeScript mirror of `rust/engine/src/crop.rs::CropSettings::frame_unchecked`. */
function outputToSource(crop: CropSettings, sourceW: number, sourceH: number, u0: number, v0: number): [number, number] {
  let u = crop.flipH ? 1 - u0 : u0;
  let v = crop.flipV ? 1 - v0 : v0;
  const turns = ((crop.quarterTurns % 4) + 4) % 4;
  if (turns === 1) {
    const nu = v;
    const nv = 1 - u;
    u = nu;
    v = nv;
  } else if (turns === 2) {
    u = 1 - u;
    v = 1 - v;
  } else if (turns === 3) {
    const nu = 1 - v;
    const nv = u;
    u = nu;
    v = nv;
  }
  const x = (crop.rect.x + u * crop.rect.width) * sourceW - sourceW * 0.5;
  const y = (crop.rect.y + v * crop.rect.height) * sourceH - sourceH * 0.5;
  const rad = (-crop.straighten * Math.PI) / 180;
  const sin = Math.sin(rad);
  const cos = Math.cos(rad);
  return [cos * x - sin * y + sourceW * 0.5, sin * x + cos * y + sourceH * 0.5];
}

export function isCropWithinImage(crop: CropSettings, sourceW: number, sourceH: number): boolean {
  const corners: Array<[number, number]> = [
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1],
  ];
  for (const [u, v] of corners) {
    const [sx, sy] = outputToSource(crop, sourceW, sourceH, u, v);
    if (sx < -EPS || sy < -EPS || sx > sourceW + EPS || sy > sourceH + EPS) {
      return false;
    }
  }
  return true;
}

/**
 * 1:1 mirror of `rust/engine/src/crop.rs::CropSettings::constrained()`.
 * Ensures the crop rect satisfies both `aspect` ratio and rotated `within_image` bounds
 * so the Rust/Halide engine never rejects a crop configuration.
 */
export function constrainCrop(
  input: CropSettings,
  sourceW: number,
  sourceH: number,
): CropSettings {
  const w = Math.max(1, sourceW);
  const h = Math.max(1, sourceH);
  const turns = ((input.quarterTurns % 4) + 4) % 4;
  const straighten = Math.max(-45, Math.min(45, Number.isFinite(input.straighten) ? input.straighten : 0));

  let rect: CropRect = {
    x: Math.max(0, Math.min(1, input.rect.x)),
    y: Math.max(0, Math.min(1, input.rect.y)),
    width: Math.min(1, input.rect.width > EPS ? input.rect.width : MIN_CROP_SPAN),
    height: Math.min(1, input.rect.height > EPS ? input.rect.height : MIN_CROP_SPAN),
  };
  if (rect.x + rect.width > 1) rect.x = Math.max(0, 1 - rect.width);
  if (rect.y + rect.height > 1) rect.y = Math.max(0, 1 - rect.height);

  let ratio = aspectRatioValue(input.aspect, w, h, turns);
  if (ratio !== null) {
    if (turns % 2 === 1) {
      ratio = 1 / ratio;
    }
    const normalizedRatio = (ratio * h) / w;
    const cx = rect.x + rect.width * 0.5;
    const cy = rect.y + rect.height * 0.5;
    rect.width = Math.min(rect.width, rect.height * normalizedRatio);
    rect.height = rect.width / normalizedRatio;
    rect.x = cx - rect.width * 0.5;
    rect.y = cy - rect.height * 0.5;
    // Clamp into [0,1] without altering aspect ratio
    if (rect.width > 1) {
      rect.width = 1;
      rect.height = rect.width / normalizedRatio;
    }
    if (rect.height > 1) {
      rect.height = 1;
      rect.width = rect.height * normalizedRatio;
    }
    rect.x = Math.max(0, Math.min(1 - rect.width, rect.x));
    rect.y = Math.max(0, Math.min(1 - rect.height, rect.y));
  }

  const next: CropSettings = {
    ...input,
    quarterTurns: turns,
    straighten,
    rect,
  };

  if (isCropWithinImage(next, w, h)) {
    return next;
  }

  // Keep center inside image before shrinking to fit rotated bounds
  const [cxSrc, cySrc] = outputToSource(next, w, h, 0.5, 0.5);
  if (cxSrc < 0 || cySrc < 0 || cxSrc > w || cySrc > h) {
    next.rect.x = (1 - next.rect.width) * 0.5;
    next.rect.y = (1 - next.rect.height) * 0.5;
  }

  const orig = { ...next.rect };
  const candidate = (scale: number): CropSettings => ({
    ...next,
    rect: {
      x: orig.x + (orig.width - orig.width * scale) * 0.5,
      y: orig.y + (orig.height - orig.height * scale) * 0.5,
      width: orig.width * scale,
      height: orig.height * scale,
    },
  });

  let lo = 0;
  let hi = 1;
  for (let i = 0; i < 48; i++) {
    const m = (lo + hi) * 0.5;
    if (isCropWithinImage(candidate(m), w, h)) {
      lo = m;
    } else {
      hi = m;
    }
  }
  return candidate(lo);
}

/** Refit to the largest centered rectangle matching the chosen aspect ratio inside rotated bounds. */
export function fitCropToAspect(
  current: CropSettings,
  aspect: CropAspect,
  sourceW: number,
  sourceH: number,
): CropSettings {
  return constrainCrop(
    {
      ...current,
      aspect,
      rect: { x: 0, y: 0, width: 1, height: 1 },
    },
    sourceW,
    sourceH,
  );
}

/** Rotate the selected source region, inverting a fixed output ratio with it. */
export function rotateCropQuarter(
  current: CropSettings,
  clockwise: boolean,
  sourceW: number,
  sourceH: number,
): CropSettings {
  const ratio = aspectRatioValue(current.aspect, sourceW, sourceH, current.quarterTurns);
  const aspect: CropAspect =
    ratio === null || current.aspect.kind === 'original' || current.aspect.kind === 'square'
      ? current.aspect
      : { kind: 'custom', width: 1, height: ratio };
  return {
    ...current,
    quarterTurns: ((current.quarterTurns + (clockwise ? 1 : 3)) % 4 + 4) % 4,
    aspect,
  };
}

/** Swap output width/height in pixels, retaining the free selection's center. */
export function swapCropOrientation(
  current: CropSettings,
  sourceW: number,
  sourceH: number,
): CropSettings {
  const ratio = aspectRatioValue(current.aspect, sourceW, sourceH, current.quarterTurns);
  if (ratio !== null) {
    const aspect: CropAspect = current.aspect.kind === 'custom'
      ? { kind: 'custom', width: current.aspect.height, height: current.aspect.width }
      : { kind: 'custom', width: 1, height: ratio };
    return fitCropToAspect(current, aspect, sourceW, sourceH);
  }

  const w = Math.max(1, sourceW);
  const h = Math.max(1, sourceH);
  const width = current.rect.height * h / w;
  const height = current.rect.width * w / h;
  const scale = Math.min(1, 1 / width, 1 / height);
  return constrainCrop({
    ...current,
    rect: {
      x: current.rect.x + (current.rect.width - width * scale) * 0.5,
      y: current.rect.y + (current.rect.height - height * scale) * 0.5,
      width: width * scale,
      height: height * scale,
    },
  }, w, h);
}

/** Map a normalized point from display space (after quarterTurns & flip) to source-rect space. */
function displayPointToSourcePoint(
  u0: number,
  v0: number,
  quarterTurns: number,
  flipH: boolean,
  flipV: boolean,
): [number, number] {
  const u = flipH ? 1 - u0 : u0;
  const v = flipV ? 1 - v0 : v0;
  const turns = ((quarterTurns % 4) + 4) % 4;
  if (turns === 1) return [v, 1 - u];
  if (turns === 2) return [1 - u, 1 - v];
  if (turns === 3) return [1 - v, u];
  return [u, v];
}

/** Map a normalized point from source-rect space to display space (after quarterTurns & flip). */
function sourcePointToDisplayPoint(
  sx: number,
  sy: number,
  quarterTurns: number,
  flipH: boolean,
  flipV: boolean,
): [number, number] {
  const turns = ((quarterTurns % 4) + 4) % 4;
  let u = sx;
  let v = sy;
  if (turns === 1) {
    u = 1 - sy;
    v = sx;
  } else if (turns === 2) {
    u = 1 - sx;
    v = 1 - sy;
  } else if (turns === 3) {
    u = sy;
    v = 1 - sx;
  }
  if (flipH) u = 1 - u;
  if (flipV) v = 1 - v;
  return [u, v];
}

export function sourceRectToDisplayRect(
  rect: CropRect,
  quarterTurns: number,
  flipH: boolean,
  flipV: boolean,
): CropRect {
  const p0 = sourcePointToDisplayPoint(rect.x, rect.y, quarterTurns, flipH, flipV);
  const p1 = sourcePointToDisplayPoint(
    rect.x + rect.width,
    rect.y + rect.height,
    quarterTurns,
    flipH,
    flipV,
  );
  const x0 = Math.min(p0[0], p1[0]);
  const y0 = Math.min(p0[1], p1[1]);
  const x1 = Math.max(p0[0], p1[0]);
  const y1 = Math.max(p0[1], p1[1]);
  return { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
}

export function displayRectToSourceRect(
  disp: CropRect,
  quarterTurns: number,
  flipH: boolean,
  flipV: boolean,
): CropRect {
  const p0 = displayPointToSourcePoint(disp.x, disp.y, quarterTurns, flipH, flipV);
  const p1 = displayPointToSourcePoint(
    disp.x + disp.width,
    disp.y + disp.height,
    quarterTurns,
    flipH,
    flipV,
  );
  const x0 = Math.min(p0[0], p1[0]);
  const y0 = Math.min(p0[1], p1[1]);
  const x1 = Math.max(p0[0], p1[0]);
  const y1 = Math.max(p0[1], p1[1]);
  return { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
}

/**
 * Drag any of the 8 crop handles or move the frame in display coordinates, respecting
 * locked aspect ratio and rotated source boundaries.
 */
export function dragCropInDisplaySpace(
  origCrop: CropSettings,
  handle: CropDragHandle,
  dxDisp: number,
  dyDisp: number,
  sourceW: number,
  sourceH: number,
): CropSettings {
  const turns = ((origCrop.quarterTurns % 4) + 4) % 4;
  const dispW = turns % 2 === 1 ? sourceH : sourceW;
  const dispH = turns % 2 === 1 ? sourceW : sourceH;
  const o = sourceRectToDisplayRect(origCrop.rect, turns, origCrop.flipH, origCrop.flipV);
  const lockedPixelRatio = aspectRatioValue(origCrop.aspect, sourceW, sourceH, turns);
  // In normalized display coords: (w_norm * dispW) / (h_norm * dispH) = lockedPixelRatio
  // => w_norm / h_norm = lockedPixelRatio * dispH / dispW
  const lockedNormRatio =
    lockedPixelRatio !== null ? (lockedPixelRatio * dispH) / Math.max(1, dispW) : null;

  let left = o.x;
  let top = o.y;
  let right = o.x + o.width;
  let bottom = o.y + o.height;

  if (handle === 'move') {
    const nx = Math.max(0, Math.min(1 - o.width, o.x + dxDisp));
    const ny = Math.max(0, Math.min(1 - o.height, o.y + dyDisp));
    const moved: CropSettings = {
      ...origCrop,
      rect: displayRectToSourceRect(
        { x: nx, y: ny, width: o.width, height: o.height },
        turns,
        origCrop.flipH,
        origCrop.flipV,
      ),
    };
    if (isCropWithinImage(moved, sourceW, sourceH)) {
      return moved;
    }
    return constrainCrop(moved, sourceW, sourceH);
  }

  if (handle.includes('w')) left = Math.max(0, Math.min(right - MIN_CROP_SPAN, left + dxDisp));
  if (handle.includes('e')) right = Math.min(1, Math.max(left + MIN_CROP_SPAN, right + dxDisp));
  if (handle.includes('n')) top = Math.max(0, Math.min(bottom - MIN_CROP_SPAN, top + dyDisp));
  if (handle.includes('s')) bottom = Math.min(1, Math.max(top + MIN_CROP_SPAN, bottom + dyDisp));

  let width = right - left;
  let height = bottom - top;

  if (lockedNormRatio !== null) {
    if (handle === 'n' || handle === 's') {
      const cx = (left + right) * 0.5;
      width = height * lockedNormRatio;
      const maxW = Math.min(cx, 1 - cx) * 2;
      if (width > maxW) {
        width = Math.max(MIN_CROP_SPAN, maxW);
        height = width / lockedNormRatio;
      }
      left = cx - width * 0.5;
      right = cx + width * 0.5;
      if (handle === 'n') top = bottom - height;
      else bottom = top + height;
    } else if (handle === 'w' || handle === 'e') {
      const cy = (top + bottom) * 0.5;
      height = width / lockedNormRatio;
      const maxH = Math.min(cy, 1 - cy) * 2;
      if (height > maxH) {
        height = Math.max(MIN_CROP_SPAN, maxH);
        width = height * lockedNormRatio;
      }
      top = cy - height * 0.5;
      bottom = cy + height * 0.5;
      if (handle === 'w') left = right - width;
      else right = left + width;
    } else {
      // Corner drag: anchor the opposite corner
      const anchorX = handle.includes('w') ? o.x + o.width : o.x;
      const anchorY = handle.includes('n') ? o.y + o.height : o.y;
      const maxW = handle.includes('w') ? anchorX : 1 - anchorX;
      const maxH = handle.includes('n') ? anchorY : 1 - anchorY;
      // Fit width/height preserving aspect ratio
      if (width / Math.max(1e-6, height) > lockedNormRatio) {
        height = width / lockedNormRatio;
      } else {
        width = height * lockedNormRatio;
      }
      if (width > maxW) {
        width = maxW;
        height = width / lockedNormRatio;
      }
      if (height > maxH) {
        height = maxH;
        width = height * lockedNormRatio;
      }
      width = Math.max(MIN_CROP_SPAN, width);
      height = Math.max(MIN_CROP_SPAN, width / lockedNormRatio);
      left = handle.includes('w') ? anchorX - width : anchorX;
      top = handle.includes('n') ? anchorY - height : anchorY;
    }
  }

  const nextRect = displayRectToSourceRect(
    {
      x: Math.max(0, Math.min(1 - width, left)),
      y: Math.max(0, Math.min(1 - height, top)),
      width: Math.min(1, width),
      height: Math.min(1, height),
    },
    turns,
    origCrop.flipH,
    origCrop.flipV,
  );
  return constrainCrop({ ...origCrop, rect: nextRect }, sourceW, sourceH);
}

/** Visual CSS rotation angle (degrees) matching `crop.straighten` after `flipH`/`flipV`. */
export function displayStraightenDeg(crop: CropSettings): number {
  const flipped = (crop.flipH ? 1 : 0) ^ (crop.flipV ? 1 : 0);
  return flipped ? -crop.straighten : crop.straighten;
}
