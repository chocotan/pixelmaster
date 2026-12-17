import type { CropSettings } from '../types/editor';

export interface PixelSize {
  width: number;
  height: number;
}

export interface PixelRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface ImageDisplayRect {
  left: number;
  top: number;
  width: number;
  height: number;
  baseScale: number;
  scale: number;
}

/** 2D affine matrix `[a, c, tx; b, d, ty]` mapping `(x, y)` to `(a*x + c*y + tx, b*x + d*y + ty)`. */
export interface AffineMatrix2D {
  a: number;
  c: number;
  tx: number;
  b: number;
  d: number;
  ty: number;
}

export interface ViewportGeometryInput {
  sourceSize: PixelSize;
  crop: CropSettings;
  viewportCss: PixelSize;
  dpr: number;
  zoom: number;
  pan: { x: number; y: number };
  hasAiRetouch: boolean;
  cropEditing: boolean;
  overscanRatio?: number;
}

export interface ViewportGeometry {
  mode: 'full' | 'roi';
  dpr: number;
  canvasSize: PixelSize;
  uncroppedSize: PixelSize;
  imgRect: ImageDisplayRect;
  visibleRect: PixelRect;
  renderRect: PixelRect;
  outputSize: PixelSize;
  targetDensity: number;
  physicalScale: number;
  matrices: {
    displayToCanvas: AffineMatrix2D;
    canvasToDisplay: AffineMatrix2D;
    canvasToSource: AffineMatrix2D;
    canvasToTexel: AffineMatrix2D;
  };
}

export function clampDpr(dpr: number): number {
  if (!Number.isFinite(dpr) || dpr <= 0) return 1;
  return Math.min(2.5, Math.max(1, dpr));
}

export function applyAffine(m: AffineMatrix2D, x: number, y: number): [number, number] {
  return [m.a * x + m.c * y + m.tx, m.b * x + m.d * y + m.ty];
}

export function composeAffine(outer: AffineMatrix2D, inner: AffineMatrix2D): AffineMatrix2D {
  return {
    a: outer.a * inner.a + outer.c * inner.b,
    c: outer.a * inner.c + outer.c * inner.d,
    tx: outer.a * inner.tx + outer.c * inner.ty + outer.tx,
    b: outer.b * inner.a + outer.d * inner.b,
    d: outer.b * inner.c + outer.d * inner.d,
    ty: outer.b * inner.tx + outer.d * inner.ty + outer.ty,
  };
}

export function invertAffine(m: AffineMatrix2D): AffineMatrix2D {
  const det = m.a * m.d - m.c * m.b;
  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) {
    return { a: 1, c: 0, tx: 0, b: 0, d: 1, ty: 0 };
  }
  const inv = 1 / det;
  return {
    a: m.d * inv,
    c: -m.c * inv,
    tx: (m.c * m.ty - m.d * m.tx) * inv,
    b: -m.b * inv,
    d: m.a * inv,
    ty: (m.b * m.tx - m.a * m.ty) * inv,
  };
}

/** Map cropped/rotated canvas normalized `[0..1]` to uncropped source normalized `[0..1]`. */
export function displayNormToSourceNorm(
  nx: number,
  ny: number,
  sourceSize: PixelSize,
  crop: CropSettings,
): [number, number] {
  const sw = Math.max(1, sourceSize.width);
  const sh = Math.max(1, sourceSize.height);
  const cs = croppedCanvasSize(sourceSize, crop);
  const m = canvasToSourceMatrix(sourceSize, crop, false);
  const [sx, sy] = applyAffine(m, nx * cs.width, ny * cs.height);
  return [Math.min(1, Math.max(0, sx / sw)), Math.min(1, Math.max(0, sy / sh))];
}

/** Map uncropped source normalized `[0..1]` to cropped/rotated canvas normalized `[0..1]` (unclamped). */
export function sourceNormToDisplayNorm(
  sxNorm: number,
  syNorm: number,
  sourceSize: PixelSize,
  crop: CropSettings,
): [number, number] {
  const sw = Math.max(1, sourceSize.width);
  const sh = Math.max(1, sourceSize.height);
  const cs = croppedCanvasSize(sourceSize, crop);
  const inv = invertAffine(canvasToSourceMatrix(sourceSize, crop, false));
  const [cx, cy] = applyAffine(inv, sxNorm * sw, syNorm * sh);
  return [cx / Math.max(1, cs.width), cy / Math.max(1, cs.height)];
}

export function uncroppedCanvasSize(sourceSize: PixelSize, crop: CropSettings): PixelSize {
  const turns = ((crop.quarterTurns % 4) + 4) % 4;
  const width = turns % 2 === 1 ? sourceSize.height : sourceSize.width;
  const height = turns % 2 === 1 ? sourceSize.width : sourceSize.height;
  return { width: Math.max(1, Math.round(width)), height: Math.max(1, Math.round(height)) };
}

export function croppedCanvasSize(sourceSize: PixelSize, crop: CropSettings): PixelSize {
  const turns = ((crop.quarterTurns % 4) + 4) % 4;
  const rotW = turns % 2 === 1 ? sourceSize.height : sourceSize.width;
  const rotH = turns % 2 === 1 ? sourceSize.width : sourceSize.height;
  const rectW = turns % 2 === 1 ? crop.rect.height : crop.rect.width;
  const rectH = turns % 2 === 1 ? crop.rect.width : crop.rect.height;
  return {
    width: Math.max(1, Math.round(rotW * rectW)),
    height: Math.max(1, Math.round(rotH * rectH)),
  };
}

export function computeImageDisplayRect(
  canvasSize: PixelSize,
  viewportCss: PixelSize,
  zoom: number,
  pan: { x: number; y: number },
): ImageDisplayRect {
  const availW = Math.max(1, viewportCss.width - 24);
  const availH = Math.max(1, viewportCss.height - 24);
  const safeW = Math.max(1, canvasSize.width);
  const safeH = Math.max(1, canvasSize.height);
  const baseScale = Math.min(availW / safeW, availH / safeH);
  const safeZoom = Number.isFinite(zoom) && zoom > 0 ? zoom : 1;
  const scale = baseScale * safeZoom;
  const dispW = safeW * scale;
  const dispH = safeH * scale;
  return {
    left: (viewportCss.width - dispW) * 0.5 + pan.x,
    top: (viewportCss.height - dispH) * 0.5 + pan.y,
    width: dispW,
    height: dispH,
    baseScale,
    scale,
  };
}

/**
 * Screen-matched full-frame preview edge purely from viewport physical dimensions and DPR.
 * Never degrades resolution based on inference provider or CPU execution path.
 */
export function computeScreenMatchedEdge(
  viewportCss: PixelSize,
  dpr: number,
  hasAiRetouch: boolean,
  imageSize?: PixelSize,
): number {
  const maxAllowed = hasAiRetouch ? 2048 : 2560;
  if (viewportCss.width <= 0 || viewportCss.height <= 0) return maxAllowed;
  const safeDpr = clampDpr(dpr);
  const displaySize = imageSize
    ? computeImageDisplayRect(imageSize, viewportCss, 1, { x: 0, y: 0 })
    : viewportCss;
  const physicalLongEdge = Math.max(displaySize.width, displaySize.height) * safeDpr;
  const edge = imageSize ? Math.ceil(physicalLongEdge) : Math.ceil(physicalLongEdge * 1.15 / 128) * 128;
  return Math.min(maxAllowed, Math.max(imageSize ? 1 : 1280, edge));
}

export function computeBeforeScreenEdge(viewportCss: PixelSize, dpr: number): number {
  if (viewportCss.width <= 0 || viewportCss.height <= 0) return 2560;
  const safeDpr = clampDpr(dpr);
  const physicalLongEdge = Math.max(viewportCss.width, viewportCss.height) * safeDpr * 1.15;
  const quantized = Math.ceil(physicalLongEdge / 128) * 128;
  return Math.min(2560, Math.max(1536, quantized));
}

export function displayToCanvasMatrix(imgRect: ImageDisplayRect, canvasSize: PixelSize): AffineMatrix2D {
  const invScaleX = canvasSize.width / Math.max(1e-6, imgRect.width);
  const invScaleY = canvasSize.height / Math.max(1e-6, imgRect.height);
  return {
    a: invScaleX,
    c: 0,
    tx: -imgRect.left * invScaleX,
    b: 0,
    d: invScaleY,
    ty: -imgRect.top * invScaleY,
  };
}

export function canvasToDisplayMatrix(imgRect: ImageDisplayRect, canvasSize: PixelSize): AffineMatrix2D {
  const sx = imgRect.width / Math.max(1, canvasSize.width);
  const sy = imgRect.height / Math.max(1, canvasSize.height);
  return {
    a: sx,
    c: 0,
    tx: imgRect.left,
    b: 0,
    d: sy,
    ty: imgRect.top,
  };
}

/**
 * Exact 2D affine matrix from cropped/rotated/flipped canvas coordinates `(cx, cy)`
 * to original uncropped source image pixel coordinates `(sx, sy)`, mirroring `crop.rs`.
 */
export function canvasToSourceMatrix(
  sourceSize: PixelSize,
  crop: CropSettings,
  cropEditing = false,
): AffineMatrix2D {
  const srcW = Math.max(1, sourceSize.width);
  const srcH = Math.max(1, sourceSize.height);
  const canvasSize = cropEditing ? uncroppedCanvasSize(sourceSize, crop) : croppedCanvasSize(sourceSize, crop);
  const mNorm: AffineMatrix2D = {
    a: 1 / canvasSize.width,
    c: 0,
    tx: 0,
    b: 0,
    d: 1 / canvasSize.height,
    ty: 0,
  };
  const mFlip: AffineMatrix2D = {
    a: crop.flipH ? -1 : 1,
    c: 0,
    tx: crop.flipH ? 1 : 0,
    b: 0,
    d: crop.flipV ? -1 : 1,
    ty: crop.flipV ? 1 : 0,
  };
  const turns = ((crop.quarterTurns % 4) + 4) % 4;
  let mTurn: AffineMatrix2D;
  if (turns === 1) {
    mTurn = { a: 0, c: 1, tx: 0, b: -1, d: 0, ty: 1 };
  } else if (turns === 2) {
    mTurn = { a: -1, c: 0, tx: 1, b: 0, d: -1, ty: 1 };
  } else if (turns === 3) {
    mTurn = { a: 0, c: -1, tx: 1, b: 1, d: 0, ty: 0 };
  } else {
    mTurn = { a: 1, c: 0, tx: 0, b: 0, d: 1, ty: 0 };
  }
  const rect = cropEditing ? { x: 0, y: 0, width: 1, height: 1 } : crop.rect;
  const mRectToCentered: AffineMatrix2D = {
    a: rect.width * srcW,
    c: 0,
    tx: (rect.x - 0.5) * srcW,
    b: 0,
    d: rect.height * srcH,
    ty: (rect.y - 0.5) * srcH,
  };
  const angle = (-crop.straighten * Math.PI) / 180;
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  const mStraighten: AffineMatrix2D = {
    a: cos,
    c: -sin,
    tx: srcW * 0.5,
    b: sin,
    d: cos,
    ty: srcH * 0.5,
  };

  return composeAffine(
    mStraighten,
    composeAffine(mRectToCentered, composeAffine(mTurn, composeAffine(mFlip, mNorm))),
  );
}

export function canvasToTexelMatrix(validRect: PixelRect, pixelSize: PixelSize): AffineMatrix2D {
  const sx = pixelSize.width / Math.max(1, validRect.width);
  const sy = pixelSize.height / Math.max(1, validRect.height);
  return {
    a: sx,
    c: 0,
    tx: -validRect.x * sx,
    b: 0,
    d: sy,
    ty: -validRect.y * sy,
  };
}

/** Half-texel pixel-center UV alignment matching WebGL2 `(x + 0.5) / size`. */
export function texelToUv(tx: number, ty: number, pixelSize: PixelSize): [number, number] {
  const w = Math.max(1, pixelSize.width);
  const h = Math.max(1, pixelSize.height);
  const cx = Math.min(w - 1, Math.max(0, tx));
  const cy = Math.min(h - 1, Math.max(0, ty));
  return [(cx + 0.5) / w, (cy + 0.5) / h];
}

export function rectCovers(outer: PixelRect, inner: PixelRect, tolerancePx = 1): boolean {
  if (inner.width <= 0 || inner.height <= 0) return true;
  if (outer.width <= 0 || outer.height <= 0) return false;
  return (
    outer.x <= inner.x + tolerancePx &&
    outer.y <= inner.y + tolerancePx &&
    outer.x + outer.width >= inner.x + inner.width - tolerancePx &&
    outer.y + outer.height >= inner.y + inner.height - tolerancePx
  );
}

function clampBoundedOverscanRect(
  visibleRect: PixelRect,
  canvasSize: PixelSize,
  overscanRatio: number,
  maxEdge: number,
  maxPixels: number,
): PixelRect {
  const visX0 = visibleRect.x;
  const visY0 = visibleRect.y;
  const visX1 = visibleRect.x + visibleRect.width;
  const visY1 = visibleRect.y + visibleRect.height;
  const grid = 32;

  const maxHalfPadX = Math.max(0, Math.floor((maxEdge - visibleRect.width) * 0.5));
  const maxHalfPadY = Math.max(0, Math.floor((maxEdge - visibleRect.height) * 0.5));
  let padX = Math.min(maxHalfPadX, Math.round(visibleRect.width * overscanRatio));
  let padY = Math.min(maxHalfPadY, Math.round(visibleRect.height * overscanRatio));

  // Enforce maxPixels cleanly while guaranteeing visibleRect stays fully inside renderRect.
  const estW = Math.min(canvasSize.width, visibleRect.width + padX * 2);
  const estH = Math.min(canvasSize.height, visibleRect.height + padY * 2);
  if (estW * estH > maxPixels) {
    const budget = Math.max(visibleRect.width * visibleRect.height, maxPixels);
    const excessRatio = Math.sqrt(budget / Math.max(1, estW * estH));
    padX = Math.max(0, Math.floor(padX * excessRatio));
    padY = Math.max(0, Math.floor(padY * excessRatio));
  }

  let rx0 = Math.max(0, Math.floor((visX0 - padX) / grid) * grid);
  let ry0 = Math.max(0, Math.floor((visY0 - padY) / grid) * grid);
  let rx1 = Math.min(canvasSize.width, Math.ceil((visX1 + padX) / grid) * grid);
  let ry1 = Math.min(canvasSize.height, Math.ceil((visY1 + padY) / grid) * grid);

  if (rx1 - rx0 > maxEdge) {
    const excess = rx1 - rx0 - maxEdge;
    const trimLeft = Math.min(Math.max(0, visX0 - rx0), Math.ceil(excess * 0.5));
    rx0 += trimLeft;
    const rem = rx1 - rx0 - maxEdge;
    if (rem > 0) {
      rx1 = Math.max(visX1, rx1 - rem);
    }
    if (rx1 - rx0 > maxEdge) {
      rx0 = Math.min(visX0, rx1 - maxEdge);
    }
  }
  if (ry1 - ry0 > maxEdge) {
    const excess = ry1 - ry0 - maxEdge;
    const trimTop = Math.min(Math.max(0, visY0 - ry0), Math.ceil(excess * 0.5));
    ry0 += trimTop;
    const rem = ry1 - ry0 - maxEdge;
    if (rem > 0) {
      ry1 = Math.max(visY1, ry1 - rem);
    }
    if (ry1 - ry0 > maxEdge) {
      ry0 = Math.min(visY0, ry1 - maxEdge);
    }
  }

  // Final area check if rounding to 32px grid slightly pushed area over maxPixels.
  while ((rx1 - rx0) * (ry1 - ry0) > maxPixels) {
    const canTrimL = rx0 < visX0;
    const canTrimR = rx1 > visX1;
    const canTrimT = ry0 < visY0;
    const canTrimB = ry1 > visY1;
    if (!canTrimL && !canTrimR && !canTrimT && !canTrimB) break;
    if (canTrimL) rx0 = Math.min(visX0, rx0 + grid);
    if (canTrimR) rx1 = Math.max(visX1, rx1 - grid);
    if (canTrimT) ry0 = Math.min(visY0, ry0 + grid);
    if (canTrimB) ry1 = Math.max(visY1, ry1 - grid);
  }

  return {
    x: rx0,
    y: ry0,
    width: Math.max(1, rx1 - rx0),
    height: Math.max(1, ry1 - ry0),
  };
}

/**
 * Pure camera/crop/DPR -> physical pixel geometry transforms.
 * Produces `croppedCanvasSize`, `visibleRect`, bounded overscan `renderRect`,
 * screen-matched `outputSize`, `targetDensity`, and affine coordinate matrices.
 */
export function computeViewportGeometry(input: ViewportGeometryInput): ViewportGeometry {
  const safeDpr = clampDpr(input.dpr);
  const uncroppedSize = uncroppedCanvasSize(input.sourceSize, input.crop);
  const canvasSize = input.cropEditing ? uncroppedSize : croppedCanvasSize(input.sourceSize, input.crop);
  const imgRect = computeImageDisplayRect(canvasSize, input.viewportCss, input.zoom, input.pan);
  const cssScale = Math.max(1e-6, imgRect.scale);
  const physicalScale = cssScale * safeDpr;

  const vx0 = Math.max(0, Math.min(canvasSize.width, Math.floor((0 - imgRect.left) / cssScale)));
  const vy0 = Math.max(0, Math.min(canvasSize.height, Math.floor((0 - imgRect.top) / cssScale)));
  const vx1 = Math.max(vx0, Math.min(canvasSize.width, Math.ceil((input.viewportCss.width - imgRect.left) / cssScale)));
  const vy1 = Math.max(vy0, Math.min(canvasSize.height, Math.ceil((input.viewportCss.height - imgRect.top) / cssScale)));
  const visibleRect: PixelRect = {
    x: vx0,
    y: vy0,
    width: Math.max(0, vx1 - vx0),
    height: Math.max(0, vy1 - vy0),
  };

  const fullCap = input.hasAiRetouch ? 2048 : 2560;
  const fullMaxEdge = computeScreenMatchedEdge(input.viewportCss, safeDpr, input.hasAiRetouch, canvasSize);
  const maxFullScale = Math.min(1, fullCap / Math.max(canvasSize.width, canvasSize.height));
  const targetScale = Math.min(1, physicalScale);
  const maxRoiOutputEdge = input.hasAiRetouch ? 2560 : 4096;
  const maxRoiOutputPixels = input.hasAiRetouch ? 2560 * 2560 : 25_165_824;
  const overscanRatio = Math.max(0, Math.min(0.5, input.overscanRatio ?? 0.2));

  const isSubRegion =
    visibleRect.width < canvasSize.width || visibleRect.height < canvasSize.height;
  const compactNativeAiRoi =
    input.hasAiRetouch &&
    targetScale >= 0.999 &&
    visibleRect.width <= 1536 &&
    visibleRect.height <= 1536;
  const maxRectEdge = compactNativeAiRoi
    ? 1536
    : Math.min(
        Math.max(canvasSize.width, canvasSize.height),
        Math.max(1, Math.floor(maxRoiOutputEdge / Math.max(1e-6, targetScale))),
      );
  const maxRectPixels = compactNativeAiRoi
    ? 1536 * 1536
    : Math.min(
        canvasSize.width * canvasSize.height,
        Math.max(1, Math.floor(maxRoiOutputPixels / Math.max(1e-6, targetScale * targetScale))),
      );

  const needsHighResRoi =
    !input.cropEditing &&
    input.zoom > 1.05 &&
    visibleRect.width > 0 &&
    visibleRect.height > 0 &&
    isSubRegion &&
    targetScale > maxFullScale * 1.02;

  let mode: 'full' | 'roi' = 'full';
  let renderRect: PixelRect = { x: 0, y: 0, width: canvasSize.width, height: canvasSize.height };
  let outputSize: PixelSize;

  if (needsHighResRoi) {
    mode = 'roi';
    renderRect = clampBoundedOverscanRect(visibleRect, canvasSize, overscanRatio, maxRectEdge, maxRectPixels);
    let desiredScale = Math.min(
      1,
      physicalScale,
      maxRoiOutputEdge / Math.max(renderRect.width, renderRect.height),
    );
    const estOutPixels = renderRect.width * renderRect.height * desiredScale * desiredScale;
    if (estOutPixels > maxRoiOutputPixels) {
      desiredScale *= Math.sqrt(maxRoiOutputPixels / estOutPixels);
    }
    outputSize = {
      width: Math.max(64, Math.min(renderRect.width, Math.round(renderRect.width * desiredScale))),
      height: Math.max(64, Math.min(renderRect.height, Math.round(renderRect.height * desiredScale))),
    };
  } else {
    const zoomedEdge = Math.ceil(Math.max(imgRect.width, imgRect.height) * safeDpr);
    const edge = Math.min(fullCap, Math.max(fullMaxEdge, zoomedEdge));
    const scale = Math.min(1, edge / Math.max(canvasSize.width, canvasSize.height));
    outputSize = {
      width: Math.max(1, Math.round(canvasSize.width * scale)),
      height: Math.max(1, Math.round(canvasSize.height * scale)),
    };
  }

  const targetDensity = Math.min(
    outputSize.width / Math.max(1, renderRect.width),
    outputSize.height / Math.max(1, renderRect.height),
  );

  return {
    mode,
    dpr: safeDpr,
    canvasSize,
    uncroppedSize,
    imgRect,
    visibleRect,
    renderRect,
    outputSize,
    targetDensity,
    physicalScale,
    matrices: {
      displayToCanvas: displayToCanvasMatrix(imgRect, canvasSize),
      canvasToDisplay: canvasToDisplayMatrix(imgRect, canvasSize),
      canvasToSource: canvasToSourceMatrix(input.sourceSize, input.crop, input.cropEditing),
      canvasToTexel: canvasToTexelMatrix(renderRect, outputSize),
    },
  };
}
