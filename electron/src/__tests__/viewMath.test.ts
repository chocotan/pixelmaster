import { describe, expect, it } from 'vitest';
import type { CropSettings } from '../types/editor';
import { aspectRatioValue, constrainCrop, fitCropToAspect, sourceRectToDisplayRect } from '../state/cropMath';
import {
  applyAffine,
  canvasToDisplayMatrix,
  canvasToSourceMatrix,
  canvasToTexelMatrix,
  clampDpr,
  computeScreenMatchedEdge,
  computeViewportGeometry,
  croppedCanvasSize,
  displayToCanvasMatrix,
  rectCovers,
  texelToUv,
  uncroppedCanvasSize,
} from '../viewport/viewMath';

const NO_CROP: CropSettings = {
  rect: { x: 0, y: 0, width: 1, height: 1 },
  aspect: { kind: 'free' },
  quarterTurns: 0,
  straighten: 0,
  flipH: false,
  flipV: false,
};

describe('viewMath viewport transforms & DPR=2 overscan calculation', () => {
  it('computes cropped/uncropped dimensions accurately across quarterTurns', () => {
    const src = { width: 6000, height: 4000 };
    const crop90: CropSettings = {
      ...NO_CROP,
      rect: { x: 0.1, y: 0.2, width: 0.5, height: 0.25 },
      quarterTurns: 1,
    };
    expect(uncroppedCanvasSize(src, crop90)).toEqual({ width: 4000, height: 6000 });
    expect(croppedCanvasSize(src, crop90)).toEqual({ width: 1000, height: 3000 });
  });

  it('keeps fixed crop overlay ratios exact on non-square images after turns, flips, viewport resize and DPR changes', () => {
    for (const sourceSize of [{ width: 4688, height: 7032 }, { width: 6000, height: 4000 }]) {
      for (const quarterTurns of [0, 1, 2, 3]) {
        for (const flipH of [false, true]) {
          for (const flipV of [false, true]) {
            for (const aspect of [{ kind: 'square' }, { kind: 'sixteenNine' }, { kind: 'custom', width: 25, height: 35 }] as const) {
              const crop = fitCropToAspect({ ...NO_CROP, quarterTurns, flipH, flipV, straighten: 11.3 }, aspect, sourceSize.width, sourceSize.height);
              const rect = sourceRectToDisplayRect(crop.rect, quarterTurns, flipH, flipV);
              for (const dpr of [1, 1.25, 2]) {
                for (const viewportCss of [{ width: 1200, height: 800 }, { width: 800, height: 1100 }]) {
                  const geom = computeViewportGeometry({
                    sourceSize, crop, viewportCss, dpr, zoom: 1.3, pan: { x: 21, y: -15 },
                    hasAiRetouch: false, cropEditing: true,
                  });
                  const overlayRatio = rect.width * geom.imgRect.width / (rect.height * geom.imgRect.height);
                  expect(overlayRatio).toBeCloseTo(aspectRatioValue(aspect, sourceSize.width, sourceSize.height, quarterTurns)!, 10);
                  const nativeSize = croppedCanvasSize(sourceSize, crop);
                  expect(Math.abs(rect.width * geom.canvasSize.width - nativeSize.width)).toBeLessThanOrEqual(0.5);
                  expect(Math.abs(rect.height * geom.canvasSize.height - nativeSize.height)).toBeLessThanOrEqual(0.5);
                }
              }
            }
          }
        }
      }
    }
  });

  it('matches the backend straightened full-source preview and selected native crop mapping', () => {
    const sourceSize = { width: 4688, height: 7032 };
    for (const quarterTurns of [0, 1, 2, 3]) {
      for (const flipH of [false, true]) {
        for (const flipV of [false, true]) {
          for (const straighten of [-23, 17]) {
            const crop = constrainCrop({
              ...NO_CROP, quarterTurns, flipH, flipV, straighten,
              rect: { x: 0.14, y: 0.2, width: 0.55, height: 0.6 },
              aspect: { kind: 'custom', width: 25, height: 35 },
            }, sourceSize.width, sourceSize.height);
            const rect = sourceRectToDisplayRect(crop.rect, quarterTurns, flipH, flipV);
            const uncroppedSize = uncroppedCanvasSize(sourceSize, crop);
            const nativeSize = croppedCanvasSize(sourceSize, crop);
            const nativeMatrix = canvasToSourceMatrix(sourceSize, crop);
            const uncroppedMatrix = canvasToSourceMatrix(sourceSize, crop, true);
            for (const [u, v] of [[0, 0], [1, 0], [1, 1], [0, 1], [0.3, 0.7]]) {
              const actual = applyAffine(uncroppedMatrix,
                (rect.x + u * rect.width) * uncroppedSize.width,
                (rect.y + v * rect.height) * uncroppedSize.height);
              const expected = applyAffine(nativeMatrix, u * nativeSize.width, v * nativeSize.height);
              expect(actual[0]).toBeCloseTo(expected[0], 8);
              expect(actual[1]).toBeCloseTo(expected[1], 8);
            }
          }
        }
      }
    }
  });

  it('retains portrait logical canvas dimensions when a zoomed viewport renders a landscape ROI texture', () => {
    const geom = computeViewportGeometry({
      sourceSize: { width: 4688, height: 7032 }, crop: NO_CROP,
      viewportCss: { width: 1200, height: 800 }, dpr: 2,
      zoom: 4, pan: { x: 87, y: -43 }, hasAiRetouch: false, cropEditing: false,
    });
    expect(geom.mode).toBe('roi');
    expect(geom.canvasSize).toEqual({ width: 4688, height: 7032 });
    expect(geom.imgRect.width / geom.imgRect.height).toBeCloseTo(2 / 3, 10);
    expect(geom.outputSize.width).toBeGreaterThan(geom.outputSize.height);
    const topLeft = applyAffine(geom.matrices.canvasToTexel, geom.renderRect.x, geom.renderRect.y);
    const bottomRight = applyAffine(geom.matrices.canvasToTexel, geom.renderRect.x + geom.renderRect.width, geom.renderRect.y + geom.renderRect.height);
    expect(topLeft[0]).toBeCloseTo(0, 8);
    expect(topLeft[1]).toBeCloseTo(0, 8);
    expect(bottomRight[0]).toBeCloseTo(geom.outputSize.width, 8);
    expect(bottomRight[1]).toBeCloseTo(geom.outputSize.height, 8);
  });

  it('produces exact inverse display<->canvas matrices, canvas->source, and half-texel UVs', () => {
    const geom = computeViewportGeometry({
      sourceSize: { width: 4000, height: 3000 },
      crop: NO_CROP,
      viewportCss: { width: 1200, height: 900 },
      dpr: 2,
      zoom: 2,
      pan: { x: 40, y: -30 },
      hasAiRetouch: false,
      cropEditing: false,
    });

    const mD2C = displayToCanvasMatrix(geom.imgRect, geom.canvasSize);
    const mC2D = canvasToDisplayMatrix(geom.imgRect, geom.canvasSize);
    const [cx, cy] = applyAffine(mD2C, 600, 450);
    const [dx, dy] = applyAffine(mC2D, cx, cy);
    expect(dx).toBeCloseTo(600, 4);
    expect(dy).toBeCloseTo(450, 4);

    const mC2S = canvasToSourceMatrix({ width: 4000, height: 3000 }, { ...NO_CROP, flipH: true });
    const [sx0, sy0] = applyAffine(mC2S, 0, 0);
    expect(sx0).toBeCloseTo(4000, 3);
    expect(sy0).toBeCloseTo(0, 3);

    const mC2T = canvasToTexelMatrix({ x: 100, y: 200, width: 800, height: 400 }, { width: 400, height: 200 });
    expect(applyAffine(mC2T, 100, 200)).toEqual([0, 0]);
    expect(applyAffine(mC2T, 900, 600)).toEqual([400, 200]);

    // Half-texel pixel-center alignment: (x + 0.5) / size
    expect(texelToUv(0, 0, { width: 4, height: 8 })).toEqual([0.125, 0.0625]);
    expect(texelToUv(3, 7, { width: 4, height: 8 })).toEqual([0.875, 0.9375]);
  });

  it('computes bounded DPR=2 pan overscan renderRect covering visibleRect strictly without exceeding bounds', () => {
    const geom = computeViewportGeometry({
      sourceSize: { width: 6000, height: 4000 },
      crop: NO_CROP,
      viewportCss: { width: 1200, height: 800 },
      dpr: 2,
      zoom: 2.5,
      pan: { x: 120, y: -90 },
      hasAiRetouch: false,
      cropEditing: false,
      overscanRatio: 0.25,
    });

    expect(geom.mode).toBe('roi');
    expect(clampDpr(2)).toBe(2);
    // renderRect must completely cover visibleRect with bounded overscan
    expect(rectCovers(geom.renderRect, geom.visibleRect, 0)).toBe(true);
    expect(geom.renderRect.width).toBeGreaterThan(geom.visibleRect.width);
    expect(geom.renderRect.height).toBeGreaterThan(geom.visibleRect.height);
    // Strictly bounded within cropped canvas extent and native output caps
    expect(geom.renderRect.x).toBeGreaterThanOrEqual(0);
    expect(geom.renderRect.y).toBeGreaterThanOrEqual(0);
    expect(geom.renderRect.x + geom.renderRect.width).toBeLessThanOrEqual(geom.canvasSize.width);
    expect(geom.renderRect.y + geom.renderRect.height).toBeLessThanOrEqual(geom.canvasSize.height);
    expect(Math.max(geom.outputSize.width, geom.outputSize.height)).toBeLessThanOrEqual(4096);

    // AI retouch ROI caps renderRect cleanly to 1536 matching Rust engine contract
    const aiGeom = computeViewportGeometry({
      sourceSize: { width: 6000, height: 4000 },
      crop: NO_CROP,
      viewportCss: { width: 1200, height: 800 },
      dpr: 2,
      zoom: 4.5,
      pan: { x: 0, y: 0 },
      hasAiRetouch: true,
      cropEditing: false,
    });
    expect(aiGeom.mode).toBe('roi');
    expect(aiGeom.renderRect.width).toBeLessThanOrEqual(1536);
    expect(aiGeom.renderRect.height).toBeLessThanOrEqual(1536);
    expect(rectCovers(aiGeom.renderRect, aiGeom.visibleRect, 0)).toBe(true);
  });

  it('sizes portrait previews from the image physical pixels rather than empty viewport margins', () => {
    const input = {
      sourceSize: { width: 4000, height: 6000 }, crop: NO_CROP,
      viewportCss: { width: 1800, height: 800 }, dpr: 1,
      zoom: 1, pan: { x: 0, y: 0 }, hasAiRetouch: false, cropEditing: false,
    };
    const first = computeViewportGeometry(input);
    const wider = computeViewportGeometry({ ...input, viewportCss: { width: 2400, height: 800 } });
    expect(first.mode).toBe('full');
    expect(first.outputSize).toEqual({ width: 517, height: 776 });
    expect(wider.outputSize).toEqual(first.outputSize);
    expect(first.outputSize.height).toBeGreaterThanOrEqual(first.imgRect.height);
    const retina = computeViewportGeometry({ ...input, dpr: 2 });
    expect(retina.outputSize.height).toBe(1552);
    expect(retina.outputSize.height).toBeGreaterThanOrEqual(retina.imgRect.height * 2);
    const zoomed = computeViewportGeometry({ ...input, hasAiRetouch: true, zoom: 2 });
    expect(zoomed.mode).toBe('full');
    expect(zoomed.outputSize.height).toBeGreaterThanOrEqual(zoomed.imgRect.height);
    expect(zoomed.outputSize.height).toBe(1552);
    const small = computeViewportGeometry({ ...input, sourceSize: { width: 200, height: 300 } });
    expect(small.outputSize).toEqual({ width: 200, height: 300 });
  });

  it('retains the existing conservative fallback when image dimensions are unavailable', () => {
    expect(computeScreenMatchedEdge({ width: 1440, height: 900 }, 2, false)).toBe(2560);
    expect(computeScreenMatchedEdge({ width: 1440, height: 900 }, 2, true)).toBe(2048);
    expect(computeScreenMatchedEdge({ width: 1024, height: 768 }, 1, false)).toBe(1280);
  });
});
