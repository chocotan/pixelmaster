// Pure WebGL2 preview renderer extracted from CanvasViewport.tsx
import { FRAG_SRC, VERT_SRC } from './webglShaders';

export interface LiveGpuColorDelta {
  baseExposure: number;
  liveExposure: number;
  brightness: number;
  baseContrast: number;
  liveContrast: number;
  highlights: number;
  shadows: number;
  whites: number;
  blacks: number;
  wbGains: [number, number, number];
  baseVibrance: number;
  liveVibrance: number;
  baseSaturation: number;
  liveSaturation: number;
  vignette: number;
}

export interface LiveGpuWarpGrid {
  width: number;
  height: number;
  data: Float32Array;
  /** Optional monotonic version so in-place Float32Array mutations trigger zero-GC GPU re-upload. */
  version?: number;
}

export interface LiveGpuBlend {
  frame0: { width: number; height: number; rgba: Uint8Array };
  frame100: { width: number; height: number; rgba: Uint8Array };
  t: number;
}

export interface LiveGpuCropPreview {
  /** Normalized [x, y, width, height] in the uncropped display texture space. */
  rect: [number, number, number, number];
  /** Display-space clockwise straighten angle in radians. */
  straightenRad: number;
  /** Aspect ratio (width / height) of the uncropped display texture. */
  srcAspect: number;
}

export interface LiveGpuPreview {
  colorDelta?: LiveGpuColorDelta | null;
  warpGrid?: LiveGpuWarpGrid | null;
  /** Optional pre-warp RGBA base frame used by manual Liquify so multi-stroke GPU preview never double-warps. */
  warpBase?: { width: number; height: number; rgba: Uint8Array } | null;
  blend?: LiveGpuBlend | null;
}


export interface GlTexSlot {
  tex: WebGLTexture;
  w: number;
  h: number;
  lastRef: Uint8Array | null;
  lastVersion?: number;
}

interface GlWarpSlot {
  tex: WebGLTexture;
  w: number;
  h: number;
  lastRef: Float32Array | null;
  lastVersion?: number;
}

export interface GlState {
  gl: WebGL2RenderingContext;
  program: WebGLProgram;
  vao: WebGLVertexArrayObject;
  after: GlTexSlot;
  before: GlTexSlot;
  region: GlTexSlot;
  tileSlots: Map<string, GlTexSlot>;
  beforeRegion: GlTexSlot;
  overlay: GlTexSlot;
  warpGrid: GlWarpSlot;
  blend0: GlTexSlot;
  blend100: GlTexSlot;
  uViewportCss: WebGLUniformLocation | null;
  uImgRectCss: WebGLUniformLocation | null;
  uBgColor: WebGLUniformLocation | null;
  uCompareMode: WebGLUniformLocation | null;
  uSplitPos: WebGLUniformLocation | null;
  uHasBefore: WebGLUniformLocation | null;
  uHasRegion: WebGLUniformLocation | null;
  uRegionRect: WebGLUniformLocation | null;
  uHasBeforeRegion: WebGLUniformLocation | null;
  uBeforeRegionRect: WebGLUniformLocation | null;
  uHasOverlay: WebGLUniformLocation | null;
  uHasWarp: WebGLUniformLocation | null;
  uWarpSize: WebGLUniformLocation | null;
  uHasBlend: WebGLUniformLocation | null;
  uBlendT: WebGLUniformLocation | null;
  uHasColorDelta: WebGLUniformLocation | null;
  uCd0: WebGLUniformLocation | null;
  uCd1: WebGLUniformLocation | null;
  uExpCon: WebGLUniformLocation | null;
  uWbGains: WebGLUniformLocation | null;
  uVibSat: WebGLUniformLocation | null;
  uHasCropPreview: WebGLUniformLocation | null;
  uCropPreviewRect: WebGLUniformLocation | null;
  uCropPreviewRot: WebGLUniformLocation | null;
}

function createGlWarpTex(gl: WebGL2RenderingContext, unit: number): GlWarpSlot {
  const tex = gl.createTexture()!;
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  const zero = new Float32Array([0, 0]);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG32F, 1, 1, 0, gl.RG, gl.FLOAT, zero);
  return { tex, w: 1, h: 1, lastRef: null };
}

export function uploadWarpSlot(
  gl: WebGL2RenderingContext,
  unit: number,
  slot: GlWarpSlot,
  width: number,
  height: number,
  data: Float32Array,
  version?: number,
) {
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, slot.tex);
  if (
    slot.lastRef === data &&
    slot.w === width &&
    slot.h === height &&
    (version === undefined || slot.lastVersion === version)
  ) {
    return;
  }
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
  if (slot.w === width && slot.h === height) {
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RG, gl.FLOAT, data);
  } else {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG32F, width, height, 0, gl.RG, gl.FLOAT, data);
    slot.w = width;
    slot.h = height;
  }
  slot.lastRef = data;
  slot.lastVersion = version;
}

export function createGlTex(gl: WebGL2RenderingContext, unit: number): GlTexSlot {
  const tex = gl.createTexture()!;
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  const black = new Uint8Array([0, 0, 0, 255]);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, black);
  return { tex, w: 1, h: 1, lastRef: null };
}

export function uploadSlot(
  gl: WebGL2RenderingContext,
  unit: number,
  slot: GlTexSlot,
  width: number,
  height: number,
  rgba: Uint8Array,
  magFilter: number,
  version?: number,
) {
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, slot.tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, magFilter);
  if (
    slot.lastRef === rgba &&
    slot.w === width &&
    slot.h === height &&
    (version === undefined || slot.lastVersion === version)
  ) {
    return;
  }
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
  if (slot.w === width && slot.h === height) {
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
  } else {
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA,
      width,
      height,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      rgba,
    );
    slot.w = width;
    slot.h = height;
  }
  slot.lastRef = rgba;
  slot.lastVersion = version;
}

export function initWebGl2(canvas: HTMLCanvasElement): GlState | null {
  const gl = canvas.getContext('webgl2', {
    alpha: false,
    antialias: false,
    depth: false,
    stencil: false,
    preserveDrawingBuffer: false,
    powerPreference: 'high-performance',
  });
  if (!gl) return null;

  const compile = (type: number, src: string) => {
    const sh = gl.createShader(type);
    if (!sh) return null;
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      gl.deleteShader(sh);
      return null;
    }
    return sh;
  };
  const vs = compile(gl.VERTEX_SHADER, VERT_SRC);
  const fs = compile(gl.FRAGMENT_SHADER, FRAG_SRC);
  if (!vs || !fs) return null;

  const program = gl.createProgram()!;
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    gl.deleteProgram(program);
    return null;
  }

  gl.useProgram(program);
  const vao = gl.createVertexArray()!;
  gl.bindVertexArray(vao);

  const after = createGlTex(gl, 0);
  const before = createGlTex(gl, 1);
  const region = createGlTex(gl, 2);
  const beforeRegion = createGlTex(gl, 4);
  const overlay = createGlTex(gl, 3);
  const warpGrid = createGlWarpTex(gl, 5);
  const blend0 = createGlTex(gl, 6);
  const blend100 = createGlTex(gl, 7);

  gl.uniform1i(gl.getUniformLocation(program, 'u_after'), 0);
  gl.uniform1i(gl.getUniformLocation(program, 'u_before'), 1);
  gl.uniform1i(gl.getUniformLocation(program, 'u_region'), 2);
  gl.uniform1i(gl.getUniformLocation(program, 'u_beforeRegion'), 4);
  gl.uniform1i(gl.getUniformLocation(program, 'u_overlay'), 3);
  gl.uniform1i(gl.getUniformLocation(program, 'u_warpGrid'), 5);
  gl.uniform1i(gl.getUniformLocation(program, 'u_blend0'), 6);
  gl.uniform1i(gl.getUniformLocation(program, 'u_blend100'), 7);

  return {
    gl,
    program,
    vao,
    after,
    before,
    region,
    tileSlots: new Map(),
    beforeRegion,
    overlay,
    warpGrid,
    blend0,
    blend100,
    uViewportCss: gl.getUniformLocation(program, 'u_viewportCss'),
    uImgRectCss: gl.getUniformLocation(program, 'u_imgRectCss'),
    uBgColor: gl.getUniformLocation(program, 'u_bgColor'),
    uCompareMode: gl.getUniformLocation(program, 'u_compareMode'),
    uSplitPos: gl.getUniformLocation(program, 'u_splitPos'),
    uHasBefore: gl.getUniformLocation(program, 'u_hasBefore'),
    uHasRegion: gl.getUniformLocation(program, 'u_hasRegion'),
    uRegionRect: gl.getUniformLocation(program, 'u_regionRect'),
    uHasBeforeRegion: gl.getUniformLocation(program, 'u_hasBeforeRegion'),
    uBeforeRegionRect: gl.getUniformLocation(program, 'u_beforeRegionRect'),
    uHasOverlay: gl.getUniformLocation(program, 'u_hasOverlay'),
    uHasWarp: gl.getUniformLocation(program, 'u_hasWarp'),
    uWarpSize: gl.getUniformLocation(program, 'u_warpSize'),
    uHasBlend: gl.getUniformLocation(program, 'u_hasBlend'),
    uBlendT: gl.getUniformLocation(program, 'u_blendT'),
    uHasColorDelta: gl.getUniformLocation(program, 'u_hasColorDelta'),
    uCd0: gl.getUniformLocation(program, 'u_cd0'),
    uCd1: gl.getUniformLocation(program, 'u_cd1'),
    uExpCon: gl.getUniformLocation(program, 'u_expCon'),
    uWbGains: gl.getUniformLocation(program, 'u_wbGains'),
    uVibSat: gl.getUniformLocation(program, 'u_vibSat'),
    uHasCropPreview: gl.getUniformLocation(program, 'u_hasCropPreview'),
    uCropPreviewRect: gl.getUniformLocation(program, 'u_cropPreviewRect'),
    uCropPreviewRot: gl.getUniformLocation(program, 'u_cropPreviewRot'),
  };
}

export const LIQUIFY_MODES = [
  { id: 'push', label: '推拉' },
  { id: 'pushLeft', label: '向左推' },
  { id: 'reconstruct', label: '重建' },
  { id: 'twirl', label: '旋转' },
  { id: 'pucker', label: '缩小' },
  { id: 'bloat', label: '放大' },
  { id: 'freeze', label: '冻结' },
  { id: 'thaw', label: '解冻' },
] as const;


export interface DrawViewportOptions {
  canvas: HTMLCanvasElement;
  glStateRef: { current: GlState | null };
  glFailedRef: { current: boolean };
  primaryFrame: { width: number; height: number; rgba: Uint8Array };
  afterFrame: { width: number; height: number; rgba: Uint8Array } | null;
  beforeFrame: { width: number; height: number; rgba: Uint8Array } | null;
  regionTiles: Array<{
    originX: number;
    originY: number;
    width: number;
    height: number;
    fullWidth: number;
    fullHeight: number;
    rgba: Uint8Array;
  }>;
  beforeRegionFrame: {
    originX: number;
    originY: number;
    width: number;
    height: number;
    fullWidth: number;
    fullHeight: number;
    rgba: Uint8Array;
  } | null;
  overlayFrame: { width: number; height: number; rgba: Uint8Array } | null;
  liveGpuPreview?: LiveGpuPreview | null;
  cropPreview?: LiveGpuCropPreview | null;
  compareMode: 'none' | 'before' | 'split';
  splitPos: number;
  containerSize: { width: number; height: number } | null;
  computedImgRect: { left: number; top: number; width: number; height: number } | null;
  photoExtent: { width: number; height: number } | null;
  zoom: number;
}

export function drawViewportCanvas(opts: DrawViewportOptions): void {
  const {
    canvas,
    glStateRef,
    glFailedRef,
    primaryFrame,
    afterFrame,
    beforeFrame,
    regionTiles,
    beforeRegionFrame,
    overlayFrame,
    liveGpuPreview,
    cropPreview = null,
    compareMode,
    splitPos,
    containerSize,
    computedImgRect,
    photoExtent,
    zoom,
  } = opts;
  const { width, height, rgba } = primaryFrame;
  if (rgba.length !== width * height * 4) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  const viewW = containerSize ? containerSize.width : width;
  const viewH = containerSize ? containerSize.height : height;
  const targetW = Math.max(1, Math.round(viewW * dpr));
  const targetH = Math.max(1, Math.round(viewH * dpr));
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  const imgRect = computedImgRect ?? { left: 0, top: 0, width: viewW, height: viewH };

  if (!glStateRef.current && !glFailedRef.current) {
    const init = initWebGl2(canvas);
    if (init) {
      glStateRef.current = init;
    } else {
      glFailedRef.current = true;
    }
  }

  const st = glStateRef.current;
  if (st) {
    const { gl } = st;
    const magFilter = zoom >= 4 ? gl.NEAREST : gl.LINEAR;
    gl.viewport(0, 0, targetW, targetH);
    gl.useProgram(st.program);
    gl.bindVertexArray(st.vao);

    const warpBase = liveGpuPreview?.warpBase ?? null;
    const useWarpBase = Boolean(
      warpBase &&
        liveGpuPreview?.warpGrid &&
        warpBase.rgba.length === warpBase.width * warpBase.height * 4,
    );
    if (useWarpBase && warpBase) {
      uploadSlot(gl, 0, st.after, warpBase.width, warpBase.height, warpBase.rgba, magFilter);
    } else if (afterFrame && afterFrame.rgba.length === afterFrame.width * afterFrame.height * 4) {
      uploadSlot(gl, 0, st.after, afterFrame.width, afterFrame.height, afterFrame.rgba, magFilter);
    } else {
      uploadSlot(gl, 0, st.after, width, height, rgba, magFilter);
    }

    const hasBefore = Boolean(
      beforeFrame && beforeFrame.rgba.length === beforeFrame.width * beforeFrame.height * 4,
    );
    if (hasBefore && beforeFrame) {
      uploadSlot(gl, 1, st.before, beforeFrame.width, beforeFrame.height, beforeFrame.rgba, magFilter);
    }

    const extentRef = photoExtent && photoExtent.width > 0 && photoExtent.height > 0 ? photoExtent : null;

    const hasBeforeRegion = Boolean(
      beforeRegionFrame &&
        compareMode !== 'none' &&
        beforeRegionFrame.fullWidth > 0 &&
        beforeRegionFrame.fullHeight > 0 &&
        (!extentRef ||
          (beforeRegionFrame.fullWidth === extentRef.width &&
            beforeRegionFrame.fullHeight === extentRef.height)) &&
        beforeRegionFrame.rgba.length === beforeRegionFrame.width * beforeRegionFrame.height * 4,
    );
    if (hasBeforeRegion && beforeRegionFrame) {
      uploadSlot(
        gl,
        4,
        st.beforeRegion,
        beforeRegionFrame.width,
        beforeRegionFrame.height,
        beforeRegionFrame.rgba,
        magFilter,
      );
      gl.uniform4f(
        st.uBeforeRegionRect,
        beforeRegionFrame.originX / beforeRegionFrame.fullWidth,
        beforeRegionFrame.originY / beforeRegionFrame.fullHeight,
        beforeRegionFrame.width / beforeRegionFrame.fullWidth,
        beforeRegionFrame.height / beforeRegionFrame.fullHeight,
      );
    }

    const hasOverlay = Boolean(
      overlayFrame && overlayFrame.rgba.length === overlayFrame.width * overlayFrame.height * 4,
    );
    if (hasOverlay && overlayFrame) {
      uploadSlot(
        gl,
        3,
        st.overlay,
        overlayFrame.width,
        overlayFrame.height,
        overlayFrame.rgba,
        gl.LINEAR,
        (overlayFrame as { version?: number }).version,
      );
    }

    const warp = liveGpuPreview?.warpGrid ?? null;
    const hasWarp = Boolean(
      warp && warp.width > 0 && warp.height > 0 && warp.data.length === warp.width * warp.height * 2,
    );
    if (hasWarp && warp) {
      uploadWarpSlot(gl, 5, st.warpGrid, warp.width, warp.height, warp.data, warp.version);
      gl.uniform2i(st.uWarpSize, warp.width, warp.height);
    }
    gl.uniform1i(st.uHasWarp, hasWarp ? 1 : 0);

    const blend = liveGpuPreview?.blend ?? null;
    const hasBlend = Boolean(
      blend &&
        blend.frame0.rgba.length === blend.frame0.width * blend.frame0.height * 4 &&
        blend.frame100.rgba.length === blend.frame100.width * blend.frame100.height * 4,
    );
    if (hasBlend && blend) {
      uploadSlot(gl, 6, st.blend0, blend.frame0.width, blend.frame0.height, blend.frame0.rgba, magFilter);
      uploadSlot(gl, 7, st.blend100, blend.frame100.width, blend.frame100.height, blend.frame100.rgba, magFilter);
      gl.uniform1f(st.uBlendT, blend.t);
    }
    gl.uniform1i(st.uHasBlend, hasBlend ? 1 : 0);

    const cd = liveGpuPreview?.colorDelta ?? null;
    const hasColorDelta = Boolean(
      cd &&
        (Math.abs(cd.liveExposure - cd.baseExposure) > 1e-4 ||
          Math.abs(cd.brightness) > 1e-4 ||
          Math.abs(cd.liveContrast - cd.baseContrast) > 1e-4 ||
          Math.abs(cd.highlights) > 1e-4 ||
          Math.abs(cd.shadows) > 1e-4 ||
          Math.abs(cd.whites) > 1e-4 ||
          Math.abs(cd.blacks) > 1e-4 ||
          Math.abs(cd.wbGains[0] - 1) > 1e-4 ||
          Math.abs(cd.wbGains[1] - 1) > 1e-4 ||
          Math.abs(cd.wbGains[2] - 1) > 1e-4 ||
          Math.abs(cd.liveVibrance - cd.baseVibrance) > 1e-4 ||
          Math.abs(cd.liveSaturation - cd.baseSaturation) > 1e-4 ||
          Math.abs(cd.vignette) > 1e-4),
    );
    if (hasColorDelta && cd) {
      gl.uniform4f(st.uCd0, cd.baseExposure, cd.liveExposure, cd.highlights, cd.shadows);
      gl.uniform4f(st.uCd1, cd.whites, cd.blacks, cd.vignette, cd.brightness);
      gl.uniform4f(st.uExpCon, cd.baseContrast, cd.liveContrast, 0, 0);
      gl.uniform3f(st.uWbGains, cd.wbGains[0], cd.wbGains[1], cd.wbGains[2]);
      gl.uniform4f(
        st.uVibSat,
        cd.baseVibrance,
        cd.liveVibrance,
        cd.baseSaturation,
        cd.liveSaturation,
      );
    }
    gl.uniform1i(st.uHasColorDelta, hasColorDelta ? 1 : 0);

    const hasCropPreview = Boolean(cropPreview);
    if (hasCropPreview && cropPreview) {
      gl.uniform4f(
        st.uCropPreviewRect,
        cropPreview.rect[0],
        cropPreview.rect[1],
        cropPreview.rect[2],
        cropPreview.rect[3],
      );
      gl.uniform3f(
        st.uCropPreviewRot,
        Math.cos(cropPreview.straightenRad),
        Math.sin(cropPreview.straightenRad),
        cropPreview.srcAspect,
      );
    }
    gl.uniform1i(st.uHasCropPreview, hasCropPreview ? 1 : 0);

    gl.uniform2f(st.uViewportCss, viewW, viewH);
    gl.uniform4f(st.uImgRectCss, imgRect.left, imgRect.top, imgRect.width, imgRect.height);
    gl.uniform1i(
      st.uCompareMode,
      compareMode === 'before' ? 1 : compareMode === 'split' ? 2 : 0,
    );
    gl.uniform1f(st.uSplitPos, splitPos);
    gl.uniform1i(st.uHasBefore, hasBefore ? 1 : 0);
    const isLight = typeof document !== 'undefined' && document.documentElement.dataset.theme === 'light';
    if (isLight) {
      gl.uniform3f(st.uBgColor, 0.902, 0.902, 0.925); // #E6E6EC
    } else {
      gl.uniform3f(st.uBgColor, 0.0706, 0.0706, 0.0784); // #121214
    }
    gl.uniform1i(st.uHasRegion, 0);
    gl.uniform1i(st.uHasBeforeRegion, hasBeforeRegion ? 1 : 0);
    gl.uniform1i(st.uHasOverlay, hasOverlay ? 1 : 0);

    gl.disable(gl.SCISSOR_TEST);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    if (compareMode !== 'before' && regionTiles.length > 0 && !hasBlend && !useWarpBase && !hasWarp && !hasCropPreview) {
      const activeKeys = new Set<string>();
      gl.enable(gl.SCISSOR_TEST);
      gl.uniform1i(st.uHasRegion, 1);
      for (const tile of regionTiles) {
        if (
          tile.fullWidth <= 0 ||
          tile.fullHeight <= 0 ||
          (extentRef && (tile.fullWidth !== extentRef.width || tile.fullHeight !== extentRef.height)) ||
          tile.rgba.length !== tile.width * tile.height * 4
        ) {
          continue;
        }
        const sx0 = Math.max(0, Math.floor((imgRect.left + (tile.originX / tile.fullWidth) * imgRect.width) * dpr));
        const sx1 = Math.min(targetW, Math.ceil((imgRect.left + ((tile.originX + tile.width) / tile.fullWidth) * imgRect.width) * dpr));
        const topPx0 = Math.max(0, Math.floor((imgRect.top + (tile.originY / tile.fullHeight) * imgRect.height) * dpr));
        const topPx1 = Math.min(targetH, Math.ceil((imgRect.top + ((tile.originY + tile.height) / tile.fullHeight) * imgRect.height) * dpr));
        if (sx1 <= sx0 || topPx1 <= topPx0) continue;

        const key = `${tile.originX},${tile.originY},${tile.width},${tile.height}`;
        activeKeys.add(key);
        let slot = st.tileSlots.get(key);
        if (!slot) {
          slot = createGlTex(gl, 2);
          st.tileSlots.set(key, slot);
        }
        uploadSlot(gl, 2, slot, tile.width, tile.height, tile.rgba, magFilter);
        gl.uniform4f(
          st.uRegionRect,
          tile.originX / tile.fullWidth,
          tile.originY / tile.fullHeight,
          tile.width / tile.fullWidth,
          tile.height / tile.fullHeight,
        );
        gl.scissor(sx0, targetH - topPx1, sx1 - sx0, topPx1 - topPx0);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
      gl.disable(gl.SCISSOR_TEST);
      if (st.tileSlots.size > 64) {
        for (const [key, slot] of st.tileSlots.entries()) {
          if (!activeKeys.has(key) && st.tileSlots.size > 64) {
            gl.deleteTexture(slot.tex);
            st.tileSlots.delete(key);
          }
        }
      }
    }
    return;
  }

  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  const isLight2d = typeof document !== 'undefined' && document.documentElement.dataset.theme === 'light';
  ctx.fillStyle = isLight2d ? '#E6E6EC' : '#121214';
  ctx.fillRect(0, 0, targetW, targetH);
  const toClamped = (src: Uint8Array): Uint8ClampedArray<ArrayBuffer> =>
    src.buffer instanceof ArrayBuffer
      ? new Uint8ClampedArray(src.buffer, src.byteOffset, src.byteLength)
      : new Uint8ClampedArray(src);

  const tmp = document.createElement('canvas');
  tmp.width = width;
  tmp.height = height;
  tmp.getContext('2d')?.putImageData(new ImageData(toClamped(rgba), width, height), 0, 0);
  ctx.imageSmoothingEnabled = zoom < 4;
  ctx.drawImage(tmp, imgRect.left * dpr, imgRect.top * dpr, imgRect.width * dpr, imgRect.height * dpr);

  if (overlayFrame && overlayFrame.rgba.length === overlayFrame.width * overlayFrame.height * 4) {
    const ovTmp = document.createElement('canvas');
    ovTmp.width = overlayFrame.width;
    ovTmp.height = overlayFrame.height;
    ovTmp.getContext('2d')?.putImageData(
      new ImageData(toClamped(overlayFrame.rgba), overlayFrame.width, overlayFrame.height),
      0,
      0,
    );
    ctx.drawImage(ovTmp, imgRect.left * dpr, imgRect.top * dpr, imgRect.width * dpr, imgRect.height * dpr);
  }
}
