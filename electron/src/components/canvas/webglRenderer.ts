import type { CropSettings } from '../../types/editor';
import { textureMatchesCrop, type PresentedSnapshot, type TextureRole, type TextureSlotState } from '../../viewport/AtomicPresenter';
import { rectCovers } from '../../viewport/viewMath';
import { FRAG_SRC, VERT_SRC } from './webglShaders';

export const LIQUIFY_MODES = [
  { id: 'push', label: '推挤' }, { id: 'pushLeft', label: '左推' }, { id: 'reconstruct', label: '重建' },
  { id: 'smooth', label: '平滑' }, { id: 'twirl', label: '旋转' }, { id: 'pucker', label: '收缩' },
  { id: 'bloat', label: '膨胀' }, { id: 'freeze', label: '冻结' }, { id: 'thaw', label: '解冻' },
] as const;
export interface LiveGpuColorDelta {
  baseExposure: number; liveExposure: number; brightness: number; baseContrast: number; liveContrast: number;
  highlights: number; shadows: number; whites: number; blacks: number; wbGains: [number, number, number];
  baseVibrance: number; liveVibrance: number; baseSaturation: number; liveSaturation: number; vignette: number;
}
export interface LiveGpuWarpGrid { width: number; height: number; data: Float32Array; version?: number; }
export interface ClonePreviewParams {
  hover: [number, number];
  offset: [number, number];
  radius: number;
  feather: number;
  opacity: number;
}
export interface GlTexBuffer {
  tex: WebGLTexture; w: number; h: number; rgbaLength: number; lastRef: Uint8Array | null; lastDigest?: string;
}
export interface DoubleBufferedGlSlot { front: GlTexBuffer; back: GlTexBuffer; }
export interface GlState {
  gl: WebGL2RenderingContext; program: WebGLProgram; vao: WebGLVertexArrayObject;
  after: DoubleBufferedGlSlot; neutral: DoubleBufferedGlSlot; uncropped: DoubleBufferedGlSlot; overlay: DoubleBufferedGlSlot;
  afterFallback: GlTexBuffer | null;
  uniforms: Record<string, WebGLUniformLocation | null>;
}
const ROLES = ['after', 'neutral', 'uncropped', 'overlay'] as const;
const SCRATCH = 8;
function texture(gl: WebGL2RenderingContext, unit: number): GlTexBuffer {
  const tex = gl.createTexture()!;
  gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return { tex, w: 0, h: 0, rgbaLength: 0, lastRef: null };
}
function upload(gl: WebGL2RenderingContext, slot: GlTexBuffer, unit: number,
  frame: { width: number; height: number; rgba: Uint8Array }, filter: number, digest?: string): number {
  if (frame.width <= 0 || frame.height <= 0 || frame.rgba.byteLength !== frame.width * frame.height * 4) return 0;
  const started = performance.now();
  gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, slot.tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
  if (slot.w === frame.width && slot.h === frame.height &&
    (digest ? slot.lastDigest === digest : slot.lastRef === frame.rgba)) return 0;
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
  if (slot.w === frame.width && slot.h === frame.height)
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, frame.width, frame.height, gl.RGBA, gl.UNSIGNED_BYTE, frame.rgba);
  else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, frame.width, frame.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, frame.rgba);
  slot.w = frame.width; slot.h = frame.height; slot.rgbaLength = frame.rgba.byteLength;
  slot.lastRef = frame.rgba; slot.lastDigest = digest;
  return performance.now() - started;
}
export function isGlSlotComplete(gl: WebGL2RenderingContext, slot: GlTexBuffer): boolean {
  return slot.w > 0 && slot.h > 0 && slot.rgbaLength === slot.w * slot.h * 4 && gl.isTexture(slot.tex);
}
export function initWebGl2(canvas: HTMLCanvasElement): GlState | null {
  const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, depth: false, stencil: false,
    preserveDrawingBuffer: false, powerPreference: 'high-performance' });
  if (!gl) return null;
  const compile = (type: number, source: string) => {
    const shader = gl.createShader(type); if (!shader) return null;
    gl.shaderSource(shader, source); gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) { gl.deleteShader(shader); return null; }
    return shader;
  };
  const vertex = compile(gl.VERTEX_SHADER, VERT_SRC), fragment = compile(gl.FRAGMENT_SHADER, FRAG_SRC);
  if (!vertex || !fragment) return null;
  const program = gl.createProgram()!;
  gl.attachShader(program, vertex); gl.attachShader(program, fragment); gl.linkProgram(program);
  gl.deleteShader(vertex); gl.deleteShader(fragment);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) { gl.deleteProgram(program); return null; }
  gl.useProgram(program);
  const vao = gl.createVertexArray()!; gl.bindVertexArray(vao);
  const slots = Object.fromEntries(ROLES.map((role, unit) => [role, { front: texture(gl, unit), back: texture(gl, SCRATCH) }])) as Pick<GlState, TextureRole>;
  const uniforms: GlState['uniforms'] = {};
  for (const [unit, name] of ROLES.entries())
    gl.uniform1i(gl.getUniformLocation(program, `u_${name}`), unit);
  for (const name of ['viewportCss', 'imgRectCss', 'bgColor', 'compareMode', 'splitPos', 'hasAfter', 'afterRect',
    'hasNeutral', 'neutralRect', 'hasUncropped', 'hasOverlay', 'cropEditing', 'clonePreview', 'cloneSource']) uniforms[name] = gl.getUniformLocation(program, `u_${name}`);
  return { gl, program, vao, ...slots, afterFallback: null, uniforms };
}
export function disposeViewportGl(state: GlState): void {
  for (const role of ROLES) { state.gl.deleteTexture(state[role].front.tex); state.gl.deleteTexture(state[role].back.tex); }
  if (state.afterFallback) state.gl.deleteTexture(state.afterFallback.tex);
  state.gl.bindVertexArray(null); state.gl.useProgram(null);
  state.gl.deleteVertexArray(state.vao); state.gl.deleteProgram(state.program);
}
export function uploadStagedSlotsToGl(state: GlState, staged: Readonly<Record<TextureRole, TextureSlotState | null>>,
  zoom: number, markUploaded: (role: TextureRole, digest: string) => void): number {
  if (state.gl.isContextLost()) return 0;
  let ms = 0;
  for (const role of ROLES) {
    const slot = staged[role]; if (!slot || slot.uploadedToGl) continue;
    ms += upload(state.gl, state[role].back, SCRATCH, slot,
      role === 'overlay' || zoom < 4 ? state.gl.LINEAR : state.gl.NEAREST, slot.contentDigest);
    if (isGlSlotComplete(state.gl, state[role].back)) markUploaded(role, slot.contentDigest);
  }
  return ms;
}
export function swapPromotedGlSlots(state: GlState, roles: readonly TextureRole[]): void {
  for (const role of roles) { const previous = state[role].front; state[role].front = state[role].back; state[role].back = previous; }
}
export interface DrawSnapshotOptions {
  canvas: HTMLCanvasElement; glStateRef: { current: GlState | null }; glFailedRef: { current: boolean };
  snapshot: PresentedSnapshot; staged: Readonly<Record<TextureRole, TextureSlotState | null>>;
  markUploaded: (role: TextureRole, digest: string) => void;
  commitReady: () => { promotedRoles: TextureRole[]; snapshot: PresentedSnapshot };
  getProcessing: () => boolean;
  crop?: CropSettings; cropEditing: boolean;
  compareMode: 'none' | 'before' | 'split'; splitPos: number;
  containerSize: { width: number; height: number } | null;
  computedImgRect: { left: number; top: number; width: number; height: number } | null; zoom: number;
  target?: { version: { photoEpoch: number; geometryRevision: number; viewportSeq?: number }; targetDensity: number };
  fallbackAfter?: TextureSlotState | null;
  clonePreview?: ClonePreviewParams | null;
}
export interface ViewportDrawTimings { texUploadMs: number; glDrawMs: number; sources: readonly object[]; }
function normalizedRect(slot: TextureSlotState | null): [number, number, number, number] {
  return slot ? [slot.validRect.x / slot.fullSize.width, slot.validRect.y / slot.fullSize.height,
    slot.validRect.width / slot.fullSize.width, slot.validRect.height / slot.fullSize.height] : [0, 0, 1, 1];
}
export function drawPresentedSnapshot(opts: DrawSnapshotOptions): ViewportDrawTimings | undefined {
  const { canvas, glStateRef, glFailedRef } = opts;
  if (glStateRef.current && glStateRef.current.gl.canvas !== canvas) { disposeViewportGl(glStateRef.current); glStateRef.current = null; }
  if (!glStateRef.current && !glFailedRef.current) { glStateRef.current = initWebGl2(canvas); glFailedRef.current = !glStateRef.current; }
  const state = glStateRef.current;
  if (state?.gl.isContextLost()) return;
  let texUploadMs = state ? uploadStagedSlotsToGl(state, opts.staged, opts.snapshot.view?.zoom ?? opts.zoom, opts.markUploaded) : 0;
  const cpu = new Map<string, HTMLCanvasElement>();
  const prepareCpu = (slot: TextureSlotState) => {
    const image = document.createElement('canvas'); image.width = slot.width; image.height = slot.height;
    const context = image.getContext('2d'); if (!context) return null;
    const rgba = slot.rgba.buffer instanceof ArrayBuffer
      ? new Uint8ClampedArray(slot.rgba.buffer, slot.rgba.byteOffset, slot.rgba.byteLength) : new Uint8ClampedArray(slot.rgba);
    context.putImageData(new ImageData(rgba, slot.width, slot.height), 0, 0); return image;
  };
  if (!state) {
    for (const role of ROLES) {
      const slot = opts.staged[role];
      if (!slot || !slot.visibleRectCovered || !slot.targetDensityMet) continue;
      const image = prepareCpu(slot); if (!image) continue;
      cpu.set(slot.contentDigest, image); opts.markUploaded(role, slot.contentDigest);
    }
  }
  const { promotedRoles, snapshot } = opts.commitReady();
  if (state) swapPromotedGlSlots(state, promotedRoles);
  const view = snapshot.view;
  const liveCameraTransition = Boolean(
    opts.target &&
    opts.target.version.viewportSeq !== undefined &&
    opts.computedImgRect &&
    opts.containerSize &&
    snapshot.version.photoEpoch === opts.target.version.photoEpoch &&
    snapshot.version.geometryRevision === opts.target.version.geometryRevision &&
    snapshot.version.viewportSeq !== opts.target.version.viewportSeq
  );
  const viewport = liveCameraTransition ? opts.containerSize! : (view?.viewportSize ?? opts.containerSize ?? { width: 1, height: 1 });
  const dpr = view?.dpr ?? Math.min(2.5, Math.max(1, window.devicePixelRatio || 1));
  const imageRect = liveCameraTransition ? opts.computedImgRect! : (view?.imageRect ?? opts.computedImgRect ?? { left: 0, top: 0, ...viewport });
  const cropEditing = view?.cropEditing ?? opts.cropEditing;
  const compare = view?.compareMode ?? opts.compareMode;
  const crop = view?.crop ?? opts.crop;
  const zoom = liveCameraTransition ? opts.zoom : (view?.zoom ?? opts.zoom);
  const width = Math.max(1, Math.round(viewport.width * dpr)), height = Math.max(1, Math.round(viewport.height * dpr));
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  if (canvas.style) {
    const physicalRatio = dpr / (window.devicePixelRatio || 1);
    canvas.style.width = `${viewport.width * physicalRatio}px`; canvas.style.height = `${viewport.height * physicalRatio}px`;
  }
  const visibleBounds = (fullSize: { width: number; height: number }) => {
    const sx = imageRect.width / fullSize.width, sy = imageRect.height / fullSize.height;
    const x = Math.max(0, Math.min(fullSize.width, -imageRect.left / sx));
    const y = Math.max(0, Math.min(fullSize.height, -imageRect.top / sy));
    const right = Math.max(x, Math.min(fullSize.width, (viewport.width - imageRect.left) / sx));
    const bottom = Math.max(y, Math.min(fullSize.height, (viewport.height - imageRect.top) / sy));
    return { sx, sy, rect: { x, y, width: right - x, height: bottom - y } };
  };
  const coversVisible = (slot: TextureSlotState) =>
    rectCovers(slot.validRect, visibleBounds(slot.fullSize).rect, 2);
  const sameEpochGeom = (slot: TextureSlotState | null | undefined, uncropped: boolean): slot is TextureSlotState =>
    Boolean(
      slot &&
      slot.quality !== 'proxy' &&
      (!crop || textureMatchesCrop(slot, crop, uncropped)) &&
      slot.version.photoEpoch === snapshot.version.photoEpoch &&
      slot.version.geometryRevision === snapshot.version.geometryRevision,
    );
  const valid = (slot: TextureSlotState | null, uncropped: boolean) => {
    if (!slot || slot.quality === 'proxy' || (crop && !textureMatchesCrop(slot, crop, uncropped))) return false;
    const { sx, sy, rect } = visibleBounds(slot.fullSize);
    if (!rectCovers(slot.validRect, rect, 2)) return false;
    if (liveCameraTransition) return true;
    const targetDensity =
      opts.target &&
      opts.target.targetDensity > 0 &&
      slot.version.photoEpoch === opts.target.version.photoEpoch &&
      slot.version.geometryRevision === opts.target.version.geometryRevision
        ? opts.target.targetDensity
        : 1;
    return slot.width + 1 >= slot.validRect.width * Math.min(targetDensity, sx * dpr) &&
      slot.height + 1 >= slot.validRect.height * Math.min(targetDensity, sy * dpr);
  };
  let after = compare !== 'before' && !cropEditing && valid(snapshot.afterViewport, false) ? snapshot.afterViewport : null;
  let usingFallbackAfter = false;
  if (!after && opts.target && compare !== 'before' && !cropEditing) {
    const fallbackCandidates = [snapshot.afterViewport, opts.fallbackAfter].filter((s): s is TextureSlotState =>
      sameEpochGeom(s, false),
    );
    const coveredFallback = fallbackCandidates.find((s) => coversVisible(s));
    if (coveredFallback) {
      after = coveredFallback;
      usingFallbackAfter = true;
    } else if (fallbackCandidates.length > 0) {
      after = fallbackCandidates[0];
      usingFallbackAfter = true;
    }
  }
  const uncropped = compare !== 'before' && cropEditing && valid(snapshot.uncroppedOverview, true) ? snapshot.uncroppedOverview : null;
  const neutral = compare !== 'none' && valid(snapshot.neutralBefore, cropEditing) ? snapshot.neutralBefore : null;
  const photo = cropEditing ? uncropped : after;
  const overlay = !cropEditing && photo?.kind !== 'original' && snapshot.overlayMask &&
    snapshot.overlayMask.version.photoEpoch === photo?.version.photoEpoch &&
    snapshot.overlayMask.version.geometryRevision === photo?.version.geometryRevision &&
    snapshot.overlayMask.fullSize.width === photo?.fullSize.width && snapshot.overlayMask.fullSize.height === photo?.fullSize.height
    ? snapshot.overlayMask : null;
  const sources: object[] = [];
  if (compare !== 'before' && photo && !usingFallbackAfter) {
    sources.push(photo); if (overlay) sources.push(overlay);
  }
  if (compare !== 'none' && neutral) sources.push(neutral);
  if (canvas.dataset) {
    const primary = compare === 'before' ? neutral : photo;
    canvas.dataset.pmDisplayTarget = JSON.stringify({ version: snapshot.version,
      kind: primary ? (compare === 'before' ? 'original' : primary.kind) : null,
      processing: opts.getProcessing(), quality: primary?.quality ?? null,
      camera: view ?? { viewportSize: viewport, dpr, imageRect, zoom, cropEditing, compareMode: compare },
      pixelSize: primary ? { width: primary.width, height: primary.height } : null,
      validRect: primary?.validRect, fullSize: primary?.fullSize });
  }
  if (state) {
    const { gl, uniforms: u } = state;
    const filter = zoom >= 4 ? gl.NEAREST : gl.LINEAR;
    for (const [unit, role] of ROLES.entries()) {
      const slot = role === 'after' ? after : role === 'uncropped' ? uncropped : role === 'neutral' ? neutral : overlay;
      if (slot) {
        const useFallback = role === 'after' && usingFallbackAfter;
        const texBuf = useFallback ? (state.afterFallback ??= texture(gl, SCRATCH)) : state[role].front;
        texUploadMs += upload(gl, texBuf, useFallback ? SCRATCH : unit, slot, role === 'overlay' ? gl.LINEAR : filter, slot.contentDigest);
      }
    }
    gl.viewport(0, 0, width, height); gl.useProgram(state.program); gl.bindVertexArray(state.vao);
    for (const [unit, role] of ROLES.entries()) {
      const texBuf = role === 'after' && usingFallbackAfter && state.afterFallback ? state.afterFallback : state[role].front;
      gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, texBuf.tex);
    }
    gl.uniform2f(u.viewportCss, viewport.width, viewport.height);
    gl.uniform4f(u.imgRectCss, imageRect.left, imageRect.top, imageRect.width, imageRect.height);
    gl.uniform1i(u.compareMode, compare === 'before' ? 1 : compare === 'split' ? 2 : 0); gl.uniform1f(u.splitPos, opts.splitPos);
    gl.uniform1i(u.hasAfter, after ? 1 : 0); gl.uniform4f(u.afterRect, ...normalizedRect(after));
    gl.uniform1i(u.hasNeutral, neutral ? 1 : 0); gl.uniform4f(u.neutralRect, ...normalizedRect(neutral));
    gl.uniform1i(u.hasUncropped, uncropped ? 1 : 0); gl.uniform1i(u.cropEditing, cropEditing ? 1 : 0);
    gl.uniform1i(u.hasOverlay, overlay ? 1 : 0);
    if (!cropEditing && compare !== 'before' && opts.clonePreview && opts.clonePreview.radius > 0 && opts.clonePreview.opacity > 0) {
      const cp = opts.clonePreview;
      gl.uniform4f(u.clonePreview, cp.hover[0], cp.hover[1], cp.radius, cp.opacity);
      gl.uniform3f(u.cloneSource, cp.offset[0], cp.offset[1], cp.feather);
    } else {
      gl.uniform4f(u.clonePreview, 0, 0, 0, 0);
      gl.uniform3f(u.cloneSource, 0, 0, 0);
    }
    const light = typeof document !== 'undefined' && document.documentElement.dataset.theme === 'light';
    gl.uniform3f(u.bgColor, ...(light ? [0.902, 0.902, 0.925] : [0.0706, 0.0706, 0.0784]) as [number, number, number]);
    const started = performance.now(); gl.disable(gl.SCISSOR_TEST); gl.disable(gl.BLEND); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    return sources.length ? { texUploadMs, glDrawMs: performance.now() - started, sources } : undefined;
  }
  const context = canvas.getContext('2d'); if (!context) return;
  context.setTransform(1, 0, 0, 1, 0, 0); context.fillStyle = '#121214'; context.fillRect(0, 0, width, height);
  const draw = (slot: TextureSlotState | null) => {
    if (!slot) return;
    const image = cpu.get(slot.contentDigest) ?? prepareCpu(slot); if (!image) return;
    context.imageSmoothingEnabled = zoom < 4;
    context.drawImage(image, (imageRect.left + imageRect.width * slot.validRect.x / slot.fullSize.width) * dpr,
      (imageRect.top + imageRect.height * slot.validRect.y / slot.fullSize.height) * dpr,
      imageRect.width * slot.validRect.width / slot.fullSize.width * dpr,
      imageRect.height * slot.validRect.height / slot.fullSize.height * dpr);
  };
  if (compare === 'before') draw(neutral);
  else if (compare === 'split') {
    const split = (imageRect.left + opts.splitPos * imageRect.width) * dpr;
    context.save(); context.beginPath(); context.rect(0, 0, split, height); context.clip(); draw(neutral); context.restore();
    context.save(); context.beginPath(); context.rect(split, 0, width - split, height); context.clip(); draw(photo); context.restore();
  } else draw(photo);
}
