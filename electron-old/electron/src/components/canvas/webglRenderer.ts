import type { CropSettings } from '../../types/editor';
import { textureMatchesCrop, type PresenterTarget, type PresentedSnapshot, type TextureRole, type TextureSlotState } from '../../viewport/AtomicPresenter';
import { rectCovers } from '../../viewport/viewMath';
import { FRAG_SRC, VERT_SRC } from './webglShaders';
import { cameraPreview } from './presentation/cameraPreview';
import { drawCpuCanvas, prepareCpu } from './presentation/cpuCanvas';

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
interface GlTexBuffer {
  tex: WebGLTexture; w: number; h: number; rgbaLength: number; lastRef: Uint8Array | null; lastDigest?: string;
  magFilter: number;
}
interface DoubleBufferedGlSlot { front: GlTexBuffer; back: GlTexBuffer; }
export interface GlState {
  gl: WebGL2RenderingContext; program: WebGLProgram; vao: WebGLVertexArrayObject;
  after: DoubleBufferedGlSlot; neutral: DoubleBufferedGlSlot; uncropped: DoubleBufferedGlSlot; overlay: DoubleBufferedGlSlot;
  afterFallback: GlTexBuffer | null;
  cloneOverview: GlTexBuffer | null;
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
  return { tex, w: 0, h: 0, rgbaLength: 0, lastRef: null, magFilter: gl.LINEAR };
}
function upload(gl: WebGL2RenderingContext, slot: GlTexBuffer, unit: number,
  frame: { width: number; height: number; rgba: Uint8Array }, filter: number, digest?: string): number {
  if (frame.width <= 0 || frame.height <= 0 || frame.rgba.byteLength !== frame.width * frame.height * 4) return 0;
  const started = performance.now();
  gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, slot.tex);
  if (slot.magFilter !== filter) {
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    slot.magFilter = filter;
  }
  if (slot.w === frame.width && slot.h === frame.height && slot.lastRef === frame.rgba && slot.lastDigest === digest) return 0;
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
  if (slot.w === frame.width && slot.h === frame.height)
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, frame.width, frame.height, gl.RGBA, gl.UNSIGNED_BYTE, frame.rgba);
  else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, frame.width, frame.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, frame.rgba);
  slot.w = frame.width; slot.h = frame.height; slot.rgbaLength = frame.rgba.byteLength;
  slot.lastRef = frame.rgba; slot.lastDigest = digest;
  return performance.now() - started;
}
function isGlSlotComplete(gl: WebGL2RenderingContext, slot: GlTexBuffer): boolean {
  return slot.w > 0 && slot.h > 0 && slot.rgbaLength === slot.w * slot.h * 4 && gl.isTexture(slot.tex);
}
function initWebGl2(canvas: HTMLCanvasElement): GlState | null {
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
  gl.uniform1i(gl.getUniformLocation(program, 'u_overview'), 4);
  for (const name of ['viewportCss', 'imgRectCss', 'bgColor', 'compareMode', 'splitPos', 'hasAfter', 'afterRect',
    'hasOverview', 'hasNeutral', 'neutralRect', 'hasUncropped', 'uncroppedRect', 'hasOverlay', 'cropEditing', 'clonePreview', 'cloneSource']) uniforms[name] = gl.getUniformLocation(program, `u_${name}`);
  return { gl, program, vao, ...slots, afterFallback: null, cloneOverview: null, uniforms };
}
export function disposeViewportGl(state: GlState): void {
  for (const role of ROLES) { state.gl.deleteTexture(state[role].front.tex); state.gl.deleteTexture(state[role].back.tex); }
  if (state.afterFallback) state.gl.deleteTexture(state.afterFallback.tex);
  if (state.cloneOverview) state.gl.deleteTexture(state.cloneOverview.tex);
  state.gl.bindVertexArray(null); state.gl.useProgram(null);
  state.gl.deleteVertexArray(state.vao); state.gl.deleteProgram(state.program);
}
function uploadStagedSlotsToGl(state: GlState, staged: Readonly<Record<TextureRole, TextureSlotState | null>>,
  zoom: number, markUploaded: (role: TextureRole, digest: string) => void): number {
  if (state.gl.isContextLost()) return 0;
  let ms = 0;
  for (const role of ROLES) {
    const slot = staged[role];
    if (!slot || slot.uploadedToGl || !slot.visibleRectCovered || !slot.targetDensityMet) continue;
    ms += upload(state.gl, state[role].back, SCRATCH, slot,
      role === 'overlay' || zoom < 4 ? state.gl.LINEAR : state.gl.NEAREST, slot.contentDigest);
    if (isGlSlotComplete(state.gl, state[role].back)) markUploaded(role, slot.contentDigest);
  }
  return ms;
}
function swapPromotedGlSlots(state: GlState, roles: readonly TextureRole[]): void {
  for (const role of roles) { const previous = state[role].front; state[role].front = state[role].back; state[role].back = previous; }
}
interface DrawSnapshotOptions {
  canvas: HTMLCanvasElement; glStateRef: { current: GlState | null }; glFailedRef: { current: boolean };
  snapshot: PresentedSnapshot; staged: Readonly<Record<TextureRole, TextureSlotState | null>>;
  markUploaded: (role: TextureRole, digest: string) => void;
  commitReady: () => { promotedRoles: TextureRole[]; snapshot: PresentedSnapshot };
  getProcessing: () => boolean;
  crop?: CropSettings; cropEditing: boolean;
  compareMode: 'none' | 'before' | 'split'; splitPos: number;
  containerSize: { width: number; height: number } | null;
  computedImgRect: { left: number; top: number; width: number; height: number } | null; zoom: number;
  target?: PresenterTarget;
  fallbackAfter?: TextureSlotState | null;
  clonePreview?: ClonePreviewParams | null;
  lastDrawRef?: { current: readonly unknown[] | null };
}
interface ViewportDrawTimings { texUploadMs: number; glDrawMs: number; sources: readonly object[]; }
function normalizedRect(slot: TextureSlotState | null): [number, number, number, number] {
  return slot ? [slot.validRect.x / slot.fullSize.width, slot.validRect.y / slot.fullSize.height,
    slot.validRect.width / slot.fullSize.width, slot.validRect.height / slot.fullSize.height] : [0, 0, 1, 1];
}

export function drawPresentedSnapshot(opts: DrawSnapshotOptions): ViewportDrawTimings | undefined {
  const { canvas, glStateRef, glFailedRef } = opts;
  if (glStateRef.current && glStateRef.current.gl.canvas !== canvas) { disposeViewportGl(glStateRef.current); glStateRef.current = null; }
  if (!glStateRef.current && !glFailedRef.current) { glStateRef.current = initWebGl2(canvas); glFailedRef.current = !glStateRef.current; }
  const state = glStateRef.current;
  if (state?.gl.isContextLost()) {
    if (opts.lastDrawRef) opts.lastDrawRef.current = null;
    return;
  }
  let texUploadMs = state ? uploadStagedSlotsToGl(state, opts.staged, opts.snapshot.view?.zoom ?? opts.zoom, opts.markUploaded) : 0;
  if (!state) {
    for (const role of ROLES) {
      const slot = opts.staged[role];
      if (!slot || slot.uploadedToGl || !slot.visibleRectCovered || !slot.targetDensityMet) continue;
      if (prepareCpu(slot)) opts.markUploaded(role, slot.contentDigest);
    }
  }
  const { promotedRoles, snapshot } = opts.commitReady();
  if (state) swapPromotedGlSlots(state, promotedRoles);
  const view = snapshot.view;
  const preview = cameraPreview(snapshot, opts.target, opts.fallbackAfter, opts.getProcessing());
  const selection = preview?.selection;
  const camera = preview?.view ?? view;
  const viewport = camera?.viewportSize ?? opts.containerSize ?? { width: 1, height: 1 };
  const dpr = camera?.dpr ?? Math.min(2.5, Math.max(1, window.devicePixelRatio || 1));
  const imageRect = camera?.imageRect ?? opts.computedImgRect ?? { left: 0, top: 0, ...viewport };
  const cropEditing = view?.cropEditing ?? opts.cropEditing;
  const compare = view?.compareMode ?? opts.compareMode;
  const crop = view?.crop ?? opts.crop;
  const zoom = camera?.zoom ?? opts.zoom;
  const width = Math.max(1, Math.round(viewport.width * dpr)), height = Math.max(1, Math.round(viewport.height * dpr));
  const resized = canvas.width !== width || canvas.height !== height;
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
  const valid = (slot: TextureSlotState | null, uncropped: boolean) => {
    if (!slot || slot.quality === 'proxy' || (crop && !textureMatchesCrop(slot, crop, uncropped))) return false;
    const { sx, sy, rect } = visibleBounds(slot.fullSize);
    if (!rectCovers(slot.validRect, rect, 2)) return false;
    if (preview || (view && slot.uploadedToGl && slot.targetDensityMet)) return true;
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
  const after = preview ? preview.after :
    compare !== 'before' && !cropEditing && valid(snapshot.afterViewport, false) ? snapshot.afterViewport : null;
  const uncropped = compare !== 'before' && cropEditing && valid(snapshot.uncroppedOverview, true) ? snapshot.uncroppedOverview : null;
  const neutral = compare !== 'none' && valid(snapshot.neutralBefore, cropEditing) ? snapshot.neutralBefore : null;
  const photo = cropEditing ? uncropped : after;
  const overlay = !cropEditing && photo && photo.kind !== 'original' && snapshot.overlayMask &&
    snapshot.overlayMask.version.photoEpoch === photo.version.photoEpoch &&
    snapshot.overlayMask.version.geometryRevision === photo.version.geometryRevision &&
    snapshot.overlayMask.fullSize.width === photo.fullSize.width && snapshot.overlayMask.fullSize.height === photo.fullSize.height
    ? snapshot.overlayMask : null;
  const sources: object[] = [];
  if (compare !== 'before' && photo && !preview) {
    sources.push(photo); if (overlay) sources.push(overlay);
  }
  if (compare !== 'none' && neutral && !preview) sources.push(neutral);
  if (canvas.dataset) {
    const primary = compare === 'before' ? neutral : photo;
    const displayTarget = JSON.stringify({ version: snapshot.version,
      kind: primary ? (compare === 'before' ? 'original' : primary.kind) : null,
      processing: opts.getProcessing(), quality: selection ? 'interactive' : primary?.quality ?? null,
      camera: selection ? camera : view ?? { viewportSize: viewport, dpr, imageRect, zoom, cropEditing, compareMode: compare },
      pixelSize: primary ? { width: primary.width, height: primary.height } : null,
      validRect: primary?.validRect, fullSize: primary?.fullSize });
    if (canvas.dataset.pmDisplayTarget !== displayTarget) canvas.dataset.pmDisplayTarget = displayTarget;
  }
  // Uploads, atomic promotion and processing metadata must run even when the visible scene did not change.
  const light = typeof document !== 'undefined' && document.documentElement.dataset.theme === 'light';
  const clone = !cropEditing && compare !== 'before' ? opts.clonePreview : null;
  const inputs = [canvas, state, viewport.width, viewport.height, dpr, imageRect.left, imageRect.top,
    imageRect.width, imageRect.height, zoom >= 4, cropEditing, compare, compare === 'split' ? opts.splitPos : null,
    selection?.x, selection?.y, selection?.width, selection?.height,
    after, uncropped, neutral, overlay, light, clone?.hover[0], clone?.hover[1],
    clone?.offset[0], clone?.offset[1], clone?.radius, clone?.feather, clone?.opacity];
  const previous = opts.lastDrawRef?.current;
  if (!resized && previous && inputs.every((value, i) => value === previous[i])) return;
  if (state) {
    const { gl, uniforms: u } = state;
    const filter = zoom >= 4 ? gl.NEAREST : gl.LINEAR;
    for (const [unit, role] of ROLES.entries()) {
      const slot = role === 'after' ? after : role === 'uncropped' ? uncropped : role === 'neutral' ? neutral : overlay;
      if (slot) {
        const useFallback = role === 'after' && slot !== snapshot.afterViewport;
        const texBuf = useFallback ? (state.afterFallback ??= texture(gl, SCRATCH)) : state[role].front;
        texUploadMs += upload(gl, texBuf, unit, slot, role === 'overlay' ? gl.LINEAR : filter, slot.contentDigest);
      } else {
        gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, state[role].front.tex);
      }
    }
    const overviewForClone =
      clone &&
      after &&
      opts.fallbackAfter &&
      opts.fallbackAfter.version.photoEpoch === after.version.photoEpoch &&
      opts.fallbackAfter.version.geometryRevision === after.version.geometryRevision &&
      opts.fallbackAfter.width > 0 &&
      opts.fallbackAfter.height > 0
        ? opts.fallbackAfter
        : null;
    if (overviewForClone) {
      const ovBuf = (state.cloneOverview ??= texture(gl, 4));
      texUploadMs += upload(gl, ovBuf, 4, overviewForClone, gl.LINEAR, overviewForClone.contentDigest);
    }
    gl.viewport(0, 0, width, height); gl.useProgram(state.program); gl.bindVertexArray(state.vao);
    gl.uniform2f(u.viewportCss, viewport.width, viewport.height);
    gl.uniform4f(u.imgRectCss, imageRect.left, imageRect.top, imageRect.width, imageRect.height);
    gl.uniform1i(u.compareMode, compare === 'before' ? 1 : compare === 'split' ? 2 : 0); gl.uniform1f(u.splitPos, opts.splitPos);
    gl.uniform1i(u.hasAfter, after ? 1 : 0); gl.uniform4f(u.afterRect, ...normalizedRect(after));
    gl.uniform1i(u.hasOverview, overviewForClone ? 1 : 0);
    gl.uniform1i(u.hasNeutral, neutral ? 1 : 0); gl.uniform4f(u.neutralRect, ...normalizedRect(neutral));
    gl.uniform1i(u.hasUncropped, uncropped ? 1 : 0); gl.uniform1i(u.cropEditing, cropEditing ? 1 : 0);
    if (uncropped) gl.uniform4f(u.uncroppedRect, selection?.x ?? 0, selection?.y ?? 0,
      selection?.width ?? 1, selection?.height ?? 1);
    gl.uniform1i(u.hasOverlay, overlay ? 1 : 0);
    if (clone && clone.radius > 0 && clone.opacity > 0) {
      gl.uniform4f(u.clonePreview, clone.hover[0], clone.hover[1], clone.radius, clone.opacity);
      gl.uniform3f(u.cloneSource, clone.offset[0], clone.offset[1], clone.feather);
    } else {
      gl.uniform4f(u.clonePreview, 0, 0, 0, 0);
      gl.uniform3f(u.cloneSource, 0, 0, 0);
    }
    gl.uniform3f(u.bgColor, ...(light ? [0.902, 0.902, 0.925] : [0.0706, 0.0706, 0.0784]) as [number, number, number]);
    const started = performance.now(); gl.disable(gl.SCISSOR_TEST); gl.disable(gl.BLEND); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    if (opts.lastDrawRef) opts.lastDrawRef.current = inputs;
    return sources.length ? { texUploadMs, glDrawMs: performance.now() - started, sources } : undefined;
  }
  if (drawCpuCanvas(canvas, photo, neutral, overlay, imageRect, dpr, zoom, compare, opts.splitPos, selection) && opts.lastDrawRef) {
    opts.lastDrawRef.current = inputs;
  }
}
