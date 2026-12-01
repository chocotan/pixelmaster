import React, { useEffect, useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Columns2,
  Droplet,
  Eraser,
  Eye,
  FolderOpen,
  ImagePlus,
  Maximize2,
  MoreHorizontal,
  Plus,
  Sparkles,
  Square,
  Trash2,
  X,
} from 'lucide-react';
import type {
  CanvasToolMode,
  CropSettings,
  InspectorTab,
  PresetItem,
  RegionFrame,
  RenderFrame,
} from '../types/editor';
import type { TuringUiState } from '../state/turingUiState';
import type { CustomMaskGeometry, CustomMaskUiState } from '../state/customMasks';
import { ResetSlider, TuringSwitch } from './ResetSlider';

interface CanvasViewportProps {
  afterFrame: RenderFrame | null;
  beforeFrame: RenderFrame | null;
  regionFrame: RegionFrame | null;
  overlayFrame: { width: number; height: number; rgba: Uint8Array } | null;
  compareMode: 'none' | 'before' | 'split';
  activeTab: InspectorTab;
  canvasTool: CanvasToolMode;
  pointPicking: boolean;
  localModeActive: boolean;
  customMaskUi: CustomMaskUiState;
  crop: CropSettings;
  zoom: number;
  pan: { x: number; y: number };
  rendering: boolean;
  presets: PresetItem[];
  turingUi: TuringUiState;
  onUpdateTuringUi: (patch: Partial<TuringUiState>) => void;
  onCanvasToolChange: (tool: CanvasToolMode) => void;
  onCycleCompare: (mode: 'none' | 'before' | 'split') => void;
  onZoomChange: (nextZoom: number) => void;
  onZoomFit: () => void;
  onPanChange: (nextPan: { x: number; y: number }) => void;
  onViewportSize?: (size: { width: number; height: number }) => void;
  onCropRectChange: (rect: CropSettings['rect'], commit: boolean) => void;
  onRemoveClick: (nx: number, ny: number) => void;
  onPointColorPick: (nx: number, ny: number) => void;
  onCommitMaskGeometry: (geometry: CustomMaskGeometry) => void;
  onMaskColorPick: (nx: number, ny: number) => void;
  onApplyPreset: (presetPath: string) => void;
  onSavePreset: (name: string) => void;
  onDeletePreset: (presetPath: string) => void;
  onAddPhotos: () => void;
  onAddFolder: () => void;
}

const VERT_SRC = `#version 300 es
precision highp float;
const vec2 POS[4] = vec2[4](
  vec2(-1.0, -1.0),
  vec2( 1.0, -1.0),
  vec2(-1.0,  1.0),
  vec2( 1.0,  1.0)
);
out vec2 v_uv;
void main() {
  vec2 p = POS[gl_VertexID];
  gl_Position = vec4(p, 0.0, 1.0);
  v_uv = vec2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
}
`;

const FRAG_SRC = `#version 300 es
precision highp float;
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_after;
uniform sampler2D u_before;
uniform sampler2D u_region;
uniform sampler2D u_overlay;

uniform int u_compareMode; // 0=none, 1=before, 2=split
uniform float u_splitPos;
uniform float u_canvasWidth;
uniform int u_hasBefore;
uniform int u_hasRegion;
uniform vec4 u_regionRect;
uniform int u_hasOverlay;

void main() {
  vec4 afterCol = texture(u_after, v_uv);
  if (u_hasRegion == 1) {
    vec2 ruv = (v_uv - u_regionRect.xy) / max(u_regionRect.zw, vec2(1e-6));
    if (ruv.x >= 0.0 && ruv.x <= 1.0 && ruv.y >= 0.0 && ruv.y <= 1.0) {
      afterCol = texture(u_region, ruv);
    }
  }

  vec4 col = afterCol;
  if (u_compareMode == 1 && u_hasBefore == 1) {
    col = texture(u_before, v_uv);
  } else if (u_compareMode == 2 && u_hasBefore == 1) {
    if (v_uv.x < u_splitPos) {
      col = texture(u_before, v_uv);
    }
    float pxDist = abs(v_uv.x - u_splitPos) * max(u_canvasWidth, 1.0);
    if (pxDist <= 1.25) {
      col = vec4(0.933, 0.169, 0.357, 1.0); // #EE2B5B
    }
  }

  if (u_hasOverlay == 1) {
    vec4 ov = texture(u_overlay, v_uv);
    col.rgb = mix(col.rgb, ov.rgb, ov.a);
  }
  fragColor = vec4(col.rgb, 1.0);
}
`;

interface GlTexSlot {
  tex: WebGLTexture;
  w: number;
  h: number;
  lastRef: Uint8Array | null;
}

interface GlState {
  gl: WebGL2RenderingContext;
  program: WebGLProgram;
  vao: WebGLVertexArrayObject;
  after: GlTexSlot;
  before: GlTexSlot;
  region: GlTexSlot;
  overlay: GlTexSlot;
  uCompareMode: WebGLUniformLocation | null;
  uSplitPos: WebGLUniformLocation | null;
  uCanvasWidth: WebGLUniformLocation | null;
  uHasBefore: WebGLUniformLocation | null;
  uHasRegion: WebGLUniformLocation | null;
  uRegionRect: WebGLUniformLocation | null;
  uHasOverlay: WebGLUniformLocation | null;
}

function createGlTex(gl: WebGL2RenderingContext, unit: number): GlTexSlot {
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

function uploadSlot(
  gl: WebGL2RenderingContext,
  unit: number,
  slot: GlTexSlot,
  width: number,
  height: number,
  rgba: Uint8Array,
) {
  if (slot.lastRef === rgba && slot.w === width && slot.h === height) {
    return;
  }
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, slot.tex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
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
}

function initWebGl2(canvas: HTMLCanvasElement): GlState | null {
  const gl = canvas.getContext('webgl2', {
    alpha: false,
    antialias: false,
    depth: false,
    stencil: false,
    preserveDrawingBuffer: true,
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
  const overlay = createGlTex(gl, 3);

  gl.uniform1i(gl.getUniformLocation(program, 'u_after'), 0);
  gl.uniform1i(gl.getUniformLocation(program, 'u_before'), 1);
  gl.uniform1i(gl.getUniformLocation(program, 'u_region'), 2);
  gl.uniform1i(gl.getUniformLocation(program, 'u_overlay'), 3);

  return {
    gl,
    program,
    vao,
    after,
    before,
    region,
    overlay,
    uCompareMode: gl.getUniformLocation(program, 'u_compareMode'),
    uSplitPos: gl.getUniformLocation(program, 'u_splitPos'),
    uCanvasWidth: gl.getUniformLocation(program, 'u_canvasWidth'),
    uHasBefore: gl.getUniformLocation(program, 'u_hasBefore'),
    uHasRegion: gl.getUniformLocation(program, 'u_hasRegion'),
    uRegionRect: gl.getUniformLocation(program, 'u_regionRect'),
    uHasOverlay: gl.getUniformLocation(program, 'u_hasOverlay'),
  };
}

const LIQUIFY_MODES = [
  { id: 'push', label: '推拉' },
  { id: 'reconstruct', label: '重建' },
  { id: 'twirl', label: '旋转' },
  { id: 'pucker', label: '缩小' },
  { id: 'bloat', label: '放大' },
  { id: 'freeze', label: '冻结' },
  { id: 'thaw', label: '解冻' },
] as const;

export const CanvasViewport: React.FC<CanvasViewportProps> = ({
  afterFrame,
  beforeFrame,
  regionFrame,
  overlayFrame,
  compareMode,
  activeTab,
  canvasTool,
  pointPicking,
  localModeActive,
  customMaskUi,
  crop,
  zoom,
  pan,
  rendering,
  presets,
  turingUi,
  onUpdateTuringUi,
  onCanvasToolChange,
  onCycleCompare,
  onZoomChange,
  onZoomFit,
  onPanChange,
  onViewportSize,
  onCropRectChange,
  onRemoveClick,
  onPointColorPick,
  onCommitMaskGeometry,
  onMaskColorPick,
  onApplyPreset,
  onSavePreset,
  onDeletePreset,
  onAddPhotos,
  onAddFolder,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const regionCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const glStateRef = useRef<GlState | null>(null);
  const glFailedRef = useRef(false);

  const [splitPos, setSplitPos] = useState(0.5);
  const [draggingSplit, setDraggingSplit] = useState(false);
  const [panDrag, setPanDrag] = useState<{ startX: number; startY: number; origX: number; origY: number } | null>(
    null,
  );
  const [cropDrag, setCropDrag] = useState<{
    mode: 'move' | 'nw' | 'ne' | 'sw' | 'se';
    startX: number;
    startY: number;
    origRect: CropSettings['rect'];
  } | null>(null);

  const [presetOpen, setPresetOpen] = useState(false);
  const [presetName, setPresetName] = useState('');
  const [zoomMenuOpen, setZoomMenuOpen] = useState(false);
  const [maskHover, setMaskHover] = useState<[number, number] | null>(null);
  const [maskDrag, setMaskDrag] = useState<
    | { kind: 'brush'; points: Array<[number, number]> }
    | { kind: 'linear'; start: [number, number]; end: [number, number] }
    | { kind: 'radial'; center: [number, number]; edge: [number, number] }
    | null
  >(null);

  const maskDrawArmed =
    activeTab === 'adjust' &&
    localModeActive &&
    (customMaskUi.armedTool === 'brush' ||
      customMaskUi.armedTool === 'linear' ||
      customMaskUi.armedTool === 'radial' ||
      customMaskUi.armedTool === 'color-range');

  const primaryFrame = compareMode === 'before' && beforeFrame ? beforeFrame : afterFrame;

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !onViewportSize) return;
    const notify = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 100 && rect.height > 100) {
        onViewportSize({ width: Math.round(rect.width), height: Math.round(rect.height) });
      }
    };
    notify();
    const ro = new ResizeObserver(notify);
    ro.observe(el);
    return () => ro.disconnect();
  }, [onViewportSize]);

  useEffect(() => {
    if (!primaryFrame) {
      glStateRef.current = null;
      glFailedRef.current = false;
    }
  }, [primaryFrame]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !primaryFrame) return;
    const { width, height, rgba } = primaryFrame;
    if (rgba.length !== width * height * 4) return;

    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }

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
      gl.viewport(0, 0, width, height);
      gl.useProgram(st.program);
      gl.bindVertexArray(st.vao);

      if (afterFrame && afterFrame.rgba.length === afterFrame.width * afterFrame.height * 4) {
        uploadSlot(gl, 0, st.after, afterFrame.width, afterFrame.height, afterFrame.rgba);
      } else {
        uploadSlot(gl, 0, st.after, width, height, rgba);
      }

      const hasBefore = Boolean(
        beforeFrame && beforeFrame.rgba.length === beforeFrame.width * beforeFrame.height * 4,
      );
      if (hasBefore && beforeFrame) {
        uploadSlot(gl, 1, st.before, beforeFrame.width, beforeFrame.height, beforeFrame.rgba);
      }

      const hasOverlay = Boolean(
        overlayFrame && overlayFrame.rgba.length === overlayFrame.width * overlayFrame.height * 4,
      );
      if (hasOverlay && overlayFrame) {
        uploadSlot(gl, 3, st.overlay, overlayFrame.width, overlayFrame.height, overlayFrame.rgba);
      }

      gl.uniform1i(
        st.uCompareMode,
        compareMode === 'before' ? 1 : compareMode === 'split' ? 2 : 0,
      );
      gl.uniform1f(st.uSplitPos, splitPos);
      gl.uniform1f(st.uCanvasWidth, width);
      gl.uniform1i(st.uHasBefore, hasBefore ? 1 : 0);
      gl.uniform1i(st.uHasRegion, 0);
      gl.uniform1i(st.uHasOverlay, hasOverlay ? 1 : 0);

      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      return;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const toClamped = (src: Uint8Array): Uint8ClampedArray<ArrayBuffer> =>
      src.buffer instanceof ArrayBuffer
        ? new Uint8ClampedArray(src.buffer, src.byteOffset, src.byteLength)
        : new Uint8ClampedArray(src);

    const afterImg = new ImageData(toClamped(rgba), width, height);
    ctx.putImageData(afterImg, 0, 0);

    if (
      compareMode === 'split' &&
      beforeFrame &&
      beforeFrame.rgba.length === beforeFrame.width * beforeFrame.height * 4
    ) {
      const splitPx = Math.round(width * splitPos);
      if (splitPx > 0) {
        const beforeImg = new ImageData(toClamped(beforeFrame.rgba), beforeFrame.width, beforeFrame.height);
        const tmp = document.createElement('canvas');
        tmp.width = beforeFrame.width;
        tmp.height = beforeFrame.height;
        tmp.getContext('2d')?.putImageData(beforeImg, 0, 0);
        ctx.drawImage(tmp, 0, 0, beforeFrame.width * splitPos, beforeFrame.height, 0, 0, splitPx, height);
      }
      ctx.fillStyle = '#EE2B5B';
      ctx.fillRect(splitPx - 1, 0, 2, height);
    }

    if (overlayFrame && overlayFrame.rgba.length === overlayFrame.width * overlayFrame.height * 4) {
      const tmp = document.createElement('canvas');
      tmp.width = overlayFrame.width;
      tmp.height = overlayFrame.height;
      tmp.getContext('2d')?.putImageData(
        new ImageData(toClamped(overlayFrame.rgba), overlayFrame.width, overlayFrame.height),
        0,
        0,
      );
      ctx.drawImage(tmp, 0, 0, width, height);
    }
  }, [primaryFrame, afterFrame, beforeFrame, overlayFrame, compareMode, splitPos]);

  useEffect(() => {
    const rCanvas = regionCanvasRef.current;
    if (
      !rCanvas ||
      !regionFrame ||
      compareMode !== 'none' ||
      regionFrame.rgba.length !== regionFrame.width * regionFrame.height * 4
    ) {
      return;
    }
    if (rCanvas.width !== regionFrame.width || rCanvas.height !== regionFrame.height) {
      rCanvas.width = regionFrame.width;
      rCanvas.height = regionFrame.height;
    }
    const ctx = rCanvas.getContext('2d');
    if (!ctx) return;
    const clamped =
      regionFrame.rgba.buffer instanceof ArrayBuffer
        ? new Uint8ClampedArray(
            regionFrame.rgba.buffer,
            regionFrame.rgba.byteOffset,
            regionFrame.rgba.byteLength,
          )
        : new Uint8ClampedArray(regionFrame.rgba);
    ctx.putImageData(new ImageData(clamped, regionFrame.width, regionFrame.height), 0, 0);
  }, [regionFrame, compareMode]);

  const handleWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    const nextZoom = Math.min(16, Math.max(0.1, zoom * factor));
    if (nextZoom === zoom) return;
    const container = containerRef.current;
    if (container) {
      const rect = container.getBoundingClientRect();
      const mx = e.clientX - (rect.left + rect.width / 2);
      const my = e.clientY - (rect.top + rect.height / 2);
      const ratio = nextZoom / zoom;
      onPanChange({
        x: mx - (mx - pan.x) * ratio,
        y: my - (my - pan.y) * ratio,
      });
    }
    onZoomChange(nextZoom);
  };

  const handleCropPointerDown = (
    e: React.MouseEvent,
    mode: 'move' | 'nw' | 'ne' | 'sw' | 'se',
  ) => {
    e.stopPropagation();
    setCropDrag({
      mode,
      startX: e.clientX,
      startY: e.clientY,
      origRect: { ...crop.rect },
    });
  };

  const updateCropDrag = (clientX: number, clientY: number, commit: boolean) => {
    if (!cropDrag || !canvasRef.current) return;
    const box = canvasRef.current.getBoundingClientRect();
    const dx = (clientX - cropDrag.startX) / Math.max(box.width, 1);
    const dy = (clientY - cropDrag.startY) / Math.max(box.height, 1);
    const o = cropDrag.origRect;
    let { x, y, width, height } = o;

    if (cropDrag.mode === 'move') {
      x = Math.min(1 - width, Math.max(0, o.x + dx));
      y = Math.min(1 - height, Math.max(0, o.y + dy));
    } else if (cropDrag.mode === 'nw') {
      const nx = Math.min(o.x + o.width - 0.08, Math.max(0, o.x + dx));
      const ny = Math.min(o.y + o.height - 0.08, Math.max(0, o.y + dy));
      width = o.x + o.width - nx;
      height = o.y + o.height - ny;
      x = nx;
      y = ny;
    } else if (cropDrag.mode === 'ne') {
      const ny = Math.min(o.y + o.height - 0.08, Math.max(0, o.y + dy));
      width = Math.min(1 - o.x, Math.max(0.08, o.width + dx));
      height = o.y + o.height - ny;
      y = ny;
    } else if (cropDrag.mode === 'sw') {
      const nx = Math.min(o.x + o.width - 0.08, Math.max(0, o.x + dx));
      width = o.x + o.width - nx;
      height = Math.min(1 - o.y, Math.max(0.08, o.height + dy));
      x = nx;
    } else if (cropDrag.mode === 'se') {
      width = Math.min(1 - o.x, Math.max(0.08, o.width + dx));
      height = Math.min(1 - o.y, Math.max(0.08, o.height + dy));
    }
    onCropRectChange({ x, y, width, height }, commit);
  };

  return (
    <main
      ref={containerRef}
      onWheel={handleWheel}
      onMouseDown={(e) => {
        if (maskDrawArmed && canvasRef.current && e.button === 0) {
          const box = canvasRef.current.getBoundingClientRect();
          if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
            const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
            const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
            if (customMaskUi.armedTool === 'color-range') {
              onMaskColorPick(nx, ny);
            } else if (customMaskUi.armedTool === 'brush') {
              setMaskDrag({ kind: 'brush', points: [[nx, ny]] });
            } else if (customMaskUi.armedTool === 'linear') {
              setMaskDrag({ kind: 'linear', start: [nx, ny], end: [nx, ny] });
            } else if (customMaskUi.armedTool === 'radial') {
              setMaskDrag({ kind: 'radial', center: [nx, ny], edge: [nx, ny] });
            }
            return;
          }
        }
        if ((pointPicking || canvasTool === 'remove') && canvasRef.current && e.button === 0) {
          const box = canvasRef.current.getBoundingClientRect();
          if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
            const nx = (e.clientX - box.left) / box.width;
            const ny = (e.clientY - box.top) / box.height;
            if (pointPicking) {
              onPointColorPick(nx, ny);
            } else {
              onRemoveClick(nx, ny);
            }
            return;
          }
        }
        if (compareMode === 'split' && canvasRef.current) {
          const box = canvasRef.current.getBoundingClientRect();
          const splitClientX = box.left + box.width * splitPos;
          if (Math.abs(e.clientX - splitClientX) < 12) {
            setDraggingSplit(true);
            return;
          }
        }
        setPanDrag({ startX: e.clientX, startY: e.clientY, origX: pan.x, origY: pan.y });
      }}
      onMouseMove={(e) => {
        if (maskDrawArmed && canvasRef.current) {
          const box = canvasRef.current.getBoundingClientRect();
          const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
          const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
          setMaskHover([nx, ny]);
          if (maskDrag) {
            if (maskDrag.kind === 'brush') {
              const last = maskDrag.points[maskDrag.points.length - 1];
              if (!last || Math.hypot(nx - last[0], ny - last[1]) >= 0.008) {
                if (maskDrag.points.length < 120) {
                  setMaskDrag({ kind: 'brush', points: [...maskDrag.points, [nx, ny]] });
                }
              }
            } else if (maskDrag.kind === 'linear') {
              setMaskDrag({ ...maskDrag, end: [nx, ny] });
            } else if (maskDrag.kind === 'radial') {
              setMaskDrag({ ...maskDrag, edge: [nx, ny] });
            }
            return;
          }
        } else if (maskHover) {
          setMaskHover(null);
        }
        if (draggingSplit && canvasRef.current) {
          const box = canvasRef.current.getBoundingClientRect();
          setSplitPos(Math.min(0.98, Math.max(0.02, (e.clientX - box.left) / box.width)));
        } else if (cropDrag) {
          updateCropDrag(e.clientX, e.clientY, false);
        } else if (panDrag) {
          onPanChange({
            x: panDrag.origX + (e.clientX - panDrag.startX),
            y: panDrag.origY + (e.clientY - panDrag.startY),
          });
        }
      }}
      onMouseUp={(e) => {
        if (maskDrag) {
          if (maskDrag.kind === 'brush' && maskDrag.points.length > 0) {
            onCommitMaskGeometry({
              kind: 'brush',
              points: maskDrag.points,
              radius: customMaskUi.brushRadius,
              feather: customMaskUi.feather,
              density: customMaskUi.density,
            });
          } else if (
            maskDrag.kind === 'linear' &&
            Math.hypot(maskDrag.end[0] - maskDrag.start[0], maskDrag.end[1] - maskDrag.start[1]) > 0.01
          ) {
            onCommitMaskGeometry({
              kind: 'linear',
              start: maskDrag.start,
              end: maskDrag.end,
              feather: customMaskUi.feather,
              density: customMaskUi.density,
            });
          } else if (maskDrag.kind === 'radial') {
            const rx = Math.max(0.03, Math.abs(maskDrag.edge[0] - maskDrag.center[0]));
            const ry = Math.max(0.03, Math.abs(maskDrag.edge[1] - maskDrag.center[1]));
            onCommitMaskGeometry({
              kind: 'radial',
              center: maskDrag.center,
              radii: [Math.min(1, rx), Math.min(1, ry)],
              feather: customMaskUi.feather,
              density: customMaskUi.density,
            });
          }
          setMaskDrag(null);
        }
        if (cropDrag) {
          updateCropDrag(e.clientX, e.clientY, true);
        }
        setDraggingSplit(false);
        setPanDrag(null);
        setCropDrag(null);
      }}
      onMouseLeave={() => {
        setMaskHover(null);
        setMaskDrag(null);
        setDraggingSplit(false);
        setPanDrag(null);
        setCropDrag(null);
      }}
      className="flex-1 relative bg-black overflow-hidden flex items-center justify-center select-none"
    >
      {/* Top-left floating tool pill (液化 / 修补) */}
      {primaryFrame && (
        <div className="absolute top-3 left-3 z-20 flex flex-col items-start gap-2">
          <div className="flex items-center bg-[#1C1C20]/95 border border-[#2C2C34] rounded-lg p-1 gap-1 shadow-lg">
            <button
              type="button"
              onClick={() => onCanvasToolChange(canvasTool === 'liquify' ? 'none' : 'liquify')}
              title="液化工具（UI预览）"
              className={`w-7 h-7 rounded flex items-center justify-center transition ${
                canvasTool === 'liquify'
                  ? 'bg-[#EE2B5B] text-white'
                  : 'text-[#B4B4C0] hover:bg-[#2A2A32] hover:text-white'
              }`}
            >
              <Droplet className="w-3.5 h-3.5" />
            </button>
            <div className="w-px h-4 bg-[#2E2E36]" />
            <button
              type="button"
              onClick={() => onCanvasToolChange(canvasTool === 'remove' ? 'none' : 'remove')}
              title="污点消除 / 修补画笔"
              className={`w-7 h-7 rounded flex items-center justify-center transition ${
                canvasTool === 'remove'
                  ? 'bg-[#EE2B5B] text-white'
                  : 'text-[#B4B4C0] hover:bg-[#2A2A32] hover:text-white'
              }`}
            >
              <Eraser className="w-3.5 h-3.5" />
            </button>
          </div>

          {canvasTool === 'liquify' && (
            <div
              onMouseDown={(e) => e.stopPropagation()}
              className="w-60 rounded-lg bg-[#1A1A1E]/95 border border-[#2D2D36] shadow-2xl p-3 space-y-2.5 text-xs backdrop-blur"
            >
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-1.5">
                  <span className="font-medium text-white">液化</span>
                  <span className="px-1 py-px text-[9px] rounded border border-[#44444E] text-[#9A9AA6]">
                    暂未接入引擎
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => onCanvasToolChange('none')}
                  className="text-[#7E7E8A] hover:text-white"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
              <div className="grid grid-cols-4 gap-1">
                {LIQUIFY_MODES.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => onUpdateTuringUi({ liquifyTool: m.id })}
                    className={`py-1 rounded text-[10px] border transition ${
                      turingUi.liquifyTool === m.id
                        ? 'border-[#EE2B5B] bg-[#2D1820] text-white'
                        : 'border-[#2A2A32] bg-[#131315] text-[#9A9AA6] hover:text-white'
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
              <ResetSlider
                label="大小"
                value={turingUi.liquifySize}
                min={5}
                max={200}
                step={1}
                defaultValue={45}
                onChange={(v) => onUpdateTuringUi({ liquifySize: v })}
              />
              <ResetSlider
                label="压力"
                value={turingUi.liquifyPressure}
                min={1}
                max={100}
                step={1}
                defaultValue={50}
                onChange={(v) => onUpdateTuringUi({ liquifyPressure: v })}
              />
              <ResetSlider
                label="速率"
                value={turingUi.liquifyRate}
                min={1}
                max={100}
                step={1}
                defaultValue={60}
                onChange={(v) => onUpdateTuringUi({ liquifyRate: v })}
              />
              <TuringSwitch
                label="固定边缘"
                checked={turingUi.liquifyPinEdges}
                onChange={(v) => onUpdateTuringUi({ liquifyPinEdges: v })}
              />
              <div className="grid grid-cols-2 gap-1.5 pt-1">
                <button
                  type="button"
                  onClick={() => onCanvasToolChange('none')}
                  className="py-1 rounded bg-[#24242A] text-[#D2D2DA] text-[11px]"
                >
                  取消
                </button>
                <button
                  type="button"
                  onClick={() => onCanvasToolChange('none')}
                  className="py-1 rounded bg-[#EE2B5B] text-white font-medium text-[11px]"
                >
                  确认
                </button>
              </div>
            </div>
          )}

          {canvasTool === 'remove' && (
            <div
              onMouseDown={(e) => e.stopPropagation()}
              className="w-60 rounded-lg bg-[#1A1A1E]/95 border border-[#2D2D36] shadow-2xl p-3 space-y-2 text-xs backdrop-blur"
            >
              <div className="flex items-center justify-between">
                <span className="font-medium text-white">修补 / 污点消除</span>
                <button
                  type="button"
                  onClick={() => onCanvasToolChange('none')}
                  className="text-[#7E7E8A] hover:text-white"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
              <div className="grid grid-cols-3 gap-1">
                {(
                  [
                    { id: 'spot', label: '智能消除' },
                    { id: 'patch', label: '修补' },
                    { id: 'stamp', label: '仿制图章' },
                  ] as const
                ).map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => onUpdateTuringUi({ repairMode: m.id })}
                    className={`py-1 rounded text-[10px] border transition ${
                      turingUi.repairMode === m.id
                        ? 'border-[#EE2B5B] bg-[#2D1820] text-white'
                        : 'border-[#2A2A32] bg-[#131315] text-[#9A9AA6]'
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
              <ResetSlider
                label="大小"
                value={turingUi.repairSize}
                min={5}
                max={120}
                step={1}
                defaultValue={28}
                onChange={(v) => onUpdateTuringUi({ repairSize: v })}
              />
              <ResetSlider
                label="密度"
                value={turingUi.repairDensity}
                min={0}
                max={100}
                step={1}
                defaultValue={65}
                onChange={(v) => onUpdateTuringUi({ repairDensity: v })}
              />
              <ResetSlider
                label="压力"
                value={turingUi.repairPressure}
                min={1}
                max={100}
                step={1}
                defaultValue={85}
                onChange={(v) => onUpdateTuringUi({ repairPressure: v })}
              />
              <TuringSwitch
                label="显示参考线"
                checked={turingUi.repairShowGuides}
                onChange={(v) => onUpdateTuringUi({ repairShowGuides: v })}
              />
              <p className="text-[10px] text-[#8E8E98] leading-snug">
                点击画布瑕疵位置即可调用引擎执行无痕修补。
              </p>
            </div>
          )}
        </div>
      )}

      {/* Top-right floating Presets bar & drawer */}
      {primaryFrame && (
        <div
          onMouseDown={(e) => e.stopPropagation()}
          className="absolute top-3 right-3 z-20 flex flex-col items-end"
        >
          <div className="h-8 px-2.5 rounded-md bg-[#1C1C20]/95 border border-[#2C2C34] flex items-center gap-3 text-xs text-[#E2E2EA] shadow-lg">
            <button
              type="button"
              onClick={() => setPresetOpen((v) => !v)}
              className="hover:text-white font-medium"
            >
              预设
            </button>
            <button
              type="button"
              onClick={() => setPresetOpen((v) => !v)}
              className="text-[#8E8E98] hover:text-white"
              title="管理预设"
            >
              <MoreHorizontal className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setPresetOpen((v) => !v)}
              className="text-[#8E8E98] hover:text-white"
              title={presetOpen ? '收起预设面板' : '展开预设面板'}
            >
              {presetOpen ? (
                <ChevronRight className="w-3.5 h-3.5" />
              ) : (
                <ChevronLeft className="w-3.5 h-3.5" />
              )}
            </button>
          </div>

          {presetOpen && (
            <div className="mt-1.5 w-60 rounded-lg bg-[#1A1A1E]/95 border border-[#2E2E36] shadow-2xl p-2.5 space-y-2.5 backdrop-blur">
              <form
                className="flex gap-1"
                onSubmit={(e) => {
                  e.preventDefault();
                  if (!presetName.trim()) return;
                  onSavePreset(presetName.trim());
                  setPresetName('');
                }}
              >
                <input
                  type="text"
                  value={presetName}
                  onChange={(e) => setPresetName(e.target.value)}
                  placeholder="新预设名称..."
                  className="flex-1 min-w-0 bg-[#111113] border border-[#2C2C34] focus:border-[#EE2B5B] rounded px-2 py-1 text-xs outline-none text-white"
                />
                <button
                  type="submit"
                  className="px-2 py-1 rounded bg-[#EE2B5B] hover:bg-[#FF3B6B] text-white text-xs font-medium flex items-center gap-0.5 shrink-0"
                >
                  <Plus className="w-3 h-3" />
                  <span>保存</span>
                </button>
              </form>

              <div className="max-h-56 overflow-y-auto space-y-1">
                {presets.length === 0 ? (
                  <div className="text-[11px] text-[#6E6E78] text-center py-4">
                    暂无本地预设，可输入名称保存当前参数
                  </div>
                ) : (
                  presets.map((preset) => (
                    <div
                      key={preset.path}
                      className="flex items-center justify-between gap-1 bg-[#141416] border border-[#26262E] hover:border-[#EE2B5B]/70 rounded px-2 py-1.5"
                    >
                      <button
                        type="button"
                        onClick={() => onApplyPreset(preset.path)}
                        className="flex-1 text-left text-xs text-[#E8E8EE] hover:text-white truncate"
                      >
                        {preset.name}
                      </button>
                      <button
                        type="button"
                        onClick={() => onDeletePreset(preset.path)}
                        className="text-[#787882] hover:text-[#EE2B5B] p-0.5"
                        title="删除预设"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  ))
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Main Canvas or Empty Turing Workspace */}
      {!primaryFrame ? (
        <div className="flex flex-col items-center gap-3 text-[#787882]">
          <div className="w-16 h-16 rounded-2xl bg-[#161619] border border-[#26262C] flex items-center justify-center shadow-lg">
            <Sparkles className="w-8 h-8 text-[#EE2B5B]" />
          </div>
          <p className="text-xs text-[#8E8E98]">图灵风格本地精修 — 添加照片以开始</p>
          <div className="flex items-center gap-2 mt-1">
            <button
              type="button"
              onClick={onAddPhotos}
              className="h-8 px-3.5 rounded-md bg-[#EE2B5B] hover:bg-[#FF3B6B] text-white text-xs font-medium flex items-center gap-1.5 transition"
            >
              <ImagePlus className="w-3.5 h-3.5" />
              <span>导入图片</span>
            </button>
            <button
              type="button"
              onClick={onAddFolder}
              className="h-8 px-3.5 rounded-md bg-[#202025] hover:bg-[#2A2A32] border border-[#2E2E36] text-[#D8D8E0] text-xs flex items-center gap-1.5 transition"
            >
              <FolderOpen className="w-3.5 h-3.5 text-[#E5A93B]" />
              <span>导入文件夹</span>
            </button>
          </div>
        </div>
      ) : (
        <div
          className="relative shadow-2xl overflow-hidden"
          style={{
            transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
            transformOrigin: 'center center',
            cursor:
              maskDrawArmed || pointPicking || canvasTool === 'remove'
                ? customMaskUi.armedTool === 'brush'
                  ? 'none'
                  : 'crosshair'
                : panDrag
                  ? 'grabbing'
                  : 'grab',
          }}
        >
          <canvas
            ref={canvasRef}
            className="max-w-[calc(100vw-385px)] max-h-[calc(100vh-195px)] block"
            style={{ imageRendering: zoom >= 4 ? 'pixelated' : 'auto' }}
          />

          {regionFrame &&
            compareMode === 'none' &&
            regionFrame.fullWidth > 0 &&
            regionFrame.fullHeight > 0 && (
              <canvas
                ref={regionCanvasRef}
                className="absolute pointer-events-none block"
                style={{
                  left: `${(regionFrame.originX / regionFrame.fullWidth) * 100}%`,
                  top: `${(regionFrame.originY / regionFrame.fullHeight) * 100}%`,
                  width: `${(regionFrame.width / regionFrame.fullWidth) * 100}%`,
                  height: `${(regionFrame.height / regionFrame.fullHeight) * 100}%`,
                  imageRendering: zoom >= 4 ? 'pixelated' : 'auto',
                }}
              />
            )}

          {/* Custom Mask Overlay + Live Drag Guides + Brush Cursor */}
          {(maskDrawArmed ||
            (customMaskUi.overlay &&
              (customMaskUi.areaScope === 'custom' ||
                (customMaskUi.areaScope === 'other' && customMaskUi.otherTarget !== 'bg')) &&
              customMaskUi.selectedSlot !== null)) && (() => {
            const svgW = primaryFrame.width;
            const svgH = primaryFrame.height;
            const minEdge = Math.min(svgW, svgH);
            const unitStroke = Math.max(1.5, minEdge * 0.0025);
            const ptR = Math.max(4, minEdge * 0.006);
            return (
              <svg
                viewBox={`0 0 ${svgW} ${svgH}`}
                className="absolute inset-0 w-full h-full pointer-events-none"
              >
                {customMaskUi.overlay &&
                  customMaskUi.selectedSlot !== null &&
                  customMaskUi.document.slots[customMaskUi.selectedSlot]?.components.map((comp, idx) => {
                    const g = comp.geometry;
                    const fill =
                      comp.operation === 'subtract' ? 'rgba(40, 120, 255, 0.25)' : 'rgba(255, 64, 96, 0.35)';
                    if (g.kind === 'brush') {
                      const d = g.points
                        .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt[0] * svgW} ${pt[1] * svgH}`)
                        .join(' ');
                      return (
                        <path
                          key={idx}
                          d={d}
                          fill="none"
                          stroke={fill}
                          strokeWidth={Math.max(4, g.radius * 2 * minEdge)}
                          strokeLinecap="round"
                          strokeLinejoin="round"
                        />
                      );
                    }
                    if (g.kind === 'radial') {
                      return (
                        <ellipse
                          key={idx}
                          cx={g.center[0] * svgW}
                          cy={g.center[1] * svgH}
                          rx={g.radii[0] * svgW}
                          ry={g.radii[1] * svgH}
                          fill={fill}
                          stroke="rgba(255, 255, 255, 0.75)"
                          strokeWidth={unitStroke}
                        />
                      );
                    }
                    if (g.kind === 'linear') {
                      return (
                        <g key={idx}>
                          <line
                            x1={g.start[0] * svgW}
                            y1={g.start[1] * svgH}
                            x2={g.end[0] * svgW}
                            y2={g.end[1] * svgH}
                            stroke="#EE2B5B"
                            strokeWidth={unitStroke * 1.3}
                          />
                          <circle cx={g.start[0] * svgW} cy={g.start[1] * svgH} r={ptR} fill="#FFFFFF" stroke="#EE2B5B" strokeWidth={unitStroke} />
                          <circle cx={g.end[0] * svgW} cy={g.end[1] * svgH} r={ptR} fill="#EE2B5B" stroke="#FFFFFF" strokeWidth={unitStroke} />
                        </g>
                      );
                    }
                    return null;
                  })}

                {maskDrag?.kind === 'brush' && (
                  <path
                    d={maskDrag.points
                      .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt[0] * svgW} ${pt[1] * svgH}`)
                      .join(' ')}
                    fill="none"
                    stroke="rgba(238, 43, 91, 0.55)"
                    strokeWidth={Math.max(4, customMaskUi.brushRadius * 2 * minEdge)}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                )}

                {maskDrag?.kind === 'linear' && (
                  <g>
                    <line
                      x1={maskDrag.start[0] * svgW}
                      y1={maskDrag.start[1] * svgH}
                      x2={maskDrag.end[0] * svgW}
                      y2={maskDrag.end[1] * svgH}
                      stroke="#FFFFFF"
                      strokeWidth={unitStroke * 1.2}
                      strokeDasharray={`${ptR} ${ptR * 0.7}`}
                    />
                    <circle cx={maskDrag.start[0] * svgW} cy={maskDrag.start[1] * svgH} r={ptR} fill="#EE2B5B" />
                    <circle cx={maskDrag.end[0] * svgW} cy={maskDrag.end[1] * svgH} r={ptR} fill="#FFFFFF" />
                  </g>
                )}

                {maskDrag?.kind === 'radial' && (
                  <ellipse
                    cx={maskDrag.center[0] * svgW}
                    cy={maskDrag.center[1] * svgH}
                    rx={Math.max(ptR * 3, Math.abs(maskDrag.edge[0] - maskDrag.center[0]) * svgW)}
                    ry={Math.max(ptR * 3, Math.abs(maskDrag.edge[1] - maskDrag.center[1]) * svgH)}
                    fill="rgba(238, 43, 91, 0.22)"
                    stroke="#FFFFFF"
                    strokeWidth={unitStroke}
                    strokeDasharray={`${ptR} ${ptR * 0.7}`}
                  />
                )}

                {maskDrawArmed && customMaskUi.armedTool === 'brush' && maskHover && (
                  <circle
                    cx={maskHover[0] * svgW}
                    cy={maskHover[1] * svgH}
                    r={Math.max(4, customMaskUi.brushRadius * minEdge)}
                    fill="none"
                    stroke="#FFFFFF"
                    strokeWidth={unitStroke}
                  />
                )}
              </svg>
            );
          })()}

          {activeTab === 'crop' && (
            <div
              onMouseDown={(e) => handleCropPointerDown(e, 'move')}
              className="absolute border-2 border-white shadow-[0_0_0_9999px_rgba(0,0,0,0.52)] cursor-move"
              style={{
                left: `${crop.rect.x * 100}%`,
                top: `${crop.rect.y * 100}%`,
                width: `${crop.rect.width * 100}%`,
                height: `${crop.rect.height * 100}%`,
              }}
            >
              <div className="absolute inset-0 grid grid-cols-3 grid-rows-3 pointer-events-none">
                {Array.from({ length: 9 }).map((_, idx) => (
                  <div key={idx} className="border border-white/30" />
                ))}
              </div>
              {(['nw', 'ne', 'sw', 'se'] as const).map((corner) => (
                <div
                  key={corner}
                  onMouseDown={(e) => handleCropPointerDown(e, corner)}
                  className={`absolute w-3 h-3 bg-white border border-black ${
                    corner === 'nw'
                      ? '-top-1.5 -left-1.5 cursor-nwse-resize'
                      : corner === 'ne'
                        ? '-top-1.5 -right-1.5 cursor-nesw-resize'
                        : corner === 'sw'
                          ? '-bottom-1.5 -left-1.5 cursor-nesw-resize'
                          : '-bottom-1.5 -right-1.5 cursor-nwse-resize'
                  }`}
                />
              ))}
            </div>
          )}
        </div>
      )}

      {/* Bottom-left floating Zoom Pill */}
      {primaryFrame && (
        <div
          onMouseDown={(e) => e.stopPropagation()}
          className="absolute bottom-3 left-3 z-20"
        >
          <div className="h-7 px-2 rounded-md bg-[#1C1C20]/95 border border-[#2C2C34] flex items-center gap-1.5 text-[11px] text-[#D8D8E0] shadow-lg">
            <button
              type="button"
              onClick={onZoomFit}
              title="适应窗口"
              className="text-[#A6A6B2] hover:text-white"
            >
              <Maximize2 className="w-3 h-3" />
            </button>
            <button
              type="button"
              onClick={() => setZoomMenuOpen((v) => !v)}
              className="flex items-center gap-1 font-mono tabular-nums hover:text-white"
            >
              <span>{Math.round(zoom * 100)}%</span>
              <ChevronDown className="w-3 h-3 text-[#8E8E98]" />
            </button>
            {rendering && (
              <span className="text-[10px] text-[#EE2B5B] pl-1 border-l border-[#2E2E36]">
                渲染中...
              </span>
            )}
          </div>

          {zoomMenuOpen && (
            <div
              className="absolute left-0 bottom-8 w-28 rounded-lg bg-[#1E1E22] border border-[#303038] shadow-2xl py-1 text-xs z-50"
              onMouseLeave={() => setZoomMenuOpen(false)}
            >
              {[
                { label: '适应窗口', action: onZoomFit },
                { label: '50%', action: () => onZoomChange(0.5) },
                { label: '100%', action: () => onZoomChange(1.0) },
                { label: '200%', action: () => onZoomChange(2.0) },
                { label: '400%', action: () => onZoomChange(4.0) },
              ].map((item) => (
                <button
                  key={item.label}
                  type="button"
                  onClick={() => {
                    item.action();
                    setZoomMenuOpen(false);
                  }}
                  className="w-full px-3 py-1 text-left text-[#D8D8E0] hover:bg-[#2A2A32] hover:text-white"
                >
                  {item.label}
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Bottom-right floating View Mode Switcher */}
      {primaryFrame && (
        <div
          onMouseDown={(e) => e.stopPropagation()}
          className="absolute bottom-3 right-3 z-20 flex items-center gap-1.5"
        >
          <button
            type="button"
            onClick={() => onCycleCompare(compareMode === 'before' ? 'none' : 'before')}
            title="切换原图 / 单视图 (\\)"
            className={`h-7 px-2.5 rounded-md border text-[11px] flex items-center gap-1.5 transition shadow-lg ${
              compareMode === 'before'
                ? 'bg-[#2D1820] border-[#EE2B5B] text-[#EE2B5B]'
                : 'bg-[#1C1C20]/95 border-[#2C2C34] text-[#D8D8E0] hover:bg-[#26262C]'
            }`}
          >
            {compareMode === 'before' ? (
              <Eye className="w-3 h-3" />
            ) : (
              <Square className="w-3 h-3 fill-current" />
            )}
            <span>{compareMode === 'before' ? '原图对比' : '单视图'}</span>
          </button>

          <button
            type="button"
            onClick={() => onCycleCompare(compareMode === 'split' ? 'none' : 'split')}
            title="左右分屏对比"
            className={`w-7 h-7 rounded-md border flex items-center justify-center transition shadow-lg ${
              compareMode === 'split'
                ? 'bg-[#2D1820] border-[#EE2B5B] text-[#EE2B5B]'
                : 'bg-[#1C1C20]/95 border-[#2C2C34] text-[#D8D8E0] hover:bg-[#26262C]'
            }`}
          >
            <Columns2 className="w-3.5 h-3.5" />
          </button>
        </div>
      )}
    </main>
  );
};
