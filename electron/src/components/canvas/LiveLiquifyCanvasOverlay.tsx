import React, { useEffect, useRef } from 'react';
import type { TextureSlotState } from '../../viewport/AtomicPresenter';
import type { LiveGpuWarpGrid } from './webglRenderer';

const DRAG_VERT = `#version 300 es
precision highp float;
const vec2 POS[4] = vec2[4](vec2(-1.0,-1.0), vec2(1.0,-1.0), vec2(-1.0,1.0), vec2(1.0,1.0));
out vec2 v_uv;
void main() {
  vec2 p = POS[gl_VertexID];
  gl_Position = vec4(p, 0.0, 1.0);
  v_uv = vec2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
}`;

const DRAG_FRAG = `#version 300 es
precision highp float;
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_photo;
uniform sampler2D u_overview;
uniform sampler2D u_overlay;
uniform sampler2D u_grid;
uniform vec2 u_viewportCss;
uniform vec4 u_imgRectCss;
uniform vec4 u_afterRect;
uniform int u_hasOverview;
uniform int u_hasOverlay;

bool insideUv(vec2 uv) {
  return all(greaterThanEqual(uv, vec2(0.0))) && all(lessThanEqual(uv, vec2(1.0)));
}
vec2 alignTexelUv(sampler2D tex, vec2 uv) {
  vec2 size = max(vec2(textureSize(tex, 0)), vec2(1.0));
  return (clamp(uv * size - 0.5, vec2(0.0), size - 1.0) + 0.5) / size;
}
void main() {
  vec2 fragCss = v_uv * u_viewportCss;
  vec2 imgUv = (fragCss - u_imgRectCss.xy) / max(u_imgRectCss.zw, vec2(1e-6));
  if (!insideUv(imgUv)) {
    fragColor = vec4(0.0);
    return;
  }
  ivec2 gsz = max(textureSize(u_grid, 0), ivec2(1));
  vec2 fcoord = clamp(imgUv * vec2(gsz) - 0.5, vec2(0.0), vec2(gsz) - 1.0);
  ivec2 i0 = ivec2(floor(fcoord));
  ivec2 i1 = min(i0 + 1, gsz - 1);
  vec2 t = fcoord - vec2(i0);
  vec2 w00 = texelFetch(u_grid, i0, 0).xy;
  vec2 w10 = texelFetch(u_grid, ivec2(i1.x, i0.y), 0).xy;
  vec2 w01 = texelFetch(u_grid, ivec2(i0.x, i1.y), 0).xy;
  vec2 w11 = texelFetch(u_grid, i1, 0).xy;
  vec2 disp = mix(mix(w00, w10, t.x), mix(w01, w11, t.x), t.y);
  vec2 warpedUv = clamp(imgUv + disp, vec2(0.0), vec2(1.0));

  vec2 tileUv = (warpedUv - u_afterRect.xy) / max(u_afterRect.zw, vec2(1e-6));
  vec4 color;
  if (insideUv(tileUv)) {
    color = texture(u_photo, alignTexelUv(u_photo, tileUv));
  } else if (u_hasOverview == 1) {
    color = texture(u_overview, alignTexelUv(u_overview, warpedUv));
  } else {
    color = texture(u_photo, alignTexelUv(u_photo, clamp(tileUv, vec2(0.0), vec2(1.0))));
  }
  if (u_hasOverlay == 1) {
    vec4 ov = texture(u_overlay, alignTexelUv(u_overlay, imgUv));
    color.rgb = mix(color.rgb, ov.rgb, ov.a);
  }
  fragColor = vec4(color.rgb, 1.0);
}`;

interface LiveLiquifyCanvasOverlayProps {
  afterSlot: TextureSlotState | null;
  overviewSlot: TextureSlotState | null;
  overlaySlot: TextureSlotState | null;
  imageRect: { left: number; top: number; width: number; height: number };
  viewportSize: { width: number; height: number } | null;
  deltaGrid: LiveGpuWarpGrid | null;
  visible: boolean;
  zoom: number;
}

interface GlTexCache {
  tex: WebGLTexture;
  w: number;
  h: number;
  ref: Uint8Array | null;
  digest?: string;
  filter: number;
}

function makeTex(gl: WebGL2RenderingContext, unit: number, filter: number): GlTexCache {
  const tex = gl.createTexture()!;
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return { tex, w: 0, h: 0, ref: null, filter };
}

function uploadSlot(
  gl: WebGL2RenderingContext,
  cache: GlTexCache,
  unit: number,
  slot: TextureSlotState,
  magFilter: number,
) {
  if (slot.width <= 0 || slot.height <= 0 || slot.rgba.byteLength !== slot.width * slot.height * 4) return;
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, cache.tex);
  if (cache.filter !== magFilter) {
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, magFilter);
    cache.filter = magFilter;
  }
  if (cache.w === slot.width && cache.h === slot.height && cache.ref === slot.rgba && cache.digest === slot.contentDigest) {
    return;
  }
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
  if (cache.w === slot.width && cache.h === slot.height) {
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, slot.width, slot.height, gl.RGBA, gl.UNSIGNED_BYTE, slot.rgba);
  } else {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, slot.width, slot.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, slot.rgba);
  }
  cache.w = slot.width;
  cache.h = slot.height;
  cache.ref = slot.rgba;
  cache.digest = slot.contentDigest;
}

/**
 * Persistent viewport-aligned WebGL2 surface kept mounted for the entire Liquify session
 * so live dragging has zero context churn, zero ROI stretch jump when zoomed in,
 * and preserves the freeze protection mask overlay on top.
 */
export const LiveLiquifyCanvasOverlay: React.FC<LiveLiquifyCanvasOverlayProps> = React.memo(
  ({ afterSlot, overviewSlot, overlaySlot, imageRect, viewportSize, deltaGrid, visible, zoom }) => {
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const glRef = useRef<{
      gl: WebGL2RenderingContext;
      program: WebGLProgram;
      vao: WebGLVertexArrayObject;
      photoTex: GlTexCache;
      overviewTex: GlTexCache;
      overlayTex: GlTexCache;
      gridTex: WebGLTexture;
      gridW: number;
      gridH: number;
      uniforms: Record<string, WebGLUniformLocation | null>;
    } | null>(null);

    useEffect(() => () => {
      const st = glRef.current;
      if (!st) return;
      st.gl.deleteTexture(st.photoTex.tex);
      st.gl.deleteTexture(st.overviewTex.tex);
      st.gl.deleteTexture(st.overlayTex.tex);
      st.gl.deleteTexture(st.gridTex);
      st.gl.deleteVertexArray(st.vao);
      st.gl.deleteProgram(st.program);
      glRef.current = null;
    }, []);

    const active = Boolean(
      visible &&
      deltaGrid &&
      afterSlot &&
      afterSlot.width > 0 &&
      afterSlot.height > 0 &&
      viewportSize &&
      viewportSize.width > 0 &&
      viewportSize.height > 0 &&
      imageRect.width > 0 &&
      imageRect.height > 0,
    );

    useEffect(() => {
      const canvas = canvasRef.current;
      if (!canvas || !active || !afterSlot || !deltaGrid || !viewportSize) return;
      const dpr = Math.min(2.5, Math.max(1, window.devicePixelRatio || 1));
      const cw = Math.max(1, Math.round(viewportSize.width * dpr));
      const ch = Math.max(1, Math.round(viewportSize.height * dpr));
      if (canvas.width !== cw) canvas.width = cw;
      if (canvas.height !== ch) canvas.height = ch;

      let st = glRef.current;
      if (!st) {
        const gl = canvas.getContext('webgl2', { alpha: true, antialias: false, depth: false, premultipliedAlpha: false });
        if (!gl) return;
        const comp = (type: number, src: string) => {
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
        const vs = comp(gl.VERTEX_SHADER, DRAG_VERT);
        const fs = comp(gl.FRAGMENT_SHADER, DRAG_FRAG);
        if (!vs || !fs) return;
        const program = gl.createProgram()!;
        gl.attachShader(program, vs);
        gl.attachShader(program, fs);
        gl.linkProgram(program);
        gl.deleteShader(vs);
        gl.deleteShader(fs);
        if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
          gl.deleteProgram(program);
          return;
        }
        const vao = gl.createVertexArray()!;
        const photoTex = makeTex(gl, 0, gl.LINEAR);
        const overviewTex = makeTex(gl, 1, gl.LINEAR);
        const overlayTex = makeTex(gl, 2, gl.LINEAR);
        const gridTex = gl.createTexture()!;
        gl.activeTexture(gl.TEXTURE3);
        gl.bindTexture(gl.TEXTURE_2D, gridTex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.useProgram(program);
        gl.uniform1i(gl.getUniformLocation(program, 'u_photo'), 0);
        gl.uniform1i(gl.getUniformLocation(program, 'u_overview'), 1);
        gl.uniform1i(gl.getUniformLocation(program, 'u_overlay'), 2);
        gl.uniform1i(gl.getUniformLocation(program, 'u_grid'), 3);
        const uniforms: Record<string, WebGLUniformLocation | null> = {};
        for (const name of ['viewportCss', 'imgRectCss', 'afterRect', 'hasOverview', 'hasOverlay']) {
          uniforms[name] = gl.getUniformLocation(program, `u_${name}`);
        }
        st = { gl, program, vao, photoTex, overviewTex, overlayTex, gridTex, gridW: 0, gridH: 0, uniforms };
        glRef.current = st;
      }

      const { gl, uniforms: u } = st;
      if (gl.isContextLost()) return;
      const magFilter = zoom >= 4 ? gl.NEAREST : gl.LINEAR;
      uploadSlot(gl, st.photoTex, 0, afterSlot, magFilter);

      const hasOverview = Boolean(
        overviewSlot &&
        overviewSlot.width > 0 &&
        overviewSlot.height > 0 &&
        overviewSlot.version.photoEpoch === afterSlot.version.photoEpoch &&
        overviewSlot.version.geometryRevision === afterSlot.version.geometryRevision,
      );
      if (hasOverview && overviewSlot) {
        uploadSlot(gl, st.overviewTex, 1, overviewSlot, gl.LINEAR);
      }

      const hasOverlay = Boolean(
        overlaySlot &&
        overlaySlot.width > 0 &&
        overlaySlot.height > 0 &&
        overlaySlot.version.photoEpoch === afterSlot.version.photoEpoch &&
        overlaySlot.version.geometryRevision === afterSlot.version.geometryRevision,
      );
      if (hasOverlay && overlaySlot) {
        uploadSlot(gl, st.overlayTex, 2, overlaySlot, gl.LINEAR);
      }

      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, st.gridTex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
      if (st.gridW === deltaGrid.width && st.gridH === deltaGrid.height) {
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, deltaGrid.width, deltaGrid.height, gl.RG, gl.FLOAT, deltaGrid.data);
      } else {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG32F, deltaGrid.width, deltaGrid.height, 0, gl.RG, gl.FLOAT, deltaGrid.data);
        st.gridW = deltaGrid.width;
        st.gridH = deltaGrid.height;
      }

      const afterRect: [number, number, number, number] = [
        afterSlot.validRect.x / Math.max(1, afterSlot.fullSize.width),
        afterSlot.validRect.y / Math.max(1, afterSlot.fullSize.height),
        afterSlot.validRect.width / Math.max(1, afterSlot.fullSize.width),
        afterSlot.validRect.height / Math.max(1, afterSlot.fullSize.height),
      ];

      gl.viewport(0, 0, cw, ch);
      gl.useProgram(st.program);
      gl.bindVertexArray(st.vao);
      gl.uniform2f(u.viewportCss, viewportSize.width, viewportSize.height);
      gl.uniform4f(u.imgRectCss, imageRect.left, imageRect.top, imageRect.width, imageRect.height);
      gl.uniform4f(u.afterRect, ...afterRect);
      gl.uniform1i(u.hasOverview, hasOverview ? 1 : 0);
      gl.uniform1i(u.hasOverlay, hasOverlay ? 1 : 0);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.disable(gl.BLEND);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }, [
      active,
      afterSlot,
      overviewSlot,
      overlaySlot,
      imageRect.left,
      imageRect.top,
      imageRect.width,
      imageRect.height,
      viewportSize?.width,
      viewportSize?.height,
      deltaGrid,
      zoom,
    ]);

    return (
      <canvas
        ref={canvasRef}
        data-testid="pm-liquify-live-drag"
        className="absolute inset-0 w-full h-full pointer-events-none"
        style={{ opacity: active ? 1 : 0 }}
      />
    );
  },
);
LiveLiquifyCanvasOverlay.displayName = 'LiveLiquifyCanvasOverlay';
