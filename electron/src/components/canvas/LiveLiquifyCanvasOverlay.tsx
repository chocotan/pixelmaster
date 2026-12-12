import React, { useEffect, useRef } from 'react';
import type { RenderFrame } from '../../types/editor';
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
uniform sampler2D u_grid;
void main() {
  ivec2 gsz = max(textureSize(u_grid, 0), ivec2(1));
  vec2 fcoord = clamp(v_uv * vec2(gsz) - 0.5, vec2(0.0), vec2(gsz) - 1.0);
  ivec2 i0 = ivec2(floor(fcoord));
  ivec2 i1 = min(i0 + 1, gsz - 1);
  vec2 t = fcoord - vec2(i0);
  vec2 w00 = texelFetch(u_grid, i0, 0).xy;
  vec2 w10 = texelFetch(u_grid, ivec2(i1.x, i0.y), 0).xy;
  vec2 w01 = texelFetch(u_grid, ivec2(i0.x, i1.y), 0).xy;
  vec2 w11 = texelFetch(u_grid, i1, 0).xy;
  vec2 disp = mix(mix(w00, w10, t.x), mix(w01, w11, t.x), t.y);
  vec2 uv = clamp(v_uv + disp, vec2(0.0), vec2(1.0));
  fragColor = texture(u_photo, uv);
}`;

interface LiveLiquifyCanvasOverlayProps {
  baseFrame: RenderFrame;
  deltaGrid: LiveGpuWarpGrid;
}

/** Lightweight transient WebGL2 surface shown strictly while dragging Liquify before settled native render lands. */
export const LiveLiquifyCanvasOverlay: React.FC<LiveLiquifyCanvasOverlayProps> = React.memo(
  ({ baseFrame, deltaGrid }) => {
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const glRef = useRef<{
      gl: WebGL2RenderingContext;
      program: WebGLProgram;
      vao: WebGLVertexArrayObject;
      photoTex: WebGLTexture;
      gridTex: WebGLTexture;
      lastPhoto: Uint8Array | null;
    } | null>(null);

    useEffect(() => () => {
      const st = glRef.current;
      if (!st) return;
      st.gl.deleteTexture(st.photoTex);
      st.gl.deleteTexture(st.gridTex);
      st.gl.deleteVertexArray(st.vao);
      st.gl.deleteProgram(st.program);
      glRef.current = null;
    }, []);

    useEffect(() => {
      const canvas = canvasRef.current;
      if (!canvas || baseFrame.width <= 0 || baseFrame.height <= 0) return;
      if (canvas.width !== baseFrame.width) canvas.width = baseFrame.width;
      if (canvas.height !== baseFrame.height) canvas.height = baseFrame.height;
      let st = glRef.current;
      if (!st) {
        const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, depth: false });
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
        const photoTex = gl.createTexture()!;
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, photoTex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        const gridTex = gl.createTexture()!;
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, gridTex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.useProgram(program);
        gl.uniform1i(gl.getUniformLocation(program, 'u_photo'), 0);
        gl.uniform1i(gl.getUniformLocation(program, 'u_grid'), 1);
        st = { gl, program, vao, photoTex, gridTex, lastPhoto: null };
        glRef.current = st;
      }
      const { gl } = st;
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, st.photoTex);
      if (st.lastPhoto !== baseFrame.rgba) {
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, baseFrame.width, baseFrame.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, baseFrame.rgba);
        st.lastPhoto = baseFrame.rgba;
      }
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, st.gridTex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG32F, deltaGrid.width, deltaGrid.height, 0, gl.RG, gl.FLOAT, deltaGrid.data);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.useProgram(st.program);
      gl.bindVertexArray(st.vao);
      gl.disable(gl.BLEND);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }, [baseFrame, deltaGrid]);

    return (
      <canvas
        ref={canvasRef}
        data-testid="pm-liquify-live-drag"
        className="absolute inset-0 w-full h-full pointer-events-none"
      />
    );
  },
);
LiveLiquifyCanvasOverlay.displayName = 'LiveLiquifyCanvasOverlay';
