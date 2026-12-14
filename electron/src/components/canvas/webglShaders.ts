export const VERT_SRC = `#version 300 es
precision highp float;
const vec2 POS[4] = vec2[4](vec2(-1.0,-1.0), vec2(1.0,-1.0), vec2(-1.0,1.0), vec2(1.0,1.0));
out vec2 v_uv;
void main() {
  vec2 p = POS[gl_VertexID];
  gl_Position = vec4(p, 0.0, 1.0);
  v_uv = vec2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
}
`;

export const FRAG_SRC = `#version 300 es
precision highp float;
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_after;
uniform sampler2D u_neutral;
uniform sampler2D u_uncropped;
uniform sampler2D u_overlay;
uniform sampler2D u_overview;
uniform vec2 u_viewportCss;
uniform vec4 u_imgRectCss;
uniform vec3 u_bgColor;
uniform int u_compareMode;
uniform float u_splitPos;
uniform int u_hasAfter;
uniform vec4 u_afterRect;
uniform int u_hasOverview;
uniform int u_hasNeutral;
uniform vec4 u_neutralRect;
uniform int u_hasUncropped;
uniform vec4 u_uncroppedRect;
uniform int u_hasOverlay;
uniform int u_cropEditing;
uniform vec4 u_clonePreview;
uniform vec3 u_cloneSource;

bool insideUv(vec2 uv) {
  return all(greaterThanEqual(uv, vec2(0.0))) && all(lessThanEqual(uv, vec2(1.0)));
}
vec2 alignTexelUv(sampler2D tex, vec2 uv) {
  vec2 size = max(vec2(textureSize(tex, 0)), vec2(1.0));
  return (clamp(uv * size - 0.5, vec2(0.0), size - 1.0) + 0.5) / size;
}
vec4 sampleBilinearAligned(sampler2D tex, vec2 uv) {
  return texture(tex, alignTexelUv(tex, uv));
}
vec4 samplePhoto(vec2 imgUv, out bool available, out vec2 baseUv) {
  available = false;
  baseUv = imgUv;
  if (u_cropEditing == 1) {
    baseUv = u_uncroppedRect.xy + imgUv * u_uncroppedRect.zw;
    if (u_hasUncropped == 1 && insideUv(baseUv)) {
      available = true;
      return sampleBilinearAligned(u_uncropped, baseUv);
    }
  } else if (u_hasAfter == 1) {
    vec2 uv = (baseUv - u_afterRect.xy) / max(u_afterRect.zw, vec2(1e-6));
    if (insideUv(uv)) {
      available = true;
      return sampleBilinearAligned(u_after, uv);
    }
  }
  return vec4(u_bgColor, 1.0);
}
vec4 sampleOriginal(vec2 imgUv) {
  vec2 uv = (imgUv - u_neutralRect.xy) / max(u_neutralRect.zw, vec2(1e-6));
  if (u_hasNeutral == 0 || !insideUv(uv)) return vec4(u_bgColor, 1.0);
  vec4 color = sampleBilinearAligned(u_neutral, uv);
  return vec4(mix(u_bgColor, color.rgb, color.a), 1.0);
}
void main() {
  vec2 fragCss = v_uv * u_viewportCss;
  vec2 imgUv = (fragCss - u_imgRectCss.xy) / max(u_imgRectCss.zw, vec2(1e-6));
  if (!insideUv(imgUv)) { fragColor = vec4(u_bgColor, 1.0); return; }
  if (u_compareMode == 1) { fragColor = sampleOriginal(imgUv); return; }
  if (u_compareMode == 2) {
    float splitX = u_imgRectCss.x + u_splitPos * u_imgRectCss.z;
    if (abs(fragCss.x - splitX) <= 1.25) { fragColor = vec4(0.933, 0.169, 0.357, 1.0); return; }
    if (fragCss.x < splitX) { fragColor = sampleOriginal(imgUv); return; }
  }
  bool available;
  vec2 baseUv;
  vec4 color = samplePhoto(imgUv, available, baseUv);
  if (available && u_cropEditing == 0 && u_clonePreview.z > 0.0 && u_clonePreview.w > 0.0 && u_hasAfter == 1) {
    vec2 dCss = (imgUv - u_clonePreview.xy) * u_imgRectCss.zw;
    float rPx = u_clonePreview.z * max(min(u_imgRectCss.z, u_imgRectCss.w), 1.0);
    float distNorm = length(dCss) / max(rPx, 1e-3);
    if (distNorm <= 1.0) {
      vec2 srcImgUv = imgUv + u_cloneSource.xy;
      vec2 srcTexUv = (srcImgUv - u_afterRect.xy) / max(u_afterRect.zw, vec2(1e-6));
      bool hasSrc = false;
      vec4 srcCol = vec4(0.0);
      if (insideUv(srcTexUv)) {
        srcCol = sampleBilinearAligned(u_after, srcTexUv);
        hasSrc = true;
      } else if (u_hasOverview == 1 && insideUv(srcImgUv)) {
        srcCol = sampleBilinearAligned(u_overview, srcImgUv);
        hasSrc = true;
      }
      if (hasSrc) {
        float innerEdge = 1.0 - clamp(u_cloneSource.z, 0.0, 1.0) * 0.85;
        float radial = u_cloneSource.z <= 1e-4 ? 1.0 : 1.0 - smoothstep(innerEdge, 1.0, distNorm);
        color.rgb = mix(color.rgb, srcCol.rgb, clamp(radial * u_clonePreview.w, 0.0, 1.0));
      }
    }
  }
  if (available && u_hasOverlay == 1 && u_cropEditing == 0) {
    vec2 uv = imgUv;
    if (insideUv(uv)) {
      vec4 overlay = sampleBilinearAligned(u_overlay, uv);
      color.rgb = mix(color.rgb, overlay.rgb, overlay.a);
    }
  }
  fragColor = vec4(mix(u_bgColor, color.rgb, color.a), 1.0);
}
`;
