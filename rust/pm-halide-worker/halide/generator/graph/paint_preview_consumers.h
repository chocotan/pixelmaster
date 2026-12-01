#pragma once
#include "uv_remap.h"
#include <stdexcept>

// Exact provided-input bodies of glsl/glsl/Paint/MaskGeometryPreview.frag and
// glsl/glsl/Paint/PatchPreview.frag. All samplers, varyings and uniforms are
// caller-supplied. No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::paint_preview_consumers {
using Halide::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;

// Read `valid` on the host after device completion. The source fragments have
// no discard and no device-side requirement.
struct Result { RGBA rgba; Expr valid; };

inline void check_valid(bool valid) {
  if (!valid)
    throw std::domain_error("paint_preview_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

inline void i32_type(const Expr &x) {
  if (!x.defined() || x.type() != Halide::Int(32))
    throw std::invalid_argument("paint_preview_consumers expects scalar Int32 uniform");
}

// All four callback components must be scalar F32. Only components the shader
// reads are let, so an unused channel cannot poison validity.
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing paint preview consumer sampler");
  uv = s.inputs(uv);
  RGBA rgba = callback(s.seal(uv[0]), s.seal(uv[1]));
  uv_remap::detail::types(rgba);
  for (int c = 0; c < 4; ++c)
    if (used & (1u << c)) rgba[c] = s.let(rgba[c]);
  return rgba;
}

inline Result finish(Stage &s, RGBA rgba) {
  for (auto &v : rgba) v = s.seal(v);
  return {rgba, s.seal(s.valid)};
}
} // namespace detail

// MaskGeometryPreview.frag:
// float maskWeight = texture2D(s_alphaMaskTexture, v_texcoordOutOriginal).r;
// vec4 bgColor = texture2D(s_originalTexture, v_texcoordOutOriginal);
// vec3 resultColor = mix(bgColor.rgb, u_maskGeometryColor.rgb, maskWeight * u_maskGeometryColor.a);
// gl_FragColor = vec4(resultColor, bgColor.a);
inline Result mask_geometry_preview(const Sampler &s_alphaMaskTexture,
                                    const Sampler &s_originalTexture,
                                    UVExpr uv, RGBA mask_geometry_color) {
  uv_remap::detail::types(uv);
  uv_remap::detail::types(mask_geometry_color);
  detail::Stage s;
  uv = s.inputs(uv);
  RGBA mgc;
  for (int k = 0; k < 4; ++k) mgc[k] = s.let(mask_geometry_color[k]);
  RGBA mask = detail::sample(s, s_alphaMaskTexture, uv, 0x1u);
  RGBA bg = detail::sample(s, s_originalTexture, uv, 0xfu);
  Expr w = s.mul(mask[0], mgc[3]);
  Expr inv_w = s.sub(1.0f, w);
  RGBA out;
  for (int k = 0; k < 3; ++k) {
    Expr t0 = s.mul(bg[k], inv_w);
    Expr t1 = s.mul(mgc[k], w);
    out[k] = s.add(t0, t1);
  }
  out[3] = bg[3];
  return detail::finish(s, out);
}

// PatchPreview.frag:
// vec4 srcColor = texture2D(s_srcTexture, v_texcoordSrc);
// vec4 dstColor = srcColor;
// if (v_texcoordDst.x > 0.0 && v_texcoordDst.x < 1.0 &&
//     v_texcoordDst.y > 0.0 && v_texcoordDst.y < 1.0) {
//   dstColor = texture2D(s_srcTexture, v_texcoordDst);
// }
// float maskAlpha = texture2D(s_maskTexture, v_texcoordMask).r;
// if (u_isReverseAlpha == 1) maskAlpha = 1.0 - maskAlpha;
// vec4 result = mix(srcColor, dstColor, maskAlpha * u_blendDegree);
// gl_FragColor = result;
inline Result patch_preview(const Sampler &s_srcTexture, const Sampler &s_maskTexture,
                            UVExpr uv_src, UVExpr uv_dst, UVExpr uv_mask,
                            Expr blend_degree, Expr is_reverse_alpha) {
  uv_remap::detail::types(uv_src);
  uv_remap::detail::types(uv_dst);
  uv_remap::detail::types(uv_mask);
  uv_remap::detail::f32_type(blend_degree);
  detail::i32_type(is_reverse_alpha);
  detail::Stage s;
  uv_src = s.inputs(uv_src);
  uv_dst = s.inputs(uv_dst);
  uv_mask = s.inputs(uv_mask);
  Expr bd = s.let(blend_degree);
  RGBA src = detail::sample(s, s_srcTexture, uv_src, 0xfu);
  Expr in_dst = (uv_dst[0] > 0.0f) && (uv_dst[0] < 1.0f) &&
                (uv_dst[1] > 0.0f) && (uv_dst[1] < 1.0f);
  detail::Stage s_dst;
  RGBA dst_sample = detail::sample(s_dst, s_srcTexture, uv_dst, 0xfu);
  s.valid = s.valid && Halide::select(in_dst, s_dst.seal(s_dst.valid), Halide::cast<bool>(true));
  RGBA dst;
  for (int k = 0; k < 4; ++k)
    dst[k] = s.let(Halide::select(in_dst, s_dst.seal(dst_sample[k]), src[k]));

  RGBA mask_s = detail::sample(s, s_maskTexture, uv_mask, 0x1u);
  Expr is_rev = (is_reverse_alpha == 1);
  detail::Stage s_rev;
  Expr rev_m = s_rev.seal(s_rev.sub(1.0f, mask_s[0]));
  s.valid = s.valid && Halide::select(is_rev, s_rev.seal(s_rev.valid), Halide::cast<bool>(true));
  Expr mask_a = s.let(Halide::select(is_rev, rev_m, mask_s[0]));
  Expr w = s.mul(mask_a, bd);
  Expr inv_w = s.sub(1.0f, w);
  RGBA out;
  for (int k = 0; k < 4; ++k) {
    Expr t0 = s.mul(src[k], inv_w);
    Expr t1 = s.mul(dst[k], w);
    out[k] = s.add(t0, t1);
  }
  return detail::finish(s, out);
}
} // namespace pixelmaster::graph::paint_preview_consumers
