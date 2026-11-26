#pragma once
#include "uv_remap.h"
#include <stdexcept>

// Exact provided-input bodies of glsl/glsl/Paint/InvertColor.frag,
// glsl/glsl/Paint/IDPhotoTypesetting.frag and glsl/glsl/Paint/CustomizeWaterMark.frag.
// All samplers, varyings and scalar/int uniforms are caller-supplied.
// No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::paint_color_consumers {
using Halide::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;

// Read `valid` on the host after device completion. The source fragments have
// no discard and no device-side requirement.
struct Result { RGBA rgba; Expr valid; };

inline void check_valid(bool valid) {
  if (!valid)
    throw std::domain_error("paint_color_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

inline void i32_type(const Expr &x) {
  if (!x.defined() || x.type() != Halide::Int(32))
    throw std::invalid_argument("paint_color_consumers expects scalar Int32 uniform");
}

// All four callback components must be scalar F32. Only components the shader
// reads are let, so an unused channel cannot poison validity.
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing paint color consumer sampler");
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

// InvertColor.frag:
// vec3 colorContrast = 1.0 - texture2D(s_originalTexture, v_texcoordOut).rgb;
// gl_FragColor = vec4(colorContrast, 1.0);
inline Result invert_color(const Sampler &s_originalTexture, UVExpr uv) {
  uv_remap::detail::types(uv);
  detail::Stage s;
  uv = s.inputs(uv);
  RGBA src = detail::sample(s, s_originalTexture, uv, 0x7u);
  RGBA out;
  for (int k = 0; k < 3; ++k) out[k] = s.sub(1.0f, src[k]);
  out[3] = 1.0f;
  return detail::finish(s, out);
}

// IDPhotoTypesetting.frag:
// vec4 color = texture2D(s_texture, v_texcoordOut);
// if (color.a < 1.0) gl_FragColor = vec4(mix(vec3(1.0), color.rgb, color.a), 1.0);
// else gl_FragColor = color;
inline Result id_photo_typesetting(const Sampler &s_texture, UVExpr uv) {
  uv_remap::detail::types(uv);
  detail::Stage s;
  uv = s.inputs(uv);
  RGBA color = detail::sample(s, s_texture, uv, 0xfu);
  Expr lt1 = color[3] < 1.0f;
  detail::Stage s_lt;
  Expr one_minus_a = s_lt.sub(1.0f, color[3]);
  RGBA mixed;
  for (int k = 0; k < 3; ++k) {
    Expr t0 = s_lt.mul(1.0f, one_minus_a);
    Expr t1 = s_lt.mul(color[k], color[3]);
    mixed[k] = s_lt.seal(s_lt.add(t0, t1));
  }
  mixed[3] = 1.0f;
  s.valid = s.valid && Halide::select(lt1, s_lt.seal(s_lt.valid), Halide::cast<bool>(true));
  RGBA out;
  for (int k = 0; k < 4; ++k) out[k] = s.let(Halide::select(lt1, mixed[k], color[k]));
  return detail::finish(s, out);
}

// CustomizeWaterMark.frag:
// vec4 waterColor = texture2D(s_waterMaskTexture, v_texcoord);
// if (backgroundHasAlpha == 0) {
//   gl_FragColor = vec4(waterColor.rgb * maskAlpha, waterColor.a * maskAlpha);
// } else {
//   vec4 orgColor = texture2D(s_originalTexture, v_texcoordOrg);
//   waterColor *= maskAlpha;
//   orgColor.rgb *= orgColor.a;
//   vec3 finalRGB = waterColor.rgb + orgColor.rgb * (1.0 - waterColor.a);
//   float finalAlpha = waterColor.a + orgColor.a * (1.0 - waterColor.a);
//   float denominatorAlpha = max(finalAlpha, 0.0001);
//   gl_FragColor = vec4(finalRGB, denominatorAlpha);
// }
inline Result customize_watermark(const Sampler &s_waterMaskTexture,
                                  const Sampler &s_originalTexture,
                                  UVExpr uv, UVExpr uv_org,
                                  Expr mask_alpha, Expr background_has_alpha) {
  if (!s_originalTexture) throw std::invalid_argument("missing original texture sampler");
  uv_remap::detail::types(uv);
  uv_remap::detail::types(uv_org);
  uv_remap::detail::f32_type(mask_alpha);
  detail::i32_type(background_has_alpha);
  detail::Stage s;
  uv = s.inputs(uv);
  Expr ma = s.let(mask_alpha);
  RGBA water = detail::sample(s, s_waterMaskTexture, uv, 0xfu);
  RGBA wc;
  for (int k = 0; k < 4; ++k) wc[k] = s.mul(water[k], ma);
  Expr is_zero = (background_has_alpha == 0);

  detail::Stage s_bg;
  UVExpr uvo = s_bg.inputs(uv_org);
  RGBA org = detail::sample(s_bg, s_originalTexture, uvo, 0xfu);
  Expr one_minus_wa = s_bg.sub(1.0f, wc[3]);
  RGBA bg_out;
  for (int k = 0; k < 3; ++k) {
    Expr org_p = s_bg.mul(org[k], org[3]);
    Expr contrib = s_bg.mul(org_p, one_minus_wa);
    bg_out[k] = s_bg.seal(s_bg.add(wc[k], contrib));
  }
  Expr final_a = s_bg.add(wc[3], s_bg.mul(org[3], one_minus_wa));
  bg_out[3] = s_bg.seal( s_bg.let(Halide::max(final_a, 0.0001f)) );

  s.valid = s.valid && Halide::select(is_zero, Halide::cast<bool>(true), s_bg.seal(s_bg.valid));
  RGBA out;
  for (int k = 0; k < 4; ++k) out[k] = s.let(Halide::select(is_zero, wc[k], bg_out[k]));
  return detail::finish(s, out);
}
} // namespace pixelmaster::graph::paint_color_consumers
