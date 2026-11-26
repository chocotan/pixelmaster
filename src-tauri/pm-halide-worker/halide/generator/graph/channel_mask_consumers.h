#pragma once
#include "uv_remap.h"
#include <stdexcept>

namespace pixelmaster::graph::channel_mask_consumers {
using Halide::Expr;
using RGBA = uv_remap::RGBA;
using UV = uv_remap::UVExpr;
using Sampler = uv_remap::Sampler;
struct Result { RGBA rgba; Expr valid; }; // Read valid on the host after device completion.
inline void check_valid(bool valid) {
  if (!valid) throw std::domain_error("channel_mask_consumers selected finite F32 domain violation");
}
namespace detail {
using Stage = uv_remap::detail::Stage;
// All four callback components must be F32; only components the shader reads are let.
inline RGBA sample(Stage &s, const Sampler &fn, UV uv) {
  if (!fn) throw std::invalid_argument("channel_mask_consumers requires a sampler");
  RGBA c = fn(uv[0], uv[1]);
  uv_remap::detail::types(c);
  return c;
}
inline Result finish(Stage &s, RGBA out) {
  for (auto &v : out) v = s.seal(v);
  return {out, s.seal(s.valid)};
}
} // namespace detail

// SmartSelectMask: both textures use the provided source UV.
inline Result smart_select(const Sampler &source, const Sampler &mask, UV src_uv, int kind) {
  uv_remap::detail::types(src_uv);
  detail::Stage s;
  src_uv = s.inputs(src_uv);
  RGBA src = detail::sample(s, source, src_uv);
  RGBA msk = detail::sample(s, mask, src_uv);
  Expr result = Expr(0.f);
  if (kind == 0) {
    Expr r = s.let(msk[0]);
    result = s.let(Halide::clamp(r, 0.f, 1.f));
  } else if (kind == 1 || kind == 2) {
    Expr src_r = s.let(src[0]);
    Expr msk_r = s.let(msk[0]);
    Expr sum = kind == 1 ? s.add(src_r, msk_r) : s.sub(src_r, msk_r);
    result = s.let(Halide::clamp(sum, 0.f, 1.f));
  }
  return detail::finish(s, {result, Expr(0.f), Expr(0.f), Expr(1.f)});
}

// CheckMaxChannel: current and last are read at the same provided source UV.
inline Result check_max_channel(const Sampler &current, const Sampler &last, UV src_uv, Expr u_max) {
  uv_remap::detail::types(src_uv);
  uv_remap::detail::f32_type(u_max);
  detail::Stage s;
  u_max = s.let(u_max);
  src_uv = s.inputs(src_uv);
  RGBA cur = detail::sample(s, current, src_uv);
  RGBA prev = detail::sample(s, last, src_uv);
  Expr cur_r = s.let(cur[0]);
  Expr last_r = s.let(prev[0]);
  Expr upper = s.let(Halide::max(last_r, u_max));
  Expr result = s.let(Halide::clamp(cur_r, 0.f, upper));
  s.valid = s.valid && u_max >= 0.f; // finite upper >= 0 is the declared domain.
  return detail::finish(s, {result, Expr(0.f), Expr(0.f), Expr(1.f)});
}

// WaterMask: skin R uses mask UV; water RGBA uses the independent water UV.
inline Result water_mask(const Sampler &water, const Sampler &skin,
                         UV water_uv, UV mask_uv, Expr control_opacity) {
  uv_remap::detail::types(water_uv);
  uv_remap::detail::types(mask_uv);
  uv_remap::detail::f32_type(control_opacity);
  detail::Stage s;
  water_uv = s.inputs(water_uv);
  mask_uv = s.inputs(mask_uv);
  RGBA water_c = detail::sample(s, water, water_uv);
  RGBA skin_c = detail::sample(s, skin, mask_uv);
  Expr r = s.let(water_c[0]), g = s.let(water_c[1]);
  Expr b = s.let(water_c[2]), a = s.let(water_c[3]);
  Expr skin_r = s.let(skin_c[0]);
  Expr control = s.let(control_opacity);
  // Left association stays literal: an overflowing first product still meets *0.
  Expr first = s.mul(a, s.sub(1.f, skin_r));
  Expr alpha = s.mul(first, control);
  return detail::finish(s, {r, g, b, alpha});
}
} // namespace pixelmaster::graph::channel_mask_consumers
