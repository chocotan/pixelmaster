#pragma once
#include "uv_remap.h"
#include <stdexcept>
namespace pixelmaster::graph::frame_colorize_consumers {
using Halide::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;
struct Result { RGBA rgba; Expr valid; };
inline void check_valid(bool valid) { if (!valid) throw std::domain_error("frame_colorize selected finite F32 domain violation"); }
namespace detail {
using Stage = uv_remap::detail::Stage;
inline RGBA sample(Stage &s, const Sampler &fn, UVExpr uv, unsigned used) {
  if (!fn) throw std::invalid_argument("frame_colorize missing sampler");
  uv = s.inputs(uv);
  RGBA c = fn(s.seal(uv[0]), s.seal(uv[1]));
  uv_remap::detail::types(c);
  for (int k = 0; k < 4; ++k) if (used & (1u << k)) c[k] = s.let(c[k]);
  return c;
}
inline Expr fract(Stage &s, Expr x) { return s.sub(x, s.let(Halide::floor(x))); }
inline Expr mix(Stage &s, Expr a, Expr b, Expr t) { return s.add(s.mul(a, s.sub(1.f, t)), s.mul(b, t)); }
inline Expr step(Stage &s, Expr edge, Expr x) { return s.let(Halide::select(x >= edge, 1.f, 0.f)); }
inline Expr clamp(Stage &s, Expr x, Expr lo, Expr hi) { return s.let(Halide::clamp(x, lo, hi)); }
inline Result finish(Stage &s, RGBA rgba) { for (auto &v : rgba) v = s.seal(v); return {rgba, s.seal(s.valid)}; }
}
// rgb2hsv and hsv2rgb preserve the source vector expression order.
inline std::array<Expr,3> rgb2hsv(detail::Stage &s, const RGBA &c) {
  using Halide::Expr;
  auto K = [](float x){ return Expr(x); };
  Expr sbg = detail::step(s, c[2], c[1]);
  Expr p0 = detail::mix(s, c[2], c[1], sbg);
  Expr p1 = detail::mix(s, c[1], c[2], sbg);
  Expr p2 = detail::mix(s, K(-1.f), K(0.f), sbg);
  Expr p3 = detail::mix(s, K(2.f/3.f), K(-1.f/3.f), sbg);
  Expr sp = detail::step(s, p0, c[0]);
  Expr q0 = detail::mix(s, p0, c[0], sp);
  Expr q1 = p1; // mix(p.y,p.y,sp)
  Expr q2 = detail::mix(s, p3, p2, sp);
  Expr q3 = detail::mix(s, c[0], p0, sp);
  Expr d = s.sub(q0, s.let(Halide::min(q3, q1)));
  Expr e = Expr(1.0e-10f);
  Expr h = s.let(Halide::abs(s.add(q2, s.div(s.sub(q3, q1), s.add(s.mul(6.f, d), e)))));
  Expr sat = s.div(d, s.add(q0, e));
  return {h, sat, q0};
}
inline std::array<Expr,3> hsv2rgb(detail::Stage &s, Expr h, Expr sat, Expr v) {
  using Halide::Expr;
  float K[3] = {1.f, 2.f/3.f, 1.f/3.f};
  std::array<Expr,3> out;
  for (int k = 0; k < 3; ++k) {
    Expr p = s.let(Halide::abs(s.sub(s.mul(detail::fract(s, s.add(h, Expr(K[k]))), 6.f), 3.f)));
    Expr q = s.let(detail::clamp(s, s.sub(p, 1.f), 0.f, 1.f));
    out[k] = s.mul(v, detail::mix(s, Expr(1.f), q, sat));
  }
  return out;
}
// FrameColorize.frag complete supplied-input fragment body.
inline Result frame_colorize(const Sampler &source, const Sampler &frame_tex,
                             const Sampler &dominant, UVExpr uv, Expr hue_range,
                             Expr saturation_scale, Expr opacity,
                             UVExpr frame_scale, UVExpr frame_offset,
                             Expr src_scale, UVExpr src_offset) {
  uv_remap::detail::types(uv); uv_remap::detail::types(frame_scale);
  uv_remap::detail::types(frame_offset); uv_remap::detail::types(src_offset);
  uv_remap::detail::f32_type(hue_range); uv_remap::detail::f32_type(saturation_scale);
  uv_remap::detail::f32_type(opacity); uv_remap::detail::f32_type(src_scale);
  detail::Stage s;
  uv = s.inputs(uv);
  frame_scale = s.inputs(frame_scale); frame_offset = s.inputs(frame_offset); src_offset = s.inputs(src_offset);
  Expr hue = s.let(hue_range), sat_scale = s.let(saturation_scale);
  Expr op = s.let(opacity), scale = s.let(src_scale);
  RGBA dom = detail::sample(s, dominant, {Expr(.5f), Expr(.5f)}, 0x7u);
  UVExpr fuv{s.div(s.sub(uv[0], frame_offset[0]), frame_scale[0]),
             s.div(s.sub(uv[1], frame_offset[1]), frame_scale[1])};
  Expr finx = detail::step(s, Expr(0.f), fuv[0]);
  Expr finy = detail::step(s, Expr(0.f), fuv[1]);
  Expr fin1 = detail::step(s, fuv[0], Expr(1.f));
  Expr fin2 = detail::step(s, fuv[1], Expr(1.f));
  Expr fmask = s.mul(s.mul(finx, finy), s.mul(fin1, fin2));
  RGBA frame = detail::sample(s, frame_tex, {detail::clamp(s, fuv[0], 0.f, 1.f),
                                            detail::clamp(s, fuv[1], 0.f, 1.f)}, 0x9u);
  frame[3] = s.mul(frame[3], fmask);
  Expr denom = s.let(Halide::max(scale, Expr(1e-3f)));
  UVExpr suv{s.add(s.div(s.sub(s.sub(uv[0], Expr(.5f)), src_offset[0]), denom), Expr(.5f)),
             s.add(s.div(s.sub(s.sub(uv[1], Expr(.5f)), src_offset[1]), denom), Expr(.5f))};
  Expr sinx = detail::step(s, Expr(0.f), suv[0]);
  Expr siny = detail::step(s, Expr(0.f), suv[1]);
  Expr sin1 = detail::step(s, suv[0], Expr(1.f));
  Expr sin2 = detail::step(s, suv[1], Expr(1.f));
  Expr smask = s.mul(s.mul(sinx, siny), s.mul(sin1, sin2));
  RGBA src = detail::sample(s, source, {detail::clamp(s, suv[0], 0.f, 1.f),
                                        detail::clamp(s, suv[1], 0.f, 1.f)}, 0x7u);
  for (int k = 0; k < 3; ++k) src[k] = s.mul(src[k], smask);
  auto dh = rgb2hsv(s, dom);
  Expr t = s.mul(s.add(uv[0], uv[1]), Expr(.5f));
  Expr hoff = s.mul(s.sub(t, Expr(.5f)), hue);
  Expr h = detail::fract(s, s.add(dh[0], hoff));
  Expr sat = detail::clamp(s, s.mul(s.let(Halide::max(dh[1], Expr(.35f))), sat_scale), 0.f, 1.f);
  Expr v = frame[0];
  auto tint = hsv2rgb(s, h, sat, v);
  Expr a = detail::clamp(s, s.mul(frame[3], op), 0.f, 1.f);
  RGBA out;
  for (int k = 0; k < 3; ++k) out[k] = s.mul(detail::mix(s, src[k], tint[k], a), fmask);
  RGBA alpha_sample = detail::sample(s, source, uv, 0x8u);
  out[3] = alpha_sample[3];
  return detail::finish(s, out);
}
} // namespace
