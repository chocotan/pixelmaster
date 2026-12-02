#pragma once
#include "uv_remap.h"
#include <stdexcept>
namespace pixelmaster::graph::frame_dominant_color_consumers {
using Halide::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;
struct Result { RGBA rgba; Expr valid; };
inline void check_valid(bool valid) { if (!valid) throw std::domain_error("frame dominant color selected finite F32 domain violation"); }
namespace detail {
using Stage = uv_remap::detail::Stage;
inline RGBA sample(Stage &s, const Sampler &fn, UVExpr uv) {
  if (!fn) throw std::invalid_argument("frame dominant color requires a sampler");
  uv = s.inputs(uv);
  RGBA c = fn(s.seal(uv[0]), s.seal(uv[1]));
  uv_remap::detail::types(c);
  for (int k = 0; k < 3; ++k) c[k] = s.let(c[k]);
  return c;
}
inline Result finish(Stage &s, RGBA rgba) { for (auto &v : rgba) v = s.seal(v); return {rgba, s.seal(s.valid)}; }
}
// FrameDominantColor.frag: 24x24 uniform grid in j/i order. The shader writes
// one 1x1 output; callers realize this expression once.
inline Result dominant_color(const Sampler &source) {
  detail::Stage s;
  Expr inv = s.let(s.div(Expr(1.f), Expr(24.f)));
  Expr ar(0.f), ag(0.f), ab(0.f), total(0.f);
  for (int j = 0; j < 24; ++j) {
    for (int i = 0; i < 24; ++i) {
      Expr u = s.mul(s.add(Expr(float(i)), Expr(.5f)), inv);
      Expr v = s.mul(s.add(Expr(float(j)), Expr(.5f)), inv);
      RGBA c = detail::sample(s, source, {u, v});
      Expr maxc = s.let(Halide::max(c[0], s.let(Halide::max(c[1], c[2]))));
      Expr minc = s.let(Halide::min(c[0], s.let(Halide::min(c[1], c[2]))));
      Expr denom = s.let(Halide::max(maxc, Expr(1e-3f)));
      Expr sat = s.div(s.sub(maxc, minc), denom);
      Expr lum = s.let(s.sub(1.f, s.mul(2.f, Halide::abs(s.sub(maxc, .5f)))));
      lum = s.let(Halide::clamp(lum, 0.f, 1.f));
      Expr w = s.mul(s.add(s.mul(sat, 1.5f), .05f),
                     s.add(s.mul(lum, .5f), .5f));
      ar = s.add(ar, s.mul(c[0], w));
      ag = s.add(ag, s.mul(c[1], w));
      ab = s.add(ab, s.mul(c[2], w));
      total = s.add(total, w);
    }
  }
  Expr denom = s.let(Halide::max(total, Expr(1e-4f)));
  RGBA out{s.div(ar, denom), s.div(ag, denom), s.div(ab, denom), Expr(1.f)};
  return detail::finish(s, out);
}
// Resource-bounded form of the same source loop: a serial 24x24 RDom update
// preserving j/i order and every operation. The unrolled expression above is
// retained as the literal transcription, but callers should use this Func for
// JIT because 576 unrolled Stage nodes exceed the bounded compiler budget.
struct FuncResult { Halide::Func func; };
inline FuncResult dominant_color_func(const Sampler &source) {
  if (!source) throw std::invalid_argument("frame dominant color requires a sampler");
  Halide::Func acc("frame_dominant_acc");
  Halide::Var c("c");
  acc(c) = Expr(0.f);
  Halide::RDom r(0, 24, 0, 24);
  Halide::Expr inv = Expr(1.f / 24.f);
  Halide::Expr u = Halide::cast<float>(r.x) + (.5f);
  u = u * inv;
  Halide::Expr v = Halide::cast<float>(r.y) + (.5f);
  v = v * inv;
  RGBA col = source(u, v);
  uv_remap::detail::types(col);
  Halide::Expr mx = Halide::max(col[0], Halide::max(col[1], col[2]));
  Halide::Expr mn = Halide::min(col[0], Halide::min(col[1], col[2]));
  Halide::Expr sat = (mx - mn) / Halide::max(mx, Expr(1e-3f));
  Halide::Expr lum = Halide::clamp(1.f - 2.f * Halide::abs(mx - .5f), 0.f, 1.f);
  Halide::Expr w = (sat * 1.5f + .05f) * (lum * .5f + .5f);
  acc(c) += Halide::select(c == 0, col[0] * w,
             Halide::select(c == 1, col[1] * w,
             Halide::select(c == 2, col[2] * w,
             Halide::select(c == 3, w, Expr(0.f)))));
  acc.update(0).serial(r.x).serial(r.y);
  Halide::Func out("frame_dominant_out");
  Halide::Expr total = Halide::max(acc(3), Expr(1e-4f));
  Expr finite = Halide::is_finite(acc(0)) && Halide::is_finite(acc(1)) &&
                Halide::is_finite(acc(2)) && Halide::is_finite(acc(3));
  out(c) = Halide::select(c < 3, acc(c) / total,
             Halide::select(c == 3, Expr(1.f), Halide::cast<float>(finite)));
  return {out};
}

} // namespace
