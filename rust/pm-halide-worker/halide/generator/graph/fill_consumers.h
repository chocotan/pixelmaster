#pragma once
#include "uv_remap.h"

namespace pixelmaster::graph::fill_consumers {
using uv_remap::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Result;
using uv_remap::Sampler;
using Stage = uv_remap::detail::Stage;
using Vec4 = std::array<Expr, 4>;

// Call on a host-exported validity value; no kernel-side require/error handler.
inline void check_valid(bool valid) {
  if (!valid) throw std::domain_error("fill consumer: selected F32/domain invalid");
}

namespace detail {
inline void sampler_present(const Sampler &s) {
  if (!s) throw std::invalid_argument("fill consumer: missing sampler");
}
inline void vec4_types(const Vec4 &v) { uv_remap::detail::types(v); }
} // namespace detail

// BackFill.frag plain main: out.rgb = mix(backup, src, src.a).rgb, out.a = backup.a.
// GLSL mix is backup*(1-src.a) + src*src.a; nothing is clamped, so RGB and alpha
// may be HDR or negative but must stay finite. Both samples use the same UV.
inline Result back_fill(const Sampler &src, const Sampler &backup, UVExpr uv,
                        Stage *scope = nullptr) {
  uv_remap::detail::types(uv);
  detail::sampler_present(src);
  detail::sampler_present(backup);
  Stage local; Stage &s = scope ? *scope : local;
  uv = s.inputs(uv);
  RGBA c = s.sample(src, uv);
  RGBA b = s.sample(backup, uv);
  Expr a = c[3];
  RGBA out;
  for (int k = 0; k < 3; ++k)
    out[k] = s.add(s.mul(b[k], s.sub(1.f, a)), s.mul(c[k], a));
  out[3] = b[3];
  return s.finish(out, uv);
}

// CutOutWithMask.frag plain main: RGB is a source copy; alpha is
// min(src.a, 1-mask.g) with no [0,1] clamp and no use of mask r/b/a.
// SRC and MASK UVs are independent; only mask.g enters numeric validity.
inline Result cut_out(const Sampler &src, const Sampler &mask,
                      UVExpr src_uv, UVExpr mask_uv, Stage *scope = nullptr) {
  uv_remap::detail::types(src_uv);
  uv_remap::detail::types(mask_uv);
  detail::sampler_present(src);
  detail::sampler_present(mask);
  Stage local; Stage &s = scope ? *scope : local;
  src_uv = s.inputs(src_uv);
  mask_uv = s.inputs(mask_uv);
  RGBA c = s.sample(src, src_uv);
  RGBA m = mask(mask_uv[0], mask_uv[1]);
  uv_remap::detail::types(m);
  // Only .g is let, so HDR/NaN in the other callback channels cannot poison validity.
  Expr alpha = s.let(Halide::min(c[3], s.sub(1.f, s.let(m[1]))));
  return s.finish(RGBA{c[0], c[1], c[2], alpha}, src_uv);
}

// LensWarp.frag plain main: independent .ra/.g/.b samples at each provided .xy.
// The .zw fields are provided guards, not derived UVs: clamp each to 0..1, then
// strict (|Rz-cRz|+|Gz-cGz|+|Bz-cBz| + same for w) < 0.001 selects
// vec4(Rr,Gg,Bb,Ra); otherwise exactly (1,1,1,1). All three calls are always
// constructed, and only their numeric domain is selected by the guard.
// The three inputs have no single output UV, so this returns RGBA+valid only.
struct WarpResult { RGBA rgba; Expr valid; };

inline WarpResult lens_warp(const Sampler &source, const Vec4 &r, const Vec4 &g,
                            const Vec4 &b, Stage *scope = nullptr) {
  detail::vec4_types(r);
  detail::vec4_types(g);
  detail::vec4_types(b);
  detail::sampler_present(source);
  Stage local; Stage &s = scope ? *scope : local;
  // Source order: the three sampler calls are built before the guard.
  UVExpr ru{s.let(r[0]), s.let(r[1])};
  UVExpr gu{s.let(g[0]), s.let(g[1])};
  UVExpr bu{s.let(b[0]), s.let(b[1])};
  RGBA rs = source(ru[0], ru[1]); uv_remap::detail::types(rs);
  RGBA gs = source(gu[0], gu[1]); uv_remap::detail::types(gs);
  RGBA bs = source(bu[0], bu[1]); uv_remap::detail::types(bs);
  Expr rr = s.let(rs[0]), ra = s.let(rs[3]);
  Expr gg = s.let(gs[1]), bb = s.let(bs[2]);
  Expr sample_ok = s.valid;
  Stage guard;
  Expr rz = guard.let(r[2]), rw = guard.let(r[3]);
  Expr gz = guard.let(g[2]), gw = guard.let(g[3]);
  Expr bz = guard.let(b[2]), bw = guard.let(b[3]);
  Expr rcz = guard.let(Halide::clamp(rz, 0.f, 1.f));
  Expr rcw = guard.let(Halide::clamp(rw, 0.f, 1.f));
  Expr gcz = guard.let(Halide::clamp(gz, 0.f, 1.f));
  Expr gcw = guard.let(Halide::clamp(gw, 0.f, 1.f));
  Expr bcz = guard.let(Halide::clamp(bz, 0.f, 1.f));
  Expr bcw = guard.let(Halide::clamp(bw, 0.f, 1.f));
  // GLSL vec2 addition is component-wise and left associative.
  Expr dx = guard.add(guard.add(Halide::abs(guard.sub(rz, rcz)),
                                Halide::abs(guard.sub(gz, gcz))),
                      Halide::abs(guard.sub(bz, bcz)));
  Expr dy = guard.add(guard.add(Halide::abs(guard.sub(rw, rcw)),
                                Halide::abs(guard.sub(gw, gcw))),
                      Halide::abs(guard.sub(bw, bcw)));
  Expr selected = guard.seal(guard.add(dx, dy) < 0.001f);
  Expr guard_ok = guard.seal(guard.valid);
  // Guard fields are always used; sampled values only in the selected arm.
  s.valid = guard_ok && Halide::select(selected, sample_ok, Halide::cast<bool>(true));
  WarpResult result;
  Expr channels[4] = {rr, gg, bb, ra};
  for (int k = 0; k < 4; ++k)
    result.rgba[k] = s.let(Halide::select(selected, channels[k], Expr(1.f)));
  for (auto &v : result.rgba) v = s.seal(v);
  result.valid = s.seal(s.valid);
  return result;
}
} // namespace pixelmaster::graph::fill_consumers
