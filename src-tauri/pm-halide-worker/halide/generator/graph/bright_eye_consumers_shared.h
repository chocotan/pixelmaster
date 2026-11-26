#pragma once
#include "bright_eye.h"
#include "uv_remap.h"

namespace pixelmaster::graph::bright_eye_consumers_shared {
using Halide::Expr;
using Stage = uv_remap::detail::Stage;
using RGBA = bright_eye::RGBA;
using RGB = bright_eye::RGB;
using UV = uv_remap::UVExpr;
using Sampler = uv_remap::Sampler;
using Neighbors = bright_eye::Neighbors;
// Literal source preprocessor order, including the no-define R fallback.
enum class ExtraMask { Default, R, G, B, A, RG, RB, RA, GB, GA, BA, RGB, RGA, RBA, GBA, RGBA };

// Callbacks own filtering/borders. All returns must be scalar F32; only selected
// values are numerically checked by their caller. Seal traces with the owner Stage.
inline RGBA sample(Stage &s, const Sampler &sampler, UV uv) {
  if (!sampler) throw std::invalid_argument("missing bright-eye sampler");
  uv = s.inputs(uv);
  RGBA out = sampler(uv[0], uv[1]);
  uv_remap::detail::types(out);
  return out;
}
// Source mix, with a rounding/finite boundary at every arithmetic operation.
inline Expr mix(Stage &s, Expr a, Expr b, Expr t) {
  return s.add(s.mul(a, s.sub(1.f, t)), s.mul(b, t));
}
// Three actual texture calls, with only R/G/B respectively selected.
inline RGB curve(Stage &s, const Sampler &lut, const RGB &src) {
  RGB out;
  for (int c = 0; c < 3; ++c) out[c] = s.let(sample(s, lut, {src[c], Expr(.5f)})[c]);
  return out;
}
// Keep the source vector additions, including the cardinal +0 signed-zero effect.
inline std::array<UV, 8> sharp_coordinates(Stage &s, UV uv, Expr dx, Expr dy) {
  uv = s.inputs(uv); dx = s.let(dx); dy = s.let(dy);
  auto out = bright_eye::sharp_coordinates(uv[0], uv[1], dx, dy);
  for (int k=0;k<4;++k) {
    const int axis=k<2?1:0;
    out[k][axis]=s.add(uv[axis],0.f);
  }
  for (auto &at : out) at = s.inputs(at);
  return out;
}
// Exact public sharpen algebra adapted to Stage; no new sharpen algorithm.
inline RGB sharpen(Stage &s, const RGB &src, const RGB &base,
                   const Neighbors &neighbors, Expr threshold, Expr factor) {
  threshold = s.let(threshold); factor = s.let(factor);
  RGB out;
  for (int c = 0; c < 3; ++c) {
    Expr blur = s.mul(.25f, src[c]);
    for (int k = 0; k < 8; ++k)
      blur = s.add(blur, s.mul(k < 4 ? .125f : .0625f, s.let(neighbors[k][c])));
    Expr d = s.sub(src[c], blur);
    Expr neg = s.let(Halide::max(s.sub(s.let(-d), threshold), 0.f));
    Expr pos = s.let(Halide::max(s.sub(d, threshold), 0.f));
    out[c] = s.let(Halide::clamp(s.add(base[c], s.mul(factor, s.sub(pos, neg))), 0.f, 1.f));
  }
  return out;
}
// Eight source callbacks, selected RGB only; source alpha is never resampled.
inline RGB sharp(Stage &s, const RGB &src, const RGB &base, const Sampler &sampler,
                 UV uv, Expr dx, Expr dy, Expr threshold, Expr factor) {
  auto coordinates = sharp_coordinates(s, uv, dx, dy);
  Neighbors neighbors;
  for (int k = 0; k < 8; ++k) {
    RGBA rgba = sample(s, sampler, coordinates[k]);
    for (int c = 0; c < 3; ++c) neighbors[k][c] = rgba[c];
  }
  return sharpen(s, src, base, neighbors, threshold, factor);
}
// Only multi-channel selectors clamp, and sums associate to the left.
inline Expr extra_weight(Stage &s, const RGBA &rgba, ExtraMask selector) {
  uv_remap::detail::types(rgba);
  unsigned bits;
  switch (selector) {
    case ExtraMask::Default: case ExtraMask::R: bits=1; break;
    case ExtraMask::G: bits=2; break; case ExtraMask::B: bits=4; break;
    case ExtraMask::A: bits=8; break; case ExtraMask::RG: bits=3; break;
    case ExtraMask::RB: bits=5; break; case ExtraMask::RA: bits=9; break;
    case ExtraMask::GB: bits=6; break; case ExtraMask::GA: bits=10; break;
    case ExtraMask::BA: bits=12; break; case ExtraMask::RGB: bits=7; break;
    case ExtraMask::RGA: bits=11; break; case ExtraMask::RBA: bits=13; break;
    case ExtraMask::GBA: bits=14; break; case ExtraMask::RGBA: bits=15; break;
    default: throw std::invalid_argument("invalid bright-eye extra-mask selector");
  }
  Expr out; int count=0;
  for (int c=0; c<4; ++c) if (bits & (1u << c)) {
    Expr value=s.let(rgba[c]); out=count++ ? s.add(out,value) : value;
  }
  return count>1 ? s.let(Halide::clamp(out,0.f,1.f)) : out;
}
} // namespace pixelmaster::graph::bright_eye_consumers_shared
