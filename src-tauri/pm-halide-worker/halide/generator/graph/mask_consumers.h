#pragma once
#include "Halide.h"
#include "eye_whiten.h"
#include "uv_rounding.h"
#include <array>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Provided-input mask consumers transcribed from the batch-110 plaintext.
// No mask producer, person detector, NN, pose, model, template or factory is
// implemented: every texture in and out is supplied by the caller.
namespace pixelmaster::graph::mask_consumers {
using Halide::Expr;
using RGBA = std::array<Expr, 4>;
using UVExpr = std::array<Expr, 2>;
using Sampler = std::function<RGBA(Expr, Expr)>;
// MaskExpandShink9 calls LIMIT(texel, accumulator) but the macro body is absent
// from the authenticated plaintext, so the operator is caller-supplied rather
// than guessed. See NOTES.md diagnostic D1.
using Limit = std::function<Expr(Expr, Expr)>;

// Caller contract: every Expr, every callback return and every evaluated
// intermediate is scalar finite F32. UVs are unclamped; each callback owns
// addressing, borders and filtering. Blur sizes are finite and strictly
// positive. No Halide require() or host error call is emitted into device IR;
// dynamic finite/size validation belongs to the host adapter.
// CPU uses nearest-even; GPU needs Float64, OpenCL additionally CLDoubles.
namespace detail {
inline void f32_type(const Expr &x) {
  if (!x.defined() || x.type() != Halide::Float(32))
    throw std::invalid_argument("mask_consumers requires scalar F32 operands and callback returns");
}
template<size_t N> inline void types(const std::array<Expr,N> &v) {
  for (const auto &x : v) f32_type(x);
}
// Explicit lets keep the tap DAG bounded before Halide CSE.
class Stage {
  std::vector<std::pair<std::string, Expr>> lets;
public:
  Expr let(Expr x) {
    f32_type(x);
    std::string n = Halide::Internal::unique_name("mask_consumers");
    lets.emplace_back(n, x);
    return Halide::Internal::Variable::make(Halide::Float(32), n);
  }
  Expr add(Expr a, Expr b) { return let(uv_rounding::f32(eye_whiten::detail::wide(a) + eye_whiten::detail::wide(b))); }
  Expr sub(Expr a, Expr b) { return let(uv_rounding::f32(eye_whiten::detail::wide(a) - eye_whiten::detail::wide(b))); }
  Expr mul(Expr a, Expr b) { return let(uv_rounding::f32(eye_whiten::detail::wide(a) * eye_whiten::detail::wide(b))); }
  Expr div(Expr a, Expr b) { return let(uv_rounding::f32(eye_whiten::detail::wide(a) / eye_whiten::detail::wide(b))); }
  Expr seal(Expr x) const {
    for (auto it = lets.rbegin(); it != lets.rend(); ++it) x = Halide::Internal::Let::make(it->first, it->second, x);
    return x;
  }
  RGBA finish(RGBA c) const { for (auto &v : c) v = seal(v); return c; }
  RGBA sample(const Sampler &s, const UVExpr &uv) {
    if (!s) throw std::invalid_argument("missing mask_consumers sampler");
    types(uv); RGBA c = s(uv[0], uv[1]); types(c);
    for (auto &v : c) v = let(v);
    return c;
  }
};
} // namespace detail

// LayerCopyWithMask.frag: alpha = color.a * mask.r, reverse alpha when the
// source integer uniform equals 1, zero the whole fragment below 0.000001.
inline RGBA copy_with_mask(const Sampler &color, const Sampler &mask, UVExpr color_uv,
                           UVExpr mask_uv, bool reverse_alpha) {
  detail::types(color_uv); detail::types(mask_uv); detail::Stage s;
  RGBA c = s.sample(color, color_uv);
  Expr m = s.sample(mask, mask_uv)[0];
  if (reverse_alpha) m = s.sub(Expr(1.f), m);
  Expr alpha = s.mul(c[3], m);
  Expr zero = alpha < Expr(0.000001f);
  RGBA out;
  for (int k = 0; k < 3; ++k) out[k] = s.let(Halide::select(zero, Expr(0.f), c[k]));
  out[3] = s.let(Halide::select(zero, Expr(0.f), alpha));
  return s.finish(out);
}

// LayerMaskBlur.frag tap plan. The source loops are uniform-only, so their F32
// loop counters are replayed on the host; each tap displacement is the source
// dis += step accumulation and each weight is gaussian(j, sigma). GLSL exp
// precision is unspecified, so weights are host-staged F32 constants (D2).
struct BlurPlan {
  float kernel_sum = 1.f;
  std::array<float, 2> step{0.f, 0.f};
  std::vector<std::array<float, 2>> displacement; // F32 accumulated dis, loop order
  std::vector<float> weight;                     // gaussian(j, sigma), loop order
};

namespace detail {
inline float blur_gaussian(float x, float sigma) {
  // Source: exp(-(x * x) / (2.0 * sigma * sigma)); no 1/sqrt(2pi) factor.
  volatile float xx = x * x;
  volatile float twice_sigma = 2.0f * sigma;
  volatile float den = twice_sigma * sigma;
  volatile float q = -xx / den;
  return float(std::exp(double(q)));
}
} // namespace detail

// radius is u_radius, sizes u_width/u_height, horizontal is u_type > 0.
inline BlurPlan blur_plan(float radius, float width, float height, bool horizontal) {
  if (!std::isfinite(radius) || !std::isfinite(width) || !std::isfinite(height) ||
      !(width > 0.f) || !(height > 0.f))
    throw std::invalid_argument("blur requires a finite radius and strictly positive finite sizes");
  volatile float sigma = radius;
  volatile float stepf = sigma / 100.0f;
  stepf = stepf > 1.0f ? stepf : 1.0f;
  // source: vec2 texelSize = 1.0 / vec2(u_width, u_height)
  volatile float texel_x = 1.0f / width;
  volatile float texel_y = 1.0f / height;
  BlurPlan plan;
  plan.step = horizontal ? std::array<float, 2>{float(stepf * texel_x), 0.f}
                         : std::array<float, 2>{0.f, float(stepf * texel_y)};
  if (!(double(sigma) / double(stepf) < 1.0e6))
    throw std::invalid_argument("blur tap count exceeds the host construction limit");
  // Source accumulates the normalizer in its own loop, then doubles it.
  volatile float kernel_sum = 0.5f;
  for (volatile float i = stepf; i <= sigma; i = i + stepf)
    kernel_sum = kernel_sum + detail::blur_gaussian(i, sigma);
  kernel_sum = kernel_sum * 2.0f;
  // Source samples at v_texcoord +/- dis for i in the same range.
  volatile float dis_x = 0.f, dis_y = 0.f;
  for (volatile float j = stepf; j <= sigma; j = j + stepf) {
    dis_x = dis_x + plan.step[0];
    dis_y = dis_y + plan.step[1];
    plan.displacement.push_back({float(dis_x), float(dis_y)});
    plan.weight.push_back(detail::blur_gaussian(j, sigma));
  }
  plan.kernel_sum = kernel_sum;
  return plan;
}

inline RGBA layer_mask_blur(const Sampler &tex, UVExpr uv, const BlurPlan &plan) {
  detail::types(uv);
  if (plan.weight.size() != plan.displacement.size())
    throw std::invalid_argument("inconsistent blur plan");
  if (!(plan.kernel_sum > 0.f) || !std::isfinite(plan.kernel_sum))
    throw std::invalid_argument("invalid blur normalizer");
  detail::Stage s;
  RGBA color = s.sample(tex, uv);
  for (size_t k = 0; k < plan.displacement.size(); ++k) {
    const auto &d = plan.displacement[k];
    UVExpr plus{s.add(uv[0], d[0]), s.add(uv[1], d[1])};
    UVExpr minus{s.sub(uv[0], d[0]), s.sub(uv[1], d[1])};
    RGBA a = s.sample(tex, plus), b = s.sample(tex, minus);
    Expr w = Expr(plan.weight[k]);
    for (int c = 0; c < 4; ++c)
      color[c] = s.add(color[c], s.mul(s.add(a[c], b[c]), w));
  }
  for (int c = 0; c < 4; ++c) color[c] = s.div(color[c], Expr(plan.kernel_sum));
  return s.finish(color);
}

// LayerMaskMinAlpha.frag. discard is the source `discard`: when it is true the
// fragment has no color in source, so rgba is meaningless and must be skipped.
struct MinAlphaResult { RGBA rgba; Expr discard; };

inline MinAlphaResult mask_min_alpha(const Sampler &tex, UVExpr uv, Expr min_alpha,
                                     bool only_has_value) {
  detail::types(uv); detail::f32_type(min_alpha);
  detail::Stage s;
  RGBA ori = s.sample(tex, uv);
  Expr discard = only_has_value ? (ori[0] < Expr(0.001f)) : Halide::cast<bool>(false);
  RGBA out;
  for (int c = 0; c < 3; ++c)
    out[c] = s.add(s.mul(s.sub(Expr(1.f), min_alpha), ori[c]), min_alpha);
  out[3] = Expr(1.f);
  return {s.finish(out), s.seal(discard)};
}

// MaskExpandShink9.frag. offsets are the eight v_texcoordOutOffset varyings;
// the vertex stage that produced them is not reconstructed. The source early
// return is a select on the identical strict comparison, not a device branch.
inline RGBA expand_shrink9(const Sampler &mask, UVExpr center,
                           const std::array<UVExpr, 8> &offsets, bool first,
                           const Limit &limit) {
  detail::types(center);
  for (const auto &o : offsets) detail::types(o);
  if (!limit) throw std::invalid_argument("missing expand_shrink9 limit operator");
  detail::Stage s;
  RGBA c0 = s.sample(mask, center);
  Expr initial = limit(c0[0], Expr(0.f));
  detail::f32_type(initial);
  Expr l0 = s.let(initial);
  Expr color_max = l0;
  std::array<RGBA, 8> tap;
  for (int k = 0; k < 8; ++k) tap[k] = s.sample(mask, offsets[k]);
  auto apply = [&](int k, int ch) {
    Expr r = limit(tap[k][ch], color_max);
    detail::f32_type(r);
    color_max = s.let(r);
  };
  // Both branches visit the taps in the same order 3,4,2,5,1,6,0,7; only the
  // sampled channels and the written result components differ.
  RGBA res;
  if (first) {
    res[3] = l0;
    apply(3, 0); apply(4, 0);
    res[2] = s.let(color_max);
    apply(2, 0); apply(5, 0); apply(1, 0); apply(6, 0);
    res[1] = s.let(color_max);
    apply(0, 0); apply(7, 0);
    res[0] = s.let(color_max);
  } else {
    const int order[8] = {3, 4, 2, 5, 1, 6, 0, 7};
    const int ch[8] = {3, 2, 1, 1, 1, 1, 2, 3}; // tap -> source channel g/b/a basis
    for (int k = 0; k < 8; ++k) apply(order[k], ch[order[k]]);
    for (int c = 0; c < 4; ++c) res[c] = s.let(color_max);
  }
  Expr early = l0 > Expr(0.9999999f);
  for (int c = 0; c < 4; ++c) res[c] = s.let(Halide::select(early, l0, res[c]));
  return s.finish(res);
}

// MaskOpacity.frag: every channel times u_opacity.
inline RGBA mask_opacity(const Sampler &tex, UVExpr uv, Expr opacity) {
  detail::types(uv); detail::f32_type(opacity);
  detail::Stage s;
  RGBA c = s.sample(tex, uv);
  for (int k = 0; k < 4; ++k) c[k] = s.mul(c[k], opacity);
  return s.finish(c);
}

// MaskThreshold.frag: strict >= on the red channel, binary rgba.
inline RGBA mask_threshold(const Sampler &tex, UVExpr uv, Expr threshold) {
  detail::types(uv); detail::f32_type(threshold);
  detail::Stage s;
  Expr gray = s.sample(tex, uv)[0];
  Expr on = gray >= threshold;
  RGBA out;
  for (int k = 0; k < 4; ++k) out[k] = s.let(Halide::select(on, Expr(1.f), Expr(0.f)));
  return s.finish(out);
}

// HumanMaskRestore.frag: rgb and alpha of the supplied canvas, alpha times the
// supplied body mask red channel. Same varying drives both samplers.
inline RGBA human_mask_restore(const Sampler &base, const Sampler &mask, UVExpr uv) {
  detail::types(uv);
  detail::Stage s;
  RGBA c = s.sample(base, uv);
  Expr m = s.sample(mask, uv)[0];
  RGBA out{c[0], c[1], c[2], s.mul(c[3], m)};
  return s.finish(out);
}

// IrisRedMask.frag: red overlay around v_texcoord, mix factor 0.53.
inline RGBA iris_red_mask(const Sampler &src, UVExpr src_uv, UVExpr uv) {
  detail::types(src_uv); detail::types(uv);
  detail::Stage s;
  RGBA c = s.sample(src, src_uv);
  Expr d = s.let(Halide::sqrt(s.add(s.mul(uv[0], uv[0]), s.mul(uv[1], uv[1]))));
  // Source smoothstep(1.0, 0.80, d) has edge0 > edge1, which GLSL leaves
  // undefined; the literal spec formula is transcribed and not rectified (D3).
  Expr t = s.let(Halide::clamp(
      s.div(s.sub(d, Expr(1.f)), s.sub(Expr(0.8f), Expr(1.f))), Expr(0.f), Expr(1.f)));
  Expr alpha = s.mul(s.mul(t, t), s.sub(Expr(3.f), s.mul(Expr(2.f), t)));
  Expr k = s.mul(alpha, Expr(0.53f));
  const Expr mask_color[4] = {Expr(1.f), Expr(0.f), Expr(0.f), Expr(1.f)};
  RGBA out;
  for (int ch = 0; ch < 4; ++ch)
    out[ch] = s.add(s.mul(c[ch], s.sub(Expr(1.f), k)), s.mul(mask_color[ch], k));
  Expr outside = d > Expr(1.f);
  for (int ch = 0; ch < 4; ++ch) out[ch] = s.let(Halide::select(outside, c[ch], out[ch]));
  return s.finish(out);
}
} // namespace pixelmaster::graph::mask_consumers
