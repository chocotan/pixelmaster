#pragma once
#include "uv_remap.h"
#include <stdexcept>

// Batch 119: provided-input trace consumers from the three authenticated
// plaintext main bodies MaskTrace.frag, MaskTrace4ShadowRetain.frag and
// MaskTraceBlend.frag. No mask producer, portrait/shadow producer, model,
// pose, template, geometry, original photo or native path is recovered.
namespace pixelmaster::graph::brush_trace {
using uv_remap::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Result;
using uv_remap::Sampler;
using Stage = uv_remap::detail::Stage; // public uv_remap Stage, RNE F32 ops.

// Host check on an exported validity value. No kernel require/error handler.
inline void check_valid(bool valid) {
  if (!valid) throw std::domain_error("brush_trace: selected F32/domain invalid");
}

// HasLimitAreaWithAlpha / HasLimitAreaWithRed, as a host enum. Alpha is first:
// the shader's #if/#elif selects alpha when both macros are declared, so the
// parent GL qualifier must pass Alpha for that configuration.
enum class Limit { None, Alpha, Red };
enum class BlendMode { Default, SimpleAdd, SimpleSub, Add, Sub, LocalAdd,
                       LocalSub, LrLocalAdd };

namespace detail {
inline void sampler_present(const Sampler &s) {
  if (!s) throw std::invalid_argument("brush_trace: missing sampler");
}
// Source tests `uniform == 1`. Every other I32 value (0, -1, 2, ...) is legal
// and takes the false arm; only the scalar I32 type is enforced.
inline void i32_uniform(const Expr &x) {
  if (!x.defined() || x.type() != Halide::Int(32))
    throw std::invalid_argument("brush_trace: integer uniform must be scalar I32");
}
inline Expr flag(const Expr &x) { i32_uniform(x); return x == 1; }
// Only the source-selected .r channel is let, so unused callback channels can
// hold Inf/NaN without poisoning the consumer validity.
inline Expr sample_r(Stage &s, const Sampler &sampler, const UVExpr &uv) {
  RGBA v = sampler(uv[0], uv[1]);
  uv_remap::detail::types(v);
  return s.let(v[0]);
}
// GLSL mix(x,y,a) = x*(1-a) + y*a, left to right.
inline Expr mix1(Stage &s, Expr x, Expr y, Expr a) {
  return s.add(s.mul(x, s.sub(1.f, a)), s.mul(y, a));
}
inline Expr clamp(Stage &s, Expr x, Expr lo, Expr hi) {
  s.valid = s.valid && hi >= lo;
  return s.let(Halide::clamp(x, lo, hi));
}
} // namespace detail

// MaskTrace.frag plain main. Selection order: mask.r, reverse when the uniform
// equals 1, optional limit (source clamp after subtraction), trace alpha,
// original RGBA, optional BT.601 Y grayscale, premultiplied-BG RGB mix, and
// alpha = max(bg.a, maskWeight). No negative/HDR weight correction is added.
inline Result mask_trace(const Sampler &alpha_mask, const Sampler &original,
                         const Sampler &limit_area, UVExpr uv,
                         const RGBA &trace_color, Expr reverse_alpha,
                         Expr show_yuv, Limit limit, Expr reverse_limit,
                         Stage *scope = nullptr) {
  uv_remap::detail::types(uv);
  uv_remap::detail::types(trace_color);
  detail::sampler_present(alpha_mask);
  detail::sampler_present(original);
  Expr rev = detail::flag(reverse_alpha);
  Expr show = detail::flag(show_yuv);
  if (limit != Limit::None && limit != Limit::Alpha && limit != Limit::Red)
    throw std::invalid_argument("brush_trace: invalid limit enum");
  Expr rev_limit;
  if (limit != Limit::None) {
    detail::sampler_present(limit_area);
    rev_limit = detail::flag(reverse_limit);
  }
  Stage local;
  Stage &s = scope ? *scope : local;
  uv = s.inputs(uv);
  RGBA tc = s.inputs(trace_color);
  Expr mask = detail::sample_r(s, alpha_mask, uv);
  mask = s.let(Halide::select(rev, s.sub(1.f, mask), mask));
  if (limit != Limit::None) {
    RGBA l = limit_area(uv[0], uv[1]);
    uv_remap::detail::types(l);
    Expr lv = s.let(limit == Limit::Alpha ? l[3] : l[0]);
    lv = s.let(Halide::select(rev_limit, s.sub(1.f, lv), lv));
    mask = detail::clamp(s, s.sub(mask, lv), 0.f, 1.f);
  }
  mask = s.mul(mask, tc[3]);
  RGBA bg = s.sample(original, uv);
  // Source evaluates the BT.601 Y arm only when the integer uniform is 1, so
  // Y overflow is selected out of validity with that arm.
  Stage sy;
  Expr y = sy.add(sy.add(sy.mul(.299f, bg[0]), sy.mul(.587f, bg[1])),
                  sy.mul(.114f, bg[2]));
  Expr yv = sy.seal(y);
  s.valid = s.valid && Halide::select(show, sy.seal(sy.valid),
                                      Halide::cast<bool>(true));
  for (int k = 0; k < 3; ++k) bg[k] = s.let(Halide::select(show, yv, bg[k]));
  RGBA out;
  for (int k = 0; k < 3; ++k)
    out[k] = detail::mix1(s, s.mul(bg[k], bg[3]), tc[k], mask);
  out[3] = s.let(Halide::max(bg[3], mask));
  return s.finish(out, uv);
}

// MaskTrace4ShadowRetain.frag plain main. shadow = clamp(shadow.r*1.3,0,.8),
// mask = 1-((1-mask.r)*shadow*(1-portrait.r)), reverse on `==1`, then RGB mix
// by mask*trace.a and alpha copied from the original sample. No limit or YUV.
inline Result mask_trace_shadow(const Sampler &alpha_mask, const Sampler &portrait,
                                const Sampler &shadow, const Sampler &original,
                                UVExpr uv, const RGBA &trace_color,
                                Expr reverse_alpha, Stage *scope = nullptr) {
  uv_remap::detail::types(uv);
  uv_remap::detail::types(trace_color);
  detail::sampler_present(alpha_mask);
  detail::sampler_present(portrait);
  detail::sampler_present(shadow);
  detail::sampler_present(original);
  Expr rev = detail::flag(reverse_alpha);
  Stage local;
  Stage &s = scope ? *scope : local;
  uv = s.inputs(uv);
  RGBA tc = s.inputs(trace_color);
  Expr a = detail::sample_r(s, alpha_mask, uv);
  Expr p = detail::sample_r(s, portrait, uv);
  Expr sh = detail::sample_r(s, shadow, uv);
  Expr sw = detail::clamp(s, s.mul(sh, 1.3f), 0.f, .8f);
  Expr mask = s.sub(1.f, s.mul(s.mul(s.sub(1.f, a), sw), s.sub(1.f, p)));
  mask = s.let(Halide::select(rev, s.sub(1.f, mask), mask));
  RGBA bg = s.sample(original, uv);
  Expr weight = s.mul(mask, tc[3]);
  RGBA out;
  for (int k = 0; k < 3; ++k) out[k] = detail::mix1(s, bg[k], tc[k], weight);
  out[3] = bg[3]; // exact source alpha copy, not a computed max.
  return s.finish(out, uv);
}

// MaskTraceBlend.frag plain main. temp.r and last.r are sampled at src_uv;
// out_uv is used only for the computed alpha 1 + out_uv.x*1e-6. The limit
// multiply exists only for SimpleAdd/SimpleSub. LrLocalAdd copies last exactly
// when temp<=0 and evaluates u_max only inside the temp>0 arm.
inline Result mask_trace_blend(const Sampler &temp_frame, const Sampler &last_frame,
                               const Sampler &limit_area, UVExpr src_uv,
                               UVExpr out_uv, Expr max_value, BlendMode mode,
                               Limit limit, Expr reverse_limit,
                               Stage *scope = nullptr) {
  uv_remap::detail::types(src_uv);
  uv_remap::detail::types(out_uv);
  uv_remap::detail::f32_type(max_value);
  detail::sampler_present(temp_frame);
  detail::sampler_present(last_frame);
  if (mode != BlendMode::Default && mode != BlendMode::SimpleAdd &&
      mode != BlendMode::SimpleSub && mode != BlendMode::Add &&
      mode != BlendMode::Sub && mode != BlendMode::LocalAdd &&
      mode != BlendMode::LocalSub && mode != BlendMode::LrLocalAdd)
    throw std::invalid_argument("brush_trace: invalid blend mode");
  bool simple = mode == BlendMode::SimpleAdd || mode == BlendMode::SimpleSub;
  if (limit != Limit::None && limit != Limit::Alpha && limit != Limit::Red)
    throw std::invalid_argument("brush_trace: invalid limit enum");
  Expr rev_limit;
  if (simple && limit != Limit::None) {
    detail::sampler_present(limit_area);
    rev_limit = detail::flag(reverse_limit);
  }
  Stage local;
  Stage &s = scope ? *scope : local;
  src_uv = s.inputs(src_uv);
  out_uv = s.inputs(out_uv);
  // Source order: both samples happen before the mode branch. In Default mode
  // their numeric values are unused, so only types are enforced.
  RGBA tr = temp_frame(src_uv[0], src_uv[1]);
  uv_remap::detail::types(tr);
  RGBA lr = last_frame(src_uv[0], src_uv[1]);
  uv_remap::detail::types(lr);
  Expr result(0.f);
  if (mode != BlendMode::Default) {
    Expr temp = s.let(tr[0]);
    Expr last = s.let(lr[0]);
    if (simple && limit != Limit::None) {
      RGBA l = limit_area(src_uv[0], src_uv[1]);
      uv_remap::detail::types(l);
      Expr lv = s.let(limit == Limit::Alpha ? l[3] : l[0]);
      lv = s.let(Halide::select(rev_limit, s.sub(1.f, lv), lv));
      temp = s.mul(temp, lv); // source has no clamp here.
    }
    if (mode == BlendMode::LrLocalAdd) {
      Expr positive = temp > 0.f;
      Stage branch;
      Expr um = branch.let(max_value);
      Expr ge = last >= um;
      Stage up, down;
      Expr upper = up.let(Halide::max(
          um, up.sub(last, up.mul(temp, up.sub(last, um)))));
      Expr lower = down.let(Halide::min(
          um, down.add(last, down.mul(temp, down.sub(um, last)))));
      Expr inner = Halide::select(ge, up.seal(upper), down.seal(lower));
      Expr inner_valid = Halide::select(ge, up.seal(up.valid),
                                        down.seal(down.valid));
      s.valid = s.valid &&
                Halide::select(positive, branch.seal(inner_valid),
                               Halide::cast<bool>(true));
      result = s.let(Halide::select(positive, branch.seal(inner), last));
    } else {
      Expr um = s.let(max_value);
      switch (mode) {
      case BlendMode::SimpleAdd: {
        Expr sum = s.add(last, temp);
        Expr lo = s.let(Halide::min(1.f, sum));
        Expr hi = s.let(Halide::max(last, um));
        result = detail::clamp(s, lo, 0.f, hi);
        break;
      }
      case BlendMode::SimpleSub: {
        Expr z = s.let(Halide::max(0.f, s.sub(last, temp)));
        result = s.add(z, s.mul(um, 1e-6f));
        break;
      }
      case BlendMode::Add: {
        Expr sum = s.add(last, temp);
        Expr m = s.let(Halide::min(1.f, sum));
        Expr t = detail::clamp(s, s.sub(m, last), 0.f, um);
        result = detail::clamp(s, s.add(last, t), last, 1.f);
        break;
      }
      case BlendMode::Sub: {
        Expr z = s.let(Halide::max(0.f, s.sub(last, temp)));
        Expr t = detail::clamp(s, s.sub(last, z), 0.f, um);
        result = detail::clamp(s, s.sub(last, t), 0.f, last);
        break;
      }
      case BlendMode::LocalAdd: {
        Expr x = s.mul(temp, s.sub(1.f, last));
        Expr hi = s.let(Halide::max(last, um));
        result = detail::clamp(s, s.add(last, x), 0.f, hi);
        break;
      }
      case BlendMode::LocalSub: {
        Expr z = s.let(Halide::max(0.f, s.sub(last, temp)));
        Expr lo = s.let(Halide::min(last, s.sub(1.f, um)));
        result = detail::clamp(s, z, lo, 1.f);
        break;
      }
      default:
        break;
      }
    }
  }
  Expr force = s.mul(out_uv[0], 1e-6f);
  RGBA out{s.let(result), s.let(0.f), s.let(0.f), s.add(1.f, force)};
  return s.finish(out, out_uv);
}
} // namespace pixelmaster::graph::brush_trace
