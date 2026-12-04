#pragma once
#include "graph/uv_remap.h"

namespace pixelmaster::graph::run_warp_consumers {
using Halide::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;

// One host-selected branch of the provided Paint/LiquifyRunWarp.frag. The GLSL
// program selects the same branch through the MODE_* macros; Forward is the
// fragment's #else default. Integer modes stay a host enum: no compile flag
// enters this header.
enum class Mode { Forward, PushLeft, Reconstruct, Smooth, Twirl, TwirlSlider, Pucker, Bloat, BloatSlider };

struct Parameters {
  UVExpr mesh_size{Expr(1.f), Expr(1.f)};
  UVExpr point_last{Expr(0.f), Expr(0.f)};
  UVExpr point_diff{Expr(0.f), Expr(0.f)}; // Forward, PushLeft
  UVExpr diff_sd{Expr(0.f), Expr(0.f)};    // Smooth
  UVExpr diff_avg{Expr(0.f), Expr(0.f)};   // Smooth
  Expr radius{1.f}, radius2{1.f}, pressure{1.f}, warp_direction{1.f};
  Expr density_value{.5f};   // Pucker, Bloat, BloatSlider
  Expr slider_value{1.f};    // TwirlSlider, BloatSlider
  Expr mag_factor{1.f};      // always divides both feedback samples
};

// rgba is the written offset field: R,G = result*mag - uv*mag, B = 0, A = 1.
// offset_uv is the same result before the mag multiplication (the geometric UV
// delta; the fragment writes only the mag-scaled field). discard marks the
// strict dl > radius pixels: nothing is sampled or written for them, so their
// exported rgba/offset are zero and valid is true.
struct Result { RGBA rgba; UVExpr offset_uv; Expr valid; Expr discard; };

inline void check_valid(bool valid) {
  if (!valid) throw std::invalid_argument("run_warp selected arithmetic is outside its finite source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

// Callback coordinates are sealed by their owner so external traces stay independent.
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, int used) {
  if (!callback) throw std::invalid_argument("missing run_warp sampler");
  uv = s.inputs(uv);
  RGBA rgba = callback(s.seal(uv[0]), s.seal(uv[1]));
  uv_remap::detail::types(rgba);
  for (int c = 0; c < used; ++c) rgba[c] = s.let(rgba[c]);
  return rgba;
}
inline Expr extern1(const char *name, Expr x) {
  return Halide::Internal::Call::make(Halide::Float(32), name, {x},
                                      Halide::Internal::Call::Extern);
}
inline Expr extern2(const char *name, Expr a, Expr b) {
  return Halide::Internal::Call::make(Halide::Float(32), name, {a, b},
                                      Halide::Internal::Call::Extern);
}
// The independent scalar oracle uses C99 powf/cosf/sinf. Halide's vector CPU
// lowerings differ by a few ULP at these large coordinates; the GPU paths
// already agree and keep the native Halide intrinsics.
inline Expr gpu_intrinsic() {
  return Halide::target_has_feature(Halide::Target::CUDA) ||
         Halide::target_has_feature(Halide::Target::OpenCL) ||
         Halide::target_has_feature(Halide::Target::Metal);
}
inline Expr power(Stage &s, Expr base, Expr exponent) {
  // GLSL pow has an undefined negative-base domain, even for integral exponents.
  s.valid = s.valid && base >= 0.f && !(base == 0.f && exponent <= 0.f);
  return s.let(Halide::select(gpu_intrinsic(), Halide::pow(base, exponent),
                              extern2("powf", base, exponent)));
}
inline Expr cosine(Stage &s, Expr x) {
  return s.let(Halide::select(gpu_intrinsic(), Halide::cos(x), extern1("cosf", x)));
}
inline Expr sine(Stage &s, Expr x) {
  return s.let(Halide::select(gpu_intrinsic(), Halide::sin(x), extern1("sinf", x)));
}
} // namespace detail

inline Result run_warp(const Sampler &previous, const Sampler &density_table, const Sampler &freeze_mask,
                       UVExpr uv, const Parameters &p, Mode mode) {
  using namespace uv_remap::detail;
  types(uv);
  types(p.mesh_size);
  types(p.point_last);
  types(p.point_diff);
  types(p.diff_sd);
  types(p.diff_avg);
  for (const Expr &v : {p.radius, p.radius2, p.pressure, p.warp_direction,
                        p.density_value, p.slider_value, p.mag_factor})
    f32_type(v);
  if (mode < Mode::Forward || mode > Mode::BloatSlider) throw std::invalid_argument("invalid run_warp mode");

  // Outer Stage: pixel-space circle test only. Outside rows never reach the
  // inside Stage numerically (the source discards before density/freeze).
  detail::Stage outer;
  uv = outer.inputs(uv);
  UVExpr mesh = outer.inputs(p.mesh_size), last = outer.inputs(p.point_last);
  Expr radius = outer.let(p.radius);
  UVExpr coord{outer.mul(uv[0], mesh[0]), outer.mul(uv[1], mesh[1])};
  Expr dx = outer.sub(coord[0], last[0]), dy = outer.sub(coord[1], last[1]);
  Expr dl = outer.let(Halide::sqrt(outer.add(outer.mul(dx, dx), outer.mul(dy, dy))));
  Expr outside = dl > radius; // strict: dl == radius stays inside
  // Close the outer values before the inside Stage so callback traces have no
  // free variables and the two Stages stay separable.
  for (int k = 0; k < 2; ++k) {
    uv[k] = outer.seal(uv[k]);
    mesh[k] = outer.seal(mesh[k]);
    last[k] = outer.seal(last[k]);
  }
  dl = outer.seal(dl);
  radius = outer.seal(radius);

  detail::Stage s;
  Expr radius2 = s.let(p.radius2);
  Expr d2rate = s.div(s.mul(dl, dl), radius2);
  Expr density = detail::sample(s, density_table, {d2rate, Expr(.5f)}, 1)[0];
  Expr freeze = detail::sample(s, freeze_mask, uv, 1)[0];
  Expr direction = s.let(p.warp_direction);
  Expr mask = s.mul(freeze, direction); // source is freeze.R * direction, never 1 - freeze
  Expr mag = s.let(p.mag_factor);
  RGBA field = detail::sample(s, previous, uv, 2);
  UVExpr src{s.add(s.div(field[0], mag), uv[0]), s.add(s.div(field[1], mag), uv[1])};
  Expr pressure = s.let(p.pressure);
  const bool early = mode == Mode::Reconstruct || mode == Mode::Smooth;
  UVExpr dst;
  if (mode == Mode::PushLeft || mode == Mode::Forward) {
    UVExpr diff = s.inputs(p.point_diff);
    Expr scale = s.mul(s.mul(density, pressure), mask);
    if (mode == Mode::PushLeft)
      dst = {s.sub(uv[0], s.div(s.mul(diff[1], scale), mesh[1])),
             s.sub(uv[1], s.div(s.mul(s.sub(Expr(0.f), diff[0]), scale), mesh[0]))};
    else
      dst = {s.sub(uv[0], s.div(s.mul(diff[0], scale), mesh[0])),
             s.sub(uv[1], s.div(s.mul(diff[1], scale), mesh[1]))};
  } else if (early) {
    Expr density3 = s.mul(density, s.add(1.f, s.mul(d2rate, d2rate)));
    Expr scale = s.mul(s.mul(density3, pressure), mask);
    if (mode == Mode::Reconstruct) {
      dst = {s.sub(src[0], s.mul(s.sub(src[0], uv[0]), scale)),
             s.sub(src[1], s.mul(s.sub(src[1], uv[1]), scale))};
    } else {
      UVExpr sd = s.inputs(p.diff_sd), avg = s.inputs(p.diff_avg);
      for (int k = 0; k < 2; ++k) {
        Expr factor = s.sub(detail::power(s, Expr(1.5f), sd[k]), .9f);
        Expr diff = s.mul(s.sub(s.sub(src[k], uv[k]), avg[k]), scale);
        dst[k] = s.sub(src[k], s.mul(diff, factor));
      }
    }
  } else if (mode == Mode::Twirl || mode == Mode::TwirlSlider) {
    Expr density5 = s.mul(s.mul(density, s.sub(1.f, detail::power(s, d2rate, Expr(5.f)))),
                          s.add(1.f, s.mul(d2rate, d2rate)));
    Expr scale = s.mul(s.mul(density5, pressure), mask);
    if (mode == Mode::Twirl) {
      Expr dx5 = s.sub(s.mul(uv[0], mesh[0]), last[0]), dy5 = s.sub(s.mul(uv[1], mesh[1]), last[1]);
      dst = {s.sub(uv[0], s.mul(s.div(s.sub(Expr(0.f), dy5), mesh[0]), scale)),
             s.sub(uv[1], s.mul(s.div(dx5, mesh[1]), scale))};
    } else {
      UVExpr center{s.div(last[0], mesh[0]), s.div(last[1], mesh[1])};
      Expr slider = s.let(p.slider_value);
      Expr radian = s.mul(s.mul(.01745329252f, scale), slider);
      Expr c = detail::cosine(s, radian), sn = detail::sine(s, radian);
      Expr x = s.sub(uv[0], center[0]), y = s.sub(uv[1], center[1]);
      dst = {s.add(s.add(center[0], s.mul(x, c)), s.mul(y, sn)),
             s.add(s.sub(center[1], s.mul(x, sn)), s.mul(y, c))};
    }
  } else if (mode == Mode::Pucker) {
    Expr value = s.let(p.density_value);
    Expr dx6 = s.sub(uv[0], s.div(last[0], mesh[0])), dy6 = s.sub(uv[1], s.div(last[1], mesh[1]));
    Expr inv = s.sub(1.f, s.div(dl, radius)); // dl == 0 is a selected source singularity, no epsilon
    Expr scale = s.mul(s.mul(density, pressure), mask);
    Expr exponent = s.add(s.mul(s.sub(1.f, value), 30.f), 3.25f);
    Expr rate = s.sub(s.sub(1.f, detail::power(s, inv, exponent)),
                      s.mul(detail::power(s, detail::power(s, Expr(4.f), s.sub(Expr(0.f), inv)), Expr(2.f)),
                            s.sub(1.f, value)));
    UVExpr step;
    for (int k = 0; k < 2; ++k) {
      Expr d = k == 0 ? dx6 : dy6;
      Expr maximum = s.mul(s.mul(s.sub(s.div(s.mul(radius, d), dl), d), mesh[k]), rate);
      step[k] = s.sub(s.div(maximum, mesh[k]), s.sub(src[k], uv[k]));
    }
    Expr dlr = s.sub(1.f, inv);
    // Both source branches are built; the strict .3391 comparison selects one.
    detail::Stage high, low;
    Expr polynomial = high.sub(high.add(high.mul(36.f,
        detail::power(high, high.sub(high.add(dlr, .0694f), .4f), Expr(2.f))), .25f), .0434f);
    Expr fractional = low.mul(.446f, detail::power(low, dlr, Expr(.7f)));
    Expr branch = dlr > .3391f;
    s.valid = s.valid && Halide::select(branch, high.seal(high.valid), low.seal(low.valid));
    dlr = s.let(Halide::select(branch, high.seal(polynomial), low.seal(fractional)));
    dlr = s.mul(s.add(dlr, .1f), 2.f);
    dlr = s.sub(s.add(s.mul(value, dlr), 1.f), value);
    dst = {s.add(uv[0], s.mul(s.mul(step[0], scale), dlr)),
           s.add(uv[1], s.mul(s.mul(step[1], scale), dlr))};
  } else {
    Expr value = s.let(p.density_value);
    Expr dx7 = s.sub(s.mul(uv[0], mesh[0]), last[0]), dy7 = s.sub(s.mul(uv[1], mesh[1]), last[1]);
    Expr scale = s.mul(s.mul(density, pressure), mask);
    Expr dlr = s.div(dl, radius);
    Expr rate = s.sub(1.f, detail::power(s, dlr, s.add(s.mul(detail::power(s, value, Expr(2.f)), 12.f), 2.5f)));
    UVExpr step{s.sub(s.mul(s.div(s.sub(Expr(0.f), dx7), mesh[0]), rate), s.sub(src[0], uv[0])),
                s.sub(s.mul(s.div(s.sub(Expr(0.f), dy7), mesh[1]), rate), s.sub(src[1], uv[1]))};
    Expr slider = mode == Mode::BloatSlider ? s.let(p.slider_value) : Expr(1.f);
    for (int k = 0; k < 2; ++k) {
      Expr delta = s.mul(step[k], scale);
      if (mode == Mode::BloatSlider) delta = s.mul(delta, slider);
      dst[k] = s.add(uv[k], delta);
    }
  }

  UVExpr result = dst;
  if (!early) {
    // Clamp only feeds the feedback sample; the boundary corrections below use
    // the unclamped destination and the initial source, X first then Y.
    UVExpr clamped{s.let(Halide::clamp(dst[0], 0.f, 1.f)), s.let(Halide::clamp(dst[1], 0.f, 1.f))};
    RGBA feedback = detail::sample(s, previous, clamped, 2);
    result = {s.add(clamped[0], s.div(feedback[0], mag)),
              s.add(clamped[1], s.div(feedback[1], mag))};
    for (int k = 0; k < 2; ++k) {
      Expr replacement = s.sub(src[k], s.sub(uv[k], dst[k]));
      result[k] = s.let(Halide::select(dst[k] >= 1.f, replacement,
                                       dst[k] <= 0.f, replacement, result[k]));
    }
  }

  UVExpr stored{s.sub(s.mul(result[0], mag), s.mul(uv[0], mag)),
                s.sub(s.mul(result[1], mag), s.mul(uv[1], mag))};
  RGBA inner{stored[0], stored[1], Expr(0.f), Expr(1.f)};
  UVExpr delta{s.sub(result[0], uv[0]), s.sub(result[1], uv[1])};
  const Expr discard = outer.seal(outside);
  auto pick = [&](Expr inside, Expr absent) {
    return outer.seal(Halide::select(outside, absent, s.seal(inside)));
  };
  RGBA rgba;
  for (int k = 0; k < 4; ++k) rgba[k] = pick(inner[k], Expr(0.f));
  UVExpr offset_uv{pick(delta[0], Expr(0.f)), pick(delta[1], Expr(0.f))};
  Expr valid = outer.seal(outer.valid &&
      Halide::select(outside, Halide::cast<bool>(true), s.seal(s.valid)));
  return {rgba, offset_uv, valid, discard};
}
} // namespace pixelmaster::graph::run_warp_consumers
