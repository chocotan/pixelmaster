#pragma once

#include "bright_eye.h"
#include "common.h"
#include "eye_whiten.h"
#include "face_highlight.h"
#include "face_highlight_input_lut.h"
#include "hlfreq.h"
#include "hlfreq_consumers.h"
#include "moisturizing.h"
#include "portraiture_cpu.h"
#include "skin_foggy.h"
#include "skin_postprocess.h"
#include "skin_sharpness.h"
#include "skin_smooth.h"
#include "skin_texture.h"
#include "skin_whiten.h"
#include "surface_blur.h"
#include "teeth_whiten.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <vector>

namespace pixelmaster::graph::portrait {

inline constexpr int kBlemishRadius = 5;
inline Halide::Expr neighborhood_average(const Halide::Func &color,
                                          Halide::Expr x, Halide::Expr y,
                                          Halide::Expr channel) {
  constexpr int r = kBlemishRadius;
  return (color(x - r, y, channel) + color(x + r, y, channel) +
          color(x, y - r, channel) + color(x, y + r, channel)) /
         4.0f;
}

inline Halide::Expr isolated_difference(const Halide::Func &color,
                                        Halide::Expr x, Halide::Expr y,
                                        Halide::Expr channel) {
  constexpr int r = kBlemishRadius;
  Halide::Expr center = color(x, y, channel);
  return Halide::min(
      Halide::min(Halide::abs(center - color(x - r, y, channel)),
                  Halide::abs(center - color(x + r, y, channel))),
      Halide::min(Halide::abs(center - color(x, y - r, channel)),
                  Halide::abs(center - color(x, y + r, channel))));
}

inline Halide::Expr interior_coverage(const Halide::Func &coverage,
                                      Halide::Expr x, Halide::Expr y) {
  constexpr int r = kBlemishRadius;
  return Halide::min(
      coverage(x, y),
      Halide::min(
          Halide::min(coverage(x - r, y), coverage(x + r, y)),
          Halide::min(coverage(x, y - r), coverage(x, y + r))));
}

inline Halide::Expr blemish_mix(Halide::Expr difference,
                                Halide::Expr coverage,
                                Halide::Expr amount) {
  Halide::Expr strength = Halide::clamp(amount / 100.0f, 0.0f, 1.0f);
  Halide::Expr anomaly = smooth_unit((difference - 0.025f) / 0.080f);
  return Halide::clamp(strength * anomaly * coverage * 0.90f, 0.0f, 0.90f);
}

// 瑕疵频带基底：像素与 3~6px 环形邻域平均。这个频带正好覆盖痘印、
// 斑点、细纹；鼻梁/颧骨等光影结构的尺度更大，留在基底里不被拉平。
inline Halide::Expr ring_average_luma(const Halide::Func &luma,
                                      Halide::Expr x, Halide::Expr y) {
  return (luma(x - 5, y) + luma(x + 5, y) + luma(x, y - 5) +
          luma(x, y + 5) + luma(x - 5, y - 5) + luma(x + 5, y - 5) +
          luma(x - 5, y + 5) + luma(x + 5, y + 5) + luma(x - 2, y - 2) +
          luma(x + 2, y + 2) + luma(x - 2, y + 2) + luma(x + 2, y - 2)) /
         12.0f;
}

// 频率分离式磨皮：只衰减瑕疵频带。amount 是磨皮强度，keep_texture
// 提供保留下限；光影立体感由基底频带天然保留，不再向代理 guide 拉平。
inline Halide::Expr blemish_band_delta(Halide::Expr source_luma,
                                       Halide::Expr ring_base_luma,
                                       Halide::Expr coverage,
                                       Halide::Expr amount,
                                       Halide::Expr keep_texture) {
  Halide::Expr difference = ring_base_luma - source_luma;
  Halide::Expr magnitude = Halide::abs(difference);
  // 瑕疵频带 0.004..0.30 luma：上限提到 0.30，让中等色斑（0.1~0.25）
  // 也进入门控；阴影/轮廓（>0.3 的结构差）仍然不碰。
  Halide::Expr blemish_band = smooth_unit((magnitude - 0.004f) / 0.012f) *
                              (1.0f - smooth_unit((magnitude - 0.22f) / 0.10f));
  Halide::Expr midtone = smooth_unit((source_luma - 0.04f) / 0.15f) *
                         (1.0f - smooth_unit((source_luma - 0.85f) / 0.12f));
  // 主强度曲线：keep_texture 是保留下限（非线性：keep=50 → 70% 磨皮），
  // keep=0 → 100% 拉平，keep=100 → 15% 弱磨皮。默认 50 时磨皮 100
  // 对小瑕疵消掍 70%，色斑（0.15+）消掍 50% 左右。
  Halide::Expr strength = Halide::clamp(amount / 100.0f, 0.0f, 1.0f) *
                          (1.0f - 0.85f * pow(Halide::clamp(keep_texture / 100.0f, 0.0f, 1.0f), 1.5f));
  return Halide::clamp(difference, -0.10f, 0.10f) * blemish_band * midtone *
         coverage * strength;
}

inline Halide::Expr watery_mix(Halide::Expr neighborhood_difference,
                               Halide::Expr coverage,
                               Halide::Expr amount) {
  Halide::Expr edge_guard =
      1.0f - smooth_unit((neighborhood_difference - 0.08f) / 0.18f);
  Halide::Expr strength = Halide::clamp(amount / 100.0f, 0.0f, 1.0f);
  return Halide::clamp(strength * coverage * edge_guard * 0.42f, 0.0f, 0.42f);
}

inline Halide::Expr watery_glow(Halide::Expr luma, Halide::Expr coverage,
                                Halide::Expr amount) {
  Halide::Expr midtone = smooth_unit((luma - 0.12f) / 0.32f) *
                         (1.0f - smooth_unit((luma - 0.72f) / 0.22f));
  Halide::Expr strength = Halide::clamp(amount / 100.0f, 0.0f, 1.0f);
  return midtone * coverage * strength * (1.0f - Halide::clamp(luma, 0.0f, 1.0f)) *
         0.025f;
}

inline Halide::Expr adjusted_channel(
    Halide::Expr processed, Halide::Expr source, Halide::Expr source_reference,
    Halide::Expr source_luma, Halide::Expr neighborhood_difference,
    Halide::Expr coverage, Halide::Expr isolated_difference,
    Halide::Expr blemish_amount, Halide::Expr watery_amount) {
  Halide::Expr repaired =
      processed + (source_reference - source) *
                      blemish_mix(isolated_difference, coverage, blemish_amount);
  Halide::Expr hydrated =
      repaired + (source_reference - source) *
                     watery_mix(neighborhood_difference, coverage, watery_amount) +
      watery_glow(source_luma, coverage, watery_amount);
  return finite_or_zero(Halide::max(hydrated, 0.0f));
}

struct PixcakeBeautyInputs {
  Halide::Func source_rgb8;
  Halide::Func masks_u8;
  Halide::Expr canvas_width;
  Halide::Expr canvas_height;
  Halide::Expr skin_smooth;
  Halide::Expr stereoscopic;
  Halide::Expr keep_texture;
  Halide::Expr skin_glow;
  Halide::Expr blemish;
  Halide::Expr dark_circle;
  Halide::Expr deoil;
  Halide::Expr skin_texture_amount;
  Halide::Expr face_uniform;
  Halide::Expr body_uniform;
  Halide::Expr face_bright;
  Halide::Expr skin_clarity;
  Halide::Expr face_hl_smooth;
  Halide::Expr face_hl_high;
  Halide::Expr face_hl_low;
  Halide::Expr face_moisturize;
  Halide::Expr body_moisturize;
  bool device_supports_fp64 = true;
  Halide::Expr skip_clarity = Halide::Expr(0.0f);
  // Per-person body-skin mask weights (x, y, p) for p in [0..3], normalized [0..1].
  Halide::Func person_body_weights;
  // 4 per-person + 1 global fallback CIELAB transfer deltas: {dL, da, db, conf}.
  std::array<std::array<Halide::Expr, 4>, 5> body_unify_deltas{};
  Halide::Expr body_hl_smooth = Halide::Expr(0.0f);
  Halide::Expr body_hl_high = Halide::Expr(55.0f);
  Halide::Expr body_hl_low = Halide::Expr(50.0f);
};

namespace pixcake_detail {

inline Halide::Expr bounded_coord(Halide::Expr coord, Halide::Expr extent) {
  using namespace Halide;
  Expr hi = max(extent - 1, 0);
  return unsafe_promise_clamped(clamp(coord, 0, hi), 0, hi);
}

inline Halide::Expr byte_from_unit(Halide::Expr value) {
  using namespace Halide;
  return cast<uint8_t>(clamp(
      cast<int32_t>(round(clamp(finite_or_zero(value), 0.0f, 1.0f) * 255.0f)),
      0, 255));
}

inline skin_smooth::HessianParams make_hessian_params(Halide::Expr hor_step,
                                                      Halide::Expr ver_step) {
  constexpr float sigma = 1.10f;
  constexpr float s2 = sigma * sigma;
  constexpr float s4 = s2 * s2;
  float raw_xx[49]{};
  float raw_xy[49]{};
  float raw_yy[49]{};
  float sum_g = 0.0f;
  for (int r = -3; r <= 3; ++r) {
    for (int c = -3; c <= 3; ++c) {
      sum_g += std::exp(-static_cast<float>(r * r + c * c) / (2.0f * s2));
    }
  }
  float mean_xx = 0.0f;
  float mean_yy = 0.0f;
  for (int r = -3; r <= 3; ++r) {
    for (int c = -3; c <= 3; ++c) {
      const int idx = (r + 3) * 7 + (c + 3);
      const float g =
          std::exp(-static_cast<float>(r * r + c * c) / (2.0f * s2)) / sum_g;
      raw_xx[idx] = (static_cast<float>(c * c) / s4 - 1.0f / s2) * g;
      raw_yy[idx] = (static_cast<float>(r * r) / s4 - 1.0f / s2) * g;
      raw_xy[idx] = (static_cast<float>(r * c) / s4) * g;
      mean_xx += raw_xx[idx];
      mean_yy += raw_yy[idx];
    }
  }
  mean_xx /= 49.0f;
  mean_yy /= 49.0f;
  skin_smooth::HessianParams out;
  out.hor_step = hor_step;
  out.ver_step = ver_step;
  out.eccentricity_ratio = Halide::Expr(1.0f);
  out.hessian_param = Halide::Expr(0.28f);
  for (int idx = 0; idx < 49; ++idx) {
    out.gxx[idx] = Halide::Expr(raw_xx[idx] - mean_xx);
    out.gxy[idx] = Halide::Expr(raw_xy[idx]);
    out.gyy[idx] = Halide::Expr(raw_yy[idx] - mean_yy);
  }
  return out;
}

inline std::vector<uint8_t> load_curve_256(const std::filesystem::path &path) {
  std::vector<uint8_t> bytes(256);
  std::ifstream file(path, std::ios::binary);
  if (!file.read(reinterpret_cast<char *>(bytes.data()), bytes.size()) ||
      file.peek() != std::ifstream::traits_type::eof() || file.bad()) {
    throw std::runtime_error("PixCake 1D LUT must contain exactly 256 bytes: " +
                             path.string());
  }
  return bytes;
}

// Single packed 256x5 buffer keeps device pointer count within the 24-buffer cap:
// rows 0..2: BrightEye (white-area, pupil-other, pupil-highlight),
// row 3: moisturizing::kMixCurve, row 4: face_highlight_input_lut.
inline const Halide::Buffer<uint8_t> &beauty_curves_lut() {
  static const auto table = [] {
    const auto asset = [](const char *name) {
      return std::filesystem::path(__FILE__)
                 .parent_path()
                 .parent_path()
                 .parent_path() /
             "assets/pixcake" / name;
    };
#ifdef PM_EYE_WHITE_AREA_LUT_PATH
    const auto white = load_curve_256(PM_EYE_WHITE_AREA_LUT_PATH);
#else
    const auto white = load_curve_256(asset("eye-white-area.lut"));
#endif
#ifdef PM_EYE_PUPIL_OTHER_LUT_PATH
    const auto other = load_curve_256(PM_EYE_PUPIL_OTHER_LUT_PATH);
#else
    const auto other = load_curve_256(asset("eye-pupil-other.lut"));
#endif
#ifdef PM_EYE_PUPIL_HIGHLIGHT_LUT_PATH
    const auto highlight = load_curve_256(PM_EYE_PUPIL_HIGHLIGHT_LUT_PATH);
#else
    const auto highlight = load_curve_256(asset("eye-pupil-highlight.lut"));
#endif
    Halide::Buffer<uint8_t> buf(256, 5);
    for (int i = 0; i < 256; ++i) {
      buf(i, 0) = white[i];
      buf(i, 1) = other[i];
      buf(i, 2) = highlight[i];
      buf(i, 3) = moisturizing::kMixCurve[i];
      buf(i, 4) = face_highlight_input_lut::table_nearest_even[i];
    }
    return buf;
  }();
  return table;
}

inline const Halide::Buffer<uint8_t> &eye_pupil_sat_lut() {
#ifdef PM_EYE_PUPIL_SAT_LUT_PATH
  static const auto atlas = skin_whiten::load_lut(PM_EYE_PUPIL_SAT_LUT_PATH);
#else
  static const auto atlas = skin_whiten::load_lut(
      std::filesystem::path(__FILE__)
          .parent_path()
          .parent_path()
          .parent_path() /
      "assets/pixcake/eye-pupil-sat.rgb");
#endif
  return atlas;
}

// Packed teeth-whiten (planes 0..2) + teeth-bright (planes 3..5) saves one binding.
inline const Halide::Buffer<uint8_t> &teeth_pair_lut() {
  static const auto atlas = skin_whiten::detail::pack_direction_luts(
      teeth_whiten::whiten_lut(), teeth_whiten::bright_lut());
  return atlas;
}

// Linear Let-binding helper: keeps shared Halide subexpressions a DAG so
// multi-tap/multi-stage shaders never expand exponentially before lowering.
struct ExprLets {
  std::vector<std::pair<std::string, Halide::Expr>> defs;
  Halide::Expr bind(Halide::Expr e, const char *prefix = "pb_let") {
    std::string name = Halide::Internal::unique_name(prefix);
    Halide::Type ty = e.type();
    defs.emplace_back(std::move(name), std::move(e));
    return Halide::Internal::Variable::make(ty, defs.back().first);
  }
  template <size_t N>
  std::array<Halide::Expr, N> bind_array(const std::array<Halide::Expr, N> &arr,
                                          const char *prefix = "pb_let") {
    std::array<Halide::Expr, N> out;
    for (size_t i = 0; i < N; ++i) {
      out[i] = bind(arr[i], prefix);
    }
    return out;
  }
  Halide::Expr finish(Halide::Expr e) const {
    for (auto it = defs.rbegin(); it != defs.rend(); ++it) {
      e = Halide::Internal::Let::make(it->first, it->second, e);
    }
    return e;
  }
  template <size_t N>
  std::array<Halide::Expr, N> finish_array(std::array<Halide::Expr, N> arr) const {
    for (auto &e : arr) {
      e = finish(e);
    }
    return arr;
  }
};

// Normalized GL 1D curve lookup (matches BrightEye & RetouchMoisturizingWeightData).
inline Halide::Expr curve_lut_row_norm(ExprLets &lets,
                                       const Halide::Buffer<uint8_t> &curves,
                                       int row, Halide::Expr value) {
  using namespace Halide;
  Expr px = lets.bind(clamp(value * 256.0f - 0.5f, 0.0f, 255.0f), "lut_px");
  Expr ix = lets.bind(cast<int32_t>(floor(px)), "lut_ix");
  Expr s0 = cast<float>(curves(clamp(ix, 0, 255), row)) * (1.0f / 255.0f);
  Expr s1 = cast<float>(curves(clamp(ix + 1, 0, 255), row)) * (1.0f / 255.0f);
  return lets.bind(lerp(s0, s1, px - floor(px)), "lut_v");
}

inline Halide::Expr curve_lut_row_norm(const Halide::Buffer<uint8_t> &curves,
                                       int row, Halide::Expr value) {
  ExprLets lets;
  return lets.finish(curve_lut_row_norm(lets, curves, row, std::move(value)));
}

// Direct byte indexing (cv::LUT style for face_highlight_input_lut).
inline Halide::Expr curve_lut_row_byte(const Halide::Buffer<uint8_t> &curves,
                                       int row, Halide::Expr value) {
  using namespace Halide;
  Expr idx = clamp(cast<int32_t>(round(clamp(value, 0.0f, 1.0f) * 255.0f)), 0, 255);
  return cast<float>(curves(idx, row)) * (1.0f / 255.0f);
}

// Multi-scale directional dark-reference catchlight detector.
// Traces 8 compass rays across radii {2, 4, 7, 11} * ms and takes the
// upper-median (5th-smallest) ray minimum so solid catchlights fill completely
// while broad light-colored irises adjacent to a dark pupil are never falsely triggered.
inline Halide::Expr detect_eye_catchlight_raw(
    const Halide::Func &neighbor_rgb, Halide::Expr x, Halide::Expr y,
    Halide::Expr pupil_mask, Halide::Expr degree, Halide::Expr tile_ox,
    Halide::Expr tile_oy, Halide::Expr canvas_w, Halide::Expr canvas_h) {
  using namespace Halide;
  ExprLets lets;

  Expr deg = lets.bind(clamp(degree, 0.0f, 1.0f), "cl_deg");
  Expr active = lets.bind(deg > 0.0f && pupil_mask > 0.05f, "cl_act");
  Expr min_x = lets.bind(-tile_ox, "cl_minx");
  Expr max_x = lets.bind(max(canvas_w - 1 - tile_ox, 0), "cl_maxx");
  Expr min_y = lets.bind(-tile_oy, "cl_miny");
  Expr max_y = lets.bind(max(canvas_h - 1 - tile_oy, 0), "cl_maxy");
  auto safe_at = [&](Expr sx, Expr sy, int ch) {
    return neighbor_rgb(clamp(sx, min_x, max_x), clamp(sy, min_y, max_y), ch);
  };
  auto gray_at = [&](Expr sx, Expr sy) {
    return bright_eye::grayscale_u8(
        byte_from_unit(safe_at(sx, sy, 0)),
        byte_from_unit(safe_at(sx, sy, 1)),
        byte_from_unit(safe_at(sx, sy, 2)));
  };

  Expr r0 = lets.bind(safe_at(x, y, 0), "cl_r0");
  Expr g0 = lets.bind(safe_at(x, y, 1), "cl_g0");
  Expr b0 = lets.bind(safe_at(x, y, 2), "cl_b0");
  Expr g_center = lets.bind(
      cast<int32_t>(bright_eye::grayscale_u8(
          byte_from_unit(r0), byte_from_unit(g0), byte_from_unit(b0))),
      "cl_gc");
  Expr step = lets.bind(
      clamp(min(cast<float>(canvas_w), cast<float>(canvas_h)) / 720.0f,
            1.0f, 6.0f),
      "cl_step");
  Expr ms = lets.bind(clamp(cast<int32_t>(round(step)), 1, 5), "cl_ms");

  // 8 compass directions with Euclidean-matched radii {2, 4, 7, 11} * ms.
  static constexpr int kCardR[4] = {2, 4, 7, 11};
  static constexpr int kDiagR[4] = {1, 3, 5, 8};
  static constexpr int kDir[8][2] = {
      {1, 0}, {-1, 0}, {0, 1}, {0, -1},
      {1, 1}, {-1, 1}, {1, -1}, {-1, -1}};
  std::array<Expr, 8> ray_min;
  for (int d = 0; d < 8; ++d) {
    const int *radii = (d < 4) ? kCardR : kDiagR;
    Expr mn = g_center;
    for (int ri = 0; ri < 4; ++ri) {
      Expr ox = lets.bind(x + kDir[d][0] * radii[ri] * ms, "cl_ox");
      Expr oy = lets.bind(y + kDir[d][1] * radii[ri] * ms, "cl_oy");
      Expr gn = lets.bind(cast<int32_t>(gray_at(ox, oy)), "cl_gn");
      mn = lets.bind(min(mn, gn), "cl_rm");
    }
    ray_min[d] = mn;
  }

  // Exact 8-element sorting network to extract the 5th-smallest ray minimum (index 4).
  auto cas = [&](int i, int j) {
    Expr a = ray_min[i];
    Expr b = ray_min[j];
    ray_min[i] = lets.bind(min(a, b), "cl_sn");
    ray_min[j] = lets.bind(max(a, b), "cl_sx");
  };
  cas(0, 1); cas(2, 3); cas(4, 5); cas(6, 7);
  cas(0, 2); cas(1, 3); cas(4, 6); cas(5, 7);
  cas(1, 2); cas(5, 6);
  cas(0, 4); cas(1, 5); cas(2, 6); cas(3, 7);
  cas(2, 4); cas(3, 5);
  cas(1, 2); cas(3, 4); cas(5, 6);

  Expr g_open = ray_min[5];
  Expr residual = lets.bind(
      clamp((cast<float>(g_center - g_open) - 18.0f) * (1.0f / 28.0f), 0.0f, 1.0f),
      "cl_res");
  Expr luma_src = lets.bind(0.299f * r0 + 0.587f * g0 + 0.114f * b0, "cl_ly");
  // Smoothstep(0.32, 0.50) rejects dark/mid-gray iris rings while preserving bright catchlights.
  Expr luma_t = lets.bind(clamp((luma_src - 0.32f) * (1.0f / 0.18f), 0.0f, 1.0f), "cl_lt");
  Expr catchlight_gate = lets.bind(luma_t * luma_t * (3.0f - 2.0f * luma_t), "cl_cg");
  return lets.finish(select(active, residual * catchlight_gate, 0.0f));
}

// Calibrated eye brightening (bright_eye.h + bright_eye_uniforms.h).
inline std::array<Halide::Expr, 3> apply_pixcake_bright_eye_rgb(
    const Halide::Func &src_rgb, const Halide::Func &neighbor_rgb,
    Halide::Expr x, Halide::Expr y, Halide::Expr eye_mask,
    Halide::Expr pupil_mask, Halide::Expr degree, Halide::Expr tile_ox,
    Halide::Expr tile_oy, Halide::Expr canvas_w, Halide::Expr canvas_h,
    bool spatial_neighbors,
    Halide::Expr white_scale = Halide::Expr(1.0f),
    Halide::Expr highlight_scale = Halide::Expr(1.0f),
    Halide::Expr pupil_scale = Halide::Expr(1.0f),
    Halide::Expr precomputed_high_mask = Halide::Expr()) {
  using namespace Halide;
  const auto &curves = beauty_curves_lut();
  const auto &sat_atlas = eye_pupil_sat_lut();
  ExprLets lets;

  Expr deg = lets.bind(clamp(degree, 0.0f, 1.0f), "be_deg");
  Expr eye_m = lets.bind(clamp(eye_mask, 0.0f, 1.0f), "be_eye");
  Expr pupil_m = lets.bind(clamp(pupil_mask, 0.0f, 1.0f), "be_pup");
  Expr active = lets.bind(deg > 0.0f && eye_mask > 0.05f, "be_act");

  Expr min_x = lets.bind(-tile_ox, "be_minx");
  Expr max_x = lets.bind(max(canvas_w - 1 - tile_ox, 0), "be_maxx");
  Expr min_y = lets.bind(-tile_oy, "be_miny");
  Expr max_y = lets.bind(max(canvas_h - 1 - tile_oy, 0), "be_maxy");
  auto safe_at = [&](Expr sx, Expr sy, int ch) {
    return neighbor_rgb(clamp(sx, min_x, max_x), clamp(sy, min_y, max_y), ch);
  };
  auto sample_bilin = [&](Expr fx, Expr fy, int ch) {
    Expr bfx = lets.bind(fx, "be_fx");
    Expr bfy = lets.bind(fy, "be_fy");
    Expr ix = lets.bind(cast<int32_t>(floor(bfx)), "be_ix");
    Expr iy = lets.bind(cast<int32_t>(floor(bfy)), "be_iy");
    Expr tx = lets.bind(bfx - floor(bfx), "be_tx");
    Expr ty = lets.bind(bfy - floor(bfy), "be_ty");
    return lets.bind(
        lerp(lerp(safe_at(ix, iy, ch), safe_at(ix + 1, iy, ch), tx),
             lerp(safe_at(ix, iy + 1, ch), safe_at(ix + 1, iy + 1, ch), tx),
             ty),
        "be_nb");
  };

  bright_eye::RGB src, white, other, highlight;
  for (int k = 0; k < 3; ++k) {
    src[k] = lets.bind(src_rgb(x, y, k), "be_src");
    white[k] = curve_lut_row_norm(lets, curves, 0, src[k]);
    other[k] = curve_lut_row_norm(lets, curves, 1, src[k]);
    highlight[k] = curve_lut_row_norm(lets, curves, 2, src[k]);
  }
  bright_eye::Neighbors neighbors;
  Expr high_mask = Expr(0.0f);
  if (spatial_neighbors) {
    Expr step = lets.bind(
        clamp(min(cast<float>(canvas_w), cast<float>(canvas_h)) / 720.0f,
              1.0f, 6.0f),
        "be_step");
    auto coords = bright_eye::sharp_coordinates(cast<float>(x), cast<float>(y),
                                                step, step);
    for (int i = 0; i < 8; ++i) {
      Expr cx = lets.bind(coords[i][0], "be_cx");
      Expr cy = lets.bind(coords[i][1], "be_cy");
      for (int k = 0; k < 3; ++k) {
        neighbors[i][k] = sample_bilin(cx, cy, k);
      }
    }
    if (precomputed_high_mask.defined()) {
      high_mask = lets.bind(clamp(precomputed_high_mask, 0.0f, 1.0f), "be_hm");
    } else {
      high_mask = lets.bind(
          detect_eye_catchlight_raw(neighbor_rgb, x, y, pupil_m, deg,
                                    tile_ox, tile_oy, canvas_w, canvas_h),
          "be_hm");
    }
  } else {
    for (int i = 0; i < 8; ++i) neighbors[i] = src;
  }

  // Exact calibrated eye brightening uniforms.
  Expr ws = lets.bind(clamp(white_scale, 0.0f, 1.0f), "be_ws");
  Expr hs = lets.bind(clamp(highlight_scale, 0.0f, 1.0f), "be_hs_sc");
  Expr ps = lets.bind(clamp(pupil_scale, 0.0f, 1.0f), "be_ps");
  bright_eye::PupilUniforms u{
      deg * 1.0f,
      Expr(1.00f) * ws,
      Expr(0.85f) * ps,
      Expr(1.79f) * hs,
      Expr(0.51f) * max(ps, select(hs > 0.0f, Expr(0.5f), Expr(0.0f))),
      spatial_neighbors ? Expr(0.66f) * ps : Expr(0.0f),
      Expr(13.0f / 255.0f),
      Expr(2.11f)};
  Expr hi_w = lets.bind(
      bright_eye::highlight_weight(pupil_mask, high_mask, false, Expr(1.0f)),
      "be_hiw");
  bright_eye::RGB before = lets.bind_array(
      bright_eye::pupil_before_sat(src, other, highlight, neighbors, hi_w, u),
      "be_bef");
  auto atlas = bright_eye::atlas_coordinates(before);
  Expr low_ax = lets.bind(atlas.low[0] * 512.0f - 0.5f, "be_lax");
  Expr low_ay = lets.bind(atlas.low[1] * 512.0f - 0.5f, "be_lay");
  Expr high_ax = lets.bind(atlas.high[0] * 512.0f - 0.5f, "be_hax");
  Expr high_ay = lets.bind(atlas.high[1] * 512.0f - 0.5f, "be_hay");
  Expr atlas_frac = lets.bind(atlas.fraction, "be_afr");
  Func atlas_fn;
  Var ax, ay, ac;
  atlas_fn(ax, ay, ac) = sat_atlas(ax, ay, ac);
  bright_eye::RGB low_s, hi_s;
  for (int k = 0; k < 3; ++k) {
    low_s[k] = lets.bind(
        bright_eye::sample_linear_clamp(atlas_fn, low_ax, low_ay, k, 512, 512) *
            (1.0f / 255.0f),
        "be_ls");
    hi_s[k] = lets.bind(
        bright_eye::sample_linear_clamp(atlas_fn, high_ax, high_ay, k, 512, 512) *
            (1.0f / 255.0f),
        "be_hs");
  }
  bright_eye::RGB sat = lets.bind_array(
      bright_eye::atlas_finish(low_s, hi_s, atlas_frac), "be_sat");
  Expr eye_active = lets.bind(select(eye_mask > 0.05f, Expr(1.0f), Expr(0.0f)),
                              "be_eact");
  bright_eye::RGBA fin = bright_eye::pupil_finish(
      {src[0], src[1], src[2], Expr(1.0f)}, white, before, sat, eye_active,
      eye_m, pupil_m, u);
  return lets.finish_array<3>({select(active, fin[0], src[0]),
                               select(active, fin[1], src[1]),
                               select(active, fin[2], src[2])});
}

inline Halide::Expr apply_pixcake_bright_eye(
    const Halide::Func &src_rgb, const Halide::Func &neighbor_rgb,
    Halide::Expr x, Halide::Expr y, Halide::Expr c, Halide::Expr eye_mask,
    Halide::Expr pupil_mask, Halide::Expr degree, Halide::Expr tile_ox,
    Halide::Expr tile_oy, Halide::Expr canvas_w, Halide::Expr canvas_h,
    bool spatial_neighbors) {
  auto rgb = apply_pixcake_bright_eye_rgb(
      src_rgb, neighbor_rgb, std::move(x), std::move(y), std::move(eye_mask),
      std::move(pupil_mask), std::move(degree), std::move(tile_ox),
      std::move(tile_oy), std::move(canvas_w), std::move(canvas_h),
      spatial_neighbors);
  return Halide::select(c == 0, rgb[0], c == 1, rgb[1], rgb[2]);
}

// PixCake EyeWhiten sclera bloodshot capillary removal (eye_whiten.h).
inline std::array<Halide::Expr, 3> apply_pixcake_eye_whiten_rgb(
    const std::array<Halide::Expr, 3> &src_rgb_vals,
    const Halide::Func &neighbor_rgb, Halide::Expr x, Halide::Expr y,
    Halide::Expr sclera_mask, Halide::Expr degree, Halide::Expr tile_ox,
    Halide::Expr tile_oy, Halide::Expr canvas_w, Halide::Expr canvas_h,
    bool spatial_sclera, bool device_supports_fp64) {
  using namespace Halide;
  ExprLets lets;

  Expr min_x = lets.bind(-tile_ox, "ew_minx");
  Expr max_x = lets.bind(max(canvas_w - 1 - tile_ox, 0), "ew_maxx");
  Expr min_y = lets.bind(-tile_oy, "ew_miny");
  Expr max_y = lets.bind(max(canvas_h - 1 - tile_oy, 0), "ew_maxy");
  auto safe_at = [&](Expr sx, Expr sy, int ch) {
    return neighbor_rgb(clamp(sx, min_x, max_x), clamp(sy, min_y, max_y), ch);
  };
  Expr r = lets.bind(src_rgb_vals[0], "ew_r");
  Expr g = lets.bind(src_rgb_vals[1], "ew_g");
  Expr b = lets.bind(src_rgb_vals[2], "ew_b");
  Expr deg = lets.bind(clamp(degree, 0.0f, 1.0f), "ew_deg");
  Expr sclera = lets.bind(clamp(sclera_mask, 0.0f, 1.0f), "ew_scl");
  Expr active = lets.bind(deg > 0.0f && sclera_mask > 0.001f, "ew_act");
  Expr max_gb = lets.bind(max(g, b), "ew_mgb");
  Expr red_excess = lets.bind(max(r - 0.5f * (g + b), 0.0f), "ew_re");
  Expr red_over_g = lets.bind(max(r - g, 0.0f), "ew_rg");
  Expr red_metric = lets.bind(max(red_excess, red_over_g * 0.90f), "ew_rm");

  Expr ref_y = lets.bind(0.299f * r + 0.587f * g + 0.114f * b, "ew_ry0");
  Expr clean_conf = Expr(0.0f);
  if (spatial_sclera) {
    Expr step = lets.bind(
        clamp(cast<int32_t>(round(
                  min(cast<float>(canvas_w), cast<float>(canvas_h)) / 240.0f)),
              2, 12),
        "ew_step");
    const int kOff[8][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1},
                            {-1, -1}, {1, -1}, {-1, 1}, {1, 1}};
    Expr sum_y = Expr(0.0f), sum_w = Expr(0.0f);
    for (int k = 0; k < 8; ++k) {
      Expr sx = lets.bind(x + kOff[k][0] * step, "ew_sx");
      Expr sy = lets.bind(y + kOff[k][1] * step, "ew_sy");
      Expr nr = lets.bind(safe_at(sx, sy, 0), "ew_nr");
      Expr ng = lets.bind(safe_at(sx, sy, 1), "ew_ng");
      Expr nb = lets.bind(safe_at(sx, sy, 2), "ew_nb");
      Expr n_red = lets.bind(
          max(max(nr - 0.5f * (ng + nb), 0.0f), max(nr - ng, 0.0f) * 0.9f),
          "ew_nred");
      Expr n_purity = lets.bind(1.0f / (1.0f + pow(n_red * 20.0f, 2.0f)), "ew_npur");
      Expr n_bright = lets.bind(smooth_unit((max(ng, nb) - 0.30f) / 0.35f), "ew_nbr");
      Expr n_w = lets.bind(n_purity * n_bright, "ew_nw");
      Expr n_luma = lets.bind(0.299f * nr + 0.587f * ng + 0.114f * nb, "ew_nl");
      sum_y = lets.bind(sum_y + n_luma * n_w, "ew_sy_acc");
      sum_w = lets.bind(sum_w + n_w, "ew_sw_acc");
    }
    clean_conf = lets.bind(clamp(sum_w * 0.65f, 0.0f, 1.0f), "ew_cc");
    ref_y = lets.bind(select(sum_w > 0.05f, sum_y / max(sum_w, 1e-4f), ref_y),
                      "ew_ry");
  }

  Expr neutral_gb = lets.bind(0.5f * (g + b), "ew_ngb");
  Expr vein_mask = lets.bind(clamp((red_metric - 0.006f) * 18.0f, 0.0f, 1.0f), "ew_vm");
  Expr healthy_target_y = lets.bind(
      max(max_gb, lerp(max_gb, ref_y, 0.88f * clean_conf)), "ew_hty");
  Expr has_clean = lets.bind(clean_conf > 0.15f, "ew_hc");
  Expr t1_r = lets.bind(
      select(has_clean, lerp(r, min(r, healthy_target_y), 0.92f * clean_conf),
             min(r, neutral_gb + 0.005f)),
      "ew_t1r");
  Expr t1_g = lets.bind(
      max(g, select(has_clean, healthy_target_y,
                    lerp(g, max_gb, 0.55f) + red_metric * 0.35f)),
      "ew_t1g");
  Expr t1_b = lets.bind(
      max(b, select(has_clean, healthy_target_y,
                    lerp(b, max_gb, 0.55f) + red_metric * 0.40f)),
      "ew_t1b");
  Expr t2_y = lets.bind(min(max(healthy_target_y, r) + 0.055f, 1.0f), "ew_t2y");
  Expr t2_r = lets.bind(select(has_clean, t2_y, r), "ew_t2r");
  Expr t2_g = lets.bind(max(g, t2_y), "ew_t2g");
  Expr t2_b = lets.bind(max(b, t2_y), "ew_t2b");

  std::array<Expr, 3> out_rgb;
  if (device_supports_fp64) {
    Expr m1 = lets.bind(byte_from_unit(select(sclera > 0.001f, vein_mask, 0.0f)),
                        "ew_m1");
    Expr m2 = lets.bind(byte_from_unit(sclera * 0.58f), "ew_m2");
    Expr gate = lets.bind(byte_from_unit(sclera), "ew_gt");
    eye_whiten::Color orig_b{lets.bind(byte_from_unit(r), "ew_ob0"),
                             lets.bind(byte_from_unit(g), "ew_ob1"),
                             lets.bind(byte_from_unit(b), "ew_ob2")};
    eye_whiten::Color t1_b8{lets.bind(byte_from_unit(t1_r), "ew_t1b0"),
                            lets.bind(byte_from_unit(t1_g), "ew_t1b1"),
                            lets.bind(byte_from_unit(t1_b), "ew_t1b2")};
    eye_whiten::Color t2_b8{lets.bind(byte_from_unit(t2_r), "ew_t2b0"),
                            lets.bind(byte_from_unit(t2_g), "ew_t2b1"),
                            lets.bind(byte_from_unit(t2_b), "ew_t2b2")};
    auto deltas = eye_whiten::masked_deltas(orig_b, t1_b8, t2_b8, m1, m2, gate);
    auto delta0 = lets.bind_array(deltas[0], "ew_dl0");
    auto delta1 = lets.bind_array(deltas[1], "ew_dl1");
    auto d1 = lets.bind_array(
        eye_whiten::evaluate_degree_baseline_nearest_even(delta0, deg), "ew_d1");
    auto d2 = lets.bind_array(
        eye_whiten::evaluate_degree_baseline_nearest_even(delta1, deg * 0.65f),
        "ew_d2");
    auto corrected = lets.bind_array(
        eye_whiten::combine_nearest_even(orig_b, d1, d2), "ew_cor");
    auto field = lets.bind_array(
        eye_whiten::prepare_field_nearest_even(d1), "ew_fld");
    auto resid = lets.bind_array(
        eye_whiten::residual_nearest_even(orig_b, corrected, field), "ew_rsd");
    for (int k = 0; k < 3; ++k) {
      Expr adjusted = eye_whiten::detail::f32(
          eye_whiten::detail::wide(corrected[k]) +
          eye_whiten::detail::wide(resid[k]) * Halide::Expr(0.12));
      Expr fin_k = eye_whiten::detail::byte_nearest_even(adjusted);
      out_rgb[k] = select(active, cast<float>(fin_k) * (1.0f / 255.0f),
                          src_rgb_vals[k]);
    }
  } else {
    Expr a_w = lets.bind(min(vein_mask, sclera), "ew_aw");
    Expr b_w = lets.bind(min(sclera * 0.58f, sclera), "ew_bw");
    std::array<Expr, 3> orig_arr{r, g, b};
    std::array<Expr, 3> t1_arr{t1_r, t1_g, t1_b};
    std::array<Expr, 3> t2_arr{t2_r, t2_g, t2_b};
    for (int k = 0; k < 3; ++k) {
      Expr d1_f = lets.bind((t1_arr[k] - orig_arr[k]) * a_w * deg, "ew_d1f");
      Expr after1 = lets.bind(clamp(orig_arr[k] + d1_f, 0.0f, 1.0f), "ew_af1");
      Expr d2_f = lets.bind((t2_arr[k] - after1) * b_w * (deg * 0.65f), "ew_d2f");
      Expr field_f = lets.bind(
          exp(-(d1_f * 255.0f) * (d1_f * 255.0f) * (1.0f / 256.0f)), "ew_flf");
      Expr resid_f = lets.bind(
          (orig_arr[k] - (orig_arr[k] + d1_f + d2_f)) * field_f * 0.12f, "ew_rsf");
      Expr res = clamp(orig_arr[k] + d1_f + d2_f + resid_f, 0.0f, 1.0f);
      out_rgb[k] = select(active, res, orig_arr[k]);
    }
  }
  return lets.finish_array(std::move(out_rgb));
}

inline Halide::Expr apply_pixcake_eye_whiten(
    const Halide::Func &src_rgb, const Halide::Func &neighbor_rgb,
    Halide::Expr x, Halide::Expr y, Halide::Expr c, Halide::Expr sclera_mask,
    Halide::Expr degree, Halide::Expr tile_ox, Halide::Expr tile_oy,
    Halide::Expr canvas_w, Halide::Expr canvas_h, bool spatial_sclera,
    bool device_supports_fp64) {
  auto rgb = apply_pixcake_eye_whiten_rgb(
      {src_rgb(x, y, 0), src_rgb(x, y, 1), src_rgb(x, y, 2)}, neighbor_rgb,
      std::move(x), std::move(y), std::move(sclera_mask), std::move(degree),
      std::move(tile_ox), std::move(tile_oy), std::move(canvas_w),
      std::move(canvas_h), spatial_sclera, device_supports_fp64);
  return Halide::select(c == 0, rgb[0], c == 1, rgb[1], rgb[2]);
}

} // namespace pixcake_detail

inline portraiture_cpu::Result
build_pixcake_beauty(const PixcakeBeautyInputs &in) {
  using namespace Halide;
  using pixcake_detail::bounded_coord;
  using pixcake_detail::byte_from_unit;

  Var x{"pb_x"}, y{"pb_y"}, c{"pb_c"};
  const Expr cw = max(in.canvas_width, 1);
  const Expr ch = max(in.canvas_height, 1);

  std::vector<Func> stages;
  auto push_stage_3d = [&](Func f, Expr, Expr, int channels) {
    const auto args = f.args();
    f.bound(args[2], 0, channels);
    stages.push_back(f);
  };
  auto push_lowpass = [&](hlfreq::Lowpass &lp, Expr w, Expr h) {
    const auto h_args = lp.horizontal.args();
    lp.horizontal.bound(h_args[2], 0, 3);
    stages.push_back(lp.horizontal);
    push_stage_3d(lp.blurred, w, h, 3);
  };
  auto load_rgb_f32 = [&](const Func &buf, Expr bx, Expr by) -> std::array<Expr, 4> {
    return {cast<float>(buf(bx, by, 0)) * (1.0f / 255.0f),
            cast<float>(buf(bx, by, 1)) * (1.0f / 255.0f),
            cast<float>(buf(bx, by, 2)) * (1.0f / 255.0f), Expr(1.0f)};
  };
  auto sample_u8_rgba = [&](const Func &buf, Expr fx, Expr fy) -> std::array<Expr, 4> {
    Expr ix = bounded_coord(cast<int32_t>(floor(fx + 0.5f)), cw);
    Expr iy = bounded_coord(cast<int32_t>(floor(fy + 0.5f)), ch);
    return load_rgb_f32(buf, ix, iy);
  };

  push_stage_3d(in.masks_u8, cw, ch, 4);
  push_stage_3d(in.source_rgb8, cw, ch, 3);

  Func src_safe{"u6_pb_src_safe"};
  src_safe(x, y, c) = in.source_rgb8(bounded_coord(x, cw), bounded_coord(y, ch),
                                     clamp(c, 0, 2));

  // 1. Multi-band PixCake HLFreq triangular lowpass pyramid (0x14232ec10).
  // Scale physical filter footprints consistently across preview (~1366px short
  // edge) and full-res 1:1/export (~4688px short edge) using constant-tap
  // dilated passes so preview, 1:1 zoom, and export look identical.
  Expr res_scale = clamp(cast<float>(min(cw, ch)) / 1366.0f, 1.0f, 4.0f);
  Expr fine_stride = clamp(cast<int32_t>(round(res_scale)), 1, 4);

  hlfreq::Lowpass base_fine_low =
      hlfreq::triangular_lowpass(src_safe, cw, ch, Expr(3));
  push_lowpass(base_fine_low, cw, ch);

  Func fine_scaled_h{"u6_pb_fine_sh"}, fine_scaled_v{"u6_pb_fine_sv"};
  {
    Expr cc = clamp(c, 0, 2);
    Expr bx = bounded_coord(x, cw);
    Expr by = bounded_coord(y, ch);
    Expr h_num = 0;
    for (int k = -3; k <= 3; ++k) {
      int w = 4 - std::abs(k);
      h_num += w * cast<int32_t>(base_fine_low.blurred(
                       bounded_coord(x + k * fine_stride, cw), by, cc));
    }
    fine_scaled_h(x, y, c) = select(
        fine_stride > 1, cast<uint8_t>((h_num + 8) / 16),
        base_fine_low.blurred(bx, by, cc));
    Expr v_num = 0;
    for (int k = -3; k <= 3; ++k) {
      int w = 4 - std::abs(k);
      v_num += w * cast<int32_t>(fine_scaled_h(
                       bx, bounded_coord(y + k * fine_stride, ch), cc));
    }
    fine_scaled_v(x, y, c) = select(
        fine_stride > 1, cast<uint8_t>((v_num + 8) / 16),
        fine_scaled_h(bx, by, cc));
  }
  push_stage_3d(fine_scaled_h, cw, ch, 3);
  push_stage_3d(fine_scaled_v, cw, ch, 3);
  hlfreq::Lowpass fine_low{fine_scaled_h, fine_scaled_v};

  Func fine_safe{"u6_pb_fine_safe"};
  fine_safe(x, y, c) =
      fine_low.blurred(bounded_coord(x, cw), bounded_coord(y, ch), clamp(c, 0, 2));
  hlfreq::Lowpass base_coarse_low =
      hlfreq::triangular_lowpass(fine_safe, cw, ch, Expr(9));
  push_lowpass(base_coarse_low, cw, ch);

  Func coarse_scaled_h{"u6_pb_coarse_sh"}, coarse_scaled_v{"u6_pb_coarse_sv"};
  {
    Expr cc = clamp(c, 0, 2);
    Expr bx = bounded_coord(x, cw);
    Expr by = bounded_coord(y, ch);
    Expr coarse_stride = fine_stride * 3;
    Expr h_num = 0;
    for (int k = -3; k <= 3; ++k) {
      int w = 4 - std::abs(k);
      h_num += w * cast<int32_t>(base_coarse_low.blurred(
                       bounded_coord(x + k * coarse_stride, cw), by, cc));
    }
    coarse_scaled_h(x, y, c) = select(
        fine_stride > 1, cast<uint8_t>((h_num + 8) / 16),
        base_coarse_low.blurred(bx, by, cc));
    Expr v_num = 0;
    for (int k = -3; k <= 3; ++k) {
      int w = 4 - std::abs(k);
      v_num += w * cast<int32_t>(coarse_scaled_h(
                       bx, bounded_coord(y + k * coarse_stride, ch), cc));
    }
    coarse_scaled_v(x, y, c) = select(
        fine_stride > 1, cast<uint8_t>((v_num + 8) / 16),
        coarse_scaled_h(bx, by, cc));
  }
  push_stage_3d(coarse_scaled_h, cw, ch, 3);
  push_stage_3d(coarse_scaled_v, cw, ch, 3);
  hlfreq::Lowpass coarse_low{coarse_scaled_h, coarse_scaled_v};

  // Skin-mask-normalized regional skin reference (5x5 resolution-adaptive stencil
  // over coarse_low) prevents hair/collar/lip bleed during tone unification and
  // 3D contour soft-light sculpting without dynamic RDom interval expansion.
  Func skin_ref_u8{"u6_pb_skin_ref"};
  {
    Expr ref_step = clamp(min(cw, ch) / 320, 4, 16);
    Expr cc = clamp(c, 0, 2);
    Expr num = 0;
    Expr den = 0;
    for (int dy = -2; dy <= 2; ++dy) {
      for (int dx = -2; dx <= 2; ++dx) {
        const int spatial_w = (3 - std::abs(dx)) * (3 - std::abs(dy));
        Expr sx = bounded_coord(x + dx * ref_step, cw);
        Expr sy = bounded_coord(y + dy * ref_step, ch);
        Expr m_skin = max(cast<int32_t>(in.masks_u8(sx, sy, 0)),
                          cast<int32_t>(in.masks_u8(sx, sy, 1)));
        Expr w = spatial_w * (1 + 16 * m_skin);
        num += w * cast<int32_t>(coarse_low.blurred(sx, sy, cc));
        den += w;
      }
    }
    den = max(den, 1);
    skin_ref_u8(x, y, c) = cast<uint8_t>(clamp((num + (den >> 1)) / den, 0, 255));
  }
  push_stage_3d(skin_ref_u8, cw, ch, 3);

  // Large-scale skin-aware multi-tap envelope (~+/-80px on full-res exports)
  // isolating macro lighting from cheek/neck discoloration patches.
  Func skin_wide_u8{"u6_pb_skin_wide"};
  {
    pixcake_detail::ExprLets lets;
    Expr bx = lets.bind(bounded_coord(x, cw), "sw_bx");
    Expr by = lets.bind(bounded_coord(y, ch), "sw_by");
    Expr center_is_face = lets.bind(
        in.masks_u8(bx, by, 0) >= in.masks_u8(bx, by, 1), "sw_cf");
    Expr wide_step = lets.bind(clamp(min(cw, ch) / 96, 4, 48), "sw_step");
    Expr sum_r = Expr(0.0f), sum_g = Expr(0.0f), sum_b = Expr(0.0f),
         sum_w = Expr(0.0f);
    for (int dy = -2; dy <= 2; ++dy) {
      for (int dx = -2; dx <= 2; ++dx) {
        const float spatial_w =
            static_cast<float>((3 - std::abs(dx)) * (3 - std::abs(dy)));
        Expr sx = lets.bind(bounded_coord(x + dx * wide_step, cw), "sw_sx");
        Expr sy = lets.bind(bounded_coord(y + dy * wide_step, ch), "sw_sy");
        Expr m_same = lets.bind(
            cast<float>(select(center_is_face, in.masks_u8(sx, sy, 0),
                               in.masks_u8(sx, sy, 1))) *
                (1.0f / 255.0f),
            "sw_ms");
        Expr r_s = lets.bind(
            cast<float>(skin_ref_u8(sx, sy, 0)) * (1.0f / 255.0f), "sw_rs");
        Expr g_s = lets.bind(
            cast<float>(skin_ref_u8(sx, sy, 1)) * (1.0f / 255.0f), "sw_gs");
        Expr b_s = lets.bind(
            cast<float>(skin_ref_u8(sx, sy, 2)) * (1.0f / 255.0f), "sw_bs");
        Expr luma_s = lets.bind(
            0.299f * r_s + 0.587f * g_s + 0.114f * b_s, "sw_ly");
        Expr lum_w = lets.bind(
            clamp(1.0f - abs(luma_s - 0.54f) * 1.9f, 0.15f, 1.0f), "sw_lw");
        Expr rp_x = lets.bind(max(r_s - g_s - 0.14f, 0.0f) * 7.0f, "sw_rx");
        Expr red_pen = lets.bind(1.0f / (1.0f + rp_x * rp_x), "sw_rp");
        Expr w = lets.bind(spatial_w * (0.04f + m_same) * lum_w * red_pen,
                           "sw_w");
        sum_r = lets.bind(sum_r + r_s * w, "sw_sr");
        sum_g = lets.bind(sum_g + g_s * w, "sw_sg");
        sum_b = lets.bind(sum_b + b_s * w, "sw_sb");
        sum_w = lets.bind(sum_w + w, "sw_sw");
      }
    }
    Expr denom = lets.bind(max(sum_w, 1e-4f), "sw_den");
    Expr val = select(c == 0, sum_r / denom, c == 1, sum_g / denom,
                      sum_b / denom);
    skin_wide_u8(x, y, c) = lets.finish(byte_from_unit(val));
  }
  push_stage_3d(skin_wide_u8, cw, ch, 3);

  // Global FrameDominantColor-style healthy skin target:
  // x == 0 -> face skin, x == 1 -> body skin, c == 0..2 -> RGB, c == 3 -> conf.
  constexpr int kDomGrid = 12;
  Func skin_dom_row_f32{"u6_pb_skin_dom_row"};
  {
    pixcake_detail::ExprLets lets;
    Expr is_face = lets.bind(x == 0, "sd_face");
    Expr gy = lets.bind(clamp(y, 0, kDomGrid - 1), "sd_gy");
    Expr sy = lets.bind(
        bounded_coord(
            cast<int32_t>(floor((cast<float>(gy) + 0.5f) / float(kDomGrid) *
                                cast<float>(ch))),
            ch),
        "sd_sy");
    Expr sum_r = Expr(0.0f), sum_g = Expr(0.0f), sum_b = Expr(0.0f),
         sum_w = Expr(0.0f);
    for (int gx = 0; gx < kDomGrid; ++gx) {
      Expr sx = lets.bind(
          bounded_coord(
              cast<int32_t>(
                  floor((gx + 0.5f) / float(kDomGrid) * cast<float>(cw))),
              cw),
          "sd_sx");
      Expr m = lets.bind(
          cast<float>(in.masks_u8(sx, sy, select(is_face, 0, 1))) *
              (1.0f / 255.0f),
          "sd_m");
      Expr r_s = lets.bind(
          cast<float>(skin_ref_u8(sx, sy, 0)) * (1.0f / 255.0f), "sd_rs");
      Expr g_s = lets.bind(
          cast<float>(skin_ref_u8(sx, sy, 1)) * (1.0f / 255.0f), "sd_gs");
      Expr b_s = lets.bind(
          cast<float>(skin_ref_u8(sx, sy, 2)) * (1.0f / 255.0f), "sd_bs");
      Expr luma_s = lets.bind(
          0.299f * r_s + 0.587f * g_s + 0.114f * b_s, "sd_ly");
      Expr lum_w = lets.bind(
          clamp(1.0f - abs(luma_s - 0.54f) * 2.1f, 0.08f, 1.0f), "sd_lw");
      Expr rp_x = lets.bind(max(r_s - g_s - 0.14f, 0.0f) * 8.0f, "sd_rx");
      Expr red_pen = lets.bind(1.0f / (1.0f + rp_x * rp_x), "sd_rp");
      Expr w = lets.bind(m * lum_w * red_pen, "sd_w");
      sum_r = lets.bind(sum_r + r_s * w, "sd_sr");
      sum_g = lets.bind(sum_g + g_s * w, "sd_sg");
      sum_b = lets.bind(sum_b + b_s * w, "sd_sb");
      sum_w = lets.bind(sum_w + w, "sd_sw");
    }
    skin_dom_row_f32(x, y, c) = lets.finish(
        select(c == 0, sum_r, c == 1, sum_g, c == 2, sum_b, sum_w));
  }
  skin_dom_row_f32.bound(x, 0, 2).bound(y, 0, kDomGrid);
  push_stage_3d(skin_dom_row_f32, Expr(2), Expr(kDomGrid), 4);

  Func skin_dom_f32{"u6_pb_skin_dom"};
  {
    pixcake_detail::ExprLets lets;
    Expr xi = lets.bind(clamp(x, 0, 1), "sd_xi");
    Expr sum_r = Expr(0.0f), sum_g = Expr(0.0f), sum_b = Expr(0.0f),
         sum_w = Expr(0.0f);
    for (int gy = 0; gy < kDomGrid; ++gy) {
      sum_r = lets.bind(sum_r + skin_dom_row_f32(xi, gy, 0), "sd_rr");
      sum_g = lets.bind(sum_g + skin_dom_row_f32(xi, gy, 1), "sd_rg");
      sum_b = lets.bind(sum_b + skin_dom_row_f32(xi, gy, 2), "sd_rb");
      sum_w = lets.bind(sum_w + skin_dom_row_f32(xi, gy, 3), "sd_rw");
    }
    Expr denom = lets.bind(max(sum_w, 1e-4f), "sd_den");
    Expr conf = lets.bind(clamp(sum_w * 0.5f, 0.0f, 1.0f), "sd_cf");
    skin_dom_f32(x, y, c) = lets.finish(
        select(c == 0, sum_r / denom, c == 1, sum_g / denom,
               c == 2, sum_b / denom, conf));
  }
  skin_dom_f32.bound(x, 0, 2).bound(y, 0, 1);
  push_stage_3d(skin_dom_f32, Expr(2), Expr(1), 4);

  // Normalized strength expressions.
  Expr blemish_deg = clamp(in.blemish / 100.0f, 0.0f, 1.0f);
  Expr dark_circle_deg = clamp(in.dark_circle / 100.0f, 0.0f, 1.0f);
  Expr smooth_deg = clamp(in.skin_smooth / 100.0f, 0.0f, 1.0f);
  Expr keep_tex_deg = clamp(in.keep_texture / 100.0f, 0.0f, 1.0f);
  Expr stereo_deg = clamp(in.stereoscopic / 100.0f, 0.0f, 1.0f);
  Expr glow_deg = clamp(in.skin_glow / 100.0f, 0.0f, 1.0f);
  Expr deoil_deg = clamp(in.deoil / 100.0f, 0.0f, 1.0f);
  Expr tex_soft_deg = clamp(-in.skin_texture_amount / 100.0f, 0.0f, 1.0f);
  Expr tex_sharp_deg = clamp(in.skin_texture_amount / 100.0f, 0.0f, 1.0f);
  Expr face_unif_deg = clamp(in.face_uniform / 100.0f, 0.0f, 1.0f);
  Expr body_unif_deg = clamp(in.body_uniform / 100.0f, 0.0f, 1.0f);
  Expr bright_deg = Expr(0.0f);
  Expr clarity_deg = clamp(in.skin_clarity / 100.0f, -1.0f, 1.0f);
  Expr face_hl_deg = clamp(in.face_hl_smooth / 100.0f, 0.0f, 1.0f);
  Expr face_hl_high_deg = clamp(in.face_hl_high / 100.0f, 0.0f, 1.0f);
  Expr face_hl_low_deg = clamp(in.face_hl_low / 100.0f, 0.0f, 1.0f);
  Expr body_hl_deg = clamp(in.body_hl_smooth / 100.0f, 0.0f, 1.0f);
  Expr body_hl_high_deg = clamp(in.body_hl_high / 100.0f, 0.0f, 1.0f);
  Expr body_hl_low_deg = clamp(in.body_hl_low / 100.0f, 0.0f, 1.0f);
  Expr surface_blur_needed = tex_soft_deg > 0.0f;

  // 2. PixCake 7x7 Hessian blob & Spotless acne repair (skin_smooth.h + skin_postprocess.h).
  Func hessian_u8{"u6_pb_hessian"};
  {
    skin_smooth::HessianSamples taps;
    for (int r = -3; r <= 3; ++r) {
      for (int col = -3; col <= 3; ++col) {
        taps[(r + 3) * 7 + (col + 3)] = sample_u8_rgba(
            in.source_rgb8, cast<float>(x) + cast<float>(col) * res_scale,
            cast<float>(y) + cast<float>(r) * res_scale);
      }
    }
    skin_smooth::RGBA h_rgba = skin_smooth::hessian_blur(
        taps, pixcake_detail::make_hessian_params(Expr(1.0f), Expr(1.0f)));
    hessian_u8(x, y, c) = byte_from_unit(select(c == 0, h_rgba[0], h_rgba[1]));
  }
  push_stage_3d(hessian_u8, cw, ch, 2);

  Func blemish_u8{"u6_pb_blemish"};
  {
    pixcake_detail::ExprLets lets;
    Expr bx = lets.bind(bounded_coord(x, cw), "bl_bx");
    Expr by = lets.bind(bounded_coord(y, ch), "bl_by");
    Expr unpatched_m_u8 = lets.bind(in.masks_u8(bx, by, 3), "bl_mu8");
    Expr active = lets.bind(blemish_deg > 0.0f && unpatched_m_u8 > 0, "bl_act");
    Expr unpatched_m =
        lets.bind(cast<float>(unpatched_m_u8) * (1.0f / 255.0f), "bl_m");
    skin_smooth::RGBA src_rgba = {
        lets.bind(cast<float>(in.source_rgb8(bx, by, 0)) * (1.0f / 255.0f),
                  "bl_sr0"),
        lets.bind(cast<float>(in.source_rgb8(bx, by, 1)) * (1.0f / 255.0f),
                  "bl_sr1"),
        lets.bind(cast<float>(in.source_rgb8(bx, by, 2)) * (1.0f / 255.0f),
                  "bl_sr2"),
        Expr(1.0f)};
    skin_smooth::RGBA fine_rgba = {
        lets.bind(cast<float>(fine_low.blurred(bx, by, 0)) * (1.0f / 255.0f),
                  "bl_fn0"),
        lets.bind(cast<float>(fine_low.blurred(bx, by, 1)) * (1.0f / 255.0f),
                  "bl_fn1"),
        lets.bind(cast<float>(fine_low.blurred(bx, by, 2)) * (1.0f / 255.0f),
                  "bl_fn2"),
        Expr(1.0f)};
    skin_smooth::RGBA hess_sample = {
        lets.bind(cast<float>(hessian_u8(bx, by, 0)) * (1.0f / 255.0f),
                  "bl_hs0"),
        lets.bind(cast<float>(hessian_u8(bx, by, 1)) * (1.0f / 255.0f),
                  "bl_hs1"),
        Expr(0.0f), Expr(1.0f)};
    skin_smooth::RGBA unpatched_rgba = {unpatched_m, unpatched_m, unpatched_m,
                                        Expr(1.0f)};
    skin_smooth::RGBA raw_hess = skin_smooth::retouch_hessian_process(
        src_rgba, unpatched_rgba, hess_sample, fine_rgba, unpatched_rgba,
        Expr(0.65f), Expr(1.35f), blemish_deg);
    skin_smooth::RGBA after_hess{
        lets.bind(cast<float>(byte_from_unit(raw_hess[0])) * (1.0f / 255.0f),
                  "bl_ah0"),
        lets.bind(cast<float>(byte_from_unit(raw_hess[1])) * (1.0f / 255.0f),
                  "bl_ah1"),
        lets.bind(cast<float>(byte_from_unit(raw_hess[2])) * (1.0f / 255.0f),
                  "bl_ah2"),
        Expr(1.0f)};
    skin_smooth::RGBA coarse_rgba = {
        lets.bind(cast<float>(coarse_low.blurred(bx, by, 0)) * (1.0f / 255.0f),
                  "bl_cr0"),
        lets.bind(cast<float>(coarse_low.blurred(bx, by, 1)) * (1.0f / 255.0f),
                  "bl_cr1"),
        lets.bind(cast<float>(coarse_low.blurred(bx, by, 2)) * (1.0f / 255.0f),
                  "bl_cr2"),
        Expr(1.0f)};
    skin_postprocess::Spotless spotless_params{
        Expr(3.2f), Expr(0.045f), blemish_deg, Expr(0.0f), Expr(0.28f), Expr(0.35f)};
    skin_smooth::RGBA cleaned =
        skin_postprocess::spotless_process_with_skin_mask(
            after_hess, coarse_rgba, unpatched_rgba, unpatched_rgba,
            spotless_params);
    Expr v = select(c == 0, cleaned[0], c == 1, cleaned[1], cleaned[2]);
    blemish_u8(x, y, c) = lets.finish(
        select(active, byte_from_unit(v),
               in.source_rgb8(bx, by, clamp(c, 0, 2))));
  }
  push_stage_3d(blemish_u8, cw, ch, 3);

  // 3. Dark Circle & Tear-Trough Lift: FacialSmoothBoxBlur + FacialSmoothProcessV2.
  Func pouch_box_u8{"u6_pb_pouch_box"};
  {
    Expr bx = bounded_coord(x, cw), by = bounded_coord(y, ch);
    Expr pouch_step = clamp(cast<int32_t>(round(2.0f * res_scale)), 2, 8);
    skin_smooth::BoxSamples box_taps;
    for (int j = -1; j <= 1; ++j) {
      for (int i = -1; i <= 1; ++i) {
        box_taps[(j + 1) * 3 + (i + 1)] = sample_u8_rgba(
            coarse_low.blurred, cast<float>(x + i * pouch_step),
            cast<float>(y + j * pouch_step));
      }
    }
    skin_smooth::RGBA pouch_ref = skin_smooth::facial_smooth_box_blur(
        box_taps, load_rgb_f32(coarse_low.blurred, bx, by));
    Expr v = select(c == 0, pouch_ref[0], c == 1, pouch_ref[1], pouch_ref[2]);
    pouch_box_u8(x, y, c) = byte_from_unit(v);
  }
  push_stage_3d(pouch_box_u8, cw, ch, 3);

  Func pouch_u8{"u6_pb_pouch"};
  {
    Expr bx = bounded_coord(x, cw), by = bounded_coord(y, ch);
    Expr face_m = cast<float>(in.masks_u8(bx, by, 0)) * (1.0f / 255.0f);
    Expr pouch_m_u8 = in.masks_u8(bx, by, 2);
    Expr pouch_m = cast<float>(pouch_m_u8) * (1.0f / 255.0f);
    skin_smooth::FacialSamples facial_s{
        load_rgb_f32(blemish_u8, bx, by),
        {pouch_m, Expr(0.0f), Expr(0.0f), Expr(1.0f)},
        {face_m, face_m, face_m, Expr(1.0f)},
        load_rgb_f32(fine_low.blurred, bx, by),
        load_rgb_f32(pouch_box_u8, bx, by)};
    skin_smooth::ProcessV2Params v2_params{
        Expr(0.0f),  dark_circle_deg * 0.92f, Expr(0.24f), Expr(0.0f),
        Expr(0.88f), Expr(0.03f),             Expr(0.95f), Expr(0.65f),
        Expr(0.22f), Expr(-0.04f)};
    skin_smooth::RGBA after_pouch =
        skin_smooth::facial_smooth_process_v2(facial_s, v2_params);
    Expr v = select(c == 0, after_pouch[0], c == 1, after_pouch[1], after_pouch[2]);
    pouch_u8(x, y, c) = select(
        dark_circle_deg > 0.0f && pouch_m_u8 > 0, byte_from_unit(v),
        blemish_u8(bx, by, clamp(c, 0, 2)));
  }
  push_stage_3d(pouch_u8, cw, ch, 3);

  // 4. Neutral-Gray Flatness + KeepTexture: HLFreq consumers + HLfreqRetouchResult::apply.
  Func hlfreq_u8{"u6_pb_hlfreq"};
  {
    pixcake_detail::ExprLets lets;
    Expr bx = lets.bind(bounded_coord(x, cw), "hf_bx");
    Expr by = lets.bind(bounded_coord(y, ch), "hf_by");
    Expr all_skin_u8 = lets.bind(in.masks_u8(bx, by, 0), "hf_msku8");
    Expr all_skin = lets.bind(
        cast<float>(all_skin_u8) * (1.0f / 255.0f), "hf_msk");
    auto cur_rgba = lets.bind_array(load_rgb_f32(pouch_u8, bx, by), "hf_cur");
    auto fine_rgba =
        lets.bind_array(load_rgb_f32(fine_low.blurred, bx, by), "hf_fin");
    auto coarse_rgba =
        lets.bind_array(load_rgb_f32(coarse_low.blurred, bx, by), "hf_crs");
    auto ref_rgba =
        lets.bind_array(load_rgb_f32(skin_ref_u8, bx, by), "hf_ref");

    Expr var_sum = Expr(0.0f);
    for (int k = 0; k < 3; ++k) {
      Expr d_hf = lets.bind((cur_rgba[k] - fine_rgba[k]) * 7.07f, "hf_dhf");
      var_sum = lets.bind(var_sum + min(d_hf * d_hf, 1.0f), "hf_vs");
    }
    Expr mean_var = lets.bind(var_sum * (1.0f / 3.0f), "hf_mv");
    Expr wf = lets.bind(
        clamp(lerp(1.0f, 1.0f - mean_var / (mean_var + 0.1f), 0.9f), 0.0f, 1.0f),
        "hf_wf");

    // Blend the wide coarse triangular lowpass envelope with skin-masked regional
    // and macro skin references so low-frequency unevenness flattens cleanly.
    auto wide_env_rgba =
        lets.bind_array(load_rgb_f32(skin_wide_u8, bx, by), "hf_wenv");
    hlfreq_consumers::RGBA wide_rgba = coarse_rgba;
    for (int k = 0; k < 3; ++k) {
      Expr env_k = lerp(ref_rgba[k], wide_env_rgba[k], 0.40f);
      wide_rgba[k] = lets.bind(lerp(coarse_rgba[k], env_k, 0.55f * wf),
                               "hf_wd");
    }

    Expr ret_deg = lets.bind(smooth_deg * 0.55f, "hf_rd");
    Expr pr = lets.bind(
        clamp((min(cur_rgba[0], wide_rgba[0] - 0.1f) - 0.2f) * 4.0f, 0.0f, 1.0f),
        "hf_pr");
    Expr t_ret = lets.bind(wf * pr * ret_deg, "hf_tr");
    Expr ret_hf = lets.bind(t_ret * (2.0f * keep_tex_deg - 0.5f), "hf_rhf");
    Expr cons_raw;
    if (in.device_supports_fp64) {
      auto hl_src = [&](Expr, Expr) -> hlfreq_consumers::RGBA { return cur_rgba; };
      auto hl_med = [&](Expr, Expr) -> hlfreq_consumers::RGBA { return fine_rgba; };
      auto hl_gau = [&](Expr, Expr) -> hlfreq_consumers::RGBA { return wide_rgba; };
      auto hl_skn = [&](Expr, Expr) -> hlfreq_consumers::RGBA {
        return {all_skin, all_skin, all_skin, Expr(1.0f)};
      };
      auto hl_lut = [&](Expr u, Expr) -> hlfreq_consumers::RGBA {
        return {u, u, u, Expr(1.0f)};
      };
      hlfreq_consumers::Scalars hl_scalars{
          Expr(0.0f), ret_deg, Expr(0.25f), Expr(0.5f), Expr(0.5f),
          ret_hf, Expr(-0.35f), Expr(0.35f)};
      hlfreq_consumers::Result hl_consumer = hlfreq_consumers::simple(
          hl_src, hl_med, hl_gau, hl_skn, hl_lut, {Expr(0.5f), Expr(0.5f)},
          hl_scalars);
      cons_raw = select(c == 0, hl_consumer.rgba[0], c == 1, hl_consumer.rgba[1],
                        hl_consumer.rgba[2]);
    } else {
      // OpenCL portable target omits CLDoubles; evaluate the identical
      // spotless_degree == 0 frequency-separation formula in strict F32.
      std::array<Expr, 3> f32_cons;
      for (int k = 0; k < 3; ++k) {
        Expr rh_k = cur_rgba[k] - fine_rgba[k];
        Expr retouched_k =
            lerp(cur_rgba[k], wide_rgba[k], t_ret) + rh_k * ret_hf;
        Expr ref_k = select(ret_deg > 0.0f, retouched_k, cur_rgba[k]);
        Expr diff_k = clamp(ref_k - cur_rgba[k], -0.35f, 0.35f);
        f32_cons[k] = select(all_skin > 0.001f,
                             lerp(cur_rgba[k], cur_rgba[k] + diff_k, all_skin),
                             cur_rgba[k]);
      }
      cons_raw = select(c == 0, f32_cons[0], c == 1, f32_cons[1], f32_cons[2]);
    }

    Expr cc = lets.bind(clamp(c, 0, 2), "hf_cc");
    Expr orig_b = lets.bind(pouch_u8(bx, by, cc), "hf_ob");
    Expr cur_ch = lets.bind(cast<float>(orig_b) * (1.0f / 255.0f), "hf_ch");
    Expr fine_ch = lets.bind(
        cast<float>(fine_low.blurred(bx, by, cc)) * (1.0f / 255.0f), "hf_fch");
    Expr wide_ch = select(c == 0, wide_rgba[0], c == 1, wide_rgba[1], wide_rgba[2]);
    Expr low_b = byte_from_unit(lerp(fine_ch, wide_ch, wf));
    Expr high_b = cast<uint8_t>(clamp(
        cast<int32_t>(round(0.5f * (cur_ch - fine_ch) * 255.0f + 128.0f)), 0, 255));
    Expr applied_u8 = hlfreq::apply(orig_b, low_b, high_b, all_skin_u8,
                                    smooth_deg, keep_tex_deg, Expr(0.65f));
    Expr applied_f = cast<float>(applied_u8) * (1.0f / 255.0f);
    Expr cons_f = clamp(finite_or_zero(cons_raw), 0.0f, 1.0f);
    hlfreq_u8(x, y, c) = lets.finish(select(
        smooth_deg > 0.0f && all_skin_u8 > 0,
        byte_from_unit(lerp(applied_f, cons_f, 0.30f)), orig_b));
  }
  push_stage_3d(hlfreq_u8, cw, ch, 3);

  // 5. Neutral-Gray Stereoscopic: luminance-preserving Dodge & Burn + 3D relief
  //    via AISoftLightPostProcess with full high-frequency pore retention.
  Func pre_smooth_u8{"u6_pb_pre_smooth"};
  {
    pixcake_detail::ExprLets lets;
    Expr bx = lets.bind(bounded_coord(x, cw), "ps_bx");
    Expr by = lets.bind(bounded_coord(y, ch), "ps_by");
    Expr all_skin_u8 = lets.bind(in.masks_u8(bx, by, 0), "ps_msku8");
    Expr all_skin = lets.bind(
        cast<float>(all_skin_u8) * (1.0f / 255.0f), "ps_msk");
    auto after_hlfreq = lets.bind_array(load_rgb_f32(hlfreq_u8, bx, by), "ps_hl");
    auto fine_rgba =
        lets.bind_array(load_rgb_f32(fine_low.blurred, bx, by), "ps_fn");
    auto coarse_rgba =
        lets.bind_array(load_rgb_f32(coarse_low.blurred, bx, by), "ps_cr");
    auto ref_rgba =
        lets.bind_array(load_rgb_f32(skin_ref_u8, bx, by), "ps_rf");
    auto wide_rgba =
        lets.bind_array(load_rgb_f32(skin_wide_u8, bx, by), "ps_wd");

    Expr fine_y = lets.bind(
        0.299f * fine_rgba[0] + 0.587f * fine_rgba[1] + 0.114f * fine_rgba[2],
        "ps_fy");
    Expr coarse_y = lets.bind(
        0.299f * coarse_rgba[0] + 0.587f * coarse_rgba[1] + 0.114f * coarse_rgba[2],
        "ps_cy");
    Expr ref_y = lets.bind(
        0.299f * ref_rgba[0] + 0.587f * ref_rgba[1] + 0.114f * ref_rgba[2],
        "ps_ry");
    Expr wide_y = lets.bind(
        0.299f * wide_rgba[0] + 0.587f * wide_rgba[1] + 0.114f * wide_rgba[2],
        "ps_wy");

    // 50% Neutral-Gray Dodge & Burn operates strictly in luminance:
    //  - Lift localized shadow hollows/creases (ref_y > fine_y) without global darkening.
    //  - Enhance zero-mean 3D macro facial relief (ref_y - wide_y) with symmetric
    //    highlight/shadow roll-off so highlights stay clean and shadows never muddy.
    Expr hollow_lift = lets.bind(clamp((ref_y - fine_y) * 0.55f, 0.0f, 0.11f), "ps_hlf");
    Expr mid_even = lets.bind(clamp((wide_y - coarse_y) * 0.22f, -0.05f, 0.08f), "ps_mev");
    Expr relief_3d = lets.bind(clamp((ref_y - wide_y) * 0.75f, -0.11f, 0.12f), "ps_r3d");
    Expr tone_guard = lets.bind(clamp(4.0f * fine_y * (1.0f - fine_y), 0.22f, 1.0f), "ps_tg");
    Expr micro_lum = lets.bind(0.018f * tone_guard, "ps_ml");
    Expr y_delta = lets.bind(
        (hollow_lift + mid_even + relief_3d * stereo_deg + micro_lum) * tone_guard,
        "ps_yd");
    Expr target_y = lets.bind(clamp(fine_y + y_delta, 0.0f, 1.0f), "ps_ty");
    Expr y_ratio = lets.bind(target_y / max(fine_y, 1e-3f), "ps_yr");

    skin_smooth::RGBA soft_low = fine_rgba;
    skin_smooth::RGBA soft_full = after_hlfreq;
    for (int k = 0; k < 3; ++k) {
      Expr chroma_scaled = fine_rgba[k] * lerp(1.0f, y_ratio, 0.86f) + y_delta * 0.14f;
      soft_low[k] = lets.bind(clamp(chroma_scaled, 0.0f, 1.0f), "ps_sl");
      soft_full[k] = lets.bind(
          clamp(soft_low[k] + (after_hlfreq[k] - fine_rgba[k]), 0.0f, 1.0f),
          "ps_sf");
    }
    skin_postprocess::SoftLight soft_params{stereo_deg * 0.78f, Expr(1.0f)};
    skin_smooth::RGBA after_stereo = skin_postprocess::ai_soft_light(
        after_hlfreq, soft_full, fine_rgba, soft_low, soft_params);
    Expr cc = clamp(c, 0, 2);
    Expr base_ch = cast<float>(hlfreq_u8(bx, by, cc)) * (1.0f / 255.0f);
    Expr st_ch = select(c == 0, after_stereo[0], c == 1, after_stereo[1], after_stereo[2]);
    pre_smooth_u8(x, y, c) = lets.finish(select(
        stereo_deg > 0.0f && all_skin_u8 > 0,
        byte_from_unit(lerp(base_ch, st_ch, all_skin)), hlfreq_u8(bx, by, cc)));
  }
  push_stage_3d(pre_smooth_u8, cw, ch, 3);

  // 6. Dewy Water-Glow Skin Radiance (skinGlow):
  //    Pore-preserving dual-scale specular highlight glow (broad hydrated cheek/
  //    forehead plane + focused specular nose-bridge/cheekbone sheen) with pearl-
  //    balanced highlight roll-off and mask-normalized luminance sampling so pores,
  //    eyelashes, bangs, and eyewear stay razor-sharp with zero blur or halo.
  Func glow_luma_h_u8{"u6_pb_glow_lh"};
  {
    pixcake_detail::ExprLets lets;
    Expr bx = lets.bind(bounded_coord(x, cw), "glh_bx");
    Expr by = lets.bind(bounded_coord(y, ch), "glh_by");
    Expr skin_m_u8 = lets.bind(
        max(in.masks_u8(bx, by, 0), in.masks_u8(bx, by, 1)), "glh_mu8");
    Expr skin_m = lets.bind(cast<float>(skin_m_u8) * (1.0f / 255.0f), "glh_m");
    Expr step = lets.bind(
        clamp(sqrt(cast<float>(cw) * cast<float>(ch)) * (1.85f / 1024.0f),
              1.1f, 3.6f),
        "glh_step");
    auto luma_px = [&](Expr px, Expr py) -> Expr {
      return (0.299f * cast<float>(pre_smooth_u8(px, py, 0)) +
              0.587f * cast<float>(pre_smooth_u8(px, py, 1)) +
              0.114f * cast<float>(pre_smooth_u8(px, py, 2))) *
             (1.0f / 255.0f);
    };
    Expr cy = lets.bind(luma_px(bx, by), "glh_cy");
    constexpr float gw[5] = {1.0f, 0.8825f, 0.6065f, 0.3247f, 0.1353f};
    Expr sum = cy * max(skin_m, 1e-4f);
    Expr norm = max(skin_m, 1e-4f);
    for (int d = 1; d <= 4; ++d) {
      for (int sgn = -1; sgn <= 1; sgn += 2) {
        Expr sx = bounded_coord(
            cast<int32_t>(round(cast<float>(x) +
                                Expr(static_cast<float>(sgn * d)) * step)),
            cw);
        Expr nb_m = cast<float>(max(in.masks_u8(sx, by, 0),
                                    in.masks_u8(sx, by, 1))) *
                    (1.0f / 255.0f);
        Expr wt = Expr(gw[d]) * nb_m;
        sum = sum + wt * luma_px(sx, by);
        norm = norm + wt;
      }
    }
    Expr out_y = sum / max(norm, 1e-4f);
    glow_luma_h_u8(x, y, c) = lets.finish(select(
        glow_deg > 0.0f && skin_m_u8 > 0, byte_from_unit(out_y),
        byte_from_unit(cy)));
  }
  push_stage_3d(glow_luma_h_u8, cw, ch, 1);

  Func water_u8{"u6_pb_water"};
  {
    pixcake_detail::ExprLets lets;
    Expr bx = lets.bind(bounded_coord(x, cw), "wg_bx");
    Expr by = lets.bind(bounded_coord(y, ch), "wg_by");
    Expr face_m_u8 = lets.bind(in.masks_u8(bx, by, 0), "wg_fmu8");
    Expr body_m_u8 = lets.bind(in.masks_u8(bx, by, 1), "wg_bmu8");
    Expr all_skin_u8 = lets.bind(max(face_m_u8, body_m_u8), "wg_mu8");
    Expr all_skin = lets.bind(cast<float>(all_skin_u8) * (1.0f / 255.0f), "wg_m");
    Expr is_face = lets.bind(face_m_u8 >= body_m_u8, "wg_isf");
    Expr dom_idx = select(is_face, 0, 1);

    Expr r0 = lets.bind(
        cast<float>(pre_smooth_u8(bx, by, 0)) * (1.0f / 255.0f), "wg_r0");
    Expr g0 = lets.bind(
        cast<float>(pre_smooth_u8(bx, by, 1)) * (1.0f / 255.0f), "wg_g0");
    Expr b0 = lets.bind(
        cast<float>(pre_smooth_u8(bx, by, 2)) * (1.0f / 255.0f), "wg_b0");
    Expr Y = lets.bind(0.299f * r0 + 0.587f * g0 + 0.114f * b0, "wg_Y");

    // Vertical pass of mask-normalized fine skin luminance (~5.5px effective sigma).
    Expr step = lets.bind(
        clamp(sqrt(cast<float>(cw) * cast<float>(ch)) * (1.85f / 1024.0f),
              1.1f, 3.6f),
        "wg_step");
    constexpr float gw[5] = {1.0f, 0.8825f, 0.6065f, 0.3247f, 0.1353f};
    Expr w0 = max(all_skin, 1e-4f);
    Expr fy_sum = cast<float>(glow_luma_h_u8(bx, by, 0)) * (1.0f / 255.0f) * w0;
    Expr fy_norm = w0;
    for (int d = 1; d <= 4; ++d) {
      for (int sgn = -1; sgn <= 1; sgn += 2) {
        Expr sy = bounded_coord(
            cast<int32_t>(round(cast<float>(y) +
                                Expr(static_cast<float>(sgn * d)) * step)),
            ch);
        Expr nb_m = cast<float>(max(in.masks_u8(bx, sy, 0),
                                    in.masks_u8(bx, sy, 1))) *
                    (1.0f / 255.0f);
        Expr wt = Expr(gw[d]) * nb_m;
        fy_sum = fy_sum +
                 wt * cast<float>(glow_luma_h_u8(bx, sy, 0)) * (1.0f / 255.0f);
        fy_norm = fy_norm + wt;
      }
    }
    Expr Y_fine = lets.bind(fy_sum / max(fy_norm, 1e-4f), "wg_Yf");

    Expr Y_ref = lets.bind(
        (0.299f * cast<float>(skin_ref_u8(bx, by, 0)) +
         0.587f * cast<float>(skin_ref_u8(bx, by, 1)) +
         0.114f * cast<float>(skin_ref_u8(bx, by, 2))) *
            (1.0f / 255.0f),
        "wg_Yr");
    Expr Y_wide = lets.bind(
        (0.299f * cast<float>(skin_wide_u8(bx, by, 0)) +
         0.587f * cast<float>(skin_wide_u8(bx, by, 1)) +
         0.114f * cast<float>(skin_wide_u8(bx, by, 2))) *
            (1.0f / 255.0f),
        "wg_Yw");
    Expr Y_dom = lets.bind(
        0.299f * skin_dom_f32(dom_idx, 0, 0) +
            0.587f * skin_dom_f32(dom_idx, 0, 1) +
            0.114f * skin_dom_f32(dom_idx, 0, 2),
        "wg_Yd");
    Expr dom_conf = lets.bind(skin_dom_f32(dom_idx, 0, 3), "wg_dc");
    Expr Y_env = lets.bind(lerp(Y_wide, Y_dom, 0.30f * dom_conf), "wg_Ye");

    auto smoothstep_f = [](Expr e0, Expr e1, Expr v) -> Expr {
      Expr t = clamp((v - e0) / (e1 - e0), 0.0f, 1.0f);
      return t * t * (3.0f - 2.0f * t);
    };
    Expr hl_broad = lets.bind(
        smoothstep_f(Expr(-0.005f), Expr(0.105f), Y_ref - Y_env) *
            smoothstep_f(Expr(0.22f), Expr(0.62f), Y_ref),
        "wg_hb");
    Expr hl_spec = lets.bind(
        smoothstep_f(Expr(0.025f), Expr(0.135f), Y_fine - Y_env) *
            smoothstep_f(Expr(0.38f), Expr(0.78f), Y_fine),
        "wg_hs");

    Expr sh1 = lets.bind(clamp(1.0f - 0.52f * Y * Y, 0.08f, 1.0f), "wg_sh1");
    Expr sh2 = lets.bind(clamp(1.0f - 0.68f * Y * Y, 0.05f, 1.0f), "wg_sh2");
    Expr luma_lift = lets.bind(
        (0.135f * hl_broad * sh1 + 0.110f * hl_spec * sh2 +
         0.020f * Y * (1.0f - Y)) *
            glow_deg,
        "wg_ll");
    Expr pos_micro = lets.bind(
        max(Y - Y_fine, 0.0f) * (0.45f * hl_spec + 0.18f * hl_broad) *
            glow_deg * sh2,
        "wg_pm");
    Expr total_lift = lets.bind(luma_lift + pos_micro, "wg_tl");
    Expr ratio = lets.bind(clamp((Y + total_lift) / max(Y, 1e-3f), 1.0f, 1.45f),
                           "wg_rat");
    Expr pearl_w = lets.bind(clamp(0.28f + 0.32f * hl_spec, 0.0f, 0.65f),
                             "wg_pw");

    Expr cc = clamp(c, 0, 2);
    Expr base_ch = select(cc == 0, r0, cc == 1, g0, b0);
    Expr chroma_lit = clamp(base_ch * ratio, 0.0f, 1.0f);
    Expr pearl_lit = clamp(base_ch + total_lift, 0.0f, 1.0f);
    Expr lit = lerp(chroma_lit, pearl_lit, pearl_w);
    Expr out_ch = lerp(base_ch, lit, all_skin);
    water_u8(x, y, c) = lets.finish(select(
        glow_deg > 0.0f && all_skin_u8 > 0, byte_from_unit(out_ch),
        pre_smooth_u8(bx, by, cc)));
  }
  push_stage_3d(water_u8, cw, ch, 3);

  // 7. De-Oil (FaceHighlight + face_highlight_input_lut) & PixCake-style
  //    Global-Dominant + Wide-Envelope Skin Color Unification.
  Func deoil_unif_u8{"u6_pb_deoil_unif"};
  {
    pixcake_detail::ExprLets lets;
    Expr bx = lets.bind(bounded_coord(x, cw), "du_bx");
    Expr by = lets.bind(bounded_coord(y, ch), "du_by");
    Expr face_m_u8 = lets.bind(in.masks_u8(bx, by, 0), "du_fmu8");
    Expr body_m_u8 = lets.bind(in.masks_u8(bx, by, 1), "du_bmu8");
    Expr face_m = lets.bind(cast<float>(face_m_u8) * (1.0f / 255.0f), "du_fm");
    Expr body_m = lets.bind(cast<float>(body_m_u8) * (1.0f / 255.0f), "du_bm");

    face_highlight::RGBA cur =
        lets.bind_array(load_rgb_f32(water_u8, bx, by), "du_cur");
    face_highlight::RGBA coarse_c =
        lets.bind_array(load_rgb_f32(coarse_low.blurred, bx, by), "du_crs");
    face_highlight::RGBA fine_c =
        lets.bind_array(load_rgb_f32(fine_low.blurred, bx, by), "du_fin");
    face_highlight::RGBA ref_c =
        lets.bind_array(load_rgb_f32(skin_ref_u8, bx, by), "du_ref");
    face_highlight::RGBA wide_c =
        lets.bind_array(load_rgb_f32(skin_wide_u8, bx, by), "du_wid");

    auto to_linear = [](Expr v) {
      Expr cv = clamp(finite_or_zero(v), 0.0f, 1.0f);
      return select(cv <= 0.04045f, cv / 12.92f,
                    pow((cv + 0.055f) / 1.055f, 2.4f));
    };
    std::array<Expr, 3> cur_lin{
        lets.bind(to_linear(cur[0]), "du_lr"),
        lets.bind(to_linear(cur[1]), "du_lg"),
        lets.bind(to_linear(cur[2]), "du_lb")};
    std::array<Expr, 3> base_lin{
        lets.bind(to_linear(lerp(coarse_c[0], wide_c[0], 0.72f)), "du_br"),
        lets.bind(to_linear(lerp(coarse_c[1], wide_c[1], 0.72f)), "du_bg"),
        lets.bind(to_linear(lerp(coarse_c[2], wide_c[2], 0.72f)), "du_bb")};
    Expr cur_luma_lin = lets.bind(
        0.2126f * cur_lin[0] + 0.7152f * cur_lin[1] + 0.0722f * cur_lin[2],
        "du_cy");
    Expr base_luma_lin = lets.bind(
        0.2126f * base_lin[0] + 0.7152f * base_lin[1] + 0.0722f * base_lin[2],
        "du_dy");
    // V3 (6bca1f2) linear-light oil subtraction:
    // removes additive white Fresnel specular reflection in linear RGB.
    Expr oil_delta_lin = lets.bind(
        (max(cur_luma_lin - base_luma_lin, 0.0f) * 0.8f +
         smooth_unit((cur_luma_lin - 0.55f) / 0.35f) * 0.10f) *
            deoil_deg,
        "du_od");
    face_highlight::RGB matte_target;
    for (int k = 0; k < 3; ++k) {
      matte_target[k] = lets.bind(
          clamp(linear_to_srgb(max(cur_lin[k] - oil_delta_lin, 0.0f)), 0.0f,
                1.0f),
          "du_mt");
    }
    face_highlight::RGBA raw_deoiled = face_highlight::apply_sampled(
        cur, matte_target, face_m, Expr(1.0f), Expr(1.0f));
    face_highlight::RGBA deoiled = cur;
    Expr deoil_on = lets.bind(deoil_deg > 0.0f && face_m_u8 > 0, "du_don");
    for (int k = 0; k < 3; ++k) {
      deoiled[k] = lets.bind(select(deoil_on, raw_deoiled[k], cur[k]), "du_do");
    }

    // Perceptual Skin Color Unification:
    // - Face skin: preserve micro-pores while evening regional face blotches.
    // - Body skin (#29): Per-Person Robust-Median CIELAB Face->Body transfer with
    //   highlight/shadow bell guard, mild intra-body chroma blotch leveling, and
    //   100% high-frequency pore retention.
    Expr fdom_r = lets.bind(skin_dom_f32(0, 0, 0), "du_fdr");
    Expr fdom_g = lets.bind(skin_dom_f32(0, 0, 1), "du_fdg");
    Expr fdom_b = lets.bind(skin_dom_f32(0, 0, 2), "du_fdb");
    Expr fdom_conf = lets.bind(skin_dom_f32(0, 0, 3), "du_fdc");
    Expr bdom_r = lets.bind(skin_dom_f32(1, 0, 0), "du_bdr");
    Expr bdom_g = lets.bind(skin_dom_f32(1, 0, 1), "du_bdg");
    Expr bdom_b = lets.bind(skin_dom_f32(1, 0, 2), "du_bdb");
    Expr bdom_conf = lets.bind(skin_dom_f32(1, 0, 3), "du_bdc");
    std::array<Expr, 3> face_dom{fdom_r, fdom_g, fdom_b};
    std::array<Expr, 3> body_dom_raw{bdom_r, bdom_g, bdom_b};
    Expr fdom_y = lets.bind(
        0.299f * face_dom[0] + 0.587f * face_dom[1] + 0.114f * face_dom[2],
        "du_fdy");
    Expr wide_y = lets.bind(
        0.299f * wide_c[0] + 0.587f * wide_c[1] + 0.114f * wide_c[2],
        "du_wy");
    Expr ref_y = lets.bind(
        0.299f * ref_c[0] + 0.587f * ref_c[1] + 0.114f * ref_c[2], "du_ry");
    Expr base_y = lets.bind(
        0.299f * fine_c[0] + 0.587f * fine_c[1] + 0.114f * fine_c[2],
        "du_byy");

    Expr face_w = lets.bind(face_m * face_unif_deg, "du_fw");
    Expr body_w = lets.bind(body_m * body_unif_deg, "du_bw");

    auto srgb_to_lab = [&](const std::array<Expr, 3> &srgb) -> std::array<Expr, 3> {
      Expr lr = lets.bind(to_linear(srgb[0]), "lb_lr");
      Expr lg = lets.bind(to_linear(srgb[1]), "lb_lg");
      Expr lb = lets.bind(to_linear(srgb[2]), "lb_lb");
      Expr xn = lets.bind((0.412453f * lr + 0.357580f * lg + 0.180423f * lb) * (1.0f / 0.950456f), "lb_xn");
      Expr yn = lets.bind( 0.212671f * lr + 0.715160f * lg + 0.072169f * lb, "lb_yn");
      Expr zn = lets.bind((0.019334f * lr + 0.119193f * lg + 0.950227f * lb) * (1.0f / 1.088754f), "lb_zn");
      auto f_lab = [&](Expr t) {
        Expr tp = max(t, 0.0f);
        return select(tp > 0.008856f, pow(max(tp, 1e-6f), 1.0f / 3.0f),
                      7.787f * tp + (16.0f / 116.0f));
      };
      Expr fx = lets.bind(f_lab(xn), "lb_fx");
      Expr fy = lets.bind(f_lab(yn), "lb_fy");
      Expr fz = lets.bind(f_lab(zn), "lb_fz");
      return {lets.bind(116.0f * fy - 16.0f, "lb_L"),
              lets.bind(500.0f * (fx - fy), "lb_a"),
              lets.bind(200.0f * (fy - fz), "lb_b")};
    };
    auto lab_to_srgb = [&](Expr L, Expr a, Expr b) -> std::array<Expr, 3> {
      Expr fy = lets.bind((L + 16.0f) * (1.0f / 116.0f), "il_fy");
      Expr fx = lets.bind(fy + a * (1.0f / 500.0f), "il_fx");
      Expr fz = lets.bind(fy - b * (1.0f / 200.0f), "il_fz");
      auto finv = [](Expr u) {
        return select(u > 0.206893f, u * u * u, (u - 16.0f / 116.0f) * (1.0f / 7.787f));
      };
      Expr X = lets.bind(finv(fx) * 0.950456f, "il_X");
      Expr Y = lets.bind(finv(fy), "il_Y");
      Expr Z = lets.bind(finv(fz) * 1.088754f, "il_Z");
      Expr lr = clamp( 3.240479f * X - 1.537150f * Y - 0.498535f * Z, 0.0f, 1.0f);
      Expr lg = clamp(-0.969256f * X + 1.875992f * Y + 0.041556f * Z, 0.0f, 1.0f);
      Expr lb = clamp( 0.055648f * X - 0.204043f * Y + 1.057311f * Z, 0.0f, 1.0f);
      return {lets.bind(linear_to_srgb(lr), "il_sr"),
              lets.bind(linear_to_srgb(lg), "il_sg"),
              lets.bind(linear_to_srgb(lb), "il_sb")};
    };

    // Resolve per-person CIELAB transfer deltas (from host robust medians if provided,
    // else fallback to in-graph CIELAB face/body dominant deltas).
    Expr pair_conf = lets.bind(fdom_conf * bdom_conf, "du_pc");
    auto fdom_lab = srgb_to_lab(face_dom);
    auto bdom_lab = srgb_to_lab(body_dom_raw);
    Expr fb_dL = lets.bind(clamp((fdom_lab[0] - bdom_lab[0]) * 0.72f, -14.12f, 14.12f) * pair_conf, "du_fdl");
    Expr fb_da = lets.bind(clamp((fdom_lab[1] - bdom_lab[1]) * 0.85f, -18.0f, 18.0f) * pair_conf, "du_fda");
    Expr fb_db = lets.bind(clamp((fdom_lab[2] - bdom_lab[2]) * 0.85f, -22.0f, 22.0f) * pair_conf, "du_fdb");

    Expr host_g_conf = in.body_unify_deltas[4][3].defined() ? in.body_unify_deltas[4][3] : Expr(0.0f);
    Expr host_g_dL = in.body_unify_deltas[4][0].defined() ? in.body_unify_deltas[4][0] : Expr(0.0f);
    Expr host_g_da = in.body_unify_deltas[4][1].defined() ? in.body_unify_deltas[4][1] : Expr(0.0f);
    Expr host_g_db = in.body_unify_deltas[4][2].defined() ? in.body_unify_deltas[4][2] : Expr(0.0f);

    Expr p_wsum = Expr(0.0f);
    Expr p_dL = Expr(0.0f), p_da = Expr(0.0f), p_db = Expr(0.0f);
    if (in.person_body_weights.defined()) {
      for (int p = 0; p < 4; ++p) {
        if (in.body_unify_deltas[p][3].defined()) {
          Expr wp = lets.bind(in.person_body_weights(bx, by, p) * in.body_unify_deltas[p][3], "du_wp");
          p_wsum = lets.bind(p_wsum + wp, "du_ws");
          p_dL = lets.bind(p_dL + wp * in.body_unify_deltas[p][0], "du_pdl");
          p_da = lets.bind(p_da + wp * in.body_unify_deltas[p][1], "du_pda");
          p_db = lets.bind(p_db + wp * in.body_unify_deltas[p][2], "du_pdb");
        }
      }
    }
    Expr use_person = lets.bind(p_wsum > 1e-4f, "du_up");
    Expr use_host_g = lets.bind(host_g_conf > 0.5f, "du_uhg");
    Expr inv_pw = lets.bind(1.0f / max(p_wsum, 1e-4f), "du_ipw");
    Expr body_dL = lets.bind(select(use_person, p_dL * inv_pw, use_host_g, host_g_dL, fb_dL), "du_bdl");
    Expr body_da = lets.bind(select(use_person, p_da * inv_pw, use_host_g, host_g_da, fb_da), "du_bda");
    Expr body_db = lets.bind(select(use_person, p_db * inv_pw, use_host_g, host_g_db, fb_db), "du_bdb");

    auto fine_lab = srgb_to_lab({fine_c[0], fine_c[1], fine_c[2]});
    auto wide_lab = srgb_to_lab({wide_c[0], wide_c[1], wide_c[2]});
    Expr Ln = lets.bind(clamp(fine_lab[0] * 0.01f, 0.0f, 1.0f), "du_ln");
    Expr l_guard = lets.bind(clamp(4.0f * Ln * (1.0f - Ln), 0.25f, 1.0f), "du_lg");
    Expr c_guard = lets.bind(0.40f + 0.60f * l_guard, "du_cg");
    Expr out_L = lets.bind(clamp(fine_lab[0] + body_dL * l_guard, 0.0f, 100.0f), "du_oL");
    Expr out_a = lets.bind(fine_lab[1] + body_da * c_guard + 0.22f * clamp(wide_lab[1] - fine_lab[1], -12.0f, 12.0f), "du_oa");
    Expr out_b = lets.bind(fine_lab[2] + body_db * c_guard + 0.22f * clamp(wide_lab[2] - fine_lab[2], -14.0f, 14.0f), "du_ob");
    auto body_low_rgb = lab_to_srgb(out_L, out_a, out_b);

    // Face skin harmonization (existing shading-preserving regional evening).
    Expr hl_guard = lets.bind(clamp(1.0f - 0.55f * base_y * base_y, 0.25f, 1.0f), "du_hlg");
    Expr face_y_out = lets.bind(
        clamp(base_y + 0.22f * clamp(lerp(ref_y, wide_y, 0.5f) - base_y, -0.08f, 0.10f) * hl_guard,
              0.0f, 1.0f),
        "du_fyo");
    Expr safe_by = lets.bind(max(base_y, 0.06f), "du_sby");
    Expr safe_wy = lets.bind(max(wide_y, 0.06f), "du_swy");
    Expr safe_fy = lets.bind(max(fdom_y, 0.08f), "du_sfy");

    face_highlight::RGBA after_unif = deoiled;
    for (int k = 0; k < 3; ++k) {
      Expr pore = lets.bind(deoiled[k] - fine_c[k], "du_pr");
      Expr body_val = clamp(body_low_rgb[k] + pore, 0.0f, 1.0f);
      Expr px_norm = fine_c[k] / safe_by;
      Expr wide_norm = wide_c[k] / safe_wy;
      Expr f_norm = face_dom[k] / safe_fy;
      Expr face_norm = lerp(px_norm, lerp(wide_norm, f_norm, 0.45f * fdom_conf), 0.50f);
      Expr face_val = clamp(face_y_out * face_norm + pore, 0.0f, 1.0f);
      Expr after_face = select(face_w > 0.0f, lerp(deoiled[k], face_val, face_w), deoiled[k]);
      after_unif[k] = lets.bind(
          select(body_w > 0.0f, lerp(after_face, body_val, body_w), after_face),
          "du_au");
    }
    deoil_unif_u8(x, y, c) = lets.finish(byte_from_unit(
        select(c == 0, after_unif[0], c == 1, after_unif[1], after_unif[2])));
  }
  push_stage_3d(deoil_unif_u8, cw, ch, 3);

  // 8. Bidirectional Skin Texture:
  //    - Negative (< 0): 2-pass separable mask-safe edge-preserving surface blur
  //      for creamy pore softening while keeping facial features crisp.
  //    - Positive (> 0): 2-pass separable mask-normalized Gaussian positive
  //      micro-highlight boost for luminous, clean skin texture with zero
  //      boundary halos and zero dark-dot artifacts.
  Func tex_sb_h_u8{"u6_pb_tex_sb_h"};
  {
    pixcake_detail::ExprLets lets;
    Expr bx = lets.bind(bounded_coord(x, cw), "sbh_bx");
    Expr by = lets.bind(bounded_coord(y, ch), "sbh_by");
    Expr skin_m_u8 = lets.bind(
        max(in.masks_u8(bx, by, 0), in.masks_u8(bx, by, 1)), "sbh_mu8");
    Expr cc = clamp(c, 0, 2);
    Expr step = lets.bind(
        clamp(sqrt(cast<float>(cw) * cast<float>(ch)) * (1.23f / 1024.0f),
              0.95f, 1.95f),
        "sbh_step");
    Expr cv = lets.bind(
        cast<float>(deoil_unif_u8(bx, by, cc)) * (1.0f / 255.0f), "sbh_cv");
    Expr sum = cv;
    Expr norm = Expr(1.0f);
    for (int d = 1; d <= 4; ++d) {
      for (int sgn = -1; sgn <= 1; sgn += 2) {
        Expr fx = cast<float>(x) + Expr(static_cast<float>(sgn * d)) * step;
        Expr ix = cast<int32_t>(floor(fx));
        Expr tx = fx - floor(fx);
        Expr x0 = bounded_coord(ix, cw);
        Expr x1 = bounded_coord(ix + 1, cw);
        Expr v0 = cast<float>(deoil_unif_u8(x0, by, cc)) * (1.0f / 255.0f);
        Expr v1 = cast<float>(deoil_unif_u8(x1, by, cc)) * (1.0f / 255.0f);
        Expr nb_v = lerp(v0, v1, tx);
        Expr m0 = cast<float>(max(in.masks_u8(x0, by, 0), in.masks_u8(x0, by, 1))) *
                  (1.0f / 255.0f);
        Expr m1 = cast<float>(max(in.masks_u8(x1, by, 0), in.masks_u8(x1, by, 1))) *
                  (1.0f / 255.0f);
        Expr nb_m = lerp(m0, m1, tx);
        Expr wt = nb_m * max(0.0f, 1.0f - abs(cv - nb_v) * 10.45f);
        sum = sum + wt * nb_v;
        norm = norm + wt;
      }
    }
    Expr out_v = sum / max(norm, 1e-4f);
    tex_sb_h_u8(x, y, c) = lets.finish(select(
        surface_blur_needed && skin_m_u8 > 0, byte_from_unit(out_v),
        deoil_unif_u8(bx, by, cc)));
  }
  push_stage_3d(tex_sb_h_u8, cw, ch, 3);

  Func tex_soft_u8{"u6_pb_tex_soft"};
  {
    pixcake_detail::ExprLets lets;
    Expr bx = lets.bind(bounded_coord(x, cw), "sbv_bx");
    Expr by = lets.bind(bounded_coord(y, ch), "sbv_by");
    Expr skin_m_u8 = lets.bind(
        max(in.masks_u8(bx, by, 0), in.masks_u8(bx, by, 1)), "sbv_mu8");
    Expr cc = clamp(c, 0, 2);
    Expr step = lets.bind(
        clamp(sqrt(cast<float>(cw) * cast<float>(ch)) * (1.23f / 1024.0f),
              0.95f, 1.95f),
        "sbv_step");
    Expr cv = lets.bind(
        cast<float>(tex_sb_h_u8(bx, by, cc)) * (1.0f / 255.0f), "sbv_cv");
    Expr sum = cv;
    Expr norm = Expr(1.0f);
    for (int d = 1; d <= 4; ++d) {
      for (int sgn = -1; sgn <= 1; sgn += 2) {
        Expr fy = cast<float>(y) + Expr(static_cast<float>(sgn * d)) * step;
        Expr iy = cast<int32_t>(floor(fy));
        Expr ty = fy - floor(fy);
        Expr y0 = bounded_coord(iy, ch);
        Expr y1 = bounded_coord(iy + 1, ch);
        Expr v0 = cast<float>(tex_sb_h_u8(bx, y0, cc)) * (1.0f / 255.0f);
        Expr v1 = cast<float>(tex_sb_h_u8(bx, y1, cc)) * (1.0f / 255.0f);
        Expr nb_v = lerp(v0, v1, ty);
        Expr m0 = cast<float>(max(in.masks_u8(bx, y0, 0), in.masks_u8(bx, y0, 1))) *
                  (1.0f / 255.0f);
        Expr m1 = cast<float>(max(in.masks_u8(bx, y1, 0), in.masks_u8(bx, y1, 1))) *
                  (1.0f / 255.0f);
        Expr nb_m = lerp(m0, m1, ty);
        Expr wt = nb_m * max(0.0f, 1.0f - abs(cv - nb_v) * 10.45f);
        sum = sum + wt * nb_v;
        norm = norm + wt;
      }
    }
    Expr blurred_v = sum / max(norm, 1e-4f);
    tex_soft_u8(x, y, c) = lets.finish(select(
        surface_blur_needed && skin_m_u8 > 0, byte_from_unit(blurred_v),
        deoil_unif_u8(bx, by, cc)));
  }
  push_stage_3d(tex_soft_u8, cw, ch, 3);

  Func tex_hp_h_u8{"u6_pb_tex_hp_h"};
  {
    pixcake_detail::ExprLets lets;
    Expr bx = lets.bind(bounded_coord(x, cw), "thh_bx");
    Expr by = lets.bind(bounded_coord(y, ch), "thh_by");
    Expr skin_m_u8 = lets.bind(
        max(in.masks_u8(bx, by, 0), in.masks_u8(bx, by, 1)), "thh_mu8");
    Expr skin_m = lets.bind(cast<float>(skin_m_u8) * (1.0f / 255.0f), "thh_m");
    Expr cc = clamp(c, 0, 2);
    Expr step = lets.bind(
        clamp(sqrt(cast<float>(cw) * cast<float>(ch)) * (1.0f / 1200.0f),
              0.80f, 1.45f),
        "thh_step");
    Expr cv = lets.bind(
        cast<float>(deoil_unif_u8(bx, by, cc)) * (1.0f / 255.0f), "thh_cv");
    constexpr float gw[7] = {1.0f, 0.9382f, 0.7748f, 0.5633f,
                             0.3605f, 0.2030f, 0.1007f};
    Expr sum = cv * max(skin_m, 1e-4f);
    Expr norm = max(skin_m, 1e-4f);
    for (int d = 1; d <= 6; ++d) {
      for (int sgn = -1; sgn <= 1; sgn += 2) {
        Expr fx = cast<float>(x) + Expr(static_cast<float>(sgn * d)) * step;
        Expr ix = cast<int32_t>(floor(fx));
        Expr tx = fx - floor(fx);
        Expr x0 = bounded_coord(ix, cw);
        Expr x1 = bounded_coord(ix + 1, cw);
        Expr v0 = cast<float>(deoil_unif_u8(x0, by, cc)) * (1.0f / 255.0f);
        Expr v1 = cast<float>(deoil_unif_u8(x1, by, cc)) * (1.0f / 255.0f);
        Expr nb_v = lerp(v0, v1, tx);
        Expr m0 = cast<float>(max(in.masks_u8(x0, by, 0), in.masks_u8(x0, by, 1))) *
                  (1.0f / 255.0f);
        Expr m1 = cast<float>(max(in.masks_u8(x1, by, 0), in.masks_u8(x1, by, 1))) *
                  (1.0f / 255.0f);
        Expr wt = Expr(gw[d]) * lerp(m0, m1, tx);
        sum = sum + wt * nb_v;
        norm = norm + wt;
      }
    }
    Expr out_v = sum / max(norm, 1e-4f);
    tex_hp_h_u8(x, y, c) = lets.finish(select(
        tex_sharp_deg > 0.0f && skin_m_u8 > 0, byte_from_unit(out_v),
        deoil_unif_u8(bx, by, cc)));
  }
  push_stage_3d(tex_hp_h_u8, cw, ch, 3);

  Func tex_sharp_u8{"u6_pb_tex_sharp"};
  {
    pixcake_detail::ExprLets lets;
    Expr bx = lets.bind(bounded_coord(x, cw), "ts_bx");
    Expr by = lets.bind(bounded_coord(y, ch), "ts_by");
    Expr skin_m_u8 = lets.bind(
        max(in.masks_u8(bx, by, 0), in.masks_u8(bx, by, 1)), "ts_mu8");
    Expr skin_m = lets.bind(cast<float>(skin_m_u8) * (1.0f / 255.0f), "ts_m");
    Expr step = lets.bind(
        clamp(sqrt(cast<float>(cw) * cast<float>(ch)) * (1.0f / 1200.0f),
              0.80f, 1.45f),
        "ts_step");
    Expr cr = lets.bind(
        cast<float>(deoil_unif_u8(bx, by, 0)) * (1.0f / 255.0f), "ts_cr");
    Expr cg = lets.bind(
        cast<float>(deoil_unif_u8(bx, by, 1)) * (1.0f / 255.0f), "ts_cg");
    Expr cb = lets.bind(
        cast<float>(deoil_unif_u8(bx, by, 2)) * (1.0f / 255.0f), "ts_cb");
    Expr luma = lets.bind(0.299f * cr + 0.587f * cg + 0.114f * cb, "ts_l");
    constexpr float gw[7] = {1.0f, 0.9382f, 0.7748f, 0.5633f,
                             0.3605f, 0.2030f, 0.1007f};
    Expr w0 = max(skin_m, 1e-4f);
    Expr sr = cast<float>(tex_hp_h_u8(bx, by, 0)) * (1.0f / 255.0f) * w0;
    Expr sg = cast<float>(tex_hp_h_u8(bx, by, 1)) * (1.0f / 255.0f) * w0;
    Expr sb = cast<float>(tex_hp_h_u8(bx, by, 2)) * (1.0f / 255.0f) * w0;
    Expr sn = w0;
    for (int d = 1; d <= 6; ++d) {
      for (int sgn = -1; sgn <= 1; sgn += 2) {
        Expr fy = cast<float>(y) + Expr(static_cast<float>(sgn * d)) * step;
        Expr iy = cast<int32_t>(floor(fy));
        Expr ty = fy - floor(fy);
        Expr y0 = bounded_coord(iy, ch);
        Expr y1 = bounded_coord(iy + 1, ch);
        Expr m0 = cast<float>(max(in.masks_u8(bx, y0, 0), in.masks_u8(bx, y0, 1))) *
                  (1.0f / 255.0f);
        Expr m1 = cast<float>(max(in.masks_u8(bx, y1, 0), in.masks_u8(bx, y1, 1))) *
                  (1.0f / 255.0f);
        Expr wt = Expr(gw[d]) * lerp(m0, m1, ty);
        Expr vr = lerp(cast<float>(tex_hp_h_u8(bx, y0, 0)),
                       cast<float>(tex_hp_h_u8(bx, y1, 0)), ty) *
                  (1.0f / 255.0f);
        Expr vg = lerp(cast<float>(tex_hp_h_u8(bx, y0, 1)),
                       cast<float>(tex_hp_h_u8(bx, y1, 1)), ty) *
                  (1.0f / 255.0f);
        Expr vb = lerp(cast<float>(tex_hp_h_u8(bx, y0, 2)),
                       cast<float>(tex_hp_h_u8(bx, y1, 2)), ty) *
                  (1.0f / 255.0f);
        sr = sr + wt * vr;
        sg = sg + wt * vg;
        sb = sb + wt * vb;
        sn = sn + wt;
      }
    }
    Expr inv_sn = lets.bind(1.0f / max(sn, 1e-4f), "ts_isn");
    Expr dr = lets.bind(cr - sr * inv_sn, "ts_dr");
    Expr dg = lets.bind(cg - sg * inv_sn, "ts_dg");
    Expr db = lets.bind(cb - sb * inv_sn, "ts_db");
    Expr diff_l = lets.bind(0.299f * dr + 0.587f * dg + 0.114f * db, "ts_dl");
    Expr diff_ch = select(c == 0, dr, c == 1, dg, db);
    Expr diff_mix = lets.bind(0.55f * diff_l + 0.45f * diff_ch, "ts_dm");
    // Asymmetric positive-dominant micro-ridge lift: bright skin micro-sheen pops
    // cleanly while negative micro-shadows are heavily attenuated to prevent
    // dark speckled pore artifacts.
    Expr pos_d = max(diff_mix - 0.0010f, 0.0f);
    Expr neg_d = max(-diff_mix - 0.0020f, 0.0f);
    Expr edge_guard = lets.bind(
        exp(-(diff_l * diff_l) * (1.0f / (0.095f * 0.095f))), "ts_eg");
    Expr hl_guard = lets.bind(1.0f - 0.45f * luma * luma, "ts_hg");
    Expr delta = lets.bind(
        clamp(tex_sharp_deg * skin_m * edge_guard * hl_guard *
                  (1.30f * pos_d - 0.08f * neg_d),
              -0.025f, 0.095f),
        "ts_del");
    Expr base_v = select(c == 0, cr, c == 1, cg, cb);
    Expr sv = clamp(base_v + delta, 0.0f, 1.0f);
    tex_sharp_u8(x, y, c) = lets.finish(select(
        tex_sharp_deg > 0.0f && skin_m_u8 > 0, byte_from_unit(sv),
        deoil_unif_u8(bx, by, clamp(c, 0, 2))));
  }
  push_stage_3d(tex_sharp_u8, cw, ch, 3);

  // 9. Post-texture skin finishing:
  //    (a) Merge skin texture output (tex_out_u8).
  //    (b) High/Low Frequency Separation smooth (#22) using triangular decomposition
  //        (decomp_r=6) + separable mask-safe edge-preserving surface blur (low_r=14,
  //        low_range=15) + encoded-high detail reconstruction (hlfreq.h).
  //    (c) Moisturizing (#24) runs via exact 5-level directional smooth in source_bridge.
  //    (d) Micro-pore skin clarity (#27) via skin_sharpness.h (FixedSize=2000,
  //        SimpleGauss R=0.73, factor=4.68, threshold=0.0025).
  Func tex_out_u8{"u6_pb_tex_out"};
  {
    pixcake_detail::ExprLets lets;
    Expr bx = lets.bind(bounded_coord(x, cw), "to_bx");
    Expr by = lets.bind(bounded_coord(y, ch), "to_by");
    Expr cc = clamp(c, 0, 2);
    Expr skin_m_u8 = lets.bind(
        max(in.masks_u8(bx, by, 0), in.masks_u8(bx, by, 1)), "to_smu8");
    Expr skin_m = lets.bind(cast<float>(skin_m_u8) * (1.0f / 255.0f), "to_sm");
    Expr d_k = cast<float>(deoil_unif_u8(bx, by, cc)) * (1.0f / 255.0f);
    Expr s_k = cast<float>(tex_soft_u8(bx, by, cc)) * (1.0f / 255.0f);
    Expr sh_k = cast<float>(tex_sharp_u8(bx, by, cc)) * (1.0f / 255.0f);
    Expr tex_k = select(
        skin_m_u8 == 0, d_k,
        tex_soft_deg > 0.0f, lerp(d_k, s_k, skin_m * tex_soft_deg * 0.56f),
        tex_sharp_deg > 0.0f, sh_k,
        d_k);
    tex_out_u8(x, y, c) = lets.finish(byte_from_unit(tex_k));
  }
  push_stage_3d(tex_out_u8, cw, ch, 3);

  // Unified face (#22) + body (#23) high/low frequency separation smooth stage.
  // Shares one separable decomposition + surface-blur pipeline (zero extra AOT bloat)
  // while keeping face (ch=0) and body (ch=1) degrees and masks 100% independent.
  auto build_hlfreq_stage = [&](const std::string &prefix, const Func &src_u8,
                                float base_decomp_r, float base_low_r,
                                float base_low_range) -> Func {
    Expr any_hl = face_hl_deg > 0.0f || body_hl_deg > 0.0f;
    Expr hl_scale = clamp(cast<float>(min(cw, ch)) * (1.0f / 1024.0f), 0.75f, 4.0f);
    Expr dec_step = clamp(cast<float>(base_decomp_r) * (1.0f / 6.0f) * hl_scale, 0.75f, 4.5f);
    auto hl_mask_at = [&](Expr px, Expr py) -> Expr {
      Expr fm = select(face_hl_deg > 0.0f, in.masks_u8(px, py, 0), cast<uint8_t>(0));
      Expr bm = select(body_hl_deg > 0.0f, in.masks_u8(px, py, 1), cast<uint8_t>(0));
      return max(fm, bm);
    };

    // 1) Triangular lowpass decomposition (13-tap separable, radius=6 at 1024px).
    Func dec_h{prefix + "_dec_h"};
    {
      pixcake_detail::ExprLets lets;
      Expr bx = lets.bind(bounded_coord(x, cw), "dh_bx");
      Expr by = lets.bind(bounded_coord(y, ch), "dh_by");
      Expr cc = clamp(c, 0, 2);
      Expr m_u8 = lets.bind(hl_mask_at(bx, by), "dh_m");
      Expr active = lets.bind(any_hl && m_u8 > 0, "dh_act");
      Expr num = Expr(0.0f);
      for (int k = -6; k <= 6; ++k) {
        const float w = static_cast<float>(7 - std::abs(k)) * (1.0f / 49.0f);
        Expr sx = bounded_coord(cast<int32_t>(round(cast<float>(x) + Expr(static_cast<float>(k)) * dec_step)), cw);
        num = num + Expr(w) * cast<float>(src_u8(sx, by, cc));
      }
      dec_h(x, y, c) = lets.finish(select(
          active, cast<uint8_t>(clamp(cast<int32_t>(round(num)), 0, 255)),
          src_u8(bx, by, cc)));
    }
    push_stage_3d(dec_h, cw, ch, 3);

    Func dec_v{prefix + "_dec_v"};
    {
      pixcake_detail::ExprLets lets;
      Expr bx = lets.bind(bounded_coord(x, cw), "dv_bx");
      Expr by = lets.bind(bounded_coord(y, ch), "dv_by");
      Expr cc = clamp(c, 0, 2);
      Expr m_u8 = lets.bind(hl_mask_at(bx, by), "dv_m");
      Expr active = lets.bind(any_hl && m_u8 > 0, "dv_act");
      Expr num = Expr(0.0f);
      for (int k = -6; k <= 6; ++k) {
        const float w = static_cast<float>(7 - std::abs(k)) * (1.0f / 49.0f);
        Expr sy = bounded_coord(cast<int32_t>(round(cast<float>(y) + Expr(static_cast<float>(k)) * dec_step)), ch);
        num = num + Expr(w) * cast<float>(dec_h(bx, sy, cc));
      }
      dec_v(x, y, c) = lets.finish(select(
          active, cast<uint8_t>(clamp(cast<int32_t>(round(num)), 0, 255)),
          src_u8(bx, by, cc)));
    }
    push_stage_3d(dec_v, cw, ch, 3);

    // 2) Edge-preserving mask-safe surface blur on the bandlimited lowpass layer:
    //    eff_range = (1 + low_deg) * base_low_range, cutoff = 2.5 * eff_range,
    //    eff_radius = (1 + low_deg) * base_low_r * hl_scale.
    Func sb_h{prefix + "_sb_h"};
    {
      pixcake_detail::ExprLets lets;
      Expr bx = lets.bind(bounded_coord(x, cw), "hsbh_bx");
      Expr by = lets.bind(bounded_coord(y, ch), "hsbh_by");
      Expr cc = clamp(c, 0, 2);
      Expr fm_u8 = lets.bind(select(face_hl_deg > 0.0f, in.masks_u8(bx, by, 0), cast<uint8_t>(0)), "hsbh_fm");
      Expr bm_u8 = lets.bind(select(body_hl_deg > 0.0f, in.masks_u8(bx, by, 1), cast<uint8_t>(0)), "hsbh_bm");
      Expr m_u8 = lets.bind(max(fm_u8, bm_u8), "hsbh_m");
      Expr px_low = lets.bind(select(fm_u8 >= bm_u8, face_hl_low_deg, body_hl_low_deg), "hsbh_lo");
      Expr eff_range = (1.0f + px_low) * Expr(base_low_range);
      Expr inv_cutoff = lets.bind(1.0f / max(2.5f * eff_range, 1.0f), "hsbh_ic");
      Expr sb_step = lets.bind(clamp((1.0f + px_low) * Expr(base_low_r) * hl_scale * (1.0f / 7.0f), 1.0f, 12.0f), "hsbh_st");
      Expr active = lets.bind(any_hl && m_u8 > 0, "hsbh_act");
      Expr cv = lets.bind(cast<float>(dec_v(bx, by, cc)), "hsbh_cv");
      Expr sum = cv;
      Expr norm = Expr(1.0f);
      for (int d = 1; d <= 7; ++d) {
        for (int sgn = -1; sgn <= 1; sgn += 2) {
          Expr sx = bounded_coord(cast<int32_t>(round(cast<float>(x) + Expr(static_cast<float>(sgn * d)) * sb_step)), cw);
          Expr nb_v = cast<float>(dec_v(sx, by, cc));
          Expr nb_m = cast<float>(hl_mask_at(sx, by)) * (1.0f / 255.0f);
          Expr rw = max(0.0f, 1.0f - abs(cv - nb_v) * inv_cutoff);
          Expr wt = (0.04f + 0.96f * nb_m) * rw;
          sum = sum + wt * nb_v;
          norm = norm + wt;
        }
      }
      sb_h(x, y, c) = lets.finish(select(
          active, cast<uint8_t>(clamp(cast<int32_t>(round(sum / max(norm, 1e-4f))), 0, 255)),
          dec_v(bx, by, cc)));
    }
    push_stage_3d(sb_h, cw, ch, 3);

    Func sb_v{prefix + "_sb_v"};
    {
      pixcake_detail::ExprLets lets;
      Expr bx = lets.bind(bounded_coord(x, cw), "hsbv_bx");
      Expr by = lets.bind(bounded_coord(y, ch), "hsbv_by");
      Expr cc = clamp(c, 0, 2);
      Expr fm_u8 = lets.bind(select(face_hl_deg > 0.0f, in.masks_u8(bx, by, 0), cast<uint8_t>(0)), "hsbv_fm");
      Expr bm_u8 = lets.bind(select(body_hl_deg > 0.0f, in.masks_u8(bx, by, 1), cast<uint8_t>(0)), "hsbv_bm");
      Expr m_u8 = lets.bind(max(fm_u8, bm_u8), "hsbv_m");
      Expr px_low = lets.bind(select(fm_u8 >= bm_u8, face_hl_low_deg, body_hl_low_deg), "hsbv_lo");
      Expr eff_range = (1.0f + px_low) * Expr(base_low_range);
      Expr inv_cutoff = lets.bind(1.0f / max(2.5f * eff_range, 1.0f), "hsbv_ic");
      Expr sb_step = lets.bind(clamp((1.0f + px_low) * Expr(base_low_r) * hl_scale * (1.0f / 7.0f), 1.0f, 12.0f), "hsbv_st");
      Expr active = lets.bind(any_hl && m_u8 > 0, "hsbv_act");
      Expr cv = lets.bind(cast<float>(sb_h(bx, by, cc)), "hsbv_cv");
      Expr sum = cv;
      Expr norm = Expr(1.0f);
      for (int d = 1; d <= 7; ++d) {
        for (int sgn = -1; sgn <= 1; sgn += 2) {
          Expr sy = bounded_coord(cast<int32_t>(round(cast<float>(y) + Expr(static_cast<float>(sgn * d)) * sb_step)), ch);
          Expr nb_v = cast<float>(sb_h(bx, sy, cc));
          Expr nb_m = cast<float>(hl_mask_at(bx, sy)) * (1.0f / 255.0f);
          Expr rw = max(0.0f, 1.0f - abs(cv - nb_v) * inv_cutoff);
          Expr wt = (0.04f + 0.96f * nb_m) * rw;
          sum = sum + wt * nb_v;
          norm = norm + wt;
        }
      }
      sb_v(x, y, c) = lets.finish(select(
          active, cast<uint8_t>(clamp(cast<int32_t>(round(sum / max(norm, 1e-4f))), 0, 255)),
          sb_h(bx, by, cc)));
    }
    push_stage_3d(sb_v, cw, ch, 3);

    // 3) Encoded high-frequency detail reconstruction (hlfreq::apply convention).
    Func hl_out{prefix + "_out"};
    {
      pixcake_detail::ExprLets lets;
      Expr bx = lets.bind(bounded_coord(x, cw), "hlo_bx");
      Expr by = lets.bind(bounded_coord(y, ch), "hlo_by");
      Expr cc = clamp(c, 0, 2);
      Expr fm_u8 = lets.bind(select(face_hl_deg > 0.0f, in.masks_u8(bx, by, 0), cast<uint8_t>(0)), "hlo_fm");
      Expr bm_u8 = lets.bind(select(body_hl_deg > 0.0f, in.masks_u8(bx, by, 1), cast<uint8_t>(0)), "hlo_bm");
      Expr m_u8 = lets.bind(max(fm_u8, bm_u8), "hlo_m");
      Expr px_deg = lets.bind(select(fm_u8 >= bm_u8, face_hl_deg, body_hl_deg), "hlo_d");
      Expr px_high = lets.bind(select(fm_u8 >= bm_u8, face_hl_high_deg, body_hl_high_deg), "hlo_hi");
      Expr orig_u8 = lets.bind(src_u8(bx, by, cc), "hlo_o");
      Expr base_u8 = lets.bind(dec_v(bx, by, cc), "hlo_b");
      Expr low_u8 = lets.bind(sb_v(bx, by, cc), "hlo_l");
      Expr high_u8 = lets.bind(
          cast<uint8_t>(clamp(cast<int32_t>(round(
              0.5f * (cast<float>(orig_u8) - cast<float>(base_u8)) + 128.0f)), 0, 255)),
          "hlo_h");
      Expr gain = lets.bind(1.0f + (2.0f * px_high - 1.0f), "hlo_g");
      Expr recon = clamp(cast<float>(low_u8) + 2.0f * (cast<float>(high_u8) - 128.0f) * gain, 0.0f, 255.0f);
      Expr blended = lerp(cast<float>(orig_u8), recon, px_deg);
      Expr cov = cast<float>(m_u8) * (1.0f / 255.0f);
      Expr out_val = lerp(cast<float>(orig_u8), blended, cov);
      hl_out(x, y, c) = lets.finish(select(
          px_deg > 0.0f && m_u8 > 0,
          cast<uint8_t>(clamp(cast<int32_t>(round(out_val)), 0, 255)),
          orig_u8));
    }
    push_stage_3d(hl_out, cw, ch, 3);
    return hl_out;
  };

  Func hl_face_u8 = build_hlfreq_stage(
      "u6_pb_hlf", tex_out_u8, 6.0f, 14.0f, 15.0f);

  Func post_u8{"u6_pb_post"};
  {
    pixcake_detail::ExprLets lets;
    Expr bx = lets.bind(bounded_coord(x, cw), "ps_bx");
    Expr by = lets.bind(bounded_coord(y, ch), "ps_by");
    Expr cc = clamp(c, 0, 2);
    Expr face_m_u8 = lets.bind(in.masks_u8(bx, by, 0), "ps_fmu8");
    Expr body_m_u8 = lets.bind(in.masks_u8(bx, by, 1), "ps_bmu8");
    Expr pouch_m_u8 = lets.bind(in.masks_u8(bx, by, 2), "ps_pmu8");
    Expr skin_m_u8 = lets.bind(max(face_m_u8, body_m_u8), "ps_smu8");
    Expr face_m = lets.bind(cast<float>(face_m_u8) * (1.0f / 255.0f), "ps_fm");
    Expr skin_m = lets.bind(cast<float>(skin_m_u8) * (1.0f / 255.0f), "ps_sm");

    // Area-preserving skin clarity (#27) via skin_sharpness.h:
    // FixedSize=2000, SimpleGauss R=0.730000019, factor=4.68, threshold=0.0025.
    Expr run_clarity = lets.bind(
        abs(clarity_deg) > 0.001f && skin_m_u8 > 0 &&
            !(in.skip_clarity.defined() && in.skip_clarity > 0.5f),
        "ps_cla");
    Expr cl_area = cast<float>(cw) * cast<float>(ch);
    Expr cl_scale = lets.bind(
        select(cl_area > 4000000.0f, sqrt(cl_area * (1.0f / 4000000.0f)), 1.0f),
        "ps_cls");
    Expr cl_r = lets.bind(0.730000019f * cl_scale, "ps_clr");

    auto bilin_hl = [&](Expr fx, Expr fy, int chan) -> Expr {
      Expr ix = cast<int32_t>(floor(fx));
      Expr iy = cast<int32_t>(floor(fy));
      Expr tx = fx - floor(fx);
      Expr ty = fy - floor(fy);
      Expr x0 = bounded_coord(ix, cw), x1 = bounded_coord(ix + 1, cw);
      Expr y0 = bounded_coord(iy, ch), y1 = bounded_coord(iy + 1, ch);
      Expr v00 = cast<float>(hl_face_u8(x0, y0, chan));
      Expr v10 = cast<float>(hl_face_u8(x1, y0, chan));
      Expr v01 = cast<float>(hl_face_u8(x0, y1, chan));
      Expr v11 = cast<float>(hl_face_u8(x1, y1, chan));
      return lerp(lerp(v00, v10, tx), lerp(v01, v11, tx), ty) * (1.0f / 255.0f);
    };

    skin_sharpness::RGBA cur_rgba{
        lets.bind(cast<float>(hl_face_u8(bx, by, 0)) * (1.0f / 255.0f), "ps_cr0"),
        lets.bind(cast<float>(hl_face_u8(bx, by, 1)) * (1.0f / 255.0f), "ps_cr1"),
        lets.bind(cast<float>(hl_face_u8(bx, by, 2)) * (1.0f / 255.0f), "ps_cr2"),
        Expr(1.0f)};
    Expr fx_c = cast<float>(x), fy_c = cast<float>(y);
    skin_sharpness::GaussSamples g_taps;
    g_taps[0] = cur_rgba;
    const float kTapSign[8][2] = {
        {-1.0f, 0.0f}, {1.0f, 0.0f}, {0.0f, -1.0f}, {0.0f, 1.0f},
        {1.0f, 1.0f}, {-1.0f, -1.0f}, {-1.0f, 1.0f}, {1.0f, -1.0f}};
    for (int t = 0; t < 8; ++t) {
      Expr tx_f = lets.bind(fx_c + Expr(kTapSign[t][0]) * cl_r, "ps_tx");
      Expr ty_f = lets.bind(fy_c + Expr(kTapSign[t][1]) * cl_r, "ps_ty");
      g_taps[t + 1] = {
          lets.bind(bilin_hl(tx_f, ty_f, 0), "ps_gr0"),
          lets.bind(bilin_hl(tx_f, ty_f, 1), "ps_gr1"),
          lets.bind(bilin_hl(tx_f, ty_f, 2), "ps_gr2"),
          Expr(1.0f)};
    }
    skin_sharpness::RGBA blur_rgba = skin_sharpness::simple_gauss(g_taps);
    skin_sharpness::RGBA sharp_rgba = skin_sharpness::enhance(
        cur_rgba, cur_rgba, blur_rgba, skin_m,
        {max(clarity_deg, 0.0f), Expr(0.0025f), Expr(4.68f)});
    skin_postprocess::RGBA after_tex;
    Expr neg_cl_w = lets.bind(clamp(-clarity_deg, 0.0f, 1.0f) * skin_m, "ps_ncw");
    for (int k = 0; k < 3; ++k) {
      Expr cl_k = select(clarity_deg > 0.0f, sharp_rgba[k],
                         lerp(cur_rgba[k], blur_rgba[k], neg_cl_w));
      after_tex[k] = lets.bind(select(run_clarity, cl_k, cur_rgba[k]), "ps_cl");
    }
    after_tex[3] = Expr(1.0f);

    auto bright_curve = [&](Expr val, Expr, int) -> Expr {
      Expr v = clamp(val, 0.0f, 1.0f);
      return clamp(v + bright_deg * 0.42f * v * (1.0f - v * 0.62f), 0.0f, 1.0f);
    };
    auto identity_curve = [](Expr val, Expr, int) -> Expr { return val; };
    skin_postprocess::RGBA retuned =
        skin_postprocess::skin_retune_brightness<true, false, false>(
            after_tex, {face_m, Expr(0.0f), Expr(0.0f), Expr(1.0f)},
            {Expr(0.0f), Expr(0.0f), Expr(0.0f), Expr(0.0f)},
            {Expr(0.0f), Expr(0.0f), Expr(0.0f), Expr(0.0f)}, bright_curve,
            identity_curve);

    Expr any_active = (blemish_deg > 0.0f || dark_circle_deg > 0.0f ||
                       smooth_deg > 0.0f || stereo_deg > 0.0f ||
                       glow_deg > 0.0f || deoil_deg > 0.0f ||
                       tex_soft_deg > 0.0f || tex_sharp_deg > 0.0f ||
                       face_unif_deg > 0.0f || body_unif_deg > 0.0f ||
                       bright_deg > 0.0f || face_hl_deg > 0.0f ||
                       body_hl_deg > 0.0f ||
                       abs(clarity_deg) > 0.001f) &&
                      (face_m_u8 > 0 || body_m_u8 > 0 || pouch_m_u8 > 0);
    Expr final_f =
        select(bright_deg > 0.0f && face_m_u8 > 0,
               select(c == 0, retuned[0], c == 1, retuned[1], retuned[2]),
               select(c == 0, after_tex[0], c == 1, after_tex[1], after_tex[2]));
    post_u8(x, y, c) = lets.finish(
        select(any_active, byte_from_unit(final_f), in.source_rgb8(bx, by, cc)));
  }
  push_stage_3d(post_u8, cw, ch, 3);

  Func out_rgb{"u6_pb_out_rgb"};
  out_rgb(x, y, c) =
      post_u8(bounded_coord(x, cw), bounded_coord(y, ch), clamp(c, 0, 2));
  return portraiture_cpu::Result{{}, {}, {}, out_rgb, stages};
}

} // namespace pixelmaster::graph::portrait

