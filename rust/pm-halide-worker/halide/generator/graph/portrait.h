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
  bool device_supports_fp64 = true;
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

// PixCake BrightEyeCurveWithPupilAndExtraMask (bright_eye.h + bright_eye_uniforms.h).
inline std::array<Halide::Expr, 3> apply_pixcake_bright_eye_rgb(
    const Halide::Func &src_rgb, const Halide::Func &neighbor_rgb,
    Halide::Expr x, Halide::Expr y, Halide::Expr eye_mask,
    Halide::Expr pupil_mask, Halide::Expr degree, Halide::Expr tile_ox,
    Halide::Expr tile_oy, Halide::Expr canvas_w, Halide::Expr canvas_h,
    bool spatial_neighbors) {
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
    // Morphological catchlight white-top-hat detector (bright_eye::grayscale_u8).
    Expr g_center = lets.bind(
        bright_eye::grayscale_u8(byte_from_unit(src[0]),
                                 byte_from_unit(src[1]),
                                 byte_from_unit(src[2])),
        "be_gc");
    Expr ms = lets.bind(clamp(cast<int32_t>(round(step)), 1, 5), "be_ms");
    Expr g_open = g_center;
    const int kOff[8][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1},
                            {-2, 0}, {2, 0}, {0, -2}, {0, 2}};
    for (int k = 0; k < 8; ++k) {
      Expr ox = lets.bind(x + kOff[k][0] * ms, "be_ox");
      Expr oy = lets.bind(y + kOff[k][1] * ms, "be_oy");
      Expr g_n = lets.bind(
          bright_eye::grayscale_u8(byte_from_unit(safe_at(ox, oy, 0)),
                                   byte_from_unit(safe_at(ox, oy, 1)),
                                   byte_from_unit(safe_at(ox, oy, 2))),
          "be_gn");
      g_open = lets.bind(min(g_open, g_n), "be_go");
    }
    Expr catchlight_u8 = lets.bind(
        bright_eye::highlight_residual(g_center, g_open, 8), "be_res");
    Expr luma_src = lets.bind(
        0.299f * src[0] + 0.587f * src[1] + 0.114f * src[2], "be_ly");
    Expr catchlight_gate = lets.bind(
        clamp((luma_src - 0.50f) * (1.0f / 0.22f), 0.0f, 1.0f), "be_cg");
    high_mask = lets.bind(
        clamp(cast<float>(catchlight_u8) * (1.0f / 255.0f), 0.0f, 1.0f) *
            catchlight_gate,
        "be_hm");
  } else {
    for (int i = 0; i < 8; ++i) neighbors[i] = src;
  }

  // Calibrated natural eye brightening: sparkle true catchlights and clarify
  // iris depth gently without bleaching medium/dark irises beige.
  bright_eye::PupilUniforms u{
      deg * 0.68f,
      Expr(0.48f),
      Expr(0.34f),
      Expr(0.72f),
      Expr(0.24f),
      spatial_neighbors ? Expr(0.40f) : Expr(0.0f),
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
  Expr bright_deg = clamp(in.face_bright / 100.0f, 0.0f, 1.0f);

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

  // 6. PixCake Watery Skin Smoothing: PortraitureCPU (scale 20, class 3) +
  // SkinFoggy tiny-canvas fallback + 0x1424ca7f0 Q/M compositor + Moisturizing.
  Func pyr_src{"u6_pb_pyr_src"}, full_one_cov{"u6_pb_one_cov"};
  pyr_src(x, y, c) =
      pre_smooth_u8(bounded_coord(x, cw), bounded_coord(y, ch), clamp(c, 0, 2));
  full_one_cov(x, y) = Expr(1.0f);
  portraiture_cpu::Result water_pyr = portraiture_cpu::process(
      pyr_src, cw, ch, Expr(0), Expr(0), Expr(0), Expr(20), Expr(3),
      full_one_cov);
  for (const Func &st : water_pyr.stages) {
    stages.push_back(st);
  }

  Func foggy_u8{"u6_pb_foggy"};
  {
    pixcake_detail::ExprLets lets;
    Expr bx = lets.bind(bounded_coord(x, cw), "fg_bx");
    Expr by = lets.bind(bounded_coord(y, ch), "fg_by");
    Expr all_skin = lets.bind(
        cast<float>(max(in.masks_u8(bx, by, 0), in.masks_u8(bx, by, 1))) *
            (1.0f / 255.0f),
        "fg_msk");
    auto pre_f = lets.bind_array(load_rgb_f32(pre_smooth_u8, bx, by), "fg_pre");
    auto fine_f = lets.bind_array(load_rgb_f32(fine_low.blurred, bx, by), "fg_fin");
    auto base_sampler = [&](skin_foggy::Texture t, const Expr &,
                            const Expr &) -> skin_foggy::RGBA {
      if (t == skin_foggy::Texture::MeanBlur)
        return fine_f;
      if (t == skin_foggy::Texture::Mask)
        return {all_skin, all_skin, all_skin, Expr(1.0f)};
      return pre_f;
    };
    skin_foggy::RGBA fv_raw =
        skin_foggy::variance(base_sampler, {Expr(0.5f), Expr(0.5f)}, Expr(6.0f));
    skin_foggy::RGBA fv = {
        lets.bind(cast<float>(byte_from_unit(fv_raw[0])) * (1.0f / 255.0f), "fg_v0"),
        lets.bind(cast<float>(byte_from_unit(fv_raw[1])) * (1.0f / 255.0f), "fg_v1"),
        lets.bind(cast<float>(byte_from_unit(fv_raw[2])) * (1.0f / 255.0f), "fg_v2"),
        lets.bind(cast<float>(byte_from_unit(fv_raw[3])) * (1.0f / 255.0f), "fg_v3")};
    auto sampler = [&](skin_foggy::Texture t, const Expr &,
                       const Expr &) -> skin_foggy::RGBA {
      if (t == skin_foggy::Texture::MeanBlur)
        return fine_f;
      if (t == skin_foggy::Texture::Variance)
        return fv;
      if (t == skin_foggy::Texture::Mask)
        return {all_skin, all_skin, all_skin, Expr(1.0f)};
      return pre_f;
    };
    skin_foggy::Uniforms foggy_u{
        Expr(0.08f), Expr(0.05f), Expr(3.0f), Expr(1.0f), Expr(0.0f),
        Expr(0.0f),  Expr(0.08f), Expr(0.85f), Expr(0.0f), Expr(0.0f),
        Expr(0.06f), Expr(-0.06f), glow_deg * 0.85f};
    skin_foggy::RGBA fb = skin_foggy::process_simple_with_mask(
        sampler, {Expr(0.5f), Expr(0.5f)}, foggy_u);
    foggy_u8(x, y, c) = lets.finish(
        byte_from_unit(select(c == 0, fb[0], c == 1, fb[1], fb[2])));
  }
  push_stage_3d(foggy_u8, cw, ch, 3);

  Func water_u8{"u6_pb_water"};
  {
    Expr bx = bounded_coord(x, cw), by = bounded_coord(y, ch);
    Expr all_skin_u8 = max(in.masks_u8(bx, by, 0), in.masks_u8(bx, by, 1));
    Expr M = cast<int32_t>(all_skin_u8);
    Expr all_skin = cast<float>(all_skin_u8) * (1.0f / 255.0f);
    Expr pyramid_valid = in.canvas_width > 49 && in.canvas_height > 49;

    std::array<Expr, 3> base_glow;
    for (int k = 0; k < 3; ++k) {
      Expr O = pre_smooth_u8(bx, by, k);
      Expr P = water_pyr.rgb(bx, by, k);
      Expr Q = cast<int32_t>(trunc(strict_float(
          strict_float(cast<float>(P) * glow_deg) +
          strict_float(cast<float>(O) * strict_float(1.0f - glow_deg)))));
      Expr comp_u8 = select(
          glow_deg <= 0.0f || M == 0, O,
          cast<uint8_t>((Q * M + cast<int32_t>(O) * (255 - M)) >> 8));
      Expr pyr_f = cast<float>(comp_u8) * (1.0f / 255.0f);
      Expr fog_f = cast<float>(foggy_u8(bx, by, k)) * (1.0f / 255.0f);
      base_glow[k] = select(pyramid_valid, pyr_f, fog_f);
    }

    Expr moist_w = moisturizing::weight(base_glow[0], base_glow[2]);
    Expr coarse_luma = moisturizing::luma(
        cast<float>(coarse_low.blurred(bx, by, 0)) * (1.0f / 255.0f),
        cast<float>(coarse_low.blurred(bx, by, 1)) * (1.0f / 255.0f),
        cast<float>(coarse_low.blurred(bx, by, 2)) * (1.0f / 255.0f));
    Expr cur_luma = moisturizing::luma(base_glow[0], base_glow[1], base_glow[2]);
    const auto &curves_tbl = pixcake_detail::beauty_curves_lut();
    Expr c_mix =
        min(1.0f, max(0.0f, cur_luma + 2.0f * (1.0f - coarse_luma) - 1.0f));
    Expr u_mix = (c_mix + cur_luma) * 0.5f;
    Expr s_mix = pixcake_detail::curve_lut_row_norm(curves_tbl, 3, u_mix);
    Expr moist_mix = select(moist_w > 0.0f, 1.0f - s_mix, 0.0f);
    Expr beauty_luma = clamp(cur_luma + (1.0f - cur_luma) * 0.08f, 0.0f, 1.0f);
    Tuple hydrated = moisturizing::process(
        base_glow[0], base_glow[1], base_glow[2], Expr(1.0f), moist_w,
        moist_mix, beauty_luma, glow_deg * 0.28f, all_skin);

    Expr hyd_ch = select(c == 0, hydrated[0], c == 1, hydrated[1], hydrated[2]);
    water_u8(x, y, c) = select(
        glow_deg > 0.0f && all_skin_u8 > 0, byte_from_unit(hyd_ch),
        pre_smooth_u8(bx, by, clamp(c, 0, 2)));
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
    // 1) Separate low-freq base tone (fine_c) from micro-pore detail (deoiled - fine_c)
    //    so skin texture stays 100% crisp.
    // 2) Align low-freq chroma/hue toward healthy global FrameDominant + wide regional
    //    skin target (and bridge body skin toward healthy face skin when present).
    // 3) Softly level low-freq luminance unevenness against the wide skin envelope.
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
    std::array<Expr, 3> body_dom_harm;
    for (int k = 0; k < 3; ++k) {
      body_dom_harm[k] = lets.bind(
          lerp(body_dom_raw[k], face_dom[k], 0.58f * fdom_conf), "du_bdh");
    }
    Expr fdom_y = lets.bind(
        0.299f * face_dom[0] + 0.587f * face_dom[1] + 0.114f * face_dom[2],
        "du_fdy");
    Expr bharm_y = lets.bind(
        0.299f * body_dom_harm[0] + 0.587f * body_dom_harm[1] +
            0.114f * body_dom_harm[2],
        "du_bhy");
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
    Expr unif_w = lets.bind(clamp(face_w + body_w, 0.0f, 1.0f), "du_uw");
    Expr is_face_ratio = lets.bind(
        select(face_w + body_w > 1e-5f,
               face_w / max(face_w + body_w, 1e-5f), 0.5f),
        "du_ifr");

    Expr t_face_y =
        lerp(lerp(ref_y, wide_y, 0.70f), fdom_y, 0.30f * fdom_conf);
    Expr t_body_y =
        lerp(lerp(ref_y, wide_y, 0.70f), bharm_y,
             0.36f * max(bdom_conf, fdom_conf));
    Expr target_y = lerp(t_body_y, t_face_y, is_face_ratio);
    Expr unified_y = lets.bind(
        base_y + clamp(target_y - base_y, -0.18f, 0.22f) * 0.68f, "du_uy");

    face_highlight::RGBA after_unif = deoiled;
    for (int k = 0; k < 3; ++k) {
      Expr face_tc = lerp(wide_c[k] - wide_y, face_dom[k] - fdom_y,
                          0.68f * fdom_conf);
      Expr body_tc = lerp(wide_c[k] - wide_y, body_dom_harm[k] - bharm_y,
                          0.72f * max(bdom_conf, fdom_conf));
      Expr target_c = lerp(body_tc, face_tc, is_face_ratio);
      Expr unified_chroma = lerp(fine_c[k] - base_y, target_c, 0.85f);
      Expr pore = deoiled[k] - fine_c[k];
      Expr unified_val = clamp(unified_y + unified_chroma + pore, 0.0f, 1.0f);
      after_unif[k] = lets.bind(
          select(unif_w > 0.0f, lerp(deoiled[k], unified_val, unif_w),
                 deoiled[k]),
          "du_au");
    }
    deoil_unif_u8(x, y, c) = lets.finish(byte_from_unit(
        select(c == 0, after_unif[0], c == 1, after_unif[1], after_unif[2])));
  }
  push_stage_3d(deoil_unif_u8, cw, ch, 3);

  // 8. Bidirectional Skin Texture: Guided RetouchTexture (< 0) & SharpnessSkin (> 0).
  Func tex_guide_u8{"u6_pb_tex_guide"};
  {
    auto guide_sampler = [&](const skin_texture::Vec2 &uv) -> skin_texture::Vec4 {
      Expr ix = bounded_coord(cast<int32_t>(floor(uv[0] + 0.5f)), cw);
      Expr iy = bounded_coord(cast<int32_t>(floor(uv[1] + 0.5f)), ch);
      Expr r = cast<float>(deoil_unif_u8(ix, iy, 0)) * (1.0f / 255.0f);
      Expr g = cast<float>(deoil_unif_u8(ix, iy, 1)) * (1.0f / 255.0f);
      Expr b = cast<float>(deoil_unif_u8(ix, iy, 2)) * (1.0f / 255.0f);
      return {r, g, b, 0.299f * r + 0.587f * g + 0.114f * b};
    };
    skin_texture::Vec4 g_vec = skin_texture::guide(
        guide_sampler, {cast<float>(x), cast<float>(y)}, Expr(0.065f),
        {Expr(1.0f), Expr(1.0f)}, 3, Expr(1.0f / 9.0f));
    tex_guide_u8(x, y, c) = byte_from_unit(
        select(c == 0, g_vec[0], c == 1, g_vec[1], c == 2, g_vec[2], g_vec[3]));
  }
  push_stage_3d(tex_guide_u8, cw, ch, 4);

  Func tex_soft_u8{"u6_pb_tex_soft"};
  {
    Expr bx = bounded_coord(x, cw), by = bounded_coord(y, ch);
    Expr face_m_u8 = in.masks_u8(bx, by, 0);
    Expr face_m = cast<float>(face_m_u8) * (1.0f / 255.0f);
    auto base_vec4 = load_rgb_f32(deoil_unif_u8, bx, by);
    auto mean_at = [&](const skin_texture::Vec2 &uv) -> skin_texture::Vec4 {
      Expr ix = bounded_coord(cast<int32_t>(floor(uv[0] + 0.5f)), cw);
      Expr iy = bounded_coord(cast<int32_t>(floor(uv[1] + 0.5f)), ch);
      return load_rgb_f32(deoil_unif_u8, ix, iy);
    };
    skin_texture::Source tex_src{
        [&](const skin_texture::Vec2 &) -> skin_texture::Vec4 { return base_vec4; },
        base_vec4, base_vec4, skin_texture::Framebuffer::Texture};
    auto guide_blur_sampler = [&](const skin_texture::Vec2 &) -> skin_texture::Vec4 {
      return {cast<float>(tex_guide_u8(bx, by, 0)) * (1.0f / 255.0f),
              cast<float>(tex_guide_u8(bx, by, 1)) * (1.0f / 255.0f),
              cast<float>(tex_guide_u8(bx, by, 2)) * (1.0f / 255.0f),
              cast<float>(tex_guide_u8(bx, by, 3)) * (1.0f / 255.0f)};
    };
    auto face_mask_sampler = [&](const skin_texture::Vec2 &) -> skin_texture::Vec4 {
      return {face_m, face_m, face_m, Expr(1.0f)};
    };
    skin_texture::ProcessUniforms tex_u{
        tex_soft_deg * 0.90f, Expr(0.0f), {Expr(0.5f), Expr(0.5f)},
        Expr(0.0f), Expr(0.08f), Expr(-0.08f)};
    skin_texture::Vec4 softened = skin_texture::process_with_mask(
        tex_src, guide_blur_sampler, mean_at, face_mask_sampler,
        {cast<float>(x), cast<float>(y)}, tex_u, skin_texture::MaskChannel::R);
    Expr sv = select(c == 0, softened[0], c == 1, softened[1], softened[2]);
    tex_soft_u8(x, y, c) = select(
        tex_soft_deg > 0.0f && face_m_u8 > 0, byte_from_unit(sv),
        deoil_unif_u8(bx, by, clamp(c, 0, 2)));
  }
  push_stage_3d(tex_soft_u8, cw, ch, 3);

  Func tex_sharp_u8{"u6_pb_tex_sharp"};
  {
    pixcake_detail::ExprLets lets;
    Expr bx = lets.bind(bounded_coord(x, cw), "ts_bx");
    Expr by = lets.bind(bounded_coord(y, ch), "ts_by");
    Expr face_m_u8 = lets.bind(in.masks_u8(bx, by, 0), "ts_mu8");
    Expr face_m = lets.bind(cast<float>(face_m_u8) * (1.0f / 255.0f), "ts_m");
    // PixCake SharpnessSkin Count468 parameters & area-normalized step.
    Expr step = lets.bind(
        clamp(sqrt(cast<float>(cw) * cast<float>(ch)) * (0.73f / 1200.0f),
              1.0f, 3.0f),
        "ts_step");
    auto sample_bilin_rgba = [&](Expr fx, Expr fy) -> skin_sharpness::RGBA {
      Expr ix = lets.bind(cast<int32_t>(floor(fx)), "ts_ix");
      Expr iy = lets.bind(cast<int32_t>(floor(fy)), "ts_iy");
      Expr tx = lets.bind(fx - floor(fx), "ts_tx");
      Expr ty = lets.bind(fy - floor(fy), "ts_ty");
      Expr x0 = lets.bind(bounded_coord(ix, cw), "ts_x0");
      Expr x1 = lets.bind(bounded_coord(ix + 1, cw), "ts_x1");
      Expr y0 = lets.bind(bounded_coord(iy, ch), "ts_y0");
      Expr y1 = lets.bind(bounded_coord(iy + 1, ch), "ts_y1");
      skin_sharpness::RGBA out;
      for (int ch_idx = 0; ch_idx < 3; ++ch_idx) {
        Expr t = lerp(cast<float>(deoil_unif_u8(x0, y0, ch_idx)),
                      cast<float>(deoil_unif_u8(x1, y0, ch_idx)), tx);
        Expr b = lerp(cast<float>(deoil_unif_u8(x0, y1, ch_idx)),
                      cast<float>(deoil_unif_u8(x1, y1, ch_idx)), tx);
        out[ch_idx] = lets.bind(lerp(t, b, ty) * (1.0f / 255.0f), "ts_s");
      }
      out[3] = Expr(1.0f);
      return out;
    };
    constexpr float dx9[9] = {0.f, -1.f, 1.f, 0.f, 0.f, 1.f, -1.f, -1.f, 1.f};
    constexpr float dy9[9] = {0.f, 0.f, 0.f, -1.f, 1.f, 1.f, -1.f, 1.f, -1.f};
    skin_sharpness::GaussSamples gauss_taps;
    gauss_taps[0] = lets.bind_array(load_rgb_f32(deoil_unif_u8, bx, by), "ts_c");
    for (int k = 1; k < 9; ++k) {
      gauss_taps[k] = sample_bilin_rgba(cast<float>(x) + dx9[k] * step,
                                        cast<float>(y) + dy9[k] * step);
    }
    skin_sharpness::RGBA gauss_blur =
        lets.bind_array(skin_sharpness::simple_gauss(gauss_taps), "ts_gb");
    skin_sharpness::RGBA sharpened = skin_sharpness::enhance(
        gauss_taps[0], gauss_taps[0], gauss_blur, face_m,
        skin_sharpness::Uniforms{tex_sharp_deg * 0.85f, Expr(0.0f), Expr(4.68f)});
    Expr sv = select(c == 0, sharpened[0], c == 1, sharpened[1], sharpened[2]);
    tex_sharp_u8(x, y, c) = lets.finish(select(
        tex_sharp_deg > 0.0f && face_m_u8 > 0, byte_from_unit(sv),
        deoil_unif_u8(bx, by, clamp(c, 0, 2))));
  }
  push_stage_3d(tex_sharp_u8, cw, ch, 3);

  // 9. SkinRetuneBrightness (SkinRetuneBrightness.frag) highlight-safe radiance.
  Func post_u8{"u6_pb_post"};
  {
    Expr bx = bounded_coord(x, cw), by = bounded_coord(y, ch);
    Expr cc = clamp(c, 0, 2);
    Expr face_m_u8 = in.masks_u8(bx, by, 0);
    Expr body_m_u8 = in.masks_u8(bx, by, 1);
    Expr pouch_m_u8 = in.masks_u8(bx, by, 2);
    Expr face_m = cast<float>(face_m_u8) * (1.0f / 255.0f);

    skin_postprocess::RGBA after_tex;
    for (int k = 0; k < 3; ++k) {
      Expr u8_k = select(face_m_u8 == 0, deoil_unif_u8(bx, by, k),
                         tex_soft_deg > 0.0f, tex_soft_u8(bx, by, k),
                         tex_sharp_deg > 0.0f, tex_sharp_u8(bx, by, k),
                         deoil_unif_u8(bx, by, k));
      after_tex[k] = cast<float>(u8_k) * (1.0f / 255.0f);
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
                       bright_deg > 0.0f) &&
                      (face_m_u8 > 0 || body_m_u8 > 0 || pouch_m_u8 > 0);
    Expr final_f =
        select(bright_deg > 0.0f && face_m_u8 > 0,
               select(c == 0, retuned[0], c == 1, retuned[1], retuned[2]),
               select(c == 0, after_tex[0], c == 1, after_tex[1], after_tex[2]));
    post_u8(x, y, c) =
        select(any_active, byte_from_unit(final_f), in.source_rgb8(bx, by, cc));
  }
  push_stage_3d(post_u8, cw, ch, 3);

  Func out_rgb{"u6_pb_out_rgb"};
  out_rgb(x, y, c) =
      post_u8(bounded_coord(x, cw), bounded_coord(y, ch), clamp(c, 0, 2));
  return portraiture_cpu::Result{water_pyr.y, water_pyr.c1, water_pyr.c2,
                                 out_rgb, stages};
}

} // namespace pixelmaster::graph::portrait

