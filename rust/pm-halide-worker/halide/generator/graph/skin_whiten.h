#pragma once

#include "Halide.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace pixelmaster::graph::skin_whiten {

// SkinAdjustV2.frag SHA-256:
// c1c8c8994a3c480925da07c8bc8e23e559ddccf901dd901651aef5c486f99ec4.
// Raw RGB atlas SHA-256:
// a0f6aaed19e2bd2aa521b7ac0269914308238182066c219c878469f0b0a5e0ad.
inline Halide::Buffer<uint8_t> load_lut(const std::filesystem::path &path) {
  constexpr int side = 512, channels = 3;
  std::vector<uint8_t> bytes(side * side * channels);
  std::ifstream file(path, std::ios::binary);
  if (!file.read(reinterpret_cast<char *>(bytes.data()), bytes.size()) ||
      file.peek() != std::ifstream::traits_type::eof() || file.bad()) {
    throw std::runtime_error("skin-whiten LUT must contain exactly 512*512*3 bytes: " +
                             path.string());
  }
  Halide::Buffer<uint8_t> atlas(side, side, channels);
  for (int y = 0; y < side; ++y) {
    for (int x = 0; x < side; ++x) {
      for (int c = 0; c < channels; ++c) {
        atlas(x, y, c) = bytes[(y * side + x) * channels + c];
      }
    }
  }
  return atlas;
}

// Referencing this Buffer in a graph embeds the bytes in the AOT module.
inline const Halide::Buffer<uint8_t> &lut() {
#ifdef PM_SKIN_WHITEN_LUT_PATH
  static const auto atlas = load_lut(PM_SKIN_WHITEN_LUT_PATH);
#else
  static const auto atlas = load_lut(std::filesystem::path(__FILE__)
      .parent_path().parent_path().parent_path() / "assets/pixcake/skin-whiten.rgb");
#endif
  return atlas;
}

inline const Halide::Buffer<uint8_t> &ruddy_lut() {
#ifdef PM_SKIN_RUDDY_LUT_PATH
  static const auto atlas = load_lut(PM_SKIN_RUDDY_LUT_PATH);
#else
  static const auto atlas = load_lut(std::filesystem::path(__FILE__)
      .parent_path().parent_path().parent_path() / "assets/pixcake/skin-ruddy.rgb");
#endif
  return atlas;
}

inline const Halide::Buffer<uint8_t> &cold_lut() {
#ifdef PM_SKIN_COLD_LUT_PATH
  static const auto atlas = load_lut(PM_SKIN_COLD_LUT_PATH);
#else
  static const auto atlas = load_lut(std::filesystem::path(__FILE__)
      .parent_path().parent_path().parent_path() / "assets/pixcake/skin-cold.rgb");
#endif
  return atlas;
}

inline const Halide::Buffer<uint8_t> &warm_lut() {
#ifdef PM_SKIN_WARM_LUT_PATH
  static const auto atlas = load_lut(PM_SKIN_WARM_LUT_PATH);
#else
  static const auto atlas = load_lut(std::filesystem::path(__FILE__)
      .parent_path().parent_path().parent_path() / "assets/pixcake/skin-warm.rgb");
#endif
  return atlas;
}

inline const Halide::Buffer<uint8_t> &tint_green_lut() {
#ifdef PM_SKIN_TINT_GREEN_LUT_PATH
  static const auto atlas = load_lut(PM_SKIN_TINT_GREEN_LUT_PATH);
#else
  static const auto atlas = load_lut(std::filesystem::path(__FILE__)
      .parent_path().parent_path().parent_path() / "assets/pixcake/skin-tint-green.rgb");
#endif
  return atlas;
}

inline const Halide::Buffer<uint8_t> &tint_magenta_lut() {
#ifdef PM_SKIN_TINT_MAGENTA_LUT_PATH
  static const auto atlas = load_lut(PM_SKIN_TINT_MAGENTA_LUT_PATH);
#else
  static const auto atlas = load_lut(std::filesystem::path(__FILE__)
      .parent_path().parent_path().parent_path() / "assets/pixcake/skin-tint-magenta.rgb");
#endif
  return atlas;
}

inline const Halide::Buffer<uint8_t> &lightness_lut() {
#ifdef PM_SKIN_LIGHTNESS_LUT_PATH
  static const auto atlas = load_lut(PM_SKIN_LIGHTNESS_LUT_PATH);
#else
  static const auto atlas = load_lut(std::filesystem::path(__FILE__)
      .parent_path().parent_path().parent_path() / "assets/pixcake/skin-lightness.rgb");
#endif
  return atlas;
}

inline const Halide::Buffer<uint8_t> &lip_luma_neg_lut() {
#ifdef PM_LIP_LUMA_NEG_LUT_PATH
  static const auto atlas = load_lut(PM_LIP_LUMA_NEG_LUT_PATH);
#else
  static const auto atlas = load_lut(std::filesystem::path(__FILE__)
      .parent_path().parent_path().parent_path() / "assets/pixcake/lip-luma-neg.rgb");
#endif
  return atlas;
}

inline const Halide::Buffer<uint8_t> &lip_luma_pos_lut() {
#ifdef PM_LIP_LUMA_POS_LUT_PATH
  static const auto atlas = load_lut(PM_LIP_LUMA_POS_LUT_PATH);
#else
  static const auto atlas = load_lut(std::filesystem::path(__FILE__)
      .parent_path().parent_path().parent_path() / "assets/pixcake/lip-luma-pos.rgb");
#endif
  return atlas;
}

inline const Halide::Buffer<uint8_t> &lip_sat_neg_lut() {
#ifdef PM_LIP_SAT_NEG_LUT_PATH
  static const auto atlas = load_lut(PM_LIP_SAT_NEG_LUT_PATH);
#else
  static const auto atlas = load_lut(std::filesystem::path(__FILE__)
      .parent_path().parent_path().parent_path() / "assets/pixcake/lip-sat-neg.rgb");
#endif
  return atlas;
}

inline const Halide::Buffer<uint8_t> &lip_sat_pos_lut() {
#ifdef PM_LIP_SAT_POS_LUT_PATH
  static const auto atlas = load_lut(PM_LIP_SAT_POS_LUT_PATH);
#else
  static const auto atlas = load_lut(std::filesystem::path(__FILE__)
      .parent_path().parent_path().parent_path() / "assets/pixcake/lip-sat-pos.rgb");
#endif
  return atlas;
}

inline const Halide::Buffer<uint8_t> &eye_luma_neg_lut() {
#ifdef PM_EYE_LUMA_NEG_LUT_PATH
  static const auto atlas = load_lut(PM_EYE_LUMA_NEG_LUT_PATH);
#else
  static const auto atlas = load_lut(std::filesystem::path(__FILE__)
      .parent_path().parent_path().parent_path() / "assets/pixcake/eye-luma-neg.rgb");
#endif
  return atlas;
}

inline const Halide::Buffer<uint8_t> &eye_luma_pos_lut() {
#ifdef PM_EYE_LUMA_POS_LUT_PATH
  static const auto atlas = load_lut(PM_EYE_LUMA_POS_LUT_PATH);
#else
  static const auto atlas = load_lut(std::filesystem::path(__FILE__)
      .parent_path().parent_path().parent_path() / "assets/pixcake/eye-luma-pos.rgb");
#endif
  return atlas;
}

inline const Halide::Buffer<uint8_t> &eye_sat_neg_lut() {
#ifdef PM_EYE_SAT_NEG_LUT_PATH
  static const auto atlas = load_lut(PM_EYE_SAT_NEG_LUT_PATH);
#else
  static const auto atlas = load_lut(std::filesystem::path(__FILE__)
      .parent_path().parent_path().parent_path() / "assets/pixcake/eye-sat-neg.rgb");
#endif
  return atlas;
}

inline const Halide::Buffer<uint8_t> &eye_sat_pos_lut() {
#ifdef PM_EYE_SAT_POS_LUT_PATH
  static const auto atlas = load_lut(PM_EYE_SAT_POS_LUT_PATH);
#else
  static const auto atlas = load_lut(std::filesystem::path(__FILE__)
      .parent_path().parent_path().parent_path() / "assets/pixcake/eye-sat-pos.rgb");
#endif
  return atlas;
}

inline const Halide::Buffer<uint8_t> &eyeshadow_lut() {
#ifdef PM_EYESHADOW_LUT_PATH
  static const auto atlas = load_lut(PM_EYESHADOW_LUT_PATH);
#else
  static const auto atlas = load_lut(std::filesystem::path(__FILE__)
      .parent_path().parent_path().parent_path() / "assets/pixcake/eyeshadow-lut.rgb");
#endif
  return atlas;
}

inline const Halide::Buffer<uint8_t> &eyebrow_lut() {
#ifdef PM_EYEBROW_LUT_PATH
  static const auto atlas = load_lut(PM_EYEBROW_LUT_PATH);
#else
  static const auto atlas = load_lut(std::filesystem::path(__FILE__)
      .parent_path().parent_path().parent_path() / "assets/pixcake/eyebrow-lut.rgb");
#endif
  return atlas;
}

namespace detail {

template <class Atlas>
inline Halide::Expr lookup(const Atlas &atlas, Halide::Expr red,
                           Halide::Expr green, Halide::Expr blue,
                           Halide::Expr channel) {
  using namespace Halide;
  Expr z = blue * 63.0f;
  auto plane = [&](Expr slice) {
    Expr index = cast<int32_t>(slice);
    // Normalized GL coordinates * 512 - 0.5 cancel the shader's half texel.
    Expr px = clamp((index % 8) * 64 + red * 63.0f, 0.0f, 511.0f);
    Expr py = clamp((index / 8) * 64 + green * 63.0f, 0.0f, 511.0f);
    Expr x = cast<int32_t>(floor(px)), y = cast<int32_t>(floor(py));
    Expr x1 = min(x + 1, 511), y1 = min(y + 1, 511);
    auto sample = [&](Expr xx, Expr yy) {
      return cast<float>(atlas(xx, yy, channel)) / 255.0f;
    };
    return lerp(lerp(sample(x, y), sample(x1, y), px - x),
                lerp(sample(x, y1), sample(x1, y1), px - x), py - y);
  };
  return lerp(plane(floor(z)), plane(ceil(z)), z - floor(z));
}

} // namespace detail

// RGB is normalized sRGB; channel is 0..2. Func atlases contain byte values.
inline Halide::Expr lookup(const Halide::Func &atlas, Halide::Expr red,
                           Halide::Expr green, Halide::Expr blue,
                           Halide::Expr channel) {
  return detail::lookup(atlas, red, green, blue, channel);
}

inline Halide::Expr lookup(const Halide::Buffer<uint8_t> &atlas,
                           Halide::Expr red, Halide::Expr green,
                           Halide::Expr blue, Halide::Expr channel) {
  if (atlas.dimensions() != 3 || atlas.dim(0).min() != 0 ||
      atlas.dim(1).min() != 0 || atlas.dim(2).min() != 0 ||
      atlas.dim(0).extent() != 512 || atlas.dim(1).extent() != 512 ||
      atlas.dim(2).extent() != 3 || atlas.dim(0).stride() != 1 ||
      atlas.dim(1).stride() != 512 || atlas.dim(2).stride() != 512 * 512) {
    throw std::runtime_error("skin-whiten LUT must be planar, zero-based 512x512x3");
  }
  return detail::lookup(atlas, red, green, blue, channel);
}

namespace detail {

// Packing directions into channels saves one device constant binding per signed control.
inline Halide::Buffer<uint8_t> pack_direction_luts(
    const Halide::Buffer<uint8_t> &negative, const Halide::Buffer<uint8_t> &positive) {
  // Reuse the existing full shape/stride validation before copying the source planes.
  (void)skin_whiten::lookup(negative, 0.0f, 0.0f, 0.0f, 0);
  (void)skin_whiten::lookup(positive, 0.0f, 0.0f, 0.0f, 0);
  Halide::Buffer<uint8_t> packed(512, 512, 6);
  for (int c = 0; c != 3; ++c) {
    for (int y = 0; y != 512; ++y) {
      for (int x = 0; x != 512; ++x) {
        packed(x, y, c) = negative(x, y, c);
        packed(x, y, c + 3) = positive(x, y, c);
      }
    }
  }
  return packed;
}

} // namespace detail

inline const Halide::Buffer<uint8_t> &temperature_lut() {
  static const auto atlas = detail::pack_direction_luts(cold_lut(), warm_lut());
  return atlas;
}

inline const Halide::Buffer<uint8_t> &tint_lut() {
  static const auto atlas = detail::pack_direction_luts(tint_green_lut(), tint_magenta_lut());
  return atlas;
}

inline const Halide::Buffer<uint8_t> &lip_luma_lut() {
  static const auto atlas = detail::pack_direction_luts(lip_luma_neg_lut(), lip_luma_pos_lut());
  return atlas;
}

inline const Halide::Buffer<uint8_t> &lip_sat_lut() {
  static const auto atlas = detail::pack_direction_luts(lip_sat_neg_lut(), lip_sat_pos_lut());
  return atlas;
}

inline const Halide::Buffer<uint8_t> &eye_luma_lut() {
  static const auto atlas = detail::pack_direction_luts(eye_luma_neg_lut(), eye_luma_pos_lut());
  return atlas;
}

inline const Halide::Buffer<uint8_t> &eye_sat_lut() {
  static const auto atlas = detail::pack_direction_luts(eye_sat_neg_lut(), eye_sat_pos_lut());
  return atlas;
}

// SKIN_WHITEN and SKIN_RUDDY share this operation; the caller owns alpha and color conversion.
template <class Atlas>
inline Halide::Expr apply(const Atlas &atlas, Halide::Expr red,
                          Halide::Expr green, Halide::Expr blue,
                          Halide::Expr channel, Halide::Expr mask,
                          Halide::Expr amount) {
  using namespace Halide;
  Expr source = select(channel == 0, red, channel == 1, green, blue);
  Expr alpha = mask * amount;
  return select(alpha > 0.001f,
                lerp(source, lookup(atlas, red, green, blue, channel), alpha),
                source);
}

namespace detail {

inline std::array<std::filesystem::path, 8> skin_tone_preset_paths() {
  const auto base = std::filesystem::path(__FILE__)
                        .parent_path().parent_path().parent_path() /
                    "assets/portrait";
  return {
#ifdef PM_SKIN_TONE_PRESET_1_LUT_PATH
      std::filesystem::path(PM_SKIN_TONE_PRESET_1_LUT_PATH),
#else
      base / "skin-tone-preset-1.rgb",
#endif
#ifdef PM_SKIN_TONE_PRESET_2_LUT_PATH
      std::filesystem::path(PM_SKIN_TONE_PRESET_2_LUT_PATH),
#else
      base / "skin-tone-preset-2.rgb",
#endif
#ifdef PM_SKIN_TONE_PRESET_3_LUT_PATH
      std::filesystem::path(PM_SKIN_TONE_PRESET_3_LUT_PATH),
#else
      base / "skin-tone-preset-3.rgb",
#endif
#ifdef PM_SKIN_TONE_PRESET_4_LUT_PATH
      std::filesystem::path(PM_SKIN_TONE_PRESET_4_LUT_PATH),
#else
      base / "skin-tone-preset-4.rgb",
#endif
#ifdef PM_SKIN_TONE_PRESET_5_LUT_PATH
      std::filesystem::path(PM_SKIN_TONE_PRESET_5_LUT_PATH),
#else
      base / "skin-tone-preset-5.rgb",
#endif
#ifdef PM_SKIN_TONE_PRESET_6_LUT_PATH
      std::filesystem::path(PM_SKIN_TONE_PRESET_6_LUT_PATH),
#else
      base / "skin-tone-preset-6.rgb",
#endif
#ifdef PM_SKIN_TONE_PRESET_7_LUT_PATH
      std::filesystem::path(PM_SKIN_TONE_PRESET_7_LUT_PATH),
#else
      base / "skin-tone-preset-7.rgb",
#endif
#ifdef PM_SKIN_TONE_PRESET_8_LUT_PATH
      std::filesystem::path(PM_SKIN_TONE_PRESET_8_LUT_PATH),
#else
      base / "skin-tone-preset-8.rgb",
#endif
  };
}

// Pack all 8 portrait skin-tone 3D LUTs into a single 33^3x24 buffer (~842 KB)
// so AOT object size and device buffer bindings remain well inside budget.
inline Halide::Buffer<uint8_t> load_packed_skin_tone_presets() {
  constexpr int kGrid = 33;
  const auto paths = skin_tone_preset_paths();
  Halide::Buffer<uint8_t> packed(kGrid, kGrid * kGrid, 24, "skin_tone_presets_33");
  for (int preset = 0; preset < 8; ++preset) {
    const auto lut64 = load_lut(paths[static_cast<size_t>(preset)]);
    auto sample64 = [&](int r, int g, int b, int c) -> float {
      const int tx = (b % 8) * 64 + r;
      const int ty = (b / 8) * 64 + g;
      return static_cast<float>(lut64(tx, ty, c));
    };
    for (int bi = 0; bi < kGrid; ++bi) {
      const float bf = static_cast<float>(bi) * (63.0f / 32.0f);
      const int b0 = std::clamp(static_cast<int>(std::floor(bf)), 0, 63);
      const int b1 = std::min(b0 + 1, 63);
      const float fb = bf - static_cast<float>(b0);
      for (int gi = 0; gi < kGrid; ++gi) {
        const float gf = static_cast<float>(gi) * (63.0f / 32.0f);
        const int g0 = std::clamp(static_cast<int>(std::floor(gf)), 0, 63);
        const int g1 = std::min(g0 + 1, 63);
        const float fg = gf - static_cast<float>(g0);
        const int row = bi * kGrid + gi;
        for (int ri = 0; ri < kGrid; ++ri) {
          const float rf = static_cast<float>(ri) * (63.0f / 32.0f);
          const int r0 = std::clamp(static_cast<int>(std::floor(rf)), 0, 63);
          const int r1 = std::min(r0 + 1, 63);
          const float fr = rf - static_cast<float>(r0);
          for (int c = 0; c < 3; ++c) {
            const float c000 = sample64(r0, g0, b0, c);
            const float c100 = sample64(r1, g0, b0, c);
            const float c010 = sample64(r0, g1, b0, c);
            const float c110 = sample64(r1, g1, b0, c);
            const float c001 = sample64(r0, g0, b1, c);
            const float c101 = sample64(r1, g0, b1, c);
            const float c011 = sample64(r0, g1, b1, c);
            const float c111 = sample64(r1, g1, b1, c);
            const float c00 = c000 + (c100 - c000) * fr;
            const float c10 = c010 + (c110 - c010) * fr;
            const float c01 = c001 + (c101 - c001) * fr;
            const float c11 = c011 + (c111 - c011) * fr;
            const float c0 = c00 + (c10 - c00) * fg;
            const float c1 = c01 + (c11 - c01) * fg;
            const float v = c0 + (c1 - c0) * fb;
            packed(ri, row, preset * 3 + c) =
                static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(v)), 0, 255));
          }
        }
      }
    }
  }
  return packed;
}

inline Halide::Buffer<uint8_t> load_portrait_contour_atlas(
    const std::filesystem::path &path) {
  constexpr int side = 128, channels = 8;
  std::vector<uint8_t> bytes(side * side * channels);
  std::ifstream file(path, std::ios::binary);
  if (!file.read(reinterpret_cast<char *>(bytes.data()), bytes.size()) ||
      file.peek() != std::ifstream::traits_type::eof() || file.bad()) {
    throw std::runtime_error("portrait contour atlas must contain 128*128*8 bytes: " +
                             path.string());
  }
  Halide::Buffer<uint8_t> atlas(side, side, channels, "portrait_contour_atlas");
  for (int y = 0; y < side; ++y) {
    for (int x = 0; x < side; ++x) {
      for (int c = 0; c < channels; ++c) {
        atlas(x, y, c) = bytes[(y * side + x) * channels + c];
      }
    }
  }
  return atlas;
}

} // namespace detail

inline const Halide::Buffer<uint8_t> &skin_tone_presets_lut() {
  static const auto atlas = detail::load_packed_skin_tone_presets();
  return atlas;
}

// Trilinear lookup into packed 8-preset 33^3 skin-tone LUT (preset_idx in 0..7).
inline Halide::Expr lookup_skin_tone_preset(Halide::Expr red, Halide::Expr green,
                                            Halide::Expr blue, Halide::Expr channel,
                                            Halide::Expr preset_idx) {
  using namespace Halide;
  const auto &atlas = skin_tone_presets_lut();
  Expr ch_slot = clamp(preset_idx, 0, 7) * 3 + clamp(channel, 0, 2);
  Expr rx = clamp(red, 0.0f, 1.0f) * 32.0f;
  Expr gx = clamp(green, 0.0f, 1.0f) * 32.0f;
  Expr bx = clamp(blue, 0.0f, 1.0f) * 32.0f;
  Expr r0 = clamp(cast<int32_t>(floor(rx)), 0, 32);
  Expr g0 = clamp(cast<int32_t>(floor(gx)), 0, 32);
  Expr b0 = clamp(cast<int32_t>(floor(bx)), 0, 32);
  Expr r1 = min(r0 + 1, 32);
  Expr g1 = min(g0 + 1, 32);
  Expr b1 = min(b0 + 1, 32);
  Expr fr = rx - cast<float>(r0);
  Expr fg = gx - cast<float>(g0);
  Expr fb = bx - cast<float>(b0);
  Expr row00 = b0 * 33 + g0;
  Expr row01 = b0 * 33 + g1;
  Expr row10 = b1 * 33 + g0;
  Expr row11 = b1 * 33 + g1;
  auto at = [&](Expr rr, Expr row) {
    return cast<float>(atlas(rr, row, ch_slot)) * (1.0f / 255.0f);
  };
  Expr c00 = lerp(at(r0, row00), at(r1, row00), fr);
  Expr c01 = lerp(at(r0, row01), at(r1, row01), fr);
  Expr c10 = lerp(at(r0, row10), at(r1, row10), fr);
  Expr c11 = lerp(at(r0, row11), at(r1, row11), fr);
  return lerp(lerp(c00, c01, fg), lerp(c10, c11, fg), fb);
}

// Packed 128x128x8 anatomical contour & eye-makeup atlas:
//   0: face highlight SoftLight luma (neutral 128)
//   1: face shadow SoftLight luma (neutral 128)
//   2: left eye makeup mask
//   3: right eye makeup mask
//   4/5: left eye stereo SoftLight luma / alpha
//   6/7: right eye stereo SoftLight luma / alpha
inline const Halide::Buffer<uint8_t> &portrait_contour_atlas() {
#ifdef PM_PORTRAIT_CONTOUR_ATLAS_PATH
  static const auto atlas =
      detail::load_portrait_contour_atlas(PM_PORTRAIT_CONTOUR_ATLAS_PATH);
#else
  static const auto atlas = detail::load_portrait_contour_atlas(
      std::filesystem::path(__FILE__).parent_path().parent_path().parent_path() /
      "assets/portrait/portrait-contour-maps.bin");
#endif
  return atlas;
}

inline Halide::Expr sample_contour_atlas(Halide::Expr u, Halide::Expr v,
                                         int channel, float exterior_val) {
  using namespace Halide;
  const auto &atlas = portrait_contour_atlas();
  Expr in_bounds = u >= 0.0f && u <= 1.0f && v >= 0.0f && v <= 1.0f;
  Expr px = clamp(u * 127.0f, 0.0f, 127.0f);
  Expr py = clamp(v * 127.0f, 0.0f, 127.0f);
  Expr x0 = clamp(cast<int32_t>(floor(px)), 0, 127);
  Expr y0 = clamp(cast<int32_t>(floor(py)), 0, 127);
  Expr x1 = min(x0 + 1, 127);
  Expr y1 = min(y0 + 1, 127);
  Expr fx = px - cast<float>(x0);
  Expr fy = py - cast<float>(y0);
  auto at = [&](Expr xx, Expr yy) {
    return cast<float>(atlas(xx, yy, channel)) * (1.0f / 255.0f);
  };
  Expr sampled = lerp(lerp(at(x0, y0), at(x1, y0), fx),
                      lerp(at(x0, y1), at(x1, y1), fx), fy);
  return select(in_bounds, sampled, Expr(exterior_val));
}

} // namespace pixelmaster::graph::skin_whiten
