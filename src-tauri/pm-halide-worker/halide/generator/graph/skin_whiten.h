#pragma once

#include "Halide.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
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

} // namespace pixelmaster::graph::skin_whiten
