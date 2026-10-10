#pragma once

#include "common.h"

#include <array>
#include <cstdint>

namespace pixelmaster::graph::composition {

inline constexpr uint32_t kGrainSeed = 0x68bc21ebu;

inline Halide::Expr grain_hash(Halide::Expr pixel_x, Halide::Expr pixel_y) {
  using namespace Halide;

  Expr hash = cast<uint32_t>(pixel_x) * Expr(uint32_t{0x9e3779b1u}) ^
              cast<uint32_t>(pixel_y) * Expr(uint32_t{0x85ebca77u}) ^
              Expr(kGrainSeed);
  hash = (hash ^ (hash >> 16)) * Expr(uint32_t{0x7feb352du});
  hash = (hash ^ (hash >> 15)) * Expr(uint32_t{0x846ca68bu});
  hash = hash ^ (hash >> 16);
  return cast<float>(hash & 0x00ffffffu) / 16777215.0f;
}

inline Halide::Expr grain_value_noise(Halide::Expr global_x,
                                      Halide::Expr global_y,
                                      Halide::Expr grain_size) {
  using namespace Halide;

  Expr pixel_x = floor(global_x);
  Expr pixel_y = floor(global_y);
  Expr independent = grain_hash(pixel_x, pixel_y);
  Expr coarse_x = pixel_x / grain_size;
  Expr coarse_y = pixel_y / grain_size;
  Expr cell_x = floor(coarse_x);
  Expr cell_y = floor(coarse_y);
  Expr fraction_x = smooth_unit(coarse_x - cell_x);
  Expr fraction_y = smooth_unit(coarse_y - cell_y);
  Expr top = lerp(grain_hash(cell_x, cell_y), grain_hash(cell_x + 1.0f, cell_y),
                  fraction_x);
  Expr bottom = lerp(grain_hash(cell_x, cell_y + 1.0f),
                     grain_hash(cell_x + 1.0f, cell_y + 1.0f), fraction_x);
  Expr correlated = lerp(top, bottom, fraction_y);
  return select(grain_size > 1.0f, correlated, independent);
}

template <typename ParameterReader>
inline Halide::Expr vignette_gain(Halide::Expr global_x, Halide::Expr global_y,
                                  Halide::Expr canvas_width,
                                  Halide::Expr canvas_height,
                                  const ParameterReader &parameter) {
  using namespace Halide;

  Expr amount =
      clamp(parameter(pixelmaster::graph::kVignette) / 100.0f, -1.0f, 1.0f);
  Expr safe_width = max(cast<float>(canvas_width), 1.0f);
  Expr safe_height = max(cast<float>(canvas_height), 1.0f);
  Expr normalized_x = (global_x / safe_width - 0.5f) * 2.0f;
  Expr normalized_y = (global_y / safe_height - 0.5f) * 2.0f;
  Expr radius_squared =
      normalized_x * normalized_x * 1.44f + normalized_y * normalized_y;
  Expr midpoint =
      0.15f +
      clamp(parameter(pixelmaster::graph::kVignetteMid) / 100.0f, 0.0f, 1.0f) *
          0.65f;
  Expr start_squared = midpoint * midpoint;
  constexpr float end_squared = 1.45f * 1.45f;
  Expr edge_weight = smooth_unit((radius_squared - start_squared) /
                                 max(end_squared - start_squared, 1e-6f));
  Expr active_gain = 1.0f + amount * edge_weight * 0.70f;
  return select(abs(amount) > 1e-6f, active_gain, 1.0f);
}

template <typename ParameterReader>
inline Halide::Expr grain_offset(Halide::Expr global_x, Halide::Expr global_y,
                                 Halide::Expr vignetted_luma,
                                 const ParameterReader &parameter) {
  using namespace Halide;

  Expr amount =
      clamp(parameter(pixelmaster::graph::kGrainAmount) / 100.0f, 0.0f, 1.0f);
  Expr size = clamp(parameter(pixelmaster::graph::kGrainSize), 0.2f, 4.0f);
  Expr noise = grain_value_noise(global_x, global_y, size) - 0.5f;
  Expr active_offset = noise * amount * 0.35f *
                       (1.0f - clamp(vignetted_luma, 0.0f, 1.0f) * 0.60f);
  return select(amount > 1e-6f, active_offset, 0.0f);
}

inline Halide::Expr srgb_to_linear(Halide::Expr value) {
  using namespace Halide;
  value = clamp(pixelmaster::graph::finite_or_zero(value), 0.0f, 1.0f);
  return select(value <= 0.04045f, value / 12.92f,
                pow((value + 0.055f) / 1.055f, 2.4f));
}

template <typename MetadataReader>
inline Halide::Expr
sample_inpaint_patch(const Halide::Func &bounded_atlas,
                     const Halide::Func &bounded_lookup,
                     const MetadataReader &metadata, Halide::Expr lookup_width,
                     Halide::Expr lookup_height, Halide::Expr full_x,
                     Halide::Expr full_y, Halide::Expr source_full_width,
                     Halide::Expr source_full_height, Halide::Expr channel) {
  using namespace Halide;

  Expr source_position_x = full_x + 0.5f;
  Expr source_position_y = full_y + 0.5f;
  Expr within_source = source_position_x >= 0.0f && source_position_y >= 0.0f &&
                       source_position_x < cast<float>(source_full_width) &&
                       source_position_y < cast<float>(source_full_height);
  Expr lookup_x =
      clamp(cast<int>(floor(full_x + 0.5f)), 0, max(source_full_width - 1, 0));
  Expr lookup_y =
      clamp(cast<int>(floor(full_y + 0.5f)), 0, max(source_full_height - 1, 0));
  Expr lookup_matches_source =
      lookup_width == source_full_width && lookup_height == source_full_height;
  Expr encoded_index = select(within_source && lookup_matches_source,
                              cast<int>(bounded_lookup(lookup_x, lookup_y)), 0);
  Expr patch = clamp(encoded_index - 1, 0, 15);
  Expr source_x = metadata(0, patch);
  Expr source_y = metadata(1, patch);
  Expr width = metadata(2, patch);
  Expr height = metadata(3, patch);
  Expr atlas_x = metadata(4, patch);
  Expr atlas_y = metadata(5, patch);
  Expr valid = encoded_index > 0 && width > 0 && height > 0 &&
               source_position_x >= cast<float>(source_x) &&
               source_position_y >= cast<float>(source_y) &&
               source_position_x < cast<float>(source_x + width) &&
               source_position_y < cast<float>(source_y + height);
  Expr safe_width = max(width, cast<uint32_t>(1));
  Expr safe_height = max(height, cast<uint32_t>(1));
  Expr atlas_last_x = atlas_x + safe_width - cast<uint32_t>(1);
  Expr atlas_last_y = atlas_y + safe_height - cast<uint32_t>(1);
  Expr sample_x = cast<float>(atlas_x) + full_x - cast<float>(source_x);
  Expr sample_y = cast<float>(atlas_y) + full_y - cast<float>(source_y);
  sample_x = clamp(sample_x, cast<float>(atlas_x), cast<float>(atlas_last_x));
  sample_y = clamp(sample_y, cast<float>(atlas_y), cast<float>(atlas_last_y));
  Expr x0 = cast<int>(floor(sample_x));
  Expr y0 = cast<int>(floor(sample_y));
  Expr x1 = min(x0 + 1, cast<int>(atlas_last_x));
  Expr y1 = min(y0 + 1, cast<int>(atlas_last_y));
  Expr tx = sample_x - floor(sample_x);
  Expr ty = sample_y - floor(sample_y);
  Expr atlas_channel = min(channel, 3);
  Expr top = lerp(cast<float>(bounded_atlas(x0, y0, atlas_channel)),
                  cast<float>(bounded_atlas(x1, y0, atlas_channel)), tx);
  Expr bottom = lerp(cast<float>(bounded_atlas(x0, y1, atlas_channel)),
                     cast<float>(bounded_atlas(x1, y1, atlas_channel)), tx);
  Expr normalized =
      clamp(pixelmaster::graph::finite_or_zero(lerp(top, bottom, ty) / 255.0f),
            0.0f, 1.0f);
  Expr value = select(channel == 3, normalized, srgb_to_linear(normalized));
  return select(valid, value, 0.0f);
}

// Adapted from LightCraft color/perceptual.rs and pipeline/colorops.rs (MIT),
// commit b70ae1741e8236757377ca85eecaafb8788a82ab.
// Copyright (c) 2026 ArtCraft Team and the LightCraft contributors.
// See docs/third-party/lightcraft-LICENSE-MIT.txt. Matrices compose the upstream
// Rec.2020 working space with PixelMaster's linear sRGB boundary.
inline std::array<Halide::Expr, 3> lightcraft_lab(Halide::Expr r,
                                                Halide::Expr g,
                                                Halide::Expr b) {
  using namespace Halide;
  auto cbrt_signed = [](Expr v) {
    return select(v < 0.0f, -1.0f, 1.0f) * pow(abs(v), 1.0f / 3.0f);
  };
  Expr l = cbrt_signed(0.4121764600f*r + 0.5362739563f*g + 0.05144037306f*b);
  Expr m = cbrt_signed(0.2119092047f*r + 0.6807178855f*g + 0.1073998436f*b);
  Expr s = cbrt_signed(0.08834481239f*r + 0.2818539739f*g + 0.6302809119f*b);
  return {0.2104542553f*l + 0.7936177850f*m - 0.004072046839f*s,
          1.977998495f*l - 2.428592205f*m + 0.4505937099f*s,
          0.02590403706f*l + 0.7827717662f*m - 0.8086757660f*s};
}

inline std::array<Halide::Expr, 3> lightcraft_rgb(Halide::Expr l,
                                                Halide::Expr a,
                                                Halide::Expr b) {
  using namespace Halide;
  auto cube = [](Expr v) { return v*v*v; };
  Expr x = cube(l + 0.3963377774f*a + 0.2158037573f*b);
  Expr y = cube(l - 0.1055613458f*a - 0.06385417283f*b);
  Expr z = cube(l - 0.08948418498f*a - 1.291485548f*b);
  return {4.077186584f*x - 3.307622433f*y + 0.2308591902f*z,
          -1.268576503f*x + 2.609687090f*y - 0.3411557376f*z,
          -0.004196542781f*x - 0.7033996582f*y + 1.706796050f*z};
}

inline Halide::Expr lightcraft_wrap(Halide::Expr angle) {
  using namespace Halide;
  constexpr float pi = 3.14159265358979323846f;
  return angle - floor((angle + pi) / (2.0f*pi)) * (2.0f*pi);
}

template <typename ParameterReader>
inline std::array<Halide::Expr, 3> lightcraft_color_lab(
    Halide::Expr l, Halide::Expr a, Halide::Expr b,
    const ParameterReader &parameter) {
  using namespace Halide;
  constexpr float pi = 3.14159265358979323846f;
  constexpr float hues[8] = {0.5101099610f, 0.9210542440f, 1.916153312f,
      2.487289429f, -2.883094788f, -1.678377032f, -1.155968547f, -0.2840927839f};
  Expr chroma = sqrt(a*a + b*b);
  Expr hue = atan2(b, a);
  Expr dh = 0.0f, ds = 0.0f, dl = 0.0f;
  Expr remaining = cast<bool>(true);
  for (int i = 0; i < 8; ++i) {
    const int next = (i+1)%8;
    Expr span = lightcraft_wrap(Expr(hues[next] - hues[i]));
    span = select(span < 0.0f, span + 2.0f*pi, span);
    Expr distance = lightcraft_wrap(hue - hues[i]);
    distance = select(distance < 0.0f, distance + 2.0f*pi, distance);
    Expr selected = remaining && distance <= span;
    Expr blend = 0.5f - 0.5f*cos(clamp(distance/span, 0.0f, 1.0f)*pi);
    auto band = [&](int control) {
      return lerp(clamp(parameter(kHslBase+i*3+control), -100.0f, 100.0f),
                  clamp(parameter(kHslBase+next*3+control), -100.0f, 100.0f), blend);
    };
    dh += select(selected, band(0)/100.0f*0.5f, 0.0f);
    ds += select(selected, band(1)/100.0f, 0.0f);
    dl += select(selected, band(2)/100.0f*0.18f, 0.0f);
    remaining = remaining && !selected;
  }
  Expr chroma_weight = min(chroma/0.12f, 1.0f);
  hue += dh*chroma_weight;
  chroma *= max(1.0f + ds, 0.0f);
  l += dl*chroma_weight*sqrt(max(l, 0.05f));
  Expr vibrance = clamp(parameter(kVibrance)/100.0f, -1.0f, 1.0f);
  Expr low = 1.0f - clamp(chroma/0.22f, 0.0f, 1.0f);
  Expr skin_distance = lightcraft_wrap(hue - 0.7826611996f)/0.35f;
  Expr skin = select(vibrance > 0.0f,
                     1.0f - 0.6f*exp(-skin_distance*skin_distance), 1.0f);
  chroma *= max(1.0f + vibrance*low*low*skin*1.2f, 0.0f);
  chroma *= max(1.0f + clamp(parameter(kSaturation)/100.0f, -1.0f, 1.0f), 0.0f);
  // Retain PixelMaster's RAW default look as a chroma multiplier.
  chroma *= select(parameter(kSourceRawDefaults) > 0.5f, 0.88f, 1.0f);
  return {l, chroma*cos(hue), chroma*sin(hue)};
}

inline Halide::Expr pack_rgba8(Halide::Expr red, Halide::Expr green,
                               Halide::Expr blue, Halide::Expr alpha) {
  using namespace Halide;

  Expr red8 = cast<uint32_t>(red * 255.0f + 0.5f);
  Expr green8 = cast<uint32_t>(green * 255.0f + 0.5f);
  Expr blue8 = cast<uint32_t>(blue * 255.0f + 0.5f);
  Expr alpha8 = cast<uint32_t>(clamp(alpha, 0.0f, 1.0f) * 255.0f + 0.5f);
  return red8 | (green8 << 8) | (blue8 << 16) | (alpha8 << 24);
}

} // namespace pixelmaster::graph::composition
