#pragma once

#include "common.h"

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

template <typename ParameterReader>
inline Halide::Expr finish_color_channel(const Halide::Func &graded_rgb,
                                         const Halide::Func &editor_controls,
                                         Halide::Expr x, Halide::Expr y,
                                         Halide::Expr c,
                                         const ParameterReader &parameter) {
  using namespace Halide;

  Expr final_luma = graded_rgb(x, y, 0) * 0.2126f +
                    graded_rgb(x, y, 1) * 0.7152f +
                    graded_rgb(x, y, 2) * 0.0722f;
  Expr final_chroma =
      max(graded_rgb(x, y, 0), max(graded_rgb(x, y, 1), graded_rgb(x, y, 2))) -
      min(graded_rgb(x, y, 0), min(graded_rgb(x, y, 1), graded_rgb(x, y, 2)));
  Expr saturation =
      clamp(parameter(pixelmaster::graph::kSaturation) / 100.0f, -1.0f, 1.0f);
  Expr vibrance =
      clamp(parameter(pixelmaster::graph::kVibrance) / 100.0f, -1.0f, 1.0f);
  Expr raw_default_saturation =
      select(parameter(pixelmaster::graph::kSourceRawDefaults) > 0.5f, 0.82f,
             1.0f);
  Expr color_factor =
      raw_default_saturation *
      max(0.0f, 1.0f + saturation + vibrance * (1.0f - final_chroma));
  Expr saturated =
      select(saturation <= -0.999f, final_luma,
             final_luma + (graded_rgb(x, y, c) - final_luma) * color_factor);
  return select(
      parameter(pixelmaster::graph::kColorEditorShowMask) > 0.5f,
      editor_controls(x, y, 0),
      clamp(pixelmaster::graph::finite_or_zero(saturated), 0.0f, 1.0f));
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
