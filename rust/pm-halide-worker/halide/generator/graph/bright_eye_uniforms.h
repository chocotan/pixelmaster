#pragma once

#include "bright_eye_controls.h"
#include <cstdint>

namespace pixelmaster::graph::bright_eye_uniforms {

struct ScalarUniforms {
  float alpha, white, other, highlight, sat;
  float sharp_alpha, sharp_threshold, sharp_factor;
  std::array<float, 2> normalizedSharpStep;
};

// Selected config, PE 509d2293...c96b84: calls 0x143d3227b/323d5, pair MULPS 0x143d32aa7.
// Supplied parents are already resolved; raw degrees 0/4 are not consumed. No draw eligibility here.
inline std::array<ScalarUniforms, 2> prepare_selected_uniforms_nearest_even(
    const bright_eye_controls::Degrees &degrees, bright_eye_controls::ParentAlphas parents,
    int32_t width, int32_t height) {
  using namespace bright_eye_controls::detail;
  profile();
  if (width <= 0 || height <= 0)
    throw std::invalid_argument("BrightEye uniforms require positive signed-I32 output dimensions");
  // Uploader 0x14573c97b/ca44 reads R+200/+204, separately from orthographic R+208/+20c.
  const float width_f = f32(static_cast<float>(width)), height_f = f32(static_cast<float>(height));
  const std::array<float, 2> step{f32(8.0f / width_f), f32(8.0f / height_f)};
  // Parser CVTSI2SS then DIVSS /255 or MULSS by original F32 .01; preserve each stage.
  const float threshold = f32(f32(static_cast<float>(13)) / 255.0f);
  const float count = f32(f32(static_cast<float>(211)) * 0x1.47ae14p-7f);
  std::array<ScalarUniforms, 2> result{};
  for (size_t eye = 0; eye < result.size(); ++eye) {
    const size_t child = 4 * eye + 1;
    const float white = finite(degrees[child]), other = finite(degrees[child + 1]);
    const float high = finite(degrees[child + 2]);
    result[eye] = {finite(parents[eye]), white, other,
        finite(f32(high * 0x1.ca3d7p+0f)), 0x1.051eb8p-1f,
        finite(f32(other * 0x1.51eb86p-1f)), threshold, count, step};
  }
  return result;
}

} // namespace pixelmaster::graph::bright_eye_uniforms
