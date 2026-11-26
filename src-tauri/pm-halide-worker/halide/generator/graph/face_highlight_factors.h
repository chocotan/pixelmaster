#pragma once

#include "face_highlight_controls.h"

namespace pixelmaster::graph::face_highlight_factors {

// Selected fresh 8068 map contains only key3/FaceBlurFactor1; starts AFTER 0x143ad5670.
// Neither input is a remapper-entry value. Output is prepared E before the caller's draw gates.
// shortcut: upstream global/demographic state is opaque; compose only after that state is supplied/proved.
inline float attenuate_after_demographics_nearest_even(float post_demographic_degree, float provided_blur) {
  face_highlight_controls::detail::profile();
  if (!std::isfinite(post_demographic_degree) || !std::isfinite(provided_blur))
    throw std::invalid_argument("FaceHighlight factors require finite consumed scalars");
  if (provided_blur < 1.0f) {
    const float factor = face_highlight_controls::detail::f32(1.0f * provided_blur);
    post_demographic_degree = face_highlight_controls::detail::f32(post_demographic_degree * factor);
    if (!std::isfinite(factor) || !std::isfinite(post_demographic_degree))
      throw std::invalid_argument("FaceHighlight factors require finite consumed products");
  }
  return post_demographic_degree;
}
} // namespace pixelmaster::graph::face_highlight_factors
