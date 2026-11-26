#pragma once

#include <array>
#include <cfenv>
#include <cfloat>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#if defined(__SSE2__) || defined(_M_X64)
#include <xmmintrin.h>
#endif
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0)
#error "BrightEye controls require strict IEEE arithmetic, without fast-math"
#endif

namespace pixelmaster::graph::bright_eye_controls {

using Degrees = std::array<float, 8>;
using OptionalDegrees = std::array<std::optional<float>, 8>;
using ParentAlphas = std::array<float, 2>; // left, right
struct FactorMetadata { float left_backlight, right_backlight, blur; };

namespace detail {
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 && FLT_EVAL_METHOD == 0,
              "BrightEye controls require IEEE binary32 evaluation");
inline void profile() {
  // shortcut: original runtime FP state is unobserved; qualify only SSE2 RNE without FTZ/DAZ.
#if defined(__SSE2__) || defined(_M_X64)
  if (std::fegetround() != FE_TONEAREST ||
      (_mm_getcsr() & (_MM_ROUND_MASK | (1u << 15) | (1u << 6))) != _MM_ROUND_NEAREST)
    throw std::invalid_argument("BrightEye controls require nearest-even without FTZ/DAZ");
#else
  throw std::invalid_argument("BrightEye controls FP profile is unsupported on this host");
#endif
}
inline float f32(float value) { volatile float rounded = value; return rounded; }
inline float finite(float value) {
  if (!std::isfinite(value)) throw std::invalid_argument("BrightEye controls require finite consumed scalars/products");
  return value;
}
} // namespace detail

// Selected BrightEye effect only: flags 8034..8041 map to lanes 0..7; all four demographic factors are 1.
// PE 509d2293...c96b84, query 0x143dcfab0, builder 0x14575c390. No UI default or metadata producer.
inline Degrees build_selected_degrees_nearest_even(const OptionalDegrees &face, const OptionalDegrees &global) {
  detail::profile();
  using detail::f32;
  // ControlContent defaults (0x3f4ccccc, not float .8); all eight overwrite initial DefaultDegreeList zeros.
  constexpr Degrees defaults{1.0f, 0x1.999998p-1f, 1.0f, 0x1.999998p-1f,
                            1.0f, 0x1.999998p-1f, 0x1.999998p-1f, 0x1.999998p-1f};
  Degrees degrees{};
  for (size_t i = 0; i < degrees.size(); ++i) {
    float value = detail::finite(face[i] ? *face[i] : global[i] ? *global[i] : defaults[i]);
    if (value >= 0.0f && value <= 1.0f) {
      const float offset = f32(value - 0.0f), width = f32(1.0f - 0.0f);
      const float fraction = f32(offset / width), span = f32(1.0f - 0.0f);
      value = f32(f32(span * fraction) + 0.0f); // ADDSS canonicalizes in-range -0 to +0.
    }
    degrees[i] = value; // finite multiply-by-1 or zero-skip demographic branches are bit equivalent.
  }
  return degrees;
}

// Fresh selected config: parser 0x145757133/2e5 writes left key 1/right key 2 (NOT key 0), factor 1;
// 0x145757495/585 writes shared blur key 3, factor .7. Parent 0x143ad5830 visits keys in order.
// Supplied scalars only; no face layout, shelter lookup, draw eligibility, opacity, or production adapter.
inline ParentAlphas selected_parent_alphas_nearest_even(const Degrees &degrees, FactorMetadata metadata,
    ParentAlphas shelter, bool extra_mask_enabled, bool force_use_shelter) {
  detail::profile();
  using detail::f32;
  using detail::finite;
  finite(metadata.left_backlight); finite(metadata.right_backlight); finite(metadata.blur);
  const ParentAlphas backlight{metadata.left_backlight, metadata.right_backlight};
  ParentAlphas alpha{finite(degrees[0]), finite(degrees[4])};
  for (size_t eye = 0; eye < alpha.size(); ++eye) {
    if (backlight[eye] < 1.0f)
      alpha[eye] = finite(f32(alpha[eye] * finite(f32(1.0f * backlight[eye]))));
    if (metadata.blur < 1.0f)
      alpha[eye] = finite(f32(alpha[eye] * finite(f32(0.7f * metadata.blur))));
    // render 0x143d31fa7..0x143d31ffe; bypassed shelter scalars are not consumed or validated.
    if (!extra_mask_enabled || force_use_shelter)
      alpha[eye] = finite(f32(alpha[eye] * finite(shelter[eye])));
  }
  return alpha;
}

} // namespace pixelmaster::graph::bright_eye_controls
