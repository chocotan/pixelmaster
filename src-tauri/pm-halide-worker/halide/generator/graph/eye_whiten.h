#pragma once

#include "Halide.h"

#include <array>
#include <stdexcept>

namespace pixelmaster::graph::eye_whiten {

using Halide::Expr;
using Color = std::array<Expr, 3>;
using Color4 = std::array<Expr, 4>;

// Supplied-operand inner loops only; channel storage order is unknown.
// Contract for floating-point functions: round-to-nearest-even float32 arithmetic.
// CPU callers must supply nearest-even MXCSR; GPU callers use StrictFloat and
// must support Float64 (OpenCL targets additionally require CLDoubles).
// Arithmetic F32 steps narrow an F64 result to prevent driver FMA contraction.
// Float-to-int operands must be finite and in [-2^31, 2^31); no other semantics
// are assigned. Field exp uses separately qualified platform math. No warp,
// producer, full-effect ordering, or implicit composition of the supplied stages.
// shortcut: original host MXCSR and upstream inputs remain unknown; certify before production use.
namespace detail {
inline void require_type(const Expr &value, Halide::Type type) {
  if (!value.defined() || value.type() != type)
    throw std::invalid_argument("EyeWhiten requires scalar U8 byte operands and F32 float operands");
}

// F32 factors multiply exactly in F64; narrowing makes each original rounding observable.
inline Expr wide(Expr value) { return Halide::cast<double>(value); }
inline Expr f32(Expr value) {
  using namespace Halide;
  using Internal::Call;
  // Plain casts can be narrowed back to F32 arithmetic and then fused by LLVM.
  return select(target_has_feature(Target::CUDA),
                Call::make(Float(32), "llvm.nvvm.d2f.rn", {strict_float(value)}, Call::PureExtern),
                target_has_feature(Target::OpenCL),
                Call::make(Float(32), "convert_float_rte", {strict_float(value)}, Call::PureExtern),
                cast<float>(strict_float(value)));
}

inline Expr byte_nearest_even(Expr value) {
  using namespace Halide;
  return cast<uint8_t>(clamp(cast<int32_t>(round(strict_float(value))), 0, 255));
}
} // namespace detail

// 0x147f2bd20: masks and gate are bytes, not normalized weights.
inline std::array<Color, 2> masked_deltas(const Color &original,
                                        const Color &target1, const Color &target2,
                                        Expr mask1, Expr mask2, Expr gate) {
  using namespace Halide;
  for (const auto &mask : {mask1, mask2, gate}) detail::require_type(mask, UInt(8));
  const Expr a = cast<int32_t>(min(mask1, gate));
  const Expr b = cast<int32_t>(min(mask2, gate));
  constexpr float reciprocal255 = 1.0f / 255.0f; // Original bits 0x3b808081.
  std::array<Color, 2> result;
  for (int c = 0; c < 3; ++c) {
    detail::require_type(original[c], UInt(8));
    detail::require_type(target1[c], UInt(8));
    detail::require_type(target2[c], UInt(8));
    Expr o = cast<int32_t>(original[c]);
    Expr t1 = cast<int32_t>(target1[c]), t2 = cast<int32_t>(target2[c]);
    Expr v1 = detail::f32(detail::wide(t1 * a + o * (255 - a)) * detail::wide(reciprocal255));
    Expr intermediate = cast<uint8_t>(cast<int32_t>(trunc(v1)));
    Expr i = cast<int32_t>(intermediate);
    Expr v2 = detail::f32(detail::wide(t2 * b + i * (255 - b)) * detail::wide(reciprocal255));
    result[0][c] = detail::f32(detail::wide(v1) - detail::wide(o));
    result[1][c] = detail::f32(detail::wide(v2) - detail::wide(i));
  }
  return result;
}

// 0x140e31ae0 / 0x142429920: selected dtype=-1 AddEx and baseline CvScale profile.
// Actual renderer coefficients are F32 products promoted unchanged to F64. Finite
// F32 inputs/gain and finite multiply intermediate required; no UI range assumed.
// Exact +/-1 bypass conversion. Other gains keep the separately rounded +0 add;
// the source's optimized FMA leaf can differ on negative underflow to zero.
inline Color evaluate_degree_baseline_nearest_even(const Color &raw_delta, Expr gainF32) {
  using namespace Halide;
  detail::require_type(gainF32, Float(32));
  Color result;
  for (int c = 0; c < 3; ++c) {
    detail::require_type(raw_delta[c], Float(32));
    Expr scaled = detail::f32(detail::wide(raw_delta[c]) * detail::wide(gainF32));
    result[c] = select(gainF32 == 1.f,
        detail::f32(detail::wide(raw_delta[c]) + detail::wide(0.f)),
        gainF32 == -1.f,
        detail::f32(detail::wide(0.f) - detail::wide(raw_delta[c])),
        detail::f32(detail::wide(scaled) + detail::wide(0.f)));
  }
  return result;
}

// 0x147f2cd20: independent supplied deltas; do not assume a full-effect chain.
inline Color combine_nearest_even(const Color &original, const Color &delta1,
                                  const Color &delta2) {
  using namespace Halide;
  Color result;
  for (int c = 0; c < 3; ++c) {
    detail::require_type(original[c], UInt(8));
    detail::require_type(delta1[c], Float(32));
    detail::require_type(delta2[c], Float(32));
    Expr first = detail::f32(detail::wide(original[c]) + detail::wide(delta1[c]));
    result[c] = detail::byte_nearest_even(detail::f32(detail::wide(first) + detail::wide(delta2[c])));
  }
  return result;
}

// 0x147f2e100 after warp: caller supplies the already sampled three-byte color.
inline Color4 composite_nearest_even(const Color4 &original, const Color &warped,
                                     const Color &residual, Expr opacity) {
  using namespace Halide;
  detail::require_type(opacity, Float(32));
  for (const auto &value : original) detail::require_type(value, UInt(8));
  Expr complement = detail::f32(detail::wide(1.f) - detail::wide(opacity));
  Color4 result = original;
  for (int c = 0; c < 3; ++c) {
    detail::require_type(warped[c], UInt(8));
    detail::require_type(residual[c], Float(32));
    Expr adjusted = detail::f32(detail::wide(warped[c]) + detail::wide(residual[c]));
    Expr foreground = detail::f32(detail::wide(adjusted) * detail::wide(opacity));
    Expr background = detail::f32(detail::wide(original[c]) * detail::wide(complement));
    result[c] = detail::byte_nearest_even(detail::f32(detail::wide(foreground) + detail::wide(background)));
  }
  return result;
}

// 0x147f2b7f0: only the already evaluated FIRST delta enters this field.
// Finite input, F32 square and pre-exp operand required; original degree range is unknown.
// shortcut: original WinCRT expf runtime is unobserved; F64 exp accuracy is tested separately.
inline Color prepare_field_nearest_even(const Color &evaluated_delta) {
  using namespace Halide;
  Color result;
  for (int c = 0; c < 3; ++c) {
    detail::require_type(evaluated_delta[c], Float(32));
    Expr square = detail::f32(detail::wide(evaluated_delta[c]) * detail::wide(evaluated_delta[c]));
    Expr scaled = detail::f32(detail::wide(square) * detail::wide(1.f / 256.f));
    Expr argument = detail::f32(detail::wide(scaled) * detail::wide(-1.f));
    result[c] = detail::f32(exp(detail::wide(argument)));
  }
  return result;
}

// 0x147f2db20 after warp/byte quantization: this crop is independent of composite's.
inline Color residual_nearest_even(const Color &original_crop, const Color &warped_baseline,
                                   const Color &field) {
  using namespace Halide;
  Color result;
  for (int c = 0; c < 3; ++c) {
    detail::require_type(original_crop[c], UInt(8));
    detail::require_type(warped_baseline[c], UInt(8));
    detail::require_type(field[c], Float(32));
    Expr difference = detail::f32(detail::wide(original_crop[c]) - detail::wide(warped_baseline[c]));
    result[c] = detail::f32(detail::wide(difference) * detail::wide(field[c]));
  }
  return result;
}

// 0x14232aa51: ordered strict comparison against original float bits 0x3f7fbe77.
inline Expr coverage(Expr resampled_channel) {
  detail::require_type(resampled_channel, Halide::Float(32));
  return Halide::select(resampled_channel > 0x1.ff7ceep-1f, 1.f, 0.f);
}

// Supplied comparisons only; the second eye's source follows the first copy.
inline Expr change_map(Expr a, Expr b) {
  detail::require_type(a, Halide::UInt(8));
  detail::require_type(b, Halide::UInt(8));
  return Halide::cast<uint8_t>(Halide::abs(Halide::cast<int16_t>(a) - Halide::cast<int16_t>(b)));
}

inline Expr merge_changes(Expr left, Expr right) {
  detail::require_type(left, Halide::UInt(8));
  detail::require_type(right, Halide::UInt(8));
  return Halide::max(left, right);
}

// Separate supplied gray conversions: binary support and masked gray value, not two masks.
inline std::array<Expr, 2> final_gray_maps(Expr support_gray, Expr change_gray) {
  using namespace Halide;
  detail::require_type(support_gray, UInt(8));
  detail::require_type(change_gray, UInt(8));
  return {select(support_gray > 1, cast<uint8_t>(255), cast<uint8_t>(0)),
          select(change_gray > 1, change_gray, cast<uint8_t>(0))};
}

} // namespace pixelmaster::graph::eye_whiten
