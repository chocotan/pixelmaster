#pragma once

#include "Halide.h"

#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <limits>
#include <stdexcept>

namespace pixelmaster::graph::eye_whiten_affine {

using Matrix = std::array<double, 6>;
using Axes = std::array<Halide::Buffer<int32_t>, 2>;

namespace detail {
// A volatile F64 boundary preserves each original MULSD/ADDSD/SUBSD step.
inline double f64(double value) { volatile double rounded = value; return rounded; }
inline int32_t integer(double value) {
  const double rounded = std::nearbyint(value);
  if (!std::isfinite(rounded) || rounded < std::numeric_limits<int32_t>::min() ||
      rounded > std::numeric_limits<int32_t>::max())
    throw std::invalid_argument("EyeWhiten affine coordinate exceeds the certified int32 domain");
  return static_cast<int32_t>(rounded);
}
} // namespace detail

// Source 0x141fb8730, flags=1: a forward 2x3 matrix is inverted before sampling.
// shortcut: original host FP state is unknown; this supplied-matrix profile requires RNE without FTZ/DAZ.
inline Matrix inverse_nearest_even(const Matrix &matrix) {
  if (std::fegetround() != FE_TONEAREST ||
      (_mm_getcsr() & (_MM_ROUND_MASK | (1u << 15) | (1u << 6))) != _MM_ROUND_NEAREST)
    throw std::invalid_argument("EyeWhiten affine preparation requires nearest-even without FTZ/DAZ");
  for (double value : matrix)
    if (!std::isfinite(value)) throw std::invalid_argument("EyeWhiten affine matrix must be finite");
  using detail::f64;
  const double determinant = f64(f64(matrix[0] * matrix[4]) - f64(matrix[1] * matrix[3]));
  if (!std::isfinite(determinant)) throw std::invalid_argument("EyeWhiten affine determinant must be finite");
  const double reciprocal = determinant != 0.0 ? f64(1.0 / determinant) : 0.0;
  Matrix result{f64(matrix[4] * reciprocal), f64(matrix[1] * -reciprocal), 0.0,
                f64(matrix[3] * -reciprocal), f64(matrix[0] * reciprocal), 0.0};
  result[2] = f64(f64(-result[0] * matrix[2]) - f64(result[1] * matrix[5]));
  result[5] = f64(f64(-result[3] * matrix[2]) - f64(result[4] * matrix[5]));
  for (double value : result)
    if (!std::isfinite(value)) throw std::invalid_argument("EyeWhiten inverse matrix must be finite");
  return result;
}

// Original 0x141fb7f40 / 0x141fbc280; prepare geometry only, never RGB pixels.
inline Axes prepare_nearest_even(const Matrix &forward, int width, int height) {
  if (width <= 0 || height <= 0 || width >= 32767 || height >= 32767)
    throw std::invalid_argument("EyeWhiten affine dimensions must be in 1..32766");
  const Matrix matrix = inverse_nearest_even(forward);
  Axes axes{Halide::Buffer<int32_t>(width, 2), Halide::Buffer<int32_t>(height, 2)};
  using detail::f64;
  for (int x = 0; x < width; ++x) {
    axes[0](x, 0) = detail::integer(f64(f64(matrix[0] * double(x)) * 1024.0));
    axes[0](x, 1) = detail::integer(f64(f64(matrix[3] * double(x)) * 1024.0));
  }
  for (int y = 0; y < height; ++y) {
    axes[1](y, 0) = detail::integer(f64(f64(f64(matrix[1] * double(y)) + matrix[2]) * 1024.0));
    axes[1](y, 1) = detail::integer(f64(f64(f64(matrix[4] * double(y)) + matrix[5]) * 1024.0));
  }
  for (auto &axis : axes) axis.set_host_dirty();
  return axes;
}

// Original map is CV_16SC2 plus CV_16UC1, with 5 fractional bits per axis.
inline std::array<Halide::Expr, 3> coordinates(Halide::Expr column_x, Halide::Expr column_y,
                                              Halide::Expr row_x, Halide::Expr row_y) {
  using namespace Halide;
  for (const auto &value : {column_x, column_y, row_x, row_y})
    if (!value.defined() || value.type() != Int(32))
      throw std::invalid_argument("EyeWhiten affine deltas require scalar int32");
  const Expr x = cast<int32_t>(cast<uint32_t>(column_x) + cast<uint32_t>(row_x) + cast<uint32_t>(16));
  const Expr y = cast<int32_t>(cast<uint32_t>(column_y) + cast<uint32_t>(row_y) + cast<uint32_t>(16));
  return {cast<int16_t>(clamp(x >> 10, -32768, 32767)),
          cast<int16_t>(clamp(y >> 10, -32768, 32767)),
          cast<uint16_t>(((x >> 5) & 31) | (((y >> 5) & 31) << 5))};
}

} // namespace pixelmaster::graph::eye_whiten_affine
