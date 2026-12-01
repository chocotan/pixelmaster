#pragma once

#include <array>
#include <cfenv>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#if defined(__SSE2__) || defined(_M_X64)
#include <xmmintrin.h>
#endif
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0)
#error "SilkWorm mesh requires strict IEEE arithmetic, without fast-math"
#endif

namespace pixelmaster::graph::silkworm_mesh {

using Point = std::array<float, 2>;
using Controls = std::array<Point, 5>;
using Vertices = std::array<Point, 13>;
using Rectangle = std::array<int32_t, 4>; // Original x, y, width, height, before CVTDQ2PS.
struct Mesh {
  Vertices positions, source_uv, mask_uv;
};

// PE SHA256 509d22938469906d353d44c355f4aa1e445f81ea56ca288a540ae5553cc96b84.
// Source 0x1490339e8, 156 bytes: f6e90120855db47be6e5a1ab773521fb718d3cb6fcaabd1e023dceae17deb7a4.
inline constexpr std::array<uint16_t, 78> indices{
  9,10,1, 10,2,1, 10,3,2, 11,3,10, 2,3,6, 1,2,6,
  12,5,4, 9,1,0, 0,9,1, 8,9,0, 8,7,0, 1,0,9,
  0,6,1, 6,7,0, 7,0,6, 7,0,8, 0,6,1, 0,6,7,
  4,5,6, 6,4,5, 3,6,4, 11,12,4, 4,3,6, 3,11,4, 11,4,3, 11,4,12
};

namespace detail {
static_assert(sizeof(float) == 4 && sizeof(double) == 8 &&
              std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559 &&
              FLT_EVAL_METHOD == 0, "SilkWorm mesh requires IEEE binary32/binary64 evaluation");
// Volatile operation boundaries prevent FMA contraction and preserve source SSE rounding.
inline float f32(float value) { volatile float rounded = value; return rounded; }
inline double f64(double value) { volatile double rounded = value; return rounded; }
inline uint32_t bits(float value) { uint32_t result; std::memcpy(&result, &value, 4); return result; }
inline float neg(float value) {
  uint32_t result = bits(value) ^ 0x80000000u;
  std::memcpy(&value, &result, 4);
  return value;
}
inline float finite(float value) {
  if (!std::isfinite(value)) throw std::invalid_argument("SilkWorm mesh arithmetic exceeds the finite domain");
  return value;
}
inline void profile() {
  // shortcut: original Windows CRT/FP state is unverified; certify RNE, no FTZ/DAZ on SSE2 hosts only.
#if defined(__SSE2__) || defined(_M_X64)
  if (std::fegetround() != FE_TONEAREST ||
      (_mm_getcsr() & (_MM_ROUND_MASK | (1u << 15) | (1u << 6))) != _MM_ROUND_NEAREST)
    throw std::invalid_argument("SilkWorm mesh requires nearest-even without FTZ/DAZ");
#else
  throw std::invalid_argument("SilkWorm mesh FP profile is unsupported on this host");
#endif
}
template<size_t N> inline void finite_points(const std::array<Point, N> &points) {
  for (const auto &point : points) for (float value : point) finite(value);
}
inline void control_geometry(const Controls &points) {
  finite_points(points);
  double x = 0, y = 0, xx = 0, xy = 0, yy = 0;
  for (const auto &p : points) { x = f64(x + double(p[0])); y = f64(y + double(p[1])); }
  x = f64(x / 5.0); y = f64(y / 5.0);
  for (const auto &p : points) {
    const double dx = f64(double(p[0]) - x), dy = f64(double(p[1]) - y);
    xx = f64(xx + f64(dx * dx)); xy = f64(xy + f64(dx * dy)); yy = f64(yy + f64(dy * dy));
  }
  const double det = f64(f64(xx * yy) - f64(xy * xy));
  if (!(det > 0.0) || !std::isfinite(det))
    throw std::invalid_argument("SilkWorm mesh requires nonsingular five-point geometry");
}
inline void dimensions(const Rectangle &rect, int32_t width, int32_t height) {
  if (rect[2] <= 0 || rect[3] <= 0 || width <= 0 || height <= 0)
    throw std::invalid_argument("SilkWorm mesh requires positive template and source dimensions");
}
inline Point center(const Controls &points, const std::array<float, 5> &weights) {
  Point sum{0, 0};
  float total = 0;
  for (size_t i = 0; i < 5; ++i) {
    total = f32(total + weights[i]);
    for (size_t k = 0; k < 2; ++k) sum[k] = f32(sum[k] + f32(points[i][k] * weights[i]));
  }
  if (!(total > 0.0f) || !std::isfinite(total))
    throw std::invalid_argument("SilkWorm mesh has invalid MLS weight normalization");
  return {finite(f32(sum[0] / total)), finite(f32(sum[1] / total))};
}

// 0x143607e10 / 0x1436080b0 / 0x143608990: the eight-query, five-control specialization.
inline Point mls(Point v, const Controls &p, const Controls &q) {
  std::array<float, 5> weights{};
  for (size_t i = 0; i < 5; ++i) {
    const float dx = f32(p[i][0] - v[0]), dy = f32(p[i][1] - v[1]);
    const float d2 = f32(f32(dx * dx) + f32(dy * dy));
    const float d4 = finite(f32(d2 * d2));
    const double denominator = f64(double(d4) + 0x1.5798ee2308c3ap-27);
    weights[i] = finite(f32(static_cast<float>(f64(1.0 / denominator))));
  }
  const Point pc = center(p, weights), qc = center(q, weights);
  Controls phat{};
  float xx = 0, xy = 0, yy = 0;
  for (size_t i = 0; i < 5; ++i) {
    const float x = phat[i][0] = f32(p[i][0] - pc[0]);
    const float y = phat[i][1] = f32(p[i][1] - pc[1]);
    const float wx = f32(weights[i] * x);
    xx = f32(xx + f32(wx * x));
    xy = f32(xy + f32(y * wx));
    yy = f32(yy + f32(f32(weights[i] * y) * y));
  }
  const float det = finite(f32(f32(xx * yy) - f32(xy * xy)));
  if (!(det > 0.0f)) throw std::invalid_argument("SilkWorm mesh MLS covariance is singular at source precision");
  const float ixx = finite(f32(yy / det)), ixy = finite(f32(xy / neg(det))), iyy = finite(f32(xx / det));
  const float dx = f32(v[0] - pc[0]), dy = f32(v[1] - pc[1]);
  const float bx = finite(f32(f32(ixx * dx) + f32(ixy * dy)));
  const float by = finite(f32(f32(ixy * dx) + f32(iyy * dy)));
  Point z = qc;
  for (size_t i = 0; i < 5; ++i) {
    const float a = finite(f32(weights[i] * f32(f32(phat[i][0] * bx) + f32(phat[i][1] * by))));
    for (size_t k = 0; k < 2; ++k)
      z[k] = finite(f32(z[k] + f32(a * f32(q[i][k] - qc[k]))));
  }
  return z;
}
inline float maxss(float first, float second) { return first > second ? first : second; }

// 0x145731d4e..0x145731efb; std float overloads, original Windows library bits unverified.
inline void lower_ring(std::array<Point, 8> &z, Point q3, const Rectangle &rect, bool left) {
  const Point a = z[left ? 0 : 2], b = z[left ? 2 : 0];
  const float dx = f32(b[0] - a[0]), dy = f32(b[1] - a[1]);
  const float length = finite(f32(std::sqrt(finite(f32(f32(dx * dx) + f32(dy * dy))))));
  if (!(length > 0.0f)) throw std::invalid_argument("SilkWorm mesh top edge is singular");
  const float theta = f32(std::atan2(dx, neg(dy)));
  const float phi = f32(std::atan2(f32(q3[1] - a[1]), f32(q3[0] - a[0])));
  const float rx = f32(a[0] - q3[0]), ry = f32(q3[1] - a[1]);
  const float r = finite(f32(std::sqrt(finite(f32(f32(rx * rx) + f32(ry * ry))))));
  const float projected = finite(f32(f32(std::cos(f32(phi - theta))) * finite(f32(r + r))));
  const float ratio = f32(f32(static_cast<float>(rect[3])) / f32(static_cast<float>(rect[2])));
  const float radius = maxss(finite(f32(ratio * length)), projected);
  const Point delta{finite(f32(radius * f32(std::cos(theta)))), finite(f32(radius * f32(std::sin(theta))))};
  for (size_t i = 0; i < 3; ++i) for (size_t k = 0; k < 2; ++k)
    z[4 + i][k] = finite(f32(z[2 - i][k] + delta[k]));
}
} // namespace detail

// Source 0x145731c2e..0x145731d04, not a template producer: only the supplied int32 rectangle.
inline Vertices template_vertices(const Controls &canonical, const Rectangle &rect, bool left) {
  detail::profile(); detail::finite_points(canonical); detail::dimensions(rect, 1, 1);
  using detail::f32;
  const float x = f32(static_cast<float>(rect[0])), y = f32(static_cast<float>(rect[1]));
  const float x1 = f32(f32(static_cast<float>(rect[2])) + x), y1 = f32(f32(static_cast<float>(rect[3])) + y);
  const float xm = f32(f32(x1 + x) * 0.5f), ym = f32(f32(y + y1) * 0.5f);
  const float a = left ? x : x1, b = left ? x1 : x;
  Vertices result{};
  for (size_t i = 0; i < 5; ++i) result[i] = canonical[i];
  const std::array<Point, 8> ring{{{a,y}, {xm,y}, {b,y}, {b,ym}, {b,y1}, {xm,y1}, {a,y1}, {a,ym}}};
  for (size_t i = 0; i < 8; ++i) result[5 + i] = ring[i];
  return result;
}

// Supplied-input CPU geometry only. First five template vertices must be the canonical controls.
// 0x145731990; proof and function digests: newbuild/evidence/next-original-beauty/silkworm/ring-tail/.
inline Mesh prepare(const Controls &canonical, const Controls &actual, const Vertices &untransformed,
                    const Rectangle &rect, int32_t source_width, int32_t source_height, bool left) {
  detail::profile(); detail::dimensions(rect, source_width, source_height);
  detail::control_geometry(canonical); detail::finite_points(actual); detail::finite_points(untransformed);
  for (size_t i = 0; i < 5; ++i) for (size_t k = 0; k < 2; ++k)
    if (detail::bits(canonical[i][k]) != detail::bits(untransformed[i][k]))
      throw std::invalid_argument("SilkWorm mesh template vertices disagree with canonical controls");
  std::array<Point, 8> z{};
  for (size_t i = 0; i < 8; ++i) z[i] = detail::mls(untransformed[5 + i], canonical, actual);
  detail::lower_ring(z, actual[3], rect, left);
  Mesh result{};
  for (size_t i = 0; i < 5; ++i) result.positions[i] = actual[i];
  for (size_t i = 0; i < 8; ++i) result.positions[5 + i] = z[i];
  using detail::f32;
  const Point origin{f32(static_cast<float>(rect[0])), f32(static_cast<float>(rect[1]))};
  const Point inv_template{f32(1.0f / f32(static_cast<float>(rect[2]))), f32(1.0f / f32(static_cast<float>(rect[3])))};
  const Point inv_source{f32(1.0f / f32(static_cast<float>(source_width))), f32(1.0f / f32(static_cast<float>(source_height)))};
  for (size_t i = 0; i < 13; ++i) for (size_t k = 0; k < 2; ++k) {
    result.mask_uv[i][k] = detail::finite(f32(f32(untransformed[i][k] - origin[k]) * inv_template[k]));
    result.source_uv[i][k] = detail::finite(f32(result.positions[i][k] * inv_source[k]));
  }
  return result;
}
} // namespace pixelmaster::graph::silkworm_mesh
