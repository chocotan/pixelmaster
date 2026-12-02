#include "../generator/graph/silkworm_runtime.h"

#include <iostream>
#include <map>
#include <random>
#include <string>

namespace rt = pixelmaster::graph::silkworm_runtime;
using Rectangle = rt::Rectangle;
static std::map<std::string, size_t> counts;
static void require(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}
static uint32_t bits(float v) { uint32_t u; std::memcpy(&u, &v, 4); return u; }
static float value(uint32_t u) { float v; std::memcpy(&v, &u, 4); return v; }
template<class F> static void rejects(F f, const char *category) {
  bool rejected = false;
  try { f(); } catch (const std::invalid_argument &) { rejected = true; }
  require(rejected, "invalid input/profile accepted");
  ++counts[category];
}

// Independent scalar SSE instructions in 128-bit XMM registers; never calls production f32 helpers.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static float mulss(float a, float b) {
  return _mm_cvtss_f32(_mm_mul_ss(_mm_set_ss(a), _mm_set_ss(b)));
}
static float sse_alpha(float d, float back, float blur) {
  if (back < 1) d = mulss(d, mulss(1, back));
  if (blur < 1) d = mulss(d, mulss(value(0x3f333333), blur));
  d = mulss(d, mulss(75, value(0x3c23d70a)));
  return mulss(mulss(d, 1), 1); // Selected demographic and shelter identities, including signed zero.
}
static void alpha_tests() {
  struct Case { float d, back, blur; uint32_t expected; };
  const Case cases[] = {
    {0.7f, 1, 1, 0x3f066666},
    {0.7f, 1, value(0x3f7fffff), 0x3ebc28f4},
    {0.7f, 1, value(0x3f800001), 0x3f066666},
    {0.7f, FLT_MAX, FLT_MAX, 0x3f066666},
    {0.7f, 0.5f, 1, 0x3e866666},
    {0.7f, 1, 0.5f, 0x3e3c28f5},
    {0.7f, -2, 1, 0xbf866666},
    {0.7f, -1, -1, 0x3ebc28f5},
    {2, 1, 1, 0x3fc00000},
    {-2, 1, 1, 0xbfc00000},
    {value(0x80000000), 1, 1, 0x80000000},
    {value(0x80000000), value(0x80000000), 1, 0},
    {0, -1, 1, 0x80000000},
    {0.7f, value(0x80000000), 1, 0x80000000},
    {value(1), 1, 1, 1},
    {value(0x00800000), 1, 1, 0x00600000},
    {0.01f, 1, 1, 0x3bf5c28f} // Below draw threshold remains computed, not zeroed.
  };
  for (const auto &c : cases) {
    require(bits(sse_alpha(c.d, c.back, c.blur)) == c.expected, "hardcoded SSE alpha mismatch");
    require(bits(rt::effective_alpha_nearest_even(c.d, c.back, c.blur)) == c.expected,
            "hardcoded alpha mismatch");
    ++counts["alpha_hardcoded"];
  }
  const float boundary[] = {value(0x80000000), 0, value(1), value(0x80000001),
    value(0x00800000), value(0x80800000), -2, -1, 0.01f, 0.7f,
    value(0x3f7fffff), 1, value(0x3f800001), 2, FLT_MAX, -FLT_MAX};
  auto compare = [](float d, float back, float blur, const char *category) {
    const float expected = sse_alpha(d, back, blur);
    if (!std::isfinite(expected)) {
      rejects([&] { rt::effective_alpha_nearest_even(d, back, blur); }, "alpha_overflow_rejections");
    } else {
      require(bits(rt::effective_alpha_nearest_even(d, back, blur)) == bits(expected), "SSE alpha mismatch");
      ++counts["alpha_sse_finite"];
    }
    ++counts[category];
  };
  for (float d : boundary) for (float b : boundary) for (float blur : boundary)
    compare(d, b, blur, "alpha_boundary_combinations");
  std::mt19937 rng(90033);
  for (size_t i = 0; i < 30000; ++i) {
    // Preserve sign/exponent coverage while excluding NaN and infinity from this finite-domain sweep.
    auto finite_random = [&] { uint32_t u = rng(); if ((u & 0x7f800000) == 0x7f800000) u ^= 0x00800000; return value(u); };
    const float d = finite_random(), back = finite_random(), blur = finite_random();
    compare(d, back, blur, "alpha_random_combinations");
  }
  for (float invalid : {value(0x7fc00000), value(0x7f800001), value(0x7f800000), value(0xff800000)}) {
    rejects([&] { rt::effective_alpha_nearest_even(invalid, 1, 1); }, "alpha_nonfinite_rejections");
    rejects([&] { rt::effective_alpha_nearest_even(0.7f, invalid, 1); }, "alpha_nonfinite_rejections");
    rejects([&] { rt::effective_alpha_nearest_even(0.7f, 1, invalid); }, "alpha_nonfinite_rejections");
  }
}

// Independent integer membership model: scan R's lattice points against T's inclusive far edge.
static rt::CropRequest lattice_crop(const Rectangle &r, const Rectangle &t) {
  Rectangle c{};
  for (size_t axis = 0; axis < 2; ++axis) {
    for (int32_t offset = 0; offset < r[axis + 2]; ++offset) {
      const int64_t point = int64_t(r[axis]) + offset;
      if (point >= t[axis] && point <= int64_t(t[axis]) + t[axis + 2]) {
        if (c[axis + 2] == 0) c[axis] = static_cast<int32_t>(point);
        ++c[axis + 2];
      }
    }
  }
  if (c[2] == 0 || c[3] == 0 || c == r) return {false, r};
  return {true, c};
}
static void crop_equal(const rt::CropRequest &actual, bool crop, const Rectangle &expected) {
  require(actual.cropped == crop && actual.rect == expected, "crop request mismatch");
}
static void crop_tests() {
  struct Case { Rectangle r, t; bool crop; Rectangle expected; };
  const Case cases[] = {
    {{0,0,4,4}, {0,0,4,4}, false, {0,0,4,4}},
    {{1,1,3,3}, {0,0,3,3}, false, {1,1,3,3}}, // Contained on T's extra inclusive edge.
    {{-1,0,3,2}, {0,0,1,1}, true, {0,0,2,2}},
    {{1,0,3,1}, {0,0,1,1}, true, {1,0,1,1}}, // Asymmetric +1 endpoint overlap.
    {{2,0,3,1}, {0,0,1,1}, false, {2,0,3,1}},
    {{-4,0,2,2}, {0,0,1,1}, false, {-4,0,2,2}},
    {{0,3,2,2}, {0,0,1,1}, false, {0,3,2,2}},
    {{0,-4,2,2}, {0,0,1,1}, false, {0,-4,2,2}},
    {{-5,-5,10,10}, {-3,-2,2,3}, true, {-3,-2,3,4}},
    {{260,535,181,91}, {260,535,181,91}, false, {260,535,181,91}},
    {{575,535,181,91}, {575,535,181,91}, false, {575,535,181,91}},
    {{260,535,181,91}, {300,550,100,40}, true, {300,550,101,41}},
    {{575,535,181,91}, {600,550,100,40}, true, {600,550,101,41}},
    {{INT32_MIN,INT32_MIN,1,1}, {INT32_MIN,INT32_MIN,1,1}, false, {INT32_MIN,INT32_MIN,1,1}},
    {{INT32_MAX-2,0,2,1}, {INT32_MAX-1,0,1,1}, true, {INT32_MAX-1,0,1,1}}
  };
  for (const auto &c : cases) {
    crop_equal(rt::mask_crop_request(c.r, c.t), c.crop, c.expected);
    ++counts["crop_hardcoded"];
  }
  std::array<Rectangle, 81> rectangles{};
  size_t n = 0;
  for (int x : {-2,0,2}) for (int y : {-2,0,2})
    for (int w : {1,2,3}) for (int h : {1,2,3}) rectangles[n++] = {x,y,w,h};
  for (const auto &r : rectangles) for (const auto &t : rectangles) {
    const auto expected = lattice_crop(r, t);
    crop_equal(rt::mask_crop_request(r,t), expected.cropped, expected.rect);
    ++counts["crop_exhaustive"];
  }
  std::mt19937 rng(90033);
  for (size_t i = 0; i < 20000; ++i) {
    auto rectangle = [&] { return Rectangle{int32_t(rng()%1000)-500, int32_t(rng()%1000)-500,
                                          int32_t(rng()%64)+1, int32_t(rng()%64)+1}; };
    const auto r = rectangle(), t = rectangle();
    const auto expected = lattice_crop(r,t);
    crop_equal(rt::mask_crop_request(r,t), expected.cropped, expected.rect);
    ++counts["crop_random"];
  }
  for (size_t k = 2; k < 4; ++k) for (int32_t invalid : {0, -1, INT32_MIN}) {
    Rectangle bad{0,0,1,1}; bad[k] = invalid;
    rejects([&] { rt::mask_crop_request(bad, {0,0,1,1}); }, "crop_dimension_rejections");
    rejects([&] { rt::mask_crop_request({0,0,1,1}, bad); }, "crop_dimension_rejections");
  }
  for (size_t axis = 0; axis < 2; ++axis) {
    Rectangle bad{0,0,2,2}; bad[axis] = INT32_MAX;
    rejects([&] { rt::mask_crop_request(bad, {0,0,1,1}); }, "crop_overflow_rejections");
    rejects([&] { rt::mask_crop_request({0,0,1,1}, bad); }, "crop_overflow_rejections");
    // Source's add overflows even though the mathematical R endpoint would be INT32_MAX.
    bad[axis+2] = 1;
    rejects([&] { rt::mask_crop_request(bad, {0,0,1,1}); }, "crop_overflow_rejections");
    Rectangle low{0,0,1,1}, high{0,0,1,1}; low[axis] = INT32_MIN; high[axis] = INT32_MAX-1;
    rejects([&] { rt::mask_crop_request(low, high); }, "crop_overflow_rejections");
  }
}
static void profile_tests() {
  for (int rounding : {FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
    require(std::fesetround(rounding) == 0, "cannot set rounding profile");
    rejects([] { rt::effective_alpha_nearest_even(0.7f, 1, 1); }, "fp_profile_rejections");
    require(std::fesetround(FE_TONEAREST) == 0, "cannot restore RNE");
  }
  for (unsigned flag : {1u << 15, 1u << 6, unsigned(_MM_ROUND_DOWN), unsigned(_MM_ROUND_UP), unsigned(_MM_ROUND_TOWARD_ZERO)}) {
    _mm_setcsr(0x1f80 | flag);
    rejects([] { rt::effective_alpha_nearest_even(0.7f, 1, 1); }, "fp_profile_rejections");
    _mm_setcsr(0x1f80);
  }
  // Detect an x87/fenv rounding mismatch even with MXCSR independently reset to RNE.
  require(std::fesetround(FE_DOWNWARD) == 0, "cannot set fenv mismatch");
  _mm_setcsr(0x1f80);
  rejects([] { rt::effective_alpha_nearest_even(0.7f, 1, 1); }, "fp_profile_rejections");
  require(std::fesetround(FE_TONEAREST) == 0, "cannot restore fenv");
}
int main() {
  const unsigned saved_csr = _mm_getcsr();
  const int saved_rounding = std::fegetround();
  try {
    require(std::fesetround(FE_TONEAREST) == 0, "cannot set RNE");
    _mm_setcsr(0x1f80);
    alpha_tests(); crop_tests(); profile_tests();
    std::cout << "{\"status\":\"PASS\",\"counts\":{";
    bool first = true;
    for (const auto &entry : counts) {
      std::cout << (first ? "" : ",") << '"' << entry.first << "\":" << entry.second;
      first = false;
    }
    std::cout << "}}\n";
  } catch (const std::exception &error) {
    std::fesetround(saved_rounding); _mm_setcsr(saved_csr);
    std::cerr << error.what() << '\n'; return 1;
  }
  std::fesetround(saved_rounding); _mm_setcsr(saved_csr);
}
