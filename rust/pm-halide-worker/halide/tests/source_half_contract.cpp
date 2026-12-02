#ifdef NDEBUG
#undef NDEBUG
#endif
#include "pm_u3_source_build.h"
#include "HalideBuffer.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>

using Halide::Runtime::Buffer;

// Independent IEEE 754 binary16 reference; no native half or Halide conversion.
static float decode(uint16_t bits) {
  int exponent = (bits >> 10) & 31;
  int fraction = bits & 1023;
  if (exponent == 31) return 0.0f; // Production rejects infinities and NaNs.
  double magnitude = exponent == 0 ? std::ldexp(double(fraction), -24)
                                  : std::ldexp(double(1024 + fraction), exponent - 25);
  return float((bits & 0x8000) ? -magnitude : magnitude);
}

int main() {
  constexpr int width = 256, height = 256;
  auto input = Buffer<uint16_t>::make_interleaved(width, height, 4);
  auto output = Buffer<float>::make_interleaved(width, height, 4);
  for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
    uint16_t bits = uint16_t(y * width + x);
    for (int c = 0; c < 4; ++c) input(x, y, c) = uint16_t(bits ^ (c * 0x2411));
  }
  input.set_host_dirty();
  assert(pm_u3_source_build(input.raw_buffer(), 0, output.raw_buffer()) == 0);
  assert(output.copy_to_host() == 0);
  float maximum = 0;
  for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
    for (int c = 0; c < 4; ++c) {
      float value = decode(input(x, y, c));
      float expected = c == 3 ? std::clamp(value, 0.0f, 1.0f) : std::max(value, 0.0f);
      assert(std::isfinite(output(x, y, c)) && output(x, y, c) == expected);
      if (c < 3) maximum = std::max(maximum, output(x, y, c));
    }
  }
  assert(maximum == 65504.0f);

  // Exercise the same boundary with gamma input, keeping finite source values
  // in its ordinary 0..1 domain; alpha is never gamma transformed.
  for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
    for (int c = 0; c < 4; ++c) input(x, y, c) = uint16_t((x * 97 + y * 37 + c * 11) % 15361);
  }
  input.set_host_dirty();
  assert(pm_u3_source_build(input.raw_buffer(), 1, output.raw_buffer()) == 0);
  assert(output.copy_to_host() == 0);
  double maxError = 0;
  for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
    for (int c = 0; c < 4; ++c) {
      double value = decode(input(x, y, c));
      double expected = c == 3 ? value : (value <= 0.04045 ? value / 12.92 : std::pow((value + 0.055) / 1.055, 2.4));
      double error = std::abs(output(x, y, c) - expected);
      maxError = std::max(maxError, error);
      assert(std::isfinite(output(x, y, c)) && error <= 2e-6);
      if (c == 3) assert(output(x, y, c) == value);
    }
  }
  std::cout << "SOURCE_HALF_AOT_CONTRACT_PASS all65536encodings/4channels exact; HDRmax="
            << maximum << "; gamma262144values maxError=" << maxError << '\n';
}
