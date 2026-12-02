#include "../generator/graph/face_highlight_controls.h"
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>

namespace fh = pixelmaster::graph::face_highlight_controls;
namespace {
uint64_t cases = 0, lanes = 0, rejections = 0, input_hash = 1469598103934665603ull;
void require(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
uint32_t bits(float x) { uint32_t b; std::memcpy(&b, &x, 4); return b; }
float value(uint32_t b) { float x; std::memcpy(&x, &b, 4); return x; }
struct FloatingState {
  fenv_t environment{};
  unsigned csr = _mm_getcsr();
  FloatingState() {
    require(std::fegetenv(&environment) == 0, "save fenv");
    require(std::fesetround(FE_TONEAREST) == 0, "set RNE");
    _mm_setcsr(_mm_getcsr() & ~(_MM_ROUND_MASK | (1u << 15) | (1u << 6)));
  }
  ~FloatingState() { std::fesetenv(&environment); _mm_setcsr(csr); }
};
template<class F> void rejects(F f) {
  const int rounding = std::fegetround();
  const unsigned controls = _mm_getcsr() & ~0x3fu;
  bool rejected = false;
  try { f(); } catch (const std::invalid_argument &) { rejected = true; }
  require(rejected, "unsupported input/profile accepted");
  require(std::fegetround() == rounding && (_mm_getcsr() & ~0x3fu) == controls,
          "callee changed FP controls on rejection");
  ++rejections;
}
// Newly compiled scalar SSE source oracle, with the actual ascending generic linear search.
float source(float u, const std::array<float, 3> &y) {
  const std::array<float, 3> x{0.0f, 0.5f, 1.0f};
  if (x.front() >= u) return y.front();
  if (u >= x.back()) return y.back();
  for (size_t i = 1; i < x.size(); ++i) {
    if (u < x[i - 1] || x[i] < u) continue;
    float a = u, b = x[i], d = y[i];
    const float xlo = x[i - 1], ylo = y[i - 1];
    asm volatile("subss %[xl], %[a]\n\tsubss %[xl], %[b]\n\tdivss %[b], %[a]\n\t"
                 "subss %[yl], %[d]\n\tmulss %[a], %[d]\n\taddss %[yl], %[d]"
                 : [a] "+&x"(a), [b] "+&x"(b), [d] "+&x"(d)
                 : [xl] "x"(xlo), [yl] "x"(ylo));
    return d;
  }
  return u;
}
void check(float u) {
  const int rounding = std::fegetround();
  const unsigned controls = _mm_getcsr() & ~0x3fu;
  const auto actual = fh::remap_supplied_nearest_even(u);
  require(std::fegetround() == rounding && (_mm_getcsr() & ~0x3fu) == controls,
          "callee changed FP controls");
  const std::array<std::array<float, 3>, 3> nodes{{{0,0,1},{0,0,1},{1,0,0}}};
  for (size_t i = 0; i < actual.size(); ++i) {
    const float expected = source(u, nodes[i]);
    require(std::isfinite(actual[i]) && bits(actual[i]) == bits(expected), "source SSE bits differ");
    ++lanes;
  }
  require(bits(actual[0]) == bits(actual[1]), "identical positive configs differ");
  require(u < 0.5f ? bits(actual[0]) == 0 : bits(actual[2]) == 0,
          "positive/negative mapping active in wrong interval");
  input_hash = (input_hash ^ bits(u)) * 1099511628211ull;
  ++cases;
}
void witness(uint32_t input, std::array<uint32_t, 3> expected) {
  check(value(input));
  const auto result = fh::remap_supplied_nearest_even(value(input));
  for (size_t i = 0; i < result.size(); ++i)
    require(bits(result[i]) == expected[i], "hardcoded source witness differs");
}
void run() {
  witness(0xc0000000, {0,0,0x3f800000}); // -2: lower endpoint
  witness(0x428c0000, {0x3f800000,0x3f800000,0}); // 70: upper endpoint, not UI percent
  witness(0x80000000, {0,0,0x3f800000});
  witness(0, {0,0,0x3f800000});
  witness(0x3e800000, {0,0,0x3f000000});
  witness(0x3effffff, {0,0,0x33800000});
  witness(0x3f000000, {0,0,0}); // Supplied .5, no startup lifecycle claim.
  witness(0x3f000001, {0x34000000,0x34000000,0});
  witness(0x3f400000, {0x3f000000,0x3f000000,0});
  witness(0x3f800000, {0x3f800000,0x3f800000,0});
  const std::array<uint32_t, 18> edges{1,0x80000001,2,0x80000002,0x007fffff,0x807fffff,
      0x00800000,0x80800000,0x3f7fffff,0x3f800001,0xbf800000,0x40000000,
      0x7f7fffff,0xff7fffff,0x3eaaaaab,0x3f2aaaab,0x3dcccccd,0x3f666666};
  for (uint32_t b : edges) check(value(b));
  for (float knot : {0.0f,0.5f,1.0f}) {
    check(std::nextafter(knot, -std::numeric_limits<float>::infinity()));
    check(std::nextafter(knot, std::numeric_limits<float>::infinity()));
  }
  std::mt19937 random(0x806864);
  for (unsigned i = 0; i < 10000; ++i) {
    uint32_t b = random();
    if (i & 1u) b %= 0x3f800001u; // Also cover both interpolation intervals densely.
    else if ((b & 0x7f800000) == 0x7f800000) b ^= 0x00800000u;
    check(value(b));
  }
  for (float bad : {std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()})
    rejects([&] { fh::remap_supplied_nearest_even(bad); });
  const unsigned csr = _mm_getcsr();
  for (int mode : {FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}) {
    require(std::fesetround(mode) == 0, "set incompatible fenv");
    _mm_setcsr(csr); // Isolate the fenv check from the separate MXCSR check.
    rejects([] { fh::remap_supplied_nearest_even(0.25f); });
    require(std::fesetround(FE_TONEAREST) == 0, "restore fenv");
    _mm_setcsr(csr);
  }
  for (unsigned mode : {unsigned(_MM_ROUND_DOWN),unsigned(_MM_ROUND_UP),unsigned(_MM_ROUND_TOWARD_ZERO),
                         1u << 15,1u << 6,(1u << 15) | (1u << 6)}) {
    _mm_setcsr(csr | mode);
    rejects([] { fh::remap_supplied_nearest_even(0.25f); });
    _mm_setcsr(csr);
  }
}
} // namespace
int main() {
  const int rounding = std::fegetround();
  const unsigned csr = _mm_getcsr();
  try {
    { FloatingState state; run(); }
    require(std::fegetround() == rounding && _mm_getcsr() == csr, "test FP state restoration");
    std::cout << "{\"status\":\"PASS\",\"oracle\":\"newly_compiled_source_SSE_only\",\"finite_cases\":"
              << cases << ",\"output_lanes\":" << lanes << ",\"total_rejections\":" << rejections
              << ",\"input_hash\":" << input_hash << ",\"floating_state_restored\":true}\n";
    return 0;
  } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
