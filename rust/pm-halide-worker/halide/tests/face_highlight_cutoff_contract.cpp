#include "../generator/graph/face_highlight_cutoff.h"
#include <cstring>
#include <iostream>
#include <random>

namespace fh = pixelmaster::graph::face_highlight_cutoff;
namespace {
using Bins = std::array<float, 256>;
uint64_t cases = 0, rejections = 0, all_bin_witnesses = 0, input_hash = 1469598103934665603ull;
void require(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
uint32_t bits(float x) { uint32_t b; std::memcpy(&b, &x, 4); return b; }
float value(uint32_t b) { float x; std::memcpy(&x, &b, 4); return x; }
uint64_t bits(double x) { uint64_t b; std::memcpy(&b, &x, 8); return b; }
struct FloatingState {
  fenv_t environment{};
  unsigned csr = _mm_getcsr();
  FloatingState() {
    require(std::fegetenv(&environment) == 0, "save fenv");
    require(std::fesetround(FE_TONEAREST) == 0, "set nearest even");
    _mm_setcsr(_mm_getcsr() & ~(_MM_ROUND_MASK | (1u << 15) | (1u << 6)));
  }
  ~FloatingState() { std::fesetenv(&environment); _mm_setcsr(csr); }
};
// New source-instruction oracle, not original bytes or original target execution.
int32_t sse_target(int32_t n, float weight) {
  int32_t square = n, target;
  float product = 0;
  asm volatile("imull %[n], %[s]\n\tcvtsi2ss %[s], %[p]\n\t"
               "mulss %[w], %[p]\n\tcvttss2si %[p], %[t]"
               : [s] "+&r"(square), [p] "+&x"(product), [t] "=r"(target)
               : [n] "r"(n), [w] "xm"(weight) : "cc");
  return target;
}
double sse_source(const Bins &bins, int32_t n, float weight) {
  const int32_t target = sse_target(n, weight);
  int32_t sum = 0;
  for (int base = 252; base >= 0; base -= 4) {
    for (int offset = 3; offset >= 0; --offset) {
      int32_t count;
      unsigned char crossing;
      asm volatile("cvttss2si %[v], %[c]\n\taddl %[c], %[s]\n\t"
                   "cmpl %[t], %[s]\n\tsetge %[hit]"
                   : [c] "=&r"(count), [s] "+&r"(sum), [hit] "=qm"(crossing)
                   : [v] "xm"(bins[base + offset]), [t] "r"(target) : "cc");
      if (crossing) {
        const int32_t bin = base + offset;
        double result = 0;
        asm volatile("cvtsi2sd %[bin], %[result]" : [result] "+x"(result) : [bin] "r"(bin));
        return result;
      }
    }
  }
  return 255.0;
}
// Binary80 holds each I32 conversion and binary32 product exactly before an explicit F32 store.
int32_t staged_target(int32_t n, float weight) {
  static_assert(LDBL_MANT_DIG >= 64 && LDBL_MAX_EXP >= 1024, "exact staged reference needs binary80 or wider");
  const uint64_t product = static_cast<uint64_t>(n) * static_cast<uint64_t>(n);
  int64_t square = static_cast<uint32_t>(product);
  if (square > 2147483647ll) square -= 4294967296ll;
  volatile float area = static_cast<float>(static_cast<long double>(square));
  volatile float weighted = static_cast<float>(static_cast<long double>(area) * static_cast<long double>(weight));
  return static_cast<int32_t>(std::trunc(static_cast<double>(weighted)));
}
double staged_source(const Bins &bins, int32_t n, float weight) {
  const int32_t target = staged_target(n, weight);
  int64_t sum = 0;
  for (int bin = 255; bin >= 0; --bin) {
    sum += static_cast<int64_t>(std::trunc(static_cast<double>(bins[bin])));
    if (sum > 2147483647ll) sum -= 4294967296ll;
    if (sum < -2147483648ll) sum += 4294967296ll;
    if (sum >= target) return static_cast<double>(bin);
  }
  return 255.0;
}
void check(const Bins &bins, int32_t n, float weight, int expected = -1) {
  const int rounding = std::fegetround();
  const unsigned controls = _mm_getcsr() & ~0x3fu;
  const double actual = fh::cutoff_supplied_nearest_even(bins, n, weight);
  require(std::isfinite(actual) && actual >= 0.0 && actual <= 255.0 && std::trunc(actual) == actual,
          "cutoff is not exact integral F64 in [0,255]");
  require(actual != 0.0 || bits(actual) == 0, "zero cutoff is not positive zero");
  require(static_cast<double>(static_cast<uint8_t>(actual)) == actual, "checked U8 handoff is not lossless");
  require(bits(actual) == bits(sse_source(bins, n, weight)), "cutoff differs from unrolled SSE source");
  require(bits(actual) == bits(staged_source(bins, n, weight)), "cutoff differs from exact staged reference");
  require(fh::detail::target(n, weight) == sse_target(n, weight), "target differs from SSE source");
  require(sse_target(n, weight) == staged_target(n, weight), "target differs from staged reference");
  if (expected >= 0) require(bits(actual) == bits(static_cast<double>(expected)), "fixed witness differs");
  require(std::fegetround() == rounding && (_mm_getcsr() & ~0x3fu) == controls, "callee changed FP controls");
  input_hash = (input_hash ^ static_cast<uint32_t>(n)) * 1099511628211ull;
  input_hash = (input_hash ^ bits(weight)) * 1099511628211ull;
  for (float bin : bins) input_hash = (input_hash ^ bits(bin)) * 1099511628211ull;
  ++cases;
}
template<class F> void rejects(F f) {
  const int rounding = std::fegetround();
  const unsigned controls = _mm_getcsr() & ~0x3fu;
  bool rejected = false;
  try { f(); } catch (const std::invalid_argument &) { rejected = true; }
  require(rejected, "invalid input or profile accepted");
  require(std::fegetround() == rounding && (_mm_getcsr() & ~0x3fu) == controls, "FP controls changed on rejection");
  ++rejections;
}
void run() {
  const std::array<uint32_t, 3> weights{0x3d23d70a, 0x3c23d70a, 0x3ca3d70a};
  const std::array<double, 3> decimals{0.0399999991059303283691, 0.00999999977648258209229, 0.0199999995529651641846};
  const std::array<int32_t, 3> targets{40000, 10000, 20000};
  Bins bins{};
  for (unsigned config = 0; config < 3; ++config) {
    float parsed = 0;
    asm volatile("cvtsd2ss %[d], %[f]" : [f] "+x"(parsed) : [d] "xm"(decimals[config]));
    require(bits(parsed) == weights[config], "source config F64 to F32 bits differ");
    const float w = value(weights[config]);
    require(sse_target(1000, w) == targets[config], "selected source target differs");
    require(static_cast<int32_t>(1000000.0 * static_cast<double>(w)) == targets[config] - 1,
            "witness no longer distinguishes F32 multiply from F64 multiply");
    for (int k = 0; k < 256; ++k) {
      bins.fill(0);
      bins[k] = static_cast<float>(targets[config]);
      check(bins, 1000, w, k);
      ++all_bin_witnesses;
    }
    bins.fill(0);
    check(bins, 1000, w, 255); // Unreachable target retains F64 fallback255.
    check(bins, 1000, 0.0f, 255); // Zero target still consumes bin255, then first crossing.
    check(bins, 1000, -0.0f, 255);
    for (float bw : {std::nextafter(w, 0.0f), w, std::nextafter(w, 1.0f)}) {
      const int32_t t = sse_target(1000, bw);
      for (float count : {std::nextafter(static_cast<float>(t), 0.0f), static_cast<float>(t),
                          std::nextafter(static_cast<float>(t), INFINITY), static_cast<float>(t) + 0.75f}) {
        bins.fill(0); bins[255] = count; bins[254] = 1;
        check(bins, 1000, bw);
      }
    }
    bins.fill(0); bins[255] = -2147483648.0f; bins[254] = -2147483648.0f;
    bins[253] = static_cast<float>(targets[config]);
    check(bins, 1000, w, 253); // Low32 ADD wraps twice before a signed crossing.
  }
  for (int32_t n : {1, 2, 3, 4095, 4096, 4097, 46340, 46341, 65535, 65536, 65537, 2147483647}) {
    for (uint32_t wb : weights) {
      for (float w : {value(wb), -value(wb), value(1), value(0x80000001)}) {
        bins.fill(0);
        for (int k = 0; k < 256; ++k) bins[k] = (k & 1) ? 1024.75f : -256.875f;
        check(bins, n, w);
      }
    }
  }
  const std::array<uint32_t, 18> bin_edges{0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x807fffff,
      0x00800000, 0x80800000, 0x3f7fffff, 0xbf7fffff, 0x3f800000, 0xbf800000,
      0x3f800001, 0xbf800001, 0x4effffff, 0xceffffff, 0xcf000000, 0x477fff80};
  for (uint32_t b : bin_edges) {
    bins.fill(value(b)); check(bins, 1000, value(weights[0]));
  }
  std::mt19937 random(0x806871);
  for (unsigned i = 0; i < 2048; ++i) {
    for (float &bin : bins) {
      uint32_t b = random();
      if ((b & 0x7fffffffu) >= 0x4f000000u) b = (b & 0x80000000u) | (b & 0x4effffffu);
      bin = value(b);
    }
    const int32_t n = static_cast<int32_t>(random() % 2147483647u + 1u);
    check(bins, n, value(weights[i % 3]));
  }
  // All invalid-bin positions are rejected, even after an otherwise immediate first hit.
  for (uint32_t bad : {0x7fc00000u, 0xffc00000u, 0x7f800001u, 0x7f800000u,
                        0xff800000u, 0x4f000000u, 0xcf000001u}) {
    for (unsigned k = 0; k < 256; ++k) {
      bins.fill(0); bins[k] = value(bad);
      rejects([&] { fh::cutoff_supplied_nearest_even(bins, 1000, 0); });
    }
  }
  bins.fill(0);
  for (int32_t n : {0, -1, -2147483647 - 1})
    rejects([&] { fh::cutoff_supplied_nearest_even(bins, n, 0.04f); });
  for (uint32_t bad : {0x7fc00000u, 0x7f800001u, 0x7f800000u, 0xff800000u, 0x7f7fffffu, 0xff7fffffu})
    rejects([&] { fh::cutoff_supplied_nearest_even(bins, 1000, value(bad)); });
  for (float w : {2147.483648f, -2147.484f})
    rejects([&] { fh::cutoff_supplied_nearest_even(bins, 1000, w); });
  // Product conversion endpoints and their neighboring representable values.
  for (float w : {2147483520.0f, -2147483648.0f, std::nextafter(-2147483648.0f, 0.0f)})
    check(bins, 1, w);
  for (float w : {2147483648.0f, std::nextafter(-2147483648.0f, -INFINITY)})
    rejects([&] { fh::cutoff_supplied_nearest_even(bins, 1, w); });
  const unsigned csr = _mm_getcsr();
  for (int mode : {FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
    require(std::fesetround(mode) == 0, "set incompatible fenv");
    _mm_setcsr(csr);
    rejects([&] { fh::cutoff_supplied_nearest_even(bins, 1000, .04f); });
    require(std::fesetround(FE_TONEAREST) == 0, "restore fenv"); _mm_setcsr(csr);
  }
  for (unsigned mode : {unsigned(_MM_ROUND_DOWN), unsigned(_MM_ROUND_UP), unsigned(_MM_ROUND_TOWARD_ZERO),
                        1u << 15, 1u << 6, (1u << 15) | (1u << 6)}) {
    _mm_setcsr(csr | mode);
    rejects([&] { fh::cutoff_supplied_nearest_even(bins, 1000, .04f); });
    _mm_setcsr(csr);
  }
}
} // namespace
int main() {
  const int rounding = std::fegetround();
  const unsigned csr = _mm_getcsr();
  try {
    { FloatingState state; run(); }
    require(std::fegetround() == rounding && _mm_getcsr() == csr, "test failed to restore FP state");
    std::cout << "{\"status\":\"PASS\",\"oracle\":\"new_source_SSE_and_exact_staged_only\",\"cases\":" << cases
              << ",\"cutoff_F64_bit_comparisons\":" << cases * 2
              << ",\"target_I32_comparisons\":" << cases * 2
              << ",\"all_bin_witnesses\":" << all_bin_witnesses << ",\"rejections\":" << rejections
              << ",\"input_hash\":" << input_hash << ",\"floating_state_restored\":true}\n";
    return 0;
  } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
