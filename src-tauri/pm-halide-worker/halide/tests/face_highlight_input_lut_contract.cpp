#include "../generator/graph/face_highlight_input_lut.h"
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <iostream>
#include <stdexcept>

namespace lut = pixelmaster::graph::face_highlight_input_lut;
namespace {
void require(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, sizeof u); return u; }
struct FloatingState {
  fenv_t environment{};
  unsigned csr = _mm_getcsr();
  FloatingState() {
    require(std::fegetenv(&environment) == 0, "save fenv");
    require(std::fesetround(FE_TONEAREST) == 0, "select nearest even");
    _mm_setcsr(_mm_getcsr() & ~(_MM_ROUND_MASK | (1u << 15) | (1u << 6)));
  }
  ~FloatingState() { std::fesetenv(&environment); _mm_setcsr(csr); }
};
// Newly authored source-operation oracle: no original target code or instruction bytes.
__m128 sse_selected(__m128i indices) {
  const __m128 x = _mm_cvtepi32_ps(indices);
  const __m128 denominator = _mm_set1_ps(255.0f);
  const __m128 scale = _mm_set1_ps(0.0078125f);
  const __m128 twice = _mm_add_ps(x, x);
  const __m128 normalized = _mm_div_ps(x, denominator);
  const __m128 polynomial = _mm_add_ps(
      _mm_mul_ps(_mm_sub_ps(denominator, twice), _mm_mul_ps(normalized, normalized)),
      _mm_mul_ps(_mm_mul_ps(x, x), scale));
  const __m128 radical = _mm_add_ps(
      _mm_mul_ps(_mm_add_ps(twice, _mm_set1_ps(-255.0f)), _mm_sqrt_ps(normalized)),
      _mm_mul_ps(_mm_mul_ps(_mm_sub_ps(denominator, x), x), scale));
  // The source compares unsigned QWORD counters <129; all counters here are 0..255.
  const __m128 mask = _mm_castsi128_ps(_mm_cmplt_epi32(indices, _mm_set1_epi32(129)));
  return _mm_or_ps(_mm_and_ps(mask, polynomial), _mm_andnot_ps(mask, radical));
}
float staged_selected(int n) {
  // Volatile stores enforce each original binary32 stage independently of SSE grouping.
  volatile float x = static_cast<float>(n);
  volatile float twice = x + x;
  volatile float normalized = x / 255.0f;
  if (n < 129) {
    volatile float a = 255.0f - twice;
    volatile float square = normalized * normalized;
    volatile float term1 = a * square;
    volatile float square_x = x * x;
    volatile float term2 = square_x * 0.0078125f;
    volatile float result = term1 + term2;
    return result;
  }
  volatile float a = twice + -255.0f;
  volatile float root = std::sqrt(normalized);
  volatile float term1 = a * root;
  volatile float b = 255.0f - x;
  volatile float product = b * x;
  volatile float term2 = product * 0.0078125f;
  volatile float result = term1 + term2;
  return result;
}
}
int main() {
  try {
    const int previous_rounding = std::fegetround();
    const unsigned previous_csr = _mm_getcsr();
    uint64_t hash = 1469598103934665603ull;
    unsigned table_comparisons = 0, float_comparisons = 0, low = 0, high = 0;
    unsigned nonidentity = 0, noninvert = 0;
    {
      FloatingState state;
      for (int base = 0; base < 256; base += 16) {
        const __m128 f0 = sse_selected(_mm_setr_epi32(base, base+1, base+2, base+3));
        const __m128 f1 = sse_selected(_mm_setr_epi32(base+4, base+5, base+6, base+7));
        const __m128 f2 = sse_selected(_mm_setr_epi32(base+8, base+9, base+10, base+11));
        const __m128 f3 = sse_selected(_mm_setr_epi32(base+12, base+13, base+14, base+15));
        // Source 0x143e29f6d..0x143e29faf: truncation, signed16 saturation, unsigned8 saturation.
        const __m128i packed = _mm_packus_epi16(
            _mm_packs_epi32(_mm_cvttps_epi32(f0), _mm_cvttps_epi32(f1)),
            _mm_packs_epi32(_mm_cvttps_epi32(f2), _mm_cvttps_epi32(f3)));
        alignas(16) uint8_t oracle[16];
        _mm_store_si128(reinterpret_cast<__m128i *>(oracle), packed);
        alignas(16) float selected[16];
        _mm_store_ps(selected, f0); _mm_store_ps(selected+4, f1);
        _mm_store_ps(selected+8, f2); _mm_store_ps(selected+12, f3);
        for (int lane = 0; lane < 16; ++lane) {
          const int n = base + lane;
          const float staged = staged_selected(n);
          require(bits(staged) == bits(selected[lane]), "source staged F32 and SSE differ");
          ++float_comparisons;
          require(std::isfinite(staged) && staged >= 0.0f && staged <= 255.0f,
                  "initializer profile left finite nonsaturating range");
          const int truncated = static_cast<int>(std::trunc(staged));
          const uint8_t staged_byte = static_cast<uint8_t>(std::clamp(std::clamp(truncated,-32768,32767),0,255));
          require(lut::table_nearest_even[n] == oracle[lane], "table differs from source SSE initializer");
          require(lut::table_nearest_even[n] == staged_byte, "table differs from scalar staged initializer");
          table_comparisons += 2;
          n < 129 ? ++low : ++high;
          nonidentity += oracle[lane] != n;
          noninvert += oracle[lane] != 255-n;
          hash = (hash ^ oracle[lane]) * 1099511628211ull;
        }
      }
      require(lut::table_nearest_even[0] == 0 && lut::table_nearest_even[128] == 127 &&
              lut::table_nearest_even[129] == 129 && lut::table_nearest_even[255] == 255,
              "endpoint or source branch witness differs");
      require(nonidentity > 200 && noninvert > 200, "identity/inversion incorrectly substitutes table");
    }
    require(std::fegetround() == previous_rounding && _mm_getcsr() == previous_csr, "FP state not restored");
    std::cout << "{\"status\":\"PASS\",\"oracle\":\"new_source_SSE_and_staged_F32_not_original_execution\","
              << "\"table_size\":256,\"table_U8_comparisons\":" << table_comparisons
              << ",\"selected_F32_bit_comparisons\":" << float_comparisons
              << ",\"lower_branch_indices\":" << low << ",\"upper_branch_indices\":" << high
              << ",\"nonidentity_witnesses\":" << nonidentity
              << ",\"noninversion_witnesses\":" << noninvert
              << ",\"input_hash\":" << hash
              << ",\"floating_state_restored\":true,\"original_Windows_FP_observed\":false,"
              << "\"image_producer_qualified\":false,\"full_mask_qualified\":false}\n";
    return 0;
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
