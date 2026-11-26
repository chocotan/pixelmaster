#include "../generator/graph/bright_eye_projection.h"

#include <emmintrin.h>
#include <cstring>
#include <iostream>
#include <map>
#include <random>
#include <string>

namespace projection = pixelmaster::graph::bright_eye_projection;
static std::map<std::string, size_t> counts;
static void require(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}
static uint32_t bits(float v) { uint32_t u; std::memcpy(&u, &v, 4); return u; }
template<class F> static void rejects(F f, const char *category) {
  bool rejected = false;
  try { f(); } catch (const std::invalid_argument &) { rejected = true; }
  require(rejected, "invalid domain/profile accepted"); ++counts[category];
}
// Original matrix stack stores at rsp+98..d7, including MOVSS memory-load upper-lane clearing.
static std::array<float, 16> source_sse(int32_t width, int32_t height) {
  std::array<float, 16> m;
  const __m128 zero = _mm_setzero_ps();
  _mm_storeu_ps(m.data()+1, zero);                    // c820: +9c
  _mm_storeu_ps(m.data()+6, zero);                    // c828: +b0
  const float negative_one = -1.0f;
  _mm_storel_pi(reinterpret_cast<__m64 *>(m.data()+10), _mm_load_ss(&negative_one));
  __m128 dims = _mm_cvtepi32_ps(_mm_set_epi32(0, 0, height, width));
  const __m128 two = _mm_set_ss(2.0f);
  const __m128 sx = _mm_div_ss(two, dims);
  __m128 translations = _mm_div_ps(
      _mm_xor_ps(_mm_castsi128_ps(_mm_set1_epi32(INT32_MIN)), dims), dims);
  dims = _mm_shuffle_ps(dims, dims, 0x55);
  const __m128 sy = _mm_div_ss(two, dims);
  _mm_store_ss(m.data(), sx);                         // c88e: +98
  _mm_store_ss(m.data()+5, sy);                       // c897: +ac
  const __m128 zw = _mm_set_ps(0.0f, 0.0f, 1.0f, -0.0f);
  translations = _mm_castpd_ps(_mm_unpacklo_pd(_mm_castps_pd(translations), _mm_castps_pd(zw)));
  _mm_storeu_ps(m.data()+12, translations);           // c8a8: +c8
  return m;
}
static void compare(int32_t w, int32_t h, const char *category) {
  const auto expected = source_sse(w,h);
  const auto actual = projection::orthographic_nearest_even(w,h);
  for (size_t i=0; i<16; ++i) {
    require(bits(actual[i])==bits(expected[i]), "packed SSE matrix bit mismatch");
    ++counts["float_lanes_compared"];
  }
  require(bits(actual[10])==0xbf800000u && bits(actual[14])==0x80000000u,
          "z diagonal or signed z translation lost");
  ++counts[category];
}
static void matrix_tests() {
  const uint32_t literal[] = {0x3b800000,0,0,0, 0,0x3c000000,0,0,
                             0,0,0xbf800000,0, 0xbf800000,0xbf800000,0x80000000,0x3f800000};
  const auto power = projection::orthographic_nearest_even(512,256);
  for (size_t i=0; i<16; ++i) require(bits(power[i])==literal[i], "literal 512x256 matrix mismatch");
  ++counts["literal_matrices"];
  const int32_t dimensions[][2] = {{512,256},{640,480},{61,47},{65535,65535},
    {16777217,16777219},{INT32_MAX,INT32_MAX},{1,1},{1,INT32_MAX},{INT32_MAX,1}};
  for (const auto &d : dimensions) compare(d[0],d[1],"boundary_matrices");
  for (int32_t i=1; i<=2050; ++i) compare(i,2051-i,"paired_small_matrices");
  std::mt19937 rng(51);
  for (int i=0; i<10000; ++i) {
    const int32_t w=int32_t(rng()%INT32_MAX)+1, h=int32_t(rng()%INT32_MAX)+1;
    compare(w,h,"random_matrices");
  }
  const auto narrowed = source_sse(16777217,16777219);
  volatile double original_width = 16777217.0;
  const float direct = static_cast<float>(2.0/original_width);
  require(bits(narrowed[0])==0x34000000u && bits(direct)==0x33ffffffu,
          "CVTDQ2PS-before-division witness failed");
  ++counts["dimension_narrowing_witnesses"];
  std::cout << "witness W=16777217 source=34000000 direct_f64=33ffffff\n";
}
static void rejection_tests() {
  for (int32_t bad : {0,-1,INT32_MIN}) {
    rejects([&]{projection::orthographic_nearest_even(bad,47);},"dimension_rejections");
    rejects([&]{projection::orthographic_nearest_even(61,bad);},"dimension_rejections");
  }
  auto bad_profile=[] {
    const unsigned csr=_mm_getcsr();
    const int rounding=std::fegetround(), flags=std::fetestexcept(FE_ALL_EXCEPT);
    rejects([]{projection::orthographic_nearest_even(61,47);},"profile_rejections");
    require(_mm_getcsr()==csr && std::fegetround()==rounding &&
            std::fetestexcept(FE_ALL_EXCEPT)==flags,"rejected profile changed floating state");
  };
  for (int mode : {FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}) {
    require(std::fesetround(mode)==0,"cannot set rounding mode"); bad_profile();
    require(std::fesetround(FE_TONEAREST)==0,"cannot restore RNE");
  }
  for (unsigned flag : {1u<<15,1u<<6,unsigned(_MM_ROUND_DOWN),unsigned(_MM_ROUND_UP),
                         unsigned(_MM_ROUND_TOWARD_ZERO)}) {
    _mm_setcsr(0x1f80|flag); bad_profile(); _mm_setcsr(0x1f80);
  }
  require(std::fesetround(FE_DOWNWARD)==0,"cannot set x87 mismatch");
  _mm_setcsr(0x1f80); bad_profile();
  require(std::fesetround(FE_TONEAREST)==0,"cannot restore x87 rounding");
  // Sticky status bits are permitted; controls alone define the selected profile.
  require(std::feraiseexcept(FE_INVALID|FE_DIVBYZERO|FE_INEXACT)==0,"cannot set sticky flags");
  _mm_setcsr(0x1fbf);
  compare(61,47,"sticky_profile_matrices");
  require((_mm_getcsr()&0x3f)==0x3f,"accepted profile cleared sticky flags");
  require(std::feclearexcept(FE_ALL_EXCEPT)==0,"cannot clear flags"); _mm_setcsr(0x1f80);
}
int main() {
  const unsigned saved_csr=_mm_getcsr(); std::fenv_t saved_env;
  if (std::fegetenv(&saved_env)!=0) return 1;
  const int saved_round=std::fegetround(), saved_flags=std::fetestexcept(FE_ALL_EXCEPT);
  try {
    require(std::fesetround(FE_TONEAREST)==0,"cannot set RNE"); _mm_setcsr(0x1f80);
    matrix_tests(); rejection_tests();
    require(std::fesetenv(&saved_env)==0,"cannot restore fenv"); _mm_setcsr(saved_csr);
    require(_mm_getcsr()==saved_csr && std::fegetround()==saved_round &&
            std::fetestexcept(FE_ALL_EXCEPT)==saved_flags,"floating environment not restored");
    std::cout << "{\"status\":\"PASS\",\"floating_state_restored\":true,\"counts\":{";
    bool first=true;
    for (const auto &entry : counts) {
      std::cout << (first?"":",") << '"' << entry.first << "\":" << entry.second; first=false;
    }
    std::cout << "}}\n";
  } catch (const std::exception &error) {
    std::fesetenv(&saved_env); _mm_setcsr(saved_csr);
    std::cerr << error.what() << '\n'; return 1;
  }
}
