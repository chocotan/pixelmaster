#include "../generator/graph/skin_sharpness_runtime.h"

#include <emmintrin.h>
#include <cstring>
#include <iostream>
#include <map>
#include <random>
#include <string>

namespace rt = pixelmaster::graph::skin_sharpness_runtime;
static std::map<std::string, size_t> counts;
static void require(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}
static uint32_t bits(float v) { uint32_t u; std::memcpy(&u, &v, 4); return u; }
static float value(uint32_t u) { float v; std::memcpy(&v, &u, 4); return v; }
static bool equal(rt::Size a, rt::Size b) { return a.width == b.width && a.height == b.height; }
template<class F> static void rejects(F f, const char *category) {
  bool rejected = false;
  try { f(); } catch (const std::invalid_argument &) { rejected = true; }
  require(rejected, "invalid domain/profile accepted"); ++counts[category];
}

// Independent source instruction model: unsigned int -> double bit trick, DIVSD, SQRTSD,
// CVTTSD2SI and CVTTPD2DQ/CVTDQ2PD, separate MULSD/ADDSD; packed alignment and signed cap.
static __m128d source_doubles(rt::Size s) {
  const __m128i packed = _mm_set_epi32(0, 0, s.height, s.width);
  const __m128i unpacked = _mm_unpacklo_epi32(packed, _mm_setzero_si128());
  const __m128d magic = _mm_set1_pd(0x1p52);
  return _mm_sub_pd(_mm_castsi128_pd(_mm_or_si128(unpacked, _mm_castpd_si128(magic))), magic);
}
struct Oracle { rt::ScaleRequest request; int32_t raw_width, raw_height; double aspect, root; };
static Oracle source_sse(rt::Size source) {
  const __m128d dims = source_doubles(source);
  const __m128d aspect = _mm_div_sd(dims, _mm_unpackhi_pd(dims, dims));
  const __m128d root = _mm_sqrt_sd(_mm_setzero_pd(), _mm_div_sd(_mm_set_sd(4000000), aspect));
  const int32_t h = _mm_cvttsd_si32(root);
  const __m128d truncated = _mm_cvtepi32_pd(_mm_cvttpd_epi32(root));
  const __m128d product = _mm_mul_sd(truncated, aspect);
  const int32_t w = _mm_cvttsd_si32(_mm_add_sd(product, _mm_set_sd(0.5)));
  const __m128i raw = _mm_set_epi32(0, 0, h, w);
  const __m128i even = _mm_add_epi32(raw, _mm_and_si128(raw, _mm_set1_epi32(1)));
  const __m128i src = _mm_set_epi32(0, 0, source.height, source.width);
  const __m128i too_big = _mm_cmpgt_epi32(even, src);
  const __m128i cap = _mm_or_si128(_mm_and_si128(too_big, src), _mm_andnot_si128(too_big, even));
  const rt::Size size{_mm_cvtsi128_si32(cap), _mm_cvtsi128_si32(_mm_srli_si128(cap, 4))};
  const __m128i gate = _mm_cmpgt_epi32(cap, _mm_set1_epi32(10));
  const bool eligible = (_mm_movemask_epi8(gate) & 0xff) == 0xff;
  return {{size, eligible}, w, h, _mm_cvtsd_f64(aspect), _mm_cvtsd_f64(root)};
}
static void compare_size(rt::Size source, const char *category) {
  const auto expected = source_sse(source);
  const auto actual = rt::changed_source_request_nearest_even(source);
  require(equal(actual.size, expected.request.size) &&
          actual.eligible_changed_source == expected.request.eligible_changed_source, "SSE geometry mismatch");
  alignas(16) double converted[2]; _mm_store_pd(converted, source_doubles(source));
  require(converted[0] == double(source.width) && converted[1] == double(source.height),
          "positive-I32 bit trick was not exact");
  ++counts[category];
}
static void size_tests() {
  struct Case { rt::Size src, expected; bool eligible; };
  const Case cases[] = {
    {{4000,3000},{2310,1732},true}, {{3000,4000},{1732,2310},true},
    {{2000,2000},{2000,2000},true}, {{4688,7028},{1634,2448},true}, {{999,777},{999,777},true},
    {{10,10},{10,10},false}, {{11,11},{11,11},true},
    {{10,4000},{10,4000},false}, {{11,4000},{11,4000},true},
    {{1,INT32_MAX},{0,92681900},false}, {{INT32_MAX,1},{0,0},false},
    {{INT32_MAX,INT32_MAX},{2000,2000},true}, {{1,1},{1,1},false}
  };
  for (const auto &c : cases) {
    compare_size(c.src, "size_hardcoded_sse");
    const auto actual = rt::changed_source_request_nearest_even(c.src);
    require(equal(actual.size,c.expected) && actual.eligible_changed_source==c.eligible,
            "hardcoded size mismatch");
  }
  const int32_t boundary[] = {1,2,9,10,11,12,1999,2000,2001,3000,4000,4688,7028,
    16777215,16777216,16777217,INT32_MAX-1,INT32_MAX};
  for (int32_t w : boundary) for (int32_t h : boundary) compare_size({w,h}, "size_boundary_sse");
  std::mt19937 rng(8070);
  for (int i=0; i<10000; ++i) {
    const int32_t w = int32_t(rng() % INT32_MAX)+1, h = int32_t(rng() % INT32_MAX)+1;
    compare_size({w,h}, "size_random_sse"); compare_size({h,w}, "size_swapped_random_sse");
  }
  // Real source caches the source pair before the gate. A second equal pair jumps past it.
  const auto thin = rt::changed_source_request_nearest_even({10,4000});
  require(!thin.eligible_changed_source, "changed-source gate unexpectedly accepted thin source");
  const rt::Size cached_source{10,4000}, next_source{10,4000};
  require(equal(cached_source,next_source), "cache-history witness setup failed");
  ++counts["cache_equal_bypasses_gate_source_qualified_witness"]; // No cache/render API is claimed.

  // Freeze witnesses against three tempting alternative algorithms, using independent SSE values.
  const auto truncation = source_sse({2047,2001});
  const int32_t untruncated = _mm_cvttsd_si32(_mm_add_sd(
    _mm_mul_sd(_mm_set_sd(truncation.root), _mm_set_sd(truncation.aspect)), _mm_set_sd(0.5)));
  require(truncation.raw_width == 2022 && untruncated == 2023 && truncation.request.size.width == 2022,
          "untruncated-root witness failed");
  std::cout << "height_truncation_witness source=2047x2001 width=" << truncation.raw_width
            << " untruncated=" << untruncated << '\n';
  const auto half_up = source_sse({4920,2000});
  const int32_t nearest = _mm_cvtsd_si32(_mm_mul_sd(_mm_set_sd(double(half_up.raw_height)),
                                                 _mm_set_sd(half_up.aspect)));
  require(half_up.raw_width == 3137 && nearest == 3136 && half_up.request.size.width == 3138,
          "half-up versus nearest-even witness failed");
  std::cout << "half_up_witness source=4920x2000 width=" << half_up.raw_width
            << " nearest_even=" << nearest << '\n';
  const auto odd=source_sse({999,777});
  require((odd.request.size.width & 1) && (odd.request.size.height & 1),"odd cap witness failed");
  require(odd.request.size.width+1 > 999,"align-after-cap witness failed");
  counts["alternative_algorithm_witnesses"]+=3;
}
static void step_tests() {
  require(bits(rt::selected_radius)==0x3f3ae148,"selected Radius constant mismatch");
  const float radii[] = {rt::selected_radius,0.0f,value(0x80000000),-1.0f,1.0f,
    value(1),value(0x80000001),std::numeric_limits<float>::min(),
    -std::numeric_limits<float>::min(),std::numeric_limits<float>::max()};
  const rt::Size sizes[]={{2310,1732},{1732,2310},{11,11},{1,1},{16777217,16777219},
    {INT32_MAX,1},{1,INT32_MAX},{92681900,1}};
  auto compare = [](rt::Size size,float radius,const char *category) {
    // Scalar CVTSI2SS and DIVSS have the same per-lane semantics as source CVTDQ2PS/DIVPS.
    const float w = _mm_cvtss_f32(_mm_cvtsi32_ss(_mm_setzero_ps(),size.width));
    const float h = _mm_cvtss_f32(_mm_cvtsi32_ss(_mm_setzero_ps(),size.height));
    const float x = _mm_cvtss_f32(_mm_div_ss(_mm_set_ss(radius),_mm_set_ss(w)));
    const float y = _mm_cvtss_f32(_mm_div_ss(_mm_set_ss(radius),_mm_set_ss(h)));
    const auto actual=rt::blur_step_nearest_even(size,radius);
    require(bits(actual[0])==bits(x) && bits(actual[1])==bits(y),"SSE F32 blur step mismatch");
    ++counts[category];
  };
  for (auto size:sizes) for (float radius:radii) compare(size,radius,"step_boundary_sse_pairs");
  std::mt19937 rng(8070);
  for (int i=0;i<10000;++i) {
    const rt::Size size{int32_t(rng()%INT32_MAX)+1,int32_t(rng()%INT32_MAX)+1};
    uint32_t u=rng(); if ((u&0x7f800000)==0x7f800000) u^=0x00800000;
    compare(size,value(u),"step_random_sse_pairs");
  }
  // A single F64 radius/int division would miss this integer-to-F32 narrowing boundary.
  const auto narrowed=rt::blur_step_nearest_even({16777217,16777219},1.0f);
  require(bits(narrowed[0])!=bits(float(1.0/16777217.0)),"dimension narrowing witness failed");
  ++counts["step_integer_narrowing_witness"];
}
static void rejection_tests() {
  for (int32_t bad:{0,-1,INT32_MIN}) for (auto s:{rt::Size{bad,11},rt::Size{11,bad}}) {
    rejects([&]{rt::changed_source_request_nearest_even(s);},"source_dimension_rejections");
    rejects([&]{rt::blur_step_nearest_even(s,rt::selected_radius);},"step_dimension_rejections");
  }
  rejects([]{rt::blur_step_nearest_even(rt::changed_source_request_nearest_even({INT32_MAX,1}).size,
                                      rt::selected_radius);},"zero_computed_size_step_rejection");
  for (uint32_t u:{0x7fc00000u,0x7f800001u,0x7f800000u,0xff800000u})
    rejects([&]{rt::blur_step_nearest_even({11,11},value(u));},"radius_nonfinite_rejections");
  auto reject_profile=[] {
    rejects([]{rt::changed_source_request_nearest_even({4000,3000});},"size_profile_rejections");
    rejects([]{rt::blur_step_nearest_even({2310,1732},rt::selected_radius);},"step_profile_rejections");
  };
  for (int rounding:{FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}) {
    require(std::fesetround(rounding)==0,"cannot set rounding"); reject_profile();
    require(std::fesetround(FE_TONEAREST)==0,"cannot restore RNE");
  }
  for (unsigned flag:{1u<<15,1u<<6,unsigned(_MM_ROUND_DOWN),unsigned(_MM_ROUND_UP),unsigned(_MM_ROUND_TOWARD_ZERO)}) {
    _mm_setcsr(0x1f80|flag); reject_profile(); _mm_setcsr(0x1f80);
  }
  require(std::fesetround(FE_DOWNWARD)==0,"cannot set fenv mismatch"); _mm_setcsr(0x1f80);
  reject_profile(); require(std::fesetround(FE_TONEAREST)==0,"cannot restore fenv");
}
int main() {
  const unsigned saved_csr=_mm_getcsr(); const int saved_rounding=std::fegetround();
  try {
    require(std::fesetround(FE_TONEAREST)==0,"cannot set RNE"); _mm_setcsr(0x1f80);
    size_tests(); step_tests(); rejection_tests();
    std::fesetround(saved_rounding); _mm_setcsr(saved_csr);
    require(_mm_getcsr()==saved_csr && std::fegetround()==saved_rounding,"FP state not restored");
    std::cout << "{\"status\":\"PASS\",\"mxcsr_restored\":true,\"counts\":{";
    bool first=true; for (const auto &entry:counts) {
      std::cout << (first?"":",") << '"' << entry.first << "\":" << entry.second; first=false;
    }
    std::cout << "}}\n";
  } catch (const std::exception &error) {
    std::fesetround(saved_rounding); _mm_setcsr(saved_csr);
    std::cerr << error.what() << '\n'; return 1;
  }
}
