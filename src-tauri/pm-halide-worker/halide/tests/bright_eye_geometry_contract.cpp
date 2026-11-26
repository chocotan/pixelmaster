#include "../generator/graph/bright_eye_geometry.h"

#include <algorithm>
#include <emmintrin.h>
#include <cstring>
#include <iostream>
#include <map>
#include <random>
#include <string>

namespace geo = pixelmaster::graph::bright_eye_geometry;
static std::map<std::string, size_t> counts;
static void require(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}
static uint32_t bits(float v) { uint32_t u; std::memcpy(&u, &v, 4); return u; }
static float value(uint32_t u) { float v; std::memcpy(&v, &u, 4); return v; }
template<class F> static void rejects(F f, const char *category) {
  bool rejected = false;
  try { f(); } catch (const std::invalid_argument &) { rejected = true; }
  require(rejected, "invalid domain/profile accepted"); ++counts[category];
}
struct Oracle { std::array<float, 8> positions, local, full; };
// Original packed register lanes/stores, independently of the host corner/UV loop.
static Oracle source_sse(geo::ROI q, int32_t w, int32_t h) {
  const __m128 xy = _mm_set_ps(0, 0, q.y, q.x);
  const __m128 sum = _mm_add_ps(_mm_set_ps(0, 0, q.height, q.width), xy);
  float a[4], b[4], c[4];
  _mm_storeu_ps(a, xy); _mm_storeu_ps(b, sum);
  _mm_storeu_ps(c, _mm_shuffle_ps(sum, sum, 0xe1));
  Oracle o{{{a[0], c[0], c[1], b[1], a[0], a[1], b[0], a[1]}},
           {{0, 1, 1, 1, 0, 0, 1, 0}}, {}};
  const __m128 dims = _mm_cvtepi32_ps(_mm_set_epi32(0, 0, h, w));
  const __m128 reciprocal = _mm_div_ps(_mm_set1_ps(1), _mm_movelh_ps(dims, dims));
  const __m128 uv = _mm_mul_ps(_mm_movelh_ps(sum, xy), reciprocal);
  _mm_storeu_ps(a, _mm_shuffle_ps(uv, uv, 0xe6));
  o.full[0] = a[0]; o.full[1] = a[1];
  _mm_storeu_ps(o.full.data() + 2, uv);
  _mm_storeu_ps(a, _mm_shuffle_ps(uv, uv, 0xec));
  o.full[6] = a[0]; o.full[7] = a[1];
  return o;
}
static void compare(geo::ROI q, int32_t w, int32_t h, const char *category) {
  const auto expected = source_sse(q, w, h);
  const auto actual = geo::prepare_nearest_even(q, w, h);
  for (size_t i = 0; i < 4; ++i) {
    const geo::Point2 p[] = {actual.positions[i], actual.local_uv[i], actual.full_uv[i]};
    const std::array<float, 8> *e[] = {&expected.positions, &expected.local, &expected.full};
    for (int j = 0; j < 3; ++j) {
      require(bits(p[j].x) == bits((*e[j])[2*i]) &&
              bits(p[j].y) == bits((*e[j])[2*i+1]), "packed SSE geometry bit mismatch");
      counts["float_lanes_compared"] += 2;
    }
  }
  ++counts[category];
}
static void geometry_tests() {
  const auto baseline = geo::prepare_nearest_even({16, 32, 128, 64}, 512, 256);
  const geo::Point2 positions[] = {{16,96}, {144,96}, {16,32}, {144,32}};
  const geo::Point2 local[] = {{0,1}, {1,1}, {0,0}, {1,0}};
  const geo::Point2 full[] = {{0.03125f,0.375f}, {0.28125f,0.375f},
                            {0.03125f,0.125f}, {0.28125f,0.125f}};
  for (size_t i = 0; i < 4; ++i) {
    require(bits(baseline.positions[i].x)==bits(positions[i].x) &&
            bits(baseline.positions[i].y)==bits(positions[i].y) &&
            bits(baseline.local_uv[i].x)==bits(local[i].x) &&
            bits(baseline.local_uv[i].y)==bits(local[i].y) &&
            bits(baseline.full_uv[i].x)==bits(full[i].x) &&
            bits(baseline.full_uv[i].y)==bits(full[i].y), "literal power-of-two baseline mismatch");
  }
  ++counts["literal_quad"];
  const geo::ROI rois[] = {{16,32,128,64}, {10,20,100,60}, {-0.0f,-0.0f,6,6},
    {-200,-400,1000,900}, {value(1),value(0x80000001),6.1f,7.3f},
    {0.1f,0.3f,6.1f,7.3f}, {16777216,16777216,7,9},
    {-std::numeric_limits<float>::max(),0,std::numeric_limits<float>::max(),6}};
  const int32_t dims[][2] = {{512,256}, {400,300}, {61,47}, {1,1},
    {16777217,16777219}, {INT32_MAX,INT32_MAX}, {1,INT32_MAX}};
  for (auto q : rois) for (auto &d : dims) compare(q,d[0],d[1],"boundary_quads");
  const auto negative = geo::prepare_nearest_even({-0.0f,-0.0f,6,6},61,47);
  require(bits(negative.positions[2].x)==0x80000000u &&
          bits(negative.full_uv[2].y)==0x80000000u, "signed zero lost");
  const auto sub = geo::prepare_nearest_even({value(1),value(0x80000001),6,6},1,1);
  require(bits(sub.full_uv[2].x)==1 && bits(sub.full_uv[2].y)==0x80000001u,
          "subnormal origins lost");
  const auto outside = geo::prepare_nearest_even({-200,-400,1000,900},61,47);
  require(outside.full_uv[0].x < 0 && outside.full_uv[1].x > 1 &&
          outside.full_uv[2].y < 0, "out-of-frame UVs clamped");
  counts["sign_subnormal_unclamped_witnesses"] += 3;

  // Freeze instruction-model bits, including both tempting arithmetic rewrites.
  const auto added = source_sse({0.1f,0,6.1f,6},7,7);
  const __m128 inv = _mm_div_ps(_mm_set1_ps(1),_mm_set1_ps(7));
  const float distributed = _mm_cvtss_f32(_mm_add_ps(
      _mm_mul_ps(_mm_set1_ps(0.1f),inv), _mm_mul_ps(_mm_set1_ps(6.1f),inv)));
  require(bits(added.full[2])==0x3f62be2cu && bits(distributed)==0x3f62be2du,
          "add-before-normalize witness failed");
  const auto multiplied = source_sse({3,0,6,6},7,7);
  const float divided = _mm_cvtss_f32(_mm_div_ps(_mm_set1_ps(3),_mm_set1_ps(7)));
  require(bits(multiplied.full[0])==0x3edb6db8u && bits(divided)==0x3edb6db7u,
          "reciprocal-then-multiply witness failed");
  compare({0.1f,0,6.1f,6},7,7,"arithmetic_witness_quads");
  compare({3,0,6,6},7,7,"arithmetic_witness_quads");
  std::cout << "witnesses add_source=3f62be2c distributed=3f62be2d "
               "multiply_source=3edb6db8 direct_divide=3edb6db7\n";

  std::mt19937 rng(50);
  auto finite = [&] {
    uint32_t u = rng(); if ((u & 0x7f800000)==0x7f800000) u ^= 0x00800000;
    return value(u);
  };
  for (int i = 0; i < 10000; ++i) {
    const geo::ROI q{finite(),finite(),std::max(6.0f,std::fabs(finite())),
                                      std::max(6.0f,std::fabs(finite()))};
    const int32_t w=int32_t(rng()%INT32_MAX)+1, h=int32_t(rng()%INT32_MAX)+1;
    const auto oracle = source_sse(q,w,h);
    bool valid = true;
    for (float f : oracle.positions) valid &= std::isfinite(f);
    for (float f : oracle.full) valid &= std::isfinite(f);
    if (valid) compare(q,w,h,"random_finite_quads");
    else rejects([&]{geo::prepare_nearest_even(q,w,h);},"random_output_overflow_rejections");
  }
  require(counts["random_finite_quads"] + counts["random_output_overflow_rejections"]==10000,
          "random cases lost");
}
static void rejection_tests() {
  for (int32_t bad : {0,-1,INT32_MIN}) {
    rejects([&]{geo::prepare_nearest_even({0,0,6,6},bad,47);},"dimension_rejections");
    rejects([&]{geo::prepare_nearest_even({0,0,6,6},61,bad);},"dimension_rejections");
  }
  for (uint32_t u : {0x7fc00000u,0x7f800001u,0x7f800000u,0xff800000u})
    for (int field=0; field<4; ++field) {
      float q[] = {0,0,6,6}; q[field]=value(u);
      rejects([&]{geo::prepare_nearest_even({q[0],q[1],q[2],q[3]},61,47);},"nonfinite_roi_rejections");
    }
  for (float bad : {-6.0f,-0.0f,0.0f,5.0f}) {
    rejects([&]{geo::prepare_nearest_even({0,0,bad,6},61,47);},"caller_gate_rejections");
    rejects([&]{geo::prepare_nearest_even({0,0,6,bad},61,47);},"caller_gate_rejections");
  }
  compare({0,0,std::nextafter(5.0f,6.0f),std::nextafter(5.0f,6.0f)},1,1,"strict_gate_boundary");
  const float huge=std::numeric_limits<float>::max();
  rejects([&]{geo::prepare_nearest_even({huge,0,huge,6},1,1);},"corner_overflow_rejections");
  rejects([&]{geo::prepare_nearest_even({0,huge,6,huge},1,1);},"corner_overflow_rejections");
  auto bad_profile=[] {
    const unsigned before=_mm_getcsr();
    rejects([]{geo::prepare_nearest_even({0,0,6,6},61,47);},"profile_rejections");
    require(_mm_getcsr()==before,"rejected profile mutated MXCSR");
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
}
int main() {
  const unsigned saved_csr=_mm_getcsr(); std::fenv_t saved_env;
  if (std::fegetenv(&saved_env)!=0) return 1;
  try {
    require(std::fesetround(FE_TONEAREST)==0,"cannot set RNE"); _mm_setcsr(0x1f80);
    geometry_tests(); rejection_tests();
    require(std::fesetenv(&saved_env)==0,"cannot restore fenv"); _mm_setcsr(saved_csr);
    require(_mm_getcsr()==saved_csr,"entire MXCSR not restored");
    std::cout << "{\"status\":\"PASS\",\"mxcsr_restored\":true,\"counts\":{";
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
