#include "../generator/graph/bright_eye_uniforms.h"
#include <cstring>
#include <iostream>
#include <random>
#include <emmintrin.h>

namespace be = pixelmaster::graph::bright_eye_controls;
namespace bu = pixelmaster::graph::bright_eye_uniforms;
namespace {
uint64_t lanes = 0, cases = 0, overflows = 0, rejections = 0;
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
  bool rejected = false;
  try { f(); } catch (const std::invalid_argument &) { rejected = true; }
  require(rejected, "unsupported domain accepted"); ++rejections;
}
// Newly compiled source SSE oracle; no original target code is executed.
float convert(int32_t x) {
  float f;
  asm volatile("cvtsi2ss %1, %0" : "=x"(f) : "r"(x)); return f;
}
float divide(float a, float b) {
  asm volatile("divss %1, %0" : "+x"(a) : "x"(b)); return a;
}
float multiply(float a, float b) {
  asm volatile("mulss %1, %0" : "+x"(a) : "x"(b)); return a;
}
using Fields = std::array<float, 10>;
Fields fields(const bu::ScalarUniforms &u) {
  return {u.alpha,u.white,u.other,u.highlight,u.sat,u.sharp_alpha,
          u.sharp_threshold,u.sharp_factor,u.normalizedSharpStep[0],u.normalizedSharpStep[1]};
}
Fields source(float parent, float white, float other, float high, int32_t w, int32_t h) {
  const float threshold = divide(convert(13), value(0x437f0000));
  const float count = multiply(convert(211), value(0x3c23d70a));
  __m128 children = _mm_setr_ps(other, 71, 73, 79), highlight = _mm_set_ss(high);
  __m128 factors = _mm_setr_ps(value(0x3f28f5c3), 8, threshold, count);
  const __m128 high_factor = _mm_set_ss(value(0x3fe51eb8));
  // Original 143d32a87/aa3/aa7: interleave OTHER,HIGH and SHARP,HIGH_FACTOR before MULPS.
  asm volatile("unpcklps %1, %0" : "+x"(children) : "x"(highlight));
  asm volatile("unpcklps %1, %0" : "+x"(factors) : "x"(high_factor));
  asm volatile("mulps %1, %0" : "+x"(children) : "x"(factors));
  float products[4]; _mm_storeu_ps(products, children);
  const float wf = convert(w), hf = convert(h);
  const float dx = divide(8, wf), dy = divide(8, hf);
  return {parent,white,other,products[1],value(0x3f028f5c),products[0],threshold,count,dx,dy};
}
void check(const be::Degrees &d, be::ParentAlphas p, int32_t w, int32_t h) {
  // Explicitly sequenced independent source calls; RNG never appears in function arguments.
  const Fields left = source(p[0],d[1],d[2],d[3],w,h);
  const Fields right = source(p[1],d[5],d[6],d[7],w,h);
  if (!std::isfinite(left[3]) || !std::isfinite(right[3])) {
    rejects([&]{ bu::prepare_selected_uniforms_nearest_even(d,p,w,h); }); ++overflows; return;
  }
  const auto actual = bu::prepare_selected_uniforms_nearest_even(d,p,w,h);
  const std::array<Fields,2> expected{left,right};
  for (size_t eye=0;eye<2;++eye) {
    const auto observed = fields(actual[eye]);
    for (size_t i=0;i<observed.size();++i) {
      require(bits(observed[i])==bits(expected[eye][i]), "source uniform lane bits differ"); ++lanes;
    }
  }
  ++cases;
}
void run() {
  const be::Degrees sentinels{value(0x3d123456),value(0x3e234567),value(0x3f345678),value(0x3f456789),
      value(0x3d56789a),value(0x3e6789ab),value(0x3f789abc),value(0x3f89abcd)};
  const be::ParentAlphas parents{value(0x3e9abcde),value(0xbfabcdef)};
  check(sentinels,parents,7,11);
  auto u = bu::prepare_selected_uniforms_nearest_even(sentinels,parents,7,11);
  const auto constants = bu::prepare_selected_uniforms_nearest_even(be::Degrees{1,1,1,1,1,1,1,1},{1,1},1,1);
  require(bits(constants[0].sharp_alpha)==0x3f28f5c3 && bits(constants[0].highlight)==0x3fe51eb8 &&
          bits(constants[0].sat)==0x3f028f5c, "selected exact F32 factors");
  require(bits(constants[0].sharp_threshold)==0x3d50d0d1 && bits(constants[0].sharp_factor)==0x40070a3d,
          "selected integer conversion and parser arithmetic bits");
  require(bits(constants[0].normalizedSharpStep[0])==0x41000000, "physical radius8");
  for (size_t lane : {size_t(1),size_t(2),size_t(3),size_t(5),size_t(6),size_t(7)}) {
    auto d=sentinels; d[lane]=-3.25f;
    check(d,parents,7,11);
    const auto changed=bu::prepare_selected_uniforms_nearest_even(d,parents,7,11);
    for (size_t eye=0;eye<2;++eye) {
      const auto a=fields(u[eye]), b=fields(changed[eye]);
      for (size_t i=0;i<a.size();++i) {
        const bool bound = eye==lane/4 && ((lane%4==1 && i==1) ||
            (lane%4==2 && (i==2 || i==5)) || (lane%4==3 && i==3));
        require((bits(a[i])!=bits(b[i]))==bound, "child/per-eye independence");
      }
    }
  }
  for (size_t eye=0;eye<2;++eye) {
    auto p=parents; p[eye]=-0.0f;
    const auto changed=bu::prepare_selected_uniforms_nearest_even(sentinels,p,7,11);
    for (size_t e=0;e<2;++e) {
      const auto a=fields(u[e]), b=fields(changed[e]);
      for (size_t i=0;i<a.size();++i)
        require((bits(a[i])!=bits(b[i]))==(e==eye && i==0), "parent only binds E");
    }
  }
  const std::array<uint32_t,20> edges{0,0x80000000,1,0x80000001,0x007fffff,0x807fffff,
      0x00800000,0x80800000,0x3f7fffff,0x3f800000,0x3f800001,0xbf800000,0x40000000,
      0xc0000000,0x7f7fffff,0xff7fffff,0x3eaaaaab,0x3f4ccccc,0x7e800000,0xfe800000};
  for (uint32_t b : edges) for (size_t lane=0;lane<8;++lane) {
    auto d=sentinels;d[lane]=value(b);check(d,parents,7,11);
  }
  for (uint32_t b : edges) for (size_t eye=0;eye<2;++eye) {
    auto p=parents;p[eye]=value(b);check(sentinels,p,16777217,INT32_MAX);
  }
  for (const be::ParentAlphas p : {be::ParentAlphas{0,-0.0f},be::ParentAlphas{-0.0f,0}}) {
    check(sentinels,p,7,11);
    const auto z=bu::prepare_selected_uniforms_nearest_even(sentinels,p,7,11);
    require(bits(z[0].alpha)==bits(p[0]) && bits(z[1].alpha)==bits(p[1]) && z[0].highlight!=0,
            "inactive/missing resolved parents still prepare child scalars");
  }
  auto zero=sentinels;zero[1]=zero[2]=zero[3]=zero[5]=zero[6]=zero[7]=-0.0f;
  check(zero,{-0.0f,0},INT32_MAX,16777217);
  const auto z=bu::prepare_selected_uniforms_nearest_even(zero,{-0.0f,0},INT32_MAX,16777217);
  for (float f : {z[0].alpha,z[0].white,z[0].other,z[0].sharp_alpha,z[0].highlight})
    require(bits(f)==0x80000000, "negative zero must survive copied fields/products");
  require(bits(z[0].normalizedSharpStep[0])==0x31800000 &&
          bits(z[0].normalizedSharpStep[1])==0x35000000, "I32 first narrows to F32 before radius division");
  require(bits(static_cast<float>(8.0/16777217.0))!=bits(z[0].normalizedSharpStep[1]), "F64 order witness");
  const float nan=std::numeric_limits<float>::quiet_NaN(), inf=std::numeric_limits<float>::infinity();
  auto unused=sentinels;unused[0]=nan;unused[4]=nan;check(unused,parents,7,11);
  check(be::Degrees{nan,-2,3,4,nan,5,-6,7},{0,-0.0f},1,1);
  for (size_t lane : {size_t(3),size_t(7)}) {
    auto huge=sentinels;huge[lane]=value(0x7f7fffff);check(huge,{0,-0.0f},7,11);
  }
  for (float bad : {nan,inf,-inf}) {
    for (size_t lane : {size_t(1),size_t(2),size_t(3),size_t(5),size_t(6),size_t(7)}) {
      auto d=sentinels;d[lane]=bad;rejects([&]{bu::prepare_selected_uniforms_nearest_even(d,parents,7,11);});
    }
    for (size_t eye=0;eye<2;++eye) {
      auto p=parents;p[eye]=bad;rejects([&]{bu::prepare_selected_uniforms_nearest_even(sentinels,p,7,11);});
    }
  }
  for (int32_t bad : {0,-1,INT32_MIN}) {
    rejects([&]{bu::prepare_selected_uniforms_nearest_even(sentinels,parents,bad,11);});
    rejects([&]{bu::prepare_selected_uniforms_nearest_even(sentinels,parents,7,bad);});
  }
  std::mt19937 random(0x54e1e2);
  auto finite_random=[&] {
    uint32_t b=random();if ((b&0x7f800000)==0x7f800000) b^=0x00800000;return value(b);
  };
  const uint64_t seeded_target=cases+10000;
  while (cases<seeded_target) {
    be::Degrees d{};for (auto &f:d) f=finite_random();
    const float left=finite_random(), right=finite_random();
    const int32_t w=static_cast<int32_t>((random()&0x7fffffff) | 1u);
    const int32_t h=static_cast<int32_t>((random()&0x7fffffff) | 1u);
    check(d,{left,right},w,h);
  }
  const unsigned csr=_mm_getcsr();
  for (int mode : {FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}) {
    require(std::fesetround(mode)==0,"set unsupported fenv");
    rejects([&]{bu::prepare_selected_uniforms_nearest_even(sentinels,parents,7,11);});
    require(std::fesetround(FE_TONEAREST)==0,"restore fenv");_mm_setcsr(csr);
  }
  for (unsigned mode : {unsigned(_MM_ROUND_DOWN),unsigned(_MM_ROUND_UP),unsigned(_MM_ROUND_TOWARD_ZERO),
                         1u<<15,1u<<6,(1u<<15)|(1u<<6)}) {
    _mm_setcsr(csr|mode);
    rejects([&]{bu::prepare_selected_uniforms_nearest_even(sentinels,parents,7,11);});_mm_setcsr(csr);
  }
  require(overflows>0,"finite highlight overflow coverage");
}
}
int main() {
  const int rounding=std::fegetround();const unsigned csr=_mm_getcsr();
  try {
    { FloatingState state;run(); }
    require(std::fegetround()==rounding && _mm_getcsr()==csr,"FP state restoration");
    std::cout << "{\"status\":\"PASS\",\"oracle\":\"newly_compiled_source_SSE_only\",\"finite_cases\":"
              << cases << ",\"uniform_lanes\":" << lanes << ",\"overflow_rejections\":" << overflows
              << ",\"total_rejections\":" << rejections << ",\"floating_state_restored\":true}\n";
    return 0;
  } catch (const std::exception &e) { std::cerr << e.what() << '\n';return 1; }
}
