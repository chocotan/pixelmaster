#include "../generator/graph/face_highlight_factors.h"
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include <immintrin.h>

namespace factors = pixelmaster::graph::face_highlight_factors;
static void require(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
static uint32_t bits(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }
static float value(uint32_t u) { float x; std::memcpy(&x, &u, 4); return x; }
static float mul(float a, float b) { return _mm_cvtss_f32(_mm_mul_ss(_mm_set_ss(a), _mm_set_ss(b))); }
// Independent new SSE reference: source map traversal in ascending key order, not native bytes.
static float reference(float d, float blur) {
  const int keys[]{3}; const float factors[]{1.0f};
  for (unsigned i=0; i<1; ++i) {
    float m=0;
    switch (keys[i]) { case 3: m=blur; break; default: throw std::runtime_error("unexpected key"); }
    if (_mm_comigt_ss(_mm_set_ss(1.0f), _mm_set_ss(m))) {
      const float scaled=mul(factors[i],m);
      d=mul(d,scaled);
    }
  }
  return d;
}
// Only already-existing branch selectors are supplied. No age/sex/size producer is reproduced.
static float unit_demographic_reference(float d, int selector, float unconsumed_size) {
  (void)unconsumed_size; // factor+174==1 bypasses this native read at 0x143ad5703.
  switch (selector) { case 0: case 1: case 2: case 3: return mul(d,1.0f); default: return d; }
}
int main() {
 try {
  const unsigned saved=_mm_getcsr(); const int rounding=std::fegetround();
  require(std::fesetround(FE_TONEAREST)==0,"set rounding"); _mm_setcsr(0x1f80);
  uint64_t accepted=0,overflows=0,rejects=0,hash=1469598103934665603ull;
  auto check=[&](float d,float m) {
    const float expected=reference(d,m);
    if (!std::isfinite(expected)) {
      bool rejected=false;try { (void)factors::attenuate_after_demographics_nearest_even(d,m); }
      catch (const std::invalid_argument &) { rejected=true; }
      require(rejected,"finite product overflow accepted");++overflows;return;
    }
    const float actual=factors::attenuate_after_demographics_nearest_even(d,m);
    require(bits(actual)==bits(expected),"source SSE bit mismatch");++accepted;
    hash=(hash^bits(d))*1099511628211ull;hash=(hash^bits(m))*1099511628211ull;
    hash=(hash^bits(actual))*1099511628211ull;
  };
  const std::vector<uint32_t> boundary{0,0x80000000,1,0x80000001,0x007fffff,0x807fffff,
    0x00800000,0x80800000,0x3effffff,0x3f000000,0x3f000001,0x3f7fffff,0x3f800000,
    0x3f800001,0xbf800000,0x40000000,0x7f7fffff,0xff7fffff};
  for (auto d:boundary) for (auto m:boundary) check(value(d),value(m));
  uint32_t state=0x67c8068u;
  auto draw=[&]() { state^=state<<13;state^=state>>17;state^=state<<5;return state; };
  for (unsigned i=0;i<12000;++i) {
    const uint32_t du=draw(),mu=draw();
    const float d=value(du),m=value(mu);
    if (std::isfinite(d)&&std::isfinite(m)) check(d,m);
  }
  // Actual positive-query finite profile, bounded supplied blur, no UI conversion.
  for (unsigned i=0;i<=4096;++i) check(float(i)/4096.0f,float(4096-i)/4096.0f);
  require(bits(factors::attenuate_after_demographics_nearest_even(-0.0f,1.0f))==0x80000000,"bypass -0");
  require(bits(factors::attenuate_after_demographics_nearest_even(0.5f,0.5f))==0x3e800000,"blur1 still attenuates");
  require(bits(factors::attenuate_after_demographics_nearest_even(value(0x7f7fffff),value(0x7f7fffff)))==0x7f7fffff,"unconsumed product");
  require(bits(factors::attenuate_after_demographics_nearest_even(0.5f,1.0f))==0x3f000000,"no Silk .7/.75");
  // Unit factors reduce to identity for every supplied native branch selector in the finite profile.
  for (auto d:boundary) for (int selector=0;selector<5;++selector)
    require(bits(unit_demographic_reference(value(d),selector,value(0x7fc00000)))==d,"unit demographics identity");
  for (auto invalid:{0x7fc00000u,0x7f800000u,0xff800000u}) for (int lane=0;lane<2;++lane) {
    bool rejected=false;
    try { (void)factors::attenuate_after_demographics_nearest_even(lane?0.5f:value(invalid),lane?value(invalid):1.0f); }
    catch (const std::invalid_argument &) { rejected=true; }
    require(rejected,"nonfinite consumed scalar");++rejects;
  }
  for (unsigned mode:{unsigned(_MM_ROUND_DOWN),unsigned(_MM_ROUND_UP),unsigned(_MM_ROUND_TOWARD_ZERO),1u<<15,1u<<6}) {
    _mm_setcsr(0x1f80|mode);bool rejected=false;
    try { (void)factors::attenuate_after_demographics_nearest_even(0.5f,0.5f); }
    catch (const std::invalid_argument &) { rejected=true; }
    require(_mm_getcsr()==(0x1f80|mode),"candidate changed MXCSR");
    _mm_setcsr(0x1f80);require(rejected,"unsupported MXCSR");++rejects;
  }
  for (int mode:{FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}) {
    require(std::fesetround(mode)==0,"set fenv");_mm_setcsr(0x1f80);bool rejected=false;
    try { (void)factors::attenuate_after_demographics_nearest_even(0.5f,0.5f); }
    catch (const std::invalid_argument &) { rejected=true; }
    require(std::fegetround()==mode,"candidate changed fenv");
    require(std::fesetround(FE_TONEAREST)==0,"restore fenv");_mm_setcsr(0x1f80);
    require(rejected,"unsupported fenv");++rejects;
  }
  require(overflows>0,"no overflow coverage");
  require(std::fesetround(rounding)==0,"restore rounding");_mm_setcsr(saved);
  std::cout<<"EXACT_F32 accepted="<<accepted<<" overflow_rejections="<<overflows<<" invalid_profile_rejections="<<rejects<<" fingerprint="<<hash<<"\n";
  return 0;
 } catch (const std::exception &e) { std::cerr<<e.what()<<'\n';return 1; }
}
