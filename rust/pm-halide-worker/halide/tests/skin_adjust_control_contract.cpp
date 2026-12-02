#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../generator/graph/skin_adjust_control.h"

#include <cassert>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace sc = pixelmaster::graph::skin_adjust_control;
using namespace Halide;
static uint64_t bits(double x) { uint64_t u; std::memcpy(&u,&x,8); return u; }
static uint32_t bits(float x) { uint32_t u; std::memcpy(&u,&x,4); return u; }
static double f64(uint64_t u) { double x; std::memcpy(&x,&u,8); return x; }
static float f32(uint32_t u) { float x; std::memcpy(&x,&u,4); return x; }
// Independent SSE2 oracle keeps both native SUBSD stages and DIVSD.
__attribute__((noinline)) static double numerator(double x) {
  return _mm_cvtsd_f64(_mm_sub_sd(_mm_set_sd(x),_mm_set_sd(-100.0)));
}
__attribute__((noinline)) static double ratio(double x) {
  const __m128d n=_mm_sub_sd(_mm_set_sd(x),_mm_set_sd(-100.0));
  const __m128d d=_mm_sub_sd(_mm_set_sd(100.0),_mm_set_sd(-100.0));
  return _mm_cvtsd_f64(_mm_div_sd(n,d));
}
__attribute__((noinline)) static float doubled(float u) {
  return _mm_cvtss_f32(_mm_add_ss(_mm_set_ss(u),_mm_set_ss(u)));
}
__attribute__((noinline)) static float signed_query(float u) {
  const __m128 d=_mm_add_ss(_mm_set_ss(u),_mm_set_ss(u));
  return _mm_cvtss_f32(_mm_add_ss(d,_mm_set_ss(-1.f)));
}
static int invalid_types() {
  int rejected=0;
  auto reject=[&](auto build) {
    try { build(); } catch(const std::invalid_argument&) { ++rejected; return; }
    throw std::runtime_error("invalid scalar type accepted");
  };
  for(const auto &v:std::array<Expr,5>{Expr{},cast<int32_t>(1),cast<uint8_t>(1),
                                      Expr(1.f),Internal::Broadcast::make(cast<double>(1),2)})
    reject([&] { (void)sc::normalize_converted_f64_nearest_even(v); });
  for(const auto &v:std::array<Expr,5>{Expr{},cast<int32_t>(1),cast<uint8_t>(1),
                                      cast<double>(1),Internal::Broadcast::make(1.f,2)})
    reject([&] { (void)sc::evaluate_query_nearest_even(v); });
  assert(rejected==10);
  return rejected;
}
static std::vector<double> ratio_fixtures() {
  std::vector<double> xs;
  auto append=[&](double x) { assert(std::isfinite(x) && std::isfinite(ratio(x))); xs.push_back(x); };
  for(double x:{-1000.0,-100.0,-1.0,-0.0,0.0,1.0,100.0,1000.0,
                std::numeric_limits<double>::max(),-std::numeric_limits<double>::max(),
                std::numeric_limits<double>::min(),-std::numeric_limits<double>::min(),
                std::numeric_limits<double>::denorm_min(),-std::numeric_limits<double>::denorm_min()}) {
    append(x);
    for(double dir:{-INFINITY,INFINITY}) {
      const double neighbor=std::nextafter(x,dir);
      if(std::isfinite(neighbor)) append(neighbor);
    }
  }
  // Cancellation, half-way additions at large powers, and local threshold neighbors.
  for(int exponent=-1074;exponent<=1023;++exponent) {
    const double p=std::ldexp(1.0,exponent);
    for(double sign:{-1.0,1.0}) for(double x:{std::nextafter(p,0.0),p,std::nextafter(p,INFINITY)})
      if(std::isfinite(x)) append(sign*x);
  }
  for(uint32_t u:{0x3effffffu,0x3f000000u,0x3f000001u,0x3effbe76u,0x3f0020c5u}) {
    const double x=double(f32(u))*200.0-100.0;
    append(x); append(std::nextafter(x,-INFINITY)); append(std::nextafter(x,INFINITY));
  }
  uint64_t seed=0x4315dce1716a829bULL;
  for(int i=0;i<131072;++i) {
    seed^=seed<<13; seed^=seed>>7; seed^=seed<<17;
    uint64_t u=seed;
    if((u&0x7ff0000000000000ULL)==0x7ff0000000000000ULL) u^=0x0010000000000000ULL;
    append(f64(u));
  }
  assert(bits(ratio(-100.0))==0 && bits(ratio(-0.0))==bits(.5));
  assert(bits(ratio(0.0))==bits(.5) && bits(ratio(100.0))==bits(1.0));
  return xs;
}
struct Queries { std::vector<float> values; size_t excluded=0; };
static Queries query_fixtures() {
  Queries result;
  auto append=[&](float u) {
    assert(std::isfinite(u));
    if(std::isfinite(doubled(u)) && std::isfinite(signed_query(u))) result.values.push_back(u);
    else ++result.excluded;
  };
  for(float u:{0.f,.25f,.5f,.75f,1.f}) append(u);
  for(uint32_t u:{0u,0x80000000u,1u,0x80000001u,0x007fffffu,0x807fffffu,
                  0x00800000u,0x80800000u,0x3effffffu,0x3f000001u,
                  0x7effffffu,0xfeffffffu,0x7f000000u,0xff000000u,
                  0x7f7fffffu,0xff7fffffu}) append(f32(u));
  // Source host threshold bits 0x3a83126f; query neighbors straddle both signs.
  assert(bits(.001f)==0x3a83126fu);
  for(float sign:{-1.f,1.f}) {
    const float center=(1.f+sign*.001f)*.5f;
    for(int delta=-4;delta<=4;++delta) append(f32(bits(center)+delta));
  }
  for(int exponent=-149;exponent<=127;++exponent) {
    const float p=std::ldexp(1.f,exponent);
    for(float sign:{-1.f,1.f}) for(float u:{std::nextafter(p,0.f),p,std::nextafter(p,INFINITY)})
      if(std::isfinite(u)) append(sign*u);
  }
  uint32_t seed=0xc452ab79u;
  for(int i=0;i<131072;++i) {
    seed^=seed<<13; seed^=seed>>17; seed^=seed<<5;
    uint32_t u=seed;
    if((u&0x7f800000u)==0x7f800000u) u^=0x00800000u;
    append(f32(u));
  }
  assert(result.excluded>=4);
  return result;
}
static void contract(const Target &target,const std::string &backend) {
  const auto xs=ratio_fixtures(); const auto queries=query_fixtures();
  const int n=int(std::max(xs.size(),queries.values.size()));
  Buffer<double> converted(n); Buffer<float> query(n);
  for(int i=0;i<n;++i) {
    converted(i)=xs[i%xs.size()]; query(i)=queries.values[i%queries.values.size()];
  }
  Var x;
  const auto result=sc::evaluate_query_nearest_even(query(x));
  Func out("skin_adjust_control");
  out(x)=Tuple(sc::normalize_converted_f64_nearest_even(converted(x)),result[0],result[1]);
  if(backend=="cpu") out.vectorize(x,8,TailStrategy::GuardWithIf);
  else { Var b,t; out.gpu_tile(x,b,t,128,TailStrategy::GuardWithIf); }
  Pipeline pipeline(out);
  if(const char *emit=std::getenv("SKIN_ADJUST_CONTROL_EMIT"))
    pipeline.compile_to({{backend=="cpu"?OutputFileType::llvm_assembly:OutputFileType::device_code,emit}},
                        pipeline.infer_arguments(),"skin_adjust_control",target);
  size_t checks=0,threshold_below=0,threshold_above=0;
  auto compare=[&](int size) {
    auto actual=pipeline.realize({size},target);
    for(size_t c=0;c<actual.size();++c) actual[c].copy_to_host();
    Buffer<double> normalized=actual[0]; Buffer<float> signed_value=actual[1],magnitude=actual[2];
    for(int i=0;i<size;++i) {
      const double want_ratio=ratio(converted(i));
      const float want_signed=signed_query(query(i));
      const uint32_t want_magnitude=bits(want_signed)&0x7fffffffu;
      if(bits(normalized(i))!=bits(want_ratio) || bits(signed_value(i))!=bits(want_signed) ||
         bits(magnitude(i))!=want_magnitude) {
        std::cerr<<"mismatch index="<<i<<std::hex<<" x="<<bits(converted(i))
                 <<" numerator="<<bits(numerator(converted(i)))<<" ratio="<<bits(normalized(i))
                 <<" want="<<bits(want_ratio)<<" query="<<bits(query(i))
                 <<" signed="<<bits(signed_value(i))<<" want_signed="<<bits(want_signed)
                 <<" magnitude="<<bits(magnitude(i))<<" want_magnitude="<<want_magnitude<<std::dec<<'\n';
        throw std::runtime_error("SkinAdjust exact-bit contract failed");
      }
      assert(std::isfinite(normalized(i)) && std::isfinite(signed_value(i)));
      if(i<5) assert(bits(signed_value(i))==bits(std::array<float,5>{-1.f,-.5f,0.f,.5f,1.f}[i]));
      if(query(i)>.49f && query(i)<.51f) {
        threshold_below+=magnitude(i)<=.001f; threshold_above+=magnitude(i)>.001f;
      }
      checks+=3;
    }
  };
  compare(n);
  for(int tail=1;tail<=33;++tail) compare(tail);
  assert(threshold_below && threshold_above && checks==3*(size_t(n)+561));
  std::cout<<"metrics independent_F64_fixtures="<<xs.size()<<" independent_F32_fixtures="<<queries.values.size()
           <<" excluded_nonfinite_F32_intermediates="<<queries.excluded<<" evaluated_rows="<<n+561
           <<" F64_bit_checks="<<n+561<<" F32_bit_checks="<<2*(n+561)<<" bit_differences=0"
           <<" threshold_below_or_equal="<<threshold_below<<" threshold_above="<<threshold_above
           <<" hardcoded_query_witnesses=5 tail_lengths=33 ulp_tolerance=0 independent_boundaries=true\n";
}
int main(int argc,char **argv) {
  const int saved_round=std::fegetround(); const unsigned saved_csr=_mm_getcsr();
  struct Restore { int round; unsigned csr; ~Restore() { std::fesetround(round); _mm_setcsr(csr); } };
  try {
    {
      Restore restore{saved_round,saved_csr};
      assert(std::fesetround(FE_TONEAREST)==0); _mm_setcsr(0x1f80);
      assert(std::fegetround()==FE_TONEAREST && (_mm_getcsr()&0xe040u)==0);
      const std::string backend=argc==2?argv[1]:"cpu";
      if(argc>2 || (backend!="cpu" && backend!="cuda" && backend!="opencl"))
        throw std::invalid_argument("usage: pm_skin_adjust_control_contract [cpu|cuda|opencl]");
      auto target=get_host_target().with_feature(Target::StrictFloat);
      if(backend=="cuda") { target.set_feature(Target::CUDA); target.set_feature(Target::CUDACapability86); }
      if(backend=="opencl") { target.set_feature(Target::OpenCL); target.set_feature(Target::CLDoubles); }
      std::cout<<"backend="<<backend<<" target="<<target.to_string()<<" RNE FTZ=0 DAZ=0 type_rejections="<<invalid_types()<<'\n';
      contract(target,backend);
    }
    assert(std::fegetround()==saved_round && _mm_getcsr()==saved_csr);
    std::cout<<"SKIN_ADJUST_CONTROL_CONTRACT_PASS mxcsr_restored=true production_ready=false F64_to_F32_handoff_proven=false\n";
  } catch(const std::exception &error) { std::cerr<<error.what()<<'\n'; return 1; }
}
