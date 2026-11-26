#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../generator/graph/skin_adjust_export.h"

#include <array>
#include <cassert>
#include <cfenv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace se = pixelmaster::graph::skin_adjust_export;
using namespace Halide;
static uint64_t bits(double x) { uint64_t u; std::memcpy(&u,&x,8); return u; }
static uint32_t bits(float x) { uint32_t u; std::memcpy(&u,&x,4); return u; }
static float f32(uint32_t u) { float x; std::memcpy(&x,&u,4); return x; }
static double (*volatile c_round)(double) = static_cast<double(*)(double)>(std::round);
// Independent original-shaped scalar SSE boundaries and library half-away round.
__attribute__((noinline)) static double product(float x) {
  const __m128d wide=_mm_cvtss_sd(_mm_setzero_pd(),_mm_set_ss(x));
  return _mm_cvtsd_f64(_mm_mul_sd(wide,_mm_set_sd(1000000.0)));
}
__attribute__((noinline)) static double reference(float x) {
  const double rounded=c_round(product(x));
  return _mm_cvtsd_f64(_mm_div_sd(_mm_set_sd(rounded),_mm_set_sd(1000000.0)));
}
static int invalid_types() {
  int rejected=0;
  for(const auto &v:std::array<Expr,5>{Expr{},cast<double>(1.f),cast<uint8_t>(1),
                                      cast<int32_t>(1),Internal::Broadcast::make(1.f,2)}) {
    try { (void)se::serialize_scalar_nearest_even(v); }
    catch(const std::invalid_argument&) { ++rejected; continue; }
    throw std::runtime_error("invalid scalar type accepted");
  }
  assert(rejected==5);
  assert(se::serialize_scalar_nearest_even(Expr(1.f)).type()==Float(64));
  return rejected;
}
static std::vector<float> fixtures() {
  std::vector<float> xs{0.f,-0.f,f32(1),f32(0x80000001u),
      1.f/128,-1.f/128,5.f/128,-5.f/128,.5f,-.5f,2.5f,-2.5f,.1234567f,-.1234567f};
  const std::array<double,14> expected{0.0,-0.0,0.0,-0.0,.007813,-.007813,
      .039063,-.039063,.5,-.5,2.5,-2.5,.123457,-.123457};
  for(size_t i=0;i<expected.size();++i) assert(bits(reference(xs[i]))==bits(expected[i]));
  assert(product(1.f/128)==7812.5 && c_round(product(1.f/128))==7813.0);
  assert(c_round(-7812.5)==-7813.0 && c_round(.5)==1.0 && c_round(-.5)==-1.0);
  assert(c_round(2.5)==3.0 && c_round(-2.5)==-3.0);
  auto append=[&](float x) { assert(std::isfinite(x) && std::isfinite(product(x))); xs.push_back(x); };
  for(uint32_t u:{0x007fffffu,0x807fffffu,0x00800000u,0x80800000u,
                  0x7f7fffffu,0xff7fffffu}) append(f32(u));
  // Low subnormal bits, every F32 power and neighbors, including large integral products.
  for(uint32_t u=0;u<2048;++u) { append(f32(u)); append(f32(u|0x80000000u)); }
  for(int exponent=-149;exponent<=127;++exponent) {
    const float p=std::ldexp(1.f,exponent);
    for(float sign:{-1.f,1.f}) for(float x:{std::nextafter(p,0.f),p,std::nextafter(p,INFINITY)})
      if(std::isfinite(x)) append(sign*x);
  }
  // Dense supplied F32 near quantization boundaries; no assumption about UI input.
  for(float center:{.0000005f,.5000005f,1.f/128,5.f/128,
                    float(std::ldexp(1.0,52)/1000000.0)})
    for(int delta=-1024;delta<=1024;++delta) {
      const float x=f32(bits(center)+delta); append(x); append(-x);
    }
  uint32_t seed=0x47a581f3u;
  for(int i=0;i<131072;++i) {
    seed^=seed<<13; seed^=seed>>17; seed^=seed<<5;
    uint32_t u=seed;
    if((u&0x7f800000u)==0x7f800000u) u^=0x00800000u;
    append(f32(u));
  }
  return xs;
}
static void contract(const Target &target,const std::string &backend) {
  const auto xs=fixtures(); const int n=int(xs.size());
  Buffer<float> supplied(n);
  for(int i=0;i<n;++i) supplied(i)=xs[i];
  Var x; Func out("skin_adjust_export");
  out(x)=se::serialize_scalar_nearest_even(supplied(x));
  if(backend=="cpu") out.vectorize(x,8,TailStrategy::GuardWithIf);
  else { Var b,t; out.gpu_tile(x,b,t,128,TailStrategy::GuardWithIf); }
  Pipeline pipeline(out);
  if(const char *emit=std::getenv("SKIN_ADJUST_EXPORT_EMIT"))
    pipeline.compile_to({{backend=="cpu"?OutputFileType::llvm_assembly:OutputFileType::device_code,emit}},
                        pipeline.infer_arguments(),"skin_adjust_export",target);
  size_t checks=0,positive_ties=0,negative_ties=0,negative_zeros=0,changed=0,narrowed_changed=0,wide_products=0;
  auto compare=[&](int size) {
    Buffer<double> actual=pipeline.realize({size},target); actual.copy_to_host();
    for(int i=0;i<size;++i) {
      const float value=supplied(i); const double want=reference(value);
      if(bits(actual(i))!=bits(want)) {
        std::cerr<<"mismatch index="<<i<<std::hex<<" F32="<<bits(value)<<" product="<<bits(product(value))
                 <<" Cround="<<bits(c_round(product(value)))<<" F64="<<bits(actual(i))<<" want="<<bits(want)<<std::dec<<'\n';
        throw std::runtime_error("SkinAdjust export exact-bit contract failed");
      }
      assert(std::isfinite(actual(i)));
      const double p=product(value);
      if(std::abs(p)-std::floor(std::abs(p))==.5) { positive_ties+=p>0; negative_ties+=p<0; }
      negative_zeros+=bits(actual(i))==0x8000000000000000ULL;
      changed+=bits(actual(i))!=bits(double(value));
      narrowed_changed+=bits(float(actual(i)))!=bits(value);
      wide_products+=std::abs(p)>=std::ldexp(1.0,52);
      ++checks;
    }
  };
  compare(n);
  for(int tail=1;tail<=33;++tail) compare(tail);
  assert(checks==xs.size()+561 && positive_ties && negative_ties && negative_zeros && wide_products);
  assert(changed && narrowed_changed);
  std::cout<<"metrics independent_F32_fixtures="<<xs.size()<<" evaluated_rows="<<checks<<" F64_bit_checks="<<checks
           <<" bit_differences=0 positive_half_ties="<<positive_ties<<" negative_half_ties="<<negative_ties
           <<" negative_zero_results="<<negative_zeros<<" input_to_export_changed="<<changed
           <<" optional_F32_narrow_changed="<<narrowed_changed<<" products_ge_2pow52="<<wide_products
           <<" hardcoded_witnesses=14 tail_lengths=33 ulp_tolerance=0 optional_narrow_is_diagnostic=true\n";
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
        throw std::invalid_argument("usage: pm_skin_adjust_export_contract [cpu|cuda|opencl]");
      auto target=get_host_target().with_feature(Target::StrictFloat);
      if(backend=="cuda") { target.set_feature(Target::CUDA); target.set_feature(Target::CUDACapability86); }
      if(backend=="opencl") { target.set_feature(Target::OpenCL); target.set_feature(Target::CLDoubles); }
      std::cout<<"backend="<<backend<<" target="<<target.to_string()<<" RNE FTZ=0 DAZ=0 type_rejections="<<invalid_types()<<'\n';
      contract(target,backend);
    }
    assert(std::fegetround()==saved_round && _mm_getcsr()==saved_csr);
    std::cout<<"SKIN_ADJUST_EXPORT_CONTRACT_PASS mxcsr_restored=true production_ready=false Windows_CRT_runtime_observed=false\n";
  } catch(const std::exception &error) { std::cerr<<error.what()<<'\n'; return 1; }
}
