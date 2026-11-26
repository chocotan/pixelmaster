#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../generator/graph/eye_whiten_gain_fma.h"

#include <cassert>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <iostream>
#include <string>
#include <vector>

namespace ew = pixelmaster::graph::eye_whiten;
using namespace Halide;
static uint32_t bits(float x) { uint32_t u; std::memcpy(&u,&x,4); return u; }
static float value(uint32_t u) { float x; std::memcpy(&x,&u,4); return x; }
static float add(float x,float y) { return _mm_cvtss_f32(_mm_add_ss(_mm_set_ss(x),_mm_set_ss(y))); }
static float sub(float x,float y) { return _mm_cvtss_f32(_mm_sub_ss(_mm_set_ss(x),_mm_set_ss(y))); }
static float mul(float x,float y) { return _mm_cvtss_f32(_mm_mul_ss(_mm_set_ss(x),_mm_set_ss(y))); }
// A library call and hardware FMA independently check the exact-wide implementation.
static float library_fma(float x,float a) {
  float (*volatile operation)(float,float,float) = &std::fma;
  return operation(x,a,0.f);
}
__attribute__((target("avx,fma"),noinline)) static float hardware_fma(float x,float a) {
  return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(x),_mm_set_ss(a),_mm_setzero_ps()));
}
static float expected(float x,float a) {
  return a == 1.f ? add(x,0.f) : a == -1.f ? sub(0.f,x) : library_fma(x,a);
}
static int invalid_types() {
  const ew::Color good{0.f,1.f,-1.f};
  const std::array<Expr,5> bad{cast<uint8_t>(1),cast<double>(1.f),Expr{},
      Internal::Broadcast::make(1.f,4),cast<int32_t>(1)};
  int rejected=0;
  auto reject=[&](auto make) {
    try { make(); } catch(const std::invalid_argument&) { ++rejected; return; }
    throw std::runtime_error("invalid FMA gain operand accepted");
  };
  for(const auto &v:bad) {
    reject([&] { (void)ew::evaluate_degree_fma_nearest_even(good,v); });
    for(int c=0;c<3;++c) reject([&] {
      auto raw=good; raw[c]=v; (void)ew::evaluate_degree_fma_nearest_even(raw,1.f);
    });
  }
  assert(rejected==20);
  return rejected;
}
struct Pair { float x,g; };
struct Witness { uint32_t x,g,want; };
static const std::array<Witness,16> witnesses{{
    {0x80000001,0x3f000000,0x80000000}, {1,0xbf000000,0x80000000},
    {1,0x3f000000,0}, {0x80000000,0x40000000,0},
    {0x80000000,0x3f800000,0}, {0x80000000,0xbf800000,0},
    {0,0xbf800000,0}, {0,0x80000000,0}, {0xbf800000,0,0},
    {0x3f800000,0x80000000,0}, {1,0x3f800000,1},
    {1,0xbf800000,0x80000001}, {0x80000001,0x3f800000,0x80000001},
    {0x80000001,0xbf800000,1}, {0x00800000,0x3f000000,0x00400000},
    {0x3f800001,0x3f800001,0x3f800002}}};
static std::vector<Pair> fixtures() {
  std::vector<Pair> pairs;
  auto append=[&](float x,float g) {
    assert(std::isfinite(x) && std::isfinite(g));
    if(std::isfinite(expected(x,g))) pairs.push_back({x,g});
  };
  for(const auto &w:witnesses) {
    assert(bits(expected(value(w.x),value(w.g)))==w.want);
    append(value(w.x),value(w.g));
  }
  // Every binary power representable in F32, both signs, against low subnormals.
  for(uint32_t u=1;u<=512;++u) for(int exponent=-149;exponent<=127;++exponent)
    for(uint32_t sign:{0u,0x80000000u}) for(float direction:{1.f,-1.f})
      append(value(u|sign),std::ldexp(direction,exponent));
  const std::array<uint32_t,22> edges{0,0x80000000,1,0x80000001,2,0x80000002,
      0x007fffff,0x807fffff,0x00800000,0x80800000,0x3f7fffff,0xbf7fffff,
      0x3f800000,0xbf800000,0x3f800001,0xbf800001,0x3f000000,0xbf000000,
      0x7f7fffff,0xff7fffff,0x71800000,0xf1800000};
  for(auto x:edges) for(auto g:edges) append(value(x),value(g));
  // Exponent extremes and adjacent significands, including unit-neighbor gains.
  for(int exponent=-149;exponent<=127;++exponent) {
    const float p=std::ldexp(1.f,exponent);
    for(float x:{std::nextafter(p,0.f),p,std::nextafter(p,INFINITY)})
      for(auto g:edges) for(float sign:{1.f,-1.f}) append(sign*x,value(g));
  }
  uint32_t seed=0x491b83a7;
  auto finite_random=[&] {
    seed^=seed<<13; seed^=seed>>17; seed^=seed<<5;
    uint32_t u=seed;
    if((u&0x7f800000u)==0x7f800000u) u^=0x00800000u;
    return value(u);
  };
  for(int i=0;i<131072;++i) {
    const float x=finite_random(),g=finite_random(); append(x,g);
  }
  assert(bits(library_fma(value(0x80000001),.5f))==0x80000000);
  assert(bits(add(mul(value(0x80000001),.5f),0.f))==0);
  assert(bits(library_fma(-0.f,2.f))==0);
  return pairs;
}
static void contract(const Target &target,const std::string &backend) {
  const auto pairs=fixtures();
  const int n=int(pairs.size());
  Buffer<float> input(n,4);
  for(int i=0;i<n;++i) {
    input(i,0)=pairs[i].x; input(i,1)=value(bits(pairs[i].x)^0x80000000u);
    input(i,2)=pairs[i].x; input(i,3)=pairs[i].g;
  }
  Var x;
  ew::Color raw{input(x,0),input(x,1),input(x,2)};
  const auto result=ew::evaluate_degree_fma_nearest_even(raw,input(x,3));
  Func out("eye_whiten_gain_fma"); out(x)=Tuple(result[0],result[1],result[2]);
  if(backend=="cpu") out.vectorize(x,8,TailStrategy::GuardWithIf);
  else { Var b,t; out.gpu_tile(x,b,t,128,TailStrategy::GuardWithIf); }
  Pipeline pipeline(out);
  if(const char *emit=std::getenv("EYE_GAIN_FMA_EMIT"))
    pipeline.compile_to({{backend=="cpu"?OutputFileType::llvm_assembly:OutputFileType::device_code,emit}},
                        pipeline.infer_arguments(),"eye_whiten_gain_fma",target);
  const bool has_fma=__builtin_cpu_supports("fma");
  size_t checks=0,hardware_checks=0,baseline_differences=0,negative_zeros=0,exact_zero_products=0;
  auto compare=[&](int size) {
    auto actual=pipeline.realize({size},target);
    for(size_t c=0;c<actual.size();++c) actual[c].copy_to_host();
    for(int c=0;c<3;++c) {
      Buffer<float> got=actual[c];
      for(int i=0;i<size;++i) {
        const float v=input(i,c),g=input(i,3),want=expected(v,g);
        assert(std::isfinite(want));
        if(bits(got(i))!=bits(want)) {
          std::cerr<<"FMA mismatch index="<<i<<" channel="<<c<<" x="<<std::hex<<bits(v)
                   <<" gain="<<bits(g)<<" got="<<bits(got(i))<<" want="<<bits(want)<<std::dec<<'\n';
          throw std::runtime_error("EyeWhiten FMA bit contract failed");
        }
        if(has_fma) {
          const float hw=g==1.f?add(v,0.f):g==-1.f?sub(0.f,v):hardware_fma(v,g);
          assert(bits(hw)==bits(want)); ++hardware_checks;
        }
        const float baseline=g==1.f?add(v,0.f):g==-1.f?sub(0.f,v):add(mul(v,g),0.f);
        if(bits(baseline)!=bits(want)) {
          assert(bits(baseline)==0 && bits(want)==0x80000000); ++baseline_differences;
        }
        if(v==0.f || g==0.f) { assert(bits(got(i))==0); ++exact_zero_products; }
        negative_zeros+=bits(got(i))==0x80000000;
        if(c!=1 && i<int(witnesses.size())) assert(bits(got(i))==witnesses[i].want);
        ++checks;
      }
    }
  };
  compare(n);
  for(int length=1;length<=33;++length) compare(length);
  assert(checks==3*(pairs.size()+561) && baseline_differences && negative_zeros && exact_zero_products);
  std::cout<<"metrics pairs="<<pairs.size()<<" F32_bit_checks="<<checks<<" bit_differences=0"
           <<" hardware_fma_available="<<has_fma<<" hardware_fma_checks="<<hardware_checks
           <<" baseline_expected_differences="<<baseline_differences<<" negative_zeros="<<negative_zeros
           <<" exact_zero_products="<<exact_zero_products<<" hardcoded_witnesses="<<witnesses.size()
           <<" tail_lengths=33 ulp_tolerance=0\n";
}
int main(int argc,char **argv) {
  const int saved_round=std::fegetround(); const unsigned saved_csr=_mm_getcsr();
  struct Restore {
    int round; unsigned csr;
    ~Restore() { std::fesetround(round); _mm_setcsr(csr); }
  };
  try {
    {
      Restore restore{saved_round,saved_csr};
      assert(std::fesetround(FE_TONEAREST)==0); _mm_setcsr(0x1f80);
      const std::string backend=argc==2?argv[1]:"cpu";
      if(argc>2 || (backend!="cpu" && backend!="cuda" && backend!="opencl"))
        throw std::invalid_argument("usage: pm_eye_whiten_gain_fma_contract [cpu|cuda|opencl]");
      auto target=get_host_target().with_feature(Target::StrictFloat);
      if(backend=="cuda") { target.set_feature(Target::CUDA); target.set_feature(Target::CUDACapability86); }
      if(backend=="opencl") { target.set_feature(Target::OpenCL); target.set_feature(Target::CLDoubles); }
      std::cout<<"backend="<<backend<<" target="<<target.to_string()<<" RNE FTZ=0 DAZ=0 type_rejections="<<invalid_types()<<'\n';
      contract(target,backend);
    }
    assert(std::fegetround()==saved_round && _mm_getcsr()==saved_csr);
    std::cout<<"EYE_WHITEN_GAIN_FMA_CONTRACT_PASS mxcsr_restored=true production_ready=false original_dispatch_observed=false\n";
  } catch(const std::exception &error) { std::cerr<<error.what()<<'\n'; return 1; }
}
