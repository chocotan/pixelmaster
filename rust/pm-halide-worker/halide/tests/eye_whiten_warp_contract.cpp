#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../generator/graph/eye_whiten_warp.h"
#include <algorithm>
#include <cassert>
#include <cfenv>
#include <cstring>
#include <immintrin.h>
#include <iostream>
#include <string>
#include <vector>

namespace ew = pixelmaster::graph::eye_whiten;
using namespace Halide;
static uint32_t bits(float f) { uint32_t u; std::memcpy(&u,&f,4); return u; }
static float add(float a,float b) { return _mm_cvtss_f32(_mm_add_ss(_mm_set_ss(a),_mm_set_ss(b))); }
static float mul(float a,float b) { return _mm_cvtss_f32(_mm_mul_ss(_mm_set_ss(a),_mm_set_ss(b))); }
// Independent SSE table-builder and pixel-loop reference, never original execution.
static std::array<float,4> weights(int phase) {
  int x=phase&31,y=phase>>5;
  float xx=_mm_cvtss_f32(_mm_cvtsi32_ss(_mm_setzero_ps(),x))/32.f;
  float yy=_mm_cvtss_f32(_mm_cvtsi32_ss(_mm_setzero_ps(),y))/32.f;
  return {mul(add(1.f,-yy),add(1.f,-xx)),mul(add(1.f,-yy),xx),
          mul(yy,add(1.f,-xx)),mul(yy,xx)};
}
static std::array<int,4> iweights(int phase) {
  auto w=weights(phase); std::array<int,4> out;
  int sum=0;
  for(int k=0;k<4;++k) { out[k]=std::clamp(_mm_cvtss_si32(_mm_set_ss(mul(w[k],32768.f))),-32768,32767); sum+=out[k]; }
  // Only phase zero needs the source's one-unit minimum-coefficient correction.
  if(sum!=32768) { assert(phase==0 && sum==32767); ++out[3]; }
  return out;
}
static float sample(const std::array<float,4>& p,int phase) {
  auto w=weights(phase);
  return add(mul(p[3],w[3]),add(mul(p[2],w[2]),add(mul(p[0],w[0]),mul(p[1],w[1]))));
}
static int sample(const std::array<int,4>& p,int phase) {
  auto w=iweights(phase); int s=16384;
  for(int k=0;k<4;++k) s+=p[k]*w[k];
  return std::clamp(s>>15,0,255);
}
static void self_checks() {
  assert(sample(std::array<int,4>{10,20,30,40},0)==10);
  assert(sample(std::array<int,4>{10,20,30,40},528)==25);
  assert(bits(sample(std::array<float,4>{0.f,1.f,2.f,3.f},528))==bits(1.5f));
  assert(sample(std::array<int,4>{0,0,0,255},528)==64);
  size_t corrections=0;
  for(int p=0;p<1024;++p) {
    auto w=iweights(p); auto f=weights(p); int s=0;
    for(int k=0;k<4;++k) { s+=w[k]; if(w[k]!=int(f[k]*32768.f)) ++corrections; }
    assert(s==32768);
  }
  assert(corrections==2); // phase-zero 32768 -> 32767; bottom-right 0 -> 1.
  // Also covers a correction to any in-kernel zero or to an adjacent table slot:
  // the total possible deviation from integer p00 is at most 255/32768.
  for(int a=0;a<256;++a) for(int b=0;b<256;++b) {
    assert(((a*32767+b+16384)>>15)==a);
    assert(((a*32767+16384)>>15)==a);
  }
  std::cout<<"table: phases=1024; only phase0 clips; U8 equivalence witnesses=131072; hardcoded=4 PASS\n";
}
static void invalid_types() {
  Var x,y,c; Func u,f,bad,two,tuple,undefined;
  u(x,y,c)=cast<uint8_t>(7); f(x,y,c)=1.f; bad(x,y,c)=cast<uint16_t>(7);
  two(x,y)=1.f; tuple(x,y,c)=Tuple(1.f,2.f);
  Expr ix=cast<int16_t>(0), ph=cast<uint16_t>(0); int rejects=0;
  auto reject=[&](auto action) { try { action(); } catch(const std::invalid_argument&) { ++rejects; return; } throw std::runtime_error("invalid remap construction accepted"); };
  for(const auto &src: {bad,two,tuple,undefined}) reject([&] { ew::linear_zero_border(src,ix,ix,ph,c,2,2,3); });
  for(auto dims: {std::array<int,3>{0,2,3},{2,0,3},{-1,2,3},{32767,2,3},{2,32767,4},{2,2,1},{2,2,2},{2,2,5}})
    reject([&] { ew::linear_zero_border(u,ix,ix,ph,c,dims[0],dims[1],dims[2]); });
  reject([&] { ew::linear_zero_border(u,0,ix,ph,c,2,2,3); });
  reject([&] { ew::linear_zero_border(u,ix,0,ph,c,2,2,3); });
  reject([&] { ew::linear_zero_border(u,ix,ix,0,c,2,2,3); });
  reject([&] { ew::linear_zero_border(u,ix,ix,ph,0.f,2,2,3); });
  reject([&] { ew::linear_zero_border(f,Expr{},ix,ph,c,2,2,3); });
  reject([&] { ew::linear_zero_border(f,ix,ix,Internal::Broadcast::make(ph,4),c,2,2,3); });
  assert(rejects==18);
  std::cout<<"typed/shape negative checks=18 PASS\n";
}
static void contract(const Target &target,const std::string &backend,int w,int h,int channels) {
  Buffer<uint8_t> u(w,h,channels); Buffer<float> f(w,h,channels,4);
  for(int c=0;c<channels;++c) for(int y=0;y<h;++y) for(int x=0;x<w;++x) {
    const int n=x*73+y*173+c*239;
    u(x,y,c)=uint8_t(n+31);
    f(x,y,c,0)=float(n%257)/256.f;
    f(x,y,c,1)=float((n*139+7)%65537)*.137f;
    f(x,y,c,2)=float((n*971+31)%65537-32768)*.0137f;
    const float cancel[]{16777216.f,1.0000001192092896f,-16777216.f,.3333333432674408f};
    f(x,y,c,3)=cancel[(x+2*y+c)%4];
  }
  const std::array<int,10> xx{-32768,-2,-1,0,1,w-2,w-1,w,w+1,32767};
  const std::array<int,10> yy{-32768,-2,-1,0,1,h-2,h-1,h,h+1,32767};
  Buffer<int16_t> xy(100,2);
  for(int n=0;n<100;++n) { xy(n,0)=xx[n%10]; xy(n,1)=yy[n/10]; }
  Var p,n,c,sx,sy,sc; Func source_u, out("linear_remap_contract");
  source_u(sx,sy,sc)=u(sx,sy,sc);
  std::vector<Expr> values{ew::linear_zero_border(source_u,xy(n,0),xy(n,1),cast<uint16_t>(p),c,w,h,channels)};
  for(int k=0;k<4;++k) { Func source_f; source_f(sx,sy,sc)=f(sx,sy,sc,k);
    values.push_back(ew::linear_zero_border(source_f,xy(n,0),xy(n,1),cast<uint16_t>(p),c,w,h,channels)); }
  out(p,n,c)=Tuple(values);
  if(backend!="cpu") { Var bp,bn,tp,tn; out.gpu_tile(p,n,bp,bn,tp,tn,32,4,TailStrategy::GuardWithIf); }
  Pipeline graph(out);
  if(w==4 && h==3 && channels==4) {
    const char *path=std::getenv("EYE_WARP_EMIT");
    if(path) graph.compile_to({{backend=="cpu"?OutputFileType::llvm_assembly:OutputFileType::device_code,path}},graph.infer_arguments(),"eye_warp",target);
  }
  auto actual=graph.realize({1024,100,channels},target);
  for(size_t i=0;i<actual.size();++i) actual[i].copy_to_host();
  Buffer<uint8_t> au=actual[0]; std::array<Buffer<float>,4> af{actual[1],actual[2],actual[3],actual[4]};
  size_t bytes=0,floats=0;
  for(int c0=0;c0<channels;++c0) for(int n0=0;n0<100;++n0) {
    std::array<int,4> pu{}; std::array<std::array<float,4>,4> pf{};
    for(int k=0;k<4;++k) {
      int x0=xy(n0,0)+(k&1),y0=xy(n0,1)+(k>>1);
      if(x0>=0 && x0<w && y0>=0 && y0<h) { pu[k]=u(x0,y0,c0); for(int j=0;j<4;++j) pf[j][k]=f(x0,y0,c0,j); }
    }
    for(int p0=0;p0<1024;++p0) {
      if(au(p0,n0,c0)!=sample(pu,p0)) throw std::runtime_error("U8 remap mismatch");
      ++bytes;
      for(int j=0;j<4;++j) {
        float want=sample(pf[j],p0),got=af[j](p0,n0,c0);
        if(bits(got)!=bits(want)) { std::cerr<<"F32 mismatch w="<<w<<" h="<<h<<" C="<<channels<<" phase="<<p0<<" xy="<<xy(n0,0)<<","<<xy(n0,1)<<" c="<<c0<<" fixture="<<j<<" got="<<std::hex<<bits(got)<<" want="<<bits(want)<<std::dec<<"\n"; throw std::runtime_error("F32 bit mismatch"); }
        ++floats;
      }
    }
  }
  std::cout<<"source="<<w<<"x"<<h<<" C"<<channels<<" phases=1024 coordinate_pairs=100 U8_exact="<<bytes<<" F32_bit_exact="<<floats<<" PASS\n";
}
int main(int argc,char **argv) {
  const unsigned saved=_mm_getcsr(); const int saved_round=std::fegetround();
  struct Restore { unsigned csr; int round; ~Restore(){std::fesetround(round);_mm_setcsr(csr);} } restore{saved,saved_round};
  try {
    const std::string backend=argc==2?argv[1]:"cpu";
    if(argc>2 || (backend!="cpu" && backend!="cuda" && backend!="opencl")) throw std::invalid_argument("usage: eye_whiten_warp_contract [cpu|cuda|opencl]");
    assert(std::fesetround(FE_TONEAREST)==0); _mm_setcsr((_mm_getcsr() & ~(_MM_ROUND_MASK|(1u<<15)|(1u<<6)))|_MM_ROUND_NEAREST);
    auto target=get_host_target().with_feature(Target::StrictFloat);
    if(backend=="cuda") { target.set_feature(Target::CUDA); target.set_feature(Target::CUDACapability86); }
    if(backend=="opencl") { target.set_feature(Target::OpenCL); target.set_feature(Target::CLDoubles); }
    std::cout<<"target="<<target.to_string()<<"; nearest-even; FTZ/DAZ disabled\n";
    self_checks(); invalid_types();
    for(int channels: {3,4}) for(auto dims: {std::array<int,2>{1,1},{1,3},{4,1},{4,3}}) contract(target,backend,dims[0],dims[1],channels);
    assert(std::fegetround()==FE_TONEAREST && (_mm_getcsr()&_MM_ROUND_MASK)==_MM_ROUND_NEAREST);
    std::cout<<backend<<" EYE_WHITEN_LINEAR_REMAP_PASS; U8_exact=2867200; F32_bit_exact=11468800; production_ready=false\n";
  } catch(const std::exception &e) { std::cerr<<e.what()<<"\n"; return 1; }
}
