#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../generator/graph/eye_whiten_affine.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace ea = pixelmaster::graph::eye_whiten_affine;

static double mul(double a, double b) { return _mm_cvtsd_f64(_mm_mul_sd(_mm_set_sd(a), _mm_set_sd(b))); }
static double sub(double a, double b) { return _mm_cvtsd_f64(_mm_sub_sd(_mm_set_sd(a), _mm_set_sd(b))); }
static double add(double a, double b) { return _mm_cvtsd_f64(_mm_add_sd(_mm_set_sd(a), _mm_set_sd(b))); }
static double divide(double a, double b) { return _mm_cvtsd_f64(_mm_div_sd(_mm_set_sd(a), _mm_set_sd(b))); }
static uint64_t bits(double value) { uint64_t result; std::memcpy(&result,&value,8); return result; }

static ea::Matrix inverse(const ea::Matrix &m) {
  const double det=sub(mul(m[0],m[4]),mul(m[1],m[3]));
  const double d=det!=0 ? divide(1.0,det) : 0;
  ea::Matrix r{mul(m[4],d),mul(m[1],-d),0,mul(m[3],-d),mul(m[0],d),0};
  r[2]=sub(mul(-r[0],m[2]),mul(r[1],m[5]));
  r[5]=sub(mul(-r[3],m[2]),mul(r[4],m[5]));
  return r;
}

static std::array<int,3> packed(int32_t cx,int32_t cy,int32_t rx,int32_t ry) {
  const auto c=_mm_set_epi32(0,0,cy,cx), r=_mm_set_epi32(0,0,ry,rx);
  const auto sums=_mm_add_epi32(_mm_add_epi32(c,r),_mm_set1_epi32(16));
  const auto shorts=_mm_packs_epi32(_mm_srai_epi32(sums,10),_mm_setzero_si128());
  const auto fractions=_mm_and_si128(_mm_srli_epi32(sums,5),_mm_set1_epi32(31));
  return {int(int16_t(_mm_extract_epi16(shorts,0))),int(int16_t(_mm_extract_epi16(shorts,1))),
          (_mm_cvtsi128_si32(fractions)&31) | ((_mm_cvtsi128_si32(_mm_srli_si128(fractions,4))&31)<<5)};
}

static int invalid_inputs() {
  int rejected=0;
  auto reject=[&](auto fn) {
    try { fn(); } catch(const std::invalid_argument&) { ++rejected; return; }
    throw std::runtime_error("invalid affine input accepted");
  };
  const ea::Matrix identity{1,0,0,0,1,0};
  for(auto dims : {std::array<int,2>{0,1},{1,0},{-1,1},{32767,1},{1,32767}})
    reject([&] { (void)ea::prepare_nearest_even(identity,dims[0],dims[1]); });
  for(double value : {std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN()})
    reject([&] { auto bad=identity; bad[0]=value; (void)ea::prepare_nearest_even(bad,1,1); });
  reject([&] { (void)ea::prepare_nearest_even({1,0,3e6,0,1,0},1,1); });
  reject([&] { (void)ea::prepare_nearest_even({1e300,0,0,0,1e300,0},1,1); });
  for(int which=0;which<4;++which) reject([&] {
    std::array<Halide::Expr,4> a{0,0,0,0}; a[which]=0.f;
    (void)ea::coordinates(a[0],a[1],a[2],a[3]);
  });
  reject([&] { (void)ea::coordinates(Halide::Expr{},0,0,0); });
  const unsigned before=_mm_getcsr();
  _mm_setcsr(before | (1u<<15));
  reject([&] { (void)ea::inverse_nearest_even(identity); });
  _mm_setcsr(before);
  std::fesetround(FE_UPWARD);
  reject([&] { (void)ea::inverse_nearest_even(identity); });
  std::fesetround(FE_TONEAREST); _mm_setcsr(before);
  assert(rejected==16);
  return rejected;
}

static void contract(const Halide::Target &target,bool gpu) {
  constexpr int width=513,height=129;
  Halide::ImageParam columns(Halide::Int(32),2), rows(Halide::Int(32),2);
  Halide::Var x,y;
  const auto mapped=ea::coordinates(columns(x,0),columns(x,1),rows(y,0),rows(y,1));
  Halide::Func out("eye_whiten_affine_coordinates");
  out(x,y)=Halide::Tuple(mapped[0],mapped[1],mapped[2]);
  if(gpu) {
    Halide::Var bx,by,tx,ty;
    out.gpu_tile(x,y,bx,by,tx,ty,16,8,Halide::TailStrategy::GuardWithIf);
  }
  std::vector<ea::Matrix> matrices{{1,0,0,0,1,0},{1,0,2,0,1,-3},{2,0,0,0,2,0},
      {0,-1,100,1,0,0},{1,.25,-.5,-.125,1,.75},{1,2,3,2,4,5},
      {1,0,1./64,0,1,0},{1,0,-1./64,0,1,0},
      {1,0,1./2048,0,1,-1./2048},{1,0,100000,0,1,-100000}};
  std::mt19937 random(0x6341b925);
  for(int k=0;k<14;++k) {
    auto v=[&] { return (int(random()%20001)-10000)/8192.0; };
    matrices.push_back({1.5+v()*.25,v()*.25,v()*100,v()*.25,1.5+v()*.25,v()*100});
  }
  size_t axis_checks=0, coordinate_checks=0;
  for(size_t index=0;index<matrices.size();++index) {
    const auto axes=ea::prepare_nearest_even(matrices[index],width,height);
    const auto actual_inverse=ea::inverse_nearest_even(matrices[index]), reference=inverse(matrices[index]);
    for(int k=0;k<6;++k) assert(bits(actual_inverse[k])==bits(reference[k]));
    for(int xx=0;xx<width;++xx) for(int k=0;k<2;++k) {
      const int want=_mm_cvtsd_si32(_mm_set_sd(mul(mul(reference[k*3],double(xx)),1024)));
      assert(axes[0](xx,k)==want); ++axis_checks;
    }
    for(int yy=0;yy<height;++yy) for(int k=0;k<2;++k) {
      const int want=_mm_cvtsd_si32(_mm_set_sd(mul(add(mul(reference[k*3+1],double(yy)),reference[k*3+2]),1024)));
      assert(axes[1](yy,k)==want); ++axis_checks;
    }
    columns.set(axes[0]); rows.set(axes[1]);
    auto result=out.realize({width,height},target);
    for(size_t k=0;k<result.size();++k) result[k].copy_to_host();
    Halide::Buffer<int16_t> sx=result[0],sy=result[1]; Halide::Buffer<uint16_t> phase=result[2];
    for(int yy=0;yy<height;++yy) for(int xx=0;xx<width;++xx) {
      const auto want=packed(axes[0](xx,0),axes[0](xx,1),axes[1](yy,0),axes[1](yy,1));
      assert(sx(xx,yy)==want[0] && sy(xx,yy)==want[1] && phase(xx,yy)==want[2]);
      coordinate_checks+=3;
      if(index==0) assert(sx(xx,yy)==xx && sy(xx,yy)==yy && phase(xx,yy)==0);
      if(index==1) assert(sx(xx,yy)==xx-2 && sy(xx,yy)==yy+3 && phase(xx,yy)==0);
      if(index==2) assert(sx(xx,yy)==xx/2 && sy(xx,yy)==yy/2 && phase(xx,yy)==((xx&1)*16+(yy&1)*512));
      if(index==5) assert(sx(xx,yy)==0 && sy(xx,yy)==0 && phase(xx,yy)==0);
      if(index==6) assert(sx(xx,yy)==xx && phase(xx,yy)==0);
      if(index==7) assert(sx(xx,yy)==xx && phase(xx,yy)==1);
      if(index==9) assert(sx(xx,yy)==-32768 && sy(xx,yy)==32767 && phase(xx,yy)==0);
    }
  }
  // PADD wraps before shifting; cover the full signed input range independently of valid matrices.
  Halide::Buffer<int32_t> edge_columns(width,2), edge_rows(height,2);
  for(int xx=0;xx<width;++xx) for(int k=0;k<2;++k) edge_columns(xx,k)=int32_t(random());
  for(int yy=0;yy<height;++yy) for(int k=0;k<2;++k) edge_rows(yy,k)=int32_t(random());
  edge_columns.set_host_dirty(); edge_rows.set_host_dirty();
  columns.set(edge_columns); rows.set(edge_rows);
  auto result=out.realize({width,height},target);
  for(size_t k=0;k<result.size();++k) result[k].copy_to_host();
  Halide::Buffer<int16_t> sx=result[0],sy=result[1]; Halide::Buffer<uint16_t> phase=result[2];
  for(int yy=0;yy<height;++yy) for(int xx=0;xx<width;++xx) {
    const auto want=packed(edge_columns(xx,0),edge_columns(xx,1),edge_rows(yy,0),edge_rows(yy,1));
    assert(sx(xx,yy)==want[0] && sy(xx,yy)==want[1] && phase(xx,yy)==want[2]);
    coordinate_checks+=3;
  }
  std::cout << "affine matrices=" << matrices.size() << "; axis_int32_checks=" << axis_checks
            << "; packed_coordinate_checks=" << coordinate_checks << "; differences=0\n";
}

int main(int argc,char **argv) {
  const int saved=std::fegetround(); const unsigned csr=_mm_getcsr();
  struct Restore { int round; unsigned csr; ~Restore(){std::fesetround(round);_mm_setcsr(csr);} } restore{saved,csr};
  try {
    std::fesetround(FE_TONEAREST);
    _mm_setcsr((_mm_getcsr() & ~(_MM_ROUND_MASK|(1u<<15)|(1u<<6)))|_MM_ROUND_NEAREST);
    const std::string backend=argc==2?argv[1]:"cpu";
    if(argc>2 || (backend!="cpu" && backend!="cuda" && backend!="opencl"))
      throw std::invalid_argument("usage: pm_eye_whiten_affine_contract [cpu|cuda|opencl]");
    auto target=Halide::get_host_target().with_feature(Halide::Target::StrictFloat);
    if(backend=="cuda") {
      target.set_feature(Halide::Target::CUDA);
      target.set_feature(Halide::Target::CUDACapability86);
    }
    if(backend=="opencl") target.set_feature(Halide::Target::OpenCL);
    const int rejected=invalid_inputs();
    contract(target,backend!="cpu");
    std::cout << backend << " EYE_WHITEN_AFFINE_CONTRACT_PASS; type_and_domain_rejections=" << rejected
              << "; source_positions_certified=false; production_ready=false\n";
  } catch(const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
