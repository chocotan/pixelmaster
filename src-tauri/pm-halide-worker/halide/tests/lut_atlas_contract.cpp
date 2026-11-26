#include "../generator/graph/lut_atlas.h"
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace la = pixelmaster::graph::lut_atlas;
using F = std::array<float,4>;
constexpr float Tolerance = 5e-5f;
constexpr int W = 128, Fields = 25;
struct Case { F source, mask, extra, lower, upper; float alpha; int sampler; };
// Independent scalar transcription: does not call expression helpers or use their enums.
namespace oracle {
float clip(float x) { return std::max(0.f,std::min(x,1.f)); }
float mix(float x,float y,float a) { return x*(1.f-a)+y*a; }
float weight(F m,int k) {
  switch(k) {
    case 0: case 15:return m[0]; case 1:return m[1]; case 2:return m[2]; case 3:return m[3];
    case 4:return clip(m[0]+m[1]); case 5:return clip(m[0]+m[2]); case 6:return clip(m[0]+m[3]);
    case 7:return clip(m[1]+m[2]); case 8:return clip(m[1]+m[3]); case 9:return clip(m[2]+m[3]);
    case 10:return clip((m[0]+m[1])+m[2]); case 11:return clip((m[0]+m[1])+m[3]);
    case 12:return clip((m[0]+m[2])+m[3]); case 13:return clip((m[1]+m[2])+m[3]);
    case 14:return clip(((m[0]+m[1])+m[2])+m[3]);
    default:throw std::invalid_argument("oracle selector");
  }
}
struct Coordinates { std::array<float,2> u,v; float fraction; };
Coordinates coordinates(F src,int layout) {
  Coordinates out{};
  if(layout==0) {
    float blue=src[2]*63.f,lo=std::floor(blue),hi=std::ceil(blue);
    out.fraction=blue-lo;
    for(int i=0;i<2;++i) {
      float slice=i==0?lo:hi;
      float row=std::floor(slice/8.f),col=slice-row*8.f;
      out.u[i]=(col*0.125f+0.0009765625f)+(0.125f-0.001953125f)*src[0];
      out.v[i]=(row*0.125f+0.0009765625f)+(0.125f-0.001953125f)*src[1];
    }
  } else if(layout==1) {
    float slice=src[2]*31.f,lo=std::floor(slice),hi=std::min(31.f,lo+1.f);
    out.fraction=slice-lo;
    float x=src[0]*31.f,y=src[1]*31.f+0.5f;
    out.u[0]=((x+lo*32.f)+0.5f)/1024.f;out.u[1]=((x+hi*32.f)+0.5f)/1024.f;
    out.v={y/32.f,y/32.f};
  } else if(layout==2) {
    float blue=src[2]*15.f,lo=std::floor(blue),hi=std::min(15.f,lo+1.f);
    out.fraction=blue-lo;
    float x=src[0]*15.f,y=src[1]*15.f+0.5f;
    out.u[0]=((x+lo*16.f)+0.5f)/256.f;out.u[1]=((x+hi*16.f)+0.5f)/256.f;
    out.v={y/16.f,y/16.f};
  } else if(layout==3) {
    float blue=src[2]*15.f,lo=std::floor(blue),hi=std::ceil(blue);
    out.fraction=blue-lo;
    float y0=std::max(std::min(4.f,std::floor(lo*0.25f)),0.f);
    float x0=std::max(std::min(4.f,lo-y0*4.f),0.f);
    float y1=std::max(std::min(std::floor(hi*0.25f),4.f),0.f);
    float x1=std::max(std::min(hi-y1*4.f,4.f),0.f);
    out.u={(x0*0.25f+0.0078125f)+0.234375f*src[0],(x1*0.25f+0.0078125f)+0.234375f*src[0]};
    out.v={(y0*0.25f+0.0078125f)+0.234375f*src[1],(y1*0.25f+0.0078125f)+0.234375f*src[1]};
  } else throw std::invalid_argument("oracle layout");
  return out;
}
F sample(const Case &f,int plane,float u,float v) {
  if(f.sampler==1) return {u,v,(u+v)*0.25f,f.lower[3]};
  return plane==0?f.lower:f.upper;
}
F main(const Case &f,int layout,int variant,int mode,int extra_mode) {
  auto uv=coordinates(f.source,layout);
  F a=sample(f,0,uv.u[0],uv.v[0]),b=sample(f,1,uv.u[1],uv.v[1]),out=f.source;
  float mask=1.f;
  if(variant!=0)mask=weight(f.mask,mode);
  if(variant==2)mask=mask*weight(f.extra,extra_mode);
  for(int c=0;c<3;++c) {
    float ref;
    if(layout==0 && variant==0)ref=clip(mix(clip(a[c]),clip(b[c]),uv.fraction));
    else ref=mix(a[c],b[c],uv.fraction);
    float adjusted=clip(f.source[c]+(ref-f.source[c])*f.alpha);
    out[c]=variant==0?adjusted:mix(f.source[c],adjusted,mask);
  }
  return out;
}
} // namespace oracle

std::vector<Case> fixtures() {
  std::vector<Case> out;std::mt19937 rng(108);std::uniform_real_distribution<float> unit(0.f,1.f);
  for(int i=0;i<4096;++i) {
    Case f{};
    for(int c=0;c<4;++c) {
      f.source[c]=unit(rng);f.mask[c]=unit(rng)*2.f-0.5f;f.extra[c]=unit(rng)*2.f-0.5f;
      f.lower[c]=unit(rng)*4.f-1.5f;f.upper[c]=unit(rng)*4.f-1.5f;
    }
    f.alpha=unit(rng)*4.f-1.f;f.sampler=i%2;
    if(i%17==0) f.source[3]=-0.f;
    if(i%19==0) f.source[3]=1.25f;
    if(i%23==0) f.source[3]=-0.75f;
    if(i%31==0) f.alpha=0.f;
    if(i%37==0) f.mask={0.f,0.f,0.f,0.f};
    if(i%41==0) f.extra={0.f,0.f,0.f,0.f};
    out.push_back(f);
  }
  Case base{{0.31f,0.73f,0.42f,-0.f},{0.2f,0.3f,0.4f,0.1f},{0.4f,0.1f,0.25f,0.25f},
            {-2.f,0.2f,2.f,-3.f},{3.f,0.8f,-2.f,2.f},0.65f,0};
  for(int r=0;r<=8;++r)for(int g=0;g<=8;++g)for(int b=0;b<=8;++b) {
    Case f=base;f.source[0]=float(r)/8.f;f.source[1]=float(g)/8.f;f.source[2]=float(b)/8.f;
    f.sampler=1;out.push_back(f);
  }
  // F32 RNE neighbors of every blue plane and tile row boundary in all layouts.
  for(float last:{63.f,31.f,15.f})for(int b=0;b<=int(last);++b) {
    float x=float(b)/last;
    for(float z:{std::nextafter(x,0.f),x,std::nextafter(x,1.f)})for(int kind=0;kind<2;++kind) {
      Case f=base;f.source[2]=std::max(0.f,std::min(z,1.f));f.sampler=kind;out.push_back(f);
    }
  }
  const float edges[]={-1.f,-0.f,0.f,std::nextafter(0.001f,0.f),0.001f,std::nextafter(0.001f,1.f),
    std::nextafter(0.01f,0.f),0.01f,std::nextafter(0.01f,1.f),0.25f,0.5f,std::nextafter(1.f,0.f),1.f,std::nextafter(1.f,2.f),2.f};
  for(float edge:edges)for(int c=0;c<4;++c) {
    Case f=base;f.alpha=edge;f.mask={0.f,0.f,0.f,0.f};f.mask[c]=edge;f.extra=f.mask;out.push_back(f);
    f=base;f.mask={edge,edge,edge,edge};f.extra={edge,edge,edge,edge};out.push_back(f);
    f=base;f.lower={edge,edge,edge,edge};f.upper={edge,edge,edge,edge};out.push_back(f);
  }
  // Cancellation exposes the exact left-to-right channel sum order.
  for(F m:{F{16777216.f,-16777216.f,0.5f,0.25f},F{0.5f,16777216.f,-16777216.f,0.25f},
           F{-2.f,3.f,-2.f,2.f}}) {Case f=base;f.mask=m;f.extra=m;out.push_back(f);}
  // Exact zero callback results and pre-mix plane clipping discriminate normal plain.
  for(float z:{0.f,0.5f/63.f,1.f/63.f}) {
    Case f=base;f.source[2]=z;f.alpha=1.f;f.lower={0.f,0.f,0.f,0.f};f.upper=f.lower;out.push_back(f);
    f.lower={-1.f,2.f,-1.f,7.f};f.upper={2.f,-1.f,2.f,-7.f};out.push_back(f);
  }
  while(out.size()%W)out.push_back(base);
  return out;
}
uint32_t bits(float x) {uint32_t u;std::memcpy(&u,&x,4);return u;}
void equal(float got,float expected,const std::string &where) {
  if(!std::isfinite(got)||!std::isfinite(expected)||std::abs(got-expected)>Tolerance)
    throw std::runtime_error(where+" got="+std::to_string(got)+" expected="+std::to_string(expected));
}
// Callback UVs refer to atlas Let variables; export their independent oracle flag in that same scope.
Halide::Expr coordinate_scope(Halide::Expr scope,Halide::Expr flag) {
  if(const auto *let=scope.as<Halide::Internal::Let>())
    return Halide::Internal::Let::make(let->name,let->value,coordinate_scope(let->body,flag));
  return flag;
}
size_t invalid_flags(const Halide::Buffer<float> &out,int channel,size_t &checks) {
  size_t invalid=0;
  for(int y=0;y<out.height();++y)for(int x=0;x<out.width();++x) {
    ++checks;if(out(x,y,channel)!=1.f)++invalid;
  }
  return invalid;
}
void type_contract() {
  const la::RGBA z{0.f,0.f,0.f,0.f};
  const la::Sampler sampler=[](Halide::Expr u,Halide::Expr v)->la::RGBA{return {u,v,0.f,0.f};};
  auto reject=[&](auto action) {bool bad=false;try {action();}catch(const std::invalid_argument &) {bad=true;}
    if(!bad)throw std::runtime_error("invalid input accepted");};
  for(int bad:{-1,4,100})reject([&]{la::apply(static_cast<la::Layout>(bad),la::Variant::Plain,z,0.f,z,z,la::Mask::R,la::Mask::R,sampler);});
  for(int bad:{-1,3,100})reject([&]{la::apply(la::Layout::Normal512,static_cast<la::Variant>(bad),z,0.f,z,z,la::Mask::R,la::Mask::R,sampler);});
  for(int bad:{-1,16,100})for(int which=0;which<2;++which)reject([&]{la::apply(la::Layout::Normal512,la::Variant::Plain,z,0.f,z,z,
    which==0?static_cast<la::Mask>(bad):la::Mask::R,which==1?static_cast<la::Mask>(bad):la::Mask::R,sampler);});
  for(int group=0;group<4;++group)for(int c=0;c<(group==3?1:4);++c)reject([&]{
    la::RGBA src=z,m=z,e=z;Halide::Expr a=0.f;
    if(group==0)src[c]=Halide::cast<double>(0.f);if(group==1)m[c]=0;if(group==2)e[c]=0;
    if(group==3)a=Halide::cast<double>(0.f);
    la::apply(la::Layout::Normal512,la::Variant::Plain,src,a,m,e,la::Mask::R,la::Mask::R,sampler);
  });
  for(int c=0;c<4;++c)reject([&]{la::apply(la::Layout::Normal512,la::Variant::Plain,z,0.f,z,z,la::Mask::R,la::Mask::R,
    [c](Halide::Expr,Halide::Expr)->la::RGBA {la::RGBA v{0.f,0.f,0.f,0.f};v[c]=0;return v;});});
  reject([&]{la::apply(la::Layout::Normal512,la::Variant::Plain,z,0.f,z,z,la::Mask::R,la::Mask::R,{});});
}
int main(int argc,char **argv) {
  try {
    if(argc!=3||std::string(argv[1])!="--backend")throw std::invalid_argument("usage: lut_atlas_contract --backend cpu|cuda|opencl");
    std::string backend=argv[2];Halide::Target target=Halide::get_host_target();target.set_feature(Halide::Target::StrictFloat);
    if(backend=="cuda")target.set_feature(Halide::Target::CUDA);
    else if(backend=="opencl") {target.set_feature(Halide::Target::OpenCL);target.set_feature(Halide::Target::CLDoubles);}
    else if(backend!="cpu")throw std::invalid_argument("unknown backend");
    if(std::fesetround(FE_TONEAREST)!=0)throw std::runtime_error("cannot select RNE");
    type_contract();auto cases=fixtures();const int H=int(cases.size())/W;
    Halide::Buffer<float> data(Fields,W,H);
    for(size_t i=0;i<cases.size();++i) {
      const Case &f=cases[i];int x=int(i)%W,y=int(i)/W;
      for(int c=0;c<4;++c) {data(c,x,y)=f.source[c];data(4+c,x,y)=f.mask[c];data(8+c,x,y)=f.extra[c];
        data(12+c,x,y)=f.lower[c];data(16+c,x,y)=f.upper[c];}
      data(20,x,y)=f.alpha;data(21,x,y)=float(f.sampler);
      data(22,x,y)=0.f;data(23,x,y)=0.f;data(24,x,y)=0.f;
    }
    Halide::Var x("x"),y("y"),c("c"),xo("xo"),yo("yo"),xi("xi"),yi("yi");
    auto pixel=[&](int offset)->la::RGBA{return {data(offset,x,y),data(offset+1,x,y),data(offset+2,x,y),data(offset+3,x,y)};};
    auto schedule=[&](Halide::Func &f,int channels) {
      f.bound(c,0,channels);
      if(backend=="cpu")f.parallel(y).vectorize(x,8);
      else f.gpu_tile(x,y,xo,yo,xi,yi,16,8);
    };
    float worst=0.f;size_t checks=0,validity_checks=0,coordinate_checks=0,host_rejections=0;
    for(int layout=0;layout<4;++layout)for(int variant=0;variant<3;++variant) {
      // All 16 groups are separately tested below; each profile/variant also checks source mask staging.
      int mode=(layout*3+variant)%16,extra_mode=15-mode;int tap=0;
      // These expectations come only from the scalar source transcription and input fixtures.
      Halide::Buffer<float> expected_uv(4,W,H);
      for(size_t i=0;i<cases.size();++i) {
        auto uv=oracle::coordinates(cases[i].source,layout);
        for(int plane=0;plane<2;++plane) {
          expected_uv(plane*2,int(i)%W,int(i)/W)=uv.u[plane];
          expected_uv(plane*2+1,int(i)%W,int(i)/W)=uv.v[plane];
        }
      }
      Halide::Expr sampler_valid=Halide::cast<bool>(true);
      la::Sampler sample=[&](Halide::Expr u,Halide::Expr v)->la::RGBA {
        using namespace Halide;int plane=tap++,offset=12+4*plane;la::RGBA out;
        la::detail::Steps arithmetic;
        la::RGBA coordinate{u,v,arithmetic.mul(arithmetic.add(u,v),0.25f),data(15,x,y)};
        Expr right_uv=abs(u-expected_uv(plane*2,x,y))<=Tolerance && abs(v-expected_uv(plane*2+1,x,y))<=Tolerance;
        sampler_valid=sampler_valid && arithmetic.finish(arithmetic.valid && right_uv);
        for(int ch=0;ch<4;++ch)out[ch]=arithmetic.finish(
          select(data(21,x,y)==1.f,coordinate[ch],data(offset+ch,x,y)));
        return out;
      };
      auto rgba=la::apply(static_cast<la::Layout>(layout),static_cast<la::Variant>(variant),pixel(0),data(20,x,y),
        pixel(4),pixel(8),static_cast<la::Mask>(mode),static_cast<la::Mask>(extra_mode),sample);
      if(tap!=2)throw std::runtime_error("not exactly two sampler calls");
      auto values=std::vector<Halide::Expr>(rgba.color.begin(),rgba.color.end());
      values.push_back(Halide::cast<float>(rgba.valid));
      values.push_back(Halide::cast<float>(coordinate_scope(rgba.valid,sampler_valid)));
      Halide::Func f;f(x,y,c)=Halide::mux(c,values);schedule(f,6);
      Halide::Buffer<float> got=f.realize({W,H,6},target);got.copy_to_host();
      if(invalid_flags(got,4,validity_checks))throw std::runtime_error("atlas domain rejected fixture");
      if(invalid_flags(got,5,coordinate_checks))throw std::runtime_error("original sampler coordinates or callback arithmetic differ from independent oracle");
      for(size_t i=0;i<cases.size();++i) {
        F expected=oracle::main(cases[i],layout,variant,mode,extra_mode);int xx=int(i)%W,yy=int(i)/W;
        for(int ch=0;ch<4;++ch) {
          float actual=got(xx,yy,ch);equal(actual,expected[ch],"main "+std::to_string(layout)+"/"+std::to_string(variant)+" case "+std::to_string(i)+" channel "+std::to_string(ch));
          worst=std::max(worst,std::abs(actual-expected[ch]));++checks;
        }
        // Copy evidence compares actual output against actual supplied source, never a computed sampler.
        if(bits(got(xx,yy,3))!=bits(data(3,xx,yy)))throw std::runtime_error("source alpha bits changed");
      }
      if(layout==0 && variant==0) {
        // The production domain flag is checked independently of the coordinate oracle.
        int guard_tap=0;
        auto guard_value=la::apply(la::Layout::Normal512,la::Variant::Plain,pixel(0),data(20,x,y),
          pixel(4),pixel(8),la::Mask::R,la::Mask::R,
          [&](Halide::Expr,Halide::Expr)->la::RGBA {return pixel(12+4*guard_tap++);});
        auto guard_values=std::vector<Halide::Expr>(guard_value.color.begin(),guard_value.color.end());
        guard_values.push_back(Halide::cast<float>(guard_value.valid));
        Halide::Func guard;guard(x,y,c)=Halide::mux(c,guard_values);schedule(guard,5);
        Halide::Buffer<float> baseline=guard.realize({16,8,5},target);baseline.copy_to_host();
        if(invalid_flags(baseline,4,validity_checks))throw std::runtime_error("valid guard baseline rejected");
        // The plain profile must validate even unused masks and sampled alpha channels.
        for(int field=0;field<=20;++field)for(float bad:{std::numeric_limits<float>::quiet_NaN(),
                                                      std::numeric_limits<float>::infinity(),
                                                      -std::numeric_limits<float>::infinity()}) {
          float saved=data(field,0,0);data(field,0,0)=bad;data.set_host_dirty();
          Halide::Buffer<float> ignored=guard.realize({16,8,5},target);ignored.copy_to_host();
          size_t rejected=invalid_flags(ignored,4,validity_checks);
          data(field,0,0)=saved;data.set_host_dirty();
          if(rejected!=1)throw std::runtime_error("nonfinite field must host-reject exactly one pixel: "+std::to_string(field));
          ++host_rejections;
        }
        for(int ch=0;ch<3;++ch)for(float bad:{-0.01f,1.01f}) {
          float saved=data(ch,0,0);data(ch,0,0)=bad;data.set_host_dirty();
          Halide::Buffer<float> ignored=guard.realize({16,8,5},target);ignored.copy_to_host();
          size_t rejected=invalid_flags(ignored,4,validity_checks);
          data(ch,0,0)=saved;data.set_host_dirty();
          if(rejected!=1)throw std::runtime_error("RGB outside finite-qualified domain must host-reject exactly one pixel");
          ++host_rejections;
        }
      }
    }
    // Exhaustive group order and both-mask product, using every fixture and all 256 group pairs.
    std::vector<Halide::Expr> weights;
    la::detail::Steps steps;
    for(int a=0;a<16;++a)for(int b=0;b<16;++b) {
      auto v=steps.mul(la::detail::weight(steps,pixel(4),static_cast<la::Mask>(a)),
                       la::detail::weight(steps,pixel(8),static_cast<la::Mask>(b)));
      weights.push_back(v);
    }
    // One shared Let nest around mux; do not replicate all 256 stages into every lane.
    weights.push_back(Halide::cast<float>(steps.valid));
    Halide::Func masks;masks(x,y,c)=steps.finish(Halide::mux(c,weights));schedule(masks,257);
    Halide::Buffer<float> mgot=masks.realize({W,H,257},target);mgot.copy_to_host();
    if(invalid_flags(mgot,256,validity_checks))throw std::runtime_error("mask pair arithmetic invalid");
    for(size_t i=0;i<cases.size();++i)for(int a=0;a<16;++a)for(int b=0;b<16;++b) {
      equal(mgot(int(i)%W,int(i)/W,a*16+b),oracle::weight(cases[i].mask,a)*oracle::weight(cases[i].extra,b),"mask pair");++checks;
    }
    // Check each single group too: product zero must not hide a wrong group sum.
    la::detail::Steps singles;std::vector<Halide::Expr> single_values;
    for(int a=0;a<16;++a)single_values.push_back(la::detail::weight(singles,pixel(4),static_cast<la::Mask>(a)));
    single_values.push_back(Halide::cast<float>(singles.valid));
    Halide::Func single;single(x,y,c)=singles.finish(Halide::mux(c,single_values));schedule(single,17);
    Halide::Buffer<float> sgot=single.realize({W,H,17},target);sgot.copy_to_host();
    if(invalid_flags(sgot,16,validity_checks))throw std::runtime_error("single mask arithmetic invalid");
    for(size_t i=0;i<cases.size();++i)for(int a=0;a<16;++a) {equal(sgot(int(i)%W,int(i)/W,a),oracle::weight(cases[i].mask,a),"single mask");++checks;}
    if(host_rejections!=69)throw std::runtime_error("all 69 negative probes must host-reject");
    std::cout<<"PASS backend="<<backend<<" source_mains=9 lite_defined_functions=3 fixtures="<<cases.size()
      <<" checks="<<checks<<" validity_checks="<<validity_checks<<" coordinate_checks="<<coordinate_checks
      <<" host_rejections="<<host_rejections<<" tolerance="<<Tolerance<<" worst_main="<<worst<<" gpu_tile="<<(backend!="cpu")<<"\n";
    return 0;
  }catch(const std::exception &e) {std::cerr<<e.what()<<"\n";return 1;}
}
