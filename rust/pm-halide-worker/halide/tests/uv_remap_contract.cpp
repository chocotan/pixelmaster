#include "../generator/graph/uv_remap.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace u = pixelmaster::graph::uv_remap;
using Halide::Buffer;
using F2=std::array<float,2>;
using F4=std::array<float,4>;
constexpr int N=4225, W=17, H=13, Fields=14;
constexpr double Tolerance=5e-5;
static void check(bool v,const char *msg) { if(!v) throw std::runtime_error(msg); }
static bool bits(float a,float b) { return std::memcmp(&a,&b,sizeof a)==0; }
// Separate scalar transcription: volatile stores force each source F32 step.
namespace oracle {
static float add(float a,float b) { volatile float r=a+b; return r; }
static float sub(float a,float b) { volatile float r=a-b; return r; }
static float mul(float a,float b) { volatile float r=a*b; return r; }
static float div(float a,float b) { volatile float r=a/b; return r; }
static float clamp(float x) { return std::clamp(x,0.f,1.f); }
static F4 sample(const Buffer<float> &t,F2 uv,bool linear) {
  F4 r{};
  if(!linear) {
    int x=int(std::clamp(std::floor(mul(uv[0],float(W))),0.f,float(W-1)));
    int y=int(std::clamp(std::floor(mul(uv[1],float(H))),0.f,float(H-1)));
    for(int c=0;c<4;++c) r[c]=t(x,y,c);
  } else {
    float px=sub(mul(uv[0],float(W)),.5f), py=sub(mul(uv[1],float(H)),.5f);
    float ix=std::floor(px),iy=std::floor(py),fx=sub(px,ix),fy=sub(py,iy);
    int x0=int(std::clamp(ix,0.f,float(W-1))), x1=int(std::clamp(add(ix,1.f),0.f,float(W-1)));
    int y0=int(std::clamp(iy,0.f,float(H-1))), y1=int(std::clamp(add(iy,1.f),0.f,float(H-1)));
    for(int c=0;c<4;++c) {
      float a=add(mul(t(x0,y0,c),sub(1.f,fx)),mul(t(x1,y0,c),fx));
      float b=add(mul(t(x0,y1,c),sub(1.f,fx)),mul(t(x1,y1,c),fx));
      r[c]=add(mul(a,sub(1.f,fy)),mul(b,fy));
    }
  }
  return r;
}
static F4 catmull(const Buffer<float> &t,F2 uv,bool linear) {
  float pos[2][3],w[2][3]; const float size[2]{W,H};
  for(int k=0;k<2;++k) {
    float p=mul(uv[k],size[k]),p1=add(std::floor(sub(p,.5f)),.5f),f=sub(p,p1);
    float w0=mul(f,add(-.5f,mul(f,sub(1.f,mul(.5f,f)))));
    float w1=add(1.f,mul(mul(f,f),add(-2.5f,mul(1.5f,f))));
    float w2=mul(f,add(.5f,mul(f,sub(2.f,mul(1.5f,f)))));
    float w3=mul(mul(f,f),add(-.5f,mul(.5f,f)));
    float w12=add(w1,w2),o=div(w2,add(w1,w2));
    pos[k][0]=div(sub(p1,1.f),size[k]); pos[k][1]=div(add(p1,o),size[k]); pos[k][2]=div(add(p1,2.f),size[k]);
    w[k][0]=w0;w[k][1]=w12;w[k][2]=w3;
  }
  F4 r{};
  for(int j=0;j<3;++j) for(int i=0;i<3;++i) {
    F4 t0=sample(t,{pos[0][i],pos[1][j]},linear);
    for(int c=0;c<4;++c) r[c]=add(r[c],mul(mul(t0[c],w[0][i]),w[1][j]));
  }
  return r;
}
static float smooth(F2 uv) {
  float x=sub(2.49f,std::abs(mul(4.98f,sub(uv[0],.5f))));
  float y=sub(2.49f,std::abs(mul(4.98f,sub(uv[1],.5f))));
  return clamp(std::min(x,y));
}
} // namespace oracle
struct Variant { bool edge=false,uvmap=false,cat=false,ba=false,show=false; int xp=0,yp=0; };
struct Fixtures {
  Buffer<float> input{N,Fields},tex{W,H,4},offset{W,H,4};
  Fixtures() {
    std::mt19937 random(0x109abc);
    auto unit=[&](){return float(random()>>8)/16777216.f;};
    for(int c=0;c<4;++c) for(int y=0;y<H;++y) for(int x=0;x<W;++x) {
      tex(x,y,c)=(unit()*2.f-.5f)*(c==3?2.f:1.f);
      offset(x,y,c)=unit()*2.f-1.f;
    }
    const float edge[]{-2.f,-.001f,-0.f,0.f,std::nextafter(0.f,1.f),.5f/17.f,
      std::nextafter(.5f,0.f),.5f,std::nextafter(.5f,1.f),1.f,std::nextafter(1.f,2.f),2.f,
      (2.49f-1.f)/4.98f+.5f,std::nextafter((2.49f-1.f)/4.98f+.5f,0.f),-.125f,1.125f};
    for(int i=0;i<N;++i) {
      for(int k=0;k<6;++k) input(i,k)=i<128?edge[(i+k*3)%16]:unit()*1.5f-.25f;
      input(i,6)=i%11==0?-2.5f:.73f; input(i,7)=i%7==0?0.f:1.19f;
      input(i,8)=.7f;input(i,9)=-.31f;input(i,10)=.27f;input(i,11)=1.13f;
      if(i%19==0) {input(i,8)=256.f;input(i,9)=-.0001220703125f;input(i,10)=-63.25f;input(i,11)=-2.f;}
      if(i%23==0) {input(i,6)=-8.f;input(i,7)=.0009765625f;}
      if(i>=16 && i<32) {
        float center=(float(i%W)+.5f)/float(W);
        input(i,0)=i%3==0?std::nextafter(center,0.f):(i%3==1?center:std::nextafter(center,1.f));
        input(i,1)=(float(i%H)+.5f)/float(H);
      }
      input(i,12)=edge[i%16];
      const float cf[]{-100.f,-.00001f,-0.f,0.f,.1f,1.f,4.98f,10000.f};
      input(i,13)=cf[i%8];
      if(i<16) { input(i,0)=input(i,2);input(i,1)=input(i,3); }
    }
    for(int c=0;c<4;++c) { tex(0,0,c)=c==0?-0.f:float(c)-1.5f; offset(0,0,c)=0.f; }
  }
};
static u::Sampler sampler(const Buffer<float> &t,bool linear) {
  return [&t,linear](Halide::Expr x,Halide::Expr y)->u::RGBA {
    using namespace Halide;
    u::detail::Stage s;
    if(!linear) {
      Expr ix=cast<int32_t>(clamp(floor(s.mul(x,float(W))),0.f,float(W-1)));
      Expr iy=cast<int32_t>(clamp(floor(s.mul(y,float(H))),0.f,float(H-1)));
      return s.finish({t(ix,iy,0),t(ix,iy,1),t(ix,iy,2),t(ix,iy,3)},{x,y}).rgba;
    }
    Expr px=s.sub(s.mul(x,float(W)),.5f),py=s.sub(s.mul(y,float(H)),.5f);
    Expr ix=s.let(floor(px)),iy=s.let(floor(py)),fx=s.sub(px,ix),fy=s.sub(py,iy);
    Expr x0=cast<int32_t>(clamp(ix,0.f,float(W-1))),x1=cast<int32_t>(clamp(s.add(ix,1.f),0.f,float(W-1)));
    Expr y0=cast<int32_t>(clamp(iy,0.f,float(H-1))),y1=cast<int32_t>(clamp(s.add(iy,1.f),0.f,float(H-1)));
    u::RGBA r;
    for(int c=0;c<4;++c) {
      Expr a=s.add(s.mul(t(x0,y0,c),s.sub(1.f,fx)),s.mul(t(x1,y0,c),fx));
      Expr b=s.add(s.mul(t(x0,y1,c),s.sub(1.f,fx)),s.mul(t(x1,y1,c),fx));
      r[c]=s.add(s.mul(a,s.sub(1.f,fy)),s.mul(b,fy));
    }
    return s.finish(r,{x,y}).rgba;
  };
}
static std::vector<Variant> variants(int group) {
  std::vector<Variant> r;
  if(group==2) { r={{},{false,true},{false,true,false,false,true},{false,false,false,false,true}};return r; }
  for(bool edge:{false,true}) for(bool uvmap:{false,true}) for(bool cat:{false,true}) {
    if(group==0 && uvmap) continue;
    Variant v;v.edge=edge;v.uvmap=uvmap;v.cat=cat;r.push_back(v);
    if(group==3) {v.ba=true;r.push_back(v);}
    if(group==4 && edge) for(int xp=0;xp<3;++xp) for(int yp=0;yp<3;++yp) {
      if(xp==0 && yp==0) continue;v.xp=xp;v.yp=yp;r.push_back(v);
    }
  }
  return r;
}
struct Expected { F4 color;F2 at; };
static Expected expected(int group,const Fixtures &f,int i,Variant v,bool linear) {
  using namespace oracle;
  F2 src{f.input(i,0),f.input(i,1)},dst{f.input(i,2),f.input(i,3)},at=src,d{};
  if(group<2) {
    F2 off=group==0?src:F2{f.input(i,4),f.input(i,5)};
    F4 t=sample(f.offset,off,linear);
    d={mul(sub(t[0],t[1]),.25f),mul(sub(t[2],t[3]),.25f)};
    if(group==1) {
      d={mul(d[0],f.input(i,6)),mul(d[1],f.input(i,7))};
      d={add(mul(d[0],f.input(i,8)),mul(d[1],f.input(i,9))),add(mul(d[0],f.input(i,10)),mul(d[1],f.input(i,11)))};
    }
    if(v.edge) {float factor=smooth(src);for(float &x:d)x=mul(x,factor);}
    at={add(src[0],d[0]),add(src[1],d[1])};
  } else if(group>=3 && v.edge) {
    float factor;
    if(group==3) factor=smooth(src);
    else {
      float cf=f.input(i,13),x=1.f,y=1.f;
      if(v.xp==1)x=sub(div(cf,2.f),std::abs(mul(cf,std::max(sub(.5f,src[0]),0.f))));
      if(v.xp==2)x=sub(div(cf,2.f),std::abs(mul(cf,std::max(sub(src[0],.5f),0.f))));
      if(v.yp==1)y=sub(div(cf,2.f),std::abs(mul(cf,std::max(sub(.5f,src[1]),0.f))));
      if(v.yp==2)y=sub(div(cf,2.f),std::abs(mul(cf,std::max(sub(src[1],.5f),0.f))));
      factor=cf<0.f?1.f:clamp(std::min(x,y));
    }
    for(int k=0;k<2;++k)at[k]=add(dst[k],mul(sub(src[k],dst[k]),factor));
  }
  F4 c;
  if(group==2 && v.show) c={f.input(i,12),f.input(i,12),f.input(i,12),1.f};
  else {
    c=v.cat && !v.uvmap && group!=2?catmull(f.tex,at,linear):sample(f.tex,at,linear);
    if(v.uvmap && group!=0) {
      if(group==3) {
        F4 cur=sample(f.tex,dst,linear);int base=v.ba?2:0;
        for(int k=0;k<2;++k) {c[base+k]=add(c[base+k],sub(at[k],dst[k]));c[2-base+k]=cur[2-base+k];}
      } else for(int k=0;k<2;++k)c[k]=add(c[k],group==1?d[k]:sub(at[k],dst[k]));
    }
  }
  return {c,at};
}
static void near(float a,float b,const char *why) {
  if(!std::isfinite(a)||!std::isfinite(b)||std::abs(double(a)-double(b))>Tolerance) {
    std::cerr<<why<<" actual="<<a<<" expected="<<b<<'\n';throw std::runtime_error(why);
  }
}
static void run_variant(int group,const Fixtures &f,Variant v,bool linear,const Halide::Target &target) {
  using namespace Halide;
  Var x("x"),y("y"),c("c");
  u::UVExpr src{f.input(x,0),f.input(x,1)},dst{f.input(x,2),f.input(x,3)};
  auto tex=sampler(f.tex,linear),off=sampler(f.offset,linear);
  u::Sampling sampling{v.cat?u::Filter::CatmullRom:u::Filter::Direct,{Expr(float(W)),Expr(float(H))}};
  u::Result r;
  if(group==0)r=u::normal_warp(tex,off,src,v.edge,sampling);
  if(group==1)r=u::v2_warp(tex,off,src,{f.input(x,4),f.input(x,5)},{f.input(x,6),f.input(x,7)},
    {f.input(x,8),f.input(x,9),f.input(x,10),f.input(x,11)},v.edge,v.uvmap,sampling);
  if(group==2)r=u::face_warp_3d(tex,src,dst,f.input(x,12),v.show,v.uvmap);
  if(group==3)r=u::reshape_normal(tex,src,dst,v.edge,v.uvmap,v.ba?u::Channels::BA:u::Channels::RG,sampling);
  if(group==4)r=u::reshape_adj_clamp_edge(tex,src,dst,v.edge,f.input(x,13),u::Protect(v.xp),u::Protect(v.yp),v.uvmap,sampling);
  // Baselines are loads from the same actual backend texture inputs, never
  // CPU-computed callback colors. Echo every supplied scalar and texture texel.
  u::RGBA warped=tex(r.sample_uv[0],r.sample_uv[1]),current=tex(dst[0],dst[1]);
  std::vector<Expr> values(r.rgba.begin(),r.rgba.end());values.insert(values.end(),r.sample_uv.begin(),r.sample_uv.end());
  values.insert(values.end(),warped.begin(),warped.end());values.insert(values.end(),current.begin(),current.end());
  for(int k=0;k<Fields;++k)values.push_back(f.input(x,k));
  for(int k=0;k<4;++k)values.push_back(f.tex(x%W,(x/W)%H,k));
  for(int k=0;k<4;++k)values.push_back(f.offset(x%W,(x/W)%H,k));
  const int validity_channel=int(values.size());values.push_back(cast<float>(r.valid));
  Func out;out(x,y,c)=mux(c,values);out.bound(c,0,int(values.size()));
  if(target.has_gpu_feature()) { Var tx("tx"),ty("ty");out.gpu_tile(x,y,tx,ty,16,4,TailStrategy::GuardWithIf); }
  else out.vectorize(x,8,TailStrategy::GuardWithIf);
  Buffer<float> actual(N,1,int(values.size()));out.realize(actual,target);actual.copy_to_host();
  int copied=0,alpha_diff=0;
  for(int i=0;i<N;++i) {
    check(actual(i,0,validity_channel)==1.f,"finite-intermediate profile rejected fixture");
    Expected e=expected(group,f,i,v,linear);
    for(int k=0;k<4;++k)near(actual(i,0,k),e.color[k],"RGBA");
    for(int k=0;k<2;++k)near(actual(i,0,4+k),e.at[k],"sample UV");
    auto bw=oracle::sample(f.tex,e.at,linear),bc=oracle::sample(f.tex,{f.input(i,2),f.input(i,3)},linear);
    for(int k=0;k<4;++k){near(actual(i,0,6+k),bw[k],"warped input");near(actual(i,0,10+k),bc[k],"destination input");}
    for(int k=0;k<Fields;++k)check(bits(actual(i,0,14+k),f.input(i,k)),"scalar input echo bits");
    for(int k=0;k<4;++k) {
      check(bits(actual(i,0,14+Fields+k),f.tex(i%W,(i/W)%H,k)),"RGBA texture input bits");
      check(bits(actual(i,0,18+Fields+k),f.offset(i%W,(i/W)%H,k)),"offset input bits");
    }
    if(group==3 && v.uvmap) {
      int base=v.ba?0:2;
      for(int k=0;k<2;++k)check(bits(actual(i,0,base+k),actual(i,0,10+base+k)),"unwarped channels must copy same-backend bits");
      copied++;
    } else if(!(group==2 && v.show) && (!v.cat || v.uvmap || group==2)) {
      int base=v.uvmap?2:0;
      for(int k=base;k<4;++k)check(bits(actual(i,0,k),actual(i,0,6+k)),"direct channels must copy same-backend bits");
      copied++;
    }
    if(!bits(actual(i,0,9),actual(i,0,13)))alpha_diff++;
  }
  check(alpha_diff>0,"fixture must distinguish warped and unwarped alpha");
  if(!v.cat || v.uvmap || group==2)check(copied>0 || v.show,"missing bit-copy checks");
}
static void api_checks() {
  using namespace Halide;
  u::UVExpr uv{Expr(.25f),Expr(.75f)};
  u::Sampler good=[](Expr,Expr){return u::RGBA{Expr(0.f),Expr(1.f),Expr(2.f),Expr(3.f)};};
  auto reject=[](auto fn){bool caught=false;try{fn();}catch(const std::invalid_argument&){caught=true;}check(caught,"invalid API accepted");};
  // Construct legal vector IR first; rejection occurs in the public API.
  Expr vector=cast(Float(32,4),Internal::Ramp::make(Expr(0),Expr(1),4));
  const std::vector<Expr> bad{Expr(),Expr(1),cast<double>(1.f),cast<bool>(Expr(1)),vector};
  for(const Expr &b:bad) {
    reject([&]{u::normal_warp(good,good,{b,uv[1]},false);});
    u::Sampler wrong=[b](Expr,Expr){return u::RGBA{Expr(0.f),Expr(0.f),Expr(0.f),b};};
    reject([&]{u::normal_warp(good,wrong,uv,false);});
    reject([&]{u::normal_warp(wrong,good,uv,false);});
    reject([&]{u::v2_warp(good,good,uv,uv,uv,{Expr(1.f),Expr(0.f),b,Expr(1.f)},false,false);});
    reject([&]{u::face_warp_3d(good,uv,uv,b,true,false);});
    reject([&]{u::reshape_adj_clamp_edge(good,uv,uv,true,b,u::Protect::Low,u::Protect::High,false);});
  }
  reject([&]{u::normal_warp(good,good,uv,false,{u::Filter(99),uv});});
  reject([&]{u::reshape_normal(good,uv,uv,false,true,u::Channels(99));});
  reject([&]{u::reshape_adj_clamp_edge(good,uv,uv,true,Expr(1.f),u::Protect(99),u::Protect::None,false);});
  reject([&]{u::normal_warp({},good,uv,false);});
}
int main(int argc,char **argv) {
  std::string backend="cpu";
  for(int i=1;i<argc;++i) {
    if(std::string(argv[i])=="--backend" && i+1<argc)backend=argv[++i];
    else {std::cerr<<"usage: contract --backend cpu|cuda|opencl\n";return 2;}
  }
  if(backend!="cpu" && backend!="cuda" && backend!="opencl")return 2;
  Halide::Target target=Halide::get_host_target().with_feature(Halide::Target::StrictFloat);
  if(backend=="cuda")target.set_feature(Halide::Target::CUDA);
  if(backend=="opencl"){target.set_feature(Halide::Target::OpenCL);target.set_feature(Halide::Target::CLDoubles);}
  bool passed=true;
  try{api_checks();std::cout<<"API PASS\n";}catch(const std::exception &e){passed=false;std::cerr<<"API FAIL "<<e.what()<<'\n';}
  try {
    using namespace Halide;
    u::Sampler constant=[](Expr,Expr){return u::RGBA{0.f,0.f,0.f,1.f};};
    auto bad=u::normal_warp(constant,constant,{Expr(std::numeric_limits<float>::max()),Expr(.5f)},true);
    auto good=u::normal_warp(constant,constant,{Expr(.5f),Expr(.5f)},true);
    Var x;Func flag;flag(x)=Tuple(cast<int32_t>(bad.valid),cast<int32_t>(good.valid));
    if(target.has_gpu_feature()){Var block,thread;flag.gpu_tile(x,block,thread,32,TailStrategy::GuardWithIf);}
    auto flags=flag.realize({8},target);
    for(int k=0;k<2;++k){Buffer<int32_t> f=flags[k];f.copy_to_host();for(int i=0;i<8;++i)check(f(i)==k,"hidden intermediate overflow validity regression");}
  } catch(const Halide::Error&e) {passed=false;std::cerr<<e.what()<<'\n';}
    catch(const std::exception&e) {passed=false;std::cerr<<e.what()<<'\n';}
  Fixtures fixture;
  const char *names[]{"FacialRefine_NormalWarp","FacialRefine_V2Warp","FaceWarp3D","ReshapeNormal","ReshapeNormalAdjClampEdge"};
  for(int group=0;group<5;++group) {
    int failed=0,tested=0;
    for(bool linear:{false,true})for(Variant v:variants(group)) {
      try{run_variant(group,fixture,v,linear,target);}
      catch(const Halide::Error &e){++failed;std::cerr<<names[group]<<" variant="<<tested<<" FAIL "<<e.what()<<'\n';}
      catch(const std::exception &e){++failed;std::cerr<<names[group]<<" variant="<<tested<<" FAIL "<<e.what()<<'\n';}
      ++tested;
    }
    std::cout<<names[group]<<' '<<(failed?"FAIL":"PASS")<<" variants="<<tested<<" failed="<<failed<<" rows="<<N<<'\n';passed &= failed==0;
  }
  return passed?0:1;
}
