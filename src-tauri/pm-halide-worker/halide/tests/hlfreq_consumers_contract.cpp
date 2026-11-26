#include "../generator/graph/hlfreq_consumers.h"
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

using namespace Halide;
namespace hc=pixelmaster::graph::hlfreq_consumers;
using Row=std::array<float,36>;
using Color=std::array<float,4>;
constexpr int N=4129, BOUNDARIES=33;
constexpr float TOL=5e-5f;
static const float INF=std::numeric_limits<float>::infinity();
static void need(bool b,const std::string &s) { if(!b) throw std::runtime_error(s); }
static uint32_t bits(float f) { uint32_t u;std::memcpy(&u,&f,4);return u; }
static float frombits(uint32_t u) {float f;std::memcpy(&f,&u,4);return f;}
static void near(float a,float b,const std::string &label) {
  if(std::isnan(b)) {need(std::isnan(a),label+" expected NaN");return;}
  if(std::isinf(b)) {need(bits(a)==bits(b),label+" expected signed Inf");return;}
  need(std::isfinite(a)&&std::fabs(a-b)<=TOL,label+" actual="+std::to_string(a)+" expected="+std::to_string(b));
}
// Independent shader arithmetic: each primitive is evaluated and stored as volatile F32.
struct F32 {
  bool valid=true;
  float use(float v) {valid=valid&&std::isfinite(v);return v;}
  float add(float a,float b) {volatile float r=a+b;return use(r);}
  float sub(float a,float b) {volatile float r=a-b;return use(r);}
  float mul(float a,float b) {volatile float r=a*b;return use(r);}
  float div(float a,float b) {valid=valid&&b!=0.f;volatile float r=a/b;return use(r);}
  float root(float a) {volatile float r=std::sqrt(a);return use(r);}
  float min(float a,float b) {return use(std::min(a,b));}
  float clamp(float a,float lo,float hi) {return use(std::min(std::max(a,lo),hi));}
  float mix(float a,float b,float t) {
    float om=sub(1.f,t),l=mul(a,om),r=mul(b,t);return add(l,r);
  }
};
// Supplied test samplers are arbitrary polynomial textures, not a fit to any original asset.
static Color callback(int kind,float u,float v,const Row &r) {
  F32 f;Color c;int base=12+4*kind;
  for(int k=0;k<3;++k) {
    if(kind==5) {
      float a=f.mul(f.mul(u,u),.25f+float(k)*.125f);
      float b=f.mul(u,.5f-float(k)*.0625f);
      c[k]=f.add(f.add(f.add(a,b),r[base+k]),f.mul(v,.03125f));
    } else {
      float a=f.mul(u,.03125f*float(kind+1)*float(k+1));
      float b=f.mul(v,-.015625f*float(k+1));
      c[k]=f.add(f.add(r[base+k],a),b);
    }
  }
  c[3]=r[base+3];return c;
}
struct Trace {int kind;hc::UV uv;hc::RGBA rgba;};
struct Seen {int kind;std::array<float,2> uv;Color rgba;};
struct Expected {Color rgba;bool valid;};
static Expected oracle(bool roi,const Row &r,const std::vector<Seen> &t) {
  F32 f;
  size_t cursor=0;
  auto sample=[&](int kind,std::array<float,2> uv,int count)->Color {
    need(cursor<t.size()&&t[cursor].kind==kind,"oracle callback order");
    const Seen &z=t[cursor++];
    for(int k=0;k<2;++k) {near(z.uv[k],uv[k],"callback UV");f.use(z.uv[k]);}
    for(int k=0;k<count;++k) f.use(z.rgba[k]);
    return z.rgba;
  };
  std::array<float,2> uv{r[8],r[9]}, at=roi?std::array<float,2>{r[10],r[11]}:uv;
  f.use(uv[0]);f.use(uv[1]);
  Color src=sample(0,uv,4),out=src,face{},skin{};
  float outer;
  if(roi) {face=sample(4,at,1);outer=face[0];}
  else {skin=sample(3,at,1);outer=skin[0];}
  if(outer>.001f) {
    if(roi) skin=sample(3,at,1);
    Color base=sample(1,at,3),nb=sample(2,at,3);
    std::array<float,3> high,rh,ref{src[0],src[1],src[2]};
    for(int k=0;k<3;++k) high[k]=f.sub(src[k],base[k]);
    rh=high;
    float spot=f.use(r[0]);
    if(spot>0.f) {
      std::array<float,3> ah;
      for(int k=0;k<3;++k) ah[k]=f.add(f.mul(high[k],.5f),.5f);
      auto l0=sample(5,{ah[0],.5f},1);ah[0]=l0[0];
      auto l1=sample(5,{ah[0],.5f},0);ah[1]=f.use(l1[1]);
      auto l2=sample(5,{ah[0],.5f},0);ah[2]=f.use(l2[2]);
      for(auto &v:ah) v=f.mul(f.sub(v,.5f),2.f);
      float rr=f.mul(ah[0],ah[0]),gg=f.mul(ah[1],ah[1]),bb=f.mul(ah[2],ah[2]);
      float w=f.mul(f.root(f.add(f.add(rr,gg),bb)),.577350259f);
      float mn=f.min(src[0],f.min(src[1],src[2]));
      float acne=f.use(r[2]);
      if(w>acne||mn<.01f) {
        float mask=roi?f.use(face[1]):skin[0];
        float factor=f.use(r[3]),low=f.use(r[4]);
        float ht=f.mul(spot,mask),alpha=f.min(f.add(low,.2f),1.f);
        float bt=f.mul(f.mul(alpha,spot),mask);
        for(int k=0;k<3;++k) {
          float sh=f.mul(high[k],factor);
          rh[k]=f.mix(high[k],sh,ht);
          ref[k]=f.add(f.mix(base[k],nb[k],bt),rh[k]);
        }
      }
    }
    float ret=f.use(r[1]);
    if(ret>0.f) {
      std::array<float,3> var;
      for(int k=0;k<3;++k) {float v=f.mul(rh[k],7.07f);var[k]=f.min(f.mul(v,v),1.f);}
      float p=f.clamp(f.mul(f.sub(f.min(src[0],f.sub(nb[0],.1f)),.2f),4.f),0.f,1.f);
      float mean=f.div(f.add(f.add(var[0],var[1]),var[2]),3.f);
      float wf=f.sub(1.f,f.div(mean,f.add(mean,.1f)));
      wf=f.mix(1.f,wf,.9f);
      float w=f.mul(f.mul(wf,p),ret),hf=f.use(r[5]);
      for(int k=0;k<3;++k) ref[k]=f.add(f.mix(ref[k],nb[k],w),f.mul(rh[k],hf));
    }
    float lo=f.use(r[6]),hi=f.use(r[7]);f.valid=f.valid&&lo<=hi;
    float w=roi?f.mul(skin[0],face[0]):skin[0];
    for(int k=0;k<3;++k) {
      float diff=f.clamp(f.sub(ref[k],src[k]),lo,hi);
      out[k]=f.mix(src[k],f.add(src[k],diff),w);
    }
  }
  return {out,f.valid};
}
static float acne_of(const Row &r) {
  auto src=callback(0,r[8],r[9],r),base=callback(1,r[8],r[9],r);
  F32 f;float u=f.add(f.mul(f.sub(src[0],base[0]),.5f),.5f);
  auto a=callback(5,u,.5f,r);auto b=callback(5,a[0],.5f,r);
  float ar=f.mul(f.sub(a[0],.5f),2.f),ag=f.mul(f.sub(b[1],.5f),2.f),ab=f.mul(f.sub(b[2],.5f),2.f);
  float rr=f.mul(ar,ar),gg=f.mul(ag,ag),bb=f.mul(ab,ab);
  return f.mul(f.root(f.add(f.add(rr,gg),bb)),.577350259f);
}
static std::vector<Row> rows() {
  std::mt19937 gen(114);std::uniform_real_distribution<float> unit(0.f,1.f);
  std::vector<Row> all(N);
  for(int n=0;n<N;++n) {
    Row &r=all[n];
    r={.7f,.6f,.2f,.8f,.3f,.4f,-.2f,.2f,0.f,0.f,0.f,0.f,
       .5f,.6f,.7f,-0.f,.3f,.4f,.5f,INF,.4f,.5f,.6f,INF,
       .8f,INF,INF,INF,.9f,.4f,INF,INF,.04f,-.03f,.1f,INF};
    if(n>=BOUNDARIES) {
      for(int k=0;k<2;++k) r[k]=unit(gen)*1.4f-.2f;
      r[2]=unit(gen)*1.8f;r[3]=unit(gen)*3.f-1.f;r[4]=unit(gen)*2.f-.5f;r[5]=unit(gen)*2.f-.5f;
      for(int k=8;k<12;++k) r[k]=unit(gen)*4.f-2.f;
      for(int k:{12,13,14,16,17,18,20,21,22})r[k]=unit(gen)*1.5f-.25f;
      r[24]=unit(gen)*1.2f-.1f;r[28]=unit(gen)*1.2f-.1f;r[29]=unit(gen)*1.4f-.2f;
      for(int k=32;k<35;++k)r[k]=unit(gen)*.5f-.25f;
      r[15]=(n%17==0)?INF:frombits(0x3f000000u+uint32_t(n));
      continue;
    }
    switch(n) {
      case 0:r[24]=r[28]=std::nextafter(.001f,0.f);break;
      case 1:r[24]=r[28]=.001f;break;
      case 2:r[24]=r[28]=std::nextafter(.001f,INF);break;
      case 3:r[0]=r[1]=0.f;break;
      case 4:r[0]=r[1]=0.f;r[6]=.1f;r[7]=.2f;break;
      case 5:r[0]=std::nextafter(0.f,-1.f);break;
      case 6:r[1]=std::nextafter(0.f,-1.f);break;
      case 7:r[0]=std::nextafter(0.f,1.f);break;
      case 8:r[1]=std::nextafter(0.f,1.f);break;
      case 9:case 10:case 11: {
        r[2]=acne_of(r);
        if(n==10)r[2]=std::nextafter(r[2],-INF);
        if(n==11)r[2]=std::nextafter(r[2],INF);
        break;
      }
      case 12:case 13:case 14:
        r[12]=.01f;r[2]=100.f;
        if(n==13)r[12]=std::nextafter(.01f,0.f);
        if(n==14)r[12]=std::nextafter(.01f,INF);
        break;
      case 15:r[6]=.2f;r[7]=-.2f;break;
      case 16:r[6]=.2f;r[7]=-.2f;r[24]=r[28]=0.f;break;
      case 17:r[13]=INF;break;
      case 18:r[15]=INF;break;
      case 19:r[15]=frombits(0x80000000u);break;
      case 20:r[0]=0.f;r[32]=INF;break;
      case 21:r[2]=100.f;r[3]=r[4]=INF;break;
      case 22:r[32]=INF;break;
      case 23:r[12]=-.1f;r[3]=INF;break;
      case 24:r[0]=0.f;r[12]=1e20f;r[16]=0.f;break;
      case 25:r[1]=0.f;r[5]=INF;break;
      case 26:r[5]=INF;break;
      case 27:r[24]=r[28]=0.f;for(int k=0;k<8;++k)r[k]=INF;r[16]=r[20]=INF;break;
      case 28:r[0]=0.f;r[29]=INF;break;
      case 29:r[12]=-.1f;r[29]=INF;break;
      case 30:r[24]=r[28]=0.f;r[12]=r[15]=-0.f;break;
      case 31:r[10]=INF;break;
      case 32:r[0]=r[1]=0.f;r[6]=.125f;r[7]=.25f;r[24]=-.5f;break;
    }
  }
  return all;
}
static Expr seal_trace(Expr root,Expr value) {
  std::vector<const Internal::Let*> chain;
  while(auto *l=root.as<Internal::Let>()) {chain.push_back(l);root=l->body;}
  for(auto i=chain.rbegin();i!=chain.rend();++i)value=Internal::Let::make((*i)->name,(*i)->value,value);
  return value;
}
static void schedule(Func &f,Var x,const Target &target) {
  if(target.has_gpu_feature()) {Var xo,xi;f.gpu_tile(x,xo,xi,64,TailStrategy::GuardWithIf);}
  else f.vectorize(x,8,TailStrategy::GuardWithIf);
}
static void run_consumer(bool roi,int length,const Target &target,const std::string &directory) {
  auto input=rows();Buffer<float> data(36,N);data.set_min(0,-3);
  for(int n=0;n<N;++n)for(int k=0;k<36;++k)data(k,n-3)=input[n][k];
  ImageParam in(Float(32),2);in.set(data);Var x("x"),c("c");
  auto rd=[&](int k)->Expr{return in(k,x);};
  std::vector<Trace> traces;
  auto sampler=[&](int kind)->hc::SamplerRGBA {
    return [&,kind](Expr u,Expr v)->hc::RGBA {
      hc::detail::Stage s;hc::RGBA color;int base=12+4*kind;
      for(int k=0;k<3;++k) {
        if(kind==5) {
          Expr a=s.mul(s.mul(u,u),.25f+float(k)*.125f);
          Expr b=s.mul(u,.5f-float(k)*.0625f);
          color[k]=s.add(s.add(s.add(a,b),rd(base+k)),s.mul(v,.03125f));
        } else {
          Expr a=s.mul(u,.03125f*float(kind+1)*float(k+1));
          Expr b=s.mul(v,-.015625f*float(k+1));
          color[k]=s.add(s.add(rd(base+k),a),b);
        }
      }
      color[3]=rd(base+3);for(auto &a:color)a=s.seal(a);
      traces.push_back({kind,{u,v},color});return color;
    };
  };
  hc::Scalars p{rd(0),rd(1),rd(2),rd(3),rd(4),rd(5),rd(6),rd(7)};
  hc::Result result=roi?hc::with_roi(sampler(0),sampler(1),sampler(2),sampler(3),sampler(4),sampler(5),
                                   {rd(8),rd(9)},{rd(10),rd(11)},p):
                        hc::simple(sampler(0),sampler(1),sampler(2),sampler(3),sampler(5),{rd(8),rd(9)},p);
  std::vector<Expr> values(result.rgba.begin(),result.rgba.end());values.push_back(cast<float>(result.valid));
  for(int k=0;k<36;++k)values.push_back(rd(k));
  for(const auto &t:traces) {
    for(auto a:t.uv)values.push_back(seal_trace(result.rgba[0],a));
    for(auto a:t.rgba)values.push_back(seal_trace(result.rgba[0],a));
  }
  Func out(roi?"hlfreq_roi":"hlfreq_simple");out(x,c)=mux(c,values);schedule(out,x,target);
  {
    Buffer<float> actual(length,int(values.size()));actual.set_min(-3,0);
    out.realize(actual,target);actual.copy_to_host(); // All flags are inspected only after GPU completion.
    std::string tag=std::string(roi?"roi":"simple")+"_N"+std::to_string(length);
    if(!directory.empty()) {
      std::ofstream binary(directory+"/"+tag+".u32",std::ios::binary);
      std::ofstream schema(directory+"/"+tag+".schema.txt");
      need(bool(binary)&&bool(schema),"cannot export backend data");
      schema<<"little-endian IEEE F32 bits; column-major ["<<length<<","<<values.size()<<"], x.min=-3\n";
      schema<<"0..3 output RGBA;4 valid;5..40 actual backend input (8 scalars,sourceUV,ROIUV,6 RGBA seeds)\n";
      int col=41;for(auto &t:traces) {schema<<col<<".."<<col+5<<" sampler "<<t.kind<<" UVRGBA\n";col+=6;}
      for(int k=0;k<int(values.size());++k)for(int n=0;n<length;++n) {
        uint32_t b=bits(actual(n-3,k));binary.write(reinterpret_cast<const char*>(&b),4);
      }
    }
    int valid_count=0,invalid_count=0;
    for(int n=0;n<length;++n) {
      Row backend;for(int k=0;k<36;++k) {
        backend[k]=actual(n-3,5+k);need(bits(backend[k])==bits(input[n][k]),"backend input bits");
      }
      std::vector<Seen> seen;int col=41;
      for(auto &t:traces) {
        Seen z{t.kind,{actual(n-3,col),actual(n-3,col+1)}, {}};
        for(int k=0;k<4;++k)z.rgba[k]=actual(n-3,col+2+k);
        Color independent=callback(z.kind,z.uv[0],z.uv[1],backend);
        for(int k=0;k<4;++k)near(z.rgba[k],independent[k],tag+" callback RGBA row "+std::to_string(n));
        seen.push_back(z);col+=6;
      }
      const Seen *median=nullptr,*first_lut=nullptr;
      for(const auto &z:seen)if(z.kind==1)median=&z;
      need(median!=nullptr,"missing median trace");
      F32 coordinate_math;
      float initial_red=coordinate_math.add(coordinate_math.mul(
          coordinate_math.sub(seen[0].rgba[0],median->rgba[0]),.5f),.5f);
      for(const auto &z:seen) {
        std::array<float,2> expected_uv;
        if(z.kind==5) {
          expected_uv={first_lut?first_lut->rgba[0]:initial_red,.5f};
          if(!first_lut)first_lut=&z;
        } else {
          int at=(roi&&z.kind!=0)?10:8;expected_uv={backend[at],backend[at+1]};
        }
        for(int k=0;k<2;++k)near(z.uv[k],expected_uv[k],tag+" all callback UV row "+std::to_string(n));
      }
      Expected e=oracle(roi,backend,seen);
      need(actual(n-3,4)==float(e.valid),tag+" selected valid row "+std::to_string(n));
      need(bits(actual(n-3,3))==bits(seen[0].rgba[3]),tag+" source alpha bits");
      if(!e.valid) {++invalid_count;continue;}++valid_count;
      for(int k=0;k<3;++k)near(actual(n-3,k),e.rgba[k],tag+" result row "+std::to_string(n));
      float outer=seen[1].rgba[0];
      if(!(outer>.001f))for(int k=0;k<4;++k)
        need(bits(actual(n-3,k))==bits(seen[0].rgba[k]),tag+" source bypass bits");
    }
    need(valid_count>0,"no valid rows");if(length==N)need(invalid_count>0,"no invalid rows");
    std::cout<<tag<<" PASS valid="<<valid_count<<" invalid="<<invalid_count<<" tolerance="<<TOL<<"\n";
  }
}
static void api_types() {
  hc::SamplerRGBA good=[](Expr,Expr)->hc::RGBA{return {Expr(.5f),Expr(.6f),Expr(.7f),Expr(INF)};};
  hc::Scalars p{Expr(1.f),Expr(1.f),Expr(.2f),Expr(.8f),Expr(.3f),Expr(.4f),Expr(-.2f),Expr(.2f)};
  auto invoke=[&](bool roi,hc::SamplerRGBA source,hc::UV uv,hc::Scalars q,hc::SamplerRGBA skin) {
    return roi?hc::with_roi(source,good,good,skin,good,good,uv,{Expr(.1f),Expr(.2f)},q):
               hc::simple(source,good,good,skin,good,uv,q);
  };
  for(bool roi:{false,true}) {
    auto legal=invoke(roi,good,{Expr(.1f),Expr(.2f)},p,good);need(legal.valid.defined(),"legal API");
    std::vector<Expr> bad{Expr(),Expr(1),cast<bool>(true),Expr(1.0),Internal::Broadcast::make(Expr(1.f),4)};
    for(auto b:bad)for(int where=0;where<11;++where) {
      bool rejected=false;
      try {
        auto q=p;hc::UV uv{Expr(.1f),Expr(.2f)};auto source=good,skin=good;
        if(where==0)uv[0]=b;
        if(where>=1&&where<=8) {
          std::array<Expr*,8> fields{&q.spotless_degree,&q.retouch_degree,&q.spotless_acne_threshold,
            &q.spotless_high_freq_factor,&q.spotless_low_freq_alpha,&q.retouch_high_freq_factor,
            &q.diff_min_range,&q.diff_max_range};
          *fields[where-1]=b;
        }
        if(where==9)source=[b](Expr,Expr)->hc::RGBA{return {Expr(.5f),Expr(.6f),Expr(.7f),b};};
        if(where==10)skin=[b](Expr,Expr)->hc::RGBA{return {Expr(.5f),b,Expr(INF),Expr(INF)};};
        invoke(roi,source,uv,q,skin);
      }catch(const std::invalid_argument&){rejected=true;}
      need(rejected,"strict API accepted illegal scalar/callback type");
    }
  }
  hc::check_valid(true);bool rejected=false;
  try {hc::check_valid(false);}catch(const std::domain_error&){rejected=true;}
  need(rejected,"host validity helper must reject false");
  std::cout<<"strict API PASS\n";
}
static void rounding(const Target &target,const std::string &directory) {
  constexpr int count=18000;Buffer<double> input(count);std::vector<float> expected(count);
  std::mt19937 gen(18114);std::fesetround(FE_TONEAREST);
  for(int i=0;i<count;++i) {
    uint32_t b=0x39800000u+(gen()%0x0c000000u);if(i&1)b|=0x80000000u;
    float a=frombits(b),z=std::nextafter(a,INF);
    double midpoint=(double(a)+double(z))*.5;
    if(i%3==1)midpoint=std::nextafter(midpoint,-std::numeric_limits<double>::infinity());
    if(i%3==2)midpoint=std::nextafter(midpoint,std::numeric_limits<double>::infinity());
    input(i)=midpoint;volatile float r=static_cast<float>(midpoint);expected[i]=r;
  }
  ImageParam in(Float(64),1);in.set(input);Var x;
  hc::detail::Stage s;Expr value=s.let(pixelmaster::graph::uv_rounding::f32(in(x)));
  Func out("rounding_18000");out(x)=s.seal(value);schedule(out,x,target);
  Buffer<float> actual(count);out.realize(actual,target);actual.copy_to_host();
  std::ofstream dump;if(!directory.empty())dump.open(directory+"/rounding_18000.u32",std::ios::binary);
  for(int i=0;i<count;++i) {
    need(bits(actual(i))==bits(expected[i]),"18000 RNE bit mismatch "+std::to_string(i));
    if(dump){uint32_t b=bits(actual(i));dump.write(reinterpret_cast<const char*>(&b),4);}
  }
  std::cout<<"18000 scalar Stage RNE PASS\n";
}
int main(int argc,char **argv) {
  if(argc<2||argc>3) {std::cerr<<"usage: hlfreq_contract cpu|cuda|opencl [export-directory]\n";return 2;}
  std::string backend=argv[1],directory=argc==3?argv[2]:"";
  if(backend!="cpu"&&backend!="cuda"&&backend!="opencl")return 2;
  Target target=get_host_target().with_feature(Target::StrictFloat);
  if(backend=="cuda")target=target.with_feature(Target::CUDA).with_feature(Target::CUDACapability86);
  if(backend=="opencl")target=target.with_feature(Target::OpenCL).with_feature(Target::CLDoubles);
  if(!directory.empty())std::filesystem::create_directories(directory);
  int failures=0;
  auto group=[&](const std::string &name,auto fn) {
    try {fn();}catch(const Halide::Error &e){++failures;std::cerr<<name<<" Halide::Error "<<e.what()<<"\n";}
    catch(const std::exception &e){++failures;std::cerr<<name<<" std::exception "<<e.what()<<"\n";}
  };
  group("API",[&]{api_types();});
  group("RNE",[&]{rounding(target,directory);});
  for(bool roi:{false,true})for(int length:{N,8})
    group(std::string(roi?"ROI":"simple")+" N"+std::to_string(length),
          [&]{run_consumer(roi,length,target,directory);});
  std::cout<<"backend="<<backend<<" failed_groups="<<failures<<"\n";return failures?1:0;
}
