#include "../generator/graph/diff_texture_consumers.h"
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

namespace d = pixelmaster::graph::diff_texture;
namespace u = pixelmaster::graph::uv_remap;
using Halide::Expr;
using Halide::Buffer;
using F2 = std::array<float,2>;
using F4 = std::array<float,4>;
constexpr int Fields = 20, Rows = 4129;
constexpr double Tolerance = 5e-5;
static void check(bool b, const char *why) { if (!b) throw std::runtime_error(why); }
static bool bits(float a, float b) { return std::memcmp(&a,&b,4)==0; }
static void near(float a, float b) {
  check(std::isfinite(a) && std::isfinite(b) && std::abs(double(a)-double(b))<=Tolerance,
        "absolute 5e-5 numeric mismatch");
}
// Independent scalar transcription; no production expressions supply expected values.
namespace oracle {
static float add(float a,float b) { volatile float r=a+b; return r; }
static float mul(float a,float b) { volatile float r=a*b; return r; }
static float div(float a,float b) { volatile float r=a/b; return r; }
static F4 tap(const Buffer<float> &in,int i,int slot,F2 uv) {
  F4 out;
  for(int c=0;c<4;++c) {
    float ax=float((slot+1)*(c+1))*.125f;
    float ay=float((slot+2)*(c+2))*(-.0625f);
    out[c]=add(in(i,4+slot*4+c),add(mul(uv[0],ax),mul(uv[1],ay)));
  }
  return out;
}
struct Expected { F4 rgba; F2 at, shift; F4 first, original, warped; bool valid; };
static Expected run(d::DiffMode mode,const Buffer<float> &in,int i) {
  F2 uv{in(i,0),in(i,1)},at=uv;
  F4 first=tap(in,i,0,uv), original{},warped{},out{};
  bool valid=true;
  auto used=[&](float x){valid=valid && std::isfinite(x);return x;};
  for(int k=0;k<4;++k)used(in(i,k));
  valid=valid && in(i,2)!=0.f && in(i,3)!=0.f;
  int base=mode==d::DiffMode::MergeRgBa?2:0;
  F2 shift{div(used(first[base]),in(i,2)),div(used(first[base+1]),in(i,3))};
  used(shift[0]);used(shift[1]);
  if(mode==d::DiffMode::Plain)out={shift[0],shift[1],0.f,0.f};
  else {
    at={add(uv[0],shift[0]),add(uv[1],shift[1])}; used(at[0]);used(at[1]);
    if(mode==d::DiffMode::Liquify) {
      original=tap(in,i,2,uv);warped=tap(in,i,3,at);
      out={used(original[0]),used(original[1]),add(used(warped[2]),shift[0]),add(used(warped[3]),shift[1])};
    } else {
      warped=tap(in,i,1,at);
      out={add(used(warped[0]),shift[0]),add(used(warped[1]),shift[1]),0.f,0.f};
    }
  }
  for(float x:out)used(x);
  return {out,at,shift,first,original,warped,valid};
}
} // namespace oracle

static Buffer<float> fixtures(int n,d::DiffMode mode) {
  Buffer<float> in(n,Fields); std::mt19937 rng(119042);
  for(int i=0;i<n;++i) {
    for(int c=0;c<Fields;++c)in(i,c)=(float(rng()>>8)/16777216.f-.5f)*4.f;
    in(i,2)=i%2?-3.25f:7.5f;in(i,3)=i%3?-5.5f:11.f;
    if(n==Rows && i<4096)continue;
    int edge=n==Rows?i-4096:i;
    const float inf=std::numeric_limits<float>::infinity();
    const float nan=std::numeric_limits<float>::quiet_NaN();
    const float max=std::numeric_limits<float>::max();
    int active=mode==d::DiffMode::MergeRgBa?6:4,unused=mode==d::DiffMode::MergeRgBa?4:6;
    switch(edge) {
      case 0:in(i,2)=-1.f;in(i,3)=-2.f;break;
      case 1:in(i,2)=0.f;break;
      case 2:in(i,3)=-0.f;break;
      case 3:in(i,2)=inf;break;
      case 4:in(i,3)=nan;break;
      case 5:in(i,0)=inf;break;
      case 6:in(i,1)=nan;break;
      case 7:in(i,2)=0x1p-20f;break;
      case 8:in(i,3)=-0x1p-20f;break;
      case 9:in(i,2)=std::numeric_limits<float>::denorm_min();break;
      case 10:in(i,active)=inf;break;
      case 11:in(i,active+1)=nan;break;
      case 12:in(i,unused)=inf;break;
      case 13:in(i,unused+1)=nan;break;
      case 14:in(i,12)=inf;break;
      case 15:in(i,19)=inf;break;
      case 16:in(i,14)=inf;in(i,15)=nan;break;
      case 17:in(i,16)=inf;in(i,17)=nan;break;
      case 18:in(i,8)=inf;break;
      case 19:in(i,10)=inf;in(i,11)=nan;break;
      case 20:in(i,2)=max;in(i,3)=max;break;
      case 21:in(i,2)=-max;in(i,3)=-max;break;
      case 22:in(i,active)=max;in(i,2)=.25f;break;
      case 23:in(i,0)=-0.f;in(i,1)=0.f;break;
      case 24:in(i,0)=max;in(i,1)=-max;break;
      case 25:in(i,active)=max;in(i,2)=1.f;break;
      case 26:in(i,2)=-inf;break;
      case 27:in(i,3)=inf;break;
      case 28:in(i,0)=std::nextafter(.5f,0.f);break;
      case 29:in(i,1)=std::nextafter(.5f,1.f);break;
      case 30:in(i,2)=-0x1p-60f;break;
      case 31:in(i,3)=0x1p-60f;break;
      case 32:in(i,0)=-2.f;in(i,1)=3.f;break;
    }
  }
  return in;
}

// Each returned channel owns its lets. Unused-channel overflow cannot poison
// a consumed channel; the consumer seals callback coordinates in its outer lets.
static u::Sampler sampler(const Buffer<float> &in,Expr index,int slot) {
  return [&in,index,slot](Expr x,Expr y) {
    u::RGBA out;
    for(int c=0;c<4;++c) {
      u::detail::Stage s;
      Expr ax=float((slot+1)*(c+1))*.125f;
      Expr ay=float((slot+2)*(c+2))*(-.0625f);
      out[c]=s.seal(s.add(in(index,4+slot*4+c),s.add(s.mul(x,ax),s.mul(y,ay))));
    }
    return out;
  };
}
// Schedule the caller's actual variable, including tiny-tail realizations.
static Buffer<float> realize(const std::vector<Expr> &values,Halide::Var x,int n,const Halide::Target &target) {
  using namespace Halide;
  Var y("row"),c("field");Func out;
  out(x,y,c)=mux(c,values);out.bound(c,0,int(values.size()));
  if(target.has_gpu_feature()) {Var tx,ty;out.gpu_tile(x,y,tx,ty,16,4,TailStrategy::GuardWithIf);}
  else out.vectorize(x,8,TailStrategy::GuardWithIf);
  Buffer<float> result(n,1,int(values.size()));out.realize(result,target);result.copy_to_host();return result;
}
static void persist(const std::filesystem::path &dir,d::DiffMode mode,int n,
                    const Buffer<float> &actual,const std::vector<oracle::Expected> &expected) {
  const std::string name="mode"+std::to_string(int(mode))+"_N"+std::to_string(n);
  const uint16_t endian=1;
  check(*reinterpret_cast<const uint8_t*>(&endian)==1,"F32 artifact requires little-endian host");
  std::vector<float> data,reference;data.reserve(size_t(n)*41);reference.reserve(size_t(n)*21);
  for(int row=0;row<n;++row) {
    for(int field=0;field<41;++field)data.push_back(actual(row,0,field));
    const auto &e=expected[row];
    reference.insert(reference.end(),e.rgba.begin(),e.rgba.end());
    reference.insert(reference.end(),e.at.begin(),e.at.end());
    reference.insert(reference.end(),e.shift.begin(),e.shift.end());
    for(const auto *values:{&e.first,&e.original,&e.warped})reference.insert(reference.end(),values->begin(),values->end());
    reference.push_back(float(e.valid));
  }
  auto write=[&](const std::string &suffix,const std::vector<float> &values) {
    const auto path=dir/(name+suffix);std::ofstream out(path,std::ios::binary);
    check(bool(out),"open raw artifact");out.write(reinterpret_cast<const char*>(values.data()),std::streamsize(values.size()*sizeof(float)));out.close();
    check(bool(out)&&std::filesystem::file_size(path)==values.size()*sizeof(float),"complete raw artifact write");
  };
  write(".actual.f32",data);write(".oracle.f32",reference);
  std::vector<std::string> labels{"out.r","out.g","out.b","out.a","sample_u","sample_v","actual_valid"};
  for(int i=0;i<Fields;++i)labels.push_back("input"+std::to_string(i));
  for(const auto *prefix:{"lut0","source_center","warped"})for(const auto *channel:{"r","g","b","a"})labels.push_back(std::string(prefix)+"."+channel);
  labels.push_back("original_u");labels.push_back("original_v");check(labels.size()==41,"actual schema fields");
  std::vector<std::string> oracle_labels{"out.r","out.g","out.b","out.a","sample_u","sample_v","shift_u","shift_v"};
  for(const auto *prefix:{"lut0","source_center","warped"})for(const auto *channel:{"r","g","b","a"})oracle_labels.push_back(std::string(prefix)+"."+channel);
  oracle_labels.push_back("oracle_valid");check(oracle_labels.size()==21,"oracle schema fields");
  const auto path=dir/(name+".schema.json");std::ofstream schema(path);check(bool(schema),"open schema");
  schema<<"{\"format\":\"little-endian IEEE754 F32 row-major; all rows including invalid and unused poison\",\"rows\":"<<n<<",\"mode\":"<<int(mode)<<",\"actual_file\":\""<<name<<".actual.f32\",\"oracle_file\":\""<<name<<".oracle.f32\",\"actual_columns\":[";
  for(size_t i=0;i<labels.size();++i)schema<<(i?",":"")<<'"'<<labels[i]<<'"';schema<<"],\"oracle_columns\":[";
  for(size_t i=0;i<oracle_labels.size();++i)schema<<(i?",":"")<<'"'<<oracle_labels[i]<<'"';schema<<"]}\n";schema.close();check(bool(schema),"complete schema write");
}
static void run(d::DiffMode mode,int n,const Halide::Target &target,const std::filesystem::path &dir) {
  using namespace Halide;
  Buffer<float> in=fixtures(n,mode); Var x("sample");
  int lutCalls=0,srcCalls=0;
  u::Sampler lut=[&](Expr a,Expr b) {int slot=lutCalls++;return sampler(in,x,slot)(a,b);};
  u::Sampler src=[&](Expr a,Expr b) {int slot=2+srcCalls++;return sampler(in,x,slot)(a,b);};
  u::UVExpr uv{in(x,0),in(x,1)};
  auto r=d::DiffTexture(mode,lut,src,uv,in(x,2),in(x,3));
  check(lutCalls==(mode==d::DiffMode::MergeRgBa?2:1),"actual LUT call count");
  check(srcCalls==(mode==d::DiffMode::Liquify?2:0),"actual source call count");
  auto first=sampler(in,x,0)(uv[0],uv[1]);
  auto original=sampler(in,x,2)(uv[0],uv[1]);
  auto warped=sampler(in,x,mode==d::DiffMode::Liquify?3:1)(r.sample_uv[0],r.sample_uv[1]);
  std::vector<Expr> v(r.rgba.begin(),r.rgba.end());
  v.insert(v.end(),r.sample_uv.begin(),r.sample_uv.end()); // 4..5 final tap coordinate
  v.push_back(cast<float>(r.valid)); // 6
  for(int k=0;k<Fields;++k)v.push_back(in(x,k)); // 7..26 raw bit echoes
  v.insert(v.end(),first.begin(),first.end()); // 27..30
  v.insert(v.end(),original.begin(),original.end()); // 31..34 independent source input
  v.insert(v.end(),warped.begin(),warped.end()); // 35..38
  v.push_back(uv[0]);v.push_back(uv[1]); // 39..40 original tap coordinate
  auto actual=realize(v,x,n,target);
  std::vector<oracle::Expected> references;references.reserve(n);
  for(int i=0;i<n;++i)references.push_back(oracle::run(mode,in,i));
  persist(dir,mode,n,actual,references);
  int validCount=0,invalidCount=0;
  for(int i=0;i<n;++i) {
    const auto &expected=references[i];
    bool flag=actual(i,0,6)==1.f;
    check(actual(i,0,6)==float(expected.valid),"actual validity disagrees with independent oracle");
    bool rejected=false;try {d::check_valid(flag);}catch(const std::domain_error &) {rejected=true;}
    check(rejected==!expected.valid,"host validity rejection");
    for(int c=0;c<Fields;++c)check(bits(actual(i,0,7+c),in(i,c)),"raw input bits changed");
    if(!expected.valid) {++invalidCount;continue;}
    ++validCount;
    for(int c=0;c<4;++c)near(actual(i,0,c),expected.rgba[c]);
    for(int k=0;k<2;++k) {
      near(actual(i,0,4+k),expected.at[k]);near(actual(i,0,39+k),in(i,k));
      int base=mode==d::DiffMode::MergeRgBa?2:0;
      near(actual(i,0,27+base+k),expected.first[base+k]);
      if(mode==d::DiffMode::Liquify) {
        near(actual(i,0,31+k),expected.original[k]);near(actual(i,0,37+k),expected.warped[2+k]);
        check(bits(actual(i,0,k),actual(i,0,31+k)),"Liquify RG must copy independent same-backend source input bits");
      } else if(mode==d::DiffMode::MergeRgBa)near(actual(i,0,35+k),expected.warped[k]);
    }
    if(mode!=d::DiffMode::Liquify)for(int c=2;c<4;++c)check(bits(actual(i,0,c),0.f),"BA must be exact positive zero");
  }
  check(validCount>0 && invalidCount>0,"missing valid or rejected cases");
  if(n==Rows)check(validCount>=4096,"random finite cases unexpectedly rejected");
  std::cout<<"mode="<<int(mode)<<" rows="<<n<<" valid="<<validCount<<" invalid="<<invalidCount<<" PASS\n";
}
static void api_checks() {
  using namespace Halide;
  u::Sampler good=[](Expr,Expr){return u::RGBA{0.f,1.f,2.f,3.f};};
  auto reject=[](auto f){bool bad=false;try{f();}catch(const std::invalid_argument &){bad=true;}check(bad,"invalid API accepted");};
  Expr vector=cast(Float(32,4),Internal::Ramp::make(Expr(0),Expr(1),4));
  std::vector<Expr> bad{Expr(),Expr(1),cast<double>(1.f),cast<bool>(Expr(1)),vector};
  for(auto mode:{d::DiffMode::Plain,d::DiffMode::Liquify,d::DiffMode::MergeRgBa}) {
    for(Expr b:bad) {
      reject([&]{d::DiffTexture(mode,good,good,{b,Expr(.2f)},1.f,1.f);});
      reject([&]{d::DiffTexture(mode,good,good,{.1f,.2f},b,1.f);});
      reject([&]{d::DiffTexture(mode,good,good,{.1f,.2f},1.f,b);});
      for(int channel=0;channel<4;++channel) {
        u::Sampler wrong=[b,channel](Expr,Expr){u::RGBA r{0.f,0.f,0.f,0.f};r[channel]=b;return r;};
        reject([&]{d::DiffTexture(mode,wrong,good,{.1f,.2f},1.f,1.f);});
        if(mode==d::DiffMode::Liquify)reject([&]{d::DiffTexture(mode,good,wrong,{.1f,.2f},1.f,1.f);});
        else d::DiffTexture(mode,good,wrong,{.1f,.2f},1.f,1.f);
      }
    }
    reject([&]{d::DiffTexture(mode,{},good,{.1f,.2f},1.f,1.f);});
    if(mode==d::DiffMode::Liquify)reject([&]{d::DiffTexture(mode,good,{}, {.1f,.2f},1.f,1.f);});
    else d::DiffTexture(mode,good,{}, {.1f,.2f},1.f,1.f);
  }
  reject([&]{d::DiffTexture(d::DiffMode(99),good,good,{.1f,.2f},1.f,1.f);});
  std::cout<<"API PASS\n";
}
int main(int argc,char **argv) {
  if(argc!=3){std::cerr<<"usage: diff_texture_contract cpu|cuda|opencl EXPORT_DIRECTORY\n";return 2;}
  const std::string backend=argv[1];
  if(backend!="cpu" && backend!="cuda" && backend!="opencl")return 2;
  const std::filesystem::path dir=argv[2];std::filesystem::create_directories(dir);
  Halide::Target target=Halide::get_host_target().with_feature(Halide::Target::StrictFloat);
  if(backend=="cuda"){target.set_feature(Halide::Target::CUDA);target.set_feature(Halide::Target::CUDACapability86);}
  if(backend=="opencl"){target.set_feature(Halide::Target::OpenCL);target.set_feature(Halide::Target::CLDoubles);}
  bool passed=true;
  try{api_checks();}catch(const Halide::Error &e){passed=false;std::cerr<<"API FAIL "<<e.what()<<'\n';}
  catch(const std::exception &e){passed=false;std::cerr<<"API FAIL "<<e.what()<<'\n';}
  for(auto mode:{d::DiffMode::Plain,d::DiffMode::Liquify,d::DiffMode::MergeRgBa})for(int n:{Rows,7,8,9}) {
    try{run(mode,n,target,dir);}
    catch(const Halide::Error &e){passed=false;std::cerr<<"mode="<<int(mode)<<" rows="<<n<<" FAIL "<<e.what()<<'\n';}
    catch(const std::exception &e){passed=false;std::cerr<<"mode="<<int(mode)<<" rows="<<n<<" FAIL "<<e.what()<<'\n';}
  }
  return passed?0:1;
}
