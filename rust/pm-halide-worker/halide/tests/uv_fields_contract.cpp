#include "../generator/graph/uv_fields.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace uf=pixelmaster::graph::uv_fields;
using namespace Halide;
using F2=std::array<float,2>;
using F4=std::array<float,4>;
constexpr int fields=19;
constexpr float tolerance=5e-5f;
// Each operation rounds independently; no header arithmetic is used by the oracle.
static float add(float a,float b){volatile float r=a+b;return r;}
static float sub(float a,float b){volatile float r=a-b;return r;}
static float mul(float a,float b){volatile float r=a*b;return r;}
static float divf(float a,float b){volatile float r=a/b;return r;}
static uint32_t bits(float f){uint32_t u;std::memcpy(&u,&f,4);return u;}
struct Call {F2 uv;F4 color;int role;};
static F4 sample_cpu(F2 p,int role,const std::array<float,fields>&v,std::vector<Call>&calls){
  F4 a;
  for(int c=0;c<4;++c){
    float x=mul(p[0],0.03125f*float(c+1));
    float y=mul(p[1],-0.015625f*float(c+2));
    float nonlinear=mul(mul(p[0],p[1]),0.0078125f*float(c+1));
    a[c]=add(add(v[15+c],float(role)*0.0625f),add(add(x,y),nonlinear));
  }
  calls.push_back({p,a,role});return a;
}
static F2 decode(F4 a,float s){return {mul(sub(a[0],a[1]),s),mul(sub(a[2],a[3]),s)};}
static F4 encode(F2 d){return {mul(std::max(0.f,d[0]),4.f),mul(std::max(0.f,-d[0]),4.f),mul(std::max(0.f,d[1]),4.f),mul(std::max(0.f,-d[1]),4.f)};}
// Profiles 0 delta, 1/2 warp nearest RG/BA flag, 3/4 Catmull RG/BA flag,
// 5 normal fuse, 6 V2, 7 V2 split, 8 eye. Flags other than 1 use RG.
static F4 oracle(int profile,const std::array<float,fields>&v,int flag,std::vector<Call>&calls){
  F2 uv={v[0],v[1]},roi={v[2],v[3]};
  if(profile==0){auto d=decode(sample_cpu(uv,1,v,calls),v[7]);return {d[0],d[1],0.f,1.f};}
  if(profile>=1&&profile<=4){
    auto map=sample_cpu(uv,1,v,calls);int ch=flag==1?2:0;
    F2 p={add(uv[0],map[ch]),add(uv[1],map[ch+1])};
    if(profile<=2)return sample_cpu(p,0,v,calls);
    std::array<F2,3>pos,w;
    for(int a=0;a<2;++a){
      float size=v[13+a],sp=mul(p[a],size),p1=add(std::floor(sub(sp,0.5f)),0.5f),f=sub(sp,p1);
      float w0=mul(f,add(-0.5f,mul(f,sub(1.f,mul(0.5f,f)))));
      float w1=add(1.f,mul(mul(f,f),add(-2.5f,mul(1.5f,f))));
      float w2=mul(f,add(0.5f,mul(f,sub(2.f,mul(1.5f,f)))));
      float w3=mul(mul(f,f),add(-0.5f,mul(0.5f,f)));
      float w12=add(w1,w2),offset=divf(w2,add(w1,w2));
      pos[0][a]=divf(sub(p1,1.f),size);pos[1][a]=divf(add(p1,offset),size);pos[2][a]=divf(add(p1,2.f),size);
      w[0][a]=w0;w[1][a]=w12;w[2][a]=w3;
    }
    F4 out={0,0,0,0};
    for(int y=0;y<3;++y)for(int x=0;x<3;++x){
      auto c=sample_cpu({pos[x][0],pos[y][1]},0,v,calls);
      for(int k=0;k<4;++k)out[k]=add(out[k],mul(mul(c[k],w[x][0]),w[y][1]));
    }
    return out;
  }
  if(profile==5){auto d=decode(sample_cpu(uv,0,v,calls),0.25f);for(int a=0;a<2;++a)d[a]=add(d[a],sub(uv[a],v[4+a]));return encode(d);}
  if(profile==8){
    auto r=decode(sample_cpu(roi,2,v,calls),0.25f);float scale=roi[0]<0.508f?v[11]:v[12];
    auto d=decode(sample_cpu(uv,0,v,calls),0.25f);
    for(int a=0;a<2;++a)d[a]=add(d[a],mul(mul(r[a],scale),v[8]));return encode(d);
  }
  auto d=decode(sample_cpu(uv,0,v,calls),0.25f);auto r=decode(sample_cpu(roi,2,v,calls),0.25f);
  float factor=v[8];
  if(profile==7){float t=roi[0]<0.5f?0.f:1.f;factor=add(mul(t,v[10]),mul(sub(1.f,t),v[9]));}
  for(int a=0;a<2;++a)d[a]=add(d[a],mul(r[a],factor));return encode(d);
}
struct ExportCall {uf::UV uv;uf::RGBA color;int role;};
static Expr f32(Expr x){return pixelmaster::graph::uv_rounding::f32(x);}
static Expr wide(Expr x){return cast<double>(x);}
static int flag_for(int profile,int i){return (profile==2||profile==4)?1:(i%4==0?-7:(i%4==1?0:2));}
static std::array<float,fields> row(const Buffer<float>&b,int i){std::array<float,fields>v;for(int k=0;k<fields;++k)v[k]=b(i,k);return v;}
static int check_profile(int profile,int n,const Target&target){
  Buffer<float> input(n,fields);Buffer<int32_t> flags(n);
  std::mt19937 rng(109u+profile);std::uniform_real_distribution<float> unit(-1.f,1.f);
  const float edges[]={-0.f,0.f,0.5f,std::nextafter(0.5f,0.f),std::nextafter(0.5f,1.f),0.508f,std::nextafter(0.508f,0.f),std::nextafter(0.508f,1.f),-1.f,1.f,2.f};
  for(int i=0;i<n;++i){
    for(int k=0;k<fields;++k)input(i,k)=unit(rng);
    input(i,13)=17.f+float(i%7);input(i,14)=29.f+float(i%11);
    // Asymmetric channels and coordinates; exercise excursions beyond unit UV.
    for(int c=0;c<4;++c)input(i,15+c)=add(input(i,15+c),float(c)*0.19f);
    if(i<33){input(i,0)=edges[i%11];input(i,2)=edges[i%11];input(i,7)=edges[(i+2)%11];input(i,8)=edges[(i+3)%11];input(i,11)=-0.7f;input(i,12)=1.3f;}
    if(i==0){for(int k=0;k<fields;++k)input(i,k)=-0.f;input(i,13)=17.f;input(i,14)=29.f;}
    if(i==1){input(i,9)=-2.f;input(i,10)=3.f;input(i,11)=-4.f;input(i,12)=5.f;}
    if(i==2 && profile==8){input(i,0)=0.f;input(i,1)=0.f;input(i,2)=0.f;input(i,3)=0.f;
      input(i,15)=0.4f;input(i,16)=0.f;input(i,17)=0.6f;input(i,18)=0.f;input(i,11)=0.3f;input(i,8)=1000000.f;}
    flags(i)=flag_for(profile,i);
  }
  Var x("x");std::array<Expr,fields>v;for(int k=0;k<fields;++k)v[k]=input(x,k);
  std::vector<ExportCall> calls;
  auto sampler=[&](int role)->uf::Sampler{return [&,role](const uf::UV&p){
    uf::RGBA out;
    for(int c=0;c<4;++c){
      Expr a=f32(wide(p[0])*wide(Expr(0.03125f*float(c+1))));
      Expr b=f32(wide(p[1])*wide(Expr(-0.015625f*float(c+2))));
      Expr base=f32(wide(v[15+c])+wide(Expr(float(role)*0.0625f)));
      Expr nonlinear=f32(wide(f32(wide(p[0])*wide(p[1])))*wide(Expr(0.0078125f*float(c+1))));
      Expr xy=f32(wide(a)+wide(b));
      out[c]=f32(wide(base)+wide(f32(wide(xy)+wide(nonlinear))));
    }
    // Export the actual callback expression in the same backend, independently
    // of output rgba; preserve Stage's lexical UV by closing over its Lets below.
    calls.push_back({p,out,role});return out;
  };};
  uf::UV uv={v[0],v[1]},roi={v[2],v[3]};uf::Result result;
  if(profile==0)result=uf::uv_delta_map(uv,sampler(1),v[7]);
  else if(profile<=4)result=uf::uv_map_warp(uv,sampler(0),sampler(1),flags(x),profile>=3,{v[13],v[14]});
  else if(profile==5)result=uf::normal_fuse_offset({v[4],v[5],v[6]},uv,sampler(0));
  else if(profile<=7)result=uf::v2_fuse_offset(uv,roi,sampler(0),sampler(2),v[8],profile==7,{v[9],v[10]});
  else result=uf::v2_fuse_eye_offset(uv,roi,sampler(0),sampler(2),{v[11],v[12]},v[8]);
  // Stage expressions intentionally have lexical Let scopes. Reuse the output's
  // binding environment to export callback inputs, never reevaluate them on CPU.
  auto close=[&](Expr e){
    std::vector<std::pair<std::string,Expr>>lets;Expr body=result.rgba[0];
    while(auto l=body.as<Internal::Let>()){lets.emplace_back(l->name,l->value);body=l->body;}
    for(auto i=lets.rbegin();i!=lets.rend();++i)e=Internal::Let::make(i->first,i->second,e);
    return e;
  };
  std::vector<Expr> outputs(result.rgba.begin(),result.rgba.end());outputs.push_back(cast<float>(result.valid));
  for(auto e:v)outputs.push_back(e);
  outputs.push_back(cast<float>(flags(x)));
  for(const auto&c:calls){for(auto e:c.uv)outputs.push_back(close(e));for(auto e:c.color)outputs.push_back(close(e));}
  Func out;out(x)=Tuple(outputs);
  if(target.has_gpu_feature()){Var block,thread;out.gpu_tile(x,block,thread,32,TailStrategy::GuardWithIf);}
  else out.vectorize(x,8,TailStrategy::GuardWithIf);
  Realization got=out.realize({n},target);for(size_t k=0;k<outputs.size();++k)got[k].copy_to_host();
  int errors=0;auto near=[&](float actual,float expected,int i,int c){
    if(!std::isfinite(actual)||!std::isfinite(expected)||std::abs(actual-expected)>tolerance){if(errors<8)std::cerr<<"profile="<<profile<<" n="<<n<<" row="<<i<<" channel="<<c<<" actual="<<actual<<" expected="<<expected<<"\n";++errors;}
  };
  for(int i=0;i<n;++i){
    std::vector<Call> expected_calls;auto values=row(input,i);auto expected=oracle(profile,values,flags(i),expected_calls);
    uf::check_valid(Buffer<float>(got[4])(i)==1.f);
    for(int c=0;c<4;++c)near(Buffer<float>(got[c])(i),expected[c],i,c);
    for(int k=0;k<fields;++k){float a=Buffer<float>(got[5+k])(i);near(a,values[k],i,5+k);if(bits(a)!=bits(values[k]))++errors;}
    near(Buffer<float>(got[5+fields])(i),float(flags(i)),i,5+fields);
    if(calls.size()!=expected_calls.size())throw std::runtime_error("oracle callback count");
    int start=6+fields;
    for(size_t k=0;k<calls.size();++k){
      for(int a=0;a<2;++a)near(Buffer<float>(got[start+int(k)*6+a])(i),expected_calls[k].uv[a],i,start+int(k)*6+a);
      for(int c=0;c<4;++c)near(Buffer<float>(got[start+int(k)*6+2+c])(i),expected_calls[k].color[c],i,start+int(k)*6+2+c);
    }
    if(profile==1||profile==2)for(int c=0;c<4;++c){
      // Warp copies the *warped* source callback, including alpha.
      if(bits(Buffer<float>(got[c])(i))!=bits(Buffer<float>(got[start+6+2+c])(i)))++errors;
    }
    if(profile==0&&(bits(Buffer<float>(got[2])(i))!=bits(0.f)||bits(Buffer<float>(got[3])(i))!=bits(1.f)))++errors;
  }
  return errors;
}

static int negative_checks(const Target&target){
  int errors=0;
  uf::UV uv={0.f,0.f};uf::Sampler good=[](const uf::UV&){return uf::RGBA{0.f,1.f,2.f,3.f};};
  Expr vector=cast(Float(32,4),Internal::Ramp::make(0,1,4));
  std::vector<Expr> bad={Expr(),Expr(1),cast<double>(1.f),cast<bool>(true),vector};
  auto rejects=[&](auto f){try{f();++errors;}catch(const std::invalid_argument&){};};
  for(auto b:bad){
    rejects([&]{uf::uv_delta_map({b,0.f},good,1.f);});
    rejects([&]{uf::normal_fuse_offset({0.f,0.f,b},uv,good);});
    rejects([&]{uf::v2_fuse_offset(uv,uv,good,good,b);});
    rejects([&]{uf::v2_fuse_eye_offset(uv,uv,good,good,{1.f,b},1.f);});
    if(!b.defined()||b.type()!=Int(32))rejects([&]{uf::uv_map_warp(uv,good,good,b,true,{1.f,1.f});});
    rejects([&]{uf::uv_map_warp(uv,good,good,Expr(0),true,{1.f,b});});
    for(int c=0;c<4;++c){uf::Sampler wrong=[=](const uf::UV&){uf::RGBA r={0.f,1.f,2.f,3.f};r[c]=b;return r;};
      rejects([&]{uf::uv_delta_map(uv,wrong,1.f);});rejects([&]{uf::uv_map_warp(uv,wrong,good,Expr(0));});
      rejects([&]{uf::normal_fuse_offset({0.f,0.f,0.f},uv,wrong);});
      rejects([&]{uf::v2_fuse_offset(uv,uv,good,wrong,1.f);});
      rejects([&]{uf::v2_fuse_eye_offset(uv,uv,wrong,good,{1.f,1.f},1.f);});
    }
  }
  rejects([&]{uf::uv_delta_map(uv,uf::Sampler{},1.f);});
  Buffer<float> data(8);data(0)=std::numeric_limits<float>::quiet_NaN();data(1)=std::numeric_limits<float>::infinity();data(2)=-std::numeric_limits<float>::infinity();data(3)=0.f;data(4)=-1.f;data(5)=1.f;data(6)=std::numeric_limits<float>::max();data(7)=-0.f;
  Var x;Expr a=data(x);uf::Sampler varying=[&](const uf::UV&){return uf::RGBA{a,a,a,a};};
  std::vector<uf::Result> r;
  r.push_back(uf::uv_delta_map(uv,varying,1.f));
  r.push_back(uf::uv_map_warp(uv,good,good,Expr(0),true,{a,1.f}));
  r.push_back(uf::normal_fuse_offset({0.f,0.f,a},uv,good));
  r.push_back(uf::v2_fuse_offset(uv,uv,good,varying,1.f));
  r.push_back(uf::v2_fuse_eye_offset(uv,uv,varying,good,{a,1.f},1.f));
  for(int c=0;c<4;++c){
    uf::Sampler one_bad=[&,c](const uf::UV&){uf::RGBA color={0.f,1.f,2.f,3.f};color[c]=a;return color;};
    r.push_back(uf::uv_delta_map(uv,one_bad,1.f));
    r.push_back(uf::uv_map_warp(uv,good,one_bad,Expr(0)));
    r.push_back(uf::normal_fuse_offset({0.f,0.f,0.f},uv,one_bad));
    r.push_back(uf::v2_fuse_offset(uv,uv,one_bad,good,1.f));
    r.push_back(uf::v2_fuse_eye_offset(uv,uv,good,one_bad,{1.f,1.f},1.f));
  }
  std::vector<Expr> checks;for(auto &z:r)checks.push_back(cast<int32_t>(z.valid));Func out;out(x)=Tuple(checks);
  if(target.has_gpu_feature()){Var b,t;out.gpu_tile(x,b,t,32,TailStrategy::GuardWithIf);}else out.vectorize(x,8,TailStrategy::GuardWithIf);
  Realization got=out.realize({8},target);for(size_t k=0;k<checks.size();++k)got[k].copy_to_host();
  for(size_t group=0;group<r.size();++group)for(int i=0;i<3;++i){bool valid=Buffer<int32_t>(got[group])(i)!=0;if(valid)++errors;try{uf::check_valid(valid);if(!valid)++errors;}catch(const std::domain_error&){if(valid)++errors;}}
  if(Buffer<int32_t>(got[1])(3)||Buffer<int32_t>(got[1])(4)||Buffer<int32_t>(got[1])(7))++errors;
  return errors;
}
static int order_witnesses(){
  // These witnesses separate original grouping and split thresholds by >5e-5.
  int errors=0;
  if(std::abs(mul(mul(0.1f,0.3f),1000000.f)-mul(0.1f,mul(0.3f,1000000.f)))<=tolerance)++errors;
  std::array<float,fields> v{};v[2]=0.504f;v[9]=-2.f;v[10]=3.f;v[11]=-2.f;v[12]=3.f;v[8]=1.f;v[15]=0.4f;
  std::vector<Call>a,b;auto split=oracle(7,v,0,a),eye=oracle(8,v,0,b);
  if(std::abs(split[0]-eye[0])<=tolerance&&std::abs(split[1]-eye[1])<=tolerance)++errors;
  return errors;
}
int main(int argc,char**argv){
  if(argc!=3||std::string(argv[1])!="--backend"||(std::string(argv[2])!="cpu"&&std::string(argv[2])!="cuda"&&std::string(argv[2])!="opencl")){
    std::cerr<<"usage: uv_fields_contract --backend cpu|cuda|opencl\n";return 2;}
  std::string backend=argv[2];Target target=get_host_target();target.set_feature(Target::StrictFloat);
  if(backend=="cuda"){target.set_feature(Target::CUDA);target.set_feature(Target::CUDACapability86);}
  if(backend=="opencl"){target.set_feature(Target::OpenCL);target.set_feature(Target::CLDoubles);}
  int errors=order_witnesses();
  // Collect failures from all five source groups; a failure never skips later groups.
  const int groups[][4]={{0,-1,-1,-1},{1,2,3,4},{5,-1,-1,-1},{6,7,-1,-1},{8,-1,-1,-1}};
  for(int g=0;g<5;++g)for(int j=0;j<4;++j)if(groups[g][j]>=0)for(int n:{8,4129}){
    try{errors+=check_profile(groups[g][j],n,target);}catch(const std::exception&e){std::cerr<<"group="<<g<<" profile="<<groups[g][j]<<" n="<<n<<" "<<e.what()<<"\n";++errors;}}
  try{errors+=negative_checks(target);}catch(const std::exception&e){std::cerr<<"negative checks: "<<e.what()<<"\n";++errors;}
  std::cout<<"uv_fields backend="<<backend<<" errors="<<errors<<" tolerance="<<tolerance<<" random_rows_per_profile=4096 boundary_rows=33\n";
  return errors?1:0;
}
