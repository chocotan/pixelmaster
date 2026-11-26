#include "../generator/graph/gauss_consumers.h"
#include "packed_outputs.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <chrono>

namespace gc=pixelmaster::graph::gauss_consumers;
using namespace Halide;
using F2=std::array<float,2>;
using F4=std::array<float,4>;
constexpr int fields=63;
constexpr float tolerance=5e-5f;
static float add(float a,float b){volatile float r=a+b;return r;}
static float sub(float a,float b){volatile float r=a-b;return r;}
static float mul(float a,float b){volatile float r=a*b;return r;}
static float divide(float a,float b){volatile float r=a/b;return r;}
static float mixf(float a,float b,float t){return add(mul(a,sub(1.f,t)),mul(b,t));}
static uint32_t bits(float f){uint32_t u;std::memcpy(&u,&f,4);return u;}
struct Call {F2 uv;F4 color;int role;};
using Row=std::array<float,fields>;
// Independent numerical callback: nonlinear asymmetric RGBA, independent red mask.
static F4 numeric_sample(F2 p,int role,const Row&v){
  F4 r;
  for(int c=0;c<4;++c){
    float xy=add(mul(p[0],0.0078125f*float(c+1)),mul(p[1],0.015625f*float(c+1)));
    float nonlinear=mul(mul(p[0],p[1]),0.00390625f*float(c+1));
    r[c]=add(v[58+c],add(xy,nonlinear));
  }
  if(role==1)r[0]=add(v[62],add(mul(p[0],0.03125f),mul(p[1],0.015625f)));
  return r;
}
static F4 oracle(int g,const Row&v,float sample,bool exposure,std::vector<Call>&calls){
  auto sample_at=[&](F2 p,int role=0){F4 r=numeric_sample(p,role,v);calls.push_back({p,r,role});return r;};
  auto coord=[&](int k,bool mask=false){int i=(mask?40:22)+2*k;return F2{v[i],v[i+1]};};
  F2 uv={v[0],v[1]};F4 center,out;
  if(g==0){
    float mask=sample_at(coord(4,true),1)[0],w=mul(mask,v[13]),norm=w;
    center=sample_at(coord(4));F4 sum{};for(int c=0;c<3;++c)sum[c]=mul(center[c],w);
    for(int k:{0,1,2,3,5,6,7,8}){
      w=mul(sample_at(coord(k,true),1)[0],v[9+k]);auto ref=sample_at(coord(k));
      for(int c=0;c<3;++c)sum[c]=add(sum[c],mul(ref[c],w));norm=add(norm,w);
    }
    norm=add(norm,0.00001f);
    for(int c=0;c<3;++c)out[c]=mixf(center[c],std::clamp(divide(sum[c],norm),0.f,1.f),mask);
    out[3]=1.f;return out;
  }
  if(g==1||g==2){
    center=sample_at(coord(4));float mask=g==2?sample_at(coord(4),1)[0]:1.f;
    bool copy=g==2&&mask<0.0005f;
    float norm=g==2?mul(v[13],mask):v[13];F4 sum;
    for(int c=0;c<4;++c)sum[c]=mul(center[c],v[13]);
    // Record all graph callbacks even for the source's inactive branch; validity
    // and output comparison use only the selected source branch.
    for(int k:{0,1,2,3,5,6,7,8}){
      auto ref=sample_at(coord(k));float m=g==2?sample_at(coord(k),1)[0]:1.f;
      float d=0.f;for(int c=0;c<4;++c){float a=sub(center[c],ref[c]),sq=mul(a,a);d=c?add(d,sq):sq;}
      volatile float root=std::sqrt(d);float dist=std::min(mul(root,v[18]),1.f);
      float w=mul(v[9+k],sub(1.f,dist));if(g==2)w=mul(w,m);
      norm=add(norm,w);for(int c=0;c<4;++c)sum[c]=add(sum[c],mul(ref[c],w));
    }
    float alpha=mul(sub(std::clamp(norm,v[19],v[20]),v[19]),v[21]);
    for(int c=0;c<4;++c)out[c]=copy?center[c]:mixf(center[c],divide(sum[c],norm),alpha);
    return out;
  }
  if(g==3){
    auto gaussian=[&](float offset){float arg=divide(mul(mul(-0.5f,offset),offset),mul(v[4],v[4]));volatile float r=std::exp(arg);return float(r);};
    center=sample_at(uv);float norm=gaussian(0.f);F4 sum;
    for(int c=0;c<4;++c)sum[c]=mul(center[c],norm);
    for(int i=1;i<=100;++i){
      float boundary=std::clamp(add(sub(sample,float(i)),1.f),0.f,1.f);if(boundary<=0.f)break;
      F2 offset={mul(float(i),v[2]),mul(float(i),v[3])};
      volatile float len=std::sqrt(add(mul(offset[0],offset[0]),mul(offset[1],offset[1])));
      float w=mul(gaussian(len),boundary);
      for(int sign:{-1,1}){
        auto ref=sample_at(sign<0?F2{sub(uv[0],offset[0]),sub(uv[1],offset[1])}:F2{add(uv[0],offset[0]),add(uv[1],offset[1])});
        for(int c=0;c<4;++c)sum[c]=add(sum[c],mul(ref[c],w));norm=add(norm,w);
      }
    }
    for(int c=0;c<4;++c){out[c]=divide(sum[c],norm);if(exposure)out[c]=mul(out[c],v[5]);}return out;
  }
  if(g==4){
    center=sample_at(uv);out=center;for(int c=0;c<3;++c)out[c]=mul(v[6],center[c]);
    const int directions[8][2]={{-1,0},{1,0},{0,-1},{0,1},{1,1},{-1,-1},{-1,1},{1,-1}};
    for(int k=0;k<8;++k){F2 p;for(int a=0;a<2;++a)p[a]=add(uv[a],directions[k][a]==0?0.f:(directions[k][a]<0?-v[2+a]:v[2+a]));
      auto ref=sample_at(p);for(int c=0;c<3;++c)out[c]=add(out[c],mul(k<4?v[7]:v[8],ref[c]));}
    return out;
  }
  out=sample_at(coord(0));for(auto &c:out)c=mul(c,0.18f);
  const float w[8]={.05f,.09f,.12f,.15f,.15f,.12f,.09f,.05f};
  for(int k=0;k<8;++k){auto ref=sample_at(coord(k+1));for(int c=0;c<4;++c)out[c]=add(out[c],mul(ref[c],w[k]));}return out;
}
struct Export {gc::UV uv;gc::RGBA color;int role;};
static Expr round32(Expr x){return pixelmaster::graph::uv_rounding::f32(x);}
static Expr wide(Expr x){return cast<double>(x);}
static void schedule(Func f,Var x,const Target&t){
  if(t.has_gpu_feature()){Var b,thread;f.gpu_tile(x,b,thread,32,TailStrategy::GuardWithIf);}
  else f.vectorize(x,8,TailStrategy::GuardWithIf);
}
static int check_group(int g,int n,const Target&t,float sample=2.75f,bool exposure=false,bool export_callbacks=true){
  Buffer<float> input(n,fields);std::mt19937 rng(111u+g);std::uniform_real_distribution<float> random(-1.f,1.f);
  for(int i=0;i<n;++i){
    for(int k=0;k<fields;++k)input(i,k)=random(rng);
    input(i,2)=divide(float(1+i%3),float(i%2?17:1));input(i,3)=divide(-1.f,float(i%3?13:1));
    input(i,4)=.7f+std::abs(random(rng));input(i,5)=i%3==0?0.f:(i%3==1?1.f:1.7f);
    input(i,6)=.27f;input(i,7)=.11f;input(i,8)=.063f;
    for(int k=0;k<9;++k)input(i,9+k)=.05f+.1f*std::abs(random(rng));
    input(i,18)=i%5==0?0.f:1.2f;input(i,19)=.03f;input(i,20)=1.3f;input(i,21)=.7f;
    input(i,62)=.15f+.6f*std::abs(random(rng));
    if(!export_callbacks){input(i,4)=64.f;input(i,5)=1.25f;}
    if(i<33){
      const float edges[]={-0.f,0.f,.0005f,std::nextafter(.0005f,0.f),std::nextafter(.0005f,1.f),1.f,1.25f,-.2f};
      input(i,30)=0.f;input(i,31)=0.f;input(i,62)=edges[i%8];
      input(i,0)=i%2?0.f:1.f;input(i,1)=-0.f;
      if(i%8==1)input(i,18)=100.f; // strict distance saturation, still positive center norm
    }
  }
  Var x;std::array<Expr,fields>v;for(int k=0;k<fields;++k)v[k]=input(x,k);
  std::vector<Export> calls;
  auto sampler=[&](int role)->gc::Sampler{return [&,role](const gc::UV&p){
    gc::RGBA r;
    for(int c=0;c<4;++c){
      Expr xy=round32(wide(round32(wide(p[0])*wide(Expr(.0078125f*float(c+1)))))+wide(round32(wide(p[1])*wide(Expr(.015625f*float(c+1))))));
      Expr non=round32(wide(round32(wide(p[0])*wide(p[1])))*wide(Expr(.00390625f*float(c+1))));
      r[c]=round32(wide(v[58+c])+wide(round32(wide(xy)+wide(non))));
    }
    if(role==1)r[0]=round32(wide(v[62])+wide(round32(wide(round32(wide(p[0])*wide(Expr(.03125f))))+wide(round32(wide(p[1])*wide(Expr(.015625f)))))));
    calls.push_back({p,r,role});return r;
  };};
  gc::Coordinates p,mp;gc::Weights w;
  for(int k=0;k<9;++k){p[k]={v[22+2*k],v[23+2*k]};mp[k]={v[40+2*k],v[41+2*k]};w[k]=v[9+k];}
  gc::BilateralUniforms u{w,v[18],v[19],v[20],v[21]};gc::Result result;
  if(g==0)result=gc::fix_kernel_with_mask_1d(p,mp,w,sampler(0),sampler(1));
  else if(g==1)result=gc::gauss_1d_blur(p,sampler(0),u);
  else if(g==2)result=gc::gauss_1d_with_mask(p,sampler(0),sampler(1),u);
  else if(g==3)result=gc::gauss_step_and_sigma({v[0],v[1]},sampler(0),sample,v[4],{v[2],v[3]},{x},t,exposure,v[5]);
  else if(g==4)result=gc::simple_gauss({v[0],v[1]},sampler(0),{v[2],v[3]},v[6],v[7],v[8]);
  else result=gc::one_d_gauss_blur(p,sampler(0));
  if(g==3) {
    calls.clear();
    for(int k=0;k<result.trace_calls;++k)calls.push_back({{result.trace(x,k)[0],result.trace(x,k)[1]},
      {result.trace(x,k)[2],result.trace(x,k)[3],result.trace(x,k)[4],result.trace(x,k)[5]},0});
  }
  auto close=[&](Expr e){
    std::vector<std::pair<std::string,Expr>> lets;Expr body=result.rgba[0];
    while(auto l=body.as<Internal::Let>()){lets.emplace_back(l->name,l->value);body=l->body;}
    for(auto i=lets.rbegin();i!=lets.rend();++i)e=Internal::Let::make(i->first,i->second,e);return e;
  };
  std::vector<Expr> outputs(result.rgba.begin(),result.rgba.end());outputs.push_back(cast<float>(result.valid));
  for(auto e:v)outputs.push_back(e);
  if(export_callbacks) for(auto &c:calls){for(auto e:c.uv)outputs.push_back(close(e));for(auto e:c.color)outputs.push_back(close(e));}
  std::cerr<<"stage=realize group="<<g<<" n="<<n<<" sample="<<sample<<" outputs="<<outputs.size()<<std::endl;
  Var column;Func out;out(x,column)=packed_outputs(column,outputs,result.rgba[0]);out.bound(column,0,int(outputs.size()));schedule(out,x,t);
  Buffer<float> got=out.realize({n,int(outputs.size())},t);got.copy_to_host();
  // Export all actual backend input, callback UV/RGBA and output floats as bits.
  std::string backend=t.has_feature(Target::CUDA)?"cuda":t.has_feature(Target::OpenCL)?"opencl":"cpu";
  std::string tag="gauss-"+backend+"-g"+std::to_string(g)+"-n"+std::to_string(n)+"-sbits"+std::to_string(bits(sample))+"-e"+std::to_string(exposure);
  std::ofstream binary(tag+".u32",std::ios::binary), independent(tag+".oracle.u32",std::ios::binary);
  if(!binary||!independent)throw std::runtime_error("cannot create numeric exports");
  int errors=0;
  auto near=[&](float a,float b,int i,int c){if(!std::isfinite(a)||!std::isfinite(b)||std::abs(a-b)>tolerance){if(errors<8)std::cerr<<"group="<<g<<" row="<<i<<" field="<<c<<" actual="<<a<<" expected="<<b<<"\n";++errors;}};
  for(int i=0;i<n;++i){
    Row row;for(int k=0;k<fields;++k)row[k]=input(i,k);
    std::vector<Call> expected_calls;F4 expected=oracle(g,row,sample,exposure,expected_calls);
    if(calls.size()!=expected_calls.size())throw std::runtime_error("independent callback count mismatch");
    for(size_t k=0;k<outputs.size();++k){uint32_t u32=bits(got(i,k));binary.write(reinterpret_cast<const char*>(&u32),4);}
    std::vector<float> numeric(expected.begin(),expected.end());numeric.push_back(1.f);
    numeric.insert(numeric.end(),row.begin(),row.end());
    if(export_callbacks) for(auto &call:expected_calls){numeric.insert(numeric.end(),call.uv.begin(),call.uv.end());numeric.insert(numeric.end(),call.color.begin(),call.color.end());}
    for(float value:numeric){uint32_t u32=bits(value);independent.write(reinterpret_cast<const char*>(&u32),4);}
    if(got(i,4)!=1.f){if(errors<8)std::cerr<<"invalid source domain group="<<g<<" row="<<i<<"\n";++errors;}
    for(int c=0;c<4;++c)near(got(i,c),expected[c],i,c);
    for(int k=0;k<fields;++k)if(bits(got(i,5+k))!=bits(row[k]))++errors;
    int start=5+fields;
    if(export_callbacks) for(size_t k=0;k<calls.size();++k){
      for(int a=0;a<2;++a)near(got(i,start+6*k+a),expected_calls[k].uv[a],i,start+6*k+a);
      for(int c=0;c<4;++c)near(got(i,start+6*k+2+c),expected_calls[k].color[c],i,start+6*k+2+c);
    }
    // Bitexact copy checks compare actual backend samples, never CPU callback math.
    if(g==4&&bits(got(i,3))!=bits(got(i,start+5)))++errors;
    if(g==0&&bits(got(i,3))!=bits(1.f))++errors;
    if(g==2&&expected_calls[1].color[0]<.0005f)for(int c=0;c<4;++c)
      if(bits(got(i,c))!=bits(got(i,start+2+c)))++errors;
  }
  std::ofstream meta(tag+".json");meta<<"{\"rows\":"<<n<<",\"columns\":"<<outputs.size()<<",\"layout\":\"row-major uint32 float bits: rgba[4], valid, supplied[63], callback(uv[2],rgba[4])[]\",\"errors\":"<<errors<<"}\n";
  return errors;
}
static int negative_checks(const Target&t){
  Var x;int errors=0;gc::UV uv={0.f,0.f};gc::Coordinates p;for(auto &q:p)q=uv;
  gc::Weights w;w.fill(.1f);gc::BilateralUniforms u{w,1.f,0.f,1.f,1.f};
  gc::Sampler good=[](const gc::UV&){return gc::RGBA{.2f,.4f,.6f,.8f};};
  auto rejects=[&](auto f){try{f();++errors;}catch(const std::invalid_argument&){};};
  Expr vector=cast(Float(32,4),Internal::Ramp::make(0,1,4));
  for(Expr bad:{Expr(),Expr(1),cast<double>(1.f),cast<bool>(true),vector}){
    auto q=p;q[0][0]=bad;auto ww=w;ww[0]=bad;
    rejects([&]{gc::fix_kernel_with_mask_1d(q,p,w,good,good);});
    rejects([&]{auto uu=u;uu.weight=ww;gc::gauss_1d_blur(p,good,uu);});
    rejects([&]{auto uu=u;uu.color_dist_factor=bad;gc::gauss_1d_with_mask(p,good,good,uu);});
    rejects([&]{gc::gauss_step_and_sigma(uv,good,1.f,bad,uv,{x},t);});
    rejects([&]{gc::simple_gauss(uv,good,uv,bad,.1f,.1f);});
    rejects([&]{gc::one_d_gauss_blur(q,good);});
    gc::Sampler wrong=[&](const gc::UV&){return gc::RGBA{bad,.4f,.6f,.8f};};
    rejects([&]{gc::one_d_gauss_blur(p,wrong);});
  }
  rejects([&]{gc::one_d_gauss_blur(p,gc::Sampler{});});
  Buffer<float> values(8);values(0)=0.f;values(1)=-0.f;values(2)=std::numeric_limits<float>::infinity();values(3)=std::numeric_limits<float>::quiet_NaN();values(4)=1.f;values(5)=-1.f;values(6)=std::numeric_limits<float>::max();values(7)=std::numeric_limits<float>::min();
  Expr a=values(x);std::vector<gc::Result> results;
  results.push_back(gc::gauss_step_and_sigma(uv,good,0.f,a,uv,{x},t)); // sigma zero/overflow/underflow domains
  gc::Sampler masked=[](const gc::UV&){return gc::RGBA{0.f,0.f,0.f,0.f};};
  auto bad_u=u;bad_u.color_dist_factor=a;bad_u.weight.fill(a);
  results.push_back(gc::gauss_1d_with_mask(p,good,masked,bad_u)); // inactive bad arithmetic must stay valid
  auto zero_u=u;zero_u.weight.fill(0.f);results.push_back(gc::gauss_1d_blur(p,good,zero_u));
  std::vector<Expr> flags;for(auto&r:results)flags.push_back(cast<int32_t>(r.valid));
  Func out;out(x)=Tuple(flags);schedule(out,x,t);auto got=out.realize({8},t);for(size_t k=0;k<flags.size();++k)got[k].copy_to_host();
  for(int i=0;i<8;++i){
    bool sigma_ok=i==4||i==5;if(bool(Buffer<int32_t>(got[0])(i))!=sigma_ok)++errors;
    if(!Buffer<int32_t>(got[1])(i))++errors;if(Buffer<int32_t>(got[2])(i))++errors;
  }
  try{gc::check_valid(false);++errors;}catch(const std::domain_error&){}
  // Three source terms stay finite; rereading an updated accumulator adds a fourth.
  Buffer<float> large(8);large.fill(0x1p126f);
  int callbacks=0;
  gc::Sampler constant=[&](const gc::UV&){++callbacks;Expr v=large(x);return gc::RGBA{v,v,v,v};};
  auto finite=gc::gauss_step_and_sigma(uv,constant,1.f,1.f,uv,{x},t);
  if(callbacks!=2 || finite.trace_calls!=3)++errors;
  std::vector<Expr> finite_fields(finite.rgba.begin(),finite.rgba.end());finite_fields.push_back(cast<float>(finite.valid));
  for(int j=0;j<3;++j)for(int k=0;k<8;++k)finite_fields.push_back(cast<float>(finite.trace(x,j)[k]));
  Func regression;regression(x)=Tuple(finite_fields);schedule(regression,x,t);
  std::string backend=t.has_feature(Target::CUDA)?"cuda":t.has_feature(Target::OpenCL)?"opencl":"cpu";
  regression.compile_to_lowered_stmt("validity-regression-"+backend+".stmt",regression.infer_arguments(),Text,t);
  auto actual=regression.realize({8},t);for(size_t k=0;k<finite_fields.size();++k)actual[k].copy_to_host();
  float numerator=mul(0x1p126f,1.f),normalizer=1.f;
  for(int j=0;j<2;++j){numerator=add(numerator,mul(0x1p126f,1.f));normalizer=add(normalizer,1.f);}
  float expected=divide(numerator,normalizer);
  if(!std::isfinite(numerator) || !std::isinf(add(numerator,0x1p126f)) || expected!=0x1p126f)++errors;
  for(int row=0;row<8;++row){
    for(size_t k=0;k<finite_fields.size();++k){
      float want=k<4?expected:k==4?1.f:(k-5)%8<2?0.f:(k-5)%8<6?0x1p126f:1.f;
      float value=Buffer<float>(actual[k])(row);
      if(!std::isfinite(value) || std::abs(value-want)>tolerance)++errors;
    }
    std::cout<<"finite_overflow_regression row="<<row<<" valid="<<Buffer<float>(actual[4])(row)
      <<" rgba="<<std::hexfloat<<Buffer<float>(actual[0])(row)<<","<<Buffer<float>(actual[1])(row)<<","<<Buffer<float>(actual[2])(row)<<","<<Buffer<float>(actual[3])(row)
      <<" source_numerator="<<numerator<<" source_norm="<<normalizer<<" source_expected="<<expected<<std::defaultfloat<<" trace_fields_checked=24\n";
  }
  // Callback construction builds a loop body once; source calls are runtime trace cells.
  for(float radius:{-.25f,0.f,.25f,1.f,1.01f,100.f,101.f}){
    int count=0;gc::Sampler counter=[&](const gc::UV&){++count;return gc::RGBA{0.f,0.f,0.f,0.f};};
    auto loop=gc::gauss_step_and_sigma(uv,counter,radius,1.f,uv,{x},t);
    int expected=1;for(int i=1;i<=100;++i){float boundary=std::clamp(add(sub(radius,float(i)),1.f),0.f,1.f);if(boundary<=0.f)break;expected+=2;}
    if(loop.trace_calls!=expected || count!=(expected==1?1:2))++errors;
    Var tap;Func topology;
    std::vector<Expr> cells;for(int k=0;k<8;++k)cells.push_back(cast<float>(loop.trace(x,tap)[k]));
    topology(x,tap)=Tuple(cells);topology.bound(tap,0,expected);schedule(topology,x,t);
    auto actual=topology.realize({8,expected},t);for(int k=0;k<8;++k)actual[k].copy_to_host();
    for(int j=0;j<expected;++j)for(int row=0;row<8;++row){
      for(int k=0;k<6;++k)if(Buffer<float>(actual[k])(row,j)!=0.f)++errors;
      float boundary=j==0?1.f:std::clamp(add(sub(radius,float((j+1)/2)),1.f),0.f,1.f);
      if(Buffer<float>(actual[6])(row,j)!=boundary || Buffer<float>(actual[7])(row,j)!=1.f)++errors;
    }
  }
  return errors;
}
int main(int argc,char**argv){
  if((argc!=3&&argc!=5)||std::string(argv[1])!="--backend"||(std::string(argv[2])!="cpu"&&std::string(argv[2])!="cuda"&&std::string(argv[2])!="opencl")){
    std::cerr<<"usage: gauss_contract --backend cpu|cuda|opencl\n";return 2;}
  int selected=-1;
  if(argc==5){if(std::string(argv[3])!="--case"||std::string(argv[4]).empty()||std::string(argv[4]).find_first_not_of("0123456789")!=std::string::npos)return 2;
    try{selected=std::stoi(argv[4]);}catch(...){return 2;}if(selected<0||selected>26)return 2;}
  std::string backend=argv[2];Target target=get_host_target();target.set_feature(Target::StrictFloat);
  if(backend=="cuda"){target.set_feature(Target::CUDA);target.set_feature(Target::CUDACapability86);}
  if(backend=="opencl"){target.set_feature(Target::OpenCL);target.set_feature(Target::CLDoubles);}
  int errors=0;
  int case_index=0;
  auto attempt=[&](int g,auto run){int id=case_index++;if(selected>=0&&id!=selected)return;
    auto start=std::chrono::steady_clock::now();std::cerr<<"case="<<id<<" group="<<g<<" stage=begin"<<std::endl;
    try{errors+=run();}catch(const Halide::Error&e){std::cerr<<"group="<<g<<" Halide: "<<e.what()<<"\n";++errors;}catch(const std::exception&e){std::cerr<<"group="<<g<<" "<<e.what()<<"\n";++errors;}
    std::cerr<<"case="<<id<<" stage=end elapsed_seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<" errors="<<errors<<std::endl;};
  for(int g=0;g<6;++g)for(int n:{8,4129})attempt(g,[&]{return check_group(g,n,target,2.75f,g==3);});
  for(float sample:{-.25f,0.f,.25f,std::nextafter(1.f,0.f),1.f,1.01f})for(bool exposure:{false,true})
    attempt(3,[&]{return check_group(3,8,target,sample,exposure);});
  // Full 100-tap arithmetic; avoid thousands of separate GPU output-pointer arguments.
  for(float sample:{99.5f,101.f}) attempt(3,[&]{return check_group(3,8,target,sample,true,false);});
  attempt(6,[&]{return negative_checks(target);});
  if(selected>=0)std::cout<<"DIAGNOSTIC_ONLY case="<<selected<<" ";
  std::cout<<"gauss backend="<<backend<<" errors="<<errors<<" tolerance="<<tolerance<<" random_rows_per_group=4096 boundary_rows=33 runtime_exports=all_inputs_callbacks_outputs\n";
  return errors?1:0;
}
