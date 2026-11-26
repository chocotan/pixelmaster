#include "../generator/graph/glow_overlay_consumer.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>
using namespace Halide;
namespace go=pixelmaster::graph::glow_overlay_consumer;
constexpr int N=4129,B=33; constexpr float TOL=5e-5f;
static uint32_t bits(float f){uint32_t u;std::memcpy(&u,&f,4);return u;}
static void need(bool b,const std::string&s){if(!b)throw std::runtime_error(s);}
struct F32{
 bool valid=true;
 float use(float x){valid=valid&&std::isfinite(x);return x;}
 float add(float a,float b){volatile float r=a+b;return use(r);}
 float sub(float a,float b){volatile float r=a-b;return use(r);}
 float mul(float a,float b){volatile float r=a*b;return use(r);}
 float clamp01(float a){float u=use(a);if(u<0.f)return 0.f;if(u>1.f)return 1.f;return u;}
};
enum:int{U=0,V=1,CR=2,CG=3,CB=4,W=5};
using Row=std::array<float,W>;
static std::array<float,4> sample_src(F32&f,float u,float v){return {f.use(u),f.use(v),f.add(u,v),f.sub(u,v)};}
static std::array<float,3> sample_glow(F32&f,float u,float v){return {f.mul(u,0.6f),f.mul(v,0.8f),f.sub(1.f,f.mul(u,0.5f))};}
struct Out{std::array<float,4> rgba;bool valid;};
static Out oracle(const Row&r){
 F32 f;float u=f.use(r[U]),v=f.use(r[V]);
 float cr=f.use(r[CR]),cg=f.use(r[CG]),cb=f.use(r[CB]);
 float gc[3]={cr,cg,cb};
 auto src=sample_src(f,u,v);auto glow=sample_glow(f,u,v);
 Out o;
 for(int k=0;k<3;++k){
  float g=f.mul(glow[k],gc[k]);
  float sum=f.add(src[k],g);
  float prod=f.mul(src[k],g);
  float blend=f.sub(sum,prod);
  o.rgba[k]=f.clamp01(blend);
 }
 o.rgba[3]=src[3];o.valid=f.valid;return o;
}
static std::vector<Row> rows(){
 std::mt19937 g(1240);std::uniform_real_distribution<float> u(-.5f,1.5f),c(0.f,2.f);
 std::vector<Row>a(N);
 for(int n=0;n<N;n++){
  Row&r=a[n];r={.25f,.5f,.8f,.6f,.4f};
  if(n>=B){r[U]=u(g);r[V]=u(g);r[CR]=c(g);r[CG]=c(g);r[CB]=c(g);}
  else{
   switch(n){
    case 0:r={0,0,0,0,0};break;
    case 1:r={1,1,1,1,1};break;
    case 2:r={.5f,.5f,-0.f,0.f,1.f};break;
    case 3:r={-.25f,-.5f,2.f,2.f,2.f};break;
    case 4:r={1.25f,1.5f,.5f,.25f,.75f};break;
    case 5:r[CR]=std::numeric_limits<float>::infinity();break;
    case 6:r[U]=std::numeric_limits<float>::quiet_NaN();break;
    case 7:r[U]=1e38f;r[CR]=1e38f;break;
    default:r[U]=std::nextafter(0.f,1.f);r[V]=std::nextafter(1.f,0.f);break;
   }
  }
 }
 return a;
}
static void run(const Target&t,const std::string&bk,const std::string&dir){
 auto R=rows();Buffer<float>d(W,N);
 for(int n=0;n<N;n++)for(int k=0;k<W;k++)d(k,n)=R[n][k];
 ImageParam in(Float(32),2);in.set(d);Var x("x"),c("c");
 auto rd=[&](int k){return in(k,x);};
 Expr poison_nan=std::numeric_limits<float>::quiet_NaN();
 auto tex_src=[&](Expr u,Expr v)->go::RGBA{return {u,v,u+v,u-v};};
 auto tex_glow=[&](Expr u,Expr v)->go::RGBA{return {u*0.6f,v*0.8f,1.f-u*0.5f,poison_nan};};
 go::Result res=go::glow_overlay(tex_src,tex_glow,{rd(U),rd(V)},{rd(CR),rd(CG),rd(CB)});
 std::vector<Expr>vals(res.rgba.begin(),res.rgba.end());vals.push_back(cast<float>(res.valid));
 Func out("glow_overlay_runtime");out(x,c)=mux(c,vals);out.bound(c,0,5);
 if(t.has_gpu_feature()){Var xo,xi;out.gpu_tile(x,xo,xi,64,TailStrategy::GuardWithIf);}
 else out.vectorize(x,8,TailStrategy::GuardWithIf);
 Buffer<float>a(N,5);out.realize(a,t);a.copy_to_host();
 int bad=0;double maxerr=0;
 for(int n=0;n<N;n++){
  Out e=oracle(R[n]);
  if(bits(a(n,4))!=(e.valid?bits(1.f):bits(0.f))){bad++;continue;}
  if(!e.valid)continue;
  if(bits(a(n,3))!=bits(e.rgba[3])){bad++;continue;}
  for(int k=0;k<3;k++){
   double err=std::fabs(double(a(n,k))-double(e.rgba[k]));
   maxerr=std::max(maxerr,err);if(err>TOL)bad++;
  }
 }
 if(!dir.empty()){
  std::filesystem::create_directories(dir);
  std::ofstream j(dir+"/glow_overlay_"+bk+".json");
  j<<"{\"backend\":\""<<bk<<"\",\"failures\":"<<bad<<",\"max_abs_error\":"<<maxerr<<"}\n";
  need(!j.fail(),"export close");
 }
 std::cout<<"glow_overlay "<<bk<<" failures="<<bad<<" max_abs="<<maxerr<<"\n";
 need(bad==0,"glow_overlay runtime mismatch");
}
int main(int argc,char**argv){
 if(argc!=2&&argc!=3)return 2;
 std::string bk=argv[1],dir=argc==3?argv[2]:"";
 if(bk!="cpu"&&bk!="cuda"&&bk!="opencl")return 2;
 Target t=get_host_target().with_feature(Target::StrictFloat);
 if(bk=="cuda")t=t.with_feature(Target::CUDA).with_feature(Target::CUDACapability86);
 if(bk=="opencl")t=t.with_feature(Target::OpenCL).with_feature(Target::CLDoubles);
 try{run(t,bk,dir);}
 catch(const Halide::Error&e){std::cerr<<"Halide "<<e.what()<<"\n";return 1;}
 catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}
 return 0;
}
