#include "../generator/graph/glow_consumers.h"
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
namespace gc=pixelmaster::graph::glow_consumers;
constexpr int N=4129,B=33; constexpr float TOL=5e-5f;
static uint32_t bits(float f){uint32_t u;std::memcpy(&u,&f,4);return u;}
static void need(bool b,const std::string&s){if(!b)throw std::runtime_error(s);}
struct F32{
 bool valid=true;
 float use(float x){valid=valid&&std::isfinite(x);return x;}
 float add(float a,float b){volatile float r=a+b;return use(r);}
 float sub(float a,float b){volatile float r=a-b;return use(r);}
 float mul(float a,float b){volatile float r=a*b;return use(r);}
 float min1(float a){float u=use(a);return u<1.f?u:1.f;}
};
enum:int{U=0,V=1,BR=2,RX=3,RY=4,GX=5,GY=6,BX=7,BY=8,W=9};
using Row=std::array<float,W>;
static std::array<float,4> sample_small(F32&f,float u,float v){return {f.use(u),f.use(v),f.add(u,v),f.sub(u,v)};}
static std::array<float,4> sample_big(F32&f,float u,float v){return {f.mul(u,0.5f),f.mul(v,0.75f),f.sub(u,v),f.add(u,0.25f)};}
struct Out{std::array<float,4> rgba;bool valid;std::array<bool,4> exact{};};
static Out oracle_exposure(const Row&r){
 F32 f;float u=f.use(r[U]),v=f.use(r[V]),br=f.use(r[BR]);
 auto s=sample_small(f,u,v);
 Out o;for(int k=0;k<3;++k)o.rgba[k]=f.min1(f.mul(s[k],br));
 o.rgba[3]=1.f;o.valid=f.valid;o.exact={false,false,false,true};return o;
}
static Out oracle_layer_merge(const Row&r){
 F32 f;float u=f.use(r[U]),v=f.use(r[V]);
 auto sm=sample_small(f,u,v);auto bg=sample_big(f,u,v);
 Out o;for(int k=0;k<3;++k)o.rgba[k]=f.sub(1.f,f.mul(f.sub(1.f,bg[k]),f.sub(1.f,sm[k])));
 o.rgba[3]=bg[3];o.valid=f.valid;o.exact={false,false,false,true};return o;
}
static Out oracle_offset_blur(const Row&r){
 F32 f;float u=f.use(r[U]),v=f.use(r[V]);
 float ur=f.add(u,f.use(r[RX])),vr=f.add(v,f.use(r[RY]));
 float ug=f.add(u,f.use(r[GX])),vg=f.add(v,f.use(r[GY]));
 float ub=f.add(u,f.use(r[BX])),vb=f.add(v,f.use(r[BY]));
 auto cr=sample_small(f,ur,vr),cg=sample_small(f,ug,vg),cb=sample_small(f,ub,vb);
 Out o;o.rgba={cr[0],cg[1],cb[2],1.f};o.valid=f.valid;o.exact={false,false,false,true};return o;
}
static std::vector<Row> rows(){
 std::mt19937 g(124);std::uniform_real_distribution<float> u(-.95f,.95f),b(0.f,2.5f);
 std::vector<Row>a(N);
 for(int n=0;n<N;n++){
  Row&r=a[n];r={.25f,.5f,1.2f,.1f,-.2f,.05f,.15f,-.25f,.35f};
  if(n>=B){for(int k=0;k<W;k++)r[k]=(k==BR)?b(g):u(g);}
  else{
   switch(n){
    case 0:r={0,0,0,0,0,0,0,0,0};break;
    case 1:r[BR]=1.f;break;
    case 2:r[BR]=2.f;break;
    case 3:r[BR]=-0.f;break;
    case 4:r[U]=1.f;r[V]=1.f;r[BR]=0.5f;break;
    case 5:r[RX]=1e-6f;r[RY]=-1e-6f;break;
    case 6:r[GX]=.5f;r[GY]=-.5f;break;
    case 7:r[BX]=-.5f;r[BY]=.5f;break;
    case 8:r[BR]=std::numeric_limits<float>::infinity();break;
    case 9:r[U]=std::numeric_limits<float>::quiet_NaN();break;
    case 10:r[RX]=1e38f;r[U]=1e38f;break;
    default:r[U]=std::nextafter(1.f,0.f);r[V]=std::nextafter(0.f,1.f);break;
   }
  }
 }
 return a;
}
static void run(int which,const Target&t,const std::string&backend,const std::string&dir){
 auto input=rows();Buffer<float>data(W,N);
 for(int n=0;n<N;n++)for(int k=0;k<W;k++)data(k,n)=input[n][k];
 ImageParam in(Float(32),2);in.set(data);Var x("x"),c("c");
 auto rd=[&](int k){return in(k,x);};
 Expr poison_nan=std::numeric_limits<float>::quiet_NaN();
 auto tex_small_unused_a=[&](Expr u,Expr v)->gc::RGBA{return {u,v,u+v,poison_nan};};
 auto tex_small=[&](Expr u,Expr v)->gc::RGBA{return {u,v,u+v,u-v};};
 auto tex_big=[&](Expr u,Expr v)->gc::RGBA{return {u*0.5f,v*0.75f,u-v,u+0.25f};};
 gc::Result res;
 if(which==0)res=gc::exposure(tex_small_unused_a,{rd(U),rd(V)},rd(BR));
 else if(which==1)res=gc::layer_merge(tex_small_unused_a,tex_big,{rd(U),rd(V)});
 else res=gc::offset_blur(tex_small,{rd(U),rd(V)},{rd(RX),rd(RY)},{rd(GX),rd(GY)},{rd(BX),rd(BY)});
 std::vector<Expr>vals(res.rgba.begin(),res.rgba.end());vals.push_back(cast<float>(res.valid));
 Func out("glow_consumers_runtime");out(x,c)=mux(c,vals);out.bound(c,0,5);
 if(t.has_gpu_feature()){Var xo,xi;out.gpu_tile(x,xo,xi,64,TailStrategy::GuardWithIf);}
 else out.vectorize(x,8,TailStrategy::GuardWithIf);
 Buffer<float>a(N,5);out.realize(a,t);a.copy_to_host();
 int failures=0;double maxerr=0;
 const char*names[3]={"exposure","layer_merge","offset_blur"};
 for(int n=0;n<N;n++){
  Out e=(which==0)?oracle_exposure(input[n]):(which==1)?oracle_layer_merge(input[n]):oracle_offset_blur(input[n]);
  uint32_t exp_valid=e.valid?bits(1.f):bits(0.f);
  if(bits(a(n,4))!=exp_valid){++failures;continue;}
  if(!e.valid)continue;
  for(int k=0;k<4;k++){
   if(e.exact[k]){if(bits(a(n,k))!=bits(e.rgba[k]))++failures;continue;}
   double err=std::fabs(double(a(n,k))-double(e.rgba[k]));
   maxerr=std::max(maxerr,err);if(err>TOL)++failures;
  }
 }
 if(!dir.empty()){
  std::filesystem::create_directories(dir);
  std::ofstream j(dir+"/"+std::string(names[which])+"_"+backend+".json");
  j<<"{\"backend\":\""<<backend<<"\",\"mode\":\""<<names[which]<<"\",\"failures\":"<<failures<<",\"max_abs_error\":"<<maxerr<<"}\n";
  need(!j.fail(),"export close");
 }
 std::cout<<names[which]<<" "<<backend<<" failures="<<failures<<" max_abs="<<maxerr<<"\n";
 need(failures==0,"runtime comparison failed");
}
int main(int argc,char**argv){
 if(argc!=2&&argc!=3)return 2;
 std::string bk=argv[1],dir=argc==3?argv[2]:"";
 if(bk!="cpu"&&bk!="cuda"&&bk!="opencl")return 2;
 Target t=get_host_target().with_feature(Target::StrictFloat);
 if(bk=="cuda")t=t.with_feature(Target::CUDA).with_feature(Target::CUDACapability86);
 if(bk=="opencl")t=t.with_feature(Target::OpenCL).with_feature(Target::CLDoubles);
 try{for(int w=0;w<3;++w)run(w,t,bk,dir);}
 catch(const Halide::Error&e){std::cerr<<"Halide "<<e.what()<<"\n";return 1;}
 catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}
 return 0;
}
