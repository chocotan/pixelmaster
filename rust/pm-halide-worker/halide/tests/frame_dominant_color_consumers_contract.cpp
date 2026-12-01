#include "../generator/graph/frame_dominant_color_consumers.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include <filesystem>
#include <fstream>
using namespace Halide;
namespace dc=pixelmaster::graph::frame_dominant_color_consumers;
struct F { bool valid=true; float use(float x){valid=valid&&std::isfinite(x);return x;} float add(float a,float b){volatile float r=a+b;return use(r);} float sub(float a,float b){volatile float r=a-b;return use(r);} float mul(float a,float b){volatile float r=a*b;return use(r);} float div(float a,float b){bool nz=b!=0;valid=valid&&nz;volatile float r=a/(nz?b:1.f);return use(r);} float mx(float a,float b){return use(std::max(a,b));} float mn(float a,float b){return use(std::min(a,b));} float abs(float a){return use(std::abs(a));} float clamp(float a,float lo,float hi){use(lo);use(hi);return use(std::min(std::max(a,lo),hi));} };
static std::array<float,4> sample(int variant,F&f,float u,float v){if(variant==0)return {f.use(u),f.use(v),f.add(u,v),f.sub(u,v)};if(variant==1)return {f.add(.2f,u),f.add(.3f,v),f.add(.1f,f.mul(u,v)),.9f};if(variant==2)return {f.mul(u,u),f.mul(v,v),f.sub(u,v),.5f};return {f.sub(.7f,f.mul(.3f,u)),f.add(.2f,f.mul(.4f,v)),f.mul(.5f,f.add(u,v)),.8f};}
static std::array<float,3> oracle(int variant){F f;float inv=f.div(1.f,24.f),ar=0,ag=0,ab=0,total=0;for(int j=0;j<24;j++)for(int i=0;i<24;i++){float u=f.mul(f.add(float(i),.5f),inv),v=f.mul(f.add(float(j),.5f),inv);auto c=sample(variant,f,u,v);float mx=f.mx(c[0],f.mx(c[1],c[2])),mn=f.mn(c[0],f.mn(c[1],c[2]));float sat=f.div(f.sub(mx,mn),f.mx(mx,1e-3f));float lum=f.sub(1.f,f.mul(2.f,f.abs(f.sub(mx,.5f))));lum=f.clamp(lum,0,1);float w=f.mul(f.add(f.mul(sat,1.5f),.05f),f.add(f.mul(lum,.5f),.5f));ar=f.add(ar,f.mul(c[0],w));ag=f.add(ag,f.mul(c[1],w));ab=f.add(ab,f.mul(c[2],w));total=f.add(total,w);}float d=f.mx(total,1e-4f);return {f.div(ar,d),f.div(ag,d),f.div(ab,d)};}
static uint32_t bits(float x){uint32_t u;std::memcpy(&u,&x,4);return u;}
static void need(bool b,const std::string&s){if(!b)throw std::runtime_error(s);}
static void run_one(int variant,const Target&t,const std::string&bk,const std::string&dir){auto src=[variant](Expr u,Expr v)->dc::RGBA{if(variant==0)return {u,v,u+v,u-v};if(variant==1)return {Expr(.2f)+u,Expr(.3f)+v,Expr(.1f)+u*v,Expr(.9f)};if(variant==2)return {u*u,v*v,u-v,Expr(.5f)};return {Expr(.7f)-Expr(.3f)*u,Expr(.2f)+Expr(.4f)*v,Expr(.5f)*(u+v),Expr(.8f)};};dc::FuncResult fr=dc::dominant_color_func(src);Func out=fr.func;Var c("c");out.bound(c,0,5);if(t.has_gpu_feature()){Var co,ci;out.gpu_tile(c,co,ci,5,TailStrategy::GuardWithIf);}else out.vectorize(c,5);Buffer<float>a(5);out.realize(a,t);a.copy_to_host();auto e=oracle(variant);need(bits(a(4))==bits(1.f),"valid must be one");for(int k=0;k<3;k++){double err=std::fabs(double(a(k))-double(e[k]));std::cout<<"variant"<<variant<<" "<<bk<<" c"<<k<<" actual="<<a(k)<<" expected="<<e[k]<<" err="<<err<<"\n";need(err<=5e-5,"dominant mismatch");}
  if(!dir.empty()){std::filesystem::create_directories(dir);std::ofstream f(dir+"/frame_dominant_color_"+bk+"_v"+std::to_string(variant)+".f32",std::ios::binary);for(int k=0;k<5;k++){uint32_t u=bits(a(k));f.write(reinterpret_cast<const char*>(&u),4);}need(!f.fail(),"export close");}}
int main(int argc,char**argv){if(argc!=2&&argc!=3)return 2;std::string bk=argv[1],dir=argc==3?argv[2]:"";if(bk!="cpu"&&bk!="cuda"&&bk!="opencl")return 2;Target t=get_host_target().with_feature(Target::StrictFloat);if(bk=="cuda")t=t.with_feature(Target::CUDA).with_feature(Target::CUDACapability86);if(bk=="opencl")t=t.with_feature(Target::OpenCL).with_feature(Target::CLDoubles);try{for(int v=0;v<4;v++)run_one(v,t,bk,dir);}catch(const Halide::Error&e){std::cerr<<"Halide "<<e.what()<<"\n";return 1;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}return 0;}
