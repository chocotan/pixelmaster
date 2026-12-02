#include "../generator/graph/color_dispersion_consumers.h"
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
#include <filesystem>
#include <fstream>
using namespace Halide;
namespace cd=pixelmaster::graph::color_dispersion_consumers;
constexpr int N=4129,B=33; constexpr float TOL=5e-5f;
static uint32_t bits(float f){uint32_t u;std::memcpy(&u,&f,4);return u;}
static void need(bool b,const std::string&s){if(!b)throw std::runtime_error(s);}
static void near(float a,float b,const std::string&s){need(std::isfinite(a)&&std::isfinite(b)&&std::fabs(a-b)<=TOL,s+" actual="+std::to_string(a)+" expected="+std::to_string(b));}
struct F32 { bool valid=true; float use(float x){valid=valid&&std::isfinite(x);return x;} float add(float a,float b){volatile float r=a+b;return use(r);} float sub(float a,float b){volatile float r=a-b;return use(r);} float mul(float a,float b){volatile float r=a*b;return use(r);} float div(float a,float b){bool nz=b!=0.f;valid=valid&&nz;volatile float r=a/(nz?b:1.f);return use(r);} };
enum:int{U=0,V=1,OX=2,OY=3,RX=4,RY=5,GX=6,GY=7,BX=8,BY=9,W=10};
using Row=std::array<float,W>;
static std::array<float,4> sample(F32&f,float u,float v){return {f.use(u),f.use(v),f.add(u,v),f.sub(u,v)};}
struct Out{std::array<float,4> rgba;bool valid;};
static Out oracle_disp(const Row&r){F32 f;auto p=sample(f,f.add(r[U],r[OX]),f.add(r[V],r[OY]));auto c=sample(f,r[U],r[V]);auto m=sample(f,f.sub(r[U],r[OX]),f.sub(r[V],r[OY]));return {{p[0],c[1],m[2],c[3]},f.valid};}
static Out oracle_rgb(const Row&r){F32 f;auto cr=sample(f,f.add(r[U],r[RX]),f.add(r[V],r[RY]));auto cg=sample(f,f.add(r[U],r[GX]),f.add(r[V],r[GY]));auto cb=sample(f,f.add(r[U],r[BX]),f.add(r[V],r[BY]));auto ca=sample(f,r[U],r[V]);return {{cr[0],cg[1],cb[2],ca[3]},f.valid};}
static std::vector<Row> rows(){std::mt19937 g(121);std::uniform_real_distribution<float> u(-.95f,.95f);std::vector<Row>a(N);for(int n=0;n<N;n++){Row&r=a[n];r={.25f,.5f,.1f,-.2f,.3f,-.4f,.05f,.15f,-.25f,.35f};if(n>=B){for(int k=0;k<W;k++)r[k]=u(g);}else{switch(n){case 0:r={0,0,0,0,0,0,0,0,0,0};break;case 1:r[OX]=r[OY]=1e-6f;break;case 2:r[OX]=r[OY]=-1e-6f;break;case 3:r[RX]=-0.f;r[RY]=0.f;break;case 4:r[GX]=.5f;r[GY]=-.5f;break;case 5:r[BX]=-.5f;r[BY]=.5f;break;case 6:r[U]=-1.f;r[V]=2.f;break;case 7:r[OX]=1.f;r[OY]=-1.f;break;default:r[U]=std::nextafter(1.f,0.f);r[V]=std::nextafter(0.f,1.f);break;}}}return a;}
static void run(int which,const Target&t,const std::string&backend,const std::string&dir){auto input=rows();Buffer<float> data(W,N);for(int n=0;n<N;n++)for(int k=0;k<W;k++)data(k,n)=input[n][k];ImageParam in(Float(32),2);in.set(data);Var x("x"),c("c");auto rd=[&](int k){return in(k,x);};auto tex=[&](Expr u,Expr v)->cd::RGBA{return {u,v,u+v,u-v};};cd::Result res;if(which==0)res=cd::dispersion(tex,{rd(U),rd(V)},rd(OX),rd(OY));else res=cd::dispersion_rgb(tex,{rd(U),rd(V)},{rd(RX),rd(RY)},{rd(GX),rd(GY)},{rd(BX),rd(BY)});std::vector<Expr> vals(res.rgba.begin(),res.rgba.end());vals.push_back(cast<float>(res.valid));Func out("color_dispersion_runtime");out(x,c)=mux(c,vals);out.bound(c,0,6);if(t.has_gpu_feature()){Var xo,xi;out.gpu_tile(x,xo,xi,64,TailStrategy::GuardWithIf);}else out.vectorize(x,8,TailStrategy::GuardWithIf);Buffer<float> a(N,6);out.realize(a,t);a.copy_to_host();int failures=0;double maxerr=0;for(int n=0;n<N;n++){Out e=which==0?oracle_disp(input[n]):oracle_rgb(input[n]);need(e.valid,"oracle unexpectedly invalid");if(bits(a(n,4))!=bits(1.f)){++failures;continue;}for(int k=0;k<4;k++){double err=std::fabs(double(a(n,k))-double(e.rgba[k]));maxerr=std::max(maxerr,err);if(err>TOL)++failures;}}if(!dir.empty()){std::filesystem::create_directories(dir);std::ofstream j(dir+"/"+(which?"dispersion_rgb":"dispersion")+"_"+backend+".json");j<<"{\"backend\":\""<<backend<<"\",\"failures\":"<<failures<<",\"max_abs_error\":"<<maxerr<<"}\n";need(!j.fail(),"export close");}
std::cout<<(which?"dispersion_rgb":"dispersion")<<" "<<backend<<" failures="<<failures<<" max_abs="<<maxerr<<"\n";need(failures==0,"runtime comparison failed");}
int main(int argc,char**argv){if(argc!=2&&argc!=3)return 2;std::string bk=argv[1],dir=argc==3?argv[2]:"";if(bk!="cpu"&&bk!="cuda"&&bk!="opencl")return 2;Target t=get_host_target().with_feature(Target::StrictFloat);if(bk=="cuda")t=t.with_feature(Target::CUDA).with_feature(Target::CUDACapability86);if(bk=="opencl")t=t.with_feature(Target::OpenCL).with_feature(Target::CLDoubles);try{run(0,t,bk,dir);run(1,t,bk,dir);}catch(const Halide::Error&e){std::cerr<<"Halide "<<e.what()<<"\n";return 1;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}return 0;}
