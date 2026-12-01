#include "../generator/graph/fade_consumer.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include <filesystem>
#include <fstream>
using namespace Halide;
namespace fn=pixelmaster::graph::fade_noise_consumers;
constexpr int N=4129,B=33; constexpr float TOL=5e-5f;
struct F{bool valid=true;float use(float x){valid=valid&&std::isfinite(x);return x;}float add(float a,float b){volatile float r=a+b;return use(r);}float sub(float a,float b){volatile float r=a-b;return use(r);}float mul(float a,float b){volatile float r=a*b;return use(r);}};
struct Row{float u,v,fade;};
static std::array<float,4> sample(F&f,float u,float v){return {f.use(u),f.use(v),f.add(u,v),f.sub(u,v)};}
struct Out{std::array<float,4> rgba;bool valid;};
static Out oracle(const Row&r){F f;auto c=sample(f,r.u,r.v);float a=f.use(r.fade);f.valid=f.valid&&a>=0.f&&a<=1.f;Out o;for(int k=0;k<3;k++){float x=c[k];float curve=f.add(f.mul(f.mul(f.add(f.mul(-.87f,x),1.515f),x),x),.24f);o.rgba[k]=f.add(f.mul(x,f.sub(1.f,a)),f.mul(curve,a));}o.rgba[3]=c[3];o.valid=f.valid;return o;}
static std::vector<Row> rows(){std::mt19937 g(123);std::uniform_real_distribution<float>u(-1,2),a(0,1);std::vector<Row>v(N);for(int n=0;n<N;n++){Row&r=v[n];r={.25f,.5f,.5f};if(n>=B){r.u=u(g);r.v=u(g);r.fade=a(g);}else{switch(n){case 0:r={0,0,0};break;case 1:r.fade=1;break;case 2:r.fade=-0.f;break;case 3:r.fade=std::nextafter(1.f,2.f);break;case 4:r.fade=-1e-45f;break;case 5:r.u=-1;r.v=2;break;default:r.u=std::nextafter(0.f,1.f);r.v=std::nextafter(1.f,0.f);break;}}}return v;}
static uint32_t bits(float x){uint32_t u;std::memcpy(&u,&x,4);return u;}
static void need(bool b,const std::string&s){if(!b)throw std::runtime_error(s);}
static void run(const Target&t,const std::string&bk,const std::string&dir){auto R=rows();Buffer<float>d(3,N);for(int n=0;n<N;n++){d(0,n)=R[n].u;d(1,n)=R[n].v;d(2,n)=R[n].fade;}ImageParam in(Float(32),2);in.set(d);Var x("x"),c("c");auto rd=[&](int k){return in(k,x);};auto tex=[&](Expr u,Expr v)->fn::RGBA{return {u,v,u+v,u-v};};fn::Result res=fn::fade(tex,{rd(0),rd(1)},rd(2));std::vector<Expr>vals(res.rgba.begin(),res.rgba.end());vals.push_back(cast<float>(res.valid));Func out("fade_runtime");out(x,c)=mux(c,vals);out.bound(c,0,5);if(t.has_gpu_feature()){Var xo,xi;out.gpu_tile(x,xo,xi,64,TailStrategy::GuardWithIf);}else out.vectorize(x,8,TailStrategy::GuardWithIf);Buffer<float>a(N,5);out.realize(a,t);a.copy_to_host();int bad=0;double maxerr=0;for(int n=0;n<N;n++){Out e=oracle(R[n]);if(bits(a(n,4))!=(e.valid?bits(1.f):bits(0.f))){bad++;continue;}if(!e.valid)continue;for(int k=0;k<4;k++){double err=std::fabs(double(a(n,k))-double(e.rgba[k]));maxerr=std::max(maxerr,err);if(err>TOL)bad++;}}if(!dir.empty()){std::filesystem::create_directories(dir);std::ofstream j(dir+"/fade_"+bk+".json");j<<"{\"backend\":\""<<bk<<"\",\"failures\":"<<bad<<",\"max_abs_error\":"<<maxerr<<"}\n";need(!j.fail(),"export close");}
std::cout<<"fade "<<bk<<" failures="<<bad<<" max_abs="<<maxerr<<"\n";need(bad==0,"fade runtime mismatch");}
int main(int argc,char**argv){if(argc!=2&&argc!=3)return 2;std::string bk=argv[1],dir=argc==3?argv[2]:"";if(bk!="cpu"&&bk!="cuda"&&bk!="opencl")return 2;Target t=get_host_target().with_feature(Target::StrictFloat);if(bk=="cuda")t=t.with_feature(Target::CUDA).with_feature(Target::CUDACapability86);if(bk=="opencl")t=t.with_feature(Target::OpenCL).with_feature(Target::CLDoubles);try{run(t,bk,dir);}catch(const Halide::Error&e){std::cerr<<"Halide "<<e.what()<<"\n";return 1;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}return 0;}
