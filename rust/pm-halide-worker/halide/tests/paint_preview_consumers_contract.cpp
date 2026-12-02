#include "../generator/graph/paint_preview_consumers.h"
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
namespace pp=pixelmaster::graph::paint_preview_consumers;
constexpr int N=4129,B=33; constexpr float TOL=5e-5f;
static uint32_t bits(float f){uint32_t u;std::memcpy(&u,&f,4);return u;}
static void need(bool b,const std::string&s){if(!b)throw std::runtime_error(s);}
struct F32{
 bool valid=true;
 float use(float x){valid=valid&&std::isfinite(x);return x;}
 float add(float a,float b){volatile float r=a+b;return use(r);}
 float sub(float a,float b){volatile float r=a-b;return use(r);}
 float mul(float a,float b){volatile float r=a*b;return use(r);}
};
enum:int{US=0,VS=1,UD=2,VD=3,UM=4,VM=5,CR=6,CG=7,CB=8,CA=9,BD=10,REV=11,W=12};
using Row=std::array<float,W>;
static std::array<float,4> sample_src(F32&f,float u,float v){return {f.use(u),f.use(v),f.add(u,v),f.sub(u,v)};}
static float sample_mask(F32&f,float u,float v){return f.mul(f.add(u,v),0.5f);}
struct Out{std::array<float,4> rgba;bool valid;std::array<bool,4> exact{};};
static Out oracle_mask_geom(const Row&r){
 F32 f;float u=f.use(r[US]),v=f.use(r[VS]);
 float mgc[4]={f.use(r[CR]),f.use(r[CG]),f.use(r[CB]),f.use(r[CA])};
 float mw=sample_mask(f,u,v);auto bg=sample_src(f,u,v);
 float w=f.mul(mw,mgc[3]),inv=f.sub(1.f,w);
 Out o;for(int k=0;k<3;++k)o.rgba[k]=f.add(f.mul(bg[k],inv),f.mul(mgc[k],w));
 o.rgba[3]=bg[3];o.valid=f.valid;o.exact={false,false,false,true};return o;
}
static Out oracle_patch(const Row&r,int rev){
 F32 f;float us=f.use(r[US]),vs=f.use(r[VS]);
 float ud=f.use(r[UD]),vd=f.use(r[VD]);
 float um=f.use(r[UM]),vm=f.use(r[VM]);
 float bd=f.use(r[BD]);
 auto src=sample_src(f,us,vs);
 auto dst=src;
 if(ud>0.f&&ud<1.f&&vd>0.f&&vd<1.f)dst=sample_src(f,ud,vd);
 float ma=sample_mask(f,um,vm);
 if(rev==1)ma=f.sub(1.f,ma);
 float w=f.mul(ma,bd),inv=f.sub(1.f,w);
 Out o;for(int k=0;k<4;++k)o.rgba[k]=f.add(f.mul(src[k],inv),f.mul(dst[k],w));
 o.valid=f.valid;return o;
}
static std::vector<Row> rows(){
 std::mt19937 g(1250);std::uniform_real_distribution<float> u(-.5f,1.5f),c(0.f,1.f);
 std::vector<Row>a(N);
 for(int n=0;n<N;n++){
  Row&r=a[n];r={.25f,.5f,.4f,.6f,.3f,.7f,.8f,.2f,.4f,.6f,.75f,float(n%2)};
  if(n>=B){
   r[US]=u(g);r[VS]=u(g);r[UD]=u(g);r[VD]=u(g);r[UM]=u(g);r[VM]=u(g);
   r[CR]=c(g);r[CG]=c(g);r[CB]=c(g);r[CA]=c(g);r[BD]=c(g);r[REV]=float(n%2);
  }else{
   switch(n){
    case 0:r={0,0,0,0,0,0,0,0,0,0,0,0};break;
    case 1:r={.5f,.5f,.5f,.5f,.5f,.5f,1,1,1,1,1,1};break;
    case 2:r[UD]=0.f;r[VD]=0.5f;break;
    case 3:r[UD]=1.f;r[VD]=0.5f;break;
    case 4:r[UD]=0.5f;r[VD]=0.f;break;
    case 5:r[UD]=0.5f;r[VD]=1.f;break;
    case 6:r[UD]=-0.25f;r[VD]=0.5f;break;
    case 7:r[UD]=1.25f;r[VD]=0.5f;break;
    case 8:r[US]=std::numeric_limits<float>::quiet_NaN();break;
    case 9:r[BD]=std::numeric_limits<float>::infinity();break;
    default:r[UD]=std::nextafter(0.f,1.f);r[VD]=std::nextafter(1.f,0.f);break;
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
 auto tex_src=[&](Expr u,Expr v)->pp::RGBA{return {u,v,u+v,u-v};};
 auto tex_mask_unused_gba=[&](Expr u,Expr v)->pp::RGBA{return {(u+v)*0.5f,poison_nan,poison_nan,poison_nan};};
 pp::Result res;
 if(which==0)res=pp::mask_geometry_preview(tex_mask_unused_gba,tex_src,{rd(US),rd(VS)},{rd(CR),rd(CG),rd(CB),rd(CA)});
 else res=pp::patch_preview(tex_src,tex_mask_unused_gba,{rd(US),rd(VS)},{rd(UD),rd(VD)},{rd(UM),rd(VM)},rd(BD),cast<int32_t>(rd(REV)));
 std::vector<Expr>vals(res.rgba.begin(),res.rgba.end());vals.push_back(cast<float>(res.valid));
 Func out("paint_preview_runtime");out(x,c)=mux(c,vals);out.bound(c,0,5);
 if(t.has_gpu_feature()){Var xo,xi;out.gpu_tile(x,xo,xi,64,TailStrategy::GuardWithIf);}
 else out.vectorize(x,8,TailStrategy::GuardWithIf);
 Buffer<float>a(N,5);out.realize(a,t);a.copy_to_host();
 int failures=0;double maxerr=0;
 const char*names[2]={"mask_geometry_preview","patch_preview"};
 for(int n=0;n<N;n++){
  Out e=(which==0)?oracle_mask_geom(input[n]):oracle_patch(input[n],int(input[n][REV]));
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
 try{for(int w=0;w<2;++w)run(w,t,bk,dir);}
 catch(const Halide::Error&e){std::cerr<<"Halide "<<e.what()<<"\n";return 1;}
 catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}
 return 0;
}
