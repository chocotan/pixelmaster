#include "../generator/graph/paint_color_consumers.h"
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
namespace pc=pixelmaster::graph::paint_color_consumers;
constexpr int N=4129,B=33; constexpr float TOL=5e-5f;
static uint32_t bits(float f){uint32_t u;std::memcpy(&u,&f,4);return u;}
static void need(bool b,const std::string&s){if(!b)throw std::runtime_error(s);}
struct F32{
 bool valid=true;
 float use(float x){valid=valid&&std::isfinite(x);return x;}
 float add(float a,float b){volatile float r=a+b;return use(r);}
 float sub(float a,float b){volatile float r=a-b;return use(r);}
 float mul(float a,float b){volatile float r=a*b;return use(r);}
 float maxf(float a,float b){float ua=use(a),ub=use(b);return ua>ub?ua:ub;}
};
enum:int{U=0,V=1,UO=2,VO=3,MA=4,BG=5,W=6};
using Row=std::array<float,W>;
static std::array<float,4> sample_water(F32&f,float u,float v){return {f.use(u),f.use(v),f.add(u,v),f.sub(u,v)};}
static std::array<float,4> sample_org(F32&f,float u,float v){return {f.mul(u,0.5f),f.mul(v,0.75f),f.sub(u,v),f.add(u,0.5f)};}
struct Out{std::array<float,4> rgba;bool valid;std::array<bool,4> exact{};};
static Out oracle_invert(const Row&r){
 F32 f;float u=f.use(r[U]),v=f.use(r[V]);
 auto s=sample_water(f,u,v);
 Out o;for(int k=0;k<3;++k)o.rgba[k]=f.sub(1.f,s[k]);
 o.rgba[3]=1.f;o.valid=f.valid;o.exact={false,false,false,true};return o;
}
static Out oracle_idphoto(const Row&r){
 F32 f;float u=f.use(r[U]),v=f.use(r[V]);
 auto c=sample_org(f,u,v);
 Out o;
 if(!f.valid){o.valid=false;return o;}
 if(c[3]<1.f){
  float oma=f.sub(1.f,c[3]);
  for(int k=0;k<3;++k)o.rgba[k]=f.add(f.mul(1.f,oma),f.mul(c[k],c[3]));
  o.rgba[3]=1.f;o.exact={false,false,false,true};
 }else{
  o.rgba=c;o.exact={true,true,true,true};
 }
 o.valid=f.valid;return o;
}
static Out oracle_watermark(const Row&r,int bg_flag){
 F32 f;float u=f.use(r[U]),v=f.use(r[V]),ma=f.use(r[MA]);
 auto w=sample_water(f,u,v);
 float wc[4];for(int k=0;k<4;++k)wc[k]=f.mul(w[k],ma);
 Out o;
 if(bg_flag==0){
  for(int k=0;k<4;++k)o.rgba[k]=wc[k];
  o.valid=f.valid;return o;
 }
 float uo=f.use(r[UO]),vo=f.use(r[VO]);
 auto org=sample_org(f,uo,vo);
 float omwa=f.sub(1.f,wc[3]);
 for(int k=0;k<3;++k){
  float op=f.mul(org[k],org[3]);
  o.rgba[k]=f.add(wc[k],f.mul(op,omwa));
 }
 float fa=f.add(wc[3],f.mul(org[3],omwa));
 o.rgba[3]=f.maxf(fa,0.0001f);
 o.valid=f.valid;return o;
}
static std::vector<Row> rows(){
 std::mt19937 g(125);std::uniform_real_distribution<float> u(-.8f,1.2f),m(0.f,1.f);
 std::vector<Row>a(N);
 for(int n=0;n<N;n++){
  Row&r=a[n];r={.25f,.5f,.3f,.6f,.75f,float(n%2)};
  if(n>=B){r[U]=u(g);r[V]=u(g);r[UO]=u(g);r[VO]=u(g);r[MA]=m(g);r[BG]=float(n%2);}
  else{
   switch(n){
    case 0:r={0,0,0,0,0,0};break;
    case 1:r={.5f,.5f,.25f,.75f,1.f,1.f};break;
    case 2:r={.75f,.25f,.5f,.5f,0.f,1.f};break;
    case 3:r={1.f,0.f,.1f,.2f,.5f,0.f};break;
    case 4:r={.2f,.8f,std::numeric_limits<float>::quiet_NaN(),.5f,.5f,0.f};break;
    case 5:r={.2f,.8f,std::numeric_limits<float>::quiet_NaN(),.5f,.5f,1.f};break;
    case 6:r={std::numeric_limits<float>::infinity(),.5f,.2f,.3f,.5f,0.f};break;
    case 7:r={1e38f,1.f,.2f,.3f,.5f,0.f};break;
    default:r[U]=std::nextafter(0.5f,1.f);r[V]=std::nextafter(0.5f,0.f);break;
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
 auto tex_water_unused_a=[&](Expr u,Expr v)->pc::RGBA{return {u,v,u+v,poison_nan};};
 auto tex_water=[&](Expr u,Expr v)->pc::RGBA{return {u,v,u+v,u-v};};
 auto tex_org=[&](Expr u,Expr v)->pc::RGBA{return {u*0.5f,v*0.75f,u-v,u+0.5f};};
 pc::Result res;
 if(which==0)res=pc::invert_color(tex_water_unused_a,{rd(U),rd(V)});
 else if(which==1)res=pc::id_photo_typesetting(tex_org,{rd(U),rd(V)});
 else res=pc::customize_watermark(tex_water,tex_org,{rd(U),rd(V)},{rd(UO),rd(VO)},rd(MA),cast<int32_t>(rd(BG)));
 std::vector<Expr>vals(res.rgba.begin(),res.rgba.end());vals.push_back(cast<float>(res.valid));
 Func out("paint_color_runtime");out(x,c)=mux(c,vals);out.bound(c,0,5);
 if(t.has_gpu_feature()){Var xo,xi;out.gpu_tile(x,xo,xi,64,TailStrategy::GuardWithIf);}
 else out.vectorize(x,8,TailStrategy::GuardWithIf);
 Buffer<float>a(N,5);out.realize(a,t);a.copy_to_host();
 int failures=0;double maxerr=0;
 const char*names[3]={"invert_color","id_photo_typesetting","customize_watermark"};
 for(int n=0;n<N;n++){
  Out e=(which==0)?oracle_invert(input[n]):(which==1)?oracle_idphoto(input[n]):oracle_watermark(input[n],int(input[n][BG]));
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
