#include "../generator/graph/body_point_consumers.h"
#include "packed_outputs.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
using namespace Halide;
namespace bp=pixelmaster::graph::body_point_consumers;
using Pair=std::array<float,2>;
using Color=std::array<float,4>;
constexpr float ABS=5e-5f;
constexpr int Fields=136, Base=11;
struct F32 {
 bool valid=true;
 float ck(float x) { valid=valid&&std::isfinite(x); return x; }
 float add(float a,float b) { volatile float v=a+b; return ck(v); }
 float sub(float a,float b) { volatile float v=a-b; return ck(v); }
 float mul(float a,float b) { volatile float v=a*b; return ck(v); }
 float div(float a,float b) { valid=valid&&b!=0; volatile float v=a/(b!=0?b:1.f); return ck(v); }
};
using Row=std::array<float,Fields>;
struct Group { bool refresh; int count,mode; bool reverse=false;
 std::string name() const { return std::string(refresh?"self":"body")+"_c"+std::to_string(count)+"_m"+std::to_string(mode)+(reverse?"_reverse":""); }
};
struct Expected { Pair uv; Color rgba; bool valid; std::vector<Pair> calls; std::vector<Color> samples; };
static void need(bool b,const std::string &s) { if(!b) throw std::runtime_error(s); }
static float smooth(F32 &s,Pair uv) {
 float x=s.sub(2.49f,std::fabs(s.mul(4.98f,s.sub(uv[0],.5f))));
 float y=s.sub(2.49f,std::fabs(s.mul(4.98f,s.sub(uv[1],.5f))));
 return s.ck(std::clamp(std::min(x,y),0.f,1.f));
}
static Color source(F32 &s,Pair uv,const Row &r) {
 return {s.add(r[7],s.add(s.mul(uv[0],.173f),s.mul(s.mul(uv[1],uv[1]),.071f))),
         s.sub(s.add(r[8],s.mul(uv[1],.219f)),s.mul(s.mul(uv[0],uv[1]),.033f)),
         s.add(r[9],s.mul(s.mul(uv[0],uv[1]),.087f)),
         s.add(r[10],s.add(s.mul(s.mul(uv[0],uv[0]),.041f),s.mul(uv[1],.093f)))};
}
static Expected oracle(const Row &r,const Group &g) {
 F32 s; Pair original{s.ck(r[0]),s.ck(r[1])},at=original,total{};
 for(int i=0;i<g.count;++i) {
  F32 d; int j=Base+5*i;
  Pair src{d.ck(r[j]),d.ck(r[j+1])},dst{d.ck(r[j+2]),d.ck(r[j+3])};
  float aspect=d.ck(r[3]);
  Pair delta{d.sub(dst[0],src[0]),d.sub(dst[1],src[1])};
  float nx=d.mul(delta[0],aspect);
  float threshold=d.add(d.mul(nx,nx),d.mul(delta[1],delta[1]));
  Pair p=g.refresh?at:original;
  Pair diff{d.sub(p[0],src[0]),d.sub(p[1],src[1])};
  nx=d.mul(diff[0],aspect);
  float current=d.add(d.mul(nx,nx),d.mul(diff[1],diff[1]));
  if(threshold>current) {
   F32 b; float degree=b.ck(r[j+4]),scale=b.ck(r[2]);
   Pair ref{b.mul(delta[0],degree),b.mul(delta[1],degree)};
   float ratio=b.ck(::sqrtf(b.div(current,threshold)));
   float factor=b.mul(b.add(b.ck(::cosf(b.mul(ratio,3.14159265359f))),1.f),.5f);
   Pair offset;
   for(int k=0;k<2;++k) offset[k]=b.mul(b.mul(b.mul(ref[k],factor),scale),scale);
   if(g.refresh) {
    float f=smooth(b,at),zoom=b.ck(r[4]);
    for(int k=0;k<2;++k) { offset[k]=b.mul(b.mul(offset[k],f),zoom);at[k]=s.sub(at[k],offset[k]); }
   } else for(int k=0;k<2;++k) total[k]=s.add(total[k],offset[k]);
   d.valid=d.valid&&b.valid;
  } else if(!g.refresh) for(int k=0;k<2;++k) total[k]=s.add(total[k],0.f);
  s.valid=s.valid&&d.valid;
 }
 if(!g.refresh) { float f=smooth(s,original);for(int k=0;k<2;++k) at[k]=s.sub(original[k],s.mul(total[k],f)); }
 std::vector<Pair> calls;std::vector<Color> samples;
 auto sample=[&](Pair uv) { calls.push_back(uv); Color c=source(s,uv,r);samples.push_back(c);return c; };
 Color out{};
 // mode 3 enables both macros: UVMAP takes precedence over Catmull.
 if(g.mode!=2) out=sample(at);
 else {
  std::array<std::array<float,3>,2> pos,w;
  for(int k=0;k<2;++k) {
   float size=r[5+k];s.valid=s.valid&&size>0.f;
   float p=s.mul(at[k],size),base=s.add(std::floor(s.sub(p,.5f)),.5f),f=s.sub(p,base);
   float w0=s.mul(f,s.add(-.5f,s.mul(f,s.sub(1.f,s.mul(.5f,f)))));
   float w1=s.add(1.f,s.mul(s.mul(f,f),s.add(-2.5f,s.mul(1.5f,f))));
   float w2=s.mul(f,s.add(.5f,s.mul(f,s.sub(2.f,s.mul(1.5f,f)))));
   float w3=s.mul(s.mul(f,f),s.add(-.5f,s.mul(.5f,f)));
   float w12=s.add(w1,w2),off=s.div(w2,s.add(w1,w2));
   pos[k]={s.div(s.sub(base,1.f),size),s.div(s.add(base,off),size),s.div(s.add(base,2.f),size)};
   w[k]={w0,w12,w3};
  }
  for(int y=0;y<3;++y) for(int x=0;x<3;++x) {
   Color c=sample({pos[0][x],pos[1][y]});
   for(int k=0;k<4;++k) out[k]=s.add(out[k],s.mul(s.mul(c[k],w[0][x]),w[1][y]));
  }
 }
 if(g.mode==1||g.mode==3) for(int k=0;k<2;++k) out[k]=s.add(out[k],s.sub(at[k],original[k]));
 for(float v:at)s.ck(v);for(float v:out)s.ck(v);
 return {at,out,s.valid,calls,samples};
}
static std::vector<Row> rows(const Group &g,int count) {
 std::mt19937 rng(116);std::uniform_real_distribution<float> u(0.f,1.f);
 std::vector<Row> rr(count);
 for(int n=0;n<count;++n) {
  Row &r=rr[n];r[0]=u(rng);r[1]=u(rng);r[2]=.7f+.5f*u(rng);r[3]=.6f+u(rng);r[4]=.4f+u(rng);r[5]=13;r[6]=17;
  for(int k=7;k<11;++k)r[k]=-.2f+.5f*u(rng);
  for(int i=0;i<25;++i) {
   int j=Base+5*i;r[j]=.2f+.6f*u(rng);r[j+1]=.2f+.6f*u(rng);
   r[j+2]=r[j]+.2f+.6f*u(rng);r[j+3]=r[j+1]-.15f-.45f*u(rng);r[j+4]=-.035f+.07f*u(rng);
  }
  int b=count==8?n:(n>=4096?n-4096:-1);
  if(b>=0) {
   r[0]=.5f;r[1]=.5f;
   for(int i=0;i<25;++i) {int j=Base+5*i;r[j]=.5f+.003f*i;r[j+1]=.5f-.002f*i;r[j+2]=.9f-.003f*i;r[j+3]=.15f+.002f*i;r[j+4]=(i%2?.045f:-.03f);}
   switch(b) {
    case 0:r[0]=-0.f;r[1]=0.f;break;
    case 1:r[0]=1.f;r[1]=1.f;break;
    case 2:r[0]=-.1f;r[1]=1.1f;break;
    case 3:r[2]=0.f;break;
    case 4:r[4]=0.f;break;
    case 5:r[3]=0.f;break;
    case 6:r[5]=1;r[6]=1;break;
    case 7:r[Base+4]=0.f;break;
    case 8:r[0]=r[Base+2];r[1]=r[Base+3];break;
    case 9:r[0]=std::nextafter(r[Base+2],r[Base]);r[1]=r[Base+3];break;
    case 10:r[0]=std::nextafter(r[Base+2],2.f);r[1]=r[Base+3];break;
    case 11:r[2]=-1.f;break;
    case 12:r[3]=-.75f;break;
    case 13:r[4]=-1.f;break;
    case 14:r[5]=0.f;break;
    case 15:r[6]=-1.f;break;
    case 16:r[5]=std::numeric_limits<float>::infinity();break;
    case 17:r[Base+4]=std::numeric_limits<float>::infinity();break;
    case 18:r[0]=std::numeric_limits<float>::quiet_NaN();break;
    case 19:r[3]=std::numeric_limits<float>::max();break;
    case 20:r[Base]=std::numeric_limits<float>::max();break;
    case 21:r[2]=std::numeric_limits<float>::infinity();break;
    case 22:r[4]=std::numeric_limits<float>::infinity();break;
    case 23:r[2]=std::numeric_limits<float>::max();break;
    case 24:r[4]=std::numeric_limits<float>::max();break;
    case 25:r[Base+4]=-0.f;break;
    case 26:r[0]=.5f;r[1]=.5f;r[Base]=0.f;r[Base+1]=.5f;r[Base+2]=.5f;r[Base+3]=.5f;break;
    case 27:r[0]=std::nextafter(.5f,0.f);r[1]=.5f;r[Base]=0.f;r[Base+1]=.5f;r[Base+2]=.5f;r[Base+3]=.5f;break;
    case 28:r[0]=std::nextafter(.5f,1.f);r[1]=.5f;r[Base]=0.f;r[Base+1]=.5f;r[Base+2]=.5f;r[Base+3]=.5f;break;
    case 29:r[2]=-0.f;break;
    case 30:r[3]=std::numeric_limits<float>::quiet_NaN();break;
    case 31:r[6]=0.f;break;
    case 32:r[Base+2]=r[Base];r[Base+3]=r[Base+1];break;
   }
   // Selected-branch counterexample: finite distance, skipped huge/NaN strength domains.
   if(b==8||b==9||b==10) {
    for(int i=0;i<25;++i) {int j=Base+5*i;r[j]=.1f;r[j+1]=.1f;r[j+2]=.11f;r[j+3]=.1f;r[j+4]=std::numeric_limits<float>::max();}
    r[2]=b==10?std::numeric_limits<float>::quiet_NaN():std::numeric_limits<float>::max();r[4]=std::numeric_limits<float>::quiet_NaN();
   }
  }
  if(g.reverse) for(int i=0;i<g.count/2;++i)for(int k=0;k<5;++k)std::swap(r[Base+5*i+k],r[Base+5*(g.count-1-i)+k]);
 }
 return rr;
}
static Target target(const std::string &name) {
 Target t=get_host_target();t.set_feature(Target::StrictFloat);
 if(name=="cuda") {t.set_feature(Target::CUDA);t.set_feature(Target::CUDACapability86);}
 else if(name=="opencl") {t.set_feature(Target::OpenCL);t.set_feature(Target::CLDoubles);}
 else need(name=="cpu","target must be cpu/cuda/opencl");return t;
}
static void schedule(Func &f,Var n,const Target &t) {
 if(t.has_gpu_feature()) {Var block,lane;f.gpu_tile(n,block,lane,32,TailStrategy::GuardWithIf);}
 else f.vectorize(n,8,TailStrategy::GuardWithIf);
}
static bp::RGBA expression_source(bp::Stage &s,Expr x,Expr y,const std::array<Expr,4> &r) {
 return {s.add(r[0],s.add(s.mul(x,.173f),s.mul(s.mul(y,y),.071f))),
 s.sub(s.add(r[1],s.mul(y,.219f)),s.mul(s.mul(x,y),.033f)),
 s.add(r[2],s.mul(s.mul(x,y),.087f)),
 s.add(r[3],s.add(s.mul(s.mul(x,x),.041f),s.mul(y,.093f)))};
}
static uint32_t bits(float x) {uint32_t b;std::memcpy(&b,&x,4);return b;}
static void near(float actual,float expected,const std::string &where) {
 need(std::isfinite(actual)&&std::isfinite(expected)&&std::fabs(actual-expected)<=ABS,where+" fixed absolute tolerance");
}
struct Graph {
 ImageParam p{Float(32),2};Func f;Var n;int columns=0,taps=0;
};
static Graph make_graph(const Group &g,const Target &t) {
 Graph graph;auto &p=graph.p;Var n=graph.n;
 bp::Stage scope;std::vector<bp::UVExpr> src,dst;std::vector<Expr> degrees;
 for(int i=0;i<g.count;++i) {int j=Base+5*i;src.push_back({p(n,j),p(n,j+1)});dst.push_back({p(n,j+2),p(n,j+3)});degrees.push_back(p(n,j+4));}
 std::vector<bp::UVExpr> calls;std::vector<bp::RGBA> samples;
 bp::Sampler sampler=[&](Expr x,Expr y) {calls.push_back({x,y});auto c=expression_source(scope,x,y,{p(n,7),p(n,8),p(n,9),p(n,10)});samples.push_back(c);return c;};
 bp::Sampling sampling;sampling.filter=(g.mode>=2)?pixelmaster::graph::uv_remap::Filter::CatmullRom:pixelmaster::graph::uv_remap::Filter::Direct;sampling.size={p(n,5),p(n,6)};
 bp::Result result;
 if(g.refresh) result=bp::body_self_refresh(sampler,{p(n,0),p(n,1)},src,dst,degrees,p(n,2),p(n,3),p(n,4),g.count,g.mode==1||g.mode==3,sampling,&scope);
 else {
  bp::FixedPoints a,b;bp::FixedDegrees d;
  for(int i=0;i<6;++i) {int j=Base+5*i;a[i]={p(n,j),p(n,j+1)};b[i]={p(n,j+2),p(n,j+3)};d[i]=p(n,j+4);}
  result=bp::body_liquid(sampler,{p(n,0),p(n,1)},a,b,d,g.count,p(n,2),p(n,3),g.mode==1||g.mode==3,sampling,&scope);
 }
 std::vector<Expr> values;
 for(int k=0;k<Fields;++k)values.push_back(p(n,k));
 for(auto v:result.rgba)values.push_back(v);for(auto v:result.sample_uv)values.push_back(v);values.push_back(cast<float>(result.valid));
 for(size_t i=0;i<calls.size();++i) {for(auto v:calls[i])values.push_back(scope.seal(v));for(auto v:samples[i])values.push_back(scope.seal(v));}
 Var column;graph.columns=values.size();graph.taps=calls.size();
 graph.f(n,column)=packed_outputs(column,values,result.rgba[0]);
 graph.f.bound(column,0,graph.columns);schedule(graph.f,n,t);
 return graph;
}
static void run(Graph &graph,const Group &g,int count,const Target &t,const std::filesystem::path &dir) {
 auto rr=rows(g,count);Buffer<float> input(count,Fields);for(int n=0;n<count;++n)for(int k=0;k<Fields;++k)input(n,k)=rr[n][k];
 graph.p.set(input);Buffer<float> out=graph.f.realize({count,graph.columns},t);out.copy_to_host();
 auto value=[&](int row,int field) {return out(row,field);};
 std::ofstream csv(dir/(g.name()+"_N"+std::to_string(count)+".csv"));csv<<std::setprecision(9)<<"row";
 for(int k=0;k<Fields;++k)csv<<",input"<<k;for(auto label:{"r","g","b","a","u","v","valid","oracle_valid"})csv<<','<<label;
 for(int i=0;i<graph.taps;++i)for(auto label:{"u","v","r","g","b","a"})csv<<",tap"<<i<<'_'<<label;csv<<'\n';
 int invalid=0;
 for(int row=0;row<count;++row) {
  Expected e=oracle(rr[row],g);bool actual=value(row,Fields+6)!=0.f;
  need(actual==e.valid,g.name()+" row "+std::to_string(row)+" selected validity");
  bool rejected=false;try {bp::check_valid(actual);}catch(const std::domain_error&){rejected=true;}need(rejected==!e.valid,"host validity check");
  for(int k=0;k<Fields;++k)need(bits(value(row,k))==bits(rr[row][k]),"backend input copy bits");
  if(e.valid) {
   for(int k=0;k<4;++k)near(value(row,Fields+k),e.rgba[k],"RGBA");for(int k=0;k<2;++k)near(value(row,Fields+4+k),e.uv[k],"sample UV");
   need(e.calls.size()==size_t(graph.taps),"source tap count");
   for(int i=0;i<graph.taps;++i) {
    for(int k=0;k<2;++k)near(value(row,Fields+7+6*i+k),e.calls[i][k],"tap UV");
    for(int k=0;k<4;++k)near(value(row,Fields+9+6*i+k),e.samples[i][k],"tap RGBA");
   }
   if(g.mode!=2) for(int k=(g.mode==0?0:2);k<4;++k)need(bits(value(row,Fields+k))==bits(value(row,Fields+9+k)),"source copied channel bits against exported backend sample");
  } else ++invalid;
  csv<<row;for(int k=0;k<Fields+7;++k)csv<<','<<value(row,k);csv<<','<<int(e.valid);for(int k=Fields+7;k<graph.columns;++k)csv<<','<<value(row,k);csv<<'\n';
 }
 std::cout<<g.name()<<" N="<<count<<" PASS invalid="<<invalid<<'\n';
}
static void negative_types() {
 bp::FixedPoints a,b;bp::FixedDegrees d;for(int i=0;i<6;++i){a[i]={Expr(.5f),Expr(.5f)};b[i]={Expr(.9f),Expr(.1f)};d[i]=Expr(.1f);}
 bp::Sampler sample=[](Expr x,Expr y){return bp::RGBA{x,y,Expr(.3f),Expr(.4f)};};
 auto reject=[&](auto fn) {bool rejected=false;try{fn();}catch(const Halide::Error&){rejected=true;}catch(const std::exception&){rejected=true;}need(rejected,"negative probe was accepted");};
 for(int count:{-1,7})reject([&]{bp::body_liquid(sample,{Expr(.5f),Expr(.5f)},a,b,d,count,Expr(1.f),Expr(1.f));});
 std::vector<bp::UVExpr> v{a[0]};std::vector<Expr> e{d[0]};
 for(int count:{-1,0,2})reject([&]{bp::body_self_refresh(sample,a[0],v,v,e,Expr(1.f),Expr(1.f),Expr(1.f),count);});
 // Legal vector IR: cast the integer Ramp to F32x4 before testing scalar rejection.
 Expr vec=Internal::Cast::make(Float(32,4),Internal::Ramp::make(Expr(0),Expr(1),4));
 for(Expr bad:{Expr(1),Expr(1.0),vec,Expr()}) {
  reject([&]{bp::body_liquid(sample,{bad,Expr(.5f)},a,b,d,1,Expr(1.f),Expr(1.f));});
  reject([&]{bp::body_liquid(sample,a[0],a,b,d,0,bad,Expr(1.f));});
  reject([&]{bp::body_liquid(sample,a[0],a,b,d,0,Expr(1.f),bad);});
  auto bad_points=a;bad_points[5][1]=bad;
  reject([&]{bp::body_liquid(sample,a[0],bad_points,b,d,0,Expr(1.f),Expr(1.f));});
  reject([&]{bp::body_liquid(sample,a[0],a,bad_points,d,0,Expr(1.f),Expr(1.f));});
  auto bad_degrees=d;bad_degrees[5]=bad;
  reject([&]{bp::body_liquid(sample,a[0],a,b,bad_degrees,0,Expr(1.f),Expr(1.f));});
  bp::Sampling bad_sampling;bad_sampling.size[0]=bad;
  reject([&]{bp::body_liquid(sample,a[0],a,b,d,0,Expr(1.f),Expr(1.f),false,bad_sampling);});
  reject([&]{bp::body_self_refresh(sample,a[0],v,v,e,Expr(1.f),Expr(1.f),bad,1);});
  auto bad_vector=v;bad_vector[0][0]=bad;
  reject([&]{bp::body_self_refresh(sample,a[0],bad_vector,v,e,Expr(1.f),Expr(1.f),Expr(1.f),1);});
  reject([&]{bp::body_self_refresh(sample,a[0],v,bad_vector,e,Expr(1.f),Expr(1.f),Expr(1.f),1);});
  std::vector<Expr> bad_e{bad};
  reject([&]{bp::body_self_refresh(sample,a[0],v,v,bad_e,Expr(1.f),Expr(1.f),Expr(1.f),1);});
  bp::Sampler bad_sample=[&](Expr x,Expr y){return bp::RGBA{x,y,bad,Expr(.4f)};};
  reject([&]{bp::body_liquid(bad_sample,a[0],a,b,d,0,Expr(1.f),Expr(1.f));});
 }
 reject([&]{bp::body_liquid({},a[0],a,b,d,0,Expr(1.f),Expr(1.f));});
 // Positive topology has no invented 25 cap; construction only, not a numerical claim.
 v.assign(26,a[0]);e.assign(26,Expr(.1f));bp::body_self_refresh(sample,a[0],v,v,e,Expr(1.f),Expr(1.f),Expr(1.f),26);
}
// Direct fragment-input packing is independent of the GL raster interface fixture.
static void literal_pack_bits(const Target &t,const std::filesystem::path &dir) {
 const uint32_t patterns[8]={0x80000000u,0x00000000u,0x80000001u,0x00000001u,0xbe800000u,0x3e800000u,0x80000000u,0x00000000u};
 Buffer<float> input(8,3);
 for(int row=0;row<8;++row)for(int k=0;k<3;++k){uint32_t raw=patterns[(row+k)%8];std::memcpy(&input(row,k),&raw,4);}
 Var n,column;std::vector<Expr> values;
 for(int k=0;k<3;++k)values.push_back(input(n,k));
 const std::array<Expr,4> degree{input(n,0),input(n,1),input(n,2),Expr(1.f)};
 const std::array<Expr,4> shift{input(n,0),input(n,1),Expr(0.f),Expr(0.f)};
 values.insert(values.end(),degree.begin(),degree.end());values.insert(values.end(),shift.begin(),shift.end());
 Func f;f(n,column)=Halide::mux(column,values);f.bound(column,0,11);schedule(f,n,t);
 Buffer<float> out=f.realize({8,11},t);out.copy_to_host();
 std::vector<float> raw;for(int row=0;row<8;++row)for(int k=0;k<11;++k)raw.push_back(out(row,k));
 const auto path=dir/"literal_pack_inputs_and_outputs_N8.f32";std::ofstream stream(path,std::ios::binary);need(bool(stream),"open literal pack bit export");
 stream.write(reinterpret_cast<const char*>(raw.data()),std::streamsize(raw.size()*sizeof(float)));stream.close();need(bool(stream)&&std::filesystem::file_size(path)==raw.size()*sizeof(float),"complete literal pack bit export");
 for(int row=0;row<8;++row){
  for(int k=0;k<3;++k)need(bits(out(row,k))==patterns[(row+k)%8],"pure pack raw input bits");
  for(int k=0;k<4;++k){
   const uint32_t dg=k<3?patterns[(row+k)%8]:bits(1.f);
   const uint32_t sh=k<2?patterns[(row+k)%8]:bits(0.f);
   need(bits(out(row,3+k))==dg,"DegreeMask direct input copy/constant bits");
   need(bits(out(row,7+k))==sh,"RefineShift direct input copy/constant bits");
  }
 }
 std::ofstream schema(dir/"literal_pack_N8.schema.json");schema<<"{\"rows\":8,\"columns\":11,\"format\":\"F32 row-major raw bits\",\"labels\":[\"input.r\",\"input.g\",\"input.b\",\"degree.r\",\"degree.g\",\"degree.b\",\"degree.a\",\"shift.x\",\"shift.y\",\"shift.b\",\"shift.a\"]}\n";schema.close();need(bool(schema),"complete literal pack schema");
 std::cout<<"literal_pack_direct_inputs N=8 PASS exact_bits=88\n";
}
int main(int argc,char **argv) {
 if(argc!=3){std::cerr<<"usage: body_point_contract cpu|cuda|opencl export-directory\n";return 2;}
 int failed=0;
 try{negative_types();}catch(const Halide::Error &e){std::cerr<<"negative Halide: "<<e.what()<<'\n';++failed;}catch(const std::exception &e){std::cerr<<"negative: "<<e.what()<<'\n';++failed;}
 try {
  Target t=target(argv[1]);std::filesystem::path dir=argv[2];std::filesystem::create_directories(dir);
  try{literal_pack_bits(t,dir);}catch(const Halide::Error &e){std::cerr<<"literal pack Halide: "<<e.what()<<'\n';++failed;}catch(const std::exception &e){std::cerr<<"literal pack: "<<e.what()<<'\n';++failed;}
  std::vector<Group> groups;for(bool refresh:{false,true})for(int count:(refresh?std::vector<int>{1,2,25}:std::vector<int>{0,1,6}))for(int mode=0;mode<4;++mode)groups.push_back({refresh,count,mode,false});
  for(bool refresh:{false,true})for(int mode=0;mode<4;++mode)groups.push_back({refresh,refresh?2:6,mode,true});
  for(const auto &g:groups) {
   Graph graph;
   try{graph=make_graph(g,t);}catch(const Halide::Error &e){std::cerr<<g.name()<<" graph Halide: "<<e.what()<<'\n';failed+=g.refresh&&g.count==25?3:4;continue;}catch(const std::exception &e){std::cerr<<g.name()<<" graph: "<<e.what()<<'\n';failed+=g.refresh&&g.count==25?3:4;continue;}
   for(int n:{7,8,9,4129}) {
    if(g.refresh&&g.count==25&&n==4129)continue;
    try{run(graph,g,n,t,dir);}catch(const Halide::Error &e){std::cerr<<g.name()<<" N="<<n<<" Halide: "<<e.what()<<'\n';++failed;}catch(const std::exception &e){std::cerr<<g.name()<<" N="<<n<<": "<<e.what()<<'\n';++failed;}
   }
  }
 }catch(const Halide::Error &e){std::cerr<<e.what()<<'\n';++failed;}catch(const std::exception &e){std::cerr<<e.what()<<'\n';++failed;}
 return failed?1:0;
}
