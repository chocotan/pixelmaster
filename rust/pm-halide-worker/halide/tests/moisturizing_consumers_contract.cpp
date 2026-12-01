#include "../generator/graph/moisturizing_consumers.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>

namespace mc=pixelmaster::graph::moisturizing_consumers;
using namespace Halide;
using Color=std::array<float,4>;
using Pair=std::array<float,2>;
constexpr int N=4129, FIELDS=56;
constexpr float EPS=5e-5f;
struct F32 {
  bool valid=true;
  float ck(float v) {valid=valid&&std::isfinite(v);return v;}
  float add(float a,float b){volatile float x=a+b;return ck(x);}
  float sub(float a,float b){volatile float x=a-b;return ck(x);}
  float mul(float a,float b){volatile float x=a*b;return ck(x);}
};
static uint32_t bits(float f){uint32_t u;std::memcpy(&u,&f,4);return u;}
static bool close(float a,float b){return std::isfinite(a)&&std::isfinite(b)&&std::fabs(double(a)-double(b))<=EPS;}
// Independent callback recipes. Distinct nonlinear channels and asymmetric UVs.
// k: source, weight, mask, extra, beauty, blur, skin, hardlight.
static Color texture(int k,Pair uv,const std::array<float,36>&r){
  F32 s; float u=uv[0],v=uv[1]; Color c;
  if(k==0){
    for(int j=0;j<3;++j)c[j]=r[35]!=0.f?r[j]:s.add(r[j],s.mul(float(j+1)*.03125f,s.mul(u,v)));
    c[3]=r[3];
  } else if(k==1)c={r[4],r[5],r[6],r[7]};
  else if(k==2||k==3){int b=k==2?8:12;for(int j=0;j<4;++j)c[j]=r[b+j];}
  else if(k==4||k==6||k==7){
    int b=k==4?16:k==6?20:24;
    float x=s.add(r[b],s.add(s.mul(.1875f,s.mul(u,u)),s.mul(-.3125f,v)));
    if(r[b+1]!=0.f && (u<-.25f||u>1.25f))x=std::numeric_limits<float>::infinity();
    c={x,r[b+2],r[b+3],r[32]};
  } else c={r[28],r[29],r[30],s.add(r[31],s.mul(.0625f,s.mul(u,v)))};
  return c;
}
struct Group{int kind,a,b;std::string label()const{return std::to_string(kind)+"_m"+std::to_string(a)+"_e"+std::to_string(b);}};
static std::vector<Group> groups(){std::vector<Group> g{{0,15,15}};for(int a=0;a<16;++a)g.push_back({1,a,15});for(int a=0;a<16;++a)for(int b=0;b<16;++b)g.push_back({2,a,b});g.push_back({3,15,15});return g;}
static float mask(F32&s,const Color&c,int selector){
  // Explicit channel lists independently transcribed from the source macros.
  static const std::vector<std::vector<int>> channels={{0},{1},{2},{3},{0,1},{0,2},{0,3},{1,2},{1,3},{2,3},{0,1,2},{0,1,3},{0,2,3},{1,2,3},{0,1,2,3},{0}};
  auto &v=channels.at(selector);float x=s.ck(c[v[0]]);
  for(size_t j=1;j<v.size();++j)x=s.add(x,s.ck(c[v[j]]));
  return v.size()==1?x:std::min(1.f,std::max(0.f,x));
}
static float dot(F32&s,const Color&c,Color k){float x=s.mul(k[0],c[0]);x=s.add(x,s.mul(k[1],c[1]));return s.add(x,s.mul(k[2],c[2]));}
static float mix(F32&s,float a,float b,float t){float left=s.mul(a,s.sub(1.f,t));return s.add(left,s.mul(b,t));}
struct Expected{Color rgba;bool valid,bypass;float p;std::array<Pair,8> uv;std::array<Color,8> samples;};
static Expected oracle(const Group&g,const std::array<float,36>&r,Pair uv,const Color&actual_source){
  F32 s;s.ck(uv[0]);s.ck(uv[1]); Expected e{};for(auto &at:e.uv)at=uv;
  e.samples[0]=actual_source;Color src=actual_source; // Actual same-backend input for copy-bit checks.
  if(g.kind==3){
    e.uv[6]={s.ck(src[2]),s.ck(src[0])};e.samples[6]=texture(6,e.uv[6],r);float sk=s.ck(e.samples[6][0]);
    e.rgba={sk,0.f,0.f,1.f};e.bypass=!(sk>0.f);e.p=sk;
    if(sk>0.f){float y=s.ck(src[3]);e.samples[5]=texture(5,uv,r);float by=s.ck(e.samples[5][3]);float q=s.sub(1.f,by);float ref=s.sub(s.add(y,s.mul(2.f,q)),1.f);ref=std::min(1.f,std::max(0.f,ref));ref=s.mul(s.add(ref,y),.5f);e.uv[7]={ref,.5f};e.samples[7]=texture(7,e.uv[7],r);e.rgba[1]=s.sub(1.f,s.ck(e.samples[7][0]));}
  }else{
    for(float f:src)s.ck(f);
    float mw=1.f,ew=1.f;
    if(g.kind>=1){e.samples[2]=texture(2,uv,r);mw=mask(s,e.samples[2],g.a);}
    if(g.kind==2){e.samples[3]=texture(3,uv,r);ew=mask(s,e.samples[3],g.b);}
    e.samples[1]=texture(1,uv,r);float p=s.mul(s.ck(e.samples[1][0]),s.ck(r[33]));
    if(g.kind>=1)p=s.mul(p,mw);if(g.kind==2)p=s.mul(p,ew);
    e.p=p;e.bypass=!(p>0.f);e.rgba=src;
    if(p>0.f){float dog=s.ck(e.samples[1][1]);float y=dot(s,src,{.299f,.587f,.114f,0.f});float u=dot(s,src,{-.169f,-.331f,.5f,0.f});float v=dot(s,src,{.5f,-.419f,-.081f,0.f});e.uv[4]={y,.5f};e.samples[4]=texture(4,e.uv[4],r);float y1=mix(s,y,s.ck(e.samples[4][0]),dog);float y2=mix(s,y,y1,p);Color yuv{y2,u,v,0.f};e.rgba={dot(s,yuv,{1.f,-.00093f,1.401687f,0.f}),dot(s,yuv,{1.f,-.3437f,-.71417f,0.f}),dot(s,yuv,{1.f,1.77216f,.00099f,0.f}),src[3]};}
  }
  e.valid=s.valid;return e;
}
static std::vector<std::array<float,36>> rows(){
  std::mt19937 rng(114);std::uniform_real_distribution<float>d(-.5f,1.5f);
  std::vector<std::array<float,36>> out(N);
  for(int n=0;n<N;++n){auto&r=out[n];for(auto&f:r)f=d(rng);r[6]=r[7]=r[18]=r[19]=r[22]=r[23]=r[26]=r[27]=r[28]=r[29]=r[30]=r[32]=std::numeric_limits<float>::infinity();r[17]=r[21]=r[25]=0.f;r[33]=d(rng)*2.f;r[34]=0.f;r[35]=0.f;}
  // Eight boundary rows run for every selector pair, plus 25 dedicated rows.
  for(int n=0;n<33;++n){auto&r=out[n];r={};r[0]=.2f;r[1]=.45f;r[2]=.8f;r[3]=(n&1)?-0.f:1.f;r[4]=.75f;r[5]=.6f;r[8]=1.75f;r[9]=-.25f;r[10]=.375f;r[11]=.125f;r[12]=-.75f;r[13]=1.5f;r[14]=.25f;r[15]=.625f;r[16]=.25f;r[20]=.5f;r[24]=.75f;r[31]=.3f;r[33]=1.25f;
    if(n==0){r[4]=0.f;r[0]=-0.f;r[1]=0.f;r[2]=-0.f;r[35]=1.f;r[5]=r[16]=std::numeric_limits<float>::infinity();}
    if(n==1)r[4]=-std::numeric_limits<float>::denorm_min();
    if(n==2)r[4]=std::numeric_limits<float>::denorm_min();
    if(n==3)r[33]=0.f;if(n==4)r[33]=-1.f;if(n==5)r[33]=3.f;
    if(n==6){r[4]=std::numeric_limits<float>::max();r[33]=2.f;}
    if(n==7){r[8]=0.f;r[5]=r[16]=std::numeric_limits<float>::infinity();}
    if(n==8)r[4]=std::nextafter(0.f,1.f);if(n==9)r[4]=std::nextafter(0.f,-1.f);
    if(n==10){r[0]=3.f;r[1]=-2.f;r[2]=4.f;}if(n==11)r[5]=0.f;if(n==12)r[5]=1.f;
    if(n==13)r[20]=-3.f;if(n==14){r[20]=-3.f;r[3]=std::numeric_limits<float>::infinity();r[31]=r[24]=std::numeric_limits<float>::infinity();}
    if(n==15)r[31]=std::numeric_limits<float>::infinity();if(n==16)r[24]=std::numeric_limits<float>::infinity();
    if(n==17){r[0]=8.f;r[1]=2.f;r[2]=3.f;r[17]=1.f;}if(n==18)r[16]=std::numeric_limits<float>::infinity();
    if(n==19)r[4]=std::numeric_limits<float>::infinity();if(n==20)r[8]=std::numeric_limits<float>::infinity();
    if(n==21)r[11]=std::numeric_limits<float>::infinity();if(n==22)r[5]=std::numeric_limits<float>::infinity();
    if(n==23){r[20]=-3.f;r[1]=std::numeric_limits<float>::infinity();}
    if(n==24){r[20]=.5f;r[1]=std::numeric_limits<float>::infinity();}
    if(n==25){r[0]=4.f;r[2]=-3.f;r[3]=4.f;r[25]=1.f;}if(n==26)r[33]=std::numeric_limits<float>::infinity();
    if(n==27)r[8]=std::numeric_limits<float>::max();if(n==28)r[12]=std::numeric_limits<float>::max();
    if(n==29)r[33]=-0.f;if(n==30){r[0]=-0.f;r[2]=0.f;r[35]=1.f;r[4]=-.5f;}
    if(n==31){r[20]=-.5f;r[3]=std::numeric_limits<float>::infinity();}if(n==32)r[31]=-.75f;
    r[6]=r[7]=r[18]=r[19]=r[22]=r[23]=r[26]=r[27]=r[28]=r[29]=r[30]=r[32]=std::numeric_limits<float>::infinity();
  }return out;
}
// Recover coordinates from the actual result IR, preserving every lexical Let.
// This observes callback calls without adding diagnostics to the consumer API.
class FindCall:public Internal::IRVisitor{
  std::string name;int arg;std::vector<std::pair<std::string,Expr>> scope;
  void visit(const Internal::Let*op)override{op->value.accept(this);scope.emplace_back(op->name,op->value);op->body.accept(this);scope.pop_back();}
  void visit(const Internal::Call*op)override{
    if(!found.defined()&&op->name==name){found=op->args.at(arg);for(auto i=scope.rbegin();i!=scope.rend();++i)found=Internal::Let::make(i->first,i->second,found);}
    Internal::IRVisitor::visit(op);
  }
public:Expr found;FindCall(std::string n,int a):name(std::move(n)),arg(a){}
};
// Scalarize device rounding externs after vectorization; arguments stay F64.
class ScalarF32RNECallExtern:public Internal::IRMutator{
  using Internal::IRMutator::visit;
  Expr visit(const Internal::Call*op)override{
    Expr e=Internal::IRMutator::visit(op);auto*c=e.as<Internal::Call>();
    if(!c||(c->name!="llvm.nvvm.d2f.rn"&&c->name!="convert_float_rte")||c->type.lanes()==1)return e;
    std::vector<Expr> result;
    for(int i=0;i<c->type.lanes();++i){std::vector<Expr> args;for(auto&a:c->args)args.push_back(a.type().lanes()==1?a:Internal::Shuffle::make_extract_element(a,i));result.push_back(Internal::Call::make(c->type.element_of(),c->name,args,c->call_type));}
    return Internal::Shuffle::make_concat(result);
  }
};
static void schedule(Func&f,Var x,const Target&t){
  if(t.has_gpu_feature()){Var xo,xi;f.gpu_tile(x,xo,xi,64,TailStrategy::GuardWithIf);}
  else f.vectorize(x,8,TailStrategy::GuardWithIf);
  f.add_custom_lowering_pass(new ScalarF32RNECallExtern);
}
static mc::RGBA recipe(int k,Expr u,Expr v,Expr n,Buffer<float>&data){
  using S=pixelmaster::graph::uv_remap::detail::Stage;S s;mc::RGBA c;auto r=[&](int j){return Expr(data(j,n));};
  if(k==0){for(int j=0;j<3;++j)c[j]=select(r(35)!=0.f,r(j),s.add(r(j),s.mul(float(j+1)*.03125f,s.mul(u,v))));c[3]=r(3);}
  else if(k==1)c={r(4),r(5),r(6),r(7)};
  else if(k==2||k==3){int b=k==2?8:12;for(int j=0;j<4;++j)c[j]=r(b+j);}
  else if(k==4||k==6||k==7){int b=k==4?16:k==6?20:24;Expr value=s.add(r(b),s.add(s.mul(.1875f,s.mul(u,u)),s.mul(-.3125f,v)));c={select(r(b+1)!=0.f&&(u<-.25f||u>1.25f),Expr(std::numeric_limits<float>::infinity()),value),r(b+2),r(b+3),r(32)};}
  else c={r(28),r(29),r(30),s.add(r(31),s.mul(.0625f,s.mul(u,v)))};
  for(auto &v:c)v=s.seal(v);return c;
}
static int run(const Group&g,int count,const Target&target,const std::string&dir){
  auto values=rows();Buffer<float> data(36,count),uvdata(2,count);
  std::mt19937 rng(4114);std::uniform_real_distribution<float> d(-.25f,1.25f);
  for(int n=0;n<count;++n){for(int j=0;j<36;++j)data(j,n)=values[n][j];uvdata(0,n)=d(rng);uvdata(1,n)=d(rng);}
  Var x("x"),c("c"),u("u"),v("v"),i("i");Expr n=x+3;
  std::array<Func,8> tex;std::array<mc::Sampler,8> callbacks;
  for(int k=0;k<8;++k){tex[k]=Func("moisture_sampler_"+std::to_string(k));
    // Float coordinates are represented by bits so Func dimensions remain Int32.
    auto color=recipe(k,reinterpret(Float(32),u),reinterpret(Float(32),v),i,data);
    tex[k](u,v,i)=Tuple(std::vector<Expr>(color.begin(),color.end()));
    callbacks[k]=[&,k](Expr a,Expr b){mc::RGBA out;for(int j=0;j<4;++j)out[j]=tex[k](reinterpret(Int(32),a),reinterpret(Int(32),b),n)[j];return out;};}
  mc::UV uv{uvdata(0,n),uvdata(1,n)};mc::Result result;
  if(g.kind==0)result=mc::process(callbacks[0],callbacks[1],callbacks[4],uv,data(33,n));
  else if(g.kind==1)result=mc::process_with_mask(callbacks[0],callbacks[1],callbacks[4],callbacks[2],uv,data(33,n),mc::Mask(g.a));
  else if(g.kind==2)result=mc::process_with_two_mask(callbacks[0],callbacks[1],callbacks[4],callbacks[2],callbacks[3],uv,data(33,n),mc::Mask(g.a),mc::Mask(g.b));
  else result=mc::weight_data(callbacks[0],callbacks[5],callbacks[6],callbacks[7],uv);
  std::vector<Expr> fields;for(auto z:result.rgba)fields.push_back(z);fields.push_back(cast<float>(result.valid));
  fields.push_back(uv[0]);fields.push_back(uv[1]);fields.push_back(data(33,n));
  std::array<bool,8> present{};
  for(int k=0;k<8;++k){mc::UV at;for(int q=0;q<2;++q){FindCall f(tex[k].name(),q);result.rgba[0].accept(&f);if(!f.found.defined())result.rgba[1].accept(&f);if(!f.found.defined())result.valid.accept(&f);present[k]=f.found.defined();at[q]=f.found.defined()?reinterpret(Float(32),f.found):Expr(0.f);}
    fields.push_back(at[0]);fields.push_back(at[1]);auto sample=present[k]?callbacks[k](at[0],at[1]):mc::RGBA{Expr(0.f),Expr(0.f),Expr(0.f),Expr(0.f)};for(auto z:sample)fields.push_back(z);
  }
  if(int(fields.size())!=FIELDS)throw std::runtime_error("field count");
  Func output("moisture_contract");output(x,c)=mux(c,fields);schedule(output,x,target);
  Buffer<float> actual(count,FIELDS);actual.set_min(-3,0);output.realize(actual,target);actual.copy_to_host();
  std::ofstream csv;if(!dir.empty()){csv.open(dir+"/"+g.label()+"_N"+std::to_string(count)+".csv");if(!csv)throw std::runtime_error("export directory must exist");csv<<"row,field,actual,actual_bits,oracle_valid,oracle,oracle_bits,checked\n";csv.precision(9);}
  int failures=0,invalid=0,copies=0;auto fail=[&](std::string why,int n){if(failures++<12)std::cerr<<g.label()<<" N"<<count<<" row "<<n<<" "<<why<<"\n";};
  for(int row=0;row<count;++row){int xx=row-3;auto get=[&](int f){return actual(xx,f);};Color source{};for(int j=0;j<4;++j)source[j]=get(10+j);Pair uv0{get(5),get(6)};Expected e=oracle(g,values[row],uv0,source);bool valid=get(4)==1.f;if(valid!=e.valid)fail("validity disagreement",row);if(!e.valid)++invalid;
    std::array<float,FIELDS> truth{};std::array<bool,FIELDS> compare{};for(int j=0;j<4;++j){truth[j]=e.rgba[j];compare[j]=e.valid;}truth[4]=e.valid?1.f:0.f;compare[4]=true;
    truth[5]=uvdata(0,row);truth[6]=uvdata(1,row);truth[7]=values[row][33];
    compare[5]=compare[6]=true;compare[7]=std::isfinite(truth[7]);
    // Independently check actual source sampler, then source-copy bits against its backend export.
    auto cpu_src=texture(0,uv0,values[row]);for(int j=0;j<4;++j)if(std::isfinite(cpu_src[j])&&!close(source[j],cpu_src[j]))fail("source sampler",row);
    if(g.kind!=3&&e.valid){if(bits(get(3))!=bits(source[3]))fail("source alpha bits",row);if(e.bypass){for(int j=0;j<4;++j)if(bits(get(j))!=bits(source[j]))fail("bypass bits",row);++copies;}}
    if(g.kind==3){if(bits(get(2))!=bits(0.f)||bits(get(3))!=bits(1.f))fail("WeightData constants",row);if(e.valid&&e.bypass&&bits(get(1))!=bits(0.f))fail("WeightData G zero",row);}
    for(int k=0;k<8;++k){bool selected=k==0||(g.kind==3?(k==6||(!e.bypass&&(k==5||k==7))):(k==1||(g.kind>=1&&k==2)||(g.kind==2&&k==3)||(!e.bypass&&k==4)));if(!selected||!e.valid)continue;
      int base=8+6*k;for(int q=0;q<2;++q){truth[base+q]=e.uv[k][q];compare[base+q]=true;}
      Pair at{get(base),get(base+1)};auto sample=texture(k,at,values[row]);for(int j=0;j<4;++j){truth[base+2+j]=sample[j];compare[base+2+j]=std::isfinite(sample[j]);}
    }
    for(int f=0;f<FIELDS;++f){if(compare[f]&&!close(get(f),truth[f]))fail("field "+std::to_string(f),row);if(csv)csv<<row<<','<<f<<','<<get(f)<<','<<bits(get(f))<<','<<e.valid<<','<<truth[f]<<','<<bits(truth[f])<<','<<compare[f]<<'\n';}
  }
  std::cout<<g.label()<<" N="<<count<<" invalid="<<invalid<<" bypass_bits="<<copies<<" failures="<<failures<<"\n";return failures;
}
static int guards(){
  auto good=[](Expr,Expr){return mc::RGBA{Expr(.2f),Expr(.4f),Expr(.6f),Expr(.8f)};};int caught=0,total=0;
  auto check=[&](auto f){++total;try{f();}catch(const std::invalid_argument&){++caught;}catch(...){}};
  for(int bad:{-1,16}){check([&]{mc::process_with_mask(good,good,good,good,{Expr(0.f),Expr(0.f)},Expr(0.f),mc::Mask(bad));});for(int a=0;a<16;++a)check([&]{mc::process_with_two_mask(good,good,good,good,good,{Expr(0.f),Expr(0.f)},Expr(0.f),mc::Mask(a),mc::Mask(bad));});}
  auto bad=[](Expr,Expr){return mc::RGBA{Expr(1),Expr(.4f),Expr(.6f),Expr(.8f)};};
  for(int kind=0;kind<4;++kind)check([&]{if(kind==0)mc::process(good,bad,good,{Expr(0.f),Expr(0.f)},Expr(0.f));if(kind==1)mc::process_with_mask(good,good,good,bad,{Expr(0.f),Expr(0.f)},Expr(0.f),mc::Mask::R);if(kind==2)mc::process_with_two_mask(good,good,good,good,bad,{Expr(0.f),Expr(0.f)},Expr(0.f),mc::Mask::R,mc::Mask::R);if(kind==3)mc::weight_data(good,good,bad,good,{Expr(0.f),Expr(0.f)});});
  check([&]{mc::process(good,good,good,{Expr(0.f),Expr(0.f)},Expr(1));});
  check([&]{mc::process(good,good,good,{Expr(0.f),Expr(0.f)},Internal::Cast::make(Float(32,4),Internal::Ramp::make(0,1,4)));});
  check([&]{mc::weight_data(good,{},good,good,{Expr(0.f),Expr(0.f)});});
  std::cout<<"guards="<<caught<<'/'<<total<<"\n";return caught==total?0:1;
}
int main(int argc,char**argv){
  if(argc<2){std::cerr<<"usage: contract cpu|cuda|opencl [group-index|-1] [existing-export-dir]\n";return 2;}
  std::string backend=argv[1],dir=argc>3?argv[3]:"";Target target=get_host_target();target.set_feature(Target::StrictFloat);
  if(backend=="cuda"){target.set_feature(Target::CUDA);target.set_feature(Target::CUDACapability86);}else if(backend=="opencl"){target.set_feature(Target::OpenCL);target.set_feature(Target::CLDoubles);}else if(backend!="cpu")return 2;
  int requested=argc>2?std::stoi(argv[2]):-1;auto gs=groups();int failures=0,calls=0;
  try{failures+=guards();}catch(const std::exception&e){std::cerr<<"guards exception "<<e.what()<<'\n';++failures;}
  for(size_t j=0;j<gs.size();++j)if(requested<0||requested==int(j)){
    for(int count:{8,N}){if(count==N&&!(j==0||j==1||j==16||j==17||j==273))continue;++calls;
      try{failures+=run(gs[j],count,target,dir);}catch(const Halide::Error&e){std::cerr<<gs[j].label()<<" N="<<count<<" Halide "<<e.what()<<'\n';++failures;}catch(const std::exception&e){std::cerr<<gs[j].label()<<" N="<<count<<" exception "<<e.what()<<'\n';++failures;}
    }
  }
  if(calls==0)++failures;std::cout<<"backend="<<backend<<" calls="<<calls<<" failures="<<failures<<"\n";return failures?1:0;
}
