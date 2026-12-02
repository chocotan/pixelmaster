#include "../generator/graph/bright_eye_normal_consumers.h"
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
namespace be=pixelmaster::graph::bright_eye_normal_consumers;
namespace sh=pixelmaster::graph::bright_eye_consumers_shared;
using Pair=std::array<float,2>;
using Color=std::array<float,4>;
constexpr int Fields=37;
constexpr float ABS=5e-5f;
using Row=std::array<float,Fields>;
// Independent host arithmetic: never calls the candidate helpers.
struct F32 {
 bool valid=true;
 float ck(float x){valid=valid&&std::isfinite(x);return x;}
 float add(float a,float b){volatile float x=a+b;return ck(x);}
 float sub(float a,float b){volatile float x=a-b;return ck(x);}
 float mul(float a,float b){volatile float x=a*b;return ck(x);}
 float div(float a,float b){valid=valid&&b!=0;volatile float x=a/(b!=0?b:1.f);return ck(x);}
 float mix(float a,float b,float t){return add(mul(a,sub(1.f,t)),mul(b,t));}
};
static void need(bool b,const std::string &s){if(!b)throw std::runtime_error(s);}
static uint32_t bits(float x){uint32_t b;std::memcpy(&b,&x,4);return b;}
static void near(float a,float b,const std::string &s){need(std::isfinite(a)&&std::isfinite(b)&&std::fabs(a-b)<=ABS,s+" absolute F32 error");}
struct Group {
 int variant,selector;
 std::string name() const{return std::string(variant==0?"normal":variant==1?"extra":"saturation")+"_s"+std::to_string(selector);}
};
// Sampler IDs: source, eye, LUT, extra, pupil. Each component has an own
// Stage/validity scope; unused numeric components cannot poison the consumer.
struct Sample {Color rgba;std::array<bool,4> valid;};
static Sample host_sample(int id,Pair uv,const Row &r){
 Sample out;
 for(int c=0;c<4;++c){
  F32 s;float v;
  if(id==0){
   bool center=uv[0]==r[0]&&uv[1]==r[1];
   if(c==3)v=s.ck(center?r[16]:r[36]);
   else if(center)v=s.ck(r[13+c]);
   else v=s.add(s.ck(r[13+c]),s.add(s.mul(float(c+1)*.03125f,s.sub(uv[0],r[0])),s.mul(float(c+2)*.015625f,s.sub(uv[1],r[1]))));
  }else if(id==1||id==3||id==4){
   int base=id==1?17:id==3?21:29,anchor=id==3?4:2;
   if(uv[0]==r[anchor]&&uv[1]==r[anchor+1])v=s.ck(r[base+c]);
   else v=s.add(s.ck(r[base+c]),s.add(s.mul(float(c+1)*.03125f,s.sub(uv[0],r[anchor])),s.mul(float(c+2)*.0625f,s.sub(uv[1],r[anchor+1]))));
  }else {
   float x=s.ck(uv[0]),y=s.ck(uv[1]);
   v=s.add(s.ck(r[25+c]),s.add(s.mul(float(c+1)*.15625f,x),s.add(s.mul(float(c+2)*.0625f,s.mul(x,x)),s.mul(float(c+1)*.03125f,y))));
  }
  out.rgba[c]=v;out.valid[c]=s.valid;
 }
 return out;
}
struct Trace {int id;Pair uv;Sample sample;unsigned used;bool active;};
struct Expected {Color rgba;bool valid,active;std::vector<Trace> traces;};
static unsigned mask_bits(int selector){static const unsigned m[16]={1,1,2,4,8,3,5,9,6,10,12,7,11,13,14,15};return m[selector];}
static Expected oracle(const Row &r,const Group &g){
 F32 root;Pair srcuv{root.ck(r[0]),root.ck(r[1])},maskuv{root.ck(r[2]),root.ck(r[3])};
 std::vector<Trace> traces;
 auto sample=[&](int id,Pair uv,unsigned used,bool active){
  Sample out=host_sample(id,uv,r);traces.push_back({id,uv,out,used,active});return out.rgba;
 };
 Color src=sample(0,srcuv,15,true);for(float v:src)root.ck(v);
 Color eye_sample=sample(1,maskuv,1,true);float eye=root.ck(eye_sample[0]);
 Color pupil{};if(g.variant==2)pupil=sample(4,maskuv,0,true);
 bool eye_gate=eye>.05f;F32 extra_math;float extra=1.f;
 if(g.variant==1){
  Pair extra_uv{extra_math.ck(r[4]),extra_math.ck(r[5])};unsigned selected=mask_bits(g.selector);
  Color color=sample(3,extra_uv,selected,eye_gate);int channels=0;
  for(int c=0;c<4;++c)if(selected&(1u<<c)){float v=extra_math.ck(color[c]);extra=channels++?extra_math.add(extra,v):v;}
  if(channels>1)extra=extra_math.ck(std::clamp(extra,0.f,1.f));
 }
 bool active=eye_gate&&(g.variant!=1||extra>0.f);
 F32 s;Color lut{};
 for(int c=0;c<3;++c)lut[c]=s.ck(sample(2,{src[c],.5f},1u<<c,active)[c]);
 float gray=s.add(s.add(s.mul(src[0],.298912f),s.mul(src[1],.586611f)),s.mul(src[2],.114478f));
 Color res=src;for(int c=0;c<3;++c)res[c]=s.mix(src[c],lut[c],gray);
 float sharp_alpha=s.ck(r[7]);bool sharp_gate=sharp_alpha>0.f;
 F32 sharp;float dx=sharp.ck(r[10]),dy=sharp.ck(r[11]);
 // Literal source vector additions, including the orthogonal cardinal +0.
 float ndx=sharp.ck(-dx),ndy=sharp.ck(-dy);
 std::array<Pair,8> coords{{{sharp.add(srcuv[0],ndx),sharp.add(srcuv[1],0.f)},
  {sharp.add(srcuv[0],dx),sharp.add(srcuv[1],0.f)},
  {sharp.add(srcuv[0],0.f),sharp.add(srcuv[1],ndy)},
  {sharp.add(srcuv[0],0.f),sharp.add(srcuv[1],dy)},
  {sharp.add(srcuv[0],dx),sharp.add(srcuv[1],dy)},
  {sharp.add(srcuv[0],ndx),sharp.add(srcuv[1],ndy)},
  {sharp.add(srcuv[0],ndx),sharp.add(srcuv[1],dy)},
  {sharp.add(srcuv[0],dx),sharp.add(srcuv[1],ndy)}}};
 std::array<Color,8> neighbors;
 for(int k=0;k<8;++k){for(float v:coords[k])sharp.ck(v);neighbors[k]=sample(0,coords[k],7,active&&sharp_gate);}
 float threshold=sharp.ck(r[8]),factor=sharp.ck(r[9]);Color sharpened{};
 for(int c=0;c<3;++c){
  float blur=sharp.mul(.25f,src[c]);
  for(int k=0;k<8;++k)blur=sharp.add(blur,sharp.mul(k<4?.125f:.0625f,sharp.ck(neighbors[k][c])));
  float d=sharp.sub(src[c],blur),neg=sharp.ck(std::max(sharp.sub(sharp.ck(-d),threshold),0.f)),pos=sharp.ck(std::max(sharp.sub(d,threshold),0.f));
  sharpened[c]=sharp.ck(std::clamp(sharp.add(res[c],sharp.mul(factor,sharp.sub(pos,neg))),0.f,1.f));
 }
 float weight=g.variant==1?sharp.mul(sharp.mul(sharp_alpha,extra),eye):sharp.mul(sharp_alpha,eye);
 Color mixed=res;for(int c=0;c<3;++c)mixed[c]=sharp.mix(res[c],sharpened[c],weight);
 if(sharp_gate){res=mixed;s.valid=s.valid&&sharp.valid;}
 float alpha=s.ck(r[6]);weight=g.variant==1?s.mul(s.mul(alpha,extra),eye):s.mul(alpha,eye);
 for(int c=0;c<3;++c)res[c]=s.mix(src[c],res[c],weight);
 if(g.variant==2){
  float t=res[2]<=res[1]?1.f:0.f;
  const Color a{res[2],res[1],-1.f,2.f/3.f},b{res[1],res[2],0.f,-1.f/3.f};Color p,q;
  for(int k=0;k<4;++k)p[k]=s.mix(a[k],b[k],t);
  t=p[0]<=res[0]?1.f:0.f;const Color qa{p[0],p[1],p[3],res[0]},qb{res[0],p[1],p[2],p[0]};
  for(int k=0;k<4;++k)q[k]=s.mix(qa[k],qb[k],t);
  float d=s.sub(q[0],s.ck(std::min(q[3],q[1])));
  float h=s.ck(std::fabs(s.add(q[2],s.div(s.sub(q[3],q[1]),s.add(s.mul(6.f,d),1.e-10f)))));
  float sat=s.div(d,s.add(q[0],1.e-10f));sat=s.ck(std::clamp(s.mul(sat,s.ck(r[12])),0.f,1.f));
  const float offsets[3]={0.f,4.f,2.f};Color adjusted{};
  for(int c=0;c<3;++c){
   float x=s.add(s.mul(h,6.f),offsets[c]);float mod=s.sub(x,s.mul(6.f,s.ck(std::floor(s.div(x,6.f)))));
   float rgb=s.ck(std::clamp(s.sub(s.ck(std::fabs(s.sub(mod,3.f))),1.f),0.f,1.f));
   adjusted[c]=s.mul(q[0],s.mix(1.f,rgb,sat));
  }
  float pupil_r=s.ck(pupil[0]);weight=s.mul(eye,pupil_r);
  for(int c=0;c<3;++c)res[c]=s.mix(src[c],adjusted[c],weight);
  traces[2].used=active?1:0;
 }
 bool valid=root.valid&&(!eye_gate||extra_math.valid)&&(!active||s.valid);
 if(!active)res=src;res[3]=src[3];return {res,valid,active,traces};
}
static std::vector<Row> rows(const Group &g,int count){
 std::mt19937 rng(118);std::uniform_real_distribution<float> u(0.f,1.f);std::vector<Row> out(count);
 for(int n=0;n<count;++n){
  auto &r=out[n];r[0]=-.125f+1.25f*u(rng);r[1]=1.25f*u(rng);r[2]=u(rng);r[3]=u(rng);r[4]=u(rng);r[5]=u(rng);
  r[6]=-.3f+1.8f*u(rng);r[7]=-.1f+.9f*u(rng);r[8]=-.02f+.08f*u(rng);r[9]=-1.f+3.f*u(rng);r[10]=.03125f;r[11]=.0625f;r[12]=-.2f+2.f*u(rng);
  for(int c=0;c<4;++c){r[13+c]=-.15f+1.4f*u(rng);r[17+c]=u(rng);r[21+c]=-.25f+u(rng);r[25+c]=.01f+float(c)*.07f;r[29+c]=-.2f+1.5f*u(rng);}
  r[33]=float(n);r[34]=-0.f;r[35]=1.f;r[36]=-.5f;
  int b=count<=9?n:(n>=4096?n-4096:-1);
  if(b>=0){
   r[17]=.7f;r[7]=.6f;r[6]=.8f;r[21]=.11f;r[22]=.23f;r[23]=.37f;r[24]=.49f;
   float inf=std::numeric_limits<float>::infinity(),huge=std::numeric_limits<float>::max();
   switch(b){
    case 0:r[17]=0.f;r[6]=inf;r[7]=inf;r[10]=inf;r[12]=inf;if(g.variant==1)r[4]=inf;break;
    case 1:r[17]=.05f;break;
    case 2:r[17]=std::nextafter(.05f,0.f);break;
    case 3:r[17]=std::nextafter(.05f,1.f);break;
    case 4:r[7]=0.f;r[8]=inf;r[9]=inf;r[10]=inf;r[21]=1.2f;r[22]=-.1f;r[23]=.7f;r[24]=-.3f;break;
    case 5:r[7]=1.e-7f;break;
    case 6:r[7]=-1.e-7f;r[8]=inf;r[11]=inf;break;
    case 7:for(int c=0;c<4;++c)r[21+c]=0.f;break;
    case 8:for(int c=0;c<4;++c)r[21+c]=1.e-7f;break;
    case 9:for(int c=0;c<4;++c)r[21+c]=-1.e-7f;r[6]=inf;break;
    case 10:r[13]=r[14]=r[15]=.4f;r[6]=0.f;break;
    case 11:r[13]=.7f;r[14]=r[15]=.2f;r[6]=0.f;break;
    case 12:r[14]=.7f;r[13]=r[15]=.2f;r[6]=0.f;break;
    case 13:r[15]=.7f;r[13]=r[14]=.2f;r[6]=0.f;break;
    case 14:r[13]=-.1f;r[14]=-.2f;r[15]=-.3f;r[6]=0.f;break;
    case 15:r[13]=2.f;r[14]=1.4f;r[15]=.9f;break;
    case 16:r[17]=1.5f;r[6]=-1.f;break;
    case 17:r[18]=inf;r[19]=inf;r[20]=inf;r[28]=inf;r[30]=inf;r[31]=inf;r[32]=inf;r[36]=inf;break;
    case 18:r[6]=inf;break;
    case 19:r[7]=inf;break;
    case 20:r[8]=inf;break;
    case 21:r[10]=inf;break;
    case 22:r[12]=inf;break;
    case 23:r[16]=inf;break;
    case 24:r[17]=std::numeric_limits<float>::quiet_NaN();break;
    case 25:r[6]=huge;r[17]=2.f;break;
    case 26:r[8]=-huge;r[9]=huge;break;
    case 27:r[13]=huge;break;
    case 28:r[0]=inf;break;
    case 29:r[29]=inf;break;
    case 30:r[13]=-0.f;r[14]=0.f;r[15]=0.f;r[16]=-0.f;r[6]=0.f;break;
    case 31:r[13]=r[14]=r[15]=0.f;r[6]=0.f;r[7]=0.f;break;
    case 32:for(int c=0;c<4;++c)r[21+c]=huge;break;
   }
   // For single-component modes, poison all unselected channels independently.
   if(g.variant==1&&b==17){unsigned selected=mask_bits(g.selector);for(int c=0;c<4;++c)if(!(selected&(1u<<c)))r[21+c]=inf;}
  }
 }
 return out;
}
static Row base_row(int stamp){
 Row r{};
 r[0]=.25f;r[1]=.75f;r[2]=.5f;r[3]=.5f;r[4]=.125f;r[5]=.625f;
 r[6]=.8f;r[7]=.6f;r[8]=.02f;r[9]=.5f;r[10]=.03125f;r[11]=.0625f;r[12]=1.2f;
 r[13]=.3f;r[14]=.4f;r[15]=.5f;r[16]=.6f;r[17]=.7f;r[18]=.1f;r[19]=.2f;r[20]=.3f;
 r[21]=.5f;r[22]=.2f;r[23]=.3f;r[24]=.4f;r[25]=.1f;r[26]=.2f;r[27]=.3f;r[28]=.4f;
 r[29]=.2f;r[30]=.3f;r[31]=.4f;r[32]=.5f;r[33]=float(stamp);r[34]=-0.f;r[35]=1.f;r[36]=-.5f;
 return r;
}
// N01: the four strict-zero gate values around sharp alpha.
static std::vector<Row> sharp_zero_pack(){
 const float vals[4]={0.f,-0.f,std::nextafter(0.f,1.f),std::nextafter(0.f,-1.f)};
 std::vector<Row> out;
 for(int i=0;i<4;++i){
  Row r=base_row(60+i);r[7]=vals[i];r[8]=std::numeric_limits<float>::infinity();out.push_back(r);
 }
 return out;
}
// N01: one selected channel carries the adjacent value; other selected channels stay zero.
static std::vector<Row> extra_zero_pack(int selector){
 const unsigned m=mask_bits(selector);int first=0;for(int c=0;c<4;++c)if(m&(1u<<c)){first=c;break;}
 const float vals[4]={0.f,-0.f,std::nextafter(0.f,1.f),std::nextafter(0.f,-1.f)};
 std::vector<Row> out;
 for(int i=0;i<4;++i){
  Row r=base_row(70+i);r[6]=std::numeric_limits<float>::infinity();
  for(int c=0;c<4;++c)r[21+c]=0.f;r[21+first]=vals[i];out.push_back(r);
 }
 return out;
}
// N02: unequal RGBA basis, unselected poison, selected poison, multi sum before clamp.
static std::vector<Row> selector_pack(int selector){
 const unsigned m=mask_bits(selector);std::vector<int> sel,unsel;
 for(int c=0;c<4;++c)((m&(1u<<c))?sel:unsel).push_back(c);
 const float inf=std::numeric_limits<float>::infinity(),huge=std::numeric_limits<float>::max(),nan=std::numeric_limits<float>::quiet_NaN();
 std::vector<Row> out;auto push=[&](Row r){out.push_back(r);};
 {Row r=base_row(80);r[21]=.11f;r[22]=.23f;r[23]=.37f;r[24]=.49f;push(r);}
 {Row r=base_row(81);for(int c:unsel)r[21+c]=inf;for(int c:sel)r[21+c]=.1f+.07f*float(c);push(r);}
 {Row r=base_row(82);for(int c:unsel)r[21+c]=nan;for(int c:sel)r[21+c]=.1f+.07f*float(c);push(r);}
 for(int c:unsel){Row r=base_row(83+c);for(int d:sel)r[21+d]=.2f+.05f*float(d);r[21+c]=inf;push(r);}
 for(int c:unsel){Row r=base_row(87+c);for(int d:sel)r[21+d]=.2f+.05f*float(d);r[21+c]=nan;push(r);}
 {Row r=base_row(91);for(int c:sel)r[21+c]=.2f+.05f*float(c);r[21+sel[0]]=inf;push(r);}
 {Row r=base_row(92);for(int c:sel)r[21+c]=.2f+.05f*float(c);r[21+sel[0]]=nan;push(r);}
 for(int c:sel){Row r=base_row(93+c);for(int d:sel)r[21+d]=.2f;r[21+c]=inf;push(r);}
 for(int c:sel){Row r=base_row(97+c);for(int d:sel)r[21+d]=.2f;r[21+c]=nan;push(r);}
 if(sel.size()>1){
  {Row r=base_row(101);for(int c:sel)r[21+c]=huge;push(r);}
  {Row r=base_row(102);for(int c:sel)r[21+c]=0.f;push(r);}
  {Row r=base_row(103);for(int c:sel)r[21+c]=0.f;r[21+sel[0]]=-.75f;push(r);}
  {Row r=base_row(104);for(int c:sel)r[21+c]=0.f;r[21+sel[0]]=1.5f;push(r);}
  {Row r=base_row(105);for(int c:sel)r[21+c]=0.f;r[21+sel[0]]=.75f;r[21+sel[1]]=.75f;push(r);}
  {Row r=base_row(106);for(int c:sel)r[21+c]=0.f;r[21+sel[0]]=-.25f;r[21+sel[1]]=-.5f;push(r);}
  {Row r=base_row(107);for(int c:sel)r[21+c]=0.f;
   if(sel.size()>=3){r[21+sel[0]]=huge;r[21+sel[1]]=-huge;r[21+sel[2]]=1.f;}
   else {r[21+sel[0]]=huge;r[21+sel[1]]=-huge;}push(r);}
  {Row r=base_row(108);for(int c:sel)r[21+c]=0.f;r[21+sel[0]]=-0.f;r[21+sel[1]]=0.f;push(r);}
 }else{
  {Row r=base_row(109);r[21+sel[0]]=1.5f;push(r);}
  {Row r=base_row(110);r[21+sel[0]]=-.5f;push(r);}
  {Row r=base_row(111);r[21+sel[0]]=0.f;push(r);}
  {Row r=base_row(112);r[21+sel[0]]=-0.f;push(r);}
  {Row r=base_row(113);r[21+sel[0]]=std::nextafter(0.f,1.f);push(r);}
  {Row r=base_row(114);r[21+sel[0]]=std::nextafter(0.f,-1.f);push(r);}
 }
 return out;
}
static Target target(const std::string &name){Target t=get_host_target();t.set_feature(Target::StrictFloat);if(name=="cuda"){t.set_feature(Target::CUDA);t.set_feature(Target::CUDACapability86);}else if(name=="opencl"){t.set_feature(Target::OpenCL);t.set_feature(Target::CLDoubles);}else need(name=="cpu","expected cpu|cuda|opencl");return t;}
static void schedule(Func &f,Var n,const Target &t){if(t.has_gpu_feature()){Var block,lane;f.gpu_tile(n,block,lane,8,TailStrategy::GuardWithIf);}else f.vectorize(n,8,TailStrategy::GuardWithIf);}
struct ExprSample {sh::RGBA rgba;std::array<Expr,4> valid;};
static ExprSample expression_sample(int id,Expr x,Expr y,const ImageParam &p,Var n){
 ExprSample out;
 for(int c=0;c<4;++c){
  sh::Stage s;Expr v;
  if(id==0){
   if(c==3)v=s.let(select(x==p(n,0)&&y==p(n,1),p(n,16),p(n,36)));
   else{
    Expr bias=s.let(p(n,13+c));Expr original_valid=s.valid;s.valid=cast<bool>(true);
    Expr calc=s.add(bias,s.add(s.mul(float(c+1)*.03125f,s.sub(x,p(n,0))),s.mul(float(c+2)*.015625f,s.sub(y,p(n,1)))));
    Expr center=x==p(n,0)&&y==p(n,1);s.valid=original_valid&&select(center,cast<bool>(true),s.valid);v=select(center,bias,calc);
   }
  }else if(id==1||id==3||id==4){
   int base=id==1?17:id==3?21:29,anchor=id==3?4:2;
   Expr bias=s.let(p(n,base+c)),original_valid=s.valid;s.valid=cast<bool>(true);
   Expr calc=s.add(bias,s.add(s.mul(float(c+1)*.03125f,s.sub(x,p(n,anchor))),s.mul(float(c+2)*.0625f,s.sub(y,p(n,anchor+1)))));
   Expr center=x==p(n,anchor)&&y==p(n,anchor+1);s.valid=original_valid&&select(center,cast<bool>(true),s.valid);v=select(center,bias,calc);
  }else {Expr xx=s.let(x),yy=s.let(y);v=s.add(s.let(p(n,25+c)),s.add(s.mul(float(c+1)*.15625f,xx),s.add(s.mul(float(c+2)*.0625f,s.mul(xx,xx)),s.mul(float(c+1)*.03125f,yy))));}
  out.rgba[c]=s.seal(v);out.valid[c]=s.seal(s.valid);
 }
 return out;
}
struct ExprTrace {int id;sh::UV uv;ExprSample sample;};
static be::Result invoke(const Group &g,const std::array<sh::Sampler,5> &samplers,sh::UV src,sh::UV mask,sh::UV extra,const be::Uniforms &u,sh::Stage *scope){
 if(g.variant==0)return be::normal(samplers[0],samplers[1],samplers[2],src,mask,u,scope);
 if(g.variant==1)return be::normal_extra(samplers[0],samplers[1],samplers[2],samplers[3],src,mask,extra,u,static_cast<sh::ExtraMask>(g.selector),scope);
 return be::pupil_saturation(samplers[0],samplers[1],samplers[2],samplers[4],src,mask,u,scope);
}
static void run(const Group &g,int count,const Target &t,const std::filesystem::path &dir,
                const std::vector<Row> *override_rows=nullptr,const std::string &tag=""){
 auto rr=override_rows?*override_rows:rows(g,count);need(int(rr.size())==count,"override row count");
 Buffer<float> input(count,Fields);for(int n=0;n<count;++n)for(int c=0;c<Fields;++c)input(n,c)=rr[n][c];
 ImageParam p(Float(32),2);p.set(input);Var n;sh::Stage scope;std::vector<ExprTrace> traces;std::array<sh::Sampler,5> samplers;
 for(int id=0;id<5;++id)samplers[id]=[&,id](Expr x,Expr y){auto sample=expression_sample(id,x,y,p,n);traces.push_back({id,{x,y},sample});return sample.rgba;};
 be::Uniforms u{p(n,6),p(n,7),p(n,8),p(n,9),p(n,10),p(n,11),p(n,12)};
 auto result=invoke(g,samplers,{p(n,0),p(n,1)},{p(n,2),p(n,3)},{p(n,4),p(n,5)},u,&scope);
 std::vector<Expr> values;for(int c=0;c<Fields;++c)values.push_back(p(n,c));
 for(auto v:result.rgba)values.push_back(v);values.push_back(cast<float>(result.valid));
 for(const auto &trace:traces){for(auto v:trace.uv)values.push_back(scope.seal(v));for(auto v:trace.sample.rgba)values.push_back(scope.seal(v));for(auto v:trace.sample.valid)values.push_back(cast<float>(scope.seal(v)));}
 Func f;f(n)=Tuple(values);schedule(f,n,t);Realization out=f.realize({count},t);for(size_t k=0;k<values.size();++k)out[k].copy_to_host();
 auto at=[&](int row,int field){Buffer<float> b=out[field];return b(row);};
 auto path=dir/(g.name()+(tag.empty()?"":"_"+tag)+"_N"+std::to_string(count)+".csv");std::ofstream csv(path);need(bool(csv),"open export");csv<<std::setprecision(9)<<"row";
 for(int c=0;c<Fields;++c)csv<<",input"<<c;csv<<",r,g,b,a,valid,oracle_valid,active";
 for(size_t i=0;i<traces.size();++i)for(const char *label:{"u","v","r","g","b","a","validR","validG","validB","validA","used","active"})csv<<",tap"<<i<<'_'<<label;csv<<'\n';
 int invalid=0,bypassed=0;
 for(int row=0;row<count;++row){
  Expected e=oracle(rr[row],g);bool actual=at(row,Fields+4)!=0.f;
  need(actual==e.valid,"selected validity row "+std::to_string(row));
  bool rejected=false;try{be::check_valid(actual);}catch(const std::domain_error&){rejected=true;}need(rejected==!e.valid,"host validity throw/no-effect distinction");
  for(int c=0;c<Fields;++c)need(bits(at(row,c))==bits(rr[row][c]),"backend independent input bits");
  need(traces.size()==e.traces.size(),"static trace count");
  if(e.valid){
   for(int c=0;c<4;++c)near(at(row,Fields+c),e.rgba[c],"RGBA row "+std::to_string(row));
   need(bits(at(row,Fields+3))==bits(at(row,16)),"source alpha vs backend INPUT");
   if(!e.active){++bypassed;for(int c=0;c<3;++c)need(bits(at(row,Fields+c))==bits(at(row,13+c)),"bypass RGB vs backend INPUT");}
   for(size_t i=0;i<traces.size();++i){const auto &tr=e.traces[i];need(traces[i].id==tr.id,"trace source order");
    if(!tr.active)continue;
    for(int c=0;c<2;++c)near(at(row,Fields+5+10*i+c),tr.uv[c],"selected sampler UV");
    for(int c=0;c<4;++c)if(tr.used&(1u<<c)){
     near(at(row,Fields+7+10*i+c),tr.sample.rgba[c],"selected sampler value");
     need((at(row,Fields+11+10*i+c)!=0.f)==tr.sample.valid[c],"own-scope callback validity");
    }
   }
  }else ++invalid;
  csv<<row;for(int c=0;c<Fields+5;++c)csv<<','<<at(row,c);csv<<','<<int(e.valid)<<','<<int(e.active);
  for(size_t i=0;i<traces.size();++i){for(int c=0;c<10;++c)csv<<','<<at(row,Fields+5+10*i+c);csv<<','<<e.traces[i].used<<','<<int(e.traces[i].active);}csv<<'\n';
 }
 need(bool(csv),"write export");std::cout<<g.name()<<" N="<<count<<" PASS invalid="<<invalid<<" bypass="<<bypassed<<'\n';
}
static void run_coordinates(const Target &t,const std::filesystem::path &dir){
 constexpr int N=8;
 const std::array<std::array<float,4>,N> in{{
  { 0.f, 0.f, 0.f, 0.f},{-0.f, 0.f, 0.f,-0.f},{ 0.f,-0.f,-0.f, 0.f},{-0.f,-0.f,-0.f,-0.f},
  { 0.f, 0.f,-0.f,-0.f},{-0.f, 0.f,-0.f, 0.f},{ 0.f,-0.f, 0.f,-0.f},{-0.f,-0.f, 0.f, 0.f}}};
 Buffer<float> input(N,4);for(int n=0;n<N;++n)for(int c=0;c<4;++c)input(n,c)=in[n][c];
 ImageParam p(Float(32),2);p.set(input);Var n;sh::Stage scope;
 auto coords=sh::sharp_coordinates(scope,{p(n,0),p(n,1)},p(n,2),p(n,3));
 std::vector<Expr> values;for(int c=0;c<4;++c)values.push_back(p(n,c));
 for(int k=0;k<8;++k)for(int c=0;c<2;++c)values.push_back(scope.seal(coords[k][c]));
 values.push_back(cast<float>(scope.seal(scope.valid)));
 Func f;f(n)=Tuple(values);schedule(f,n,t);Realization out=f.realize({N},t);for(size_t k=0;k<values.size();++k)out[k].copy_to_host();
 auto at=[&](int row,int field){Buffer<float> b=out[field];return b(row);};
 for(int row=0;row<N;++row){
  F32 e;float x=e.ck(in[row][0]),y=e.ck(in[row][1]),dx=e.ck(in[row][2]),dy=e.ck(in[row][3]);
  float ndx=e.ck(-dx),ndy=e.ck(-dy);
  const std::array<std::array<float,2>,8> want{{
   {e.add(x,ndx),e.add(y,0.f)},{e.add(x,dx),e.add(y,0.f)},
   {e.add(x,0.f),e.add(y,ndy)},{e.add(x,0.f),e.add(y,dy)},
   {e.add(x,dx),e.add(y,dy)},{e.add(x,ndx),e.add(y,ndy)},
   {e.add(x,ndx),e.add(y,dy)},{e.add(x,dx),e.add(y,ndy)}}};
  need(e.valid,"coordinate source-add oracle finite");
  for(int c=0;c<4;++c)need(bits(at(row,c))==bits(in[row][c]),"coordinate raw input bits");
  for(int k=0;k<8;++k)for(int c=0;c<2;++c)
   need(bits(at(row,4+2*k+c))==bits(want[k][c]),"coordinate source vector-add bits tap "+std::to_string(k)+" axis "+std::to_string(c));
  need(at(row,4+16)!=0.f,"coordinate stage validity");
 }
 auto path=dir/("coordinate_source_add_N8.csv");std::ofstream csv(path);need(bool(csv),"open coordinate export");csv<<std::setprecision(9)<<"row,u,v,dx,dy";
 for(int k=0;k<8;++k)for(int c=0;c<2;++c)csv<<",tap"<<k<<'_'<<(c?'y':'x');csv<<",valid\n";
 for(int row=0;row<N;++row){csv<<row;for(int c=0;c<4;++c)csv<<','<<at(row,c);for(int k=0;k<8;++k)for(int c=0;c<2;++c)csv<<','<<at(row,4+2*k+c);csv<<','<<at(row,20)<<'\n';}
 std::cout<<"coordinate_source_add N=8 PASS\n";
}
static void negative_types(const Group &g){
 sh::UV uv{Expr(.2f),Expr(.6f)};be::Uniforms u{Expr(.8f),Expr(.4f),Expr(.02f),Expr(1.f),Expr(.03f),Expr(.04f),Expr(1.2f)};
 sh::Sampler sample=[](Expr x,Expr y){return sh::RGBA{x,y,Expr(.3f),Expr(.4f)};};std::array<sh::Sampler,5> samplers;samplers.fill(sample);
 auto reject=[&](auto fn){bool rejected=false;try{fn();}catch(const Halide::Error&){rejected=true;}catch(const std::exception&){rejected=true;}need(rejected,"negative F32/API probe accepted");};
 Expr vec=Internal::Cast::make(Float(32,4),Internal::Ramp::make(Expr(0),Expr(1),4));
 for(Expr bad:{Expr(1),Expr(1.0),vec,Expr()}){
  for(int j=0;j<7;++j){auto v=u;std::array<Expr*,7> fields{&v.alpha,&v.sharp_alpha,&v.threshold,&v.factor,&v.dx,&v.dy,&v.sat_factor};*fields[j]=bad;reject([&]{invoke(g,samplers,uv,uv,uv,v,nullptr);});}
  for(int j=0;j<(g.variant==1?6:4);++j){auto a=uv,b=uv,c=uv;(j<2?a[j]:j<4?b[j-2]:c[j-4])=bad;reject([&]{invoke(g,samplers,a,b,c,u,nullptr);});}
  for(int id=0;id<5;++id){if((id==3&&g.variant!=1)||(id==4&&g.variant!=2))continue;
   for(int c=0;c<4;++c){auto ss=samplers;ss[id]=[&,c](Expr x,Expr y){sh::RGBA a{x,y,Expr(.3f),Expr(.4f)};a[c]=bad;return a;};reject([&]{invoke(g,ss,uv,uv,uv,u,nullptr);});}
  }
 }
 for(int id=0;id<5;++id){if((id==3&&g.variant!=1)||(id==4&&g.variant!=2))continue;auto ss=samplers;ss[id]={};reject([&]{invoke(g,ss,uv,uv,uv,u,nullptr);});}
 if(g.variant==1){Group bad=g;bad.selector=16;reject([&]{invoke(bad,samplers,uv,uv,uv,u,nullptr);});}
 be::check_valid(true);reject([&]{be::check_valid(false);});
}
int main(int argc,char **argv){
 if(argc!=3){std::cerr<<"usage: normal_contract cpu|cuda|opencl export-directory\n";return 2;}int failed=0;
 try{
  Target t=target(argv[1]);std::filesystem::path dir=argv[2];std::filesystem::create_directories(dir);
  std::vector<Group> groups{{0,0},{2,0}};for(int i=0;i<16;++i)groups.push_back({1,i});
  for(const auto &g:groups){
   try{negative_types(g);}catch(const Halide::Error&e){std::cerr<<g.name()<<" negative Halide: "<<e.what()<<'\n';++failed;}catch(const std::exception&e){std::cerr<<g.name()<<" negative: "<<e.what()<<'\n';++failed;}
   for(int count:(g.variant==1&&g.selector>0?std::vector<int>{8}:std::vector<int>{7,8,9,4129})){
    try{run(g,count,t,dir);}catch(const Halide::Error&e){std::cerr<<g.name()<<" N="<<count<<" Halide: "<<e.what()<<'\n';++failed;}catch(const std::exception&e){std::cerr<<g.name()<<" N="<<count<<": "<<e.what()<<'\n';++failed;}
   }
  }
  for(int v=0;v<3;++v){
    Group g{v,0};auto pack=sharp_zero_pack();
    try{run(g,int(pack.size()),t,dir,&pack,"sharpzero");}catch(const Halide::Error&e){std::cerr<<g.name()<<" sharpzero Halide: "<<e.what()<<'\n';++failed;}catch(const std::exception&e){std::cerr<<g.name()<<" sharpzero: "<<e.what()<<'\n';++failed;}
  }
  for(int sel=0;sel<16;++sel){
    Group g{1,sel};
    {auto pack=extra_zero_pack(sel);try{run(g,int(pack.size()),t,dir,&pack,"extrazero");}catch(const Halide::Error&e){std::cerr<<g.name()<<" extrazero Halide: "<<e.what()<<'\n';++failed;}catch(const std::exception&e){std::cerr<<g.name()<<" extrazero: "<<e.what()<<'\n';++failed;}}
    {auto pack=selector_pack(sel);try{run(g,int(pack.size()),t,dir,&pack,"selectors");}catch(const Halide::Error&e){std::cerr<<g.name()<<" selectors Halide: "<<e.what()<<'\n';++failed;}catch(const std::exception&e){std::cerr<<g.name()<<" selectors: "<<e.what()<<'\n';++failed;}}
  }
  try{run_coordinates(t,dir);}catch(const Halide::Error&e){std::cerr<<"coordinates Halide: "<<e.what()<<'\n';++failed;}catch(const std::exception&e){std::cerr<<"coordinates: "<<e.what()<<'\n';++failed;}
 }catch(const Halide::Error&e){std::cerr<<e.what()<<'\n';++failed;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';++failed;}
 return failed?1:0;
}
