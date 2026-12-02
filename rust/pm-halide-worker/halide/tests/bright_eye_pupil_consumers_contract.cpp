#include "../generator/graph/bright_eye_pupil_consumers.h"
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
namespace be=pixelmaster::graph::bright_eye_pupil_consumers;
namespace sh=pixelmaster::graph::bright_eye_consumers_shared;
using Pair=std::array<float,2>;
using Color=std::array<float,4>;
constexpr int Fields=56;
constexpr float ABS=5e-5f;
using Row=std::array<float,Fields>;
static void need(bool b,const std::string &s){if(!b)throw std::runtime_error(s);}
static uint32_t bits(float x){uint32_t b;std::memcpy(&b,&x,4);return b;}
static void near(float a,float b,const std::string &s){need(std::isfinite(a)&&std::isfinite(b)&&std::fabs(a-b)<=ABS,s+" absolute F32 error");}
// Independent scalar operations: no graph helper or expected output reuse.
struct F32 {
 bool valid=true;
 float ck(float x){valid=valid&&std::isfinite(x);return x;}
 float add(float a,float b){volatile float x=a+b;return ck(x);}
 float sub(float a,float b){volatile float x=a-b;return ck(x);}
 float mul(float a,float b){volatile float x=a*b;return ck(x);}
 float div(float a,float b){valid=valid&&b!=0;volatile float x=a/(b!=0?b:1.f);return ck(x);}
 float mix(float a,float b,float t){return add(mul(a,sub(1.f,t)),mul(b,t));}
};
struct Group {bool extra,screen;int selector;
 std::string name()const{return std::string(extra?"extra":"pupil")+"_screen"+std::to_string(screen)+"_s"+std::to_string(selector);}
};
static unsigned mask_bits(int s){static const unsigned m[16]={1,1,2,4,8,3,5,9,6,10,12,7,11,13,14,15};return m[s];}
static Buffer<float> make_atlas(){
 Buffer<float> b(512,512,4);
 for(int c=0;c<4;++c)for(int y=0;y<512;++y)for(int x=0;x<512;++x)
  b(x,y,c)=float((x*(c+3)+y*(c+7)+c*31)%607)/511.f-.08f;
 return b;
}
// IDs: source, eye, pupil, extra, white, other, highlight, high-mask, screen, atlas.
struct Sample {Color rgba;std::array<bool,4> valid;};
static Sample host_sample(int id,Pair uv,const Row&r,const Buffer<float>&atlas){
 Sample out;
 for(int c=0;c<4;++c){F32 s;float v;
  if(id==0){
   float base=s.ck(r[16+c]);
   if(c==3||(uv[0]==r[0]&&uv[1]==r[1]))v=base;
   else v=s.add(base,s.add(s.mul(float(c+1)*.03125f,s.sub(uv[0],r[0])),s.mul(float(c+2)*.015625f,s.sub(uv[1],r[1]))));
  }else if(id==4||id==5||id==6){
   float x=s.ck(uv[0]),y=s.ck(uv[1]);int base=id==4?32:id==5?36:40;
   v=s.add(s.ck(r[base+c]),s.add(s.mul(float(c+1)*.09375f,x),s.add(s.mul(float(c+2)*.03125f,s.mul(x,x)),s.mul(float(c+1)*.015625f,y))));
  }else if(id==9){
   float x=s.sub(s.mul(s.ck(uv[0]),512.f),.5f),y=s.sub(s.mul(s.ck(uv[1]),512.f),.5f);
   float safe_x=std::isfinite(x)?std::clamp(x,-1048576.f,1048576.f):0.f;
   float safe_y=std::isfinite(y)?std::clamp(y,-1048576.f,1048576.f):0.f;
   float fx=s.ck(float(std::floor(double(safe_x)))),fy=s.ck(float(std::floor(double(safe_y))));
   int ix=int(fx),iy=int(fy);float tx=s.sub(x,fx),ty=s.sub(y,fy);
   auto at=[&](int xx,int yy){return s.ck(atlas(std::clamp(xx,0,511),std::clamp(yy,0,511),c));};
   float lower=s.mix(at(ix,iy),at(ix+1,iy),tx),upper=s.mix(at(ix,iy+1),at(ix+1,iy+1),tx);
   v=s.add(s.mix(lower,upper,ty),s.ck(r[52+c]));
  }else{
   int base=id==1?20:id==2?24:id==3?28:id==7?44:48;
   int coordinate=id==3?4:2;
   v=s.add(s.ck(r[base+c]),s.add(s.mul(float(c+1)*.0625f,s.sub(uv[0],r[coordinate])),s.mul(float(c+2)*.03125f,s.sub(uv[1],r[coordinate+1]))));
  }
  out.valid[c]=s.valid;out.rgba[c]=s.valid?v:std::numeric_limits<float>::quiet_NaN();
 }
 return out;
}
struct Trace {int id;Pair uv;Sample sample;unsigned used;bool active;};
struct Expected {Color rgba;bool valid,active;std::vector<Trace> traces;};
static Expected oracle(const Row&r,const Group&g,const Buffer<float>&atlas){
 std::vector<Trace> traces;
 auto sample=[&](int id,Pair at,unsigned used,bool active){
  Sample out=host_sample(id,at,r,atlas);traces.push_back({id,at,out,used,active});return out.rgba;
 };
 F32 root;Pair uv{root.ck(r[0]),root.ck(r[1])},maskuv{root.ck(r[2]),root.ck(r[3])};
 Color src=sample(0,uv,15,true);for(float v:src)root.ck(v);
 Color eye=sample(1,maskuv,1,true);float er=root.ck(eye[0]);bool eye_gate=er>.05f;
 F32 ex;float extra=1.f;
 if(g.extra){
  Pair euv{ex.ck(r[4]),ex.ck(r[5])};unsigned mask=mask_bits(g.selector);
  Color col=sample(3,euv,mask,eye_gate);int count=0;
  for(int c=0;c<4;++c)if(mask&(1u<<c)){float v=ex.ck(col[c]);extra=count++?ex.add(extra,v):v;}
  if(count>1)extra=ex.ck(std::clamp(extra,0.f,1.f));
 }
 bool gate=eye_gate&&(!g.extra||extra>0.f);
 F32 s;Color pupil_mask=sample(2,maskuv,1,gate);float pupil=s.ck(pupil_mask[0]);
 float wa=s.ck(r[7]);F32 white_math;Color white=src;
 for(int c=0;c<3;++c)white[c]=white_math.ck(sample(4,{src[c],.5f},1u<<c,gate&&wa>0.f)[c]);
 for(int c=0;c<3;++c)white[c]=white_math.mix(src[c],white[c],wa);
 if(wa>0.f)s.valid=s.valid&&white_math.valid;else white=src;
 float oa=r[8],ha=r[9];
 if(pupil>0.f){s.ck(oa);if(!(oa>0.f))s.ck(ha);}
 bool active=pupil>0.f&&(oa>0.f||ha>0.f);F32 p;
 p.ck(oa);F32 other_math;Color other=src;
 for(int c=0;c<3;++c)other[c]=other_math.ck(sample(5,{src[c],.5f},1u<<c,gate&&active&&oa>0.f)[c]);
 float sa=other_math.ck(r[11]);F32 sharp;float dx=sharp.ck(r[14]),dy=sharp.ck(r[15]);
 std::array<Pair,8> coords{{{sharp.sub(uv[0],dx),sharp.add(uv[1],0.f)},{sharp.add(uv[0],dx),sharp.add(uv[1],0.f)},
  {sharp.add(uv[0],0.f),sharp.sub(uv[1],dy)},{sharp.add(uv[0],0.f),sharp.add(uv[1],dy)},
  {sharp.add(uv[0],dx),sharp.add(uv[1],dy)},{sharp.sub(uv[0],dx),sharp.sub(uv[1],dy)},
  {sharp.sub(uv[0],dx),sharp.add(uv[1],dy)},{sharp.add(uv[0],dx),sharp.sub(uv[1],dy)}}};
 std::array<Color,8> neighbors;
 for(int k=0;k<8;++k){for(float v:coords[k])sharp.ck(v);neighbors[k]=sample(0,coords[k],7,gate&&active&&oa>0.f&&sa>0.f);}
 float threshold=sharp.ck(r[12]),factor=sharp.ck(r[13]);Color sharpened{};
 for(int c=0;c<3;++c){
  float blur=sharp.mul(.25f,src[c]);
  for(int k=0;k<8;++k)blur=sharp.add(blur,sharp.mul(k<4?.125f:.0625f,sharp.ck(neighbors[k][c])));
  float d=sharp.sub(src[c],blur);
  float neg=sharp.ck(std::max(sharp.sub(sharp.ck(-d),threshold),0.f)),pos=sharp.ck(std::max(sharp.sub(d,threshold),0.f));
  sharpened[c]=sharp.ck(std::clamp(sharp.add(other[c],sharp.mul(factor,sharp.sub(pos,neg))),0.f,1.f));
  sharpened[c]=sharp.mix(other[c],sharpened[c],sa);
 }
 if(sa>0.f){other=sharpened;other_math.valid=other_math.valid&&sharp.valid;}
 for(int c=0;c<3;++c)other[c]=other_math.mix(src[c],other[c],oa);
 if(oa>0.f)p.valid=p.valid&&other_math.valid;else other=src;
 float high=p.ck(sample(7,maskuv,1,gate&&active)[0]);
 if(g.screen)high=p.mul(high,p.ck(sample(8,maskuv,1,gate&&active)[0]));else if(pupil<.5f)high=0.f;
 if(high>0.f)p.ck(ha);
 F32 highlight_math;highlight_math.ck(ha);Color highlight=src;
 for(int c=0;c<3;++c)highlight[c]=highlight_math.ck(sample(6,{src[c],.5f},1u<<c,gate&&active&&high>0.f&&ha>0.f)[c]);
 for(int c=0;c<3;++c)highlight[c]=highlight_math.ck(std::clamp(highlight_math.mix(src[c],highlight[c],ha),0.f,1.f));
 if(high>0.f&&ha>0.f)p.valid=p.valid&&highlight_math.valid;else highlight=src;
 Color pupil_color=src;for(int c=0;c<3;++c)pupil_color[c]=p.mix(other[c],highlight[c],high);
 float sat_alpha=p.ck(r[10]);F32 sat;
 for(int c=0;c<3;++c)sat.valid=sat.valid&&pupil_color[c]>=0.f&&pupil_color[c]<=1.f;
 float blue=sat.mul(pupil_color[2],63.f);
 float lo=sat.ck(float(std::floor(double(blue)))),hi=sat.ck(float(std::ceil(double(blue))));
 float ly=sat.ck(float(std::floor(double(sat.div(lo,8.f))))),hy=sat.ck(float(std::floor(double(sat.div(hi,8.f)))));
 float lx=sat.sub(lo,sat.mul(ly,8.f)),hx=sat.sub(hi,sat.mul(hy,8.f)),span=sat.sub(.125f,.001953125f);
 auto position=[&](float x,float y)->Pair{return {sat.add(sat.add(sat.mul(x,.125f),.0009765625f),sat.mul(span,pupil_color[0])),sat.add(sat.add(sat.mul(y,.125f),.0009765625f),sat.mul(span,pupil_color[1]))};};
 Pair low_uv=position(lx,ly),high_uv=position(hx,hy);
 Color low=sample(9,low_uv,7,gate&&active&&sat_alpha>0.f),upper=sample(9,high_uv,7,gate&&active&&sat_alpha>0.f);
 float fraction=sat.sub(blue,lo);Color saturated{};
 for(int c=0;c<3;++c){
  float a=sat.ck(low[c]),b=sat.ck(upper[c]);a=sat.ck(std::clamp(a,0.f,1.f));b=sat.ck(std::clamp(b,0.f,1.f));
  saturated[c]=sat.ck(std::clamp(sat.mix(a,b,fraction),0.f,1.f));
  saturated[c]=sat.mix(pupil_color[c],saturated[c],sat_alpha);
 }
 if(sat_alpha>0.f){pupil_color=saturated;p.valid=p.valid&&sat.valid;}
 if(active)s.valid=s.valid&&p.valid;else pupil_color=src;
 float weight=s.ck(r[6]);if(g.extra)weight=s.mul(weight,extra);weight=s.mul(weight,s.ck(eye[1]));
 // The eye G component is used only after both source gates pass.
 traces[1].used=gate?3:1;
 Color out=src;for(int c=0;c<3;++c)out[c]=s.mix(src[c],s.mix(white[c],pupil_color[c],pupil),weight);
 bool valid=root.valid&&(!eye_gate||ex.valid)&&(!gate||s.valid);
 if(!gate)out=src;out[3]=src[3];return {out,valid,gate,traces};
}
static std::vector<Row> rows(const Group&g,int count){
 std::mt19937 rng(11802);std::uniform_real_distribution<float> u(0.f,1.f);std::vector<Row> out(count);
 float inf=std::numeric_limits<float>::infinity(),huge=std::numeric_limits<float>::max();
 for(int n=0;n<count;++n){auto&r=out[n];
  for(int c=0;c<6;++c)r[c]=-.125f+1.25f*u(rng);
  r[6]=-.2f+1.4f*u(rng);r[7]=u(rng);r[8]=u(rng);r[9]=u(rng);r[10]=n%3?.7f:0.f;
  r[11]=n%4?.6f:0.f;r[12]=.015f;r[13]=1.4f;r[14]=.03125f;r[15]=.0625f;
  for(int c=0;c<4;++c){r[16+c]=.1f+.5f*u(rng);r[20+c]=.1f+.8f*u(rng);r[24+c]=u(rng);r[28+c]=-.15f+.7f*u(rng);r[32+c]=.02f+.02f*c;r[36+c]=.03f+.02f*c;r[40+c]=.1f+.015f*c;r[44+c]=-.1f+1.3f*u(rng);r[48+c]=.2f+.8f*u(rng);r[52+c]=0.f;}
  // Every large topology receives each boundary, and N=7/8/9 regenerate tails.
  int b=count<=9?n:n%128;
  if(b<80){r[20]=.7f;r[24]=.7f;r[8]=.6f;r[9]=.5f;r[10]=0.f;r[11]=.6f;r[44]=.6f;for(int c=0;c<4;++c)r[28+c]=.2f;
   switch(b){
    case 0:r[20]=0.f;r[6]=r[7]=r[8]=r[9]=r[10]=r[11]=r[14]=inf;break;
    case 1:r[20]=.05f;break;
    case 2:r[20]=std::nextafter(.05f,0.f);break;
    case 3:r[20]=std::nextafter(.05f,1.f);break;
    case 4:r[24]=0.f;r[8]=r[9]=r[10]=r[11]=inf;break;
    case 5:r[24]=std::nextafter(0.f,1.f);break;
    case 6:r[24]=std::nextafter(0.f,-1.f);r[8]=r[9]=inf;break;
    case 7:r[24]=.5f;break;
    case 8:r[24]=std::nextafter(.5f,0.f);break;
    case 9:r[24]=std::nextafter(.5f,1.f);break;
    case 10:r[9]=0.f;r[40]=inf;r[44]=1.4f;break;
    case 11:r[9]=std::nextafter(0.f,1.f);break;
    case 12:r[9]=std::nextafter(0.f,-1.f);break;
    case 13:r[8]=0.f;r[11]=r[12]=r[13]=r[14]=inf;break;
    case 14:r[8]=std::nextafter(0.f,1.f);break;
    case 15:r[8]=std::nextafter(0.f,-1.f);break;
    case 16:r[11]=0.f;r[12]=r[13]=r[14]=r[15]=inf;break;
    case 17:r[11]=std::nextafter(0.f,1.f);break;
    case 18:r[11]=std::nextafter(0.f,-1.f);r[12]=inf;break;
    case 19:r[10]=std::nextafter(0.f,1.f);break;
    case 20:r[10]=std::nextafter(0.f,-1.f);r[52]=inf;break;
    case 21:r[10]=.6f;break;
    case 22:for(int c=0;c<4;++c)r[28+c]=0.f;break;
    case 23:for(int c=0;c<4;++c)r[28+c]=std::nextafter(0.f,1.f);break;
    case 24:for(int c=0;c<4;++c)r[28+c]=std::nextafter(0.f,-1.f);r[6]=inf;break;
    case 25:r[16]=r[17]=r[18]=.4f;break;
    case 26:r[16]=r[17]=.6f;r[18]=.2f;break;
    case 27:r[16]=r[18]=.6f;r[17]=.2f;break;
    case 28:r[17]=r[18]=.6f;r[16]=.2f;break;
    case 29:r[44]=1.6f;break;
    case 30:r[44]=-.4f;break;
    case 31:r[6]=-0.f;r[19]=-0.f;break;
    case 32:r[7]=0.f;r[32]=r[33]=r[34]=inf;break;
    case 33:r[7]=std::nextafter(0.f,1.f);break;
    case 34:r[7]=std::nextafter(0.f,-1.f);r[32]=inf;break;
    case 35:r[22]=r[23]=r[25]=r[26]=r[27]=r[35]=r[39]=r[43]=r[45]=r[46]=r[47]=r[49]=r[50]=r[51]=r[55]=inf;break;
    case 36:r[6]=inf;break;
    case 37:r[7]=inf;break;
    case 38:r[8]=inf;break;
    case 39:r[9]=inf;break;
    case 40:r[10]=inf;break;
    case 41:r[11]=inf;break;
    case 42:r[12]=inf;break;
    case 43:r[13]=inf;break;
    case 44:r[14]=inf;break;
    case 45:r[44]=inf;break;
    case 46:r[48]=inf;break;
    case 47:r[10]=.7f;r[52]=inf;break;
    case 48:r[19]=inf;break;
    case 49:r[20]=std::numeric_limits<float>::quiet_NaN();break;
    case 50:r[21]=inf;break;
    case 51:r[6]=huge;r[21]=2.f;break;
    case 52:r[12]=-huge;r[13]=huge;break;
    case 53:r[16]=huge;break;
    case 54:r[0]=inf;break;
    case 55:r[2]=inf;break;
    case 56:r[4]=inf;break;
    case 57:r[24]=inf;break;
    case 58:r[44]=0.f;r[9]=inf;break;
    case 59:r[8]=r[9]=0.f;r[44]=r[10]=inf;break;
    case 60:r[16]=2.f;r[17]=1.3f;r[18]=-.1f;r[10]=0.f;break;
    case 61:for(int c=0;c<4;++c)r[28+c]=huge;break;
    case 62:r[9]=huge;r[40]=huge;break;
    case 63:r[10]=.7f;r[52]=huge;break;
    case 64:r[7]=0.f;r[8]=0.f;r[9]=.5f;r[44]=0.f;r[18]=-std::numeric_limits<float>::denorm_min();r[10]=.5f;break;
    case 65:r[7]=0.f;r[8]=0.f;r[9]=.5f;r[44]=0.f;r[18]=std::numeric_limits<float>::denorm_min();r[10]=.5f;break;
    case 66:r[18]=0.f;r[8]=0.f;r[44]=0.f;r[10]=.5f;break;
    case 67:r[18]=1.f;r[8]=0.f;r[44]=0.f;r[10]=.5f;break;
    case 68:r[16]=r[17]=r[18]=0.f;r[7]=r[8]=r[9]=0.f;break;
    case 69:r[24]=.3f;r[44]=inf;break;
    case 70:r[11]=0.f;r[14]=r[15]=inf;break;
    case 71:r[15]=inf;break;
   }
   if(b==35&&g.extra){unsigned used=mask_bits(g.selector);for(int c=0;c<4;++c)if(!(used&(1u<<c)))r[28+c]=inf;}
  }
 }
 return out;
}
struct SelectorFixture {Row row;std::string name;bool valid,active;};
static std::vector<SelectorFixture> selector_rows(const Group&g){
 need(g.extra,"selector pack requires extra topology");
 const Row seed=rows(g,8)[7];
 need(seed[20]>.05f&&seed[21]!=seed[20]&&seed[10]==0.f,"active selector seed, distinct eye G, saturation off");
 const unsigned selected=mask_bits(g.selector);int first=0,count=0;std::array<int,4> channels{};
 for(int c=0;c<4;++c)if(selected&(1u<<c))channels[count++]=c;first=channels[0];
 std::vector<SelectorFixture> out;
 auto add=[&](std::string name,Color extra,bool valid=true,bool active=true,bool alpha_inf=false){
  Row r=seed;for(int c=0;c<4;++c)r[28+c]=extra[c];
  if(alpha_inf)r[6]=std::numeric_limits<float>::infinity();
  out.push_back({r,std::move(name),valid,active});
 };
 const Color asymmetric{.0625f,.125f,.25f,.5f};
 add("asymmetric_all_sets",asymmetric);
 for(int c=0;c<4;++c){Color one{};one[c]=1.f;add(std::string("one_hot_")+"RGBA"[c],one,true,(selected&(1u<<c))!=0);}
 add("upper_clamp_or_unclamped_single",{1.25f,1.25f,1.25f,1.25f});
 add("negative_bypass",{-.25f,-.25f,-.25f,-.25f},true,false);
 const float tiny=std::numeric_limits<float>::denorm_min();
 const std::array<float,4> gates{0.f,-0.f,tiny,-tiny};
 const std::array<const char*,4> gate_names{"plus_zero","minus_zero","nextafter_zero_positive","nextafter_zero_negative"};
 for(bool alpha_inf:{false,true})for(int k=0;k<4;++k){Color extra{};extra[first]=gates[k];
  add(std::string(gate_names[k])+(alpha_inf?"_alpha_inf":""),extra,!(alpha_inf&&k==2),k==2,alpha_inf);
 }
 for(int c=0;c<4;++c)for(bool nan:{false,true}){Color extra=asymmetric;
  extra[c]=nan?std::numeric_limits<float>::quiet_NaN():std::numeric_limits<float>::infinity();
  const bool used=(selected&(1u<<c))!=0;
  add(std::string("RGBA").substr(c,1)+(nan?"_NaN":"_Inf")+(used?"_selected":"_unused"),extra,!used,!used);
 }
 const float huge=std::numeric_limits<float>::max();
 add("preclamp_sum_overflow",{huge,huge,huge,huge},count==1);
 // Zero outer alpha makes the output finite even if a selected sum overflowed before its clamp.
 out.back().row[6]=0.f;
 if(count>=3)for(bool positive:{false,true}){Color extra{};
  extra[channels[0]]=positive?-16777216.f:16777216.f;
  extra[channels[1]]=1.f;extra[channels[2]]=positive?16777216.f:-16777216.f;
  add(positive?"left_association_one":"left_association_zero",extra,true,positive);
 }
 need(out.size()==size_t(count>=3?26:24),"selector fixture count");return out;
}
static Target target(const std::string&name){Target t=get_host_target();t.set_feature(Target::StrictFloat);if(name=="cuda"){t.set_feature(Target::CUDA);t.set_feature(Target::CUDACapability86);}else if(name=="opencl"){t.set_feature(Target::OpenCL);t.set_feature(Target::CLDoubles);}else need(name=="cpu","expected cpu|cuda|opencl");return t;}
static void schedule(Func&f,Var n,const Target&t){if(t.has_gpu_feature()){Var block,lane;f.gpu_tile(n,block,lane,8,TailStrategy::GuardWithIf);}else f.vectorize(n,8,TailStrategy::GuardWithIf);}
// Callback operations have their own sealed, channel-local Stage. An unused
// overflowing channel cannot contaminate a selected channel or leave free Vars.
static sh::RGBA expression_sample(int id,Expr x,Expr y,const ImageParam&p,const ImageParam&a,Var n){
 sh::RGBA out;
 for(int c=0;c<4;++c){sh::Stage s;Expr v;
  if(id==0){Expr base=s.let(p(n,16+c));
   if(c==3)v=base;
   else{Expr old=s.valid;s.valid=cast<bool>(true);
    Expr calc=s.add(base,s.add(s.mul(float(c+1)*.03125f,s.sub(x,p(n,0))),s.mul(float(c+2)*.015625f,s.sub(y,p(n,1)))));
    Expr center=x==p(n,0)&&y==p(n,1);s.valid=old&&select(center,cast<bool>(true),s.valid);v=select(center,base,calc);
   }
  }else if(id==4||id==5||id==6){int base=id==4?32:id==5?36:40;Expr xx=s.let(x),yy=s.let(y);
   v=s.add(s.let(p(n,base+c)),s.add(s.mul(float(c+1)*.09375f,xx),s.add(s.mul(float(c+2)*.03125f,s.mul(xx,xx)),s.mul(float(c+1)*.015625f,yy))));
  }else if(id==9){
   Expr xx=s.sub(s.mul(s.let(x),512.f),.5f),yy=s.sub(s.mul(s.let(y),512.f),.5f);
   Expr safe_x=select(!is_nan(xx)&&!is_inf(xx),clamp(xx,-1048576.f,1048576.f),0.f),safe_y=select(!is_nan(yy)&&!is_inf(yy),clamp(yy,-1048576.f,1048576.f),0.f);
   Expr fx=s.let(cast<float>(floor(cast<double>(safe_x)))),fy=s.let(cast<float>(floor(cast<double>(safe_y))));
   Expr ix=cast<int>(fx),iy=cast<int>(fy),tx=s.sub(xx,fx),ty=s.sub(yy,fy);
   auto at=[&](Expr ax,Expr ay){return s.let(a(clamp(ax,0,511),clamp(ay,0,511),c));};
   Expr lower=sh::mix(s,at(ix,iy),at(ix+1,iy),tx),upper=sh::mix(s,at(ix,iy+1),at(ix+1,iy+1),tx);
   v=s.add(sh::mix(s,lower,upper,ty),s.let(p(n,52+c)));
  }else{int base=id==1?20:id==2?24:id==3?28:id==7?44:48,coordinate=id==3?4:2;
   v=s.add(s.let(p(n,base+c)),s.add(s.mul(float(c+1)*.0625f,s.sub(x,p(n,coordinate))),s.mul(float(c+2)*.03125f,s.sub(y,p(n,coordinate+1)))));
  }
  out[c]=s.seal(select(s.valid,v,Expr(std::numeric_limits<float>::quiet_NaN())));
 }
 return out;
}
// One Func per compile topology, retained across all ImageParam buffer sizes.
struct Graph {
 Group group;Target backend;Buffer<float> atlas;ImageParam input{Float(32),2},atlas_input{Float(32),3};Var n;
 Func f;std::vector<Expr> traces;std::vector<int> ids;int outputs=0;
 Graph(Group g,Target t):group(g),backend(t),atlas(make_atlas()){
  atlas_input.set(atlas);std::array<sh::Sampler,10> samplers;
  for(int id=0;id<10;++id)samplers[id]=[&,id](Expr x,Expr y){
   auto rgba=expression_sample(id,x,y,input,atlas_input,n);ids.push_back(id);traces.push_back(x);traces.push_back(y);for(auto v:rgba)traces.push_back(v);return rgba;
  };
  be::Textures textures{samplers[0],samplers[1],samplers[2],samplers[4],samplers[5],samplers[6],samplers[7],samplers[8],samplers[9],samplers[3]};
  be::Uniforms u{input(n,6),input(n,7),input(n,8),input(n,9),input(n,10),input(n,11),input(n,12),input(n,13),input(n,14),input(n,15)};
  auto result=be::apply(textures,{input(n,0),input(n,1)},{input(n,2),input(n,3)},{input(n,4),input(n,5)},u,g.extra,g.screen,static_cast<sh::ExtraMask>(g.selector),&traces);
  std::vector<Expr> values;for(int c=0;c<Fields;++c)values.push_back(input(n,c));
  for(auto v:result.rgba)values.push_back(v);values.push_back(cast<float>(result.valid));
  for(auto v:traces)values.push_back(v);outputs=int(values.size());f(n)=Tuple(values);schedule(f,n,t);
 }
 void run(int count,const std::filesystem::path&dir){
  run_rows(rows(group,count),dir/(group.name()+"_N"+std::to_string(count)+".csv"));
 }
 void run_selectors(const std::filesystem::path&dir){
  static const char* labels[16]={"Default","R","G","B","A","RG","RB","RA","GB","GA","BA","RGB","RGA","RBA","GBA","RGBA"};
  auto fixtures=selector_rows(group);std::vector<Row> rr;for(const auto&fixture:fixtures)rr.push_back(fixture.row);
  run_rows(rr,dir/("extra_selector_regressions"+std::to_string(group.selector)+"_"+labels[group.selector]+"_screen"+std::to_string(group.screen)+".csv"),fixtures);
 }
 void run_rows(const std::vector<Row>&rr,const std::filesystem::path&file,const std::vector<SelectorFixture>&fixtures={}){
  need(!rr.empty()&&rr.size()<=size_t(std::numeric_limits<int>::max()),"row count");
  const int count=int(rr.size());need(fixtures.empty()||fixtures.size()==rr.size(),"selector metadata count");
  Buffer<float>b(count,Fields);for(int i=0;i<count;++i)for(int c=0;c<Fields;++c)b(i,c)=rr[i][c];input.set(b);
  Realization out=f.realize({count},backend);need(out.size()==size_t(outputs),"realization tuple size");
  for(int c=0;c<outputs;++c){need(out[c].dimensions()==1&&out[c].dim(0).extent()==count,"realization row extent");out[c].copy_to_host();}
  auto at=[&](int i,int c){Buffer<float>bb=out[c];return bb(i);};
  std::ofstream csv(file);need(bool(csv),"open export");csv<<std::setprecision(9)<<"row";if(!fixtures.empty())csv<<",fixture";
  for(int c=0;c<Fields;++c)csv<<",input"<<c;csv<<",r,g,b,a,valid,oracle_valid,active";
  for(size_t k=0;k<ids.size();++k)for(auto label:{"u","v","r","g","b","a","used","active"})csv<<",tap"<<k<<'_'<<label;csv<<'\n';
  int invalid=0,bypass=0;
  for(int i=0;i<count;++i){Expected e=oracle(rr[i],group,atlas);bool valid=at(i,Fields+4)!=0.f;
   if(!fixtures.empty()){
    need(e.valid==fixtures[i].valid&&e.active==fixtures[i].active,"independent selector expectation "+fixtures[i].name);
    if(e.active&&fixtures[i].name.rfind("one_hot_",0)==0){bool witness=false;
     for(int c=0;c<3;++c)witness=witness||std::fabs(e.rgba[c]-rr[i][16+c])>ABS;
     need(witness,"one-hot weighted source-math witness");
    }
   }
   need(at(i,Fields+4)==(e.valid?1.f:0.f),"selected validity row "+std::to_string(i));
   bool rejected=false;try{be::check_valid(valid);}catch(const std::domain_error&){rejected=true;}need(rejected==!e.valid,"HOST readback validity flag");
   for(int c=0;c<Fields;++c)need(bits(at(i,c))==bits(rr[i][c]),"backend INPUT bits");
   need(ids.size()==e.traces.size(),"sampler count");
   if(e.valid){
    for(int c=0;c<4;++c)near(at(i,Fields+c),e.rgba[c],"RGBA row "+std::to_string(i));
    need(bits(at(i,Fields+3))==bits(at(i,19)),"alpha vs EXPORTED backend input");
    if(!e.active){++bypass;for(int c=0;c<3;++c)need(bits(at(i,Fields+c))==bits(at(i,16+c)),"bypass RGB vs EXPORTED input");}
   }else ++invalid;
   for(size_t k=0;k<ids.size();++k){const auto&tr=e.traces[k];need(ids[k]==tr.id,"sampler source order");
    if(e.valid&&tr.active){
     for(int c=0;c<2;++c)near(at(i,Fields+5+6*k+c),tr.uv[c],"independent selected UV");
     for(int c=0;c<4;++c)if(tr.used&(1u<<c))near(at(i,Fields+7+6*k+c),tr.sample.rgba[c],"independent selected sampler channel");
    }
    // The signed-subnormal ceil regression must retain both atlas coordinates,
    // including the explicitly rejected negative normal-LUT domain fixture.
    if(ids[k]==9&&((i%128)==64||(i%128)==65))for(int c=0;c<2;++c)
     near(at(i,Fields+5+6*k+c),tr.uv[c],"signed subnormal atlas coordinate");
   }
   csv<<i;if(!fixtures.empty())csv<<','<<fixtures[i].name;for(int c=0;c<Fields+5;++c)csv<<','<<at(i,c);csv<<','<<int(e.valid)<<','<<int(e.active);
   for(size_t k=0;k<ids.size();++k){for(int c=0;c<6;++c)csv<<','<<at(i,Fields+5+6*k+c);csv<<','<<e.traces[k].used<<','<<int(e.traces[k].active);}csv<<'\n';
  }
  need(bool(csv),"write CSV");std::cout<<file.filename().string()<<" N="<<count<<" PASS invalid="<<invalid<<" bypass="<<bypass<<'\n';
 }
};
static void negative_types(const Group&g){
 sh::UV uv{Expr(.2f),Expr(.6f)};be::Uniforms u{Expr(.8f),Expr(.3f),Expr(.6f),Expr(.4f),Expr(.5f),Expr(.6f),Expr(.01f),Expr(1.4f),Expr(.03f),Expr(.04f)};
 sh::Sampler sample=[](Expr x,Expr y){return sh::RGBA{x,y,Expr(.3f),Expr(.4f)};};std::array<sh::Sampler,10> samplers;samplers.fill(sample);
 auto invoke=[&](const std::array<sh::Sampler,10>&ss,sh::UV a,sh::UV b,sh::UV c,be::Uniforms v,int selector){
  be::Textures tt{ss[0],ss[1],ss[2],ss[4],ss[5],ss[6],ss[7],ss[8],ss[9],ss[3]};return be::apply(tt,a,b,c,v,g.extra,g.screen,static_cast<sh::ExtraMask>(selector));
 };
 auto reject=[&](auto fn){bool rejected=false;try{fn();}catch(const Halide::Error&){rejected=true;}catch(const std::exception&){rejected=true;}need(rejected,"negative type/API probe accepted");};
 Expr vec=Internal::Cast::make(Float(32,4),Internal::Ramp::make(Expr(0),Expr(1),4));
 for(Expr bad:{Expr(1),Expr(1.0),vec,Expr()}){
  for(int j=0;j<10;++j){auto v=u;std::array<Expr*,10> fields{&v.alpha,&v.white_alpha,&v.other_alpha,&v.highlight_alpha,&v.sat_alpha,&v.sharp_alpha,&v.sharp_threshold,&v.sharp_factor,&v.dx,&v.dy};*fields[j]=bad;reject([&]{invoke(samplers,uv,uv,uv,v,g.selector);});}
  for(int j=0;j<6;++j){auto a=uv,b=uv,c=uv;(j<2?a[j]:j<4?b[j-2]:c[j-4])=bad;reject([&]{invoke(samplers,a,b,c,u,g.selector);});}
  for(int id=0;id<10;++id){if((id==3&&!g.extra)||(id==8&&!g.screen))continue;
   for(int c=0;c<4;++c){auto ss=samplers;ss[id]=[&,c](Expr x,Expr y){sh::RGBA a{x,y,Expr(.3f),Expr(.4f)};a[c]=bad;return a;};reject([&]{invoke(ss,uv,uv,uv,u,g.selector);});}
  }
 }
 for(int id=0;id<10;++id){if((id==3&&!g.extra)||(id==8&&!g.screen))continue;auto ss=samplers;ss[id]={};reject([&]{invoke(ss,uv,uv,uv,u,g.selector);});}
 if(g.extra){reject([&]{invoke(samplers,uv,uv,uv,u,-1);});reject([&]{invoke(samplers,uv,uv,uv,u,16);});}
 be::check_valid(true);reject([&]{be::check_valid(false);});
}
int main(int argc,char**argv){
 if(argc!=3){std::cerr<<"usage: pupil_contract cpu|cuda|opencl export-directory\n";return 2;}
 int failed=0;
 try{Target t=target(argv[1]);std::filesystem::path dir=argv[2];std::filesystem::create_directories(dir);
  auto a=make_atlas();std::ofstream atlas_file(dir/"owned-atlas-f32-rgba.raw",std::ios::binary);atlas_file.write(reinterpret_cast<const char*>(a.data()),512*512*4*sizeof(float));need(bool(atlas_file),"export owned atlas");
  std::vector<Group>groups;for(bool screen:{false,true}){groups.push_back({false,screen,0});for(int selector=0;selector<16;++selector)groups.push_back({true,screen,selector});}
  for(auto g:groups){
   try{negative_types(g);}catch(const Halide::Error&e){std::cerr<<g.name()<<" negative Halide: "<<e.what()<<'\n';++failed;}catch(const std::exception&e){std::cerr<<g.name()<<" negative: "<<e.what()<<'\n';++failed;}
   try{Graph graph(g,t);for(int count:(g.extra&&g.selector>0?std::vector<int>{8}:std::vector<int>{7,8,9,4129})){
    try{graph.run(count,dir);}catch(const Halide::Error&e){std::cerr<<g.name()<<" N="<<count<<" Halide: "<<e.what()<<'\n';++failed;}catch(const std::exception&e){std::cerr<<g.name()<<" N="<<count<<": "<<e.what()<<'\n';++failed;}
   }
   if(g.extra){try{graph.run_selectors(dir);}catch(const Halide::Error&e){std::cerr<<g.name()<<" selector pack Halide: "<<e.what()<<'\n';++failed;}catch(const std::exception&e){std::cerr<<g.name()<<" selector pack: "<<e.what()<<'\n';++failed;}}
   }catch(const Halide::Error&e){std::cerr<<g.name()<<" graph Halide: "<<e.what()<<'\n';++failed;}catch(const std::exception&e){std::cerr<<g.name()<<" graph: "<<e.what()<<'\n';++failed;}
  }
 }catch(const Halide::Error&e){std::cerr<<e.what()<<'\n';++failed;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';++failed;}
 return failed?1:0;
}
