#include "../generator/graph/body_protection_consumers.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>

namespace bc = pixelmaster::graph::body_protection_consumers;
namespace ur = pixelmaster::graph::uv_remap;
using Halide::Expr;
using Halide::Buffer;
using V2 = std::array<float,2>;
using C4 = std::array<float,4>;
constexpr float tolerance = 5e-5f;
constexpr int points_max = 25;
constexpr int input_fields = 13 + points_max*6;
// Rows: uv, aspect, center, radius, scale, inv_aspect, zoom, edge, mask mode, permutation; then point tuples.
// Mask mode 1 supplies Inf only in GBA; 2 supplies Inf in R; source is asymmetric in both axes and alpha.
struct Row { std::array<float,input_fields> f{}; };
struct Mode { bool body, mask, uvmap, cat; int count=1, xp=0, yp=0, n=8; std::string id; };

// This oracle deliberately does not call Halide or public consumer arithmetic.
struct Oracle {
  bool valid=true;
  float use(float a) { valid=valid&&std::isfinite(a); return a; }
  float add(float a,float b) { volatile float v=a+b; return use(v); }
  float sub(float a,float b) { volatile float v=a-b; return use(v); }
  float mul(float a,float b) { volatile float v=a*b; return use(v); }
  float div(float a,float b) { valid=valid&&b!=0.f; volatile float v=a/b; return use(v); }
  float root(float a) { volatile float v=std::sqrt(a); return use(v); }
  float cosine(float a) { volatile float v=std::cos(a); return use(v); }
  C4 source(V2 p) {
    return {add(add(.13f,mul(p[0],.61f)),mul(p[1],.17f)),
            add(add(.23f,mul(p[0],-.21f)),mul(p[1],.73f)),
            sub(add(.07f,mul(p[0],.37f)),mul(p[1],.11f)),
            add(add(.43f,mul(p[0],.09f)),mul(p[1],.29f))};
  }
  float mask_r(V2 p,float kind) {
    if(kind==2.f) return std::numeric_limits<float>::infinity();
    return add(add(.18f,mul(p[0],.19f)),mul(p[1],.23f));
  }
  V2 coordinate(const Row &row,const Mode &m) {
    const auto &f=row.f; V2 uv{use(f[0]),use(f[1])}; V2 at=uv;
    // Sampling always happens in source, but unused mask.R is not a numeric input to a selected branch.
    Oracle mask_track; float mask=m.mask?mask_track.mask_r(uv,f[11]):(m.body?0.f:1.f);
    if(m.body) {
      float inv=use(f[8]);
      for(int k=0;k<m.count;++k) {
        int i=13+6*k;
        V2 sp{use(f[i]),use(f[i+1])},dp{use(f[i+2]),use(f[i+3])};
        V2 delta{sub(dp[0],sp[0]),sub(dp[1],sp[1])};
        float tx=mul(delta[0],inv), threshold=add(mul(tx,tx),mul(delta[1],delta[1]));
        V2 cur{sub(at[0],sp[0]),sub(at[1],sp[1])};
        float cx=mul(cur[0],inv), dist=add(mul(cx,cx),mul(cur[1],cur[1]));
        if(threshold>dist) {
          float size=use(f[i+4]),degree=use(f[i+5]);
          V2 ref{mul(delta[0],size),mul(delta[1],size)};
          float ratio=root(div(dist,threshold));
          float factor=mul(add(cosine(mul(ratio,3.14159265359f)),1.f),.5f);
          V2 off;
          if(degree<0.f) for(int j=0;j<2;++j) off[j]=mul(mul(mul(ref[j],factor),degree),-degree);
          else for(int j=0;j<2;++j) off[j]=mul(mul(mul(ref[j],factor),degree),degree);
          for(int j=0;j<2;++j) if((j==0?m.xp:m.yp)==1) {
            float edge=use(f[10]);
            float protection=sub(mul(edge,.5f),std::abs(mul(edge,sub(at[j],.5f))));
            protection=std::clamp(protection,0.f,1.f);
            for(auto &v:off) v=mul(v,protection);
          }
          if(m.mask) { float protect=sub(1.f,use(mask)); for(auto &v:off) v=mul(v,protect); }
          float zoom=use(f[9]);
          for(int j=0;j<2;++j) at[j]=sub(at[j],mul(off[j],zoom));
        }
      }
    } else {
      V2 aspect{use(f[2]),use(f[3])},center{use(f[4]),use(f[5])};
      valid=valid&&aspect[0]>0.f&&aspect[1]>0.f;
      V2 cur{div(uv[0],aspect[0]),div(uv[1],aspect[1])};
      V2 delta{sub(cur[0],center[0]),sub(cur[1],center[1])};
      float dist=root(add(mul(delta[0],delta[0]),mul(delta[1],delta[1]))),radius=use(f[6]);
      V2 res=cur;
      if(dist<radius) {
        float weight=div(dist,radius);
        weight=sub(1.f,mul(mul(use(f[7]),sub(1.f,mul(weight,weight))),sub(1.f,use(mask))));
        for(int j=0;j<2;++j) res[j]=add(center[j],mul(delta[j],weight));
      }
      for(int j=0;j<2;++j) at[j]=mul(res[j],aspect[j]);
    }
    return at;
  }
  struct Tap { V2 uv; C4 rgba; };
  C4 image(V2 at,const Mode &m,std::vector<Tap> &taps) {
    if(m.uvmap||!m.cat) { C4 c=source(at); taps.push_back({at,c}); return c; }
    std::array<std::array<float,3>,2> pos,w;
    V2 size{37.f,29.f};
    for(int j=0;j<2;++j) {
      float sample=mul(at[j],size[j]);
      float pos1=add(std::floor(sub(sample,.5f)),.5f), f=sub(sample,pos1);
      float w0=mul(f,add(-.5f,mul(f,sub(1.f,mul(.5f,f)))));
      float w1=add(1.f,mul(mul(f,f),add(-2.5f,mul(1.5f,f))));
      float w2=mul(f,add(.5f,mul(f,sub(2.f,mul(1.5f,f)))));
      float w3=mul(mul(f,f),add(-.5f,mul(.5f,f)));
      float w12=add(w1,w2),offset=div(w2,add(w1,w2));
      pos[j]={div(sub(pos1,1.f),size[j]),div(add(pos1,offset),size[j]),div(add(pos1,2.f),size[j])};
      w[j]={w0,w12,w3};
    }
    C4 result{0,0,0,0};
    for(int y=0;y<3;++y) for(int x=0;x<3;++x) {
      V2 p{pos[0][x],pos[1][y]}; C4 c=source(p); taps.push_back({p,c});
      for(int k=0;k<4;++k) result[k]=add(result[k],mul(mul(c[k],w[0][x]),w[1][y]));
    }
    return result;
  }
};

ur::RGBA source(Expr x,Expr y) {
  ur::detail::Stage s;
  ur::RGBA c{s.add(s.add(.13f,s.mul(x,.61f)),s.mul(y,.17f)),
             s.add(s.add(.23f,s.mul(x,-.21f)),s.mul(y,.73f)),
             s.sub(s.add(.07f,s.mul(x,.37f)),s.mul(y,.11f)),
             s.add(s.add(.43f,s.mul(x,.09f)),s.mul(y,.29f))};
  for(auto &v:c) v=s.seal(v);
  return c;
}
ur::RGBA mask_sample(Expr x,Expr y,Expr kind) {
  ur::detail::Stage s;
  Expr r=s.add(s.add(.18f,s.mul(x,.19f)),s.mul(y,.23f));
  Expr inf=Expr(std::numeric_limits<float>::infinity());
  return {Halide::select(kind==2.f,inf,s.seal(r)),Halide::select(kind==1.f,inf,Expr(.71f)),
          Halide::select(kind==1.f,inf,Expr(-.31f)),Halide::select(kind==1.f,inf,Expr(.83f))};
}

std::vector<Row> rows(int n,int count) {
  std::mt19937 rng(0x116bc);
  std::uniform_real_distribution<float> unit(.04f,.96f), degree(-.83f,.83f);
  std::vector<Row> result(n);
  const float inf=std::numeric_limits<float>::infinity(),big=std::numeric_limits<float>::max();
  for(int x=0;x<n;++x) {
    auto &f=result[x].f;
    f[0]=unit(rng);f[1]=unit(rng);f[2]=1.37f;f[3]=.73f;
    f[4]=.34f;f[5]=.68f;f[6]=.62f;f[7]=degree(rng);
    f[8]=1.31f;f[9]=.71f;f[10]=3.4f;f[11]=0;f[12]=0;
    for(int k=0;k<points_max;++k) {
      int i=13+6*k;
      f[i]=.31f+.009f*k;f[i+1]=.43f-.004f*k;
      f[i+2]=.82f-.003f*k;f[i+3]=.76f+.002f*k;
      f[i+4]=.08f+.002f*k;f[i+5]=degree(rng);
    }
    // 33 deterministic rows precede 4096 random rows; N8 includes mixed sign, permutation, and unused channels.
    if(x<33) {
      f[0]=.375f;f[1]=.5f;
      for(int k=0;k<count;++k) f[13+6*k+5]=(x%3==0?-.63f:x%3==1?.51f:0.f);
      if(x==1||x==6) { for(int k=0;k<count/2;++k) for(int j=0;j<6;++j) std::swap(f[13+6*k+j],f[13+6*(count-1-k)+j]);f[12]=1; }
      if(x==2) f[11]=1; // unused mask GBA are Inf
      if(x==3) f[7]=0.f;
      if(x==4) { f[0]=f[13];f[1]=f[14]; } // zero current norm
      if(x==5) { f[0]=f[15];f[1]=f[16]; } // strict Body threshold boundary
      if(x==6) f[7]=-.79f;
      if(x==7) { f[0]=std::nextafter(.375f,1.f);f[10]=inf; } // selected edge validity depends on protections
      if(x==8) { f[0]=.75f;f[1]=.5f;f[2]=f[3]=1.f;f[4]=f[5]=.5f;f[6]=.25f; } // dist == radius
      if(x==9) { f[0]=std::nextafter(.75f,.5f);f[1]=.5f;f[2]=f[3]=1.f;f[4]=f[5]=.5f;f[6]=.25f; }
      if(x==10) for(int k=0;k<count;++k) { f[13+6*k]=f[15+6*k]=f[0];f[14+6*k]=f[16+6*k]=f[1];f[17+6*k]=inf;f[18+6*k]=inf; }
      if(x==11) { f[2]=0.f; }
      if(x==12) { f[7]=inf;f[6]=0.f; } // unused scale is allowed
      if(x==13) { f[7]=inf;f[6]=4.f; } // selected scale invalid even with mask off
      if(x==14) { f[11]=2;f[6]=0.f;for(int k=0;k<count;++k) {f[15+6*k]=f[13+6*k];f[16+6*k]=f[14+6*k];} }
      if(x==15) { f[11]=2;f[6]=4.f; }
      if(x==16) { f[10]=big;f[0]=2.f;f[1]=.5f;for(int k=0;k<count;++k) {f[13+6*k]=2.f;f[14+6*k]=.5f;f[15+6*k]=3.f;f[16+6*k]=.5f;} } // overflow before protection clamp
      if(x==17) { f[9]=inf;for(int k=0;k<count;++k) {f[15+6*k]=f[13+6*k];f[16+6*k]=f[14+6*k];f[17+6*k]=big;f[18+6*k]=big;} }
      if(x==18) { f[17]=big;f[18]=big; } // selected offset overflow
      if(x==19) { f[8]=big; } // unconditional distance overflow
      if(x==20) { f[0]=big;f[1]=big;f[6]=0.f; } // unconditional Enhance distance overflow
      if(x==21) { f[2]=-1.f; }
      if(x==22) { f[0]=std::nextafter(.75f,1.f);f[1]=.3345679f;f[2]=3.f;f[3]=1.3f;f[6]=0.f; } // division/multiply tie rounds the odd input mantissa upward
      if(x==23) { f[6]=0.f;f[7]=big; } // overflow-prone unused enhancement arithmetic
      if(x==24) { f[2]=f[3]=1.f;f[0]=f[4];f[1]=f[5]; }
      if(x==25) { f[6]=-.5f;f[7]=inf; }
      if(x==26) { f[9]=-1.2f;f[7]=-1.2f; }
      if(x==27) { f[10]=-3.f; }
      if(x==28) { f[9]=0.f;f[7]=0.f; }
      if(x==29) { f[6]=inf; }
      if(x==30) { f[4]=inf; }
      if(x==31) { f[0]=std::numeric_limits<float>::quiet_NaN(); }
      if(x==32) { f[11]=1;f[7]=-.9f; }
    }
  }
  return result;
}

void require(bool value,const std::string &message) { if(!value) throw std::runtime_error(message); }
uint32_t bits(float f) { uint32_t u;std::memcpy(&u,&f,4);return u; }
void close(float actual,float expected,const std::string &where) {
  require(std::isfinite(actual)&&std::isfinite(expected)&&std::abs(double(actual)-double(expected))<=tolerance,
          where+" abs error exceeds 5e-5: "+std::to_string(actual)+" vs "+std::to_string(expected));
}
void schedule(Halide::Func &f,Halide::Var x,const Halide::Target &t) {
  if(t.has_gpu_feature()) { Halide::Var block,lane; f.gpu_tile(x,block,lane,8,Halide::TailStrategy::GuardWithIf); }
  else f.vectorize(x,8,Halide::TailStrategy::GuardWithIf);
}
void dump(const std::filesystem::path &path,const std::vector<float> &v) {
  std::ofstream out(path,std::ios::binary);require(bool(out),"artifact create");
  out.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(float));require(bool(out),"artifact write");
}

// Every exported lane comes from the selected backend; source-copy checks use these actual taps.
void run_group(const Mode &m,const Halide::Target &target,const std::filesystem::path &dir) {
  auto fixtures=rows(m.n,m.count);
  Buffer<float> input(m.n,input_fields);
  for(int x=0;x<m.n;++x) for(int j=0;j<input_fields;++j) input(x,j)=fixtures[x].f[j];
  Halide::Var x("row"),c("channel");
  auto f=[&](int j)->Expr {return input(x,j);};
  ur::UVExpr uv{f(0),f(1)};
  ur::Sampler mask=[&](Expr u,Expr v){return mask_sample(u,v,f(11));};
  ur::Sampling sampling{m.cat?ur::Filter::CatmullRom:ur::Filter::Direct,{Expr(37.f),Expr(29.f)}};
  ur::Result r;
  if(m.body) {
    bc::BodyMultipleParameters p;p.point_count=m.count;
    p.src_points.clear();p.dst_points.clear();p.size.clear();p.degrees.clear();
    for(int k=0;k<m.count;++k) {int i=13+6*k;p.src_points.push_back({f(i),f(i+1)});p.dst_points.push_back({f(i+2),f(i+3)});p.size.push_back(f(i+4));p.degrees.push_back(f(i+5));}
    p.inv_aspect_ratio=f(8);p.zoom=f(9);p.edge_suppression=f(10);p.x_protect=m.xp;p.y_protect=m.yp;
    r=bc::body_multiple_degree_liquid(source,mask,uv,p,m.mask,m.uvmap,sampling);
  } else r=bc::enhance_breast(source,mask,uv,{f(4),f(5)},f(6),f(7),{f(2),f(3)},m.mask,m.uvmap,sampling);
  std::vector<Expr> lanes{uv[0],uv[1]};
  auto original=source(uv[0],uv[1]);lanes.insert(lanes.end(),original.begin(),original.end());
  auto actual_mask=mask(uv[0],uv[1]);lanes.insert(lanes.end(),actual_mask.begin(),actual_mask.end());
  lanes.insert(lanes.end(),r.rgba.begin(),r.rgba.end());
  lanes.insert(lanes.end(),r.sample_uv.begin(),r.sample_uv.end());lanes.push_back(Halide::cast<float>(r.valid));
  ur::detail::Stage trace;
  std::vector<std::array<Expr,6>> taps;
  ur::Sampler capture=[&](Expr u,Expr v) {auto rgba=source(u,v);taps.push_back({u,v,rgba[0],rgba[1],rgba[2],rgba[3]});return rgba;};
  ur::detail::image(trace,capture,r.sample_uv,m.uvmap?ur::Sampling{}:sampling);
  for(const auto &tap:taps) for(auto v:tap) lanes.push_back(trace.seal(v));
  Halide::Func output;output(x,c)=Halide::mux(c,lanes);output.bound(c,0,int(lanes.size()));schedule(output,x,target);
  Buffer<float> actual=output.realize({m.n,int(lanes.size())},target);actual.copy_to_host();
  std::vector<float> exported(m.n*lanes.size()),oracle_valid(m.n),raw_input(m.n*input_fields);
  size_t valid_count=0,invalid_count=0,copy_checks=0;std::string first_error;
  for(int row=0;row<m.n;++row) {
    for(size_t j=0;j<lanes.size();++j) exported[row*lanes.size()+j]=actual(row,int(j));
    for(int j=0;j<input_fields;++j) raw_input[row*input_fields+j]=input(row,j);
    try {
      Oracle o;V2 expected_uv=o.coordinate(fixtures[row],m);std::vector<Oracle::Tap> expected_taps;
      C4 expected=o.image(expected_uv,m,expected_taps);
      if(m.uvmap) for(int j=0;j<2;++j) expected[j]=o.add(expected[j],o.sub(expected_uv[j],fixtures[row].f[j]));
      oracle_valid[row]=o.valid?1.f:0.f;
      require(actual(row,16)==oracle_valid[row],"valid lane differs at row "+std::to_string(row));
      if(!o.valid) {++invalid_count;bool rejected=false;try{bc::check_valid(actual(row,16)!=0.f);}catch(const std::invalid_argument&){rejected=true;}require(rejected,"host accepted invalid selected input");continue;}
      ++valid_count;bc::check_valid(true);
      for(int j=0;j<2;++j) close(actual(row,14+j),expected_uv[j],"sample_uv row "+std::to_string(row));
      if(!m.body&&row==22) require(bits(actual(row,14))!=bits(fixtures[row].f[0]),"aspect round trip was replaced by identity");
      Oracle input_oracle;auto expected_input=input_oracle.source({fixtures[row].f[0],fixtures[row].f[1]});
      for(int j=0;j<4;++j) {close(actual(row,2+j),expected_input[j],"actual INPUT");close(actual(row,10+j),expected[j],"RGBA row "+std::to_string(row));}
      require(expected_taps.size()==taps.size(),"tap count");
      for(size_t t=0;t<taps.size();++t) {
        int base=17+int(t)*6;
        for(int j=0;j<2;++j) close(actual(row,base+j),expected_taps[t].uv[j],"UV tap coordinate");
        for(int j=0;j<4;++j) close(actual(row,base+2+j),expected_taps[t].rgba[j],"UV tap RGBA");
      }
      if(m.uvmap||!m.cat) for(int j=(m.uvmap?2:0);j<4;++j) {
        require(bits(actual(row,10+j))==bits(actual(row,19+j)),"source copy bits differ from actual same-backend sample");++copy_checks;
      }
    } catch(const Halide::Error &e) {if(first_error.empty())first_error=e.what();}
      catch(const std::exception &e) {if(first_error.empty())first_error=e.what();}
  }
  dump(dir/(m.id+".actual.f32"),exported);dump(dir/(m.id+".input.f32"),raw_input);dump(dir/(m.id+".oracle-valid.f32"),oracle_valid);
  std::ofstream meta(dir/(m.id+".json"));
  meta<<"{\"rows\":"<<m.n<<",\"lanes\":"<<lanes.size()<<",\"valid\":"<<valid_count<<",\"invalid\":"<<invalid_count<<",\"copy_bit_checks\":"<<copy_checks<<",\"oracle_valid_file\":\""<<m.id<<".oracle-valid.f32\",\"layout\":\"row-major: originalUV[2], actualINPUT[4], actualMask[4], output[4], sampleUV[2], valid[1], UVtap(coords[2],RGBA[4])*tap_count\"}\n";
  require(first_error.empty(),first_error);
}

void type_guards() {
  auto good=[](Expr,Expr)->ur::RGBA{return {Expr(.2f),Expr(.3f),Expr(.4f),Expr(.5f)};};
  ur::UVExpr uv{Expr(.3f),Expr(.4f)};
  bc::BodyMultipleParameters p;
  auto body=[&](const ur::Sampler &s){return bc::body_multiple_degree_liquid(s,good,uv,p,true,false);};
  auto enhance=[&](const ur::Sampler &s){return bc::enhance_breast(s,good,uv,uv,Expr(.8f),Expr(.5f),{Expr(1.f),Expr(1.f)},true,false);};
  auto rejects=[](auto fn){bool rejected=false;try{fn();}catch(const std::invalid_argument&){rejected=true;}require(rejected,"host type/shape guard failed");};
  // Legal Float32x4 ramp construction; rejection belongs to our scalar ABI guard.
  Expr ramp=Halide::Internal::Cast::make(Halide::Float(32,4),Halide::Internal::Ramp::make(Expr(0),Expr(1),4));
  std::vector<Expr> bad{Expr(1),Halide::cast<double>(1.f),ramp};
  for(auto v:bad) {
    for(int ch=0;ch<4;++ch) {
      auto callback=[&](Expr,Expr)->ur::RGBA {ur::RGBA a{Expr(1.f),Expr(1.f),Expr(1.f),Expr(1.f)};a[ch]=v;return a;};
      rejects([&]{body(callback);});rejects([&]{enhance(callback);});
      rejects([&]{bc::body_multiple_degree_liquid(good,callback,uv,p,true,false);});
      rejects([&]{bc::enhance_breast(good,callback,uv,uv,Expr(1.f),Expr(0.f),{Expr(1.f),Expr(1.f)},true,false);});
    }
    for(int field=0;field<9;++field) {
      auto q=p;auto u=uv;
      if(field==0)u[0]=v;if(field==1)q.inv_aspect_ratio=v;if(field==2)q.zoom=v;if(field==3)q.edge_suppression=v;
      if(field==4)q.src_points[0][0]=v;if(field==5)q.dst_points[0][1]=v;if(field==6)q.size[0]=v;if(field==7)q.degrees[0]=v;if(field==8)u[1]=v;
      rejects([&]{bc::body_multiple_degree_liquid(good,good,u,q,false,false);});
    }
    for(int field=0;field<8;++field) {
      auto u=uv,center=uv,aspect=uv;Expr radius(1.f),scale(0.f);
      if(field<2)u[field]=v;else if(field<4)center[field-2]=v;else if(field<6)aspect[field-4]=v;else if(field==6)radius=v;else scale=v;
      rejects([&]{bc::enhance_breast(good,good,u,center,radius,scale,aspect,false,false);});
    }
  }
  for(int field=0;field<5;++field) {
    auto q=p;if(field==0)q.point_count=0;if(field==1)q.src_points.pop_back();if(field==2)q.dst_points.pop_back();if(field==3)q.size.pop_back();if(field==4)q.degrees.pop_back();
    rejects([&]{bc::body_multiple_degree_liquid(good,good,uv,q,false,false);});
  }
  // An explicit source macro count above 25 is legal with matching host arrays.
  p.point_count=26;p.src_points.resize(26,uv);p.dst_points.resize(26,uv);p.size.resize(26,Expr(1.f));p.degrees.resize(26,Expr(0.f));
  body(good);
  int mask_calls=0;
  auto counted=[&](Expr,Expr)->ur::RGBA {++mask_calls;return {Expr(.2f),Expr(.3f),Expr(.4f),Expr(.5f)};};
  bc::body_multiple_degree_liquid(good,counted,uv,p,true,false);require(mask_calls==1,"body mask sampled more than once");
  mask_calls=0;bc::enhance_breast(good,counted,uv,uv,Expr(1.f),Expr(.1f),{Expr(1.f),Expr(1.f)},true,false);require(mask_calls==1,"enhance mask sampled more than once");
  mask_calls=0;bc::body_multiple_degree_liquid(good,counted,uv,p,false,false);
  bc::enhance_breast(good,counted,uv,uv,Expr(1.f),Expr(.1f),{Expr(1.f),Expr(1.f)},false,false);require(mask_calls==0,"mask-off callback invoked");
  rejects([&]{bc::check_valid(false);});
}

int main(int argc,char **argv) {
  if(argc!=3) {std::cerr<<"usage: body_protection_contract cpu|cuda|opencl ARTIFACT_DIRECTORY\n";return 2;}
  const std::string backend=argv[1];std::filesystem::path dir=argv[2];std::filesystem::create_directories(dir);
  Halide::Target target=Halide::get_host_target().with_feature(Halide::Target::StrictFloat);
  if(backend=="cuda") {target.set_feature(Halide::Target::CUDA);target.set_feature(Halide::Target::CUDACapability86);}
  else if(backend=="opencl") {target.set_feature(Halide::Target::OpenCL);target.set_feature(Halide::Target::CLDoubles);}
  else if(backend!="cpu") {std::cerr<<"invalid backend\n";return 2;}
  size_t failures=0,groups=0;
  auto collect=[&](const std::string &id,auto fn) {
    ++groups;try {fn();std::cout<<id<<" PASS\n";}
    catch(const Halide::Error &e) {++failures;std::cerr<<id<<" HALIDE_ERROR "<<e.what()<<'\n';}
    catch(const std::exception &e) {++failures;std::cerr<<id<<" FAIL "<<e.what()<<'\n';}
  };
  collect("host-type-shape-guards",type_guards);
  for(bool body:{true,false}) for(bool mask:{false,true}) for(bool uvmap:{false,true}) for(bool cat:{false,true}) {
    for(int count:(body?std::vector<int>{1,2,25}:std::vector<int>{1})) for(int n:{7,8,9,4129}) {
      Mode m{body,mask,uvmap,cat,count,1,1,n,{}};
      m.id=std::string(body?"body":"enhance")+"-mask"+std::to_string(mask)+"-map"+std::to_string(uvmap)+"-cat"+std::to_string(cat)+"-count"+std::to_string(count)+"-N"+std::to_string(n);
      collect(m.id,[&]{run_group(m,target,dir);});
    }
  }
  // Independently cover each source integer value: only exactly 1 protects.
  for(int xp:{-1,0,1,2}) for(int yp:{-1,0,1,2}) {
    Mode m{true,true,false,false,2,xp,yp,33,{}};
    m.id="body-protect-X"+std::to_string(xp)+"-Y"+std::to_string(yp);
    collect(m.id,[&]{run_group(m,target,dir);});
  }
  std::ofstream summary(dir/"summary.json");summary<<"{\"backend\":\""<<backend<<"\",\"groups\":"<<groups<<",\"failures\":"<<failures<<",\"absolute_tolerance\":0.00005,\"relative_tolerance\":0,\"source_cos\":\"native-F32-unmodified\"}\n";
  std::cout<<"groups="<<groups<<" failures="<<failures<<'\n';return failures?1:0;
}
