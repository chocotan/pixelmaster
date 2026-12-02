#include "../generator/graph/skin_foggy.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <vector>
namespace sf=pixelmaster::graph::skin_foggy;
using Halide::Buffer;
using F4=std::array<float,4>;
constexpr int RandomCount=4096, BoundaryCount=256, Count=RandomCount+BoundaryCount;
constexpr int Coord=108, Uni=126, Fields=140;
constexpr double Tolerance=5e-5;
struct ScalarUniforms {
  float blur_padding,padding,expand,degree_factor,degree_padding,feature;
  float var_padding,weight_alpha,sharp_alpha,sharp_factor,diff_max,diff_min,degree,diff_factor;
};
static ScalarUniforms uniforms(const Buffer<float> &in,int x) {
  return {in(x,Uni),in(x,Uni+1),in(x,Uni+2),in(x,Uni+3),in(x,Uni+4),in(x,Uni+5),
    in(x,Uni+6),in(x,Uni+7),in(x,Uni+8),in(x,Uni+9),in(x,Uni+10),in(x,Uni+11),in(x,Uni+12),in(x,Uni+13)};
}
// Independent staged scalar F32 reference. No port expressions or helper calls.
namespace reference {
static float blend(float a,float b,float w) { float l=a*(1.f-w),r=b*w; return l+r; }
static float clip(float a,float lo=0.f,float hi=1.f) { return std::min(std::max(a,lo),hi); }
static F4 texture(const Buffer<float> &in,int x,int t,float u,float v) {
  F4 out;
  for (int c=0;c<4;++c) {
    int k=t*12+c*3;
    float a=u*in(x,k+1),b=v*in(x,k+2);
    float first=in(x,k)+a; out[c]=first+b;
  }
  return out;
}
static float weight(F4 src,F4 blur,ScalarUniforms u,int channel) {
  int c=(channel&1)?0:(channel&2)?1:(channel&4)?2:0;
  float padded=blur[c]+u.blur_padding;
  float ref=std::min(src[c],padded)+u.padding;
  return clip(ref*u.expand);
}
struct Result { F4 color; bool early=false; };
static Result run(int algorithm,int mode,const Buffer<float> &in,int x) {
  float uvx=in(x,Coord),uvy=in(x,Coord+1);
  auto tex=[&](int t) { return texture(in,x,t,uvx,uvy); };
  ScalarUniforms u=uniforms(in,x);
  if (algorithm==0) {
    std::array<F4,9> taps;
    for (int j=0;j<9;++j) taps[j]=texture(in,x,1,in(x,Coord+2*j),in(x,Coord+2*j+1));
    F4 out{0.f,0.f,0.f,1.f};
    if (mode==0) {
      for (int c=0;c<3;++c) {
        float sum=taps[0][c];
        for (int j=1;j<9;++j) sum=sum+taps[j][c];
        out[c]=sum*0.1111f;
      }
    } else {
      float sum_weight=taps[0][3];
      for (int j=1;j<9;++j) sum_weight=sum_weight+taps[j][3];
      sum_weight=sum_weight+0.00001f;
      for (int c=0;c<3;++c) {
        float sum=taps[0][c]*taps[0][3];
        for (int j=1;j<9;++j) { float weighted=taps[j][c]*taps[j][3]; sum=sum+weighted; }
        float avg=sum/sum_weight;
        out[c]=blend(taps[0][c],avg,taps[0][3]);
      }
    }
    return {out};
  }
  F4 src=tex(0);
  if (algorithm==1) { F4 m=tex(4); return {{src[0],src[1],src[2],m[0]}}; }
  F4 blur=tex(2);
  if (algorithm==2) {
    F4 a=tex(1),out{0.f,0.f,0.f,1.f};
    for (int c=0;c<3;++c) {
      float d=(a[c]-blur[c])*u.diff_factor;
      out[c]=std::min(d*d,1.f);
    }
    return {out};
  }
  int channel=mode%8;
  F4 res=src;
  if (algorithm==3 || algorithm==4) {
    float mask=algorithm==4?tex(4)[1]:1.f;
    if (algorithm==4 && !(mask>0.f)) return {src,true};
    F4 var=tex(3);
    float wc=weight(src,blur,u,channel);
    float sum=var[0]+var[1]; sum=sum+var[2];
    float mean=sum*0.3333f;
    float denom=mean+u.var_padding;
    float wv=1.f-mean/denom;
    float ref=blend(1.f,wv,u.weight_alpha);
    float w=ref*wc; w=w*u.degree;
    if (algorithm==4) w=w*mask;
    for (int c=0;c<3;++c) res[c]=blend(src[c],blur[c],w);
    if (u.sharp_alpha>0.f) {
      float diff=u.sharp_factor*(src[1]-blur[1]);
      diff=clip(diff,u.diff_min,u.diff_max);
      float alpha=algorithm==4?u.sharp_alpha*mask:u.sharp_alpha;
      for (int c=0;c<3;++c) {
        float sharp=clip(res[c]+diff);
        res[c]=blend(res[c],sharp,alpha);
      }
    }
    return {res};
  }
  float skin=tex(5)[0];
  if (!(skin>0.f)) return {src,true};
  float degree=tex(8)[0];
  if (degree>0.f) {
    F4 var=tex(3),masked=tex(6),face=tex(7);
    float degree_weight=u.degree_factor*degree;
    degree_weight=degree_weight+u.degree_padding;
    float floor=skin*degree_weight;
    float fw=std::min(std::max(face[1],floor),skin);
    float protect=1.f-face[2];
    float feature=face[0]*u.feature;
    float wc=std::max(fw,weight(src,masked,u,channel));
    float sum=var[0]+var[1]; sum=sum+var[2];
    float mean=sum*0.3333f;
    float wv=1.f-mean/(mean+u.var_padding);
    float ref=blend(fw,wv,u.weight_alpha);
    float w=ref*wc; w=w*degree;
    for (int c=0;c<3;++c) {
      res[c]=blend(src[c],masked[c],w*protect);
      res[c]=blend(res[c],blur[c],feature*degree);
      res[c]=blend(src[c],res[c],skin);
    }
  }
  float alpha=u.sharp_alpha*degree; alpha=alpha*skin;
  if (alpha>0.f) {
    float diff=u.sharp_factor*(src[1]-blur[1]);
    diff=clip(diff,u.diff_min,u.diff_max);
    for (int c=0;c<3;++c) {
      float sharp=clip(res[c]+diff);
      res[c]=blend(res[c],sharp,alpha);
    }
  }
  return {res,degree<=0.f && !(alpha>0.f)};
}
} // namespace reference

static void constant_texture(Buffer<float> &in,int x,int t,F4 value) {
  for (int c=0;c<4;++c) {
    in(x,t*12+c*3)=value[c]; in(x,t*12+c*3+1)=0.f; in(x,t*12+c*3+2)=0.f;
  }
}
static void fixtures(Buffer<float> &in) {
  std::mt19937 rng(0x107f099);
  auto unit=[&]() { return float(rng()>>8)/16777216.f; };
  const float edge[]{-1.f,-0.f,0.f,1e-8f,.25f,.5f,1.f,2.f};
  for (int x=0;x<Count;++x) {
    for (int t=0;t<9;++t) for (int c=0;c<4;++c) {
      int k=t*12+c*3;
      in(x,k)=.1f+.7f*unit(); in(x,k+1)=(unit()-.5f)*.06f; in(x,k+2)=(unit()-.5f)*.06f;
    }
    for (int j=0;j<18;++j) in(x,Coord+j)=2.f*unit()-1.f;
    float values[]{.2f*unit()-.1f,.4f*unit()-.2f,4.f*unit()-1.f,
      2.f*unit(),unit()-.5f,2.f*unit(),.01f+.5f*unit(),1.5f*unit()-.25f,
      2.f*unit()-.5f,6.f*unit()-3.f,.05f+.45f*unit(),-.05f-.45f*unit(),2.f*unit()-.25f,8.f*unit()-4.f};
    for (int j=0;j<14;++j) in(x,Uni+j)=values[j];
    // Random colors vary independently; zero/negative masks and degrees are explicit boundaries.
    if (x<BoundaryCount) {
      for (int j=0;j<18;++j) in(x,Coord+j)=edge[(x+j)%8];
      constant_texture(in,x,0,{edge[x%8],edge[(x/8)%8],edge[(x/32+3)%8],x%2?-0.f:edge[(x/16)%8]});
      constant_texture(in,x,1,{edge[(x+1)%8],edge[(x+2)%8],edge[(x+3)%8],edge[(x/8)%8]});
      // Nonnegative variance and positive padding keep the original division defined.
      constant_texture(in,x,3,{float(x%4)*.25f,float((x/4)%4)*.25f,float((x/16)%4)*.25f,1.f});
      constant_texture(in,x,4,{edge[(x+3)%8],edge[x%8],edge[(x+5)%8],edge[(x+6)%8]});
      constant_texture(in,x,5,{edge[x%8],.17f,.83f,.42f});
      constant_texture(in,x,8,{edge[(x/8)%8],.93f,.07f,.51f});
      constant_texture(in,x,7,{edge[(x+2)%8],edge[(x+4)%8],edge[(x+6)%8],.37f});
      in(x,Uni+8)=edge[(x/32)%8]; in(x,Uni+12)=edge[(x/4)%8];
      in(x,Uni+2)=edge[(x/16)%8]; in(x,Uni+13)=edge[(x+1)%8];
    }
  }
  // Fixed order and channel witnesses with no sharpening to obscure the mixes.
  for (int x=0;x<4;++x) {
    constant_texture(in,x,0,{.2f,.7f,.4f,-0.f});
    constant_texture(in,x,2,{.8f,.1f,.6f,1.f});
    constant_texture(in,x,6,{.5f,.9f,.05f,1.f});
    constant_texture(in,x,5,{.4f,.93f,.07f,1.f});
    constant_texture(in,x,7,{.8f,.1f,.2f,1.f});
    constant_texture(in,x,8,{.6f,.03f,.97f,1.f});
    in(x,Uni)=.05f; in(x,Uni+1)=.01f; in(x,Uni+2)=1.f;
    in(x,Uni+3)=.5f; in(x,Uni+4)=.1f; in(x,Uni+5)=.7f;
    in(x,Uni+6)=.2f; in(x,Uni+7)=.3f; in(x,Uni+8)=0.f; in(x,Uni+12)=.6f;
  }
  // Finite HDR supplied data makes left-to-right addition observably necessary.
  constant_texture(in,4,1,{0.f,0.f,0.f,1.f});
  const float ordered[]{1e8f,1.f,-1e8f,1.f,1.f,1.f,1.f,1.f,1.f};
  for (int c=0;c<3;++c) in(4,12+c*3+1)=1.f;
  for (int j=0;j<9;++j) { in(4,Coord+2*j)=ordered[j]; in(4,Coord+2*j+1)=0.f; }
  constant_texture(in,5,1,{.2f,.4f,.6f,0.f});
  constant_texture(in,6,0,{-.5f,.5f,1.5f,-0.f});
  constant_texture(in,6,4,{.9f,.25f,.1f,.7f});
  in(6,Uni+12)=0.f; in(6,Uni+8)=.5f; in(6,Uni+9)=0.f;
}
struct Report {
  std::string name; uint64_t cases=0,components=0,exact=0,failures=0;
  uint64_t input_checks=0,input_failures=0,input_bit_differences=0;
  double max_error=0.,input_max_error=0.;
  std::vector<std::string> messages;
  std::vector<std::pair<std::string,uint64_t>> witness_counts;
  void fail(const std::string &s) { ++failures; if (messages.size()<12) messages.push_back(s); }
};
static bool bits(float a,float b) { return std::memcmp(&a,&b,sizeof a)==0; }
static std::string quoted(const std::string &s) {
  std::ostringstream out; out<<'"';
  for (unsigned char c:s) {
    if (c=='"' || c=='\\') out<<'\\'<<c;
    else if (c=='\n') out<<"\\n";
    else if (c=='\r') out<<"\\r";
    else if (c=='\t') out<<"\\t";
    else if (c<32) out<<'?'; else out<<c;
  }
  out<<'"'; return out.str();
}
static void print_report(const Report &r) {
  std::cout<<"{\"name\":"<<quoted(r.name)<<",\"cases\":"<<r.cases
    <<",\"components\":"<<r.components<<",\"copied_components_bit_checks\":"<<r.exact
    <<",\"max_absolute_error\":"<<r.max_error<<",\"failures\":"<<r.failures
    <<",\"input_sample_checks\":"<<r.input_checks<<",\"input_sample_failures\":"<<r.input_failures
    <<",\"input_sample_max_abs_error\":"<<r.input_max_error<<",\"input_cpu_bit_differences\":"<<r.input_bit_differences<<",\"messages\":[";
  for (size_t j=0;j<r.messages.size();++j) { if (j) std::cout<<','; std::cout<<quoted(r.messages[j]); }
  std::cout<<"],\"witnesses\":{";
  for (size_t j=0;j<r.witness_counts.size();++j) {
    if (j) std::cout<<',';
    std::cout<<quoted(r.witness_counts[j].first)<<':'<<r.witness_counts[j].second;
  }
  std::cout<<"}}";
}
static sf::RGBA expr_sample(const Buffer<float> &in,Halide::Expr x,sf::Texture t,
                            const Halide::Expr &u,const Halide::Expr &v) {
  sf::RGBA out;
  for (int c=0;c<4;++c) {
    int k=int(t)*12+c*3;
    out[c]=Halide::strict_float((in(x,k)+u*in(x,k+1))+v*in(x,k+2));
  }
  return out;
}
static Report evaluate(int algorithm,const Buffer<float> &in,const Halide::Target &target,bool gpu) {
  const char *names[]{"RetouchFoggyMeanBlur","RetouchFoggyMergeMaskToAlpha","RetouchFoggyVariance",
    "RetouchFoggyProcessSimple","RetouchFoggyProcessSimpleWithMask","RetouchFoggyProcessAdvance"};
  Report r; r.name=names[algorithm];
  try {
    Halide::Var x("x"),p("profile");
    sf::UV uv{in(x,Coord),in(x,Coord+1)};
    sf::Uniforms u{in(x,Uni),in(x,Uni+1),in(x,Uni+2),in(x,Uni+3),in(x,Uni+4),in(x,Uni+5),
      in(x,Uni+6),in(x,Uni+7),in(x,Uni+8),in(x,Uni+9),in(x,Uni+10),in(x,Uni+11),in(x,Uni+12)};
    sf::Sampler sampler=[&](sf::Texture t,const Halide::Expr &a,const Halide::Expr &b) {
      return expr_sample(in,x,t,a,b);
    };
    int profiles=algorithm==0?2:algorithm<3?1:24;
    std::vector<sf::RGBA> results;
    for (int mode=0;mode<profiles;++mode) {
      sf::Config cfg{sf::Channel(mode%8),sf::Fetch(mode/8)};
      // Explicit provided framebuffer sample for math parity; no hardware fetch claim.
      sf::RGBA provided=expr_sample(in,x,sf::Texture::Source,uv[0],uv[1]);
      if (algorithm==0) {
        std::array<sf::RGBA,4> shifts;
        for (int j=0;j<4;++j) for (int c=0;c<4;++c) shifts[j][c]=in(x,Coord+2+4*j+c);
        results.push_back(sf::mean_blur(sampler,uv,shifts,mode!=0));
      } else if (algorithm==1) results.push_back(sf::merge_mask_to_alpha(sampler,uv));
      else if (algorithm==2) results.push_back(sf::variance(sampler,uv,in(x,Uni+13)));
      else if (algorithm==3) results.push_back(sf::process_simple(sampler,uv,u,cfg,provided));
      else if (algorithm==4) results.push_back(sf::process_simple_with_mask(sampler,uv,u,cfg,provided));
      else results.push_back(sf::process_advance(sampler,uv,u,cfg,provided));
    }
    sf::RGBA rgba;
    for (int c=0;c<4;++c) {
      rgba[c]=results.back()[c];
      for (int j=profiles-2;j>=0;--j) rgba[c]=Halide::select(p==j,results[j][c],rgba[c]);
    }
    // Independently export the actual callback inputs, before applying any port math.
    sf::RGBA input=expr_sample(in,x,sf::Texture::Source,uv[0],uv[1]);
    if (algorithm==1) input[3]=expr_sample(in,x,sf::Texture::Mask,uv[0],uv[1])[0];
    Halide::Func out;
    out(x,p)=Halide::Tuple(rgba[0],rgba[1],rgba[2],rgba[3],input[0],input[1],input[2],input[3]);
    if (gpu) {
      Halide::Var bx,by,tx,ty;
      out.gpu_tile(x,p,bx,by,tx,ty,16,4,Halide::TailStrategy::GuardWithIf);
    } else out.parallel(p).vectorize(x,8,Halide::TailStrategy::GuardWithIf);
    Halide::Realization actual=out.realize({Count,profiles},target);
    std::array<Buffer<float>,8> channels{actual[0],actual[1],actual[2],actual[3],actual[4],actual[5],actual[6],actual[7]};
    for (auto &b:channels) { b.device_sync(); b.copy_to_host(); }
    for (int mode=0;mode<profiles;++mode) for (int i=0;i<Count;++i) {
      reference::Result ref=reference::run(algorithm,mode,in,i); ++r.cases;
      F4 input_ref=reference::texture(in,i,0,in(i,Coord),in(i,Coord+1));
      if (algorithm==1) input_ref[3]=reference::texture(in,i,4,in(i,Coord),in(i,Coord+1))[0];
      for (int c=0;c<4;++c) {
        float sample=channels[4+c](i,mode);
        double input_error=std::abs(double(sample)-double(input_ref[c]));++r.input_checks;
        if (std::isfinite(input_error)) r.input_max_error=std::max(r.input_max_error,input_error);
        r.input_bit_differences+=!bits(sample,input_ref[c]);
        if (!std::isfinite(sample) || !std::isfinite(input_ref[c]) || input_error>Tolerance) {
          ++r.input_failures;
          std::ostringstream m; m<<"input profile="<<mode<<" sample="<<i<<" c="<<c<<" got="<<sample<<" expected="<<input_ref[c];
          r.fail(m.str());
        }
        ++r.components; float got=channels[c](i,mode), want=ref.color[c];
        bool exact=algorithm==1 || (algorithm>=3 && (c==3 || ref.early));
        double error=std::abs(double(got)-double(want));
        if (std::isfinite(error)) r.max_error=std::max(r.max_error,error);
        if (exact) ++r.exact;
        if (!std::isfinite(got) || !std::isfinite(want) || error>Tolerance || (exact && !bits(got,sample))) {
          std::ostringstream m; m<<"profile="<<mode<<" sample="<<i<<" c="<<c<<" got="<<got<<" expected="<<want<<" error="<<error;
          r.fail(m.str());
        }
      }
    }
  } catch (const std::exception &e) { r.fail(e.what()); }
  return r;
}
static Report validation(const Buffer<float> &in) {
  Report r; r.name="input_validation";
  sf::UV uv{.2f,.3f}; sf::Uniforms u;
  u={.1f,.1f,1.f,.5f,.1f,.7f,.2f,.3f,.4f,2.f,.3f,-.2f,.6f};
  sf::Sampler good=[](sf::Texture,const Halide::Expr &,const Halide::Expr &) { return sf::RGBA{.2f,.4f,.6f,.8f}; };
  auto rejects=[&](const char *label,auto fn) {
    ++r.cases; try { fn(); r.fail(std::string("accepted ")+label); }
    catch (const std::invalid_argument &) {} catch (const std::exception &e) { r.fail(e.what()); }
  };
  rejects("invalid channel",[&] { sf::process_simple(good,uv,u,{sf::Channel(8),sf::Fetch::Texture}); });
  rejects("invalid fetch",[&] { sf::process_simple(good,uv,u,{sf::Channel::R,sf::Fetch(3)}); });
  rejects("undefined scalar",[&] { sf::variance(good,uv,Halide::Expr()); });
  rejects("integer scalar",[&] { sf::variance(good,uv,Halide::Expr(1)); });
  rejects("Float64 scalar",[&] { sf::variance(good,uv,Halide::cast<double>(1.f)); });
  rejects("vector scalar",[&] { sf::variance(good,uv,Halide::Internal::Broadcast::make(Halide::Expr(1.f),4)); });
  rejects("missing callback",[&] { sf::merge_mask_to_alpha({},uv); });
  rejects("integer callback output",[&] {
    sf::Sampler bad=[](sf::Texture,const Halide::Expr &,const Halide::Expr &) { return sf::RGBA{0,0,0,0}; };
    sf::merge_mask_to_alpha(bad,uv);
  });
  rejects("integer coordinate",[&] { sf::merge_mask_to_alpha(good,{0,.3f}); });
  rejects("bad supplied framebuffer",[&] { sf::process_advance(good,uv,u,{sf::Channel::R,sf::Fetch::Mali},{0,0,0,0}); });
  // Oracle hand checks remain independent of the Halide expression implementation.
  ++r.cases;
  if (reference::blend(.2f,.8f,.5f)!=.5f || reference::clip(-1.f)!=0.f || reference::clip(2.f)!=1.f)
    r.fail("scalar oracle hand constants");
  (void)in; return r;
}
static Report witnesses(const Buffer<float> &in) {
  Report r; r.name="semantic_witnesses";
  auto require=[&](bool ok,const char *label) { ++r.cases; if (!ok) r.fail(label); };
  uint64_t mask_off=0,skin_off=0,degree_off=0,sharp_off=0,sharp_on=0,variance_clamp=0,weight_low=0,weight_high=0;
  for (int i=0;i<Count;++i) {
    auto tex=[&](int t) { return reference::texture(in,i,t,in(i,Coord),in(i,Coord+1)); };
    auto u=uniforms(in,i);
    mask_off+=tex(4)[1]<=0.f; skin_off+=tex(5)[0]<=0.f; degree_off+=tex(8)[0]<=0.f;
    sharp_off+=u.sharp_alpha<=0.f; sharp_on+=u.sharp_alpha>0.f;
    F4 a=tex(1),b=tex(2);
    for (int c=0;c<3;++c) { float d=(a[c]-b[c])*u.diff_factor; variance_clamp+=d*d>1.f; }
    for (int c=1;c<=4;c*=2) {
      float w=reference::weight(tex(0),b,u,c); weight_low+=w==0.f; weight_high+=w==1.f;
    }
  }
  require(mask_off>0,"no mask-zero/negative branch witnesses");
  require(skin_off>0,"no skin-zero/negative branch witnesses");
  require(degree_off>0,"no degree-zero/negative branch witnesses");
  require(sharp_off>0 && sharp_on>0,"no sharpening branch witnesses");
  require(variance_clamp>0,"no variance upper-clamp witnesses");
  require(weight_low>0 && weight_high>0,"no weight clamp witnesses");
  F4 r0=reference::run(5,0,in,0).color,r1=reference::run(5,1,in,0).color;
  F4 g=reference::run(5,2,in,0).color,b=reference::run(5,4,in,0).color;
  require(r0==r1,"fallback must equal CHANNEL_R");
  require(std::abs(r1[0]-g[0])>1e-4f && std::abs(g[0]-b[0])>1e-4f && std::abs(r1[0]-b[0])>1e-4f,"no channel-distinction witness");
  require(reference::run(5,3,in,0).color==r1 && reference::run(5,6,in,0).color==g,
          "macro precedence witness");
  // Swapping the final skin mix and feature mix would alter this exact source-order case.
  float degree=.6f,skin=.4f,feature=.8f*.7f;
  F4 src{.2f,.7f,.4f,-0.f},blur{.8f,.1f,.6f,1.f};
  // Derive the intermediate after the first mix from the independent staged result.
  float final=r0[0];
  float inner=(final-src[0]*(1.f-skin))/skin;
  float first=(inner-blur[0]*(feature*degree))/(1.f-feature*degree);
  float swapped=reference::blend(reference::blend(src[0],first,skin),blur[0],feature*degree);
  require(std::abs(final-swapped)>1e-3f,"advanced mix-order witness");
  // Literal 0.1111 differs from exact 1/9, including on a constant nonzero texture.
  int i=12; F4 mean=reference::run(0,0,in,i).color;
  float exact_ninth=reference::texture(in,i,1,in(i,Coord),in(i,Coord+1))[0];
  require(std::abs(mean[0]-exact_ninth)>5e-6f,"literal 0.1111 witness");
  // Every tap and XY/ZW uses independent coordinates and contributes RGB.
  bool changed=true;
  for (int tap=0;tap<9;++tap) {
    Buffer<float> altered=in.copy();
    altered(BoundaryCount,Coord+2*tap)+=.4f;
    float before=reference::run(0,0,in,BoundaryCount).color[0];
    float after=reference::run(0,0,altered,BoundaryCount).color[0];
    changed=changed && std::abs(after-before)>1e-7f;
  }
  require(changed,"all nine exact-coordinate tap witnesses");
  require(reference::run(0,0,in,4).color[0]==6.f*.1111f,"left-to-right blur sum hand witness");
  float reverse=0.f;
  for (int j=8;j>=0;--j) reverse=reverse+reference::texture(in,4,1,in(4,Coord+2*j),in(4,Coord+2*j+1))[0];
  require(std::abs(reverse*.1111f-reference::run(0,0,in,4).color[0])>.1f,"blur sum-order mutation witness");
  require(reference::run(0,1,in,5).color[0]==.2f,"zero-alpha blur epsilon witness");
  F4 sharpened=reference::run(3,0,in,6).color;
  require(sharpened[0]==-.25f && sharpened[2]==1.25f,"clamp sharp color before mix; no final clamp");
  F4 mask_sharpened=reference::run(4,0,in,6).color;
  require(mask_sharpened[0]==-.4375f && mask_sharpened[2]==1.4375f,"mask GREEN scales sharpening alpha");
  r.witness_counts={{"mask_nonpositive",mask_off},{"skin_nonpositive",skin_off},{"degree_nonpositive",degree_off},
    {"sharpness_nonpositive",sharp_off},{"sharpness_positive",sharp_on},{"variance_upper_clamp",variance_clamp},
    {"weight_lower_clamp",weight_low},{"weight_upper_clamp",weight_high},
    {"exact_coordinate_taps",9},{"blur_accumulation_order",1},{"advanced_mix_order",1},
    {"zero_alpha_blur",1},{"sharp_clamp_before_mix",1},{"mask_green_sharpness",1}};
  return r;
}
int main(int argc,char **argv) {
  if (argc!=2 || (std::string(argv[1])!="cpu" && std::string(argv[1])!="cuda" && std::string(argv[1])!="opencl")) {
    std::cout<<"{\"status\":\"FAIL\",\"failures\":[\"usage: foggy_contract cpu|cuda|opencl\"]}\n"; return 2;
  }
  std::string backend=argv[1]; bool gpu=backend!="cpu";
  Halide::Target target=Halide::get_host_target().with_feature(Halide::Target::StrictFloat);
  if (backend=="cuda") target.set_feature(Halide::Target::CUDA);
  if (backend=="opencl") target.set_feature(Halide::Target::OpenCL);
  Buffer<float> in(Count,Fields); fixtures(in);
  std::vector<Report> reports;
  reports.push_back(validation(in)); reports.push_back(witnesses(in));
  for (int algorithm=0;algorithm<6;++algorithm) reports.push_back(evaluate(algorithm,in,target,gpu));
  uint64_t failures=0,cases=0,components=0;
  for (const auto &r:reports) { failures+=r.failures; cases+=r.cases; components+=r.components; }
  std::cout<<std::setprecision(10)<<"{\"status\":"<<quoted(failures?"FAIL":"PASS")
    <<",\"backend\":"<<quoted(backend)<<",\"target\":"<<quoted(target.to_string())
    <<",\"gpu_tiled\":"<<(gpu?"true":"false")<<",\"host_fallback\":false,\"absolute_tolerance\":"<<Tolerance
    <<",\"random_samples_per_profile\":"<<RandomCount<<",\"boundary_samples_per_profile\":"<<BoundaryCount
    <<",\"cases\":"<<cases<<",\"components\":"<<components<<",\"failures\":"<<failures<<",\"groups\":[";
  for (size_t j=0;j<reports.size();++j) { if (j) std::cout<<','; print_report(reports[j]); }
  std::cout<<"]}\n"; return failures?1:0;
}
