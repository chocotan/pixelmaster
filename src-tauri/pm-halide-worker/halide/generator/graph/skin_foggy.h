#pragma once
#include "Halide.h"
#include <array>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pixelmaster::graph::skin_foggy {
using Halide::Expr;
using RGBA = std::array<Expr, 4>;
using UV = std::array<Expr, 2>;
// Names correspond literally to shader sampler uniforms; no binding inference.
enum class Texture { Source, Texture, MeanBlur, Variance, Mask, SkinMask,
                     MeanBlurWithMask, FaceMask, Degree };
using Sampler = std::function<RGBA(Texture, const Expr &, const Expr &)>;
// Bit flags preserve #if R / #elif G / #elif B precedence, including combinations.
enum class Channel { Default=0, R=1, G=2, RG=3, B=4, RB=5, GB=6, RGB=7 };
enum class Fetch { Texture, Adreno, Mali };
struct Config { Channel channel=Channel::Default; Fetch fetch=Fetch::Texture; };
// Caller supplies every uniform used by its selected main(); these are not GLSL defaults.
struct Uniforms {
  Expr u_blur_padding_val, u_padding_val, u_expand_factor;
  Expr u_degree_factor, u_degree_padding_val, u_feature_region_factor;
  Expr u_var_padding_factor, u_weight_mix_alpha, u_sharpness_alpha;
  Expr u_sharpness_factor, u_diff_maxthreshold, u_diff_minthreshold, u_degree;
};
namespace detail {
inline void f32(const Expr &e) {
  if (!e.defined() || e.type()!=Halide::Float(32))
    throw std::invalid_argument("foggy requires defined scalar Float32 expressions");
}
template<size_t N> inline void f32(const std::array<Expr,N> &v) { for (const auto &e:v) f32(e); }
inline void validate(Config c) {
  if (int(c.channel)<0 || int(c.channel)>7 || int(c.fetch)<0 || int(c.fetch)>2)
    throw std::invalid_argument("invalid foggy host macro selection");
}
inline RGBA sample(const Sampler &s, Texture t, const UV &uv) {
  f32(uv); if (!s) throw std::invalid_argument("foggy requires a sampler callback");
  RGBA v=s(t,uv[0],uv[1]); f32(v); return v;
}
// Local Let bindings keep repeated staged expressions linear in the shader size.
struct Stages {
  std::vector<std::pair<std::string,Expr>> values;
  Expr bind(Expr e) {
    auto n=Halide::Internal::unique_name("foggy_stage");
    values.emplace_back(n,Halide::strict_float(e));
    return Halide::Internal::Variable::make(Halide::Float(32),n);
  }
  RGBA finish(RGBA v) const {
    for (auto &e:v) for (auto i=values.rbegin();i!=values.rend();++i)
      e=Halide::Internal::Let::make(i->first,i->second,e);
    return v;
  }
};
inline Expr mix(Expr a,Expr b,Expr w) { return a*(1.f-w)+b*w; }
inline Expr weight(const RGBA &a,const RGBA &b,const Uniforms &u,Config cfg,Stages &s) {
  int bits=int(cfg.channel), c=(bits&1)?0:(bits&2)?1:(bits&4)?2:0;
  Expr ref=s.bind(Halide::min(a[c],b[c]+u.u_blur_padding_val)+u.u_padding_val);
  return s.bind(Halide::clamp(ref*u.u_expand_factor,0.f,1.f));
}
inline void uniforms(const Uniforms &u,bool advanced) {
  for (const auto &e:{u.u_blur_padding_val,u.u_padding_val,u.u_expand_factor,
      u.u_var_padding_factor,u.u_weight_mix_alpha,u.u_sharpness_alpha,
      u.u_sharpness_factor,u.u_diff_maxthreshold,u.u_diff_minthreshold}) f32(e);
  if (advanced) { f32(u.u_degree_factor); f32(u.u_degree_padding_val); f32(u.u_feature_region_factor); }
  else f32(u.u_degree);
}
inline RGBA source(const Sampler &s,const UV &uv,Config cfg,const RGBA &provided) {
  validate(cfg);
  if (cfg.fetch==Fetch::Texture) return sample(s,Texture::Source,uv);
  f32(uv); f32(provided); return provided;
}
} // namespace detail

// All APIs require finite supplied F32 data and finite selected intermediates.
// Blur alpha sums + 1e-5 and selected mean_var + padding must be nonzero;
// minthreshold <= maxthreshold. No implicit normalization or output clamps.
// Fetch Adreno/Mali consumes explicitly supplied framebuffer RGBA only; this is
// fragment math, not an implementation or validation of hardware fetch runtime.
inline RGBA mean_blur(const Sampler &sample,const UV &uv,
                      const std::array<RGBA,4> &shifts,bool use_alpha_weight) {
  using namespace detail;
  for (const auto &v:shifts) f32(v);
  std::array<RGBA,9> taps;
  taps[0]=detail::sample(sample,Texture::Texture,uv);
  for (int j=0;j<4;++j) {
    taps[1+2*j]=detail::sample(sample,Texture::Texture,{shifts[j][0],shifts[j][1]});
    taps[2+2*j]=detail::sample(sample,Texture::Texture,{shifts[j][2],shifts[j][3]});
  }
  Stages s; RGBA out{0.f,0.f,0.f,1.f};
  Expr sum_weight=taps[0][3];
  if (use_alpha_weight) {
    for (int j=1;j<9;++j) sum_weight=s.bind(sum_weight+taps[j][3]);
    sum_weight=s.bind(sum_weight+0.00001f);
  }
  for (int c=0;c<3;++c) {
    Expr sum=use_alpha_weight?s.bind(taps[0][c]*taps[0][3]):taps[0][c];
    for (int j=1;j<9;++j)
      sum=s.bind(sum+(use_alpha_weight?taps[j][c]*taps[j][3]:taps[j][c]));
    out[c]=s.bind(use_alpha_weight?mix(taps[0][c],sum/sum_weight,taps[0][3]):sum*0.1111f);
  }
  return s.finish(out);
}
inline RGBA merge_mask_to_alpha(const Sampler &s,const UV &uv) {
  RGBA src=detail::sample(s,Texture::Source,uv), mask=detail::sample(s,Texture::Mask,uv);
  return {src[0],src[1],src[2],mask[0]};
}
inline RGBA variance(const Sampler &sampler,const UV &uv,Expr u_diff_factor) {
  detail::f32(u_diff_factor);
  RGBA a=detail::sample(sampler,Texture::Texture,uv), b=detail::sample(sampler,Texture::MeanBlur,uv);
  detail::Stages s; RGBA out{0.f,0.f,0.f,1.f};
  for (int c=0;c<3;++c) {
    Expr diff=s.bind((a[c]-b[c])*u_diff_factor);
    out[c]=s.bind(Halide::min(diff*diff,1.f));
  }
  return s.finish(out);
}
namespace detail {
inline RGBA simple(const Sampler &sampler,const UV &uv,const Uniforms &u,Config cfg,
                   const RGBA &provided,bool masked) {
  uniforms(u,false);
  RGBA src=source(sampler,uv,cfg,provided);
  RGBA blur=sample(sampler,Texture::MeanBlur,uv), var=sample(sampler,Texture::Variance,uv);
  Expr mask=masked?sample(sampler,Texture::Mask,uv)[1]:Expr(1.f);
  Stages s;
  Expr by_color=weight(src,blur,u,cfg,s);
  Expr mean=s.bind((var[0]+var[1]+var[2])*0.3333f);
  Expr by_var=s.bind(1.f-mean/(mean+u.u_var_padding_factor));
  Expr ref=s.bind(mix(1.f,by_var,u.u_weight_mix_alpha));
  Expr w=s.bind(ref*by_color*u.u_degree);
  if (masked) w=s.bind(w*mask);
  Expr diff=s.bind(u.u_sharpness_factor*(src[1]-blur[1]));
  diff=s.bind(Halide::clamp(diff,u.u_diff_minthreshold,u.u_diff_maxthreshold));
  Expr alpha=masked?s.bind(u.u_sharpness_alpha*mask):u.u_sharpness_alpha;
  RGBA out=src;
  for (int c=0;c<3;++c) {
    Expr res=s.bind(mix(src[c],blur[c],w));
    Expr sharp=s.bind(Halide::clamp(res+diff,0.f,1.f));
    res=s.bind(Halide::select(u.u_sharpness_alpha>0.f,mix(res,sharp,alpha),res));
    out[c]=masked?Halide::select(mask>0.f,res,src[c]):res;
  }
  return s.finish(out);
}
} // namespace detail
inline RGBA process_simple(const Sampler &s,const UV &uv,const Uniforms &u,
                           Config cfg={},const RGBA &provided_src={0.f,0.f,0.f,0.f}) {
  return detail::simple(s,uv,u,cfg,provided_src,false);
}
inline RGBA process_simple_with_mask(const Sampler &s,const UV &uv,const Uniforms &u,
                           Config cfg={},const RGBA &provided_src={0.f,0.f,0.f,0.f}) {
  return detail::simple(s,uv,u,cfg,provided_src,true);
}
inline RGBA process_advance(const Sampler &sampler,const UV &uv,const Uniforms &u,
                           Config cfg={},const RGBA &provided_src={0.f,0.f,0.f,0.f}) {
  using namespace detail;
  uniforms(u,true);
  RGBA src=source(sampler,uv,cfg,provided_src);
  RGBA skin=sample(sampler,Texture::SkinMask,uv), degree=sample(sampler,Texture::Degree,uv);
  RGBA blur=sample(sampler,Texture::MeanBlur,uv), var=sample(sampler,Texture::Variance,uv);
  RGBA masked=sample(sampler,Texture::MeanBlurWithMask,uv), face=sample(sampler,Texture::FaceMask,uv);
  Stages s;
  Expr face_weight=s.bind(Halide::min(Halide::max(face[1],skin[0]*(u.u_degree_factor*degree[0]+u.u_degree_padding_val)),skin[0]));
  Expr protect=s.bind(1.f-face[2]), feature=s.bind(face[0]*u.u_feature_region_factor);
  Expr by_color=weight(src,masked,u,cfg,s);
  by_color=s.bind(Halide::max(face_weight,by_color));
  Expr mean=s.bind((var[0]+var[1]+var[2])*0.3333f);
  Expr by_var=s.bind(1.f-mean/(mean+u.u_var_padding_factor));
  Expr ref=s.bind(mix(face_weight,by_var,u.u_weight_mix_alpha));
  Expr w=s.bind(ref*by_color*degree[0]);
  Expr alpha=s.bind(u.u_sharpness_alpha*degree[0]*skin[0]);
  Expr diff=s.bind(u.u_sharpness_factor*(src[1]-blur[1]));
  diff=s.bind(Halide::clamp(diff,u.u_diff_minthreshold,u.u_diff_maxthreshold));
  RGBA out=src;
  for (int c=0;c<3;++c) {
    Expr res=s.bind(mix(src[c],masked[c],w*protect));
    res=s.bind(mix(res,blur[c],feature*degree[0]));
    res=s.bind(mix(src[c],res,skin[0]));
    res=s.bind(Halide::select(degree[0]>0.f,res,src[c]));
    Expr sharp=s.bind(Halide::clamp(res+diff,0.f,1.f));
    res=s.bind(Halide::select(alpha>0.f,mix(res,sharp,alpha),res));
    out[c]=Halide::select(skin[0]>0.f,res,src[c]);
  }
  return s.finish(out);
}
} // namespace pixelmaster::graph::skin_foggy
