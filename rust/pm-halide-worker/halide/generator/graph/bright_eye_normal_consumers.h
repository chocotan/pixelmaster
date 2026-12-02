#pragma once
#include "bright_eye_consumers_shared.h"

namespace pixelmaster::graph::bright_eye_normal_consumers {
using namespace bright_eye_consumers_shared;
struct Uniforms { Expr alpha, sharp_alpha, threshold, factor, dx, dy, sat_factor; };
struct Result { RGBA rgba; Expr valid; };
inline void check_valid(bool valid) {
  if (!valid) throw std::domain_error("bright-eye normal: selected F32 arithmetic invalid");
}
namespace detail {
inline void types(const Uniforms &u) {
  for (const auto &x : {u.alpha,u.sharp_alpha,u.threshold,u.factor,u.dx,u.dy,u.sat_factor})
    uv_remap::detail::f32_type(x);
}
// All lets stay in the caller's scope (also for sampler traces); only the
// validity contribution of source-selected arithmetic enters the result.
inline Expr truth() { return Halide::cast<bool>(true); }
inline void gate(Stage &s, Expr before, Expr selected) {
  s.valid = before && Halide::select(selected,s.valid,truth());
}
inline RGB normal_rgb(Stage &s, const RGB &src, Expr eye, Expr extra,
                      bool has_extra, const Sampler &source, const Sampler &lut,
                      UV uv, const Uniforms &u) {
  RGB curve_color=curve(s,lut,src), res;
  Expr gray=s.add(s.add(s.mul(src[0],.298912f),s.mul(src[1],.586611f)),s.mul(src[2],.114478f));
  for(int c=0;c<3;++c) res[c]=mix(s,src[c],curve_color[c],gray);
  Expr sharp_alpha=s.let(u.sharp_alpha), before=s.valid;
  s.valid=truth();
  RGB sharp_color=sharp(s,src,res,source,uv,u.dx,u.dy,u.threshold,u.factor);
  Expr weight=has_extra?s.mul(s.mul(sharp_alpha,extra),eye):s.mul(sharp_alpha,eye);
  for(int c=0;c<3;++c) res[c]=s.let(Halide::select(sharp_alpha>0.f,mix(s,res[c],sharp_color[c],weight),res[c]));
  gate(s,before,sharp_alpha>0.f);
  Expr alpha=s.let(u.alpha);
  Expr final_weight=has_extra?s.mul(s.mul(alpha,extra),eye):s.mul(alpha,eye);
  for(int c=0;c<3;++c) res[c]=mix(s,src[c],res[c],final_weight);
  return res;
}
inline RGB saturation(Stage &s, RGB c, Expr factor) {
  const std::array<Expr,4> a{c[2],c[1],Expr(-1.f),Expr(2.f/3.f)};
  const std::array<Expr,4> b{c[1],c[2],Expr(0.f),Expr(-1.f/3.f)};
  Expr t=s.let(Halide::select(c[2]<=c[1],1.f,0.f));
  std::array<Expr,4> p,q;
  for(int k=0;k<4;++k) p[k]=mix(s,a[k],b[k],t);
  t=s.let(Halide::select(p[0]<=c[0],1.f,0.f));
  const std::array<Expr,4> qa{p[0],p[1],p[3],c[0]},qb{c[0],p[1],p[2],p[0]};
  for(int k=0;k<4;++k) q[k]=mix(s,qa[k],qb[k],t);
  Expr d=s.sub(q[0],s.let(Halide::min(q[3],q[1])));
  Expr h=s.let(Halide::abs(s.add(q[2],s.div(s.sub(q[3],q[1]),s.add(s.mul(6.f,d),1.e-10f)))));
  Expr sat=s.div(d,s.add(q[0],1.e-10f));
  sat=s.let(Halide::clamp(s.mul(sat,s.let(factor)),0.f,1.f));
  RGB out; const float offsets[3]={0.f,4.f,2.f};
  for(int k=0;k<3;++k) {
    Expr x=s.add(s.mul(h,6.f),offsets[k]);
    Expr mod=s.sub(x,s.mul(6.f,s.let(Halide::floor(s.div(x,6.f)))));
    Expr rgb=s.let(Halide::clamp(s.sub(s.let(Halide::abs(s.sub(mod,3.f))),1.f),0.f,1.f));
    out[k]=s.mul(q[0],mix(s,Expr(1.f),rgb,sat));
  }
  return out;
}
// Explicit host variant dispatch only; no source execution engine.
inline Result apply(const Sampler &source, const Sampler &mask, const Sampler &lut,
                    UV src_uv, UV mask_uv, const Uniforms &u, const Sampler &extra,
                    UV extra_uv, ExtraMask selector, const Sampler &pupil,
                    bool has_extra, bool has_saturation, Stage *scope) {
  types(u); uv_remap::detail::types(src_uv); uv_remap::detail::types(mask_uv);
  if(has_extra) { uv_remap::detail::types(extra_uv); Stage type_scope;
    (void)extra_weight(type_scope,{Expr(0.f),Expr(0.f),Expr(0.f),Expr(0.f)},selector); }
  Stage local; Stage &s=scope?*scope:local;
  src_uv=s.inputs(src_uv); mask_uv=s.inputs(mask_uv);
  RGBA src=s.inputs(sample(s,source,src_uv));
  Expr eye=s.let(sample(s,mask,mask_uv)[0]);
  RGBA pupil_sample;
  if(has_saturation) pupil_sample=sample(s,pupil,mask_uv);
  Expr root_valid=s.valid; s.valid=truth();
  Expr extra_value=has_extra?extra_weight(s,sample(s,extra,extra_uv),selector):Expr(1.f);
  Expr extra_valid=s.valid; s.valid=truth();
  RGB rgb{src[0],src[1],src[2]};
  RGB res=normal_rgb(s,rgb,eye,extra_value,has_extra,source,lut,src_uv,u);
  if(has_saturation) {
    res=saturation(s,res,u.sat_factor);
    Expr pupil_r=s.let(pupil_sample[0]), weight=s.mul(eye,pupil_r);
    for(int c=0;c<3;++c) res[c]=mix(s,src[c],res[c],weight);
  }
  if(has_extra) gate(s,extra_valid,extra_value>0.f);
  gate(s,root_valid,eye>.05f);
  Expr active=has_extra?(eye>.05f && extra_value>0.f):eye>.05f;
  RGBA out=src;
  for(int c=0;c<3;++c) out[c]=s.seal(Halide::select(active,res[c],src[c]));
  out[3]=s.seal(src[3]);
  return {out,s.seal(s.valid)};
}
} // namespace detail
// scope, if provided, must be fresh; seal callback coordinates with scope->seal.
inline Result normal(const Sampler &source, const Sampler &mask, const Sampler &lut,
                     UV src_uv, UV mask_uv, const Uniforms &u, Stage *scope=nullptr) {
  return detail::apply(source,mask,lut,src_uv,mask_uv,u,{}, {},ExtraMask::Default,{},false,false,scope);
}
inline Result normal_extra(const Sampler &source, const Sampler &mask, const Sampler &lut,
                           const Sampler &extra, UV src_uv, UV mask_uv, UV extra_uv,
                           const Uniforms &u, ExtraMask selector=ExtraMask::Default, Stage *scope=nullptr) {
  return detail::apply(source,mask,lut,src_uv,mask_uv,u,extra,extra_uv,selector,{},true,false,scope);
}
inline Result pupil_saturation(const Sampler &source, const Sampler &mask, const Sampler &lut,
                               const Sampler &pupil, UV src_uv, UV mask_uv,
                               const Uniforms &u, Stage *scope=nullptr) {
  return detail::apply(source,mask,lut,src_uv,mask_uv,u,{}, {},ExtraMask::Default,pupil,false,true,scope);
}
} // namespace pixelmaster::graph::bright_eye_normal_consumers
