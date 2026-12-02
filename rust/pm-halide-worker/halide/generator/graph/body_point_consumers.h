#pragma once
#include "uv_remap.h"

namespace pixelmaster::graph::body_point_consumers {
using uv_remap::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;
using uv_remap::Sampling;
using uv_remap::Result;
using Stage = uv_remap::detail::Stage;
using FixedPoints = std::array<UVExpr, 6>;
using FixedDegrees = std::array<Expr, 6>;

// Call on a host-exported valid value; no kernel-side require/error handler.
inline void check_valid(bool valid) {
  if (!valid) throw std::domain_error("body point consumer: selected F32/domain invalid");
}
namespace detail {
inline void types(UVExpr uv, Expr scale, Expr aspect, const Sampling &sampling) {
  uv_remap::detail::types(uv);
  uv_remap::detail::f32_type(scale);
  uv_remap::detail::f32_type(aspect);
  uv_remap::detail::validate(sampling);
}
inline UVExpr offset(Stage &s, UVExpr uv, UVExpr src, UVExpr dst,
                     Expr degree, Expr scale, Expr aspect, Expr zoom, bool refresh,
                     Expr enabled, Expr *selected_out=nullptr) {
  Stage distance;
  src=distance.inputs(src); dst=distance.inputs(dst); aspect=distance.let(aspect);
  UVExpr diff{distance.sub(dst[0],src[0]),distance.sub(dst[1],src[1])};
  Expr nx=distance.mul(diff[0],aspect);
  Expr threshold=distance.add(distance.mul(nx,nx),distance.mul(diff[1],diff[1]));
  UVExpr cur{distance.sub(uv[0],src[0]),distance.sub(uv[1],src[1])};
  nx=distance.mul(cur[0],aspect);
  Expr current=distance.add(distance.mul(nx,nx),distance.mul(cur[1],cur[1]));
  Expr selected=threshold>current;
  Stage branch;
  degree=branch.let(degree); scale=branch.let(scale);
  UVExpr ref{branch.mul(diff[0],degree),branch.mul(diff[1],degree)};
  // GLSL sqrt/cos are native F32, never passed to the F64-to-F32 intrinsic.
  Expr ratio=branch.let(Halide::sqrt(branch.div(current,threshold)));
  Expr factor=branch.mul(branch.add(branch.let(Halide::cos(branch.mul(ratio,3.14159265359f))),1.f),.5f);
  UVExpr result;
  for(int k=0;k<2;++k) result[k]=branch.mul(branch.mul(branch.mul(ref[k],factor),scale),scale);
  if(refresh) {
    Expr smooth=uv_remap::detail::smooth(branch,uv);
    zoom=branch.let(zoom);
    for(auto &v:result) v=branch.mul(branch.mul(v,smooth),zoom);
  }
  distance.valid=distance.valid && Halide::select(selected,branch.seal(branch.valid),Halide::cast<bool>(true));
  s.valid=s.valid && Halide::select(enabled,distance.seal(distance.valid),Halide::cast<bool>(true));
  if(selected_out) *selected_out=distance.seal(selected);
  for(auto &v:result) v=s.let(Halide::select(enabled,distance.seal(Halide::select(selected,branch.seal(v),Expr(0.f))),Expr(0.f)));
  return result;
}
inline Result finish(Stage &s, const Sampler &sampler, UVExpr original, UVExpr at,
                     bool uvmap, const Sampling &sampling) {
  RGBA c=uvmap?s.sample(sampler,at):uv_remap::detail::image(s,sampler,at,sampling);
  if(uvmap) for(int k=0;k<2;++k) c[k]=s.add(c[k],s.sub(at[k],original[k]));
  return s.finish(c,at);
}
} // namespace detail

// An optional fresh caller-owned Stage can seal callback traces with scope->seal().
inline Result body_liquid(const Sampler &sampler, UVExpr original,
                          const FixedPoints &src, const FixedPoints &dst,
                          const FixedDegrees &degrees, int valid_count,
                          Expr scale, Expr inverse_aspect, bool uvmap=false,
                          Sampling sampling={}, Stage *scope=nullptr) {
  if(valid_count<0 || valid_count>6) throw std::invalid_argument("BodyLiquid valid count must be 0..6");
  detail::types(original,scale,inverse_aspect,sampling);
  for(int i=0;i<6;++i) { uv_remap::detail::types(src[i]); uv_remap::detail::types(dst[i]); uv_remap::detail::f32_type(degrees[i]); }
  Stage local; Stage &s=scope?*scope:local;
  original=s.inputs(original);
  UVExpr total{Expr(0.f),Expr(0.f)};
  for(int i=0;i<valid_count;++i) {
    UVExpr d=detail::offset(s,original,src[i],dst[i],degrees[i],scale,inverse_aspect,Expr(1.f),false,Halide::cast<bool>(true));
    for(int k=0;k<2;++k) total[k]=s.add(total[k],d[k]);
  }
  Expr smooth=uv_remap::detail::smooth(s,original);
  UVExpr at;
  for(int k=0;k<2;++k) at[k]=s.sub(original[k],s.mul(total[k],smooth));
  return detail::finish(s,sampler,original,at,uvmap,sampling);
}

inline Result body_self_refresh(const Sampler &sampler, UVExpr original,
                               const std::vector<UVExpr> &src, const std::vector<UVExpr> &dst,
                               const std::vector<Expr> &degrees, Expr scale, Expr inverse_aspect,
                               Expr zoom, int point_container_count=25, bool uvmap=false,
                               Sampling sampling={}, Stage *scope=nullptr) {
  if(point_container_count<=0 || src.size()!=size_t(point_container_count) || dst.size()!=src.size() || degrees.size()!=src.size())
    throw std::invalid_argument("SelfRefresh requires positive matching compile topology");
  detail::types(original,scale,inverse_aspect,sampling); uv_remap::detail::f32_type(zoom);
  for(size_t i=0;i<src.size();++i) { uv_remap::detail::types(src[i]); uv_remap::detail::types(dst[i]); uv_remap::detail::f32_type(degrees[i]); }
  Stage local; Stage &s=scope?*scope:local;
  original=s.inputs(original); UVExpr at=original;
  for(int i=0;i<point_container_count;++i) {
    Expr selected;
    UVExpr d=detail::offset(s,at,src[i],dst[i],degrees[i],scale,inverse_aspect,zoom,true,Halide::cast<bool>(true),&selected);
    // Preserve the source's skipped branch (including signed zero).
    for(int k=0;k<2;++k) at[k]=s.let(Halide::select(selected,s.sub(at[k],d[k]),at[k]));
  }
  return detail::finish(s,sampler,original,at,uvmap,sampling);
}
} // namespace pixelmaster::graph::body_point_consumers
