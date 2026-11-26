#pragma once
#include "uv_remap.h"

namespace pixelmaster::graph::body_protection_consumers {
using uv_remap::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;
using uv_remap::Sampling;
using uv_remap::Result;
using uv_remap::detail::Stage;

// Host consumes the exported valid lane after realization; never emit errors in GPU IR.
inline void check_valid(bool valid) {
  if (!valid) throw std::invalid_argument("body protection selected arithmetic is outside finite F32 domain");
}
struct BodyMultipleParameters {
  size_t point_count = 25; // POINT_CONTAINER_COUNT defaults to 25; explicit positive counts have no artificial cap.
  std::vector<UVExpr> src_points = std::vector<UVExpr>(25, {Expr(0.f), Expr(0.f)});
  std::vector<UVExpr> dst_points = std::vector<UVExpr>(25, {Expr(0.f), Expr(0.f)});
  std::vector<Expr> size = std::vector<Expr>(25, Expr(1.f));
  std::vector<Expr> degrees = std::vector<Expr>(25, Expr(0.f));
  Expr inv_aspect_ratio = Expr(1.f), zoom = Expr(1.f), edge_suppression = Expr(1.f);
  int x_protect = 0, y_protect = 0;
};

inline Result body_multiple_degree_liquid(const Sampler &src, const Sampler &mask,
    UVExpr uv, const BodyMultipleParameters &p, bool enable_protectmask,
    bool enable_uvmap, Sampling sampling = {}) {
  namespace d = uv_remap::detail;
  d::types(uv); d::validate(sampling);
  d::f32_type(p.inv_aspect_ratio); d::f32_type(p.zoom); d::f32_type(p.edge_suppression);
  if (!p.point_count || p.src_points.size()!=p.point_count || p.dst_points.size()!=p.point_count ||
      p.size.size()!=p.point_count || p.degrees.size()!=p.point_count)
    throw std::invalid_argument("POINT_CONTAINER_COUNT must be positive and match every supplied array");
  for (size_t k=0;k<p.point_count;++k) {
    d::types(p.src_points[k]); d::types(p.dst_points[k]); d::f32_type(p.size[k]); d::f32_type(p.degrees[k]);
  }
  Stage s;
  uv=s.inputs(uv); UVExpr at=uv;
  RGBA mask_value{Expr(0.f),Expr(0.f),Expr(0.f),Expr(0.f)};
  if (enable_protectmask) {
    if (!mask) throw std::invalid_argument("missing protection sampler");
    mask_value=mask(uv[0],uv[1]); d::types(mask_value);
  }
  Expr inv=s.let(p.inv_aspect_ratio);
  for (size_t k=0;k<p.point_count;++k) {
    UVExpr sp=s.inputs(p.src_points[k]), dp=s.inputs(p.dst_points[k]);
    UVExpr delta{s.sub(dp[0],sp[0]),s.sub(dp[1],sp[1])};
    Expr tx=s.mul(delta[0],inv);
    Expr threshold=s.add(s.mul(tx,tx),s.mul(delta[1],delta[1]));
    UVExpr cur{s.sub(at[0],sp[0]),s.sub(at[1],sp[1])};
    Expr cx=s.mul(cur[0],inv);
    Expr dist=s.add(s.mul(cx,cx),s.mul(cur[1],cur[1]));
    Expr active=threshold>dist;
    Stage b;
    Expr size=b.let(p.size[k]), degree=b.let(p.degrees[k]);
    UVExpr ref{b.mul(delta[0],size),b.mul(delta[1],size)};
    Expr ratio=b.let(Halide::sqrt(b.div(dist,threshold)));
    Expr factor=b.mul(b.add(b.let(Halide::cos(b.mul(ratio,Expr(3.14159265359f)))),1.f),.5f);
    UVExpr off;
    for (int j=0;j<2;++j) {
      Expr first=b.mul(b.mul(ref[j],factor),degree);
      // Retain the source's sign and left association in both degree branches.
      off[j]=b.mul(first,Halide::select(degree<0.f,-degree,degree));
    }
    for (int j=0;j<2;++j) if ((j==0?p.x_protect:p.y_protect)==1) {
      Expr edge=b.let(p.edge_suppression);
      Expr f=b.sub(b.mul(edge,.5f),Halide::abs(b.mul(edge,b.sub(at[j],.5f))));
      f=b.let(Halide::clamp(f,0.f,1.f));
      for (auto &v:off) v=b.mul(v,f);
    }
    if (enable_protectmask) {
      Expr protect=b.sub(1.f,b.let(mask_value[0]));
      for (auto &v:off) v=b.mul(v,protect);
    }
    Expr zoom=b.let(p.zoom);
    UVExpr next{b.sub(at[0],b.mul(off[0],zoom)),b.sub(at[1],b.mul(off[1],zoom))};
    s.valid=s.valid&&Halide::select(active,b.seal(b.valid),Halide::cast<bool>(true));
    for (int j=0;j<2;++j) at[j]=s.let(Halide::select(active,b.seal(next[j]),at[j]));
  }
  RGBA color=enable_uvmap?s.sample(src,at):d::image(s,src,at,sampling);
  if (enable_uvmap) for(int j=0;j<2;++j) color[j]=s.add(color[j],s.sub(at[j],uv[j]));
  return s.finish(color,at);
}

inline Result enhance_breast(const Sampler &src, const Sampler &mask, UVExpr uv,
    UVExpr norm_center, Expr radius, Expr scale, UVExpr aspect_ratio,
    bool enable_protectmask, bool enable_uvmap, Sampling sampling = {}) {
  namespace d = uv_remap::detail;
  d::types(uv); d::types(norm_center); d::types(aspect_ratio);
  d::f32_type(radius); d::f32_type(scale); d::validate(sampling);
  Stage s;
  uv=s.inputs(uv); norm_center=s.inputs(norm_center); aspect_ratio=s.inputs(aspect_ratio);
  s.valid=s.valid&&aspect_ratio[0]>0.f&&aspect_ratio[1]>0.f;
  UVExpr cur{s.div(uv[0],aspect_ratio[0]),s.div(uv[1],aspect_ratio[1])};
  RGBA mask_value{Expr(1.f),Expr(1.f),Expr(1.f),Expr(1.f)};
  if(enable_protectmask) {
    if(!mask) throw std::invalid_argument("missing protection sampler");
    mask_value=mask(uv[0],uv[1]); d::types(mask_value);
  }
  UVExpr delta{s.sub(cur[0],norm_center[0]),s.sub(cur[1],norm_center[1])};
  Expr dist=s.let(Halide::sqrt(s.add(s.mul(delta[0],delta[0]),s.mul(delta[1],delta[1]))));
  radius=s.let(radius); Expr active=dist<radius;
  Stage b;
  Expr weight=b.div(dist,radius);
  weight=b.sub(1.f,b.mul(b.mul(b.let(scale),b.sub(1.f,b.mul(weight,weight))),b.sub(1.f,b.let(mask_value[0]))));
  UVExpr res{b.add(norm_center[0],b.mul(delta[0],weight)),b.add(norm_center[1],b.mul(delta[1],weight))};
  s.valid=s.valid&&Halide::select(active,b.seal(b.valid),Halide::cast<bool>(true));
  UVExpr at;
  for(int j=0;j<2;++j) at[j]=s.mul(s.let(Halide::select(active,b.seal(res[j]),cur[j])),aspect_ratio[j]);
  RGBA color=enable_uvmap?s.sample(src,at):d::image(s,src,at,sampling);
  if(enable_uvmap) for(int j=0;j<2;++j) color[j]=s.add(color[j],s.sub(at[j],uv[j]));
  return s.finish(color,at);
}
} // namespace pixelmaster::graph::body_protection_consumers
