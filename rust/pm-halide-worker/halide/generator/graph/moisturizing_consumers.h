#pragma once
#include "uv_remap.h"
#include "lut_atlas.h"

namespace pixelmaster::graph::moisturizing_consumers {
using Halide::Expr;
using RGBA = uv_remap::RGBA;
using UV = uv_remap::UVExpr;
using Sampler = uv_remap::Sampler;
using Mask = lut_atlas::Mask; // Exact source #if/#elif order, including Default.
struct Result { RGBA rgba; Expr valid; };
namespace detail {
using Stage = uv_remap::detail::Stage;
inline RGBA sample(const Sampler &sampler, UV uv) {
  if (!sampler) throw std::invalid_argument("moisturizing sampler required");
  RGBA c = sampler(uv[0], uv[1]);
  uv_remap::detail::types(c); // Unconsumed channels need types, not finite values.
  return c;
}
inline void selector(Mask m) {
  if (int(m)<0 || int(m)>int(Mask::Default))
    throw std::invalid_argument("invalid moisturizing mask selector");
}
inline Expr mask(Stage &s, const RGBA &c, Mask m) {
  selector(m);
  constexpr int channels[] = {1,2,4,8,3,5,9,6,10,12,7,11,13,14,15,1};
  int bits=channels[int(m)], count=0;
  Expr w;
  for (int k=0;k<4;++k) if (bits & (1<<k)) {
    Expr v=s.let(c[k]);
    w=count++ ? s.add(w,v) : v;
  }
  return count==1 ? w : s.let(Halide::clamp(w,0.f,1.f));
}
inline Expr mix(Stage &s, Expr a, Expr b, Expr t) {
  return s.add(s.mul(a,s.sub(1.f,t)),s.mul(b,t));
}
inline Expr row(Stage &s, const std::array<Expr,3> &c, float a, float b, float d) {
  return s.add(s.add(s.mul(a,c[0]),s.mul(b,c[1])),s.mul(d,c[2]));
}
inline Result finish(Stage &s, RGBA rgba) {
  for (auto &v:rgba) v=s.seal(v);
  return {rgba,s.seal(s.valid)};
}
inline Result process(const Sampler &src, const Sampler &weight, const Sampler &beauty,
                      UV uv, Expr degree, const Sampler *mask1, Mask m,
                      const Sampler *mask2, Mask e) {
  uv_remap::detail::types(uv); uv_remap::detail::f32_type(degree);
  Stage s;
  uv=s.inputs(uv);
  RGBA color=s.inputs(sample(src,uv));
  Expr w1,w2;
  if(mask1) w1=mask(s,sample(*mask1,uv),m);
  if(mask2) w2=mask(s,sample(*mask2,uv),e);
  RGBA weights=sample(weight,uv);
  Expr p=s.mul(s.let(weights[0]),s.let(degree));
  if(mask1) p=s.mul(p,w1);
  if(mask2) p=s.mul(p,w2);
  Stage branch;
  Expr dog=branch.let(weights[1]);
  std::array<Expr,3> rgb{color[0],color[1],color[2]};
  Expr y=row(branch,rgb,.299f,.587f,.114f);
  Expr u=row(branch,rgb,-.169f,-.331f,.5f);
  Expr v=row(branch,rgb,.5f,-.419f,-.081f);
  RGBA lookup=sample(beauty,{y,Expr(.5f)});
  Expr ref=branch.let(lookup[0]);
  Expr y1=mix(branch,y,ref,dog), y2=mix(branch,y,y1,p);
  std::array<Expr,3> yuv{y2,u,v};
  RGBA adjusted{row(branch,yuv,1.f,-.00093f,1.401687f),
                row(branch,yuv,1.f,-.3437f,-.71417f),
                row(branch,yuv,1.f,1.77216f,.00099f),color[3]};
  for(int k=0;k<3;++k) color[k]=Halide::select(p>0.f,branch.seal(adjusted[k]),color[k]);
  s.valid=s.valid && Halide::select(p>0.f,branch.seal(branch.valid),Halide::cast<bool>(true));
  return finish(s,color);
}
} // namespace detail

// Source non-fetch paths only. Callbacks own addressing/filtering and must be safe
// for speculative evaluation. Every callback component must be scalar F32; only
// consumed channels and source-selected arithmetic must be finite. No RGB clamp.
// Host must realize valid, copy_to_host, and reject false before using results.
// StrictFloat, RNE, F64-capable GPU; OpenCL also CLDoubles. The arithmetic profile
// preserves literal GLSL operation order; GL computed comparison is absolute 5e-5,
// without promising computed RGB zero signs. Source bypass and alpha copy bits.
inline Result process(const Sampler &src, const Sampler &weight, const Sampler &beauty,
                      UV uv, Expr degree) {
  return detail::process(src,weight,beauty,uv,degree,nullptr,Mask::Default,nullptr,Mask::Default);
}
inline Result process_with_mask(const Sampler &src, const Sampler &weight, const Sampler &beauty,
                                const Sampler &mask, UV uv, Expr degree, Mask selector) {
  detail::selector(selector);
  return detail::process(src,weight,beauty,uv,degree,&mask,selector,nullptr,Mask::Default);
}
inline Result process_with_two_mask(const Sampler &src, const Sampler &weight, const Sampler &beauty,
                                    const Sampler &mask, const Sampler &extra, UV uv, Expr degree,
                                    Mask selector, Mask extra_selector) {
  detail::selector(selector); detail::selector(extra_selector);
  return detail::process(src,weight,beauty,uv,degree,&mask,selector,&extra,extra_selector);
}
inline Result weight_data(const Sampler &src, const Sampler &blur, const Sampler &skin,
                          const Sampler &hardlight, UV uv) {
  uv_remap::detail::types(uv);
  detail::Stage s; uv=s.inputs(uv);
  RGBA color=detail::sample(src,uv);
  UV skin_uv{s.let(color[2]),s.let(color[0])};
  Expr skin_mask=s.let(detail::sample(skin,skin_uv)[0]);
  detail::Stage branch;
  Expr y=branch.let(color[3]);
  Expr blur_y=branch.let(detail::sample(blur,uv)[3]);
  Expr q1=branch.sub(1.f,blur_y);
  Expr ref=branch.let(Halide::min(1.f,Halide::max(0.f,branch.sub(branch.add(y,branch.mul(2.f,q1)),1.f))));
  ref=branch.mul(branch.add(ref,y),.5f);
  Expr res_weight=branch.let(detail::sample(hardlight,{ref,Expr(.5f)})[0]);
  Expr green=branch.sub(1.f,res_weight);
  s.valid=s.valid && Halide::select(skin_mask>0.f,branch.seal(branch.valid),Halide::cast<bool>(true));
  return detail::finish(s,{skin_mask,Halide::select(skin_mask>0.f,branch.seal(green),Expr(0.f)),Expr(0.f),Expr(1.f)});
}
} // namespace pixelmaster::graph::moisturizing_consumers
