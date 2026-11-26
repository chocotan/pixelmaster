#pragma once
#include "bright_eye_consumers_shared.h"
#include <vector>

namespace pixelmaster::graph::bright_eye_pupil_consumers {
namespace core = bright_eye_consumers_shared;
using core::Expr; using core::RGB; using core::RGBA; using core::UV;
using core::Sampler; using core::Stage; using core::ExtraMask;
struct Uniforms {
  Expr alpha, white_alpha, other_alpha, highlight_alpha, sat_alpha;
  Expr sharp_alpha, sharp_threshold, sharp_factor, dx, dy;
};
struct Textures { Sampler source, eye, pupil, white, other, highlight, high_mask, screen, atlas, extra; };
struct Result { RGBA rgba; Expr valid; };
inline void check_valid(bool valid) {
  if(!valid) throw std::domain_error("selected bright-eye pupil arithmetic is outside the finite F32 contract");
}
inline Expr finite(Expr v) { return !Halide::is_nan(v) && !Halide::is_inf(v); }
// Each source branch keeps its own finite-intermediate dependency, even when a
// clamp would hide an overflow. Lets remain owned by the one enclosing Stage.
inline RGB selected(Stage &s, Expr condition, Expr previous_valid,
                    const RGB &yes, const RGB &no) {
  s.valid = previous_valid && Halide::select(condition, s.valid, Halide::cast<bool>(true));
  RGB out;
  for (int c=0;c<3;++c) out[c]=Halide::select(condition,yes[c],no[c]);
  return out;
}
inline RGB atlas(Stage &s, const Sampler &texture, const RGB &color) {
  for (auto v:color) s.valid=s.valid && v>=0.f && v<=1.f;
  Expr blue=s.mul(color[2],63.f);
  // Promote the already-rounded F32 blue: CUDA F32 ceil can flush subnormals.
  Expr lo=s.let(Halide::cast<float>(Halide::floor(Halide::cast<double>(blue))));
  Expr hi=s.let(Halide::cast<float>(Halide::ceil(Halide::cast<double>(blue))));
  Expr ly=s.let(Halide::cast<float>(Halide::floor(Halide::cast<double>(s.div(lo,8.f)))));
  Expr hy=s.let(Halide::cast<float>(Halide::floor(Halide::cast<double>(s.div(hi,8.f)))));
  Expr lx=s.sub(lo,s.mul(ly,8.f)), hx=s.sub(hi,s.mul(hy,8.f));
  Expr span=s.sub(.125f,.001953125f);
  auto position=[&](Expr x,Expr y) -> UV {
    return {s.add(s.add(s.mul(x,.125f),.0009765625f),s.mul(span,color[0])),
            s.add(s.add(s.mul(y,.125f),.0009765625f),s.mul(span,color[1]))};
  };
  RGBA low=core::sample(s,texture,position(lx,ly));
  RGBA high=core::sample(s,texture,position(hx,hy));
  RGB out; Expr fraction=s.sub(blue,lo);
  for(int c=0;c<3;++c) {
    Expr a=s.let(low[c]),b=s.let(high[c]);
    a=s.let(Halide::clamp(a,0.f,1.f)); b=s.let(Halide::clamp(b,0.f,1.f));
    out[c]=s.let(Halide::clamp(core::mix(s,a,b,fraction),0.f,1.f));
  }
  return out;
}
// The bools are the two actual source/preprocessor topologies. Callback filtering
// and borders, supplied UVs/textures/scalars, and host readback belong to caller.
inline Result apply(const Textures &t, UV source_uv, UV mask_uv, UV extra_uv,
                    Uniforms u, bool extra_variant, bool highlight_screen,
                    ExtraMask selector=ExtraMask::Default,
                    std::vector<Expr> *callback_trace=nullptr) {
  uv_remap::detail::types(source_uv); uv_remap::detail::types(mask_uv);
  uv_remap::detail::types(extra_uv);
  for(auto v:{u.alpha,u.white_alpha,u.other_alpha,u.highlight_alpha,u.sat_alpha,
              u.sharp_alpha,u.sharp_threshold,u.sharp_factor,u.dx,u.dy})
    uv_remap::detail::f32_type(v);
  Stage s;
  source_uv=s.inputs(source_uv);
  RGBA src=s.inputs(core::sample(s,t.source,source_uv));
  RGB rgb{src[0],src[1],src[2]};
  RGBA eye=core::sample(s,t.eye,mask_uv);
  Expr eye_r=s.let(eye[0]);
  Expr eye_gate=eye_r>.05f, outside_valid=s.valid;
  s.valid=Halide::cast<bool>(true);
  Expr extra=1.f;
  if(extra_variant) extra=core::extra_weight(s,core::sample(s,t.extra,extra_uv),selector);
  Expr extra_valid=s.valid, gate=extra_variant ? extra>0.f : Halide::cast<bool>(true);
  s.valid=Halide::cast<bool>(true);
  Expr pupil=s.let(core::sample(s,t.pupil,mask_uv)[0]);
  Expr wa=s.let(u.white_alpha), saved=s.valid;
  s.valid=Halide::cast<bool>(true);
  RGB white=core::curve(s,t.white,rgb);
  for(int c=0;c<3;++c) white[c]=core::mix(s,rgb[c],white[c],wa);
  white=selected(s,wa>0.f,saved,white,rgb);
  Expr oa=u.other_alpha, ha=u.highlight_alpha;
  s.valid=s.valid && Halide::select(pupil>0.f,
      finite(oa) && Halide::select(oa>0.f,Halide::cast<bool>(true),finite(ha)),
      Halide::cast<bool>(true));
  Expr active=pupil>0.f && (oa>0.f || ha>0.f);
  saved=s.valid; s.valid=Halide::cast<bool>(true);
  oa=s.let(oa);
  Expr other_saved=s.valid;
  RGB other=core::curve(s,t.other,rgb);
  Expr sa=s.let(u.sharp_alpha), sharp_saved=s.valid;
  s.valid=Halide::cast<bool>(true);
  RGB sharp=core::sharp(s,rgb,other,t.source,source_uv,u.dx,u.dy,u.sharp_threshold,u.sharp_factor);
  for(int c=0;c<3;++c) sharp[c]=core::mix(s,other[c],sharp[c],sa);
  other=selected(s,sa>0.f,sharp_saved,sharp,other);
  for(int c=0;c<3;++c) other[c]=core::mix(s,rgb[c],other[c],oa);
  other=selected(s,oa>0.f,other_saved,other,rgb);
  Expr high=s.let(core::sample(s,t.high_mask,mask_uv)[0]);
  if(highlight_screen) high=s.mul(high,s.let(core::sample(s,t.screen,mask_uv)[0]));
  else high=Halide::select(pupil<.5f,0.f,high);
  s.valid=s.valid && Halide::select(high>0.f,finite(ha),Halide::cast<bool>(true));
  Expr high_saved=s.valid; s.valid=Halide::cast<bool>(true);
  ha=s.let(ha);
  RGB highlight=core::curve(s,t.highlight,rgb);
  for(int c=0;c<3;++c)
    highlight[c]=s.let(Halide::clamp(core::mix(s,rgb[c],highlight[c],ha),0.f,1.f));
  highlight=selected(s,high>0.f && ha>0.f,high_saved,highlight,rgb);
  RGB pupil_color;
  for(int c=0;c<3;++c) pupil_color[c]=core::mix(s,other[c],highlight[c],high);
  Expr sat_alpha=s.let(u.sat_alpha), sat_saved=s.valid;
  s.valid=Halide::cast<bool>(true);
  RGB saturated=atlas(s,t.atlas,pupil_color);
  for(int c=0;c<3;++c) saturated[c]=core::mix(s,pupil_color[c],saturated[c],sat_alpha);
  pupil_color=selected(s,sat_alpha>0.f,sat_saved,saturated,pupil_color);
  pupil_color=selected(s,active,saved,pupil_color,rgb);
  Expr factor=s.let(u.alpha);
  if(extra_variant) factor=s.mul(factor,extra);
  factor=s.mul(factor,s.let(eye[1]));
  RGB out;
  for(int c=0;c<3;++c)
    out[c]=core::mix(s,rgb[c],core::mix(s,white[c],pupil_color[c],pupil),factor);
  out=selected(s,gate,extra_valid,out,rgb);
  out=selected(s,eye_gate,outside_valid,out,rgb);
  RGBA result{out[0],out[1],out[2],src[3]};
  if(callback_trace) for(auto &v:*callback_trace) v=s.seal(v);
  for(auto &v:result) v=s.seal(v);
  return {result,s.seal(s.valid)};
}
} // namespace pixelmaster::graph::bright_eye_pupil_consumers
