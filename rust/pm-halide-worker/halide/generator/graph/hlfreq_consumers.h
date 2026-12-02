#pragma once
#include "uv_remap.h"

namespace pixelmaster::graph::hlfreq_consumers {
using Halide::Expr;
using RGBA = uv_remap::RGBA;
using UV = uv_remap::UVExpr;
using SamplerRGBA = uv_remap::Sampler;
struct Scalars {
  Expr spotless_degree, retouch_degree;
  Expr spotless_acne_threshold, spotless_high_freq_factor, spotless_low_freq_alpha;
  Expr retouch_high_freq_factor, diff_min_range, diff_max_range;
};
struct Result { RGBA rgba; Expr valid; }; // Read valid on the host after device completion.
inline void check_valid(bool valid) {
  if(!valid) throw std::domain_error("hlfreq_consumers selected finite F32 domain violation");
}

namespace detail {
using Stage = uv_remap::detail::Stage;
using RGB = std::array<Expr,3>;
inline void types(const Scalars &p) {
  uv_remap::detail::types(std::array<Expr,8>{p.spotless_degree,p.retouch_degree,
      p.spotless_acne_threshold,p.spotless_high_freq_factor,p.spotless_low_freq_alpha,
      p.retouch_high_freq_factor,p.diff_min_range,p.diff_max_range});
}
inline RGBA sample(Stage &s, const SamplerRGBA &fn, UV uv, int channels) {
  if (!fn) throw std::invalid_argument("hlfreq_consumers requires a sampler");
  uv=s.inputs(uv);
  RGBA c=fn(uv[0],uv[1]);
  uv_remap::detail::types(c);
  for(int k=0;k<channels;++k) c[k]=s.let(c[k]);
  return c;
}
inline Expr channel(Stage &s, const SamplerRGBA &fn, UV uv, int k) {
  // All four components must have the API type; only the source-used component is numeric.
  RGBA c=sample(s,fn,uv,0);
  return s.let(c[k]);
}
inline Expr mix(Stage &s, Expr a, Expr b, Expr t) {
  Expr one_minus=s.sub(1.f,t);
  Expr left=s.mul(a,one_minus), right=s.mul(b,t);
  return s.add(left,right);
}
inline void merge(Stage &s, Expr previous, Expr selected) {
  s.valid=previous && Halide::select(selected,s.valid,Halide::cast<bool>(true));
}
inline Result process(bool roi, const SamplerRGBA &source, const SamplerRGBA &median,
                      const SamplerRGBA &gauss, const SamplerRGBA &skin,
                      const SamplerRGBA &face, const SamplerRGBA &lut,
                      UV source_uv, UV mask_uv, Scalars p) {
  uv_remap::detail::types(source_uv); uv_remap::detail::types(mask_uv); types(p);
  Stage s;
  source_uv=s.inputs(source_uv);
  RGBA src=sample(s,source,source_uv,4);
  mask_uv=s.inputs(mask_uv);
  RGBA fm;
  Expr outer;
  if(roi) { fm=sample(s,face,mask_uv,1); outer=fm[0]; }
  else outer=channel(s,skin,mask_uv,0);
  const Expr active=outer>.001f, root_valid=s.valid;
  s.valid=Halide::cast<bool>(true);
  Expr skin_mask=roi?channel(s,skin,mask_uv,0):outer;
  RGBA base=sample(s,median,mask_uv,3), nb=sample(s,gauss,mask_uv,3);
  RGB high, rh, ref{src[0],src[1],src[2]};
  for(int k=0;k<3;++k) high[k]=s.sub(src[k],base[k]);
  rh=high;
  p.spotless_degree=s.let(p.spotless_degree);
  Expr spot=p.spotless_degree>0.f, before_spot=s.valid;
  s.valid=Halide::cast<bool>(true);
  RGB ah;
  for(int k=0;k<3;++k) ah[k]=s.add(s.mul(high[k],.5f),.5f);
  ah[0]=channel(s,lut,{ah[0],Expr(.5f)},0);
  ah[1]=channel(s,lut,{ah[0],Expr(.5f)},1);
  ah[2]=channel(s,lut,{ah[0],Expr(.5f)},2);
  for(auto &v:ah) v=s.mul(s.sub(v,.5f),2.f);
  Expr rr=s.mul(ah[0],ah[0]), gg=s.mul(ah[1],ah[1]), bb=s.mul(ah[2],ah[2]);
  Expr sum=s.add(s.add(rr,gg),bb);
  // Keep native scalar F32 sqrt directly in a let (no CUDA F32 rounding intrinsic).
  Expr weight=s.mul(s.let(Halide::sqrt(sum)),.577350259f);
  Expr minsrc=s.let(Halide::min(src[0],Halide::min(src[1],src[2])));
  p.spotless_acne_threshold=s.let(p.spotless_acne_threshold);
  Expr repair=(weight>p.spotless_acne_threshold)||(minsrc<.01f), before_repair=s.valid;
  s.valid=Halide::cast<bool>(true);
  Expr mask=roi?s.let(fm[1]):skin_mask;
  p.spotless_high_freq_factor=s.let(p.spotless_high_freq_factor);
  p.spotless_low_freq_alpha=s.let(p.spotless_low_freq_alpha);
  Expr high_t=s.mul(p.spotless_degree,mask);
  Expr alpha=s.let(Halide::min(s.add(p.spotless_low_freq_alpha,.2f),1.f));
  Expr base_t=s.mul(s.mul(alpha,p.spotless_degree),mask);
  RGB repaired_high, repaired_ref;
  for(int k=0;k<3;++k) {
    Expr scaled=s.mul(high[k],p.spotless_high_freq_factor);
    repaired_high[k]=mix(s,high[k],scaled,high_t);
    repaired_ref[k]=s.add(mix(s,base[k],nb[k],base_t),repaired_high[k]);
  }
  merge(s,before_repair,repair);
  for(int k=0;k<3;++k) {
    rh[k]=s.let(Halide::select(repair,repaired_high[k],high[k]));
    ref[k]=s.let(Halide::select(repair,repaired_ref[k],src[k]));
  }
  merge(s,before_spot,spot);
  for(int k=0;k<3;++k) {
    rh[k]=s.let(Halide::select(spot,rh[k],high[k]));
    ref[k]=s.let(Halide::select(spot,ref[k],src[k]));
  }
  p.retouch_degree=s.let(p.retouch_degree);
  Expr retouch=p.retouch_degree>0.f, before_retouch=s.valid;
  s.valid=Halide::cast<bool>(true);
  RGB var;
  for(int k=0;k<3;++k) {
    Expr v=s.mul(rh[k],7.07f);
    var[k]=s.let(Halide::min(s.mul(v,v),1.f));
  }
  Expr pr=s.let(Halide::min(src[0],s.sub(nb[0],.1f)));
  pr=s.let(Halide::clamp(s.mul(s.sub(pr,.2f),4.f),0.f,1.f));
  Expr mean=s.div(s.add(s.add(var[0],var[1]),var[2]),3.f);
  Expr wf=s.sub(1.f,s.div(mean,s.add(mean,.1f)));
  wf=mix(s,1.f,wf,.9f);
  Expr t=s.mul(s.mul(wf,pr),p.retouch_degree);
  p.retouch_high_freq_factor=s.let(p.retouch_high_freq_factor);
  RGB retouched;
  for(int k=0;k<3;++k)
    retouched[k]=s.add(mix(s,ref[k],nb[k],t),s.mul(rh[k],p.retouch_high_freq_factor));
  merge(s,before_retouch,retouch);
  for(int k=0;k<3;++k) ref[k]=s.let(Halide::select(retouch,retouched[k],ref[k]));
  p.diff_min_range=s.let(p.diff_min_range); p.diff_max_range=s.let(p.diff_max_range);
  s.valid=s.valid && p.diff_min_range<=p.diff_max_range;
  Expr outer_weight=roi?s.mul(skin_mask,outer):outer;
  RGBA out=src;
  for(int k=0;k<3;++k) {
    Expr diff=s.sub(ref[k],src[k]);
    diff=s.let(Halide::clamp(diff,p.diff_min_range,p.diff_max_range));
    out[k]=mix(s,src[k],s.add(src[k],diff),outer_weight);
  }
  merge(s,root_valid,active);
  for(int k=0;k<3;++k) out[k]=Halide::select(active,out[k],src[k]);
  // Seal the entire shared DAG only after all callbacks and selected validity are complete.
  for(auto &v:out) v=s.seal(v);
  return {out,s.seal(s.valid)};
}
} // namespace detail

inline Result simple(const SamplerRGBA &source, const SamplerRGBA &median,
                     const SamplerRGBA &gauss, const SamplerRGBA &skin,
                     const SamplerRGBA &lut, UV uv, Scalars scalars) {
  return detail::process(false,source,median,gauss,skin,{},lut,uv,uv,scalars);
}
inline Result with_roi(const SamplerRGBA &source, const SamplerRGBA &median,
                       const SamplerRGBA &gauss, const SamplerRGBA &skin,
                       const SamplerRGBA &face, const SamplerRGBA &lut,
                       UV source_uv, UV roi_uv, Scalars scalars) {
  return detail::process(true,source,median,gauss,skin,face,lut,source_uv,roi_uv,scalars);
}
} // namespace pixelmaster::graph::hlfreq_consumers
