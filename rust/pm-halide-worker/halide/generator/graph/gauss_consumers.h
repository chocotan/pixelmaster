#pragma once
#include "Halide.h"
#include "uv_rounding.h"
#include <array>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pixelmaster::graph::gauss_consumers {
using Halide::Expr;
using UV = std::array<Expr, 2>;
using RGBA = std::array<Expr, 4>;
using Coordinates = std::array<UV, 9>;
using Weights = std::array<Expr, 9>;
using Sampler = std::function<RGBA(const UV &)>;
struct Result { RGBA rgba; Expr valid; Halide::Func trace; int trace_calls=0; };
struct BilateralUniforms { Weights weight; Expr color_dist_factor, min_weight_threshold,
                                    max_weight_threshold, weight_expand_factor; };
inline void check_valid(bool valid) {
  if (!valid) throw std::domain_error("gauss_consumers: selected source arithmetic outside finite/nonzero domain");
}
namespace detail {
inline void scalar(const Expr &v) {
  if (!v.defined() || v.type() != Halide::Float(32))
    throw std::invalid_argument("gauss_consumers requires scalar F32 expressions");
}
// Lexical sharing bounds expression growth; F64 is only an F32 rounding adapter.
struct Stage {
  std::vector<std::pair<std::string, Expr>> lets;
  Expr valid = Halide::cast<bool>(true), active = Halide::cast<bool>(true);
  Expr bind(Expr v) {
    scalar(v);
    auto name = Halide::Internal::unique_name("gauss");
    lets.emplace_back(name, v);
    return Halide::Internal::Variable::make(Halide::Float(32), name);
  }
  void need(Expr condition) { valid = valid && (!active || condition); }
  Expr input(Expr v) {
    Expr r = bind(v); need(!Halide::is_nan(r) && !Halide::is_inf(r)); return r;
  }
  template<size_t N> std::array<Expr,N> inputs(const std::array<Expr,N> &a) {
    std::array<Expr,N> r; for(size_t k=0;k<N;++k) r[k]=input(a[k]); return r;
  }
  Expr round(Expr v) { return input(uv_rounding::f32(v)); }
  Expr add(Expr a, Expr b) { return round(uv_rounding::wide(a)+uv_rounding::wide(b)); }
  Expr sub(Expr a, Expr b) { return round(uv_rounding::wide(a)-uv_rounding::wide(b)); }
  Expr mul(Expr a, Expr b) { return round(uv_rounding::wide(a)*uv_rounding::wide(b)); }
  Expr div(Expr a, Expr b) {
    need(b!=0.f);
    return round(uv_rounding::wide(a)/uv_rounding::wide(Halide::select(b!=0.f,b,1.f)));
  }
  RGBA sample(const Sampler &f, UV p, int channels=4) {
    if(!f) throw std::invalid_argument("gauss_consumers requires supplied samplers");
    p=inputs(p); RGBA a=f(p);
    for(int c=0;c<4;++c) { scalar(a[c]); if(c<channels) a[c]=input(a[c]); }
    return a;
  }
  Expr mix(Expr a,Expr b,Expr t) { return add(mul(a,sub(1.f,t)),mul(b,t)); }
  Expr wrap(Expr e) const {
    for(auto i=lets.rbegin();i!=lets.rend();++i) e=Halide::Internal::Let::make(i->first,i->second,e);
    return e;
  }
  Result finish(RGBA a) {
    active=Halide::cast<bool>(true);
    for(auto &v:a) v=input(v);
    for(auto &v:a) v=wrap(v);
    return {a,wrap(valid)};
  }
  Expr distance(const RGBA &a,const RGBA &b) {
    Expr sum;
    for(int c=0;c<4;++c) {
      Expr d=sub(a[c],b[c]), sq=mul(d,d);
      sum=c==0?sq:add(sum,sq);
    }
    return input(Halide::strict_float(Halide::sqrt(sum)));
  }
};
inline Result bilateral(const Coordinates &p,const Sampler &texture,
                        const Sampler *mask,BilateralUniforms u) {
  Stage s; RGBA center=s.sample(texture,p[4]);
  Expr center_mask=mask?s.sample(*mask,p[4],1)[0]:Expr(1.f);
  Expr copy=mask?center_mask<0.0005f:Halide::cast<bool>(false);
  s.active=!copy;
  u.weight=s.inputs(u.weight); u.color_dist_factor=s.input(u.color_dist_factor);
  u.min_weight_threshold=s.input(u.min_weight_threshold);
  u.max_weight_threshold=s.input(u.max_weight_threshold);
  u.weight_expand_factor=s.input(u.weight_expand_factor);
  s.need(u.min_weight_threshold<=u.max_weight_threshold);
  Expr norm=mask?s.mul(u.weight[4],center_mask):u.weight[4];
  RGBA sum; for(int c=0;c<4;++c) sum[c]=s.mul(center[c],u.weight[4]);
  // Source deliberately leaves the center mask out of the color numerator.
  for(int k:{0,1,2,3,5,6,7,8}) {
    RGBA ref=s.sample(texture,p[k]);
    Expr m=mask?s.sample(*mask,p[k],1)[0]:Expr(1.f);
    Expr dist=s.bind(Halide::min(s.mul(s.distance(center,ref),u.color_dist_factor),1.f));
    Expr w=s.mul(u.weight[k],s.sub(1.f,dist)); if(mask) w=s.mul(w,m);
    norm=s.add(norm,w);
    for(int c=0;c<4;++c) sum[c]=s.add(sum[c],s.mul(ref[c],w));
  }
  Expr ref=s.bind(Halide::clamp(norm,u.min_weight_threshold,u.max_weight_threshold));
  Expr alpha=s.mul(s.sub(ref,u.min_weight_threshold),u.weight_expand_factor);
  RGBA out;
  for(int c=0;c<4;++c) out[c]=Halide::select(copy,center[c],s.mix(center[c],s.div(sum[c],norm),alpha));
  return s.finish(out);
}
} // namespace detail

// FixKernelWithMask1D.frag: xy/zw are independent supplied varying coordinates.
inline Result fix_kernel_with_mask_1d(const Coordinates &color_uv,const Coordinates &mask_uv,
                                     Weights weights,const Sampler &texture,const Sampler &mask) {
  detail::Stage s; weights=s.inputs(weights);
  Expr cur_weight=s.sample(mask,mask_uv[4],1)[0], w=s.mul(cur_weight,weights[4]);
  RGBA center=s.sample(texture,color_uv[4],3), sum;
  for(int c=0;c<3;++c) sum[c]=s.mul(center[c],w);
  Expr norm=w;
  for(int k:{0,1,2,3,5,6,7,8}) {
    w=s.mul(s.sample(mask,mask_uv[k],1)[0],weights[k]);
    RGBA ref=s.sample(texture,color_uv[k],3);
    for(int c=0;c<3;++c) sum[c]=s.add(sum[c],s.mul(ref[c],w));
    norm=s.add(norm,w);
  }
  norm=s.add(norm,0.00001f); RGBA out;
  for(int c=0;c<3;++c) out[c]=s.mix(center[c],s.bind(Halide::clamp(s.div(sum[c],norm),0.f,1.f)),cur_weight);
  out[3]=1.f; return s.finish(out);
}
inline Result gauss_1d_blur(const Coordinates &p,const Sampler &texture,BilateralUniforms u) {
  return detail::bilateral(p,texture,nullptr,u);
}
inline Result gauss_1d_with_mask(const Coordinates &p,const Sampler &texture,
                                const Sampler &mask,BilateralUniforms u) {
  return detail::bilateral(p,texture,&mask,u);
}

// GaussStepAndSigma.frag: u_sample is a supplied HOST uniform, not a fitted radius.
// Topology is exactly the source's integer i=1..100 with staged F32 boundary_w.
// Sigma, step and exposure remain F32 expressions (exp is Halide's F32 exp).
inline Result gauss_step_and_sigma(UV uv,const Sampler &texture,float u_sample,
                                   Expr sigma,UV step,const std::vector<Halide::Var>& indices,
                                   const Halide::Target& target,
                                   bool use_exposure=false,Expr exposure=1.f) {
  if(!std::isfinite(u_sample)) throw std::domain_error("u_sample must be finite");
  int taps=0;
  for(int i=1;i<=100;++i) {
    volatile float difference=u_sample-float(i);
    volatile float boundary_sum=difference+1.f;
    if(std::fmin(std::fmax(float(boundary_sum),0.f),1.f)<=0.f) break;
    ++taps;
  }
  detail::Stage base; uv=base.inputs(uv); sigma=base.input(sigma); step=base.inputs(step);
  Expr sigma2=base.mul(sigma,sigma); base.need(sigma2!=0.f);
  auto gaussian=[&](detail::Stage& s,Expr offset) {
    Expr arg=s.div(s.mul(s.mul(-0.5f,offset),offset),sigma2);
    return s.input(Halide::strict_float(Halide::exp(arg)));
  };
  detail::Stage center=base;
  RGBA src=center.sample(texture,uv); Expr norm=gaussian(center,0.f);
  std::vector<Expr> center_values{uv[0],uv[1],src[0],src[1],src[2],src[3],norm,center.valid};
  for(auto& e:center_values)e=center.wrap(e);
  Halide::Var tap;
  std::vector<Halide::Var> trace_indices=indices;trace_indices.push_back(tap);
  std::vector<Expr> args;for(auto v:indices)args.push_back(v);
  auto at=[&](Expr t){auto a=args;a.push_back(t);return a;};
  Halide::Func trace;
  std::vector<Expr> trace_values=center_values;
  if(taps) {
    detail::Stage side=base;
    Expr i=Halide::cast<float>((tap+1)/2);
    Expr boundary=side.bind(Halide::clamp(side.add(side.sub(u_sample,i),1.f),0.f,1.f));
    UV offset={side.mul(i,step[0]),side.mul(i,step[1])};
    Expr length=side.input(Halide::strict_float(Halide::sqrt(side.add(side.mul(offset[0],offset[0]),side.mul(offset[1],offset[1])))));
    Expr w=side.mul(gaussian(side,length),boundary);
    UV p={side.bind(Halide::select(tap%2==1,side.sub(uv[0],offset[0]),side.add(uv[0],offset[0]))),
          side.bind(Halide::select(tap%2==1,side.sub(uv[1],offset[1]),side.add(uv[1],offset[1])))};
    RGBA ref=side.sample(texture,p);
    std::vector<Expr> values{p[0],p[1],ref[0],ref[1],ref[2],ref[3],w,side.valid};
    for(size_t k=0;k<values.size();++k)trace_values[k]=Halide::select(tap==0,center_values[k],side.wrap(values[k]));
  }
  trace(trace_indices)=Halide::Tuple(trace_values);trace.bound(tap,0,1+2*taps);
  Halide::Func accum;
  detail::Stage initial;
  std::vector<Expr> state;
  for(int c=0;c<4;++c)state.push_back(initial.mul(trace(at(0))[2+c],trace(at(0))[6]));
  state.push_back(trace(at(0))[6]);state.insert(state.begin(),initial.valid && trace(at(0))[7]);
  for(auto& e:state)e=initial.wrap(e);
  accum(indices)=Halide::Tuple(state);
  Halide::RDom r(1,2*taps);
  if(taps) {
    detail::Stage update;
    std::vector<Expr> next;
    for(int c=0;c<4;++c)next.push_back(update.add(accum(args)[1+c],update.mul(trace(at(r.x))[2+c],trace(at(r.x))[6])));
    next.push_back(update.add(accum(args)[5],trace(at(r.x))[6]));
    next.insert(next.begin(),accum(args)[0] && trace(at(r.x))[7] && update.valid);
    for(auto& e:next)e=update.wrap(e);
    // Validity must read old RGBA/norm before tuple lowering stores their updates.
    accum(args)=Halide::Tuple(next);
  }
  auto schedule=[&](Halide::Func f,bool reduction) {
    f.compute_root();
    if(target.has_gpu_feature()) {
      Halide::Var bx,by,tx,ty;
      if(indices.size()==1) {
        f.gpu_tile(indices[0],bx,tx,32,Halide::TailStrategy::GuardWithIf);
        if(!reduction)f.reorder(tx,tap,bx);
        if(reduction && taps)f.update().gpu_tile(indices[0],bx,tx,32,Halide::TailStrategy::GuardWithIf).reorder(r.x,tx,bx);
      } else {
        f.gpu_tile(indices[0],indices[1],bx,by,tx,ty,8,8,Halide::TailStrategy::GuardWithIf);
        if(!reduction)f.reorder(tx,ty,tap,bx,by);
        if(reduction && taps)f.update().gpu_tile(indices[0],indices[1],bx,by,tx,ty,8,8,Halide::TailStrategy::GuardWithIf).reorder(r.x,tx,ty,bx,by);
      }
    } else {
      f.vectorize(indices[0],8,Halide::TailStrategy::GuardWithIf);
      if(reduction && taps) {
        if(indices.size()==1)f.update().reorder(r.x,indices[0]);
        else f.update().reorder(r.x,indices[0],indices[1]);
        f.update().vectorize(indices[0],8,Halide::TailStrategy::GuardWithIf);
      }
    }
  };
  schedule(trace,false);schedule(accum,true);
  detail::Stage finish;finish.valid=accum(args)[0];
  if(use_exposure)exposure=finish.input(exposure);
  RGBA out;for(int c=0;c<4;++c) {
    out[c]=finish.div(accum(args)[1+c],accum(args)[5]);
    if(use_exposure)out[c]=finish.mul(out[c],exposure);
  }
  Result result=finish.finish(out);result.trace=trace;result.trace_calls=1+2*taps;return result;
}
inline Result simple_gauss(UV uv,const Sampler &texture,UV offset,
                           Expr cur_weight,Expr con4_weight,Expr con8_weight) {
  detail::Stage s; uv=s.inputs(uv); offset=s.inputs(offset);
  cur_weight=s.input(cur_weight); con4_weight=s.input(con4_weight); con8_weight=s.input(con8_weight);
  RGBA center=s.sample(texture,uv), out=center;
  for(int c=0;c<3;++c) out[c]=s.mul(cur_weight,center[c]);
  const int directions[8][2]={{-1,0},{1,0},{0,-1},{0,1},{1,1},{-1,-1},{-1,1},{1,-1}};
  for(int k=0;k<8;++k) {
    UV p;
    for(int a=0;a<2;++a) {
      Expr delta=directions[k][a]==0?Expr(0.f):(directions[k][a]<0?s.input(-offset[a]):offset[a]);
      p[a]=s.add(uv[a],delta);
    }
    RGBA ref=s.sample(texture,p,3);
    for(int c=0;c<3;++c) out[c]=s.add(out[c],s.mul(k<4?con4_weight:con8_weight,ref[c]));
  }
  return s.finish(out);
}
// 1DGaussBlur.frag: p[0] is v_texcoord_out; p[1..8] are v_sample_offset[0..7].
inline Result one_d_gauss_blur(const Coordinates &p,const Sampler &texture) {
  detail::Stage s; RGBA out=s.sample(texture,p[0]);
  for(auto &c:out) c=s.mul(c,0.18f);
  const float weights[8]={0.05f,0.09f,0.12f,0.15f,0.15f,0.12f,0.09f,0.05f};
  for(int k=0;k<8;++k) {
    RGBA ref=s.sample(texture,p[k+1]);
    for(int c=0;c<4;++c) out[c]=s.add(out[c],s.mul(ref[c],weights[k]));
  }
  return s.finish(out);
}
} // namespace pixelmaster::graph::gauss_consumers
