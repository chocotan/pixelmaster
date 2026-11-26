#pragma once
// Six authenticated plaintext neighborhood consumers. Supplied UV/scalars and
// sampler callbacks only; borders, filtering and upstream producers are caller-owned.
#include "Halide.h"
#include "uv_rounding.h"

#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pixelmaster::graph::neighborhood {
using Halide::Expr;
using UV = std::array<Expr, 2>;
using RGB = std::array<Expr, 3>;
using RGBA = std::array<Expr, 4>;
using Sampler = std::function<RGBA(const UV &)>;
struct Result { RGBA rgba; Expr valid; };

// Host must realize and copy valid before accepting rgba; no device require.
inline void check_valid(bool valid) {
  if (!valid) throw std::domain_error("neighborhood: nonfinite supplied input or result");
}

// MASK_* order in ErodeStackedChannel.frag, including the #else R fallback.
enum class MaskChannel {
  Default=0, R=1, G=2, B=3, A=4, RG=5, RB=6, RA=7, GB=8, GA=9, BA=10,
  RGB=11, RGA=12, RBA=13, GBA=14, RGBA=15
};

namespace detail {
inline void scalar(const Expr &v) {
  if (!v.defined() || v.type() != Halide::Float(32))
    throw std::invalid_argument("neighborhood requires defined scalar F32");
}
template<size_t N> inline void scalar(const std::array<Expr, N> &v) {
  for (const auto &e : v) scalar(e);
}
inline void valid_mask(MaskChannel c) {
  if (int(c) < int(MaskChannel::Default) || int(c) > int(MaskChannel::RGBA))
    throw std::invalid_argument("invalid ErodeStackedChannel MASK_* selection");
}

// Each source F32 step is bound once so the unrolled neighborhood stays a DAG.
struct Stage {
  std::vector<std::pair<std::string, Expr>> lets;
  Expr valid = Halide::cast<bool>(true);
  Expr bind(Expr v) {
    scalar(v);
    std::string name = Halide::Internal::unique_name("neighborhood");
    lets.emplace_back(name, v);
    return Halide::Internal::Variable::make(Halide::Float(32), name);
  }
  Expr input(Expr v) {
    Expr r = bind(v);
    valid = valid && !Halide::is_nan(r) && !Halide::is_inf(r);
    return r;
  }
  template<size_t N> std::array<Expr, N> inputs(const std::array<Expr, N> &a) {
    std::array<Expr, N> r;
    for (size_t i=0;i<N;++i) r[i]=input(a[i]);
    return r;
  }
  Expr round(Expr v) { return input(uv_rounding::f32(v)); }
  Expr add(Expr a, Expr b) { return round(uv_rounding::wide(a)+uv_rounding::wide(b)); }
  Expr sub(Expr a, Expr b) { return round(uv_rounding::wide(a)-uv_rounding::wide(b)); }
  Expr mul(Expr a, Expr b) { return round(uv_rounding::wide(a)*uv_rounding::wide(b)); }
  Expr neg(Expr a) { return round(-uv_rounding::wide(a)); }
  RGBA sample(const Sampler &f, const UV &p) {
    if (!f) throw std::invalid_argument("neighborhood requires a supplied sampler");
    return inputs(f(p)); // Every declared channel is checked, including unused alpha.
  }
  Expr wrap(Expr e) const {
    for (auto i=lets.rbegin();i!=lets.rend();++i)
      e=Halide::Internal::Let::make(i->first,i->second,e);
    return e;
  }
  Result finish(RGBA rgba) const {
    for (auto &c:rgba) c=wrap(c);
    return {rgba,wrap(valid)};
  }
};

// Literal GetMaskWeight precedence: single channels are unclamped, sums are
// left-to-right and clamped to [0,1].
inline Expr mask_weight(Stage &s, const RGBA &m, MaskChannel channel) {
  using Halide::max;
  using Halide::min;
  scalar(m); valid_mask(channel);
  Expr v;
  switch (channel) {
  case MaskChannel::Default: case MaskChannel::R: return m[0];
  case MaskChannel::G: return m[1];
  case MaskChannel::B: return m[2];
  case MaskChannel::A: return m[3];
  case MaskChannel::RG: v=s.add(m[0],m[1]); break;
  case MaskChannel::RB: v=s.add(m[0],m[2]); break;
  case MaskChannel::RA: v=s.add(m[0],m[3]); break;
  case MaskChannel::GB: v=s.add(m[1],m[2]); break;
  case MaskChannel::GA: v=s.add(m[1],m[3]); break;
  case MaskChannel::BA: v=s.add(m[2],m[3]); break;
  case MaskChannel::RGB: v=s.add(s.add(m[0],m[1]),m[2]); break;
  case MaskChannel::RGA: v=s.add(s.add(m[0],m[1]),m[3]); break;
  case MaskChannel::RBA: v=s.add(s.add(m[0],m[2]),m[3]); break;
  case MaskChannel::GBA: v=s.add(s.add(m[1],m[2]),m[3]); break;
  case MaskChannel::RGBA: v=s.add(s.add(s.add(m[0],m[1]),m[2]),m[3]); break;
  }
  return s.bind(min(max(v,0.f),1.f));
}

// Dilate/Erode share the literal r/c loops, tap coordinates, min/max order and
// copied center alpha; only the initial value and comparison differ.
inline Result morph3x3(UV uv, const Sampler &texture, Expr hor_step, Expr ver_step,
                       bool maximum) {
  Stage s; uv=s.inputs(uv); hor_step=s.input(hor_step); ver_step=s.input(ver_step);
  RGB res = maximum ? RGB{0.f,0.f,0.f} : RGB{1.f,1.f,1.f};
  for (int r=-1;r<=1;++r) for (int c=-1;c<=1;++c) {
    // Preserve v_texcoord + float(c)*hor_step + float(r)*ver_step, including
    // the source vec2 zeros and left-to-right component additions.
    Expr x=s.add(s.add(uv[0],s.mul(Expr(float(c)),hor_step)),
                 s.mul(Expr(float(r)),Expr(0.f)));
    Expr y=s.add(s.add(uv[1],s.mul(Expr(float(c)),Expr(0.f))),
                 s.mul(Expr(float(r)),ver_step));
    RGBA cur=s.sample(texture,{x,y});
    for (int k=0;k<3;++k)
      res[k]=s.bind(maximum?Halide::max(res[k],cur[k]):Halide::min(res[k],cur[k]));
  }
  RGBA center=s.sample(texture,uv); // Source samples the center again for alpha.
  return s.finish({res[0],res[1],res[2],center[3]});
}
} // namespace detail

// MeanBlur.frag: source int kernel size, exact k*k taps, base coordinate
// v_texcoord - (offset*0.5)*float(k-1), row-major F32 accumulation from +0,
// then one F32 multiply by the supplied reciprocal. k<=0 executes no taps.
inline Result mean_blur(UV uv, const Sampler &texture, UV coord_offset,
                        int small_kernel_size, Expr kernel_size_rcp) {
  using namespace Halide;
  if (small_kernel_size == std::numeric_limits<int32_t>::min())
    throw std::invalid_argument("MeanBlur kernel-size subtraction overflows int32");
  if (small_kernel_size > 0 &&
      int64_t(small_kernel_size) * int64_t(small_kernel_size) > 1000000)
    throw std::invalid_argument("MeanBlur tap count exceeds the host construction limit");
  detail::Stage s; uv=s.inputs(uv); coord_offset=s.inputs(coord_offset);
  kernel_size_rcp=s.input(kernel_size_rcp);
  UV base;
  for (int a=0;a<2;++a) {
    Expr half=s.mul(coord_offset[a],0.5f);
    Expr span=s.mul(half,Expr(float(small_kernel_size-1)));
    base[a]=s.sub(uv[a],span);
  }
  RGBA mean{0.f,0.f,0.f,0.f};
  for (int j=0;j<small_kernel_size;++j) for (int i=0;i<small_kernel_size;++i) {
    Expr x=s.add(base[0],s.mul(coord_offset[0],Expr(float(i))));
    Expr y=s.add(base[1],s.mul(coord_offset[1],Expr(float(j))));
    RGBA color=s.sample(texture,{x,y});
    for (int c=0;c<4;++c) mean[c]=s.add(mean[c],color[c]);
  }
  for (int c=0;c<4;++c) mean[c]=s.mul(mean[c],kernel_size_rcp);
  return s.finish(mean);
}

// MeanBox2x2.frag: four asymmetric taps in source order, accumulation starting
// at the first sample, then 0.25 * vec4 (alpha included).
inline Result mean_box_2x2(UV uv, const Sampler &texture, UV coord_offset) {
  detail::Stage s; uv=s.inputs(uv); coord_offset=s.inputs(coord_offset);
  Expr ox=s.neg(coord_offset[0]), oy=s.neg(coord_offset[1]);
  RGBA res=s.sample(texture,{s.add(uv[0],ox),s.add(uv[1],oy)});
  const UV p[3]={{s.add(uv[0],coord_offset[0]),s.add(uv[1],oy)},
                 {s.add(uv[0],ox),s.add(uv[1],coord_offset[1])},
                 {s.add(uv[0],coord_offset[0]),s.add(uv[1],coord_offset[1])}};
  for (const auto &tap : p) {
    RGBA cur=s.sample(texture,tap);
    for (int c=0;c<4;++c) res[c]=s.add(res[c],cur[c]);
  }
  for (int c=0;c<4;++c) res[c]=s.mul(0.25f,res[c]);
  return s.finish(res);
}

// MedianBlur3x3.frag: literal 5x5-style mnmx network on RGB, source sample
// order, and the center sample alpha copied exactly.
inline Result median_blur_3x3(UV uv, const Sampler &texture,
                              Expr hor_interval, Expr ver_interval) {
  detail::Stage s; uv=s.inputs(uv); hor_interval=s.input(hor_interval);
  ver_interval=s.input(ver_interval);
  Expr hor=hor_interval, ver=ver_interval;
  Expr hor_n=s.neg(hor), ver_n=s.neg(ver);
  auto get=[&](Expr dx, Expr dy) {
    RGBA c=s.sample(texture,{s.add(uv[0],dx),s.add(uv[1],dy)});
    return RGB{c[0],c[1],c[2]};
  };
  std::array<RGB,6> v;
  v[0]=get(hor_n,ver_n);
  v[1]=get(Expr(0.f),ver_n);
  v[2]=get(hor,ver_n);
  v[3]=get(hor_n,Expr(0.f));
  RGBA center=s.sample(texture,uv);
  v[4]=RGB{center[0],center[1],center[2]};
  v[5]=get(hor,Expr(0.f));
  auto s2=[&](RGB &a, RGB &b) {
    for (int c=0;c<3;++c) {
      Expr tmp=a[c];
      a[c]=s.bind(Halide::min(a[c],b[c]));
      b[c]=s.bind(Halide::max(tmp,b[c]));
    }
  };
  auto mn3=[&](RGB &a, RGB &b, RGB &c){s2(a,b);s2(a,c);};
  auto mx3=[&](RGB &a, RGB &b, RGB &c){s2(b,c);s2(a,c);};
  auto mnmx3=[&](RGB &a, RGB &b, RGB &c){mx3(a,b,c);s2(a,b);};
  auto mnmx4=[&](RGB &a, RGB &b, RGB &c, RGB &d){s2(a,b);s2(c,d);s2(a,c);s2(b,d);};
  auto mnmx5=[&](RGB &a, RGB &b, RGB &c, RGB &d, RGB &e){s2(a,b);s2(c,d);mn3(a,c,e);mx3(b,d,e);};
  auto mnmx6=[&](RGB &a, RGB &b, RGB &c, RGB &d, RGB &e, RGB &f){s2(a,d);s2(b,e);s2(c,f);mn3(a,b,c);mx3(d,e,f);};
  mnmx6(v[0],v[1],v[2],v[3],v[4],v[5]);
  v[5]=get(hor_n,ver);
  mnmx5(v[1],v[2],v[3],v[4],v[5]);
  v[5]=get(Expr(0.f),ver);
  mnmx4(v[2],v[3],v[4],v[5]);
  v[5]=get(hor,ver);
  mnmx3(v[3],v[4],v[5]);
  return s.finish({v[4][0],v[4][1],v[4][2],center[3]});
}

// Dilate.frag: max over RGB with literal +0 start and copied center alpha.
inline Result dilate(UV uv, const Sampler &texture, Expr hor_step, Expr ver_step) {
  return detail::morph3x3(uv,texture,hor_step,ver_step,true);
}

// Erode.frag: min over RGB with literal +1 start and copied center alpha.
inline Result erode(UV uv, const Sampler &texture, Expr hor_step, Expr ver_step) {
  return detail::morph3x3(uv,texture,hor_step,ver_step,false);
}

// ErodeStackedChannel.frag: GetMaskWeight from each sampled RGBA, min into all
// four output channels starting at +1; the output alpha is computed, not copied.
inline Result erode_stacked_channel(UV uv, const Sampler &texture, Expr hor_step,
                                    Expr ver_step,
                                    MaskChannel channel=MaskChannel::Default) {
  detail::valid_mask(channel);
  detail::Stage s; uv=s.inputs(uv); hor_step=s.input(hor_step); ver_step=s.input(ver_step);
  RGBA res{1.f,1.f,1.f,1.f};
  for (int r=-1;r<=1;++r) for (int c=-1;c<=1;++c) {
    Expr x=s.add(s.add(uv[0],s.mul(Expr(float(c)),hor_step)),
                 s.mul(Expr(float(r)),Expr(0.f)));
    Expr y=s.add(s.add(uv[1],s.mul(Expr(float(c)),Expr(0.f))),
                 s.mul(Expr(float(r)),ver_step));
    RGBA cur=s.sample(texture,{x,y});
    Expr mask=detail::mask_weight(s,cur,channel);
    for (int k=0;k<4;++k) res[k]=s.bind(Halide::min(res[k],mask));
  }
  return s.finish(res);
}
} // namespace pixelmaster::graph::neighborhood
