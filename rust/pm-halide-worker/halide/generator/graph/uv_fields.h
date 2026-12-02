#pragma once
#include "Halide.h"
#include "uv_rounding.h"
#include <array>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pixelmaster::graph::uv_fields {
using Halide::Expr;
using UV = std::array<Expr, 2>;
using RGBA = std::array<Expr, 4>;
using Coord3 = std::array<Expr, 3>;
using Sampler = std::function<RGBA(const UV &)>;
struct Result { RGBA rgba; Expr valid; };

// Scalar F32, nearest-even, finite inputs/intermediates. StrictFloat and GPU F64
// (OpenCL CLDoubles) are required. Callbacks supply opaque texture samples;
// filtering, border behavior, raster interpolation and upstream maps are caller-owned.
// Host must realize/check valid before accepting rgba; no device-side require.
inline void check_valid(bool valid) {
  if (!valid) throw std::domain_error("uv_fields: nonfinite or degenerate supplied input/result");
}
namespace detail {
inline void scalar(const Expr &v, Halide::Type t = Halide::Float(32)) {
  if (!v.defined() || v.type() != t)
    throw std::invalid_argument("uv_fields requires defined scalar F32 (or scalar I32 flag)");
}
struct Stage {
  std::vector<std::pair<std::string, Expr>> lets;
  Expr valid = Halide::cast<bool>(true);
  Expr bind(Expr v) {
    scalar(v);
    std::string name = Halide::Internal::unique_name("uv_field");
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
  Expr div(Expr a, Expr b) {
    valid = valid && b != 0.f;
    return round(uv_rounding::wide(a)/uv_rounding::wide(Halide::select(b != 0.f,b,1.f)));
  }
  RGBA sample(const Sampler &f, UV p) {
    if (!f) throw std::invalid_argument("uv_fields requires a supplied sampler");
    return inputs(f(p)); // Every returned channel is checked, including unused channels.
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
  UV decode(const RGBA &a, Expr scale) {
    return {mul(sub(a[0],a[1]),scale),mul(sub(a[2],a[3]),scale)};
  }
  RGBA encode(UV d) {
    return {mul(Halide::max(0.f,d[0]),4.f),mul(Halide::max(0.f,-d[0]),4.f),
            mul(Halide::max(0.f,d[1]),4.f),mul(Halide::max(0.f,-d[1]),4.f)};
  }
};
} // namespace detail

inline Result uv_delta_map(UV uv, const Sampler &texture, Expr inv_expand_factor) {
  detail::Stage s; uv=s.inputs(uv); inv_expand_factor=s.input(inv_expand_factor);
  UV d=s.decode(s.sample(texture,uv),inv_expand_factor);
  return s.finish({d[0],d[1],0.f,1.f});
}

inline Result uv_map_warp(UV uv, const Sampler &source, const Sampler &delta,
                          Expr use_ba_channel, bool catmull_rom=false,
                          UV texture_size={Expr(1.f),Expr(1.f)}) {
  detail::scalar(use_ba_channel,Halide::Int(32));
  detail::Stage s; uv=s.inputs(uv);
  RGBA map=s.sample(delta,uv);
  UV p={s.add(uv[0],Halide::select(use_ba_channel==1,map[2],map[0])),
        s.add(uv[1],Halide::select(use_ba_channel==1,map[3],map[1]))};
  if (!catmull_rom) return s.finish(s.sample(source,p));
  texture_size=s.inputs(texture_size);
  std::array<UV,3> pos,weight;
  for (int a=0;a<2;++a) {
    s.valid=s.valid && texture_size[a]>0.f;
    Expr sample_pos=s.mul(p[a],texture_size[a]);
    Expr pos1=s.add(s.input(Halide::floor(s.sub(sample_pos,0.5f))),0.5f);
    Expr f=s.sub(sample_pos,pos1);
    Expr w0=s.mul(f,s.add(-0.5f,s.mul(f,s.sub(1.f,s.mul(0.5f,f)))));
    Expr w1=s.add(1.f,s.mul(s.mul(f,f),s.add(-2.5f,s.mul(1.5f,f))));
    Expr w2=s.mul(f,s.add(0.5f,s.mul(f,s.sub(2.f,s.mul(1.5f,f)))));
    Expr w3=s.mul(s.mul(f,f),s.add(-0.5f,s.mul(0.5f,f)));
    Expr w12=s.add(w1,w2),offset12=s.div(w2,s.add(w1,w2));
    pos[0][a]=s.div(s.sub(pos1,1.f),texture_size[a]);
    pos[1][a]=s.div(s.add(pos1,offset12),texture_size[a]);
    pos[2][a]=s.div(s.add(pos1,2.f),texture_size[a]);
    weight[0][a]=w0; weight[1][a]=w12; weight[2][a]=w3;
  }
  RGBA result={0.f,0.f,0.f,0.f};
  for (int y=0;y<3;++y) for (int x=0;x<3;++x) {
    RGBA sample=s.sample(source,{pos[x][0],pos[y][1]});
    for (int c=0;c<4;++c)
      result[c]=s.add(result[c],s.mul(s.mul(sample[c],weight[x][0]),weight[y][1]));
  }
  return s.finish(result);
}

inline Result normal_fuse_offset(Coord3 dst, UV src, const Sampler &texture) {
  detail::Stage s; dst=s.inputs(dst); src=s.inputs(src);
  UV d=s.decode(s.sample(texture,src),0.25f);
  for (int a=0;a<2;++a) d[a]=s.add(d[a],s.sub(src[a],dst[a]));
  return s.finish(s.encode(d));
}

inline Result v2_fuse_offset(UV uv, UV roi_uv, const Sampler &source,
                             const Sampler &roi, Expr degree, bool use_split=false,
                             UV degree2={Expr(0.f),Expr(0.f)}) {
  detail::Stage s; uv=s.inputs(uv); roi_uv=s.inputs(roi_uv);
  UV src=s.decode(s.sample(source,uv),0.25f);
  UV r=s.decode(s.sample(roi,roi_uv),0.25f);
  Expr factor;
  if (use_split) {
    degree2=s.inputs(degree2);
    Expr tmp=s.bind(Halide::select(roi_uv[0]<0.50f,0.f,1.f));
    factor=s.add(s.mul(tmp,degree2[1]),s.mul(s.sub(1.f,tmp),degree2[0]));
  } else factor=s.input(degree);
  for (int a=0;a<2;++a) src[a]=s.add(src[a],s.mul(r[a],factor));
  return s.finish(s.encode(src));
}

inline Result v2_fuse_eye_offset(UV uv, UV roi_uv, const Sampler &source,
                                 const Sampler &roi, UV scales, Expr degree) {
  detail::Stage s; uv=s.inputs(uv); roi_uv=s.inputs(roi_uv);
  scales=s.inputs(scales); degree=s.input(degree);
  UV r=s.decode(s.sample(roi,roi_uv),0.25f);
  Expr factor=s.bind(Halide::select(roi_uv[0]<0.508f,scales[0],scales[1]));
  UV src=s.decode(s.sample(source,uv),0.25f);
  for (int a=0;a<2;++a) src[a]=s.add(src[a],s.mul(s.mul(r[a],factor),degree));
  return s.finish(s.encode(src));
}
} // namespace pixelmaster::graph::uv_fields
