#pragma once
#include "Halide.h"
#include "uv_rounding.h"
#include <array>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pixelmaster::graph::uv_remap {
using Halide::Expr;
using RGBA = std::array<Expr, 4>;
using UVExpr = std::array<Expr, 2>;
using Matrix2 = std::array<Expr, 4>; // GLSL column-major: m00,m10,m01,m11.
using Sampler = std::function<RGBA(Expr, Expr)>;
enum class Filter { Direct, CatmullRom };
enum class Channels { RG, BA };
enum class Protect { None, Low, High };
struct Sampling { Filter filter = Filter::Direct; UVExpr size{Expr(1.f), Expr(1.f)}; };
struct Result { RGBA rgba; UVExpr sample_uv; Expr valid; };

// Caller contract: every Expr and callback component is scalar finite F32;
// all intermediate arithmetic stays finite. Catmull sizes are positive, and
// uv*size and floor(uv*size-.5) must retain F32 subpixel precision. Texture
// addressing/filtering/borders belong to the callback. No host error calls
// are emitted into GPU IR. Validate dynamic finite/size domains on the host.
// CPU uses nearest-even; GPU requires Float64, OpenCL additionally CLDoubles.
namespace detail {
inline void f32_type(const Expr &x) {
  if (!x.defined() || x.type() != Halide::Float(32))
    throw std::invalid_argument("uv_remap requires scalar F32 operands and callback returns");
}
template<size_t N> inline void types(const std::array<Expr,N> &v) { for (const auto &x : v) f32_type(x); }
inline void validate(const Sampling &s) {
  if (s.filter != Filter::Direct && s.filter != Filter::CatmullRom)
    throw std::invalid_argument("invalid uv_remap filter");
  types(s.size);
}
inline void validate(Channels c) {
  if (c != Channels::RG && c != Channels::BA) throw std::invalid_argument("invalid UV channels");
}
inline void validate(Protect p) {
  if (p != Protect::None && p != Protect::Low && p != Protect::High)
    throw std::invalid_argument("invalid edge protection");
}
// Explicit lets keep the nine-tap callback DAG bounded before Halide CSE.
class Stage {
  std::vector<std::pair<std::string, Expr>> lets;
public:
  Expr valid = Halide::cast<bool>(true);
  Expr let(Expr x) {
    f32_type(x);
    std::string n = Halide::Internal::unique_name("uv_remap");
    lets.emplace_back(n, x);
    Expr value = Halide::Internal::Variable::make(Halide::Float(32), n);
    valid = valid && !Halide::is_nan(value) && !Halide::is_inf(value);
    return value;
  }
  template<size_t N> std::array<Expr,N> inputs(std::array<Expr,N> a) {
    for (auto &v : a) v = let(v);
    return a;
  }
  Expr add(Expr a, Expr b) { return let(uv_rounding::f32(uv_rounding::wide(a) + uv_rounding::wide(b))); }
  Expr sub(Expr a, Expr b) { return let(uv_rounding::f32(uv_rounding::wide(a) - uv_rounding::wide(b))); }
  Expr mul(Expr a, Expr b) { return let(uv_rounding::f32(uv_rounding::wide(a) * uv_rounding::wide(b))); }
  Expr div(Expr a, Expr b) {
    valid = valid && b != 0.f;
    return let(uv_rounding::f32(uv_rounding::wide(a) /
        uv_rounding::wide(Halide::select(b != 0.f, b, 1.f))));
  }
  Expr seal(Expr x) const {
    for (auto it = lets.rbegin(); it != lets.rend(); ++it) x = Halide::Internal::Let::make(it->first, it->second, x);
    return x;
  }
  Result finish(RGBA c, UVExpr uv) {
    c = inputs(c); uv = inputs(uv);
    for (auto &v : c) v = seal(v);
    for (auto &v : uv) v = seal(v);
    return {c, uv, seal(valid)};
  }
  RGBA sample(const Sampler &s, UVExpr uv) {
    if (!s) throw std::invalid_argument("missing uv_remap sampler");
    uv = inputs(uv); RGBA c = s(uv[0], uv[1]); types(c);
    for (auto &v : c) v = let(v);
    return c;
  }
};
inline Expr smooth(Stage &s, UVExpr uv) {
  Expr x = s.sub(2.49f, Halide::abs(s.mul(4.98f, s.sub(uv[0], .5f))));
  Expr y = s.sub(2.49f, Halide::abs(s.mul(4.98f, s.sub(uv[1], .5f))));
  return s.let(Halide::clamp(Halide::min(x,y), 0.f, 1.f));
}
inline RGBA image(Stage &s, const Sampler &tex, UVExpr uv, const Sampling &sampling) {
  if (sampling.filter == Filter::Direct) return s.sample(tex, uv);
  std::array<std::array<Expr,3>,2> pos, weight;
  for (int k=0; k<2; ++k) {
    s.valid = s.valid && sampling.size[k] > 0.f;
    Expr samplePos = s.mul(uv[k], sampling.size[k]);
    Expr texPos1 = s.add(Halide::floor(s.sub(samplePos,.5f)), .5f);
    Expr f = s.sub(samplePos, texPos1);
    Expr w0 = s.mul(f, s.add(-.5f, s.mul(f, s.sub(1.f, s.mul(.5f,f)))));
    Expr w1 = s.add(1.f, s.mul(s.mul(f,f), s.add(-2.5f,s.mul(1.5f,f))));
    Expr w2 = s.mul(f, s.add(.5f, s.mul(f, s.sub(2.f,s.mul(1.5f,f)))));
    Expr w3 = s.mul(s.mul(f,f), s.add(-.5f,s.mul(.5f,f)));
    Expr w12 = s.add(w1,w2), offset12 = s.div(w2,s.add(w1,w2));
    pos[k] = {s.div(s.sub(texPos1,1.f),sampling.size[k]),
              s.div(s.add(texPos1,offset12),sampling.size[k]),
              s.div(s.add(texPos1,2.f),sampling.size[k])};
    weight[k] = {w0,w12,w3};
  }
  RGBA result{Expr(0.f),Expr(0.f),Expr(0.f),Expr(0.f)};
  for (int y=0; y<3; ++y) for (int x=0; x<3; ++x) {
    RGBA t = s.sample(tex,{pos[0][x],pos[1][y]});
    for (int c=0;c<4;++c) result[c]=s.add(result[c],s.mul(s.mul(t[c],weight[0][x]),weight[1][y]));
  }
  return result;
}
inline UVExpr decoded(Stage &s, const RGBA &c) { return {s.mul(s.sub(c[0],c[1]),.25f),s.mul(s.sub(c[2],c[3]),.25f)}; }
inline UVExpr displaced(Stage &s, UVExpr uv, UVExpr delta) { return {s.add(uv[0],delta[0]),s.add(uv[1],delta[1])}; }
} // namespace detail

inline Result normal_warp(const Sampler &src, const Sampler &offset, UVExpr uv,
                          bool preserve_edge, Sampling sampling = {}) {
  detail::types(uv); detail::validate(sampling); detail::Stage s;
  uv = s.inputs(uv);
  UVExpr d=detail::decoded(s,s.sample(offset,uv));
  if (preserve_edge) { Expr f=detail::smooth(s,uv); for(auto &v:d) v=s.mul(v,f); }
  UVExpr at=detail::displaced(s,uv,d);
  return s.finish(detail::image(s,src,at,sampling),at);
}
inline Result v2_warp(const Sampler &src, const Sampler &offset, UVExpr uv,
                      UVExpr offset_uv, UVExpr scales, Matrix2 matrix,
                      bool preserve_edge, bool uvmap, Sampling sampling = {}) {
  detail::types(uv); detail::types(offset_uv); detail::types(scales); detail::types(matrix); detail::validate(sampling);
  detail::Stage s;
  uv = s.inputs(uv); offset_uv = s.inputs(offset_uv); scales = s.inputs(scales); matrix = s.inputs(matrix);
  UVExpr d=detail::decoded(s,s.sample(offset,offset_uv));
  d={s.mul(d[0],scales[0]),s.mul(d[1],scales[1])};
  // GLSL vec2 *= mat2 is a row vector multiplication.
  d={s.add(s.mul(d[0],matrix[0]),s.mul(d[1],matrix[1])),
     s.add(s.mul(d[0],matrix[2]),s.mul(d[1],matrix[3]))};
  if (preserve_edge) { Expr f=detail::smooth(s,uv); for(auto &v:d) v=s.mul(v,f); }
  UVExpr at=detail::displaced(s,uv,d);
  RGBA c=uvmap?s.sample(src,at):detail::image(s,src,at,sampling);
  if(uvmap) { c[0]=s.add(c[0],d[0]); c[1]=s.add(c[1],d[1]); }
  return s.finish(c,at);
}
inline Result face_warp_3d(const Sampler &src, UVExpr sample_uv, UVExpr dst_uv,
                           Expr factor, bool show_factor, bool uvmap) {
  detail::types(sample_uv); detail::types(dst_uv); detail::f32_type(factor); detail::Stage s;
  sample_uv = s.inputs(sample_uv);
  RGBA c;
  if(show_factor) { factor = s.let(factor); c={factor,factor,factor,Expr(1.f)}; }
  else { c=s.sample(src,sample_uv); if(uvmap) for(int k=0;k<2;++k) c[k]=s.add(c[k],s.sub(sample_uv[k],dst_uv[k])); }
  return s.finish(c,sample_uv);
}
inline Result reshape_normal(const Sampler &src, UVExpr src_uv, UVExpr dst_uv,
                              bool clamp_edge, bool uvmap, Channels channels=Channels::RG,
                              Sampling sampling={}) {
  detail::types(src_uv); detail::types(dst_uv); detail::validate(channels); detail::validate(sampling); detail::Stage s;
  src_uv = s.inputs(src_uv); dst_uv = s.inputs(dst_uv);
  UVExpr at=src_uv;
  if(clamp_edge) { Expr f=detail::smooth(s,src_uv); for(int k=0;k<2;++k) at[k]=s.add(dst_uv[k],s.mul(s.sub(src_uv[k],dst_uv[k]),f)); }
  RGBA c=uvmap?s.sample(src,at):detail::image(s,src,at,sampling);
  if(uvmap) {
    RGBA cur=s.sample(src,dst_uv); int base=channels==Channels::BA?2:0;
    for(int k=0;k<2;++k) { c[base+k]=s.add(c[base+k],s.sub(at[k],dst_uv[k])); c[2-base+k]=cur[2-base+k]; }
  }
  return s.finish(c,at);
}
inline Result reshape_adj_clamp_edge(const Sampler &src, UVExpr src_uv, UVExpr dst_uv,
                                     bool clamp_edge, Expr clamp_factor, Protect xp, Protect yp,
                                     bool uvmap, Sampling sampling={}) {
  detail::types(src_uv); detail::types(dst_uv); detail::f32_type(clamp_factor); detail::validate(xp); detail::validate(yp); detail::validate(sampling); detail::Stage s;
  src_uv = s.inputs(src_uv); dst_uv = s.inputs(dst_uv);
  UVExpr at=src_uv;
  if(clamp_edge) {
    clamp_factor = s.let(clamp_factor);
    detail::Stage protection;
    const Expr enabled=!(clamp_factor<0.f);
    const Expr cf=Halide::select(enabled,clamp_factor,Expr(0.f));
    UVExpr f{Expr(1.f),Expr(1.f)}; std::array<Protect,2> p{xp,yp};
    for(int k=0;k<2;++k) if(p[k]!=Protect::None) {
      Expr coordinate=Halide::select(enabled,src_uv[k],Expr(.5f));
      Expr d=p[k]==Protect::Low?protection.sub(.5f,coordinate):protection.sub(coordinate,.5f);
      f[k]=protection.sub(protection.div(cf,2.f),Halide::abs(protection.mul(cf,Halide::max(d,0.f))));
    }
    s.valid=s.valid&&Halide::select(enabled,protection.seal(protection.valid),Halide::cast<bool>(true));
    Expr factor=s.let(Halide::select(enabled,protection.seal(Halide::clamp(Halide::min(f[0],f[1]),0.f,1.f)),Expr(1.f)));
    for(int k=0;k<2;++k) at[k]=s.add(dst_uv[k],s.mul(s.sub(src_uv[k],dst_uv[k]),factor));
  }
  RGBA c=uvmap?s.sample(src,at):detail::image(s,src,at,sampling);
  if(uvmap) for(int k=0;k<2;++k) c[k]=s.add(c[k],s.sub(at[k],dst_uv[k]));
  return s.finish(c,at);
}
} // namespace pixelmaster::graph::uv_remap
