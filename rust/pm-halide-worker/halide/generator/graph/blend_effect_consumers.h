#pragma once
#include "uv_remap.h"
#include <stdexcept>

// Exact provided-sampling math for BlendEffect.frag, CloneStampBlendEffect.frag
// and SymmetricBlendEffect.frag. Textures are caller Sampler callbacks, UVs and
// scalars are supplied Exprs, and every intermediate stays scalar F32 through
// uv_remap::detail::Stage. No producer, geometry, model or native path exists.
namespace pixelmaster::graph::blend_effect_consumers {
using Halide::Expr;
using RGBA = uv_remap::RGBA;
using UV = uv_remap::UVExpr;
using Sampler = uv_remap::Sampler;

// Original macros are host-selected profiles. BlendEffect has a Normal fallback;
// CloneStampBlendEffect has no fallback for an unknown macro.
enum class BlendMode { Normal, SoftLight, Multiply, Screen, Darken, Lighten, Overlay, Dodge };
enum class CloneMode { Normal, Multiply, Screen, Darken, Lighten };

// valid and discarded are Expr results read on the host after device completion.
// All three shaders write a fallback colour instead of discarding, so discarded
// is literal false; only real source discard fragments report true.
struct Result { RGBA rgba; Expr valid; Expr discarded; };

inline void check_valid(bool valid) {
  if (!valid) throw std::domain_error("blend_effect_consumers selected finite F32 domain violation");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

inline void f32(const Expr &x) { uv_remap::detail::f32_type(x); }
inline void types(const UV &uv) { uv_remap::detail::types(uv); }
inline void require(const Sampler &s) {
  if (!s) throw std::invalid_argument("blend_effect_consumers requires a sampler");
}

// All four callback components must be F32; the caller binds only read channels.
inline RGBA sample(Stage &, const Sampler &fn, UV uv) {
  require(fn);
  RGBA c = fn(uv[0], uv[1]);
  uv_remap::detail::types(c);
  return c;
}
inline RGBA bound(Stage &s, const RGBA &c, int channels) {
  RGBA out{Expr(0.f), Expr(0.f), Expr(0.f), Expr(0.f)};
  for (int i = 0; i < channels; ++i) out[i] = s.let(c[i]);
  return out;
}

// GLSL mix is x*(1-a)+y*a in this order.
inline Expr mix(Stage &s, Expr x, Expr y, Expr a) {
  return s.add(s.mul(x, s.sub(1.f, a)), s.mul(y, a));
}
inline Expr smoothstep(Stage &s, Expr e0, Expr e1, Expr x) {
  Expr t = s.let(Halide::clamp(s.div(s.sub(x, e0), s.sub(e1, e0)), 0.f, 1.f));
  return s.mul(s.mul(t, t), s.sub(3.f, s.mul(2.f, t)));
}
inline Expr sqrt(Stage &s, Expr x) { return s.let(Halide::sqrt(x)); }
inline Expr min(Stage &s, Expr a, Expr b) { return s.let(Halide::min(a, b)); }
inline Expr max(Stage &s, Expr a, Expr b) { return s.let(Halide::max(a, b)); }

// Branch-local validity: the unselected arithmetic never invalidates a pixel.
template<class A, class B>
inline Expr branch_expr(Stage &outer, Expr cond, const A &yes, const B &no) {
  Stage a, b;
  Expr va = yes(a), vb = no(b);
  outer.valid = outer.valid && Halide::select(cond, a.seal(a.valid), b.seal(b.valid));
  return Halide::select(cond, a.seal(va), b.seal(vb));
}
template<class A, class B>
inline RGBA branch_rgba(Stage &outer, Expr cond, const A &yes, const B &no) {
  Stage a, b;
  RGBA va = yes(a), vb = no(b);
  for (auto &v : va) v = a.seal(v);
  for (auto &v : vb) v = b.seal(v);
  outer.valid = outer.valid && Halide::select(cond, a.seal(a.valid), b.seal(b.valid));
  RGBA out;
  for (int i = 0; i < 4; ++i) out[i] = Halide::select(cond, va[i], vb[i]);
  return out;
}

// smoothOutsideTexture: fract(sin(dot))*0.1 noise then a 5x5 box of 0.1 steps.
// Halide::fract keeps the input sign, so GLSL fract is x-floor(x) literally.
// This is the source's chaotic sin/fract precision frontier; it is not fitted.
inline RGBA smooth_outside(Stage &s, const Sampler &tex, UV uv, int channels) {
  Expr dot = s.add(s.mul(uv[0], 12.9898f), s.mul(uv[1], 78.233f));
  Expr sine = s.let(Halide::sin(dot));
  Expr scaled = s.mul(sine, 43758.5453f);
  Expr frac = s.let(s.sub(scaled, Halide::floor(scaled)));
  Expr noise = s.mul(frac, .1f);
  Expr nu = s.add(uv[0], noise);
  Expr nv = s.sub(uv[1], noise);
  RGBA sum{Expr(0.f), Expr(0.f), Expr(0.f), Expr(0.f)};
  for (int x = -2; x <= 2; ++x)
    for (int y = -2; y <= 2; ++y) {
      UV at{s.add(nu, Expr(float(x) * .1f)), s.add(nv, Expr(float(y) * .1f))};
      RGBA c = sample(s, tex, at);
      for (int k = 0; k < channels; ++k) sum[k] = s.add(sum[k], s.let(c[k]));
    }
  for (int k = 0; k < channels; ++k) sum[k] = s.div(sum[k], 25.f);
  return sum;
}

inline Result finish(Stage &s, RGBA rgba, Expr discarded) {
  for (auto &v : rgba) v = s.seal(v);
  return {rgba, s.seal(s.valid), s.seal(discarded)};
}

inline Expr source_mask_alpha(Stage &s, const UV &src_uv, const UV &dst_uv,
                              Expr edge, Expr offset, int mask_type) {
  if (mask_type == 2)
    return smoothstep(s, s.sub(offset, edge), offset, s.sub(1.f, dst_uv[0]));
  if (mask_type == 3)
    return smoothstep(s, s.sub(offset, edge), offset, dst_uv[0]);
  if (mask_type == 4)
    return smoothstep(s, s.sub(offset, edge), offset, s.sub(1.f, dst_uv[1]));
  if (mask_type == 5)
    return smoothstep(s, s.sub(offset, edge), offset, dst_uv[1]);
  if (mask_type == 7)
    return s.sub(1.f, smoothstep(s, s.sub(.5f, s.div(edge, 2.f)), .5f,
                                 Halide::abs(s.sub(src_uv[0], .5f))));
  if (mask_type == 8)
    return s.sub(1.f, smoothstep(s, s.sub(.5f, s.div(edge, 2.f)), .5f,
                                 Halide::abs(s.sub(src_uv[1], .5f))));
  if (mask_type == 9) {
    Expr ax = smoothstep(s, s.sub(.5f, s.div(edge, 2.f)), .5f,
                         Halide::abs(s.sub(src_uv[0], .5f)));
    Expr ay = smoothstep(s, s.sub(.5f, s.div(edge, 2.f)), .5f,
                         Halide::abs(s.sub(src_uv[1], .5f)));
    return s.sub(1.f, detail::max(s, ax, ay));
  }
  if (mask_type == 10) {
    Expr dx = s.sub(src_uv[0], .5f), dy = s.sub(src_uv[1], .5f);
    Expr dist = sqrt(s, s.add(s.mul(dx, dx), s.mul(dy, dy)));
    Expr inner = s.sub(Expr(1.4142f * .5f), s.mul(s.mul(edge, 1.4142f), .5f));
    return s.sub(1.f, smoothstep(s, inner, Expr(1.4142f * .5f), dist));
  }
  return s.add(1.f, s.mul(edge, Expr(0.f)));
}

inline std::array<Expr, 3> blend_rgb(Stage &s, BlendMode mode,
                                     const RGBA &src, const RGBA &dst, Expr w) {
  std::array<Expr, 3> out;
  for (int c = 0; c < 3; ++c) {
    Expr sr = src[c], dr = dst[c], v = Expr(0.f);
    switch (mode) {
      case BlendMode::Normal:
        out[c] = mix(s, dr, sr, w);
        continue;
      case BlendMode::SoftLight: {
        Expr temp = branch_expr(s, dr > .25f,
          [&](Stage &a) { return sqrt(a, dr); },
          [&](Stage &b) {
            return b.mul(b.add(b.mul(b.sub(b.mul(16.f, dr), 12.f), dr), 4.f), dr);
          });
        v = branch_expr(s, sr > .5f,
          [&](Stage &a) {
            return a.add(dr, a.mul(a.sub(a.mul(2.f, sr), 1.f), a.sub(temp, dr)));
          },
          [&](Stage &b) {
            return b.sub(dr, b.mul(b.mul(b.sub(1.f, b.mul(2.f, sr)), dr),
                                   b.sub(1.f, dr)));
          });
        break;
      }
      case BlendMode::Multiply: v = s.mul(sr, dr); break;
      case BlendMode::Screen:
        v = s.sub(1.f, s.mul(s.sub(1.f, sr), s.sub(1.f, dr)));
        break;
      case BlendMode::Darken: v = detail::min(s, sr, dr); break;
      case BlendMode::Lighten: v = detail::max(s, sr, dr); break;
      case BlendMode::Overlay:
        v = branch_expr(s, dr > .5f,
          [&](Stage &a) {
            return a.sub(1.f, a.mul(a.mul(2.f, a.sub(1.f, sr)), a.sub(1.f, dr)));
          },
          [&](Stage &b) { return b.mul(b.mul(2.f, sr), dr); });
        break;
      case BlendMode::Dodge:
        v = s.let(Halide::clamp(s.div(dr, detail::max(s, s.sub(1.f, sr), .001f)), 0.f, 1.f));
        break;
      default: throw std::invalid_argument("unsupported BlendEffect mode");
    }
    out[c] = mix(s, dr, v, w);
  }
  return out;
}
} // namespace detail

// BlendEffect.frag. mask_type is the host-selected u_maskType profile; any
// value other than the nine explicit formulas takes the source default branch.
// Reverse keeps the source's u_isReverseAlpha == 1 meaning.
inline Result blend_effect(const Sampler &src_tex, const Sampler &dst_tex,
                           const Sampler &mask_tex, UV src_uv, UV dst_uv,
                           int mask_type, bool reverse, Expr mask_smooth_edge,
                           Expr blend_degree, Expr mask_smooth_offset,
                           BlendMode mode) {
  if (int(mode) < 0 || int(mode) > int(BlendMode::Dodge))
    throw std::invalid_argument("unsupported BlendEffect mode");
  detail::types(src_uv); detail::types(dst_uv);
  detail::f32(mask_smooth_edge); detail::f32(blend_degree);
  detail::f32(mask_smooth_offset);
  detail::Stage s;
  src_uv = s.inputs(src_uv); dst_uv = s.inputs(dst_uv);
  Expr edge = s.let(mask_smooth_edge);
  Expr degree = s.let(blend_degree);
  Expr offset = s.let(mask_smooth_offset);
  Expr off = s.let(Halide::select(offset > 0.f, s.sub(1.f, offset), offset));
  Expr mask_alpha = Expr(1.f);
  if (mask_type == 1) {
    RGBA m = detail::sample(s, mask_tex, src_uv);
    mask_alpha = s.let(m[0]);
  }
  if (reverse) mask_alpha = s.let(s.sub(1.f, mask_alpha));
  RGBA src = detail::sample(s, src_tex, src_uv);
  RGBA dst = detail::sample(s, dst_tex, dst_uv);
  RGBA sc = detail::bound(s, src, 4);
  RGBA dc = detail::bound(s, dst, 3); // BlendEffect never reads dst alpha.
  Expr guard = (src_uv[0] > 0.f) && (src_uv[0] < 1.f) &&
               (src_uv[1] > 0.f) && (src_uv[1] < 1.f) && (mask_alpha > .001f);
  detail::Stage in;
  Expr sma = detail::source_mask_alpha(in, src_uv, dst_uv, edge, off, mask_type);
  Expr w = in.mul(in.mul(in.mul(sc[3], mask_alpha), degree), sma);
  std::array<Expr, 3> blend = detail::blend_rgb(in, mode, sc, dc, w);
  Expr inside_valid = in.seal(in.valid);
  RGBA out;
  for (int c = 0; c < 3; ++c)
    out[c] = Halide::select(guard, in.seal(blend[c]), dc[c]);
  out[3] = Expr(1.f);
  s.valid = s.valid && Halide::select(guard, inside_valid, Halide::cast<bool>(true));
  return detail::finish(s, out, Halide::cast<bool>(false)); // Guard fallback writes dst, not a discard.
}

// CloneStampBlendEffect.frag. The same source sampler serves both the painted
// texcoordD sample and the SrcUV destination sample. Five modes only; there is
// no source default, so an unsupported host mode is rejected, never invented.
inline Result clone_stamp_blend_effect(const Sampler &source, const Sampler &mask,
                                       UV src_uv, bool reverse, Expr duv_x,
                                       Expr duv_y, CloneMode mode) {
  if (int(mode) < 0 || int(mode) > int(CloneMode::Lighten))
    throw std::invalid_argument("unsupported CloneStampBlendEffect mode");
  detail::types(src_uv); detail::f32(duv_x); detail::f32(duv_y);
  detail::Stage s;
  src_uv = s.inputs(src_uv);
  Expr dx = s.let(duv_x), dy = s.let(duv_y);
  RGBA m = detail::sample(s, mask, src_uv);
  Expr mask_alpha = s.let(m[0]);
  if (reverse) mask_alpha = s.let(s.sub(1.f, mask_alpha));
  RGBA dst = detail::sample(s, source, src_uv);
  RGBA dc = detail::bound(s, dst, 4);
  Expr tx = s.add(src_uv[0], dx);
  Expr ty = s.add(src_uv[1], dy);
  Expr guard = (tx > 0.f) && (tx < 1.f) && (ty > 0.f) && (ty < 1.f);
  detail::Stage in;
  RGBA src = detail::sample(in, source, {tx, ty});
  RGBA sc = detail::bound(in, src, 4);
  RGBA result;
  for (int c = 0; c < 3; ++c) {
    Expr sr = sc[c], dr = dc[c], v;
    switch (mode) {
      case CloneMode::Normal:
        result[c] = detail::mix(in, in.mul(dr, dc[3]), sr, sc[3]);
        continue;
      case CloneMode::Multiply:
        v = detail::mix(in, dr, in.mul(in.mul(sr, dr), dc[3]), sc[3]);
        v = in.add(v, in.mul(in.mul(sr, sc[3]), in.sub(1.f, dc[3])));
        break;
      case CloneMode::Screen: {
        Expr screen = in.sub(1.f, in.mul(in.sub(1.f, sr), in.sub(1.f, dr)));
        v = detail::mix(in, dr, in.mul(screen, dc[3]), sc[3]);
        v = in.add(v, in.mul(in.mul(sr, sc[3]), in.sub(1.f, dc[3])));
        break;
      }
      case CloneMode::Darken:
        v = detail::mix(in, dr, in.mul(detail::min(in, sr, dr), dc[3]), sc[3]);
        v = in.add(v, in.mul(in.mul(sr, sc[3]), in.sub(1.f, dc[3])));
        break;
      case CloneMode::Lighten:
        v = detail::mix(in, dr, in.mul(detail::max(in, sr, dr), dc[3]), sc[3]);
        v = in.add(v, in.mul(in.mul(sr, sc[3]), in.sub(1.f, dc[3])));
        break;
      default: throw std::invalid_argument("unsupported CloneStampBlendEffect mode");
    }
    result[c] = v;
  }
  result[3] = in.add(sc[3], in.mul(dc[3], in.sub(1.f, sc[3])));
  RGBA inside;
  for (int c = 0; c < 4; ++c) inside[c] = detail::mix(in, result[c], dc[c], mask_alpha);
  Expr inside_valid = in.seal(in.valid);
  RGBA out;
  for (int c = 0; c < 4; ++c)
    out[c] = Halide::select(guard, in.seal(inside[c]), dc[c]);
  s.valid = s.valid && Halide::select(guard, inside_valid, Halide::cast<bool>(true));
  return detail::finish(s, out, Halide::cast<bool>(false)); // Fallback writes source RGBA, not a discard.
}

// SymmetricBlendEffect.frag. Dst (first UV) rotates the smooth edge; Dst2 is the
// mirrored fetch coordinate. Boundary test is literally <0 || >1, so 0 and 1
// stay on the direct fetch. Outside fetches use the source noise/box exactly.
inline Result symmetric_blend_effect(const Sampler &src_tex, const Sampler &dst_tex,
                                     UV src_uv, UV dst_uv, UV dst2_uv,
                                     Expr mask_smooth_edge, Expr mix_angle_degree) {
  detail::types(src_uv); detail::types(dst_uv); detail::types(dst2_uv);
  detail::f32(mask_smooth_edge); detail::f32(mix_angle_degree);
  detail::Stage s;
  src_uv = s.inputs(src_uv); dst_uv = s.inputs(dst_uv); dst2_uv = s.inputs(dst2_uv);
  Expr edge_in = s.let(mask_smooth_edge);
  Expr angle_in = s.let(mix_angle_degree);
  Expr edge = s.let(Halide::select(edge_in > 0.f, edge_in, Expr(.5f)));
  Expr angle = s.let(Halide::select(angle_in > 0.f, angle_in, Expr(0.f)));
  Expr radians = s.mul(angle, Expr(0.01745329238474369f));
  Expr ca = s.let(Halide::cos(radians));
  Expr sa = s.let(Halide::sin(radians));
  Expr rotated = s.add(s.mul(s.sub(dst_uv[0], .5f), ca),
                       s.mul(s.sub(dst_uv[1], .5f), sa));
  Expr dst_alpha = detail::smoothstep(s, s.sub(.5f, edge), s.add(.5f, edge),
                                      s.sub(.5f, rotated));
  // Source fetches dstColor at the first Dst UV then overwrites it. Bind that
  // fetch so call, count and validity semantics survive the dead overwrite.
  // Preserve the source's initial fetch/call count, but do not bind its
  // overwritten (unused) values into selected-domain validity.
  (void)detail::sample(s, dst_tex, dst_uv);
  Expr dst2_out = (dst2_uv[0] < 0.f) || (dst2_uv[0] > 1.f) ||
                  (dst2_uv[1] < 0.f) || (dst2_uv[1] > 1.f);
  UV rev{s.sub(1.f, dst2_uv[0]), s.sub(1.f, dst2_uv[1])};
  RGBA dst = detail::branch_rgba(s, dst2_out,
    [&](detail::Stage &b) { return detail::smooth_outside(b, dst_tex, rev, 4); },
    [&](detail::Stage &b) {
      return detail::bound(b, detail::sample(b, dst_tex, rev), 4);
    });
  Expr src_out = (src_uv[0] < 0.f) || (src_uv[0] > 1.f) ||
                 (src_uv[1] < 0.f) || (src_uv[1] > 1.f);
  RGBA src = detail::branch_rgba(s, src_out,
    [&](detail::Stage &b) { return detail::smooth_outside(b, src_tex, src_uv, 3); },
    [&](detail::Stage &b) {
      return detail::bound(b, detail::sample(b, src_tex, src_uv), 3);
    });
  RGBA out;
  for (int c = 0; c < 3; ++c) out[c] = detail::mix(s, dst[c], src[c], dst_alpha);
  out[3] = dst[3];
  return detail::finish(s, out, Halide::cast<bool>(false));
}
} // namespace pixelmaster::graph::blend_effect_consumers
