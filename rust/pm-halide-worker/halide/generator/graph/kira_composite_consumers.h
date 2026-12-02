#pragma once
#include "uv_remap.h"
#include <array>
#include <functional>
#include <stdexcept>
#include <vector>

// Exact provided-input bodies of glsl/KIRA/KIRA.frag,
// glsl/KIRA/KIRATextureBased.frag, glsl/KIRA/KIRAWithMask.frag and
// glsl/KIRA/KIRATextureBasedWithMask.frag.
// All samplers, stamp lookups, varyings and scalar/int/vec2 uniforms are
// caller-supplied. Variable stamp loops execute serially via RDom bounded by
// caller max_stamps in [1, 100] (KIRA / KIRAWithMask) or [1, 1000]
// (KIRATextureBased / KIRATextureBasedWithMask).
// Note: HUE, SATURATION, COLOR and LUMINOSITY branches in all 4 raw shaders
// call undeclared BlendHue/BlendSaturation/BlendColor/BlendLuminosity and
// cannot compile in raw GLSL; only the 25 defined blend modes + Default are
// represented here.
namespace pixelmaster::graph::kira_composite_consumers {
using Halide::Expr;
using RGB = std::array<Expr, 3>;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;
using StampDataLookup = std::function<RGBA(Expr)>;

enum class BlendMode {
  Normal, Darken, Multiply, ColorBurn, LinearBurn, Lighten, Screen,
  ColorDodge, LinearDodge, Add, Overlay, SoftLight, HardLight,
  VividLight, LinearLight, PinLight, HardMix, Difference, Exclusion,
  Subtract, Average, Negation, HardReflect, HardGlow, HardPhoenix, Default
};

enum class AnchorMode { Default, LeftTop, RightTop, LeftBottom, RightBottom, Center };

enum class MaskMode { R, G, B, A, RG, RB, RA, GB, GA, BA, RGB, RGA, RBA, GBA, RGBA, Default };

// Read `valid` on the host after device completion. The source fragments have
// no discard and no device-side requirement.
struct Result { RGBA rgba; Expr valid; };

inline void check_valid(bool valid) {
  if (!valid)
    throw std::domain_error("kira_composite_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

inline void i32_type(const Expr &x) {
  if (!x.defined() || x.type() != Halide::Int(32))
    throw std::invalid_argument("kira_composite_consumers expects scalar Int32 uniform");
}

inline void validate(BlendMode m) {
  if (m < BlendMode::Normal || m > BlendMode::Default)
    throw std::invalid_argument("invalid KIRA BlendMode");
}

inline void validate(AnchorMode a) {
  if (a < AnchorMode::Default || a > AnchorMode::Center)
    throw std::invalid_argument("invalid KIRA AnchorMode");
}

inline void validate(MaskMode m) {
  if (m < MaskMode::R || m > MaskMode::Default)
    throw std::invalid_argument("invalid KIRA MaskMode");
}

inline void validate_indices(const std::vector<Halide::Var> &indices) {
  if (indices.empty() || indices.size() > 2)
    throw std::invalid_argument("kira_composite_consumers requires 1 or 2 pixel Vars");
}

// All four callback components must be scalar F32. Only components read by the
// shader are let, so unused channels cannot poison validity.
// Coordinates passed to callback are Stage-bound Variables (never sealed).
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing kira_composite sampler");
  uv = s.inputs(uv);
  RGBA rgba = callback(uv[0], uv[1]);
  uv_remap::detail::types(rgba);
  for (int c = 0; c < 4; ++c)
    if (used & (1u << c)) rgba[c] = s.let(rgba[c]);
  return rgba;
}

inline Expr mix_f32(Stage &s, Expr a, Expr b, Expr t) {
  return s.add(s.mul(a, s.sub(1.0f, t)), s.mul(b, t));
}

inline Expr blend_color_dodge_f(Stage &s, Expr base, Expr blend) {
  Expr is1 = (blend == 1.0f);
  Stage s_div;
  Expr d = s_div.let(Halide::min(s_div.div(base, s_div.sub(1.0f, blend)), 1.0f));
  s.valid = s.valid && Halide::select(is1, Halide::cast<bool>(true), s_div.seal(s_div.valid));
  return s.let(Halide::select(is1, blend, s_div.seal(d)));
}

inline Expr blend_color_burn_f(Stage &s, Expr base, Expr blend) {
  Expr is0 = (blend == 0.0f);
  Stage s_div;
  Expr d = s_div.let(Halide::max(s_div.sub(1.0f, s_div.div(s_div.sub(1.0f, base), blend)), 0.0f));
  s.valid = s.valid && Halide::select(is0, Halide::cast<bool>(true), s_div.seal(s_div.valid));
  return s.let(Halide::select(is0, blend, s_div.seal(d)));
}

inline Expr blend_vivid_light_f(Stage &s, Expr base, Expr blend) {
  Expr lt = (blend < 0.5f);
  Stage s_lo; Expr lo = blend_color_burn_f(s_lo, base, s_lo.mul(2.0f, blend));
  Stage s_hi; Expr hi = blend_color_dodge_f(s_hi, base, s_hi.mul(2.0f, s_hi.sub(blend, 0.5f)));
  s.valid = s.valid && Halide::select(lt, s_lo.seal(s_lo.valid), s_hi.seal(s_hi.valid));
  return s.let(Halide::select(lt, s_lo.seal(lo), s_hi.seal(hi)));
}

inline Expr blend_reflect_f(Stage &s, Expr base, Expr blend) {
  Expr is1 = (blend == 1.0f);
  Stage s_div;
  Expr d = s_div.let(Halide::min(s_div.div(s_div.mul(base, base), s_div.sub(1.0f, blend)), 1.0f));
  s.valid = s.valid && Halide::select(is1, Halide::cast<bool>(true), s_div.seal(s_div.valid));
  return s.let(Halide::select(is1, blend, s_div.seal(d)));
}

inline Expr blend_channel(Stage &s, Expr base, Expr blend, BlendMode mode) {
  switch (mode) {
    case BlendMode::Normal:
    case BlendMode::Default:
      return blend;
    case BlendMode::Darken:
      return s.let(Halide::min(blend, base));
    case BlendMode::Multiply:
      return s.mul(base, blend);
    case BlendMode::ColorBurn:
      return blend_color_burn_f(s, base, blend);
    case BlendMode::LinearBurn:
    case BlendMode::Subtract:
      return s.let(Halide::max(s.sub(s.add(base, blend), 1.0f), 0.0f));
    case BlendMode::Lighten:
      return s.let(Halide::max(blend, base));
    case BlendMode::Screen:
      return s.sub(1.0f, s.mul(s.sub(1.0f, base), s.sub(1.0f, blend)));
    case BlendMode::ColorDodge:
      return blend_color_dodge_f(s, base, blend);
    case BlendMode::LinearDodge:
    case BlendMode::Add:
      return s.let(Halide::min(s.add(base, blend), 1.0f));
    case BlendMode::Overlay: {
      Expr lt = (base < 0.5f);
      Expr lo = s.mul(s.mul(2.0f, base), blend);
      Expr hi = s.sub(1.0f, s.mul(s.mul(2.0f, s.sub(1.0f, base)), s.sub(1.0f, blend)));
      return s.let(Halide::select(lt, lo, hi));
    }
    case BlendMode::SoftLight: {
      Expr lt = (blend < 0.5f);
      Expr lo = s.add(s.mul(s.mul(2.0f, base), blend),
                      s.mul(s.mul(base, base), s.sub(1.0f, s.mul(2.0f, blend))));
      Stage s_hi;
      s_hi.valid = s_hi.valid && (base >= 0.0f);
      Expr sb = s_hi.let(Halide::sqrt(Halide::max(base, 0.0f)));
      Expr hi = s_hi.add(s_hi.mul(sb, s_hi.sub(s_hi.mul(2.0f, blend), 1.0f)),
                         s_hi.mul(s_hi.mul(2.0f, base), s_hi.sub(1.0f, blend)));
      s.valid = s.valid && Halide::select(lt, Halide::cast<bool>(true), s_hi.seal(s_hi.valid));
      return s.let(Halide::select(lt, lo, s_hi.seal(hi)));
    }
    case BlendMode::HardLight: {
      Expr lt = (blend < 0.5f);
      Expr lo = s.mul(s.mul(2.0f, blend), base);
      Expr hi = s.sub(1.0f, s.mul(s.mul(2.0f, s.sub(1.0f, blend)), s.sub(1.0f, base)));
      return s.let(Halide::select(lt, lo, hi));
    }
    case BlendMode::VividLight:
      return blend_vivid_light_f(s, base, blend);
    case BlendMode::LinearLight: {
      Expr lo = s.let(Halide::max(s.sub(s.add(base, s.mul(2.0f, blend)), 1.0f), 0.0f));
      Expr hi = s.let(Halide::min(s.add(base, s.mul(2.0f, s.sub(blend, 0.5f))), 1.0f));
      return s.let(Halide::select(blend < 0.5f, lo, hi));
    }
    case BlendMode::PinLight: {
      Expr lo = s.let(Halide::min(s.mul(2.0f, blend), base));
      Expr hi = s.let(Halide::max(s.mul(2.0f, s.sub(blend, 0.5f)), base));
      return s.let(Halide::select(blend < 0.5f, lo, hi));
    }
    case BlendMode::HardMix:
      return s.let(Halide::select(blend_vivid_light_f(s, base, blend) < 0.5f, 0.0f, 1.0f));
    case BlendMode::Difference:
      return s.let(Halide::abs(s.sub(base, blend)));
    case BlendMode::Exclusion:
      return s.sub(s.add(base, blend), s.mul(s.mul(2.0f, base), blend));
    case BlendMode::Average:
      return s.div(s.add(base, blend), 2.0f);
    case BlendMode::Negation:
      return s.sub(1.0f, s.let(Halide::abs(s.sub(s.sub(1.0f, base), blend))));
    case BlendMode::HardReflect:
      return blend_reflect_f(s, base, blend);
    case BlendMode::HardGlow:
      return blend_reflect_f(s, blend, base);
    case BlendMode::HardPhoenix:
      return s.add(s.sub(s.let(Halide::min(base, blend)), s.let(Halide::max(base, blend))), 1.0f);
    default:
      throw std::invalid_argument("invalid KIRA BlendMode");
  }
}

inline Expr get_mask_weight(Stage &s, const Sampler &s_mask, UVExpr uv, MaskMode mode) {
  unsigned used = 0x1u;
  switch (mode) {
    case MaskMode::R: case MaskMode::Default: used = 0x1u; break;
    case MaskMode::G: used = 0x2u; break;
    case MaskMode::B: used = 0x4u; break;
    case MaskMode::A: used = 0x8u; break;
    case MaskMode::RG: used = 0x3u; break;
    case MaskMode::RB: used = 0x5u; break;
    case MaskMode::RA: used = 0x9u; break;
    case MaskMode::GB: used = 0x6u; break;
    case MaskMode::GA: used = 0xau; break;
    case MaskMode::BA: used = 0xcu; break;
    case MaskMode::RGB: used = 0x7u; break;
    case MaskMode::RGA: used = 0xbu; break;
    case MaskMode::RBA: used = 0xdu; break;
    case MaskMode::GBA: used = 0xeu; break;
    case MaskMode::RGBA: used = 0xfu; break;
    default: throw std::invalid_argument("invalid KIRA MaskMode");
  }
  RGBA mc = sample(s, s_mask, uv, used);
  switch (mode) {
    case MaskMode::R: case MaskMode::Default: return mc[0];
    case MaskMode::G: return mc[1];
    case MaskMode::B: return mc[2];
    case MaskMode::A: return mc[3];
    case MaskMode::RG: return s.let(Halide::clamp(s.add(mc[0], mc[1]), 0.0f, 1.0f));
    case MaskMode::RB: return s.let(Halide::clamp(s.add(mc[0], mc[2]), 0.0f, 1.0f));
    case MaskMode::RA: return s.let(Halide::clamp(s.add(mc[0], mc[3]), 0.0f, 1.0f));
    case MaskMode::GB: return s.let(Halide::clamp(s.add(mc[1], mc[2]), 0.0f, 1.0f));
    case MaskMode::GA: return s.let(Halide::clamp(s.add(mc[1], mc[3]), 0.0f, 1.0f));
    case MaskMode::BA: return s.let(Halide::clamp(s.add(mc[2], mc[3]), 0.0f, 1.0f));
    case MaskMode::RGB: return s.let(Halide::clamp(s.add(s.add(mc[0], mc[1]), mc[2]), 0.0f, 1.0f));
    case MaskMode::RGA: return s.let(Halide::clamp(s.add(s.add(mc[0], mc[1]), mc[3]), 0.0f, 1.0f));
    case MaskMode::RBA: return s.let(Halide::clamp(s.add(s.add(mc[0], mc[2]), mc[3]), 0.0f, 1.0f));
    case MaskMode::GBA: return s.let(Halide::clamp(s.add(s.add(mc[1], mc[2]), mc[3]), 0.0f, 1.0f));
    case MaskMode::RGBA:
      return s.let(Halide::clamp(s.add(s.add(s.add(mc[0], mc[1]), mc[2]), mc[3]), 0.0f, 1.0f));
    default:
      throw std::invalid_argument("invalid KIRA MaskMode");
  }
}

inline void schedule_func(Halide::Func f,
                          bool is_reduction,
                          const Halide::RDom *r,
                          const std::vector<Halide::Var> &indices,
                          const Halide::Target &target) {
  f.compute_root();
  if (target.has_gpu_feature()) {
    Halide::Var bx, by, tx, ty;
    if (indices.size() == 1) {
      f.gpu_tile(indices[0], bx, tx, 32, Halide::TailStrategy::GuardWithIf);
      if (is_reduction && r)
        f.update().gpu_tile(indices[0], bx, tx, 32, Halide::TailStrategy::GuardWithIf).reorder(r->x, tx, bx);
    } else {
      f.gpu_tile(indices[0], indices[1], bx, by, tx, ty, 8, 8, Halide::TailStrategy::GuardWithIf);
      if (is_reduction && r)
        f.update().gpu_tile(indices[0], indices[1], bx, by, tx, ty, 8, 8, Halide::TailStrategy::GuardWithIf).reorder(r->x, tx, ty, bx, by);
    }
  } else {
    f.vectorize(indices[0], 8, Halide::TailStrategy::GuardWithIf);
    if (is_reduction && r) {
      if (indices.size() == 1)
        f.update().reorder(r->x, indices[0]);
      else
        f.update().reorder(r->x, indices[0], indices[1]);
      f.update().vectorize(indices[0], 8, Halide::TailStrategy::GuardWithIf);
    }
  }
}

inline Result kira_core(const Sampler &s_texture,
                        const Sampler &s_kiratexture,
                        const Sampler *s_dataTexture,
                        const StampDataLookup *stamp_data,
                        const Sampler *s_mask_texture,
                        UVExpr v_texcoord,
                        Expr u_stampCount,
                        Expr u_opacity0,
                        Expr u_dataTextureWidth,
                        UVExpr u_stampSizeInUV,
                        Expr u_canvasAspect,
                        bool texture_based,
                        bool sticker_premult,
                        bool with_mask,
                        MaskMode mask_mode,
                        bool flip_mask,
                        AnchorMode anchor,
                        BlendMode blend,
                        int max_stamps,
                        const std::vector<Halide::Var> &indices,
                        const Halide::Target &target) {
  uv_remap::detail::types(v_texcoord);
  i32_type(u_stampCount);
  uv_remap::detail::types(u_stampSizeInUV);
  uv_remap::detail::f32_type(u_canvasAspect);
  if (texture_based) {
    if (!s_dataTexture || !*s_dataTexture)
      throw std::invalid_argument("missing KIRA s_dataTexture sampler");
    uv_remap::detail::f32_type(u_dataTextureWidth);
    if (max_stamps < 1 || max_stamps > 1000)
      throw std::invalid_argument("KIRATextureBased requires max_stamps in [1, 1000]");
  } else {
    if (!stamp_data || !*stamp_data)
      throw std::invalid_argument("missing KIRA stamp_data lookup");
    uv_remap::detail::f32_type(u_opacity0);
    if (max_stamps < 1 || max_stamps > 100)
      throw std::invalid_argument("KIRA requires max_stamps in [1, 100]");
  }
  if (with_mask) {
    if (!s_mask_texture || !*s_mask_texture)
      throw std::invalid_argument("missing KIRAWithMask s_mask_texture sampler");
    validate(mask_mode);
  }
  validate(anchor);
  validate(blend);
  validate_indices(indices);

  std::vector<Expr> args;
  args.reserve(indices.size());
  for (const auto &v : indices) args.push_back(v);

  Halide::Func init_func;
  {
    Stage s_pre;
    UVExpr uv = s_pre.inputs(v_texcoord);
    RGBA src = sample(s_pre, s_texture, uv, 0xfu);
    Expr sc_cnt = u_stampCount;
    s_pre.valid = s_pre.valid && (sc_cnt <= Expr(max_stamps));
    Expr opa0;
    if (texture_based) {
      Expr dw = s_pre.let(u_dataTextureWidth);
      Expr u0 = s_pre.div(Expr(0.5f), dw);
      opa0 = sample(s_pre, *s_dataTexture, {u0, Expr(0.75f)}, 0x1u)[0];
    } else {
      opa0 = s_pre.let(u_opacity0);
    }
    Expr factor = s_pre.let(Halide::clamp(opa0, 0.0f, 1.0f));
    if (with_mask) {
      Expr mw = get_mask_weight(s_pre, *s_mask_texture, uv, mask_mode);
      if (!flip_mask) mw = s_pre.sub(1.0f, mw);
      factor = s_pre.mul(factor, mw);
    }
    init_func(indices) = Halide::Tuple(
        s_pre.seal(s_pre.valid),
        s_pre.seal(src[0]),
        s_pre.seal(src[1]),
        s_pre.seal(src[2]),
        s_pre.seal(src[3]),
        s_pre.seal(factor));
  }
  schedule_func(init_func, false, nullptr, indices, target);

  Halide::Func accum;
  Expr init_v = init_func(args)[0];
  accum(indices) = Halide::Tuple(
      init_v,
      init_func(args)[1],
      init_func(args)[2],
      init_func(args)[3]);

  Halide::RDom r(0, max_stamps);
  {
    Expr prev_valid = accum(args)[0];
    Expr prev_r = accum(args)[1];
    Expr prev_g = accum(args)[2];
    Expr prev_b = accum(args)[3];
    Expr active = (r.x < u_stampCount);

    Stage s_iter;
    UVExpr uv = s_iter.inputs(v_texcoord);
    UVExpr sz_uv = s_iter.inputs(u_stampSizeInUV);
    Expr aspect = s_iter.let(u_canvasAspect);

    RGBA data0;
    if (texture_based) {
      Expr dw = s_iter.let(u_dataTextureWidth);
      Expr ui = s_iter.div(s_iter.add(Halide::cast<float>(r.x), 0.5f), dw);
      data0 = sample(s_iter, *s_dataTexture, {ui, Expr(0.25f)}, 0xfu);
    } else {
      RGBA d = (*stamp_data)(r.x);
      uv_remap::detail::types(d);
      for (int c = 0; c < 4; ++c) data0[c] = s_iter.let(d[c]);
    }
    Expr cx = data0[0], cy = data0[1], scale = data0[2], rot = data0[3];
    Expr lx = s_iter.sub(uv[0], cx);
    Expr ly = s_iter.sub(uv[1], cy);
    Expr nrot = s_iter.let(-rot);
    Expr cs = s_iter.let(Halide::cos(nrot));
    Expr sn = s_iter.let(Halide::sin(nrot));
    Expr lp_x = s_iter.mul(lx, aspect);
    Expr lp_y = ly;
    // GLSL mat2(c, -s, s, c) * vec2(lp_x, lp_y): col0=(c,-s), col1=(s,c).
    Expr rp_x = s_iter.add(s_iter.mul(cs, lp_x), s_iter.mul(sn, lp_y));
    Expr rp_y = s_iter.add(s_iter.mul(s_iter.let(-sn), lp_x), s_iter.mul(cs, lp_y));
    Expr ruv_x = s_iter.div(rp_x, aspect);
    Expr ruv_y = rp_y;
    Expr rot_x = s_iter.div(ruv_x, s_iter.mul(sz_uv[0], scale));
    Expr rot_y = s_iter.div(ruv_y, s_iter.mul(sz_uv[1], scale));

    float off_x = 0.5f, off_y = 0.5f;
    if (anchor == AnchorMode::LeftTop) { off_x = 0.0f; off_y = 0.0f; }
    else if (anchor == AnchorMode::RightTop) { off_x = 1.0f; off_y = 0.0f; }
    else if (anchor == AnchorMode::LeftBottom) { off_x = 0.0f; off_y = 1.0f; }
    else if (anchor == AnchorMode::RightBottom) { off_x = 1.0f; off_y = 1.0f; }
    Expr su_x = (off_x == 0.0f) ? rot_x : s_iter.add(rot_x, off_x);
    Expr su_y = (off_y == 0.0f) ? rot_y : s_iter.add(rot_y, off_y);
    Expr in_bounds = (su_x >= 0.0f) && (su_x <= 1.0f) && (su_y >= 0.0f) && (su_y <= 1.0f);

    Stage s_hit;
    RGBA bc = sample(s_hit, s_kiratexture, {su_x, su_y}, 0xfu);
    if (sticker_premult) {
      Expr denom = s_hit.let(Halide::max(bc[3], 1e-4f));
      for (int c = 0; c < 3; ++c)
        bc[c] = s_hit.let(Halide::clamp(s_hit.div(bc[c], denom), 0.0f, 1.0f));
    }
    Expr opa = s_hit.let(Halide::clamp(bc[3], 0.0f, 1.0f));
    RGB base_rgb{s_hit.let(prev_r), s_hit.let(prev_g), s_hit.let(prev_b)};
    RGB hit_rgb;
    for (int c = 0; c < 3; ++c) {
      Expr blended = blend_channel(s_hit, base_rgb[c], bc[c], blend);
      hit_rgb[c] = mix_f32(s_hit, base_rgb[c], blended, opa);
    }

    s_iter.valid = s_iter.valid && Halide::select(in_bounds, s_hit.seal(s_hit.valid), Halide::cast<bool>(true));
    Expr next_r = Halide::select(in_bounds, s_hit.seal(hit_rgb[0]), prev_r);
    Expr next_g = Halide::select(in_bounds, s_hit.seal(hit_rgb[1]), prev_g);
    Expr next_b = Halide::select(in_bounds, s_hit.seal(hit_rgb[2]), prev_b);

    Expr step_ok = Halide::select(active, s_iter.seal(s_iter.valid), Halide::cast<bool>(true));
    accum(args) = Halide::Tuple(
        prev_valid && step_ok,
        Halide::select(active, s_iter.seal(next_r), prev_r),
        Halide::select(active, s_iter.seal(next_g), prev_g),
        Halide::select(active, s_iter.seal(next_b), prev_b));
  }
  schedule_func(accum, true, &r, indices, target);

  Stage s_post;
  s_post.valid = s_post.valid && accum(args)[0];
  Expr factor = s_post.let(init_func(args)[5]);
  RGBA out;
  for (int c = 0; c < 3; ++c) {
    Expr sr = s_post.let(init_func(args)[1 + c]);
    Expr rf = s_post.let(accum(args)[1 + c]);
    out[c] = s_post.seal(mix_f32(s_post, sr, rf, factor));
  }
  out[3] = init_func(args)[4];
  return {out, s_post.seal(s_post.valid)};
}
} // namespace detail

inline Result kira(const Sampler &s_texture,
                   const Sampler &s_kiratexture,
                   const StampDataLookup &stamp_data,
                   UVExpr v_texcoord,
                   Expr u_stampCount,
                   Expr u_opacity0,
                   UVExpr u_stampSizeInUV,
                   Expr u_canvasAspect,
                   AnchorMode anchor,
                   BlendMode blend,
                   int max_stamps,
                   const std::vector<Halide::Var> &indices,
                   const Halide::Target &target) {
  return detail::kira_core(
      s_texture, s_kiratexture, nullptr, &stamp_data, nullptr,
      v_texcoord, u_stampCount, u_opacity0, Expr(1.0f), u_stampSizeInUV, u_canvasAspect,
      false, false, false, MaskMode::Default, false, anchor, blend, max_stamps, indices, target);
}

inline Result kira_texture_based(const Sampler &s_texture,
                                 const Sampler &s_kiratexture,
                                 const Sampler &s_dataTexture,
                                 UVExpr v_texcoord,
                                 Expr u_stampCount,
                                 UVExpr u_stampSizeInUV,
                                 Expr u_canvasAspect,
                                 Expr u_dataTextureWidth,
                                 bool sticker_premult,
                                 AnchorMode anchor,
                                 BlendMode blend,
                                 int max_stamps,
                                 const std::vector<Halide::Var> &indices,
                                 const Halide::Target &target) {
  return detail::kira_core(
      s_texture, s_kiratexture, &s_dataTexture, nullptr, nullptr,
      v_texcoord, u_stampCount, Expr(0.0f), u_dataTextureWidth, u_stampSizeInUV, u_canvasAspect,
      true, sticker_premult, false, MaskMode::Default, false, anchor, blend, max_stamps, indices, target);
}

inline Result kira_with_mask(const Sampler &s_texture,
                             const Sampler &s_kiratexture,
                             const Sampler &s_mask_texture,
                             const StampDataLookup &stamp_data,
                             UVExpr v_texcoord,
                             Expr u_stampCount,
                             Expr u_opacity0,
                             UVExpr u_stampSizeInUV,
                             Expr u_canvasAspect,
                             MaskMode mask_mode,
                             bool flip_mask,
                             AnchorMode anchor,
                             BlendMode blend,
                             int max_stamps,
                             const std::vector<Halide::Var> &indices,
                             const Halide::Target &target) {
  return detail::kira_core(
      s_texture, s_kiratexture, nullptr, &stamp_data, &s_mask_texture,
      v_texcoord, u_stampCount, u_opacity0, Expr(1.0f), u_stampSizeInUV, u_canvasAspect,
      false, false, true, mask_mode, flip_mask, anchor, blend, max_stamps, indices, target);
}

inline Result kira_texture_based_with_mask(const Sampler &s_texture,
                                           const Sampler &s_kiratexture,
                                           const Sampler &s_dataTexture,
                                           const Sampler &s_mask_texture,
                                           UVExpr v_texcoord,
                                           Expr u_stampCount,
                                           UVExpr u_stampSizeInUV,
                                           Expr u_canvasAspect,
                                           Expr u_dataTextureWidth,
                                           bool sticker_premult,
                                           MaskMode mask_mode,
                                           bool flip_mask,
                                           AnchorMode anchor,
                                           BlendMode blend,
                                           int max_stamps,
                                           const std::vector<Halide::Var> &indices,
                                           const Halide::Target &target) {
  return detail::kira_core(
      s_texture, s_kiratexture, &s_dataTexture, nullptr, &s_mask_texture,
      v_texcoord, u_stampCount, Expr(0.0f), u_dataTextureWidth, u_stampSizeInUV, u_canvasAspect,
      true, sticker_premult, true, mask_mode, flip_mask, anchor, blend, max_stamps, indices, target);
}
} // namespace pixelmaster::graph::kira_composite_consumers
