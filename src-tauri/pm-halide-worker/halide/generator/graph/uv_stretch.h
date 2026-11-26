#pragma once
// Consumer-only implementation of the authenticated plaintext fragments
// source/GlobalStretch.frag and source/AIBodyReshape.frag.
//
// The shared batch-109 Stage helper is reused verbatim for scalar F32 typing,
// ordered Let bindings and finite/intermediate validity tracking.  No producer,
// pose, model, template or geometry code is represented here.
#include "uv_fields.h"

namespace pixelmaster::graph::uv_stretch {
using Halide::Expr;
using RGBA = uv_fields::RGBA;
using Result = uv_fields::Result;
using Sampler = uv_fields::Sampler;
using UV = uv_fields::UV;
using uv_fields::check_valid;

namespace detail {
using Stage = uv_fields::detail::Stage;

// GlobalStretch.frag GetFactor: ((x*x - 1)*x), original grouping.
inline Expr get_factor(Stage &s, Expr x) {
  return s.mul(s.sub(s.mul(x, x), 1.f), x);
}

// GlobalStretch.frag GetOffset, including both piecewise branches, the original
// clamp order, and the exact denominators/ref values/factor grouping.
inline Expr get_offset(Stage &s, Expr input_val, Expr res_min, Expr res_max,
                       Expr org_min, Expr org_max, Expr factor,
                       Expr org_scale_factor, Expr more_ref_val,
                       Expr org_ref_ratio) {
  Expr len_inv_ratio = s.div(s.sub(res_max, res_min), s.sub(org_max, org_min));
  Expr start_inv_ratio = s.div(res_min, org_min);
  Expr end_inv_ratio = s.div(s.sub(1.f, res_max), s.sub(1.f, org_max));

  Expr more_val_by_loc =
      s.sub(s.sub(end_inv_ratio, len_inv_ratio),
            s.mul(org_scale_factor, s.sub(len_inv_ratio, start_inv_ratio)));
  Expr less_val_by_loc =
      s.sub(s.sub(len_inv_ratio, start_inv_ratio),
            s.mul(org_ref_ratio, more_val_by_loc));

  Expr ref_more_val = s.div(more_val_by_loc, more_ref_val);
  Expr ref_less_val =
      s.div(s.mul(s.mul(factor, 0.5f), less_val_by_loc), org_max);

  const Expr lower = input_val < org_min;
  const Expr upper = !lower && input_val > org_max;
  Stage lo, hi, mid;
  Expr ratio_less = lo.div(Halide::select(lower, input_val, org_min), org_min);
  Expr factor_less = get_factor(lo, ratio_less);
  Expr res_less = lo.add(lo.mul(ratio_less, res_min),
      lo.mul(lo.div(lo.mul(org_min, org_min), factor), lo.mul(factor_less, ref_less_val)));

  Expr pad_val = hi.sub(1.f, org_max);
  Expr ratio_more = hi.div(hi.sub(Halide::select(upper, input_val, org_max), org_max), pad_val);
  Expr inv_ratio_more = hi.sub(1.f, ratio_more);
  Expr inv_factor_more = get_factor(hi, inv_ratio_more);
  Expr res_more = hi.add(hi.add(hi.mul(inv_ratio_more, res_max), ratio_more),
      hi.mul(hi.div(hi.mul(pad_val, pad_val), factor), hi.mul(inv_factor_more, ref_more_val)));

  Expr length = mid.sub(org_max, org_min);
  Expr ratio_mid = mid.div(mid.sub(Halide::select(!lower && !upper, input_val, org_min), org_min), length);
  Expr inv_ratio_mid = mid.sub(1.f, ratio_mid);
  Expr factor_mid = get_factor(mid, ratio_mid);
  Expr inv_factor_mid = get_factor(mid, inv_ratio_mid);
  Expr res_mid = mid.add(mid.add(mid.mul(inv_ratio_mid, res_min), mid.mul(ratio_mid, res_max)),
      mid.mul(mid.div(mid.mul(length, length), factor),
              mid.add(mid.mul(inv_factor_mid, ref_less_val), mid.mul(factor_mid, ref_more_val))));

  s.valid = s.valid && Halide::select(lower, lo.wrap(lo.valid),
                                      upper, hi.wrap(hi.valid), mid.wrap(mid.valid));
  Expr res_val = Halide::select(lower, lo.wrap(res_less),
                                upper, hi.wrap(res_more), mid.wrap(res_mid));
  // GLSL clamp(res_val, 0.0, 1.0) == min(max(res_val, 0), 1).
  res_val = Halide::min(Halide::max(res_val, Expr(0.f)), Expr(1.f));
  return s.sub(res_val, input_val);
}

// Shared nine-tap Catmull-Rom expansion.  Position*textureSize is formed before
// floor; all nine weights and the row-major additive order are source-identical.
inline RGBA catmull_rom(Stage &s, const Sampler &tex, UV uv, UV texture_size) {
  std::array<UV, 3> pos, weight;
  for (int a = 0; a < 2; ++a) {
    s.valid = s.valid && texture_size[a] > 0.f;
    Expr sample_pos = s.mul(uv[a], texture_size[a]);
    Expr pos1 = s.add(s.input(Halide::floor(s.sub(sample_pos, 0.5f))), 0.5f);
    Expr f = s.sub(sample_pos, pos1);

    Expr w0 = s.mul(f, s.add(-0.5f, s.mul(f, s.sub(1.f, s.mul(0.5f, f)))));
    Expr w1 = s.add(1.f, s.mul(s.mul(f, f), s.add(-2.5f, s.mul(1.5f, f))));
    Expr w2 = s.mul(f, s.add(0.5f, s.mul(f, s.sub(2.f, s.mul(1.5f, f)))));
    Expr w3 = s.mul(s.mul(f, f), s.add(-0.5f, s.mul(0.5f, f)));

    Expr w12 = s.add(w1, w2);
    Expr offset12 = s.div(w2, w12);

    pos[0][a] = s.div(s.sub(pos1, 1.f), texture_size[a]);
    pos[1][a] = s.div(s.add(pos1, offset12), texture_size[a]);
    pos[2][a] = s.div(s.add(pos1, 2.f), texture_size[a]);
    weight[0][a] = w0;
    weight[1][a] = w12;
    weight[2][a] = w3;
  }

  RGBA result = {0.f, 0.f, 0.f, 0.f};
  for (int y = 0; y < 3; ++y)
    for (int x = 0; x < 3; ++x) {
      RGBA sample = s.sample(tex, {pos[x][0], pos[y][1]});
      for (int c = 0; c < 4; ++c)
        result[c] =
            s.add(result[c], s.mul(s.mul(sample[c], weight[x][0]), weight[y][1]));
    }
  return result;
}
} // namespace detail

// GlobalStretch.frag.  All scalar/map/UV/texture inputs are supplied by the
// caller.  uvmap/uvmap_ba/catmull_rom are host compile-time variants, matching
// the fragment's preprocessor macros; they are never Expr/I32 flags.
inline Result global_stretch(
    UV uv, const Sampler &source, const Sampler &mask, Expr res_min,
    Expr res_max, Expr org_min, Expr org_max, Expr factor,
    Expr org_scale_factor, Expr more_ref_val, Expr org_ref_ratio,
    bool uvmap = false, bool uvmap_ba = false, bool catmull_rom = false,
    UV texture_size = {Expr(1.f), Expr(1.f)}) {
  detail::Stage s;
  uv = s.inputs(uv);
  RGBA mask_sample = s.sample(mask, uv);
  Expr mask_weight = mask_sample[0];
  const Expr active = mask_weight != 0.f;
  // The source skips GetOffset entirely when mask.r is zero.
  detail::Stage offset_stage;
  auto selected = [&](Expr value, float fallback) {
    uv_fields::detail::scalar(value);
    return offset_stage.input(Halide::select(active, value, Expr(fallback)));
  };
  res_min = selected(res_min, .25f); res_max = selected(res_max, .75f);
  org_min = selected(org_min, .25f); org_max = selected(org_max, .75f);
  factor = selected(factor, 1.f); org_scale_factor = selected(org_scale_factor, 0.f);
  more_ref_val = selected(more_ref_val, 1.f); org_ref_ratio = selected(org_ref_ratio, 0.f);
  Expr offset = detail::get_offset(offset_stage, Halide::select(active, uv[0], Expr(.5f)),
                                   res_min, res_max, org_min, org_max, factor,
                                   org_scale_factor, more_ref_val, org_ref_ratio);
  offset = s.bind(offset_stage.wrap(offset));
  s.valid = s.valid && Halide::select(active, offset_stage.wrap(offset_stage.valid), Halide::cast<bool>(true));
  Expr res_x = Halide::select(active, s.add(uv[0], s.mul(offset, mask_weight)), uv[0]);
  UV res_texcoord = {res_x, uv[1]};

  // The fragment's macro branches are host bools in this API.
  if (uvmap) {
    RGBA res_color = s.sample(source, res_texcoord);
    RGBA cur_color = s.sample(source, uv);
    Expr dx = s.sub(res_texcoord[0], uv[0]);
    Expr dy = s.sub(res_texcoord[1], uv[1]);
    if (uvmap_ba) {
      res_color[2] = s.add(res_color[2], dx);
      res_color[3] = s.add(res_color[3], dy);
      res_color[0] = cur_color[0];
      res_color[1] = cur_color[1];
    } else {
      res_color[0] = s.add(res_color[0], dx);
      res_color[1] = s.add(res_color[1], dy);
      res_color[2] = cur_color[2];
      res_color[3] = cur_color[3];
    }
    return s.finish(res_color);
  }
  if (catmull_rom) {
    texture_size = s.inputs(texture_size);
    return s.finish(detail::catmull_rom(s, source, res_texcoord, texture_size));
  }
  return s.finish(s.sample(source, res_texcoord));
}

// AIBodyReshape.frag.  float_texture is host bool (ENABLE_FLOAT_TEXTURE);
// ratio is not evaluated in float-texture mode, exactly as the source omits
// u_ratio.  uvmap and catmull_rom are host bools as well.
inline Result aibody_reshape(
    UV uv, const Sampler &source, const Sampler &lut, Expr ratio, Expr shift_w,
    Expr shift_h, bool uvmap = false, bool catmull_rom = false,
    bool float_texture = false, UV texture_size = {Expr(1.f), Expr(1.f)}) {
  detail::Stage s;
  uv = s.inputs(uv);
  shift_w = s.input(shift_w);
  shift_h = s.input(shift_h);
  if (!float_texture) ratio = s.input(ratio);

  RGBA lut_sample = s.sample(lut, uv);
  Expr x_shift, y_shift;
  if (float_texture) {
    x_shift = s.div(lut_sample[0], shift_w);
    y_shift = s.div(lut_sample[1], shift_h);
  } else {
    Expr r = s.mul(lut_sample[0], 255.f);
    Expr g = s.mul(lut_sample[1], 255.f);
    Expr b = s.mul(lut_sample[2], 255.f);
    Expr a = s.mul(lut_sample[3], 255.f);
    x_shift = s.div(
        s.div(s.sub(s.add(s.mul(r, 256.f), g), 32768.f), ratio), shift_w);
    y_shift = s.div(
        s.div(s.sub(s.add(s.mul(b, 256.f), a), 32768.f), ratio), shift_h);
  }

  UV sample_texcoord = {s.add(uv[0], x_shift), s.add(uv[1], y_shift)};
  if (uvmap) {
    RGBA res_color = s.sample(source, sample_texcoord);
    res_color[0] = s.add(res_color[0], x_shift);
    res_color[1] = s.add(res_color[1], y_shift);
    // BA (including alpha) stays as the warped source sample; the fragment
    // never restores it from the unwarped source coordinate.
    return s.finish(res_color);
  }
  if (catmull_rom) {
    texture_size = s.inputs(texture_size);
    return s.finish(
        detail::catmull_rom(s, source, sample_texcoord, texture_size));
  }
  return s.finish(s.sample(source, sample_texcoord));
}
} // namespace pixelmaster::graph::uv_stretch
