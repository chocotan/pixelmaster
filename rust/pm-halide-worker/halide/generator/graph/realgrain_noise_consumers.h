#pragma once
#include "uv_remap.h"
#include <stdexcept>

// Exact provided-input bodies of glsl/RealGrain/NoiseCopy.frag,
// glsl/RealGrain/NoiseBlend.frag and glsl/RealGrain/NoiseMerge.frag.
// All samplers, varyings and vec4 uniforms are caller-supplied.
// No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::realgrain_noise_consumers {
using Halide::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;

// Read `valid` on the host after device completion. The source fragments have
// no discard and no device-side requirement.
struct Result { RGBA rgba; Expr valid; };

inline void check_valid(bool valid) {
  if (!valid)
    throw std::domain_error("realgrain_noise_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;
using RGB = std::array<Expr, 3>;

// All four callback components must be scalar F32. Pass Stage-bound Variables
// uv[0], uv[1] directly to avoid exponential Let-tree duplication.
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing realgrain consumer sampler");
  uv = s.inputs(uv);
  RGBA rgba = callback(uv[0], uv[1]);
  uv_remap::detail::types(rgba);
  for (int c = 0; c < 4; ++c)
    if (used & (1u << c)) rgba[c] = s.let(rgba[c]);
  return rgba;
}

inline Expr mod1024(Stage &s, Expr x) {
  Expr q = s.let(Halide::floor(s.div(x, 1024.0f)));
  return s.sub(x, s.mul(1024.0f, q));
}

inline RGBA catmull_rom(Stage &s, const Sampler &tex, UVExpr uv, UVExpr tex_size, unsigned used) {
  std::array<std::array<Expr, 3>, 2> pos, weight;
  for (int k = 0; k < 2; ++k) {
    Expr samplePos = s.mul(uv[k], tex_size[k]);
    Expr texPos1 = s.add(s.let(Halide::floor(s.sub(samplePos, 0.5f))), 0.5f);
    Expr f = s.sub(samplePos, texPos1);
    Expr w0 = s.mul(f, s.add(-0.5f, s.mul(f, s.sub(1.0f, s.mul(0.5f, f)))));
    Expr w1 = s.add(1.0f, s.mul(s.mul(f, f), s.add(-2.5f, s.mul(1.5f, f))));
    Expr w2 = s.mul(f, s.add(0.5f, s.mul(f, s.sub(2.0f, s.mul(1.5f, f)))));
    Expr w3 = s.mul(s.mul(f, f), s.add(-0.5f, s.mul(0.5f, f)));
    Expr w12 = s.add(w1, w2);
    Expr offset12 = s.div(w2, w12);
    pos[k] = {
        s.div(s.sub(texPos1, 1.0f), tex_size[k]),
        s.div(s.add(texPos1, offset12), tex_size[k]),
        s.div(s.add(texPos1, 2.0f), tex_size[k])};
    weight[k] = {w0, w12, w3};
  }
  RGBA result{Expr(0.0f), Expr(0.0f), Expr(0.0f), Expr(0.0f)};
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 3; ++x) {
      RGBA t = sample(s, tex, {pos[0][x], pos[1][y]}, used);
      for (int c = 0; c < 4; ++c) {
        if (used & (1u << c))
          result[c] = s.add(result[c], s.mul(s.mul(t[c], weight[0][x]), weight[1][y]));
      }
    }
  }
  return result;
}

inline RGB convert_rgb2yuv(Stage &s, const RGB &c) {
  Expr R = c[0], G = c[1], B = c[2];
  Expr Y = s.add(s.add(s.mul(0.257f, R), s.mul(0.504f, G)), s.mul(0.098f, B));
  Expr V = s.sub(s.sub(s.mul(0.439f, R), s.mul(0.368f, G)), s.mul(0.071f, B));
  Expr U = s.add(s.sub(s.mul(-0.148f, R), s.mul(0.291f, G)), s.mul(0.439f, B));
  return {Y, V, U};
}

inline RGB convert_yuv2rgb(Stage &s, const RGB &c) {
  Expr Y = c[0], V = c[1], U = c[2];
  Expr r = s.add(s.mul(1.164f, Y), s.mul(1.596f, V));
  Expr g = s.sub(s.sub(s.mul(1.164f, Y), s.mul(0.813f, V)), s.mul(0.391f, U));
  Expr b = s.add(s.mul(1.164f, Y), s.mul(2.018f, U));
  return {
      s.let(Halide::clamp(r, 0.0f, 1.0f)),
      s.let(Halide::clamp(g, 0.0f, 1.0f)),
      s.let(Halide::clamp(b, 0.0f, 1.0f))};
}

inline Result finish(Stage &s, RGBA rgba) {
  for (auto &v : rgba) v = s.seal(v);
  return {rgba, s.seal(s.valid)};
}
} // namespace detail

// NoiseCopy.frag:
// noise_index = mod(v_texcoordOut * width_height.rg + width_height.ba, 1024.0) / 1024.0;
// gl_FragColor = SampleTextureCatmullRom(s_texture, noise_index, vec2(1024, 1024));
inline Result noise_copy(const Sampler &s_texture,
                         UVExpr v_texcoordOut,
                         RGBA width_height) {
  uv_remap::detail::types(v_texcoordOut);
  uv_remap::detail::types(width_height);

  detail::Stage s;
  UVExpr uv = s.inputs(v_texcoordOut);
  RGBA wh = s.inputs(width_height);
  UVExpr noise_index{
      s.div(detail::mod1024(s, s.add(s.mul(uv[0], wh[0]), wh[2])), 1024.0f),
      s.div(detail::mod1024(s, s.add(s.mul(uv[1], wh[1]), wh[3])), 1024.0f)};
  RGBA noise = detail::catmull_rom(s, s_texture, noise_index, {Expr(1024.0f), Expr(1024.0f)}, 0xfu);
  return detail::finish(s, noise);
}

// NoiseBlend.frag:
// ConvertRGB2YUV(rgba.rgb), tiled 1024x1024 CatmullRom s_noise_tex,
// hsm_index = yuv.r / (219.0/255.0), s_hsm_weight_tex(vec2(hsm_index, 0.5)).rgb,
// clamp Y=[0, 219.06/255.0], V=[-111.96/255.0, 111.96/255.0], U=[-111.92/255.0, 111.92/255.0],
// ConvertYUV2RGB, preserving rgba.a bit-exactly.
inline Result noise_blend(const Sampler &s_texture,
                          const Sampler &s_noise_tex,
                          const Sampler &s_hsm_weight_tex,
                          UVExpr v_texcoordOut,
                          RGBA width_height,
                          RGBA strength,
                          RGBA threshold) {
  uv_remap::detail::types(v_texcoordOut);
  uv_remap::detail::types(width_height);
  uv_remap::detail::types(strength);
  uv_remap::detail::types(threshold);

  detail::Stage s;
  UVExpr uv = s.inputs(v_texcoordOut);
  RGBA wh = s.inputs(width_height);

  RGBA rgba = detail::sample(s, s_texture, uv, 0xfu);
  detail::RGB yuv = detail::convert_rgb2yuv(s, {rgba[0], rgba[1], rgba[2]});

  UVExpr noise_index{
      s.div(detail::mod1024(s, s.add(s.mul(uv[0], wh[0]), wh[2])), 1024.0f),
      s.div(detail::mod1024(s, s.add(s.mul(uv[1], wh[1]), wh[3])), 1024.0f)};
  RGBA raw_noise = detail::catmull_rom(s, s_noise_tex, noise_index, {Expr(1024.0f), Expr(1024.0f)}, 0x7u);

  Expr hsm_index = s.div(yuv[0], s.div(219.0f, 255.0f));
  RGBA hsm_weight = detail::sample(s, s_hsm_weight_tex, {hsm_index, Expr(0.5f)}, 0x7u);

  detail::RGB noise_scaled;
  for (int k = 0; k < 3; ++k) {
    Expr n = s.mul(s.mul(s.sub(raw_noise[k], 0.5f), 2.0f), s.let(threshold[k]));
    noise_scaled[k] = s.mul(s.mul(n, s.let(strength[k])), hsm_weight[k]);
  }

  detail::RGB out_yuv{
      s.let(Halide::clamp(s.add(yuv[0], noise_scaled[0]), 0.0f, s.div(219.06f, 255.0f))),
      s.let(Halide::clamp(s.add(yuv[1], noise_scaled[1]), s.div(-111.96f, 255.0f), s.div(111.96f, 255.0f))),
      s.let(Halide::clamp(s.add(yuv[2], noise_scaled[2]), s.div(-111.92f, 255.0f), s.div(111.92f, 255.0f)))};
  detail::RGB out_rgb = detail::convert_yuv2rgb(s, out_yuv);
  return detail::finish(s, {out_rgb[0], out_rgb[1], out_rgb[2], rgba[3]});
}

// NoiseMerge.frag:
// Same YUV grain pipeline as NoiseBlend except SampleTextureCatmullRom(s_noise_tex, v_texcoordOut, width_height.rg).
inline Result noise_merge(const Sampler &s_texture,
                          const Sampler &s_noise_tex,
                          const Sampler &s_hsm_weight_tex,
                          UVExpr v_texcoordOut,
                          RGBA width_height,
                          RGBA strength,
                          RGBA threshold) {
  uv_remap::detail::types(v_texcoordOut);
  uv_remap::detail::types(width_height);
  uv_remap::detail::types(strength);
  uv_remap::detail::types(threshold);

  detail::Stage s;
  UVExpr uv = s.inputs(v_texcoordOut);
  UVExpr tex_size{s.let(width_height[0]), s.let(width_height[1])};

  RGBA rgba = detail::sample(s, s_texture, uv, 0xfu);
  detail::RGB yuv = detail::convert_rgb2yuv(s, {rgba[0], rgba[1], rgba[2]});

  RGBA raw_noise = detail::catmull_rom(s, s_noise_tex, uv, tex_size, 0x7u);

  Expr hsm_index = s.div(yuv[0], s.div(219.0f, 255.0f));
  RGBA hsm_weight = detail::sample(s, s_hsm_weight_tex, {hsm_index, Expr(0.5f)}, 0x7u);

  detail::RGB noise_scaled;
  for (int k = 0; k < 3; ++k) {
    Expr n = s.mul(s.mul(s.sub(raw_noise[k], 0.5f), 2.0f), s.let(threshold[k]));
    noise_scaled[k] = s.mul(s.mul(n, s.let(strength[k])), hsm_weight[k]);
  }

  detail::RGB out_yuv{
      s.let(Halide::clamp(s.add(yuv[0], noise_scaled[0]), 0.0f, s.div(219.06f, 255.0f))),
      s.let(Halide::clamp(s.add(yuv[1], noise_scaled[1]), s.div(-111.96f, 255.0f), s.div(111.96f, 255.0f))),
      s.let(Halide::clamp(s.add(yuv[2], noise_scaled[2]), s.div(-111.92f, 255.0f), s.div(111.92f, 255.0f)))};
  detail::RGB out_rgb = detail::convert_yuv2rgb(s, out_yuv);
  return detail::finish(s, {out_rgb[0], out_rgb[1], out_rgb[2], rgba[3]});
}
} // namespace pixelmaster::graph::realgrain_noise_consumers
