#pragma once
#include "uv_remap.h"
#include <stdexcept>

// Exact provided-input bodies of glsl/glsl/Paint/IDPhotoTypesettingLine.frag,
// glsl/PaintFX/BrushStamp.frag, glsl/PaintFX/StructureTensor.frag,
// glsl/Color.frag, glsl/Point.frag and glsl/Label/MultiLabel.frag.
// All samplers, varyings and scalar/int/vec uniforms are caller-supplied.
// No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::paintfx_idphoto_consumers {
using Halide::Expr;
using RGB = std::array<Expr, 3>;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;

// Read `valid` on the host after device completion. The source fragments have
// no discard and no device-side requirement.
struct Result { RGBA rgba; Expr valid; };

inline void check_valid(bool valid) {
  if (!valid)
    throw std::domain_error("paintfx_idphoto_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

inline void i32_type(const Expr &x) {
  if (!x.defined() || x.type() != Halide::Int(32))
    throw std::invalid_argument("paintfx_idphoto_consumers expects scalar Int32 uniform");
}

// All four callback components must be scalar F32. Only components the shader
// reads are let, so an unused channel cannot poison validity.
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing paintfx/idphoto consumer sampler");
  uv = s.inputs(uv);
  RGBA rgba = callback(uv[0], uv[1]);
  uv_remap::detail::types(rgba);
  for (int c = 0; c < 4; ++c)
    if (used & (1u << c)) rgba[c] = s.let(rgba[c]);
  return rgba;
}

inline Expr rec709_luma(Stage &s, const RGBA &c) {
  return s.add(s.add(s.mul(c[0], 0.2126f), s.mul(c[1], 0.7152f)), s.mul(c[2], 0.0722f));
}

inline Result finish(Stage &s, RGBA rgba) {
  for (auto &v : rgba) v = s.seal(v);
  return {rgba, s.seal(s.valid)};
}
} // namespace detail

// IDPhotoTypesettingLine.frag:
// if (u_mode == 0) gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0);
// else {
//   vec2 canvasPos = v_texcoordSrc * vec2(u_canvasWidth, u_canvasHeight);
//   bool inSpacingArea = (canvasPos.x < u_spacingLeft) || (canvasPos.x >= u_canvasWidth - u_spacingRight)
//                     || (canvasPos.y >= u_canvasHeight - u_spacingBottom) || (canvasPos.y < u_spacingTop);
//   if (inSpacingArea) {
//     bool inGridArea = (canvasPos.x >= u_gridLeft && canvasPos.x <= u_gridRight &&
//                        canvasPos.y >= u_gridTop && canvasPos.y <= u_gridBottom);
//     gl_FragColor = inGridArea ? vec4(u_spacingColor, 1.0) : vec4(1.0, 1.0, 1.0, 1.0);
//   } else {
//     gl_FragColor = texture2D(s_texture, v_texcoordSrc);
//   }
// }
inline Result id_photo_typesetting_line(const Sampler &s_texture,
                                        UVExpr uv_src,
                                        Expr u_mode,
                                        Expr u_canvasWidth, Expr u_canvasHeight,
                                        Expr u_spacingLeft, Expr u_spacingRight,
                                        Expr u_spacingTop, Expr u_spacingBottom,
                                        RGB u_spacingColor,
                                        Expr u_gridLeft, Expr u_gridRight,
                                        Expr u_gridTop, Expr u_gridBottom) {
  if (!s_texture) throw std::invalid_argument("missing IDPhotoTypesettingLine sampler");
  uv_remap::detail::types(uv_src);
  detail::i32_type(u_mode);
  uv_remap::detail::f32_type(u_canvasWidth);
  uv_remap::detail::f32_type(u_canvasHeight);
  uv_remap::detail::f32_type(u_spacingLeft);
  uv_remap::detail::f32_type(u_spacingRight);
  uv_remap::detail::f32_type(u_spacingTop);
  uv_remap::detail::f32_type(u_spacingBottom);
  uv_remap::detail::types(u_spacingColor);
  uv_remap::detail::f32_type(u_gridLeft);
  uv_remap::detail::f32_type(u_gridRight);
  uv_remap::detail::f32_type(u_gridTop);
  uv_remap::detail::f32_type(u_gridBottom);

  detail::Stage s;
  Expr is_mode0 = (u_mode == 0);

  detail::Stage s_m1;
  UVExpr uvs = s_m1.inputs(uv_src);
  Expr cw = s_m1.let(u_canvasWidth), ch = s_m1.let(u_canvasHeight);
  Expr sl = s_m1.let(u_spacingLeft), sr = s_m1.let(u_spacingRight);
  Expr st = s_m1.let(u_spacingTop), sb = s_m1.let(u_spacingBottom);
  Expr cpx = s_m1.mul(uvs[0], cw);
  Expr cpy = s_m1.mul(uvs[1], ch);
  Expr right_edge = s_m1.sub(cw, sr);
  Expr bottom_edge = s_m1.sub(ch, sb);
  Expr in_spacing = (cpx < sl) || (cpx >= right_edge) || (cpy >= bottom_edge) || (cpy < st);

  detail::Stage s_sp;
  Expr gl = s_sp.let(u_gridLeft), gr = s_sp.let(u_gridRight);
  Expr gt = s_sp.let(u_gridTop), gb = s_sp.let(u_gridBottom);
  Expr in_grid = (cpx >= gl) && (cpx <= gr) && (cpy >= gt) && (cpy <= gb);
  detail::Stage s_gd;
  RGB sc = s_gd.inputs(u_spacingColor);
  s_sp.valid = s_sp.valid && Halide::select(in_grid, s_gd.seal(s_gd.valid), Halide::cast<bool>(true));
  RGBA sp_out{
      s_sp.let(Halide::select(in_grid, s_gd.seal(sc[0]), 1.0f)),
      s_sp.let(Halide::select(in_grid, s_gd.seal(sc[1]), 1.0f)),
      s_sp.let(Halide::select(in_grid, s_gd.seal(sc[2]), 1.0f)),
      Expr(1.0f)};

  detail::Stage s_tex;
  RGBA tex_out = detail::sample(s_tex, s_texture, uvs, 0xfu);

  s_m1.valid = s_m1.valid && Halide::select(in_spacing, s_sp.seal(s_sp.valid), s_tex.seal(s_tex.valid));
  RGBA m1_out;
  for (int k = 0; k < 4; ++k)
    m1_out[k] = s_m1.let(Halide::select(in_spacing, s_sp.seal(sp_out[k]), s_tex.seal(tex_out[k])));

  s.valid = s.valid && Halide::select(is_mode0, Halide::cast<bool>(true), s_m1.seal(s_m1.valid));
  RGBA mode0{Expr(0.0f), Expr(0.0f), Expr(0.0f), Expr(1.0f)};
  RGBA out;
  for (int k = 0; k < 4; ++k)
    out[k] = s.let(Halide::select(is_mode0, mode0[k], s_m1.seal(m1_out[k])));
  return detail::finish(s, out);
}

// BrushStamp.frag:
// vec4 stamp = texture2D(s_brush_stamp, v_texcoordOut);
// vec4 srcColor = texture2D(s_src_color, v_canvasUvOut);
// vec3 rgb = srcColor.rgb * v_colorOut.rgb;
// float a = stamp.a * v_colorOut.a * srcColor.a;
// if (u_useFaceMask == 1) { a *= texture2D(s_face_mask, v_fragUvOut).r; }
// gl_FragColor = vec4(rgb, a);
inline Result brush_stamp(const Sampler &s_brush_stamp,
                          const Sampler &s_src_color,
                          const Sampler &s_face_mask,
                          UVExpr uv_out,
                          UVExpr canvas_uv_out,
                          UVExpr frag_uv_out,
                          RGBA color_out,
                          Expr u_useFaceMask) {
  if (!s_face_mask) throw std::invalid_argument("missing BrushStamp face mask sampler");
  uv_remap::detail::types(uv_out);
  uv_remap::detail::types(canvas_uv_out);
  uv_remap::detail::types(frag_uv_out);
  uv_remap::detail::types(color_out);
  detail::i32_type(u_useFaceMask);

  detail::Stage s;
  RGBA stamp = detail::sample(s, s_brush_stamp, uv_out, 0x8u);
  RGBA src = detail::sample(s, s_src_color, canvas_uv_out, 0xfu);
  RGBA col = s.inputs(color_out);

  RGBA out;
  for (int k = 0; k < 3; ++k) out[k] = s.mul(src[k], col[k]);
  Expr a = s.mul(s.mul(stamp[3], col[3]), src[3]);

  Expr use_fm = (u_useFaceMask == 1);
  detail::Stage s_fm;
  RGBA fm = detail::sample(s_fm, s_face_mask, frag_uv_out, 0x1u);
  Expr a_fm = s_fm.mul(a, fm[0]);

  s.valid = s.valid && Halide::select(use_fm, s_fm.seal(s_fm.valid), Halide::cast<bool>(true));
  out[3] = s.let(Halide::select(use_fm, s_fm.seal(a_fm), a));
  return detail::finish(s, out);
}

// StructureTensor.frag:
// 8-tap Rec.709 luma Sobel / 4 -> E = Ix*Ix, Fenc = (Ix*Iy)*0.5 + 0.5, G = Iy*Iy, A = 1.0.
inline Result structure_tensor(const Sampler &s_texture,
                               UVExpr uv_out,
                               UVExpr u_texelSize) {
  uv_remap::detail::types(uv_out);
  uv_remap::detail::types(u_texelSize);

  detail::Stage s;
  uv_out = s.inputs(uv_out);
  UVExpr t = s.inputs(u_texelSize);
  Expr ntx = s.let(-t[0]), nty = s.let(-t[1]);

  auto tap = [&](Expr dx, Expr dy) -> Expr {
    UVExpr p{s.add(uv_out[0], dx), s.add(uv_out[1], dy)};
    return detail::rec709_luma(s, detail::sample(s, s_texture, p, 0x7u));
  };
  Expr tl = tap(ntx, nty);
  Expr tc = tap(Expr(0.0f), nty);
  Expr tr = tap(t[0], nty);
  Expr ml = tap(ntx, Expr(0.0f));
  Expr mr = tap(t[0], Expr(0.0f));
  Expr bl = tap(ntx, t[1]);
  Expr bc = tap(Expr(0.0f), t[1]);
  Expr br = tap(t[0], t[1]);

  Expr ix_sum = s.sub(s.sub(s.sub(s.add(s.add(tr, s.mul(2.0f, mr)), br), tl), s.mul(2.0f, ml)), bl);
  Expr iy_sum = s.sub(s.sub(s.sub(s.add(s.add(bl, s.mul(2.0f, bc)), br), tl), s.mul(2.0f, tc)), tr);
  Expr ix = s.mul(ix_sum, 0.25f);
  Expr iy = s.mul(iy_sum, 0.25f);
  Expr E = s.mul(ix, ix);
  Expr G = s.mul(iy, iy);
  Expr F = s.mul(ix, iy);
  Expr Fenc = s.add(s.mul(F, 0.5f), 0.5f);
  return detail::finish(s, {E, Fenc, G, Expr(1.0f)});
}

// Color.frag: gl_FragColor = u_color;
inline Result solid_color(RGBA u_color) {
  uv_remap::detail::types(u_color);
  detail::Stage s;
  return detail::finish(s, s.inputs(u_color));
}

// Point.frag: gl_FragColor = vec4(u_drawColor, 1.0);
inline Result point_color(RGB u_drawColor) {
  uv_remap::detail::types(u_drawColor);
  detail::Stage s;
  RGB c = s.inputs(u_drawColor);
  return detail::finish(s, {c[0], c[1], c[2], Expr(1.0f)});
}

// MultiLabel.frag: gl_FragColor = vec4(v_color.rgb, 1.0);
inline Result multi_label(RGB v_color) {
  uv_remap::detail::types(v_color);
  detail::Stage s;
  RGB c = s.inputs(v_color);
  return detail::finish(s, {c[0], c[1], c[2], Expr(1.0f)});
}
} // namespace pixelmaster::graph::paintfx_idphoto_consumers
