#pragma once
#include "uv_remap.h"
#include <stdexcept>

// Exact provided-input bodies of glsl/LensBlur/LB_ShowBokeh0.frag,
// glsl/LensBlur/LB_ShowBokeh2.frag, glsl/LensBlur/LB_BoxBlur.frag and
// glsl/LensBlur/LBS_Gamma.frag.
// All samplers, varyings and scalar/vec/int uniforms are caller-supplied.
// No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::lensblur_bokeh_consumers {
using Halide::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;

// Read `valid` on the host after device completion. The source fragments have
// no discard and no device-side requirement.
struct Result { RGBA rgba; Expr valid; };

inline void check_valid(bool valid) {
  if (!valid)
    throw std::domain_error("lensblur_bokeh_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

// All four callback components must be scalar F32. Only components the shader
// reads are let, so an unused channel cannot poison validity.
// Coordinates passed to callback are Stage-bound Variables (never sealed).
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing lensblur bokeh consumer sampler");
  uv = s.inputs(uv);
  RGBA rgba = callback(uv[0], uv[1]);
  uv_remap::detail::types(rgba);
  for (int c = 0; c < 4; ++c)
    if (used & (1u << c)) rgba[c] = s.let(rgba[c]);
  return rgba;
}

// GLSL pow(x, y) is undefined for x < 0 or (x == 0 && y <= 0).
inline Expr pow_f32(Stage &s, Expr base, Expr exp) {
  base = s.let(base);
  exp = s.let(exp);
  Expr ok = (base > 0.0f) || (base == 0.0f && exp > 0.0f);
  s.valid = s.valid && ok;
  Expr safe_base = Halide::select(base > 0.0f, base, 1.0f);
  Expr safe_exp = Halide::select(ok, exp, 1.0f);
  Expr p = s.let(Halide::pow(safe_base, safe_exp));
  return s.let(Halide::select(base == 0.0f && exp > 0.0f, 0.0f, p));
}

inline Result finish(Stage &s, RGBA rgba) {
  for (auto &v : rgba) v = s.seal(v);
  return {rgba, s.seal(s.valid)};
}
} // namespace detail

// LB_ShowBokeh0.frag:
// vec2 local_xy = v_texcoordOut * 2.0 - 1.0;
// local_xy.y = -local_xy.y;
// float x = local_xy.x * cos(fRotation) - local_xy.y * sin(fRotation);
// float y = local_xy.x * sin(fRotation) + local_xy.y * cos(fRotation);
// local_xy = vec2(x, y) * fAspectRatio;
// local_xy.y = -local_xy.y;
// local_xy = (local_xy + 1.0) * 0.5;
// gl_FragColor = texture2D(s_texture, local_xy);
inline Result lb_show_bokeh0(const Sampler &s_texture,
                               UVExpr uv_out,
                               UVExpr fAspectRatio,
                               Expr fRotation) {
  uv_remap::detail::types(uv_out);
  uv_remap::detail::types(fAspectRatio);
  uv_remap::detail::f32_type(fRotation);

  detail::Stage s;
  uv_out = s.inputs(uv_out);
  UVExpr aspect = s.inputs(fAspectRatio);
  Expr rot = s.let(fRotation);

  Expr lx = s.sub(s.mul(uv_out[0], 2.0f), 1.0f);
  Expr ly = s.let(-s.sub(s.mul(uv_out[1], 2.0f), 1.0f));
  Expr c = s.let(Halide::cos(rot));
  Expr sn = s.let(Halide::sin(rot));
  Expr rx = s.sub(s.mul(lx, c), s.mul(ly, sn));
  Expr ry = s.add(s.mul(lx, sn), s.mul(ly, c));
  Expr sx = s.mul(rx, aspect[0]);
  Expr sy = s.let(-s.mul(ry, aspect[1]));
  Expr ux = s.mul(s.add(sx, 1.0f), 0.5f);
  Expr uy = s.mul(s.add(sy, 1.0f), 0.5f);
  RGBA color = detail::sample(s, s_texture, {ux, uy}, 0xfu);
  return detail::finish(s, color);
}

// LB_ShowBokeh2.frag:
// vec2 xy = v_src_coord * 2.0 - 1.0;
// vec2 uvInPixels = v_src_coord * viewportSize;
// vec3 color = texture2D(s_texture, v_src_coord).rgb;
// vec3 dst = color;
// if (CA_Lateral.r != 0.0) {
//   float dis = distance(xy, vec2(0.0));
//   float limit = dis * dis;
//   vec2 xy_normal = normalize(xy) * limit;
//   vec2 rUV = clamp((uvInPixels + xy_normal * CA_Lateral.r) / viewportSize, vec2(0.0), vec2(1.0));
//   vec2 bUV = clamp((uvInPixels + xy_normal * CA_Lateral.g) / viewportSize, vec2(0.0), vec2(1.0));
//   dst.r = texture2D(s_texture, rUV).r;
//   dst.g = color.g;
//   dst.b = texture2D(s_texture, bUV).b;
// }
// gl_FragColor = vec4(dst, 1.0);
inline Result lb_show_bokeh2(const Sampler &s_texture,
                               UVExpr uv_src,
                               UVExpr viewportSize,
                               RGBA CA_Lateral) {
  uv_remap::detail::types(uv_src);
  uv_remap::detail::types(viewportSize);
  uv_remap::detail::types(CA_Lateral);

  detail::Stage s;
  uv_src = s.inputs(uv_src);
  UVExpr vp = s.inputs(viewportSize);
  Expr ca_r = s.let(CA_Lateral[0]);
  Expr ca_g = s.let(CA_Lateral[1]);

  Expr xy_x = s.sub(s.mul(uv_src[0], 2.0f), 1.0f);
  Expr xy_y = s.sub(s.mul(uv_src[1], 2.0f), 1.0f);
  Expr uv_px_x = s.mul(uv_src[0], vp[0]);
  Expr uv_px_y = s.mul(uv_src[1], vp[1]);
  RGBA color = detail::sample(s, s_texture, uv_src, 0x7u);

  Expr ca_active = (ca_r != 0.0f);
  detail::Stage s_ca;
  Expr dot_xy = s_ca.add(s_ca.mul(xy_x, xy_x), s_ca.mul(xy_y, xy_y));
  s_ca.valid = s_ca.valid && (dot_xy > 0.0f);
  Expr dis = s_ca.let(Halide::sqrt(Halide::max(dot_xy, 0.0f)));
  Expr limit = s_ca.mul(dis, dis);
  Expr nx = s_ca.div(xy_x, dis);
  Expr ny = s_ca.div(xy_y, dis);
  Expr xyn_x = s_ca.mul(nx, limit);
  Expr xyn_y = s_ca.mul(ny, limit);
  Expr ruv_x = s_ca.let(Halide::clamp(s_ca.div(s_ca.add(uv_px_x, s_ca.mul(xyn_x, ca_r)), vp[0]), 0.0f, 1.0f));
  Expr ruv_y = s_ca.let(Halide::clamp(s_ca.div(s_ca.add(uv_px_y, s_ca.mul(xyn_y, ca_r)), vp[1]), 0.0f, 1.0f));
  Expr buv_x = s_ca.let(Halide::clamp(s_ca.div(s_ca.add(uv_px_x, s_ca.mul(xyn_x, ca_g)), vp[0]), 0.0f, 1.0f));
  Expr buv_y = s_ca.let(Halide::clamp(s_ca.div(s_ca.add(uv_px_y, s_ca.mul(xyn_y, ca_g)), vp[1]), 0.0f, 1.0f));
  RGBA r_tap = detail::sample(s_ca, s_texture, {ruv_x, ruv_y}, 0x1u);
  RGBA b_tap = detail::sample(s_ca, s_texture, {buv_x, buv_y}, 0x4u);

  s.valid = s.valid && Halide::select(ca_active, s_ca.seal(s_ca.valid), Halide::cast<bool>(true));
  RGBA out{
      s.let(Halide::select(ca_active, s_ca.seal(r_tap[0]), color[0])),
      color[1],
      s.let(Halide::select(ca_active, s_ca.seal(b_tap[2]), color[2])),
      Expr(1.0f)};
  return detail::finish(s, out);
}

// LB_BoxBlur.frag:
// vec4 max_clor = texture2D(s_texture, v_src_coord);
// float sum = 0.0;
// for (int i = -lb_kernel_size; i <= lb_kernel_size; i++) {
//   float cur_color = texture2D(s_texture, v_src_coord + float(i) * u_coord_offset).a;
//   sum += cur_color;
// }
// max_clor.a = sum / (lb_kernel_size * 2.0 + 1.0);
// gl_FragColor = max_clor;
inline Result lb_box_blur(const Sampler &s_texture,
                          UVExpr uv_src,
                          UVExpr u_coord_offset,
                          int lb_kernel_size) {
  if (lb_kernel_size < 0 || lb_kernel_size > 8)
    throw std::invalid_argument("lb_box_blur requires lb_kernel_size in [0, 8]");
  uv_remap::detail::types(uv_src);
  uv_remap::detail::types(u_coord_offset);

  detail::Stage s;
  uv_src = s.inputs(uv_src);
  UVExpr offset = s.inputs(u_coord_offset);
  RGBA max_clor = detail::sample(s, s_texture, uv_src, 0x7u);

  Expr sum = Expr(0.0f);
  for (int i = -lb_kernel_size; i <= lb_kernel_size; ++i) {
    Expr fi = Expr(static_cast<float>(i));
    Expr tx = s.add(uv_src[0], s.mul(fi, offset[0]));
    Expr ty = s.add(uv_src[1], s.mul(fi, offset[1]));
    RGBA tap = detail::sample(s, s_texture, {tx, ty}, 0x8u);
    sum = s.add(sum, tap[3]);
  }
  Expr denom = s.add(s.mul(Expr(static_cast<float>(lb_kernel_size)), 2.0f), 1.0f);
  Expr out_a = s.div(sum, denom);
  return detail::finish(s, {max_clor[0], max_clor[1], max_clor[2], out_a});
}

// LBS_Gamma.frag:
// vec4 color = texture2D(s_texture, v_src_coord);
// vec3 dst = pow(color.rgb, vec3(gamma_degree.r));
// float th = (1.0 - gamma_degree.g) * 0.45 + 0.4;
// vec3 tmp = clamp((dst - th) / (1.0 - th), vec3(0.0), vec3(1.0));
// vec3 ratio = gamma_degree.g * tmp * tmp * 5.0;
// gl_FragColor = vec4(dst + ratio, 1.0);
inline Result lbs_gamma(const Sampler &s_texture,
                        UVExpr uv_src,
                        UVExpr gamma_degree) {
  uv_remap::detail::types(uv_src);
  uv_remap::detail::types(gamma_degree);

  detail::Stage s;
  uv_src = s.inputs(uv_src);
  UVExpr gd = s.inputs(gamma_degree);
  RGBA color = detail::sample(s, s_texture, uv_src, 0x7u);

  Expr th = s.add(s.mul(s.sub(1.0f, gd[1]), 0.45f), 0.4f);
  Expr one_minus_th = s.sub(1.0f, th);
  RGBA out;
  for (int k = 0; k < 3; ++k) {
    Expr dst = detail::pow_f32(s, color[k], gd[0]);
    Expr tmp = s.let(Halide::clamp(s.div(s.sub(dst, th), one_minus_th), 0.0f, 1.0f));
    Expr ratio = s.mul(s.mul(s.mul(gd[1], tmp), tmp), 5.0f);
    out[k] = s.add(dst, ratio);
  }
  out[3] = Expr(1.0f);
  return detail::finish(s, out);
}
} // namespace pixelmaster::graph::lensblur_bokeh_consumers
