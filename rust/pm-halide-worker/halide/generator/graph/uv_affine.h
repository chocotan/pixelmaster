#pragma once
#include "Halide.h"
#include "uv_rounding.h"
#include <array>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Consumer-only transcription of the four plaintext UV/matrix fragment shaders in
// ../source: Warp, WarpAffine, WarpAffineIncremental, PerspectiveTransform.
// Every coordinate, matrix, default/clear color, framebuffer pixel and sampled
// pixel is supplied by the caller. No original pose, template, 194, neural model,
// geometric input producer or native recovery is reproduced here.
// Coordinate/matrix multiplication uses GLSL semantics: for `m * v` the result
// component r is sum over c of M[row r][col c] * v[c].
namespace pixelmaster::graph::uv_affine {

using Halide::Expr;
using UV = std::array<Expr, 2>;
using RGBA = std::array<Expr, 4>;
// Row-major M[row*3+col] and M[row*4+col]. A GLSL mat3/mat4 uniform is backed by
// the same numbers column-major (gl index = col*N+row), so a host upload is
// transposed relative to this layout. Neither the shader nor this transcription
// transposes implicitly; the caller owns that conversion.
using Mat3 = std::array<Expr, 9>;
using Mat4 = std::array<Expr, 16>;
// Supplied texture tap at the exact original normalized coordinates.
using Sampler = std::function<RGBA(Expr, Expr)>;

// valid: the caller MUST export it, copy it to the host and reject any flag other
// than one before accepting color. Every device expression stays free of host
// error calls; there is no dynamic require inside a GPU lowering path.
// keep:  the original fragment discard (PerspectiveTransform |w| < 1e-6). Where it
// is false the source writes nothing, so color must not be composited. It is true
// for the other three sources.
struct Result {
  RGBA color;
  Expr valid;
  Expr keep;
};

// WARP_TO_ROI compile variant of WarpAffine.frag.
enum class AffineFrame { Direct, RoiImage };
// UVMAP_MODE compile variant of PerspectiveTransform.frag.
enum class PerspectiveOutput { Color, UVMap };

namespace detail {
inline void f32(const Expr &value) {
  if (!value.defined() || value.type() != Halide::Float(32))
    throw std::invalid_argument(
        "uv_affine requires scalar Float32 operands and callback results");
}
template <std::size_t N> inline void f32(const std::array<Expr, N> &values) {
  for (const Expr &value : values) f32(value);
}

// Supplied-operand arithmetic only. Each F32 step narrows an F64 result, so a
// driver cannot contract two original rounding steps into one FMA; this is the
// same barrier the house kernels use. CPU callers must supply nearest-even
// MXCSR; GPU callers use StrictFloat and need Float64 (OpenCL: CLDoubles).
// Shortest diff wins, but the whole finite-qualified domain is explicit below:
// every supplied and sampled scalar finite F32, every intermediate finite F32,
// and positive pixel dimensions wherever the source divides by them.
struct Steps {
  std::vector<std::pair<std::string, Expr>> lets;
  Expr valid = Halide::cast<bool>(true);
  Expr bind(Expr value) {
    std::string name = Halide::Internal::unique_name('u');
    lets.emplace_back(name, value);
    return Halide::Internal::Variable::make(value.type(), name);
  }
  Expr checked(Expr value) {
    f32(value);
    Expr v = bind(value);
    valid = bind(valid && !Halide::is_nan(v) && !Halide::is_inf(v));
    return v;
  }
  Expr add(Expr a, Expr b) {
    return checked(uv_rounding::f32(uv_rounding::wide(a) +
                                           uv_rounding::wide(b)));
  }
  Expr sub(Expr a, Expr b) {
    return checked(uv_rounding::f32(uv_rounding::wide(a) -
                                           uv_rounding::wide(b)));
  }
  Expr mul(Expr a, Expr b) {
    return checked(uv_rounding::f32(uv_rounding::wide(a) *
                                           uv_rounding::wide(b)));
  }
  Expr div(Expr a, Expr b) {
    return checked(uv_rounding::f32(uv_rounding::wide(a) /
                                           uv_rounding::wide(b)));
  }
  Expr finish(Expr value) const {
    for (auto it = lets.rbegin(); it != lets.rend(); ++it)
      value = Halide::Internal::Let::make(it->first, it->second, value);
    return value;
  }
  Result finish(RGBA color, Expr keep) const {
    for (Expr &value : color) value = finish(value);
    return {color, finish(valid), finish(keep)};
  }
};

inline void require_sampler(const Sampler &sample) {
  if (!sample) throw std::invalid_argument("uv_affine sampler is required");
}
inline void require_frame(AffineFrame frame) {
  if (frame != AffineFrame::Direct && frame != AffineFrame::RoiImage)
    throw std::invalid_argument("invalid uv_affine AffineFrame");
}
inline void require_output(PerspectiveOutput output) {
  if (output != PerspectiveOutput::Color && output != PerspectiveOutput::UVMap)
    throw std::invalid_argument("invalid uv_affine PerspectiveOutput");
}
// GLSL mat3 * vec3(uv, 1.0), left-associated, one rounded step per product/sum.
inline std::array<Expr, 3> affine_project(Steps &s, const Mat3 &m, const UV &p) {
  std::array<Expr, 3> out;
  for (int row = 0; row < 3; ++row)
    out[row] = s.add(s.add(s.mul(m[row * 3 + 0], p[0]), s.mul(m[row * 3 + 1], p[1])),
                     m[row * 3 + 2]);
  return out;
}
// GLSL smoothstep on genType: t = clamp((x-edge0)/(edge1-edge0),0,1); t*t*(3-2*t).
// The original passes reversed edges to the second factor, where the GLSL spec
// calls the result undefined; the clamp formula is the reading the shader relies
// on and is transcribed verbatim, not approximated.
inline Expr smooth_step(Steps &s, Expr edge0, Expr edge1, Expr x) {
  Expr t = s.bind(Halide::clamp(s.div(s.sub(x, edge0), s.sub(edge1, edge0)), 0.f, 1.f));
  return s.mul(s.mul(t, t), s.sub(3.f, s.mul(2.f, t)));
}
} // namespace detail

// Warp.frag: one tap at the supplied varying coordinate and no arithmetic.
// Output bits reproduce the supplied source pixel only when the caller's sampler
// is an actual unfiltered copy; a filtered tap legitimately differs.
inline Result warp_texcoord(const UV &texcoord, const Sampler &sample) {
  using namespace Halide;
  detail::f32(texcoord);
  detail::require_sampler(sample);
  detail::Steps s;
  UV uv;
  for (int i = 0; i < 2; ++i) uv[i] = s.checked(texcoord[i]);
  RGBA sampled = sample(uv[0], uv[1]);
  RGBA out;
  for (int c = 0; c < 4; ++c) out[c] = s.checked(sampled[c]);
  return s.finish(out, cast<bool>(true));
}

// WarpAffine.frag. Direct: u_inv_trans * vec3(uv, 1.0). RoiImage (WARP_TO_ROI):
// norm = (uv * roi_size + tl_point) / image_size first, component-wise in that
// source operand order. A supplied default_color replaces the sample outside the
// closed unit square; the source has no discard, no clamp and no alpha blend.
inline Result warp_affine(AffineFrame frame, const Mat3 &inverse_trans,
                          const UV &texcoord, const UV &roi_size,
                          const UV &image_size, const UV &tl_point,
                          const RGBA &default_color, const Sampler &sample) {
  using namespace Halide;
  detail::f32(inverse_trans);
  detail::f32(texcoord);
  detail::f32(roi_size);
  detail::f32(image_size);
  detail::f32(tl_point);
  detail::f32(default_color);
  detail::require_frame(frame);
  detail::require_sampler(sample);
  detail::Steps s;
  Mat3 m;
  for (int i = 0; i < 9; ++i) m[i] = s.checked(inverse_trans[i]);
  RGBA fallback;
  for (int c = 0; c < 4; ++c) fallback[c] = s.checked(default_color[c]);
  UV p;
  if (frame == AffineFrame::RoiImage) {
    UV roi, image, tl;
    for (int i = 0; i < 2; ++i) {
      roi[i] = s.checked(roi_size[i]);
      image[i] = s.checked(image_size[i]);
      tl[i] = s.checked(tl_point[i]);
      s.valid = s.bind(s.valid && image[i] > 0.f);
      p[i] = s.div(s.add(s.mul(texcoord[i], roi[i]), tl[i]), image[i]);
    }
  } else {
    for (int i = 0; i < 2; ++i) p[i] = s.checked(texcoord[i]);
  }
  const std::array<Expr, 3> projected = detail::affine_project(s, m, p);
  // pixRes.z is the homogeneous divisor even for a 2D affine matrix: the source
  // always divides x and y by it. z == 0 is outside the declared projection domain.
  UV t;
  for (int i = 0; i < 2; ++i) t[i] = s.div(projected[i], projected[2]);
  Expr inside = s.bind(t[0] >= 0.f && t[0] <= 1.f && t[1] >= 0.f && t[1] <= 1.f);
  // The callback is built once at the divided coordinate. Outside the unit square
  // the source would not sample, so the caller's sampler must also be safe for
  // out-of-range coordinates; the selected output there is default_color.
  RGBA sampled = sample(t[0], t[1]);
  RGBA out;
  for (int c = 0; c < 4; ++c)
    out[c] = s.bind(select(inside, s.checked(sampled[c]), fallback[c]));
  return s.finish(out, cast<bool>(true));
}

// WarpAffineIncremental.frag: src_color is the supplied destination-frame pixel
// and out = max(src_color, ref_color) per channel over all four channels.
// The source's three compile variants (FRAMEBUFFER_FETCH_ADRENO -> gl_LastFragData,
// FRAMEBUFFER_FETCH_MALI -> gl_LastFragColorARM, none -> texture2D(s_texture,
// v_texcoordOut)) select only the origin of src_color's bits, so no variant enum
// is added: the caller supplies the pixel, including its unfiltered copy case.
inline Result warp_affine_incremental(const RGBA &source,
                                      const Mat3 &inverse_trans, const UV &texcoord,
                                      const RGBA &default_color, const Sampler &sample) {
  using namespace Halide;
  detail::f32(source);
  detail::f32(inverse_trans);
  detail::f32(texcoord);
  detail::f32(default_color);
  detail::require_sampler(sample);
  detail::Steps s;
  RGBA src;
  for (int c = 0; c < 4; ++c) src[c] = s.checked(source[c]);
  Mat3 m;
  for (int i = 0; i < 9; ++i) m[i] = s.checked(inverse_trans[i]);
  RGBA fallback;
  for (int c = 0; c < 4; ++c) fallback[c] = s.checked(default_color[c]);
  UV p;
  for (int i = 0; i < 2; ++i) p[i] = s.checked(texcoord[i]);
  const std::array<Expr, 3> projected = detail::affine_project(s, m, p);
  UV t;
  for (int i = 0; i < 2; ++i) t[i] = s.div(projected[i], projected[2]);
  Expr inside = s.bind(t[0] >= 0.f && t[0] <= 1.f && t[1] >= 0.f && t[1] <= 1.f);
  RGBA sampled = sample(t[0], t[1]);
  RGBA out;
  for (int c = 0; c < 4; ++c) {
    Expr ref = s.bind(select(inside, s.checked(sampled[c]), fallback[c]));
    // GLSL max(a, b) per channel, alpha included.
    out[c] = s.bind(Halide::max(src[c], ref));
  }
  return s.finish(out, cast<bool>(true));
}

// PerspectiveTransform.frag, both UVMAP_MODE compile variants.
// frameCoordinate = (fragTexCoord.x*texSize.x, fragTexCoord.y*texSize.y, 0.0, 1.0)
// and the constant 0.0 z term is exactly vanishing for finite matrix entries, so
// the fourth column alone completes each row. The |w| < 1e-6 discard precedes the
// divide and is exported as keep. Color: unclamped normalized coords are sampled
// (the sampler owns border behavior) and the result is mixed over the supplied
// clear color with the 1.25-pixel feather. UVMap: coords are clamped only for the
// tap, alpha is the 0/1 unit-square indicator, and xy becomes
// sample.xy*alpha + (coords - fragTexCoord). The source's clearColor term is
// multiplied by 0.0 there, exactly zero for finite inputs, so it is validated but
// never added; zw therefore pass the sample through unchanged.
inline Result perspective_transform(PerspectiveOutput output,
                                    const Mat4 &inverse_homography,
                                    const UV &frag_texcoord, const UV &texture_size,
                                    const RGBA &clear_color, const Sampler &sample) {
  using namespace Halide;
  detail::f32(inverse_homography);
  detail::f32(frag_texcoord);
  detail::f32(texture_size);
  detail::f32(clear_color);
  detail::require_output(output);
  detail::require_sampler(sample);
  detail::Steps s;
  Mat4 m;
  for (int i = 0; i < 16; ++i) m[i] = s.checked(inverse_homography[i]);
  RGBA clear;
  for (int c = 0; c < 4; ++c) clear[c] = s.checked(clear_color[c]);
  UV uv, size;
  for (int i = 0; i < 2; ++i) {
    uv[i] = s.checked(frag_texcoord[i]);
    size[i] = s.checked(texture_size[i]);
    s.valid = s.bind(s.valid && size[i] > 0.f);
  }
  UV frame;
  for (int i = 0; i < 2; ++i) frame[i] = s.mul(uv[i], size[i]);
  std::array<Expr, 4> warped;
  for (int row = 0; row < 4; ++row)
    warped[row] = s.add(s.add(s.mul(m[row * 4 + 0], frame[0]),
                              s.mul(m[row * 4 + 1], frame[1])),
                        m[row * 4 + 3]);
  Expr keep = s.bind(!(abs(warped[3]) < 1e-6f));
  UV coords, norm;
  for (int i = 0; i < 2; ++i) {
    coords[i] = s.div(warped[i], warped[3]);
    norm[i] = s.div(coords[i], size[i]);
  }
  if (output == PerspectiveOutput::UVMap) {
    // step(0, c)*step(c, 1) per axis, then the product of the two axes.
    UV in;
    for (int i = 0; i < 2; ++i)
      in[i] = s.bind(s.mul(s.bind(select(norm[i] >= 0.f, 1.f, 0.f)),
                           s.bind(select(1.f >= norm[i], 1.f, 0.f))));
    Expr alpha = s.bind(s.mul(in[0], in[1]));
    UV clamped;
    for (int i = 0; i < 2; ++i) clamped[i] = s.bind(clamp(norm[i], 0.f, 1.f));
    RGBA sampled = sample(clamped[0], clamped[1]);
    RGBA out;
    for (int c = 0; c < 4; ++c) {
      const Expr target = (c == 0 || c == 3) ? Expr(1.f) : Expr(0.f);
      const Expr co = s.mul(s.add(s.mul(clear[c], s.sub(1.f, alpha)), s.mul(target, alpha)), 0.f);
      out[c] = s.add(s.checked(sampled[c]), co);
    }
    for (int c = 0; c < 2; ++c)
      out[c] = s.add(s.mul(out[c], alpha), s.sub(norm[c], uv[c]));
    return s.finish(out, keep);
  }
  RGBA sampled = sample(norm[0], norm[1]);
  RGBA tex;
  for (int c = 0; c < 4; ++c) tex[c] = s.checked(sampled[c]);
  Expr feather[2];
  for (int i = 0; i < 2; ++i) feather[i] = s.div(1.25f, size[i]);
  UV axis;
  for (int i = 0; i < 2; ++i)
    axis[i] = s.mul(detail::smooth_step(s, s.mul(feather[i], -1.f), 0.f, norm[i]),
                    detail::smooth_step(s, s.add(1.f, feather[i]), 1.f, norm[i]));
  Expr alpha = s.bind(s.mul(axis[0], axis[1]));
  Expr complement = s.bind(s.sub(1.f, alpha));
  RGBA out;
  for (int c = 0; c < 4; ++c)
    out[c] = s.checked(s.add(s.mul(clear[c], complement), s.mul(tex[c], alpha)));
  return s.finish(out, keep);
}
} // namespace pixelmaster::graph::uv_affine
