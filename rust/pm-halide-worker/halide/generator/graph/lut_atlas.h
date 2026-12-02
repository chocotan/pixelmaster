#pragma once
#include "Halide.h"
#include "eye_whiten.h"
#include <array>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pixelmaster::graph::lut_atlas {
using Halide::Expr;
using RGBA = std::array<Expr, 4>;
struct Result { RGBA color; Expr valid; };
using Sampler = std::function<RGBA(Expr, Expr)>;
enum class Layout { Normal512, Strip1024_32, Strip256_16, Lite64 };
enum class Variant { Plain, WithMask, WithTwoMask };
// Order matches the #if/#elif source order; Default is the source #else.
enum class Mask { R, G, B, A, RG, RB, RA, GB, GA, BA, RGB, RGA, RBA, GBA, RGBA, Default };

namespace detail {
// Let-bound steps keep the rounding barriers and validation from expanding exponentially.
struct Steps {
  std::vector<std::pair<std::string, Expr>> lets;
  Expr valid = Halide::cast<bool>(true);
  Expr bind(Expr value) {
    std::string name = Halide::Internal::unique_name('l');
    lets.emplace_back(name, value);
    return Halide::Internal::Variable::make(value.type(), name);
  }
  Expr checked(Expr value) {
    if (!value.defined() || value.type() != Halide::Float(32))
      throw std::invalid_argument("lut_atlas requires scalar F32 inputs and callback results");
    Expr v = bind(value);
    valid = bind(valid && !Halide::is_nan(v) && !Halide::is_inf(v));
    return v;
  }
  Expr add(Expr a, Expr b) { return checked(eye_whiten::detail::f32(eye_whiten::detail::wide(a) + eye_whiten::detail::wide(b))); }
  Expr sub(Expr a, Expr b) { return checked(eye_whiten::detail::f32(eye_whiten::detail::wide(a) - eye_whiten::detail::wide(b))); }
  Expr mul(Expr a, Expr b) { return checked(eye_whiten::detail::f32(eye_whiten::detail::wide(a) * eye_whiten::detail::wide(b))); }
  Expr clip(Expr v) { return bind(Halide::clamp(v, 0.f, 1.f)); }
  Expr mix(Expr a, Expr b, Expr t) { return add(mul(a, sub(1.f, t)), mul(b, t)); }
  Expr finish(Expr value) const {
    for (auto it = lets.rbegin(); it != lets.rend(); ++it)
      value = Halide::Internal::Let::make(it->first, it->second, value);
    return value;
  }
};
inline void validate(Layout layout, Variant variant, Mask mask, Mask extra) {
  switch (layout) {
    case Layout::Normal512: case Layout::Strip1024_32: case Layout::Strip256_16: case Layout::Lite64: break;
    default: throw std::invalid_argument("invalid lut_atlas layout");
  }
  switch (variant) {
    case Variant::Plain: case Variant::WithMask: case Variant::WithTwoMask: break;
    default: throw std::invalid_argument("invalid lut_atlas variant");
  }
  for (Mask m : {mask, extra})
    if (static_cast<int>(m) < 0 || static_cast<int>(m) > static_cast<int>(Mask::Default))
      throw std::invalid_argument("invalid lut_atlas mask selector");
}
inline Expr weight(Steps &s, const RGBA &m, Mask selector) {
  switch (selector) {
    case Mask::R: case Mask::Default: return m[0];
    case Mask::G: return m[1]; case Mask::B: return m[2]; case Mask::A: return m[3];
    case Mask::RG: return s.clip(s.add(m[0],m[1]));
    case Mask::RB: return s.clip(s.add(m[0],m[2]));
    case Mask::RA: return s.clip(s.add(m[0],m[3]));
    case Mask::GB: return s.clip(s.add(m[1],m[2]));
    case Mask::GA: return s.clip(s.add(m[1],m[3]));
    case Mask::BA: return s.clip(s.add(m[2],m[3]));
    case Mask::RGB: return s.clip(s.add(s.add(m[0],m[1]),m[2]));
    case Mask::RGA: return s.clip(s.add(s.add(m[0],m[1]),m[3]));
    case Mask::RBA: return s.clip(s.add(s.add(m[0],m[2]),m[3]));
    case Mask::GBA: return s.clip(s.add(s.add(m[1],m[2]),m[3]));
    case Mask::RGBA: return s.clip(s.add(s.add(s.add(m[0],m[1]),m[2]),m[3]));
  }
  throw std::invalid_argument("invalid lut_atlas mask selector");
}
} // namespace detail

// All supplied scalars and callback channels: finite scalar F32. RGB: [0,1].
// Every arithmetic intermediate must remain finite F32, RNE, no contraction.
// GPU targets need StrictFloat and F64 support; OpenCL additionally CLDoubles.
// Caller MUST realize valid and reject false on the host after copy_to_host, before using color.
// Sampler owns safe texture/filter/border behavior even for invalid inputs: validation follows sampling.
// It receives the original UVs; validity never changes pixel math or callback coordinates.
// Lite sources define Lut3DLite but call undefined Lut3D: this profile implements
// the defined function, pending the parent's explicit source-alias qualification.
inline Result apply(Layout layout, Variant variant, const RGBA &source, Expr alpha,
                  const RGBA &mask, const RGBA &extra_mask, Mask selector,
                  Mask extra_selector, const Sampler &sample) {
  using namespace Halide;
  detail::validate(layout, variant, selector, extra_selector);
  if (!sample) throw std::invalid_argument("lut_atlas sampler is required");
  detail::Steps s;
  RGBA src, m, e;
  for (int c = 0; c < 4; ++c) {
    src[c] = s.checked(source[c]); m[c] = s.checked(mask[c]); e[c] = s.checked(extra_mask[c]);
    if (c < 3) s.valid = s.bind(s.valid && src[c] >= 0.f && src[c] <= 1.f);
  }
  alpha = s.checked(alpha);
  const bool strip = layout == Layout::Strip1024_32 || layout == Layout::Strip256_16;
  const bool lite = layout == Layout::Lite64;
  float last = layout == Layout::Normal512 ? 63.f : layout == Layout::Strip1024_32 ? 31.f : 15.f;
  Expr blue = s.mul(src[2], last), lower = s.bind(floor(blue));
  // CUDA F32 ceil flushes subnormal blue to zero; exact F64 promotion preserves the upper tile.
  Expr upper = strip ? s.bind(min(last, s.add(lower, 1.f)))
                     : s.bind(eye_whiten::detail::f32(ceil(eye_whiten::detail::wide(blue))));
  Expr fraction = s.sub(blue, lower);
  std::array<RGBA, 2> taps;
  for (int i = 0; i < 2; ++i) {
    Expr slice = i == 0 ? lower : upper;
    Expr u, v;
    if (strip) {
      float side = last + 1.f;
      float width = layout == Layout::Strip1024_32 ? 1024.f : 256.f;
      u = s.mul(s.add(s.add(s.mul(src[0],last),s.mul(slice,side)),0.5f),1.f/width);
      v = s.mul(s.add(s.mul(src[1],last),0.5f),1.f/side);
    } else {
      Expr row, col;
      if (lite) {
        row = s.bind(max(min(i == 0 ? Expr(4.f) : floor(s.mul(slice,0.25f)),
                             i == 0 ? floor(s.mul(slice,0.25f)) : Expr(4.f)),0.f));
        col = s.bind(max(min(i == 0 ? Expr(4.f) : s.sub(slice,s.mul(row,4.f)),
                             i == 0 ? s.sub(slice,s.mul(row,4.f)) : Expr(4.f)),0.f));
      } else {
        row = s.bind(floor(s.mul(slice,0.125f)));
        col = s.sub(slice,s.mul(row,8.f));
      }
      float tile = lite ? 0.25f : 0.125f;
      float half = lite ? 0.0078125f : 0.0009765625f;
      float span = lite ? 0.234375f : 0.123046875f;
      u = s.add(s.add(s.mul(col,tile),half),s.mul(span,src[0]));
      v = s.add(s.add(s.mul(row,tile),half),s.mul(span,src[1]));
    }
    RGBA raw = sample(u,v);
    for (int c = 0; c < 4; ++c) taps[i][c] = s.checked(raw[c]);
  }
  Expr weight = 1.f;
  if (variant != Variant::Plain) weight = detail::weight(s,m,selector);
  if (variant == Variant::WithTwoMask) weight = s.mul(weight,detail::weight(s,e,extra_selector));
  RGBA result;
  for (int c = 0; c < 3; ++c) {
    Expr a = taps[0][c], b = taps[1][c];
    bool clamp_lut = layout == Layout::Normal512 && variant == Variant::Plain;
    if (clamp_lut) { a = s.clip(a); b = s.clip(b); }
    Expr ref = s.mix(a,b,fraction);
    if (clamp_lut) ref = s.clip(ref);
    Expr adjusted = s.clip(s.add(src[c],s.mul(s.sub(ref,src[c]),alpha)));
    result[c] = variant == Variant::Plain ? adjusted : s.mix(src[c],adjusted,weight);
  }
  result[3] = src[3];
  for (Expr &c : result) c = s.finish(c);
  return {result, s.finish(s.valid)};
}
} // namespace pixelmaster::graph::lut_atlas
