#pragma once

#include "eye_whiten.h"

namespace pixelmaster::graph::eye_whiten {

// Selected baseline remap 0x141f96b90 / 0x141f9af70: INTER_LINEAR, BORDER_CONSTANT=0.
// Source is a zero-origin (x,y,stored-channel) Func; c is in [0, channels).
// Inputs are the parent's already quantized CV16SC2 coordinates and CV16UC1
// phase in [0,1023] (x fraction in low 5 bits). No coordinate conversion here.
// F32 follows the existing detail::f32 nearest-even / Float64 target contract.
// shortcut: runtime alternative SIMD/FMA dispatch is uncertified; qualify before production use.
inline Halide::Expr linear_zero_border(const Halide::Func &source,
                                      Expr ix, Expr iy, Expr phase, Expr c,
                                      int width, int height, int channels) {
  using namespace Halide;
  if (!source.defined() || source.dimensions() != 3 || source.outputs() != 1 ||
      (source.types()[0] != UInt(8) && source.types()[0] != Float(32)) ||
      width <= 0 || height <= 0 || width >= 32767 || height >= 32767 ||
      (channels != 3 && channels != 4))
    throw std::invalid_argument("EyeWhiten linear remap requires U8/F32 3D source, C3/C4, dimensions in [1,32766]");
  detail::require_type(ix, Int(16));
  detail::require_type(iy, Int(16));
  detail::require_type(phase, UInt(16));
  detail::require_type(c, Int(32));
  Expr x = cast<int32_t>(ix), y = cast<int32_t>(iy);
  Expr fx = cast<int32_t>(phase) & 31, fy = cast<int32_t>(phase) >> 5;
  std::array<Expr, 4> numerator{(32-fx)*(32-fy), fx*(32-fy), (32-fx)*fy, fx*fy};
  std::array<Expr, 4> pixel;
  const auto type = source.types()[0];
  for (int k = 0; k < 4; ++k) {
    Expr xx = x + (k & 1), yy = y + (k >> 1);
    // Clamping protects speculative loads; the contribution outside the image is zero.
    pixel[k] = select(xx >= 0 && xx < width && yy >= 0 && yy < height,
                      source(clamp(xx, 0, width-1), clamp(yy, 0, height-1), c), cast(type, 0));
  }
  if (type == UInt(8)) {
    Expr sum = 0;
    for (int k = 0; k < 4; ++k) sum += cast<int32_t>(pixel[k]) * numerator[k];
    // Phase zero's original I16 clipping/correction changes at most 255/32768 byte;
    // its ideal result is integral, so the original (+16384)>>15 is identical.
    return cast<uint8_t>((sum + 512) >> 10);
  }
  std::array<Expr, 4> product;
  for (int k = 0; k < 4; ++k) {
    Expr weight = cast<float>(numerator[k]) * (1.f / 1024.f); // Exact dyadic table entry.
    product[k] = detail::f32(detail::wide(pixel[k]) * detail::wide(weight));
  }
  Expr sum = detail::f32(detail::wide(product[0]) + detail::wide(product[1]));
  sum = detail::f32(detail::wide(sum) + detail::wide(product[2]));
  return detail::f32(detail::wide(sum) + detail::wide(product[3]));
}

} // namespace pixelmaster::graph::eye_whiten
