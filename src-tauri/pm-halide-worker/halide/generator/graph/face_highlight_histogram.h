#pragma once

#include "Halide.h"

#include <cstdint>
#include <stdexcept>

namespace pixelmaster::graph::face_highlight_histogram {

struct Histogram {
  Halide::Func counts, bins;
};

// Supplied logical GrayU8/mask domain only. Native 1457ae880 depth0/1D path,
// under normal intended VCRUNTIME140.dll memset semantics (loaded binding unseen).
inline Histogram histogram(const Halide::Func &gray, const Halide::Func &mask,
                           int32_t width, int32_t height) {
  using namespace Halide;
  for (const Func *input : {&gray, &mask}) {
    if (!input->defined() || input->dimensions() != 2 || input->outputs() != 1 ||
        input->types()[0] != UInt(8))
      throw std::invalid_argument("histogram requires two single-output 2D UInt8 Funcs");
  }
  if (width <= 0 || height <= 0 || int64_t(width) * height > 1000000)
    throw std::invalid_argument("histogram requires positive dimensions and area <= 1000000");
  Var bin;
  RDom pixel(0, width, 0, height);
  pixel.where(mask(pixel.x, pixel.y) != 0);
  Histogram result;
  result.counts(bin) = int32_t(0);
  result.counts(gray(pixel.x, pixel.y)) += int32_t(1);
  result.bins(bin) = cast<float>(result.counts(bin));
  result.counts.bound(bin, 0, 256);
  result.bins.bound(bin, 0, 256);
  return result;
}

} // namespace pixelmaster::graph::face_highlight_histogram
