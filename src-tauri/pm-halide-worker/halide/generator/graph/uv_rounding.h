#pragma once
#include "eye_whiten.h"

namespace pixelmaster::graph::uv_rounding {
using eye_whiten::detail::wide;
inline Halide::Expr f32(Halide::Expr value) {
  using namespace Halide;
  using Internal::Call;
  // Extern keeps uniform device conversions inside the scheduled GPU kernel.
  return select(target_has_feature(Target::CUDA),
                Call::make(Float(32), "llvm.nvvm.d2f.rn", {strict_float(value)}, Call::Extern),
                target_has_feature(Target::OpenCL),
                Call::make(Float(32), "convert_float_rte", {strict_float(value)}, Call::Extern),
                cast<float>(strict_float(value)));
}
} // namespace pixelmaster::graph::uv_rounding
