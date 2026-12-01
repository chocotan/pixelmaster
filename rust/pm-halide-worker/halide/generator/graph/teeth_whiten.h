#pragma once

#include "skin_whiten.h"

namespace pixelmaster::graph::teeth_whiten {

// WhitenTeethV3.frag; config USE_GRAY_FUSE=false, soft-light alpha=0.
// Caller supplies normalized sRGB and aligned R=whitening/G=brightness weights.
inline const Halide::Buffer<uint8_t> &whiten_lut() {
    static const auto atlas = skin_whiten::load_lut(PM_TEETH_WHITEN_LUT_PATH);
    return atlas;
}

inline const Halide::Buffer<uint8_t> &bright_lut() {
    static const auto atlas = skin_whiten::load_lut(PM_TEETH_BRIGHT_LUT_PATH);
    return atlas;
}

inline Halide::Func apply(const Halide::Func &source, const Halide::Func &mask,
                          const Halide::Buffer<uint8_t> &whiten,
                          const Halide::Buffer<uint8_t> &bright,
                          Halide::Expr degree) {
    using namespace Halide;
    Var x, y, c;
    Func whitened{"u14_teeth_whitened"}, output{"u14_teeth_color"};
    whitened(x, y, c) = skin_whiten::apply(whiten, source(x, y, 0),
        source(x, y, 1), source(x, y, 2), c, mask(x, y, 0), degree);
    output(x, y, c) = skin_whiten::apply(bright, whitened(x, y, 0),
        whitened(x, y, 1), whitened(x, y, 2), c, mask(x, y, 1), degree);
    return output;
}

} // namespace pixelmaster::graph::teeth_whiten
