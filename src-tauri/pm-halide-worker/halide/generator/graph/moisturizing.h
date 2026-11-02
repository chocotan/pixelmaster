#pragma once

#include "Halide.h"

#include <array>
#include <cstdint>
#include <vector>

namespace pixelmaster::graph::moisturizing {

// pix-worker.exe 0x14bea5370; SHA-256
// 2338fa516eb30f118124d25e4ddd5a379291bc7726cfa61b89cef48915eb2f59.
inline constexpr std::array<uint8_t, 256> kMixCurve = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3,
    3, 3, 4, 4, 5, 5, 5, 6, 7, 7, 8, 9, 9, 10, 11, 13,
    13, 15, 15, 17, 18, 20, 22, 23, 25, 26, 29, 32, 33, 36, 40, 43,
    44, 48, 53, 57, 61, 64, 68, 74, 78, 85, 90, 97, 104, 111, 119, 127,
    128, 136, 143, 151, 156, 163, 170, 175, 178, 184, 188, 193, 198, 202, 204, 208,
    212, 215, 216, 220, 223, 225, 227, 229, 230, 233, 234, 236, 237, 238, 240, 241,
    242, 243, 244, 245, 246, 247, 248, 248, 249, 249, 250, 250, 251, 251, 251, 251,
    252, 252, 252, 253, 253, 253, 253, 254, 254, 254, 254, 254, 254, 254, 254, 254,
    254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
};

// Integer LUT builder at 0x1457efab4; constructor centers are both 128.
inline Halide::Expr weight_lut_byte(Halide::Expr x, Halide::Expr y) {
  using namespace Halide;
  Expr a = select(y >= 128, 255, 2 * clamp(y, 0, 127));
  Expr b = clamp(x - 128, 0, 255) / 2;
  Expr v = a - b;
  Expr q = (255 * max(v, 0) & 0xffff) >> 3;
  return cast<uint8_t>(select(v > 200, 255, (q * 5243) >> 17));
}

// bY uses normalized (B,R), GL_LINEAR and GL_CLAMP_TO_EDGE, not byte indices.
inline Halide::Expr weight(Halide::Expr red, Halide::Expr blue) {
  using namespace Halide;
  Expr px = clamp(blue * 256.0f - 0.5f, 0.0f, 255.0f);
  Expr py = clamp(red * 256.0f - 0.5f, 0.0f, 255.0f);
  Expr x = cast<int32_t>(floor(px)), y = cast<int32_t>(floor(py));
  Expr x1 = min(x + 1, 255), y1 = min(y + 1, 255);
  auto sample = [&](Expr xx, Expr yy) {
    return cast<float>(weight_lut_byte(xx, yy)) / 255.0f;
  };
  return lerp(lerp(sample(x, y), sample(x1, y), px - x),
              lerp(sample(x, y1), sample(x1, y1), px - x), py - y);
}

inline Halide::Func mix_curve() {
  Halide::Buffer<uint8_t> bytes(256);
  for (int i = 0; i < 256; ++i) {
    bytes(i) = kMixCurve[i];
  }
  Halide::Var i;
  Halide::Func curve;
  curve(i) = bytes(Halide::clamp(i, 0, 255));
  return curve;
}

// WeightData shader 0x14940c643. Alpha inputs are prepared data, not opacity.
inline Halide::Expr lut_mix(const Halide::Func &curve, Halide::Expr a,
                            Halide::Expr prepared_alpha, Halide::Expr w) {
  using namespace Halide;
  Expr c = min(1.0f, max(0.0f, a + 2.0f * (1.0f - prepared_alpha) - 1.0f));
  Expr u = (c + a) * 0.5f;
  Expr px = clamp(u * 256.0f - 0.5f, 0.0f, 255.0f);
  Expr x = cast<int32_t>(floor(px));
  Expr sample = lerp(cast<float>(curve(x)) / 255.0f,
                     cast<float>(curve(min(x + 1, 255))) / 255.0f, px - x);
  return select(w > 0.0f, 1.0f - sample, 0.0f);
}

struct Prepared {
  Halide::Expr width, height;
  Halide::Func color, luma_alpha, blurred_alpha;
  std::vector<Halide::Func> stages;
};

inline Halide::Expr rgba8_attachment(Halide::Expr value) {
  // shortcut: native UNORM ties/dithering are unmeasured; compare actual GL
  // framebuffers before claiming byte-exact agreement at quantization ties.
  return Halide::strict_float(
      Halide::round(Halide::clamp(value, 0.0f, 1.0f) * 255.0f) / 255.0f);
}

inline Prepared prepare(const Halide::Func &source, Halide::Expr source_width,
                         Halide::Expr source_height) {
  using namespace Halide;
  Var x, y, c;
  Expr w0 = cast<int32_t>(cast<float>(source_width) * 0.5f + 0.5f);
  Expr h0 = cast<int32_t>(cast<float>(source_height) * 0.5f + 0.5f);
  Prepared result;
  result.width = w0 + (w0 & 1);
  result.height = h0 + (h0 & 1);
  Expr px = (cast<float>(x) + 0.5f) * cast<float>(source_width) /
                cast<float>(result.width) - 0.5f;
  Expr py = (cast<float>(y) + 0.5f) * cast<float>(source_height) /
                cast<float>(result.height) - 0.5f;
  Expr ix = cast<int32_t>(floor(px)), iy = cast<int32_t>(floor(py));
  auto at = [&](Expr xx, Expr yy) {
    return source(clamp(xx, 0, source_width - 1),
                  clamp(yy, 0, source_height - 1), c);
  };
  result.color(x, y, c) = rgba8_attachment(
      lerp(lerp(at(ix, iy), at(ix + 1, iy), px - ix),
           lerp(at(ix, iy + 1), at(ix + 1, iy + 1), px - ix), py - iy));
  result.luma_alpha(x, y) = rgba8_attachment(
      0.2989f * result.color(x, y, 0) +
      0.587f * result.color(x, y, 1) + 0.114f * result.color(x, y, 2));
  result.stages = {result.color, result.luma_alpha};
  Func previous = result.luma_alpha;
  constexpr int offsets[8] = {-4, -3, -2, -1, 1, 2, 3, 4};
  constexpr float weights[8] = {0.05f, 0.09f, 0.12f, 0.15f,
                               0.15f, 0.12f, 0.09f, 0.05f};
  for (int pass = 0; pass < 4; ++pass) {
    bool horizontal = (pass & 1) == 0;
    float interval = pass < 2 ? 1.5f : 1.0f;
    auto sample = [&](float offset) {
      Expr qx = cast<float>(x) + (horizontal ? offset : 0.0f);
      Expr qy = cast<float>(y) + (horizontal ? 0.0f : offset);
      Expr sx = cast<int32_t>(floor(qx)), sy = cast<int32_t>(floor(qy));
      auto value = [&](Expr xx, Expr yy) {
        return previous(clamp(xx, 0, result.width - 1),
                        clamp(yy, 0, result.height - 1));
      };
      return horizontal ? lerp(value(sx, sy), value(sx + 1, sy), qx - sx)
                        : lerp(value(sx, sy), value(sx, sy + 1), qy - sy);
    };
    Expr blurred = sample(0.0f) * 0.18f;
    for (int i = 0; i < 8; ++i) {
      blurred += sample(offsets[i] * interval) * weights[i];
    }
    Func next;
    next(x, y) = rgba8_attachment(blurred);
    result.stages.push_back(next);
    previous = next;
  }
  result.blurred_alpha = previous;
  return result;
}

inline Halide::Expr luma(Halide::Expr red, Halide::Expr green,
                         Halide::Expr blue) {
  return 0.299f * red + 0.587f * green + 0.114f * blue;
}

// Process shaders 0x1493e69a3/0x1493e629c. bW must be sampled by the caller;
// its asset and sampler are independent of the static WeightData mix curve.
inline Halide::Tuple process(Halide::Expr red, Halide::Expr green,
                             Halide::Expr blue, Halide::Expr alpha,
                             Halide::Expr w, Halide::Expr mix,
                             Halide::Expr beauty_luma, Halide::Expr degree,
                             Halide::Expr mask) {
  using namespace Halide;
  Expr p = w * degree * mask;
  Expr y = luma(red, green, blue);
  Expr u = -0.169f * red - 0.331f * green + 0.5f * blue;
  Expr v = 0.5f * red - 0.419f * green - 0.081f * blue;
  Expr y2 = lerp(y, lerp(y, beauty_luma, mix), p);
  return Tuple(select(p > 0.0f, y2 - 0.00093f * u + 1.401687f * v, red),
               select(p > 0.0f, y2 - 0.34370f * u - 0.714170f * v, green),
               select(p > 0.0f, y2 + 1.77216f * u + 0.000990f * v, blue),
               alpha);
}

} // namespace pixelmaster::graph::moisturizing
