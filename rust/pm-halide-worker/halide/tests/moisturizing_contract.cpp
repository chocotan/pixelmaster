#include "../generator/graph/moisturizing.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {

void require(bool condition, const char *message) {
  if (!condition) {
    std::fprintf(stderr, "moisturizing contract: %s\n", message);
    std::exit(1);
  }
}

// Independent byte oracle from the LUT's recovered ramp and cutoff. The native
// multiply/shift sequence must match this quotient for every reachable v.
int reference_weight_byte(int x, int y) {
  int ramp = y >= 128 ? 255 : 2 * y;
  int penalty = x <= 128 ? 0 : (x - 128) / 2;
  int value = ramp - penalty;
  return value > 200 ? 255 : 255 * std::max(value, 0) / 200;
}

float reference_weight(float red, float blue) {
  double px = std::clamp(double(blue) * 256 - 0.5, 0.0, 255.0);
  double py = std::clamp(double(red) * 256 - 0.5, 0.0, 255.0);
  int x = int(px), y = int(py);
  double value = 0;
  for (int dy = 0; dy <= 1; ++dy) {
    for (int dx = 0; dx <= 1; ++dx) {
      double sx = dx ? px - x : 1 - (px - x);
      double sy = dy ? py - y : 1 - (py - y);
      value += sx * sy * reference_weight_byte(std::min(x + dx, 255),
                                               std::min(y + dy, 255));
    }
  }
  return float(value / 255);
}

void lut_test() {
  using namespace Halide;
  using namespace pixelmaster::graph::moisturizing;
  Var x, y;
  Func lut;
  lut(x, y) = weight_lut_byte(x, y);
  Buffer<uint8_t> actual = lut.realize({256, 256});
  for (int yy = 0; yy < 256; ++yy) {
    for (int xx = 0; xx < 256; ++xx) {
      require(actual(xx, yy) == reference_weight_byte(xx, yy),
              "complete 256x256 CPU integer LUT");
    }
  }

  uint32_t hash = 2166136261u;
  for (uint8_t value : kMixCurve) {
    hash = (hash ^ value) * 16777619u;
  }
  require(hash == 0xc9ef6adeu, "all 256 extracted mix-curve bytes");

  Func sampled;
  sampled(x, y) = weight((cast<float>(y) + 0.25f) / 256.0f,
                         (cast<float>(x) + 0.75f) / 256.0f);
  Buffer<float> values = sampled.realize({256, 256});
  for (int yy = 0; yy < 256; ++yy) {
    for (int xx = 0; xx < 256; ++xx) {
      require(std::abs(values(xx, yy) -
                       reference_weight((yy + 0.25f) / 256.0f,
                                        (xx + 0.75f) / 256.0f)) < 2e-6f,
              "normalized B/R orientation, half texels and bilinear sampling");
    }
  }
  Func edges;
  edges(x) = weight(select(x == 0, -1.0f, 2.0f),
                     select(x < 2, -1.0f, 2.0f));
  Buffer<float> edge = edges.realize({4});
  require(edge(0) == 0 && edge(1) == 1 &&
              std::abs(edge(2) - 244.0f / 255) < 1e-7f &&
              std::abs(edge(3) - 244.0f / 255) < 1e-7f,
          "weight texture uses clamp-to-edge");
}

void weight_data_test() {
  using namespace Halide;
  using namespace pixelmaster::graph::moisturizing;
  Var x;
  Func curve = mix_curve(), output;
  Expr alpha = select(x == 0, 0.0f, x == 1, 1.0f, 0.5f);
  Expr prepared = select(x == 2, 0.0f, 1.0f);
  Expr w = select(x == 4, 0.0f, 1.0f);
  output(x) = lut_mix(curve, alpha, prepared, w);
  Buffer<float> result = output.realize({5});
  require(result(0) == 1, "alpha=0 samples mix-curve black end");
  require(std::abs(result(1) - 0.5f) < 1e-6f,
          "alpha=1 and prepared=1 sample the center of the S curve");
  require(std::abs(result(2) - (1 - 254.0f / 255)) < 1e-6f,
          "prepared alpha drives the independent WeightData green channel");
  require(std::abs(result(3) - (1 - 1.0f / 255)) < 1e-6f,
          "alpha=0.5 and prepared=1 sample curve bytes 63/64");
  require(result(4) == 0, "zero red weight clears LUT mix");
}

void preparation_test() {
  using namespace Halide;
  using namespace pixelmaster::graph::moisturizing;
  constexpr int sw = 31, sh = 23, w = 16, h = 12;
  Buffer<float> image(sw, sh, 4);
  for (int yy = 0; yy < sh; ++yy) {
    for (int xx = 0; xx < sw; ++xx) {
      for (int channel = 0; channel < 4; ++channel) {
        image(xx, yy, channel) = ((xx * 37 + yy * 23 + channel * 53) % 256) / 255.0f;
      }
    }
  }
  ImageParam input(Float(32), 3);
  input.set(image);
  Var x, y, c;
  Func source;
  source(x, y, c) = input(x, y, c);
  Prepared prepared = prepare(source, sw, sh);
  require(evaluate<int32_t>(prepared.width) == w &&
              evaluate<int32_t>(prepared.height) == h,
          "round half-resolution dimensions, then round odd dimensions upward");
  for (Func &stage : prepared.stages) {
    stage.compute_root();
  }
  Func result;
  result(x, y) = Tuple(prepared.luma_alpha(x, y), prepared.blurred_alpha(x, y));
  Realization actual = result.realize({w, h});
  auto quantize = [](float value) {
    return std::nearbyint(std::clamp(value, 0.0f, 1.0f) * 255.0f) / 255.0f;
  };
  std::array<float, w * h> luma_values;
  for (int yy = 0; yy < h; ++yy) {
    for (int xx = 0; xx < w; ++xx) {
      float px = (xx + 0.5f) * sw / w - 0.5f;
      float py = (yy + 0.5f) * sh / h - 0.5f;
      int ix = int(std::floor(px)), iy = int(std::floor(py));
      float rgb[3];
      for (int channel = 0; channel < 3; ++channel) {
        auto at = [&](int sx, int sy) {
          return image(std::clamp(sx, 0, sw - 1), std::clamp(sy, 0, sh - 1), channel);
        };
        float top = at(ix, iy) + (at(ix + 1, iy) - at(ix, iy)) * (px - ix);
        float bottom = at(ix, iy + 1) + (at(ix + 1, iy + 1) - at(ix, iy + 1)) * (px - ix);
        rgb[channel] = quantize(top + (bottom - top) * (py - iy));
      }
      luma_values[yy * w + xx] = quantize(
          0.2989f * rgb[0] + 0.587f * rgb[1] + 0.114f * rgb[2]);
    }
  }
  auto previous = luma_values;
  const int offsets[9] = {0, -4, -3, -2, -1, 1, 2, 3, 4};
  const float weights[9] = {0.18f, 0.05f, 0.09f, 0.12f, 0.15f,
                            0.15f, 0.12f, 0.09f, 0.05f};
  for (int pass = 0; pass < 4; ++pass) {
    std::array<float, w * h> next;
    for (int yy = 0; yy < h; ++yy) {
      for (int xx = 0; xx < w; ++xx) {
        float sum = 0;
        for (int tap = 0; tap < 9; ++tap) {
          float shift = offsets[tap] * (pass < 2 ? 1.5f : 1.0f);
          float sx = xx + ((pass & 1) ? 0 : shift);
          float sy = yy + ((pass & 1) ? shift : 0);
          int ix = int(std::floor(sx)), iy = int(std::floor(sy));
          auto at = [&](int ax, int ay) {
            return previous[std::clamp(ay, 0, h - 1) * w + std::clamp(ax, 0, w - 1)];
          };
          float value = (pass & 1)
              ? at(ix, iy) + (at(ix, iy + 1) - at(ix, iy)) * (sy - iy)
              : at(ix, iy) + (at(ix + 1, iy) - at(ix, iy)) * (sx - ix);
          sum += value * weights[tap];
        }
        next[yy * w + xx] = quantize(sum);
      }
    }
    previous = next;
  }
  Buffer<float> actual_luma = actual[0], actual_blur = actual[1];
  for (int yy = 0; yy < h; ++yy) {
    for (int xx = 0; xx < w; ++xx) {
      require(actual_luma(xx, yy) == luma_values[yy * w + xx],
              "LumaToAlpha uses .2989 and a separate RGBA8 attachment");
      if (actual_blur(xx, yy) != previous[yy * w + xx]) {
        std::fprintf(stderr, "Gaussian (%d,%d): Halide=%g scalar=%g\n", xx, yy,
                     actual_blur(xx, yy), previous[yy * w + xx]);
      }
      require(actual_blur(xx, yy) == previous[yy * w + xx],
              "four Gaussian passes retain order, half-texel sampling and per-pass storage");
      image(xx, yy, 3) = 1.0f - image(xx, yy, 3);
    }
  }
  input.set(image);
  Realization alpha_changed = result.realize({w, h});
  Buffer<float> luma_again = alpha_changed[0], blur_again = alpha_changed[1];
  for (int yy = 0; yy < h; ++yy) {
    for (int xx = 0; xx < w; ++xx) {
      require(luma_again(xx, yy) == actual_luma(xx, yy) &&
                  blur_again(xx, yy) == actual_blur(xx, yy),
              "preparation replaces original opacity with luma");
    }
  }
}

void process_test() {
  using namespace Halide;
  using namespace pixelmaster::graph::moisturizing;
  Var x;
  Func output;
  Expr degree = select(x == 0, 0.0f, x == 4, 2.0f, 1.0f);
  Expr w = select(x == 1, 0.0f, 1.0f);
  Expr mask = select(x == 2, 0.0f, x == 3, 0.5f, 1.0f);
  Expr mix = select(x == 5, 0.0f, 0.75f);
  output(x) = process(0.7f, 0.3f, 0.1f, 0.42f, w, mix, 0.9f, degree, mask);
  Realization result = output.realize({6});
  const float source[3] = {0.7f, 0.3f, 0.1f};
  const float base_y = 0.299f * 0.7f + 0.587f * 0.3f + 0.114f * 0.1f;
  const float u = -0.169f * 0.7f - 0.331f * 0.3f + 0.5f * 0.1f;
  const float v = 0.5f * 0.7f - 0.419f * 0.3f - 0.081f * 0.1f;
  const float inverse[3] = {-0.00093f * u + 1.401687f * v,
                             -0.34370f * u - 0.714170f * v,
                             1.77216f * u + 0.000990f * v};
  for (int c = 0; c < 3; ++c) {
    Buffer<float> values = result[c];
    for (int i = 0; i < 3; ++i) {
      require(values(i) == source[c], "zero degree, weight or mask preserves RGB exactly");
    }
    for (int i = 3; i < 6; ++i) {
      float p = i == 3 ? 0.5f : i == 4 ? 2.0f : 1.0f;
      float blend = i == 5 ? 0 : 0.75f;
      float expected_y = base_y * (1 - p) +
          (base_y * (1 - blend) + 0.9f * blend) * p;
      require(std::abs(values(i) - expected_y - inverse[c]) < 2e-6f,
              "GLSL nested mix and column-major inverse matrix");
    }
  }
  Buffer<float> red = result[0], alpha = result[3];
  require(red(4) > 1, "Process must not clamp degree, blend or RGB");
  for (int i = 0; i < 6; ++i) {
    require(alpha(i) == 0.42f, "Process preserves source alpha");
  }
}

} // namespace

int main() {
  lut_test();
  weight_data_test();
  preparation_test();
  process_test();
  std::puts("PixCake moisturizing shader/LUT contracts passed; host inputs not yet integrated");
}
