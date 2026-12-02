#include "../generator/graph/hlfreq.h"

#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>

namespace {

void require(bool condition, const char *message) {
  if (!condition) {
    std::fprintf(stderr, "HFLF brightness contract: %s\n", message);
    std::exit(1);
  }
}

void resize_test() {
  using namespace Halide;
  using namespace pixelmaster::graph::hlfreq;
  constexpr int sw = 17, sh = 13;
  Buffer<uint8_t> image(sw, sh, 3);
  for (int yy = 0; yy < sh; ++yy) {
    for (int xx = 0; xx < sw; ++xx) {
      for (int channel = 0; channel < 3; ++channel) {
        image(xx, yy, channel) = (xx * 37 + yy * 71 + channel * 43) & 255;
      }
    }
  }
  ImageParam input(UInt(8), 3);
  input.set(image);
  Var x, y, c;
  Param<int32_t> width, height;
  Func source;
  source(x, y, c) = input(x, y, c);
  Func resized = resize_u8(source, sw, sh, width, height);
  const int sizes[4][2] = {{21, 16}, {8, 7}, {12, 9}, {17, 13}};
  for (const auto &size : sizes) {
    width.set(size[0]);
    height.set(size[1]);
    Buffer<uint8_t> actual = resized.realize({size[0], size[1], 3});
    for (int yy = 0; yy < size[1]; ++yy) {
      for (int xx = 0; xx < size[0]; ++xx) {
        float px = float((xx + 0.5) * (double(sw) / size[0]) - 0.5);
        float py = float((yy + 0.5) * (double(sh) / size[1]) - 0.5);
        int ix = int(std::floor(px)), iy = int(std::floor(py));
        float fx = ix < 0 || ix >= sw - 1 ? 0.0f : px - ix;
        float fy = py - iy;
        int ax[2] = {int(std::nearbyint((1 - fx) * 2048)),
                     int(std::nearbyint(fx * 2048))};
        int by[2] = {int(std::nearbyint((1 - fy) * 2048)),
                     int(std::nearbyint(fy * 2048))};
        for (int channel = 0; channel < 3; ++channel) {
          int terms[2];
          for (int row = 0; row < 2; ++row) {
            int left = std::clamp(ix, 0, sw - 1);
            int sy = std::clamp(iy + row, 0, sh - 1);
            int horizontal = image(left, sy, channel) * ax[0] +
                image(std::min(left + 1, sw - 1), sy, channel) * ax[1];
            terms[row] = ((horizontal >> 4) * by[row]) >> 16;
          }
          require(actual(xx, yy, channel) == (terms[0] + terms[1] + 2) / 4,
                  "resize half-pixel coordinates and native staged 2048-point quantization");
        }
      }
    }
  }

  Func sums;
  Expr sample_sum = x / 2;
  Expr tap = (y % 2) * 2 + x % 2;
  sums(x, y, c) = cast<uint8_t>(clamp(sample_sum - tap * 255, 0, 255));
  Func halved = resize_u8(sums, 2042, 2, 1021, 1);
  Buffer<uint8_t> halves = halved.realize({1021, 1, 3});
  for (int sum = 0; sum <= 1020; ++sum) {
    for (int channel = 0; channel < 3; ++channel) {
      require(halves(sum, 0, channel) == (sum + 2) / 4,
              "exact 2x2 RGB shrink uses one half-up average for every sum");
    }
  }
}

void split_test() {
  using namespace Halide;
  using namespace pixelmaster::graph::hlfreq;
  constexpr int w = 17, h = 13;
  Buffer<uint8_t> image(w, h, 3);
  for (int yy = 0; yy < h; ++yy) {
    for (int xx = 0; xx < w; ++xx) {
      for (int channel = 0; channel < 3; ++channel) {
        image(xx, yy, channel) = (xx * 37 + yy * 71 + channel * 43) & 255;
      }
    }
  }
  ImageParam input(UInt(8), 3);
  input.set(image);
  Var x, y, c;
  Func source;
  source(x, y, c) = input(x, y, c);
  SplitLayers result = split_layers(source, w, h, 3);
  require(evaluate<int32_t>(result.work_width) == 18 &&
              evaluate<int32_t>(result.work_height) == 14,
          "odd small images still resize through next even dimensions");
  SplitLayers even = split_layers(source, 16, 12, 3);
  require(evaluate<int32_t>(even.work_width) == 18 &&
              evaluate<int32_t>(even.work_height) == 14,
          "even small dimensions gain two pixels, not zero");
  SplitLayers large = split_layers(source, 6000, 4000, 3);
  require(evaluate<int32_t>(large.work_width) == 3676 &&
              evaluate<int32_t>(large.work_height) == 2450,
          "large images use truncated 9MP area scaling before even-plus-two");
  for (Func &stage : result.stages) {
    stage.compute_root();
  }
  Func outputs;
  outputs(x, y, c) = Tuple(result.low(x, y, c), result.high(x, y, c));
  Realization actual = outputs.realize({w, h, 3});
  Buffer<uint8_t> low = actual[0], high = actual[1];
  bool has_difference = false;
  for (int yy = 0; yy < h; ++yy) {
    for (int xx = 0; xx < w; ++xx) {
      for (int channel = 0; channel < 3; ++channel) {
        int delta = int(image(xx, yy, channel)) - int(low(xx, yy, channel));
        int expected = int(0.5f * delta + 128.0f);
        require(high(xx, yy, channel) == std::clamp(expected, 0, 255),
                "high-frequency byte encoding truncates .5*(source-low)+128");
        has_difference |= delta != 0;
      }
    }
  }
  require(has_difference, "split actually creates separate low/high bands");
  image.fill(37);
  input.set(image);
  Realization constant = outputs.realize({w, h, 3});
  Buffer<uint8_t> constant_low = constant[0], constant_high = constant[1];
  for (int yy = 0; yy < h; ++yy) {
    for (int xx = 0; xx < w; ++xx) {
      for (int channel = 0; channel < 3; ++channel) {
        require(constant_low(xx, yy, channel) == 37 &&
                    constant_high(xx, yy, channel) == 128,
                "complete split preserves constants through two resizes and byte lowpass");
      }
    }
  }
}

void surface_blur_test() {
  using namespace Halide;
  using namespace pixelmaster::graph::hlfreq;
  constexpr int w = 7, h = 5;
  Buffer<uint8_t> image(w, h, 3);
  for (int yy = 0; yy < h; ++yy) {
    for (int xx = 0; xx < w; ++xx) {
      for (int channel = 0; channel < 3; ++channel) {
        image(xx, yy, channel) =
            (xx * 7 + yy * 11 + channel * 43 + ((xx + yy) & 1) * 4) & 255;
      }
    }
  }
  ImageParam input(UInt(8), 3);
  input.set(image);
  Var x, y, c;
  Func source;
  source(x, y, c) = input(x, y, c);
  Param<int32_t> radius, sigma;
  SurfaceBlur filtered = surface_blur(source, w, h, radius, sigma);
  filtered.histogram.compute_root();
  filtered.accumulated.compute_root();
  bool changed = false;
  for (int r : {1, 2}) {
    for (int s : {1, 10, 15}) {
      radius.set(r);
      sigma.set(s);
      Buffer<uint8_t> actual = filtered.blurred.realize({w, h, 3});
      for (int yy = 0; yy < h; ++yy) {
        for (int xx = 0; xx < w; ++xx) {
          for (int channel = 0; channel < 3; ++channel) {
            int histogram[256] = {};
            for (int dy = -r; dy <= r; ++dy) {
              for (int dx = -r; dx <= r; ++dx) {
                ++histogram[image(std::clamp(xx + dx, 0, w - 1),
                                  std::clamp(yy + dy, 0, h - 1), channel)];
              }
            }
            int center = image(xx, yy, channel);
            int k = int(std::floor(2.5 * s));
            float scale = 255.0f / (2.5f * float(s));
            float numerator = 0.0f, denominator = 0.0f;
            for (int bin = std::max(center - k, 0);
                 bin <= std::min(center + k, 255); ++bin) {
              if (!histogram[bin]) continue;
              float weight = std::max(0.0f, 1.0f +
                  float(std::abs(center - bin)) * (-1.0f / 255.0f) * scale);
              float count = float(histogram[bin]) * weight;
              numerator += float(bin) * count;
              denominator += count;
            }
            int expected = denominator != 0.0f
                ? std::clamp(int(numerator / denominator), 0, 255) : center;
            require(actual(xx, yy, channel) == expected,
                    "SurfaceBlur histogram weights, color-bin order and replicate edges");
            changed |= actual(xx, yy, channel) != center;
          }
        }
      }
    }
  }
  require(changed, "SurfaceBlur performs non-identity color-aware filtering");
  radius.set(1);
  sigma.set(15);
  image.fill(255);
  image(0, 0, 0) = 245;
  input.set(image);
  Buffer<uint8_t> white_edge = filtered.blurred.realize({w, h, 3});
  require(white_edge(1, 0, 0) == 253 && white_edge(1, 0, 1) == 255,
          "SurfaceBlur includes bin 255 when the upper color bound is clamped");
  image.fill(0);
  image(0, 0, 0) = 10;
  input.set(image);
  Buffer<uint8_t> black_edge = filtered.blurred.realize({w, h, 3});
  require(black_edge(1, 0, 0) == 1 && black_edge(1, 0, 1) == 0,
          "SurfaceBlur includes bin zero when the lower color bound is clamped");
  image(0, 0, 0) = 255;
  image(0, 0, 1) = 0;
  image(0, 0, 2) = 128;
  input.set(image);
  SurfaceBlur singleton = surface_blur(source, 1, 1, 3, 255);
  singleton.histogram.compute_root();
  singleton.accumulated.compute_root();
  Buffer<uint8_t> one = singleton.blurred.realize({1, 1, 3});
  require(one(0, 0, 0) == 255 && one(0, 0, 1) == 0 && one(0, 0, 2) == 128,
          "single-pixel SurfaceBlur repeats its only RGB value for every tap");
  image.fill(117);
  input.set(image);
  Buffer<uint8_t> constant = filtered.blurred.realize({w, h, 3});
  for (int yy = 0; yy < h; ++yy) {
    for (int xx = 0; xx < w; ++xx) {
      for (int channel = 0; channel < 3; ++channel) {
        require(constant(xx, yy, channel) == 117,
                "SurfaceBlur retains a constant RGB plane");
      }
    }
  }
}

void lowpass_test() {
  using namespace Halide;
  using namespace pixelmaster::graph::hlfreq;
  constexpr int w = 17, h = 13;
  Buffer<uint8_t> input(w, h, 3);
  for (int yy = 0; yy < h; ++yy) {
    for (int xx = 0; xx < w; ++xx) {
      for (int cc = 0; cc < 3; ++cc) {
        input(xx, yy, cc) = (xx * 37 + yy * 71 + cc * 43) & 255;
      }
    }
  }
  ImageParam pixels(UInt(8), 3);
  pixels.set(input);
  Var x, y, c;
  Func source;
  source(x, y, c) = pixels(x, y, c);
  Param<int32_t> radius;
  Lowpass result = triangular_lowpass(source, w, h, radius);
  result.horizontal.compute_root();
  for (int r : {0, 1, 2, 5}) {
    radius.set(r);
    Buffer<uint8_t> actual = result.blurred.realize({w, h, 3});
    Buffer<uint8_t> horizontal(w, h, 3);
    int divisor = (r + 1) * (r + 1);
    for (int yy = 0; yy < h; ++yy) {
      for (int xx = 0; xx < w; ++xx) {
        for (int cc = 0; cc < 3; ++cc) {
          int sum = 0;
          for (int offset = -r; offset <= r; ++offset) {
            sum += (r + 1 - std::abs(offset)) *
                   input(std::clamp(xx + offset, 0, w - 1), yy, cc);
          }
          horizontal(xx, yy, cc) = sum / divisor;
        }
      }
    }
    for (int yy = 0; yy < h; ++yy) {
      for (int xx = 0; xx < w; ++xx) {
        for (int cc = 0; cc < 3; ++cc) {
          int sum = 0;
          for (int offset = -r; offset <= r; ++offset) {
            sum += (r + 1 - std::abs(offset)) *
                   horizontal(xx, std::clamp(yy + offset, 0, h - 1), cc);
          }
          require(actual(xx, yy, cc) == sum / divisor,
                  "triangular lowpass uses replicate borders and two byte truncations");
        }
      }
    }
  }
  require(evaluate<int32_t>(lowpass_radius(13, 17, 13)) == 2 &&
              evaluate<int32_t>(lowpass_radius(13, 73, 57)) == 13,
          "native lowpass radius is capped by the smaller dimension");
}

} // namespace

int main() try {
  using namespace Halide;
  using namespace pixelmaster::graph::hlfreq;
  Var i, c, x, y;
  lowpass_test();
  resize_test();
  split_test();
  surface_blur_test();
  Func zero_strength;
  zero_strength(x, y) = apply(x, 100, 128, y, 0.0f, 0.5f, 0.3f);
  Buffer<uint8_t> zeros = zero_strength.realize({256, 256});
  for (int original = 0; original < 256; ++original) {
    for (int mask = 0; mask < 256; ++mask) {
      require(zeros(original, mask) == original,
              "zero strength bypasses every mask, including original=3 mask=49");
    }
  }
  Param<int32_t> new_mean, boosted_old_mean;
  Func lut;
  lut(i) = brightness_lut(new_mean, boosted_old_mean, i);
  // Independent fixed results transcribed from the recovered native instruction
  // model; these are static recovery vectors, not Windows execution goldens.
  const int inputs[5][2] = {{128, 100}, {100, 128}, {100, 100}, {1, 255}, {254, 2}};
  const int expected[5][5] = {{0, 44, 99, 172, 255}, {0, 85, 156, 210, 255},
                             {0, 64, 128, 192, 255}, {0, 43, 63, 83, 254},
                             {0, 129, 1, 129, 255}};
  const int indices[5] = {0, 64, 128, 192, 255};
  for (int row = 0; row < 5; ++row) {
    new_mean.set(inputs[row][0]);
    boosted_old_mean.set(inputs[row][1]);
    Buffer<int32_t> actual = lut.realize({256});
    for (int sample = 0; sample < 5; ++sample) {
      require((actual(indices[sample]) & 255) == expected[row][sample],
              "recovered native LUT vectors and wrap semantics");
    }
  }
  for (int endpoint : {0, 255}) {
    new_mean.set(endpoint);
    boosted_old_mean.set(77);
    Buffer<int32_t> actual = lut.realize({256});
    for (int j = 0; j < 256; ++j) {
      require(actual(j) == j, "duplicate endpoint falls back to complete identity");
    }
  }
  new_mean.set(1);
  boosted_old_mean.set(5);
  Buffer<int32_t> extrapolated = lut.realize({256});
  require(extrapolated(255) == 254,
          "native sample step sends index 255 through tangent extrapolation");
  boosted_old_mean.set(4);
  Buffer<int32_t> wrapped = lut.realize({256});
  require(wrapped(108) == 256, "original int32 LUT must not saturate to 255");
  boosted_old_mean.set(3);
  Buffer<int32_t> control = lut.realize({256});
  require(control(1) == 2, "control normalization is float32 before float64");

  Func source;
  source(x, y, c) = cast<uint8_t>(select(c == 0, 100, c == 1, 108, 128));
  Param<int32_t> changed;
  Tuple before(100, 2, 128), after(100, changed, 128);
  Func corrected = brightness_reduction(source, before, after);
  changed.set(2);
  Buffer<uint8_t> identity = corrected.realize({1, 1, 3});
  require(identity(0, 0, 0) == 100 && identity(0, 0, 1) == 108 &&
              identity(0, 0, 2) == 128,
          "all three matching means bypass before the +2 bias");
  changed.set(1);
  Buffer<uint8_t> result = corrected.realize({1, 1, 3});
  require(result(0, 0, 0) == 101,
          "one changed channel also applies +2 correction to unchanged channels");
  require(result(0, 0, 1) == 0, "LUT int32 256 writes LOW8 zero to the image");
  require(result(0, 0, 2) == 129, "channel statistics remain independent");
  Func composed, remapped;
  composed(i) = apply(
      select(i == 0, 0, i == 1, 50, i == 2, 0, i == 5, 123, 20),
      select(i == 0, 255, i == 2, 0, 100),
      select(i == 2, 255, i == 3 || i == 4, 140, 128),
      select(i == 0, 128, i == 6, 0, 255),
      select(i == 0, 0.3f, i == 5, 0.0f, 1.0f),
      select(i == 3, 0.0f, i == 4, 1.0f, 0.5f), 0.3f);
  Buffer<uint8_t> composed_pixels = composed.realize({7});
  const uint8_t expected_pixels[7] = {63, 100, 254, 116, 131, 123, 20};
  for (int j = 0; j < 7; ++j) {
    require(composed_pixels(j) == expected_pixels[j],
            "high-frequency gain, zero strength/mask and separate byte truncations");
  }
  remapped(i) = main_degree(select(i == 0, -1.0f, i == 1, 0.3f,
                                  i == 2, 0.65f, 2.0f));
  Buffer<float> mapped = remapped.realize({4});
  require(mapped(0) == 0 && mapped(1) == 0.5f &&
              std::abs(mapped(2) - 0.75f) < 1e-6f && mapped(3) == 1,
          "main degree uses the native 0/0.3/1 breakpoints");
  std::puts("PixCake HFLF recovered pixel contracts passed; full HFLF pipeline not yet integrated");
} catch (const Halide::CompileError &error) {
  std::fprintf(stderr, "HFLF compile error: %s\n", error.what());
  return 2;
}
