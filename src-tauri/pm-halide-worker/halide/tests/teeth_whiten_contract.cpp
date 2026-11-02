#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../generator/graph/teeth_whiten.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

using RGB = std::array<double, 3>;
using Halide::Buffer;

// Independent scalar GL_LINEAR sampler: normalized coordinates, half texel,
// edge clamping, and direct planar-buffer reads; no shared Halide LUT helper.
static double texture(const Buffer<uint8_t> &atlas, double u, double v, int c) {
  double px = u * 512.0 - 0.5, py = v * 512.0 - 0.5;
  int x = int(std::floor(px)), y = int(std::floor(py));
  double fx = px - x, fy = py - y;
  auto read = [&](int xx, int yy) {
    return double(atlas(std::clamp(xx, 0, 511), std::clamp(yy, 0, 511), c)) / 255.0;
  };
  return ((read(x, y) * (1 - fx) + read(x + 1, y) * fx) * (1 - fy) +
          (read(x, y + 1) * (1 - fx) + read(x + 1, y + 1) * fx) * fy);
}

static RGB lut3d(RGB color, const Buffer<uint8_t> &atlas, float degree) {
  double blue = color[2] * 63.0;
  RGB result{};
  for (int c = 0; c < 3; ++c) {
    auto plane = [&](double slice) {
      double qy = std::floor(slice / 8.0), qx = slice - qy * 8.0;
      return texture(atlas, qx * 0.125 + 0.0009765625 + (0.125 - 0.001953125) * color[0],
                     qy * 0.125 + 0.0009765625 + (0.125 - 0.001953125) * color[1], c);
    };
    double frac = blue - std::floor(blue);
    double mapped = plane(std::floor(blue)) * (1 - frac) + plane(std::ceil(blue)) * frac;
    result[c] = color[c] * (1 - double(degree)) + mapped * double(degree);
  }
  return result;
}

static RGB original(RGB color, float mr, float mg, float degree,
                    const Buffer<uint8_t> &whiten, const Buffer<uint8_t> &bright) {
  float w = mr * degree, b = mg * degree;
  if (w > 0.001f) color = lut3d(color, whiten, w);
  if (b > 0.001f) color = lut3d(color, bright, b);
  return color;
}

static Buffer<uint8_t> synthetic(bool bright) {
  Buffer<uint8_t> atlas(512, 512, 3);
  for (int y = 0; y < 512; ++y) for (int x = 0; x < 512; ++x) {
    int r = x % 64, g = y % 64, b = (y / 64) * 8 + x / 64;
    atlas(x, y, 0) = bright ? (g * 3 + b) % 256 : (b * 3 + r) % 256;
    atlas(x, y, 1) = bright ? (b * 2 + r * 2) % 256 : (r * 3 + g) % 256;
    atlas(x, y, 2) = bright ? (r + g * 3) % 256 : (g * 2 + b * 2) % 256;
  }
  return atlas;
}

static double check(const Buffer<uint8_t> &whiten, const Buffer<uint8_t> &bright) {
  std::vector<RGB> colors = {{0,0,0}, {1,1,1}, {.9,.82,.53}, {.8,.61,.35},
      {.12,.06,.03}, {.03,.5,.9}, {.9,.05,.3}, {.5,.5,.5},
      {0,1,0}, {0,0,1}, {1,0,0}, {.23,.81,7.0/63}, {.23,.81,8.0/63},
      {.23,.81,8.01/63}, {.23,.81,62.99/63}};
  // Deterministic samples cover tile interiors and asymmetric channel values.
  for (int i = 0; i < 49; ++i)
    colors.push_back({double((i * 37) % 251)/250, double((i * 73 + 19) % 251)/250,
                      double((i * 103 + 43) % 251)/250});
  const float below = std::nextafter(0.001f, 0.0f);
  const float above = std::nextafter(0.001f, 1.0f);
  const std::array<std::array<float, 2>, 10> masks = {{{0,0}, {1,0}, {0,1}, {1,1},
      {.25f,.75f}, {.8f,.2f}, {below,below}, {.001f,.001f}, {above,above}, {.002f,.002f}}};
  int width = int(colors.size()), height = int(masks.size());
  Buffer<float> src(width, height, 4), mask(width, height, 3);
  for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
    for (int c = 0; c < 3; ++c) src(x,y,c) = float(colors[x][c]);
    src(x,y,3) = float(x % 5) / 4;
    mask(x,y,0) = masks[y][0]; mask(x,y,1) = masks[y][1];
    mask(x,y,2) = float(x % 3) / 2; // Mask blue has no effect in the source shader.
  }
  Halide::Var x, y, c;
  Halide::Func source, masks_func;
  source(x,y,c) = src(x,y,c); masks_func(x,y,c) = mask(x,y,c);
  Halide::Param<float> degree;
  auto output = pixelmaster::graph::teeth_whiten::apply(source, masks_func, whiten, bright, degree);
  auto target = Halide::get_host_target().with_feature(Halide::Target::StrictFloat);
  output.compile_jit(target);
  double maximum = 0;
  int compared = 0, changed = 0;
  for (float value : {0.0f, 0.001f, above, 0.25f, 0.5f, 1.0f}) {
    degree.set(value);
    Buffer<float> actual(width,height,3);
    output.realize(actual, target);
    for (int yy = 0; yy < height; ++yy) for (int xx = 0; xx < width; ++xx) {
      RGB input{src(xx,yy,0), src(xx,yy,1), src(xx,yy,2)};
      RGB expected = original(input, masks[yy][0], masks[yy][1], value, whiten, bright);
      for (int cc = 0; cc < 3; ++cc) {
        double error = std::abs(actual(xx,yy,cc) - expected[cc]);
        maximum = std::max(maximum, error);
        assert(std::isfinite(actual(xx,yy,cc)) && error < 4e-6);
        if (masks[yy][0] * value <= 0.001f && masks[yy][1] * value <= 0.001f)
          assert(actual(xx,yy,cc) == src(xx,yy,cc));
        changed += std::abs(actual(xx,yy,cc) - src(xx,yy,cc)) > 1e-4;
        ++compared;
      }

    }
  }
  assert(changed > 0);
  // Fixture must distinguish whitening-then-brightness from reversed order.
  double order_difference = 0;
  for (auto color : colors) {
    RGB expected = original(color, 0.7f, 0.6f, 1, whiten, bright);
    RGB reversed = lut3d(lut3d(color, bright, 0.6f), whiten, 0.7f);
    for (int cc = 0; cc < 3; ++cc)
      order_difference = std::max(order_difference, std::abs(expected[cc] - reversed[cc]));
  }
  assert(order_difference > 1e-4);
  std::cout << compared << " RGB comparisons; alpha/background/threshold checks passed; max error "
            << maximum << "; order discriminator " << order_difference << '\n';
  return maximum;
}

int main(int argc, char **argv) {
  (void)argc; (void)argv;
  const auto &whiten = pixelmaster::graph::teeth_whiten::whiten_lut();
  const auto &bright = pixelmaster::graph::teeth_whiten::bright_lut();
  std::cout << "Existing verified TeethWhitenV3 assets: "; check(whiten, bright);
  std::cout << "Asymmetric synthetic LUT axes: "; check(synthetic(false), synthetic(true));
  bool rejected = false;
  try {
    Buffer<uint8_t> wrong(64,64,3);
    Halide::Expr ignored = pixelmaster::graph::skin_whiten::lookup(wrong, 0.5f, 0.5f, 0.5f, 0);
    (void)ignored;
  } catch (const std::runtime_error &) { rejected = true; }
  assert(rejected);
}
