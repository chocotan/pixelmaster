#include "../generator/graph/skin_whiten.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
namespace lut = pixelmaster::graph::skin_whiten;
using Color = std::array<float, 3>;
using Raw = std::vector<uint8_t>;

void require(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}

Raw read_raw(const char *path) {
  std::ifstream file(path, std::ios::binary);
  Raw raw((std::istreambuf_iterator<char>(file)), {});
  require(raw.size() == 512 * 512 * 3, "independent raw RGB read: wrong size");
  return raw;
}

// Independent GL_LINEAR/CLAMP_TO_EDGE sampler: keep the shader's normalized
// coordinates and interleaved file bytes, without using the Halide LUT helper.
double texture(const Raw &raw, double u, double v, int c) {
  double px = u * 512 - 0.5, py = v * 512 - 0.5;
  int ix = int(std::floor(px)), iy = int(std::floor(py));
  double sum = 0;
  for (int dy = 0; dy != 2; ++dy) {
    for (int dx = 0; dx != 2; ++dx) {
      double weight = (dx ? px - ix : 1 - (px - ix)) *
                      (dy ? py - iy : 1 - (py - iy));
      int x = std::clamp(ix + dx, 0, 511), y = std::clamp(iy + dy, 0, 511);
      sum += weight * raw[(y * 512 + x) * 3 + c] / 255.0;
    }
  }
  return sum;
}

double original_lut(const Raw &raw, Color rgb, int c) {
  double blue = double(rgb[2]) * 63;
  auto plane = [&](double slice) {
    double tile_y = std::floor(slice / 8), tile_x = slice - tile_y * 8;
    double u = tile_x * 0.125 + 0.0009765625 +
               (0.125 - 0.001953125) * rgb[0];
    double v = tile_y * 0.125 + 0.0009765625 +
               (0.125 - 0.001953125) * rgb[1];
    return texture(raw, u, v, c);
  };
  double f = blue - std::floor(blue);
  return plane(std::floor(blue)) * (1 - f) + plane(std::ceil(blue)) * f;
}

Color original_apply(const Raw &raw, Color rgb, float mask, float degree) {
  float alpha = mask * degree;
  if (alpha <= 0.001f) return rgb;
  Color out;
  for (int c = 0; c != 3; ++c) {
    out[c] = float(rgb[c] * (1 - double(alpha)) + original_lut(raw, rgb, c) * alpha);
  }
  return out;
}

void check_loader(const Halide::Buffer<uint8_t> &atlas, const Raw &raw) {
  for (int y = 0; y != 512; ++y)
    for (int x = 0; x != 512; ++x)
      for (int c = 0; c != 3; ++c)
        require(atlas(x, y, c) == raw[(y * 512 + x) * 3 + c],
                "loader changed/flipped raw bytes");
}

void cube_contract(const Halide::Buffer<uint8_t> &atlas, const Raw &raw) {
  using namespace Halide;
  Var r, g, b, c;
  Func output;
  output(r, g, b, c) = lut::lookup(atlas, cast<float>(r) / 63.0f,
      cast<float>(g) / 63.0f, cast<float>(b) / 63.0f, c);
  require(output.infer_arguments().empty(), "constant atlas unexpectedly adds ABI input");
  Buffer<float> actual = output.realize({64, 64, 64, 3}, get_host_target());
  double node_error = 0, gl_error = 0;
  for (int b0 = 0; b0 != 64; ++b0) {
    for (int g0 = 0; g0 != 64; ++g0) {
      for (int r0 = 0; r0 != 64; ++r0) {
        Color rgb = {r0 / 63.0f, g0 / 63.0f, b0 / 63.0f};
        int x = (b0 % 8) * 64 + r0, y = (b0 / 8) * 64 + g0;
        for (int cc = 0; cc != 3; ++cc) {
          double value = actual(r0, g0, b0, cc);
          node_error = std::max(node_error, std::abs(value - raw[(y * 512 + x) * 3 + cc] / 255.0));
          gl_error = std::max(gl_error, std::abs(value - original_lut(raw, rgb, cc)));
        }
      }
    }
  }
  require(node_error < 4e-6 && gl_error < 4e-6, "full original ruddy cube mismatch");
  std::printf("PASS ruddy 64^3 nodes x 3 channels: raw-node max_error=%.9g GL max_error=%.9g\n",
              node_error, gl_error);
  for (int endpoint : {0, 1}) {
    int x = endpoint ? 511 : 0, y = endpoint ? 511 : 0;
    std::printf("PASS %s endpoint derived from raw node (%d,%d): [%u,%u,%u]/255\n",
                endpoint ? "white" : "black", x, y,
                unsigned(raw[(y * 512 + x) * 3]),
                unsigned(raw[(y * 512 + x) * 3 + 1]),
                unsigned(raw[(y * 512 + x) * 3 + 2]));
  }
}

struct Sample { Color rgb; float alpha, mask; };

void chain_contract(const Halide::Buffer<uint8_t> &whiten_atlas,
                    const Halide::Buffer<uint8_t> &ruddy_atlas,
                    const Raw &white_raw, const Raw &ruddy_raw) {
  using namespace Halide;
  std::vector<Sample> samples;
  const std::array<Color, 7> skin_colors = {{{0.94f,0.79f,0.68f}, {0.78f,0.54f,0.40f},
      {0.57f,0.35f,0.24f}, {0.30f,0.17f,0.11f}, {0.67f,0.31f,0.19f},
      {0,0,0}, {1,1,1}}};
  for (auto rgb : skin_colors) {
    for (float mask : {0.0f, 0.001f, std::nextafter(0.001f, 0.0f),
                       std::nextafter(0.001f, 1.0f), 0.2f, 0.5f, 1.0f})
      samples.push_back({rgb, 0.37f, mask});
  }
  for (int blue = 0; blue != 64; ++blue) {
    for (float offset : {-0.0001f, 0.0f, 0.0001f, 0.5f})
      samples.push_back({{0.237f, 0.681f, std::clamp((blue + offset) / 63.0f, 0.0f, 1.0f)}, 1, 1});
  }
  std::mt19937 rng(0x161u);
  auto unit = [&]() { return float(rng() >> 8) / 16777215.0f; };
  for (int i = 0; i != 16384; ++i)
    samples.push_back({{unit(), unit(), unit()}, unit(), i % 11 ? unit() : 0.0f});
  // The same RGB with a different source alpha must have identical RGB output.
  samples.push_back({skin_colors[1], 0, 1});
  samples.push_back({skin_colors[1], 1, 1});

  int count = int(samples.size());
  Buffer<float> input(count, 1, 4), coverage(count, 1);
  for (int i = 0; i != count; ++i) {
    for (int c = 0; c != 3; ++c) input(i, 0, c) = samples[i].rgb[c];
    input(i, 0, 3) = samples[i].alpha;
    coverage(i, 0) = samples[i].mask;
  }
  Var x, y, c;
  Func source, mask;
  source(x, y, c) = input(x, y, c);
  mask(x, y) = coverage(x, y);
  Param<float> white_degree, ruddy_degree;
  Func whitened_srgb, output;
  whitened_srgb(x, y, c) = lut::apply(whiten_atlas, source(x, y, 0),
      source(x, y, 1), source(x, y, 2), c, mask(x, y), white_degree);
  Expr ruddy = lut::apply(ruddy_atlas, whitened_srgb(x, y, 0),
      whitened_srgb(x, y, 1), whitened_srgb(x, y, 2), min(c, 2), mask(x, y), ruddy_degree);
  output(x, y, c) = select(c == 3, source(x, y, 3), ruddy);
  require(output.infer_arguments().size() == 2,
          "embedded two-atlas graph must expose only two degree params");
  output.compile_jit(get_host_target());
  std::vector<std::array<float, 2>> degrees = {{0,0}, {0,1}, {1,0}, {1,1},
      {0.35f,0.8f}, {0,0.001f}, {0,std::nextafter(0.001f,0.0f)},
      {0,std::nextafter(0.001f,1.0f)}, {0.001f,0},
      {std::nextafter(0.001f,1.0f),0}, {0.5f,0.5f}};
  for (int i = 0; i != 12; ++i) degrees.push_back({unit(), unit()});
  Buffer<float> actual(count, 1, 4);
  double max_error = 0, reversed_delta = 0;
  Sample counterexample{};
  std::array<float, 2> counter_degrees{};
  Color forward_example{}, reverse_example{};
  bool changed_above_threshold = false, zero_alpha_changes_rgb = false;
  size_t exact_noops = 0;
  for (auto degree : degrees) {
    white_degree.set(degree[0]);
    ruddy_degree.set(degree[1]);
    output.realize(actual, get_host_target());
    for (int i = 0; i != count; ++i) {
      auto s = samples[i];
      auto whitened = original_apply(white_raw, s.rgb, s.mask, degree[0]);
      auto expected = original_apply(ruddy_raw, whitened, s.mask, degree[1]);
      auto reversed = original_apply(white_raw,
          original_apply(ruddy_raw, s.rgb, s.mask, degree[1]), s.mask, degree[0]);
      bool noop = s.mask * degree[0] <= 0.001f && s.mask * degree[1] <= 0.001f;
      double order_delta = 0;
      for (int cc = 0; cc != 3; ++cc) {
        double value = actual(i, 0, cc);
        require(std::isfinite(value), "nonfinite chain result");
        double error = std::abs(value - expected[cc]);
        max_error = std::max(max_error, error);
        require(error < 8e-6, "original whitening then ruddy GL oracle mismatch");
        if (noop) require(value == s.rgb[cc], "disabled degree or zero skin mask must be exact no-op");
        if (degree[0] == 0 && degree[1] == std::nextafter(0.001f, 1.0f) && s.mask == 1 && value != s.rgb[cc])
          changed_above_threshold = true;
        if (i == count - 2 && degree[0] == 0 && degree[1] == 1 && value != s.rgb[cc])
          zero_alpha_changes_rgb = true;
        order_delta = std::max(order_delta, double(std::abs(expected[cc] - reversed[cc])));
      }
      if (noop) ++exact_noops;
      require(actual(i, 0, 3) == s.alpha, "source alpha must be bit-exact");
      if (order_delta > reversed_delta) {
        reversed_delta = order_delta;
        counterexample = s;
        counter_degrees = degree;
        forward_example = expected;
        reverse_example = reversed;
      }
    }
    for (int cc = 0; cc != 3; ++cc)
      require(actual(count - 2, 0, cc) == actual(count - 1, 0, cc),
              "source alpha must not gate or multiply RGB");
  }
  require(changed_above_threshold, "next float above strict .001 gate must execute");
  require(zero_alpha_changes_rgb, "RGBA alpha was incorrectly used as a skin mask");
  require(reversed_delta > 0.01, "chain test must reject reversed whitening/ruddy order");
  std::printf("PASS %d skin/endpoint/tile/fuzz RGBA samples x %zu amount pairs: GL max_error=%.9g\n",
              count, degrees.size(), max_error);
  std::printf("PASS %zu exact no-op pixels; degree=0, mask=0, strict .001 gate, alpha preservation/independence\n", exact_noops);
  std::printf("PASS reversed-order counterexample RGB=[%.9g,%.9g,%.9g] mask=%.9g whiten=%.9g ruddy=%.9g delta=%.9g\n",
      counterexample.rgb[0], counterexample.rgb[1], counterexample.rgb[2], counterexample.mask,
      counter_degrees[0], counter_degrees[1], reversed_delta);
  std::printf("  whiten->ruddy=[%.9g,%.9g,%.9g] ruddy->whiten=[%.9g,%.9g,%.9g]\n",
      forward_example[0], forward_example[1], forward_example[2],
      reverse_example[0], reverse_example[1], reverse_example[2]);
}
} // namespace

int main() {
  try {
    auto ruddy_raw = read_raw(PM_SKIN_RUDDY_LUT_PATH);
    auto white_raw = read_raw(PM_SKIN_WHITEN_LUT_PATH);
    const auto &ruddy = lut::ruddy_lut();
    const auto &white = lut::lut();
    check_loader(ruddy, ruddy_raw);
    check_loader(white, white_raw);
    std::printf("Halide CPU JIT target: %s\n", Halide::get_host_target().to_string().c_str());
    cube_contract(ruddy, ruddy_raw);
    chain_contract(white, ruddy, white_raw, ruddy_raw);
    std::puts("PASS original readable SKIN_WHITEN -> SKIN_RUDDY contract (SKIN_GREY not enabled)");
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
}
