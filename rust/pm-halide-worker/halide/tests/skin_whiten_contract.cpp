#include "../generator/graph/skin_whiten.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <vector>

namespace {

namespace whitening = pixelmaster::graph::skin_whiten;
using Color = std::array<float, 3>;

void require(bool condition, const char *message) {
  if (!condition) {
    std::fprintf(stderr, "skin-whiten contract: %s\n", message);
    std::exit(1);
  }
}

// Independent GL_LINEAR / GL_CLAMP_TO_EDGE oracle, retaining the normalized
// shader coordinates and raw interleaved bytes rather than graph indexing.
double texture(const std::vector<uint8_t> &raw, double u, double v, int c) {
  double x = u * 512 - 0.5, y = v * 512 - 0.5;
  int ix = int(std::floor(x)), iy = int(std::floor(y));
  double total = 0;
  for (int dy = 0; dy < 2; ++dy) {
    for (int dx = 0; dx < 2; ++dx) {
      double weight = (dx ? x - ix : 1 - (x - ix)) *
                      (dy ? y - iy : 1 - (y - iy));
      int sx = std::clamp(ix + dx, 0, 511);
      int sy = std::clamp(iy + dy, 0, 511);
      total += weight * raw[(sy * 512 + sx) * 3 + c] / 255.0;
    }
  }
  return total;
}

double reference(const std::vector<uint8_t> &raw, Color rgb, int c) {
  double blue = double(rgb[2]) * 63;
  auto plane = [&](double slice) {
    double ty = std::floor(slice / 8), tx = slice - ty * 8;
    double u = tx * 0.125 + 0.0009765625 +
               (0.125 - 0.001953125) * rgb[0];
    double v = ty * 0.125 + 0.0009765625 +
               (0.125 - 0.001953125) * rgb[1];
    return texture(raw, u, v, c);
  };
  double fraction = blue - std::floor(blue);
  return plane(std::floor(blue)) * (1 - fraction) +
         plane(std::ceil(blue)) * fraction;
}

void loader_test(const std::filesystem::path &asset,
                 const Halide::Buffer<uint8_t> &atlas,
                 const std::vector<uint8_t> &raw) {
  for (int y = 0; y < 512; ++y) {
    for (int x = 0; x < 512; ++x) {
      for (int c = 0; c < 3; ++c) {
        require(atlas(x, y, c) == raw[(y * 512 + x) * 3 + c],
                "loader preserves every raw row-major RGB byte without a flip");
      }
    }
  }
  auto rejects = [](const std::filesystem::path &path) {
    try {
      whitening::load_lut(path);
    } catch (const std::runtime_error &) {
      return true;
    }
    return false;
  };
  std::filesystem::path scratch = std::filesystem::temp_directory_path() /
      ("skin-whiten-contract-" + std::to_string(
          reinterpret_cast<uintptr_t>(&atlas)) + ".rgb");
  require(rejects(scratch), "unreadable LUT is rejected");
  for (int adjustment : {-1, 1}) {
    {
      std::ofstream file(scratch, std::ios::binary);
      file.write(reinterpret_cast<const char *>(raw.data()), raw.size() - 1);
      if (adjustment > 0) {
        file.put('\0');
        file.put('\0');
      }
      require(bool(file), "write invalid-length fixture");
    }
    require(rejects(scratch), adjustment < 0 ? "short LUT is rejected" :
                                             "extra LUT byte is rejected");
  }
  std::filesystem::remove(scratch);
  require(std::filesystem::file_size(asset) == raw.size(), "original asset size");
  bool rejected = false;
  try {
    Halide::Buffer<uint8_t> wrong(64, 64, 3);
    whitening::lookup(wrong, 0.0f, 0.0f, 0.0f, 0);
  } catch (const std::runtime_error &) {
    rejected = true;
  }
  require(rejected, "invalid buffer dimensions are rejected at graph construction");
}

void nodes_test(const Halide::Buffer<uint8_t> &atlas,
                const std::vector<uint8_t> &raw) {
  using namespace Halide;
  Var r, g, b, c, x, y;
  Func bytes, output;
  bytes(x, y, c) = atlas(x, y, c);
  Expr red = cast<float>(r) / 63.0f;
  Expr green = cast<float>(g) / 63.0f;
  Expr blue = cast<float>(b) / 63.0f;
  output(r, g, b, c) = Tuple(whitening::lookup(atlas, red, green, blue, c),
                              whitening::lookup(bytes, red, green, blue, c));
  require(output.infer_arguments().empty(),
          "embedded constant LUT introduces no external input ABI");
  Realization result = output.realize({64, 64, 64, 3});
  Buffer<float> buffer_values = result[0], func_values = result[1];
  double max_error = 0;
  for (int bb = 0; bb < 64; ++bb) {
    for (int gg = 0; gg < 64; ++gg) {
      for (int rr = 0; rr < 64; ++rr) {
        for (int cc = 0; cc < 3; ++cc) {
          int x = (bb % 8) * 64 + rr, y = (bb / 8) * 64 + gg;
          double expected = raw[(y * 512 + x) * 3 + cc] / 255.0;
          double actual = buffer_values(rr, gg, bb, cc);
          max_error = std::max(max_error, std::abs(actual - expected));
          require(std::abs(actual - expected) < 3e-6,
                  "all 64^3 original LUT nodes and RGB channels");
          require(func_values(rr, gg, bb, cc) == actual,
                  "Buffer and Func atlas APIs agree for every node");
        }
      }
    }
  }
  std::printf("64^3 nodes x 3 channels, both APIs: max error %.9g\n", max_error);
}

std::vector<Color> samples() {
  std::vector<Color> points;
  for (float r : {0.0f, 1.0f}) {
    for (float g : {0.0f, 1.0f}) {
      for (float b : {0.0f, 1.0f}) points.push_back({r, g, b});
    }
  }
  for (int b = 0; b < 64; ++b) {
    for (float offset : {-0.0001f, 0.0f, 0.0001f, 0.5f}) {
      points.push_back({0.237f, 0.681f,
                        std::clamp((b + offset) / 63.0f, 0.0f, 1.0f)});
    }
  }
  for (int i = 0; i < 512; ++i) {
    points.push_back({((i * 73 + 11) % 1021) / 1020.0f,
                      ((i * 137 + 31) % 1019) / 1018.0f,
                      ((i * 251 + 71) % 1013) / 1012.0f});
  }
  // Exercise the actual atlas edges under GL_CLAMP_TO_EDGE.
  points.push_back({-0.03f, -0.02f, 0.0f});
  points.push_back({1.03f, 1.02f, 1.0f});
  return points;
}

void interpolation_test(const Halide::Buffer<uint8_t> &atlas,
                        const std::vector<uint8_t> &raw) {
  using namespace Halide;
  auto points = samples();
  Buffer<float> rgb(points.size(), 3);
  for (int i = 0; i < int(points.size()); ++i) {
    for (int c = 0; c < 3; ++c) rgb(i, c) = points[i][c];
  }
  Var i, c, x, y;
  Func output, identity, identity_output;
  output(i, c) = whitening::lookup(atlas, rgb(i, 0), rgb(i, 1), rgb(i, 2), c);
  // A byte identity cube with independent axes: red across x, green down y,
  // blue across tile columns then tile rows. Rounded 8-bit nodes are intentional.
  Expr node = select(c == 0, x % 64, c == 1, y % 64, (y / 64) * 8 + x / 64);
  identity(x, y, c) = cast<uint8_t>((node * 255 + 31) / 63);
  identity_output(i, c) = whitening::lookup(identity, rgb(i, 0), rgb(i, 1), rgb(i, 2), c);
  Buffer<float> actual = output.realize({int(points.size()), 3});
  Buffer<float> axes = identity_output.realize({int(points.size()), 3});
  double max_error = 0, largest_delta_spread = 0;
  for (int j = 0; j < int(points.size()); ++j) {
    double delta[3];
    for (int cc = 0; cc < 3; ++cc) {
      double expected = reference(raw, points[j], cc);
      max_error = std::max(max_error, std::abs(actual(j, cc) - expected));
      require(std::abs(actual(j, cc) - expected) < 4e-6,
              "fractional RGB, endpoints, blue tile boundaries and GL edge clamp");
      if (j < int(points.size()) - 2) {
        double q = double(points[j][cc]) * 63;
        int lo = int(std::floor(q)), hi = int(std::ceil(q));
        double fraction = q - lo;
        double expected_axis = ((lo * 255 + 31) / 63 * (1 - fraction) +
                                (hi * 255 + 31) / 63 * fraction) / 255;
        require(std::abs(axes(j, cc) - expected_axis) < 4e-6,
                "identity cube axis orientation and byte-node interpolation");
        require(std::abs(axes(j, cc) - points[j][cc]) <= 0.5 / 255 + 4e-6,
                "identity cube preserves each RGB axis within byte quantization");
      }
      delta[cc] = actual(j, cc) - points[j][cc];
    }
    if (j < int(points.size()) - 2) {
      largest_delta_spread = std::max(largest_delta_spread,
          *std::max_element(delta, delta + 3) - *std::min_element(delta, delta + 3));
    }
  }
  require(largest_delta_spread > 0.03,
          "original LUT changes channels unequally, not a scalar brightness lift");
  std::printf("%zu GL texture samples: max error %.9g; channel delta spread %.9g\n",
              points.size(), max_error, largest_delta_spread);
}

void apply_test(const Halide::Buffer<uint8_t> &atlas,
                const std::vector<uint8_t> &raw) {
  using namespace Halide;
  const float threshold = 0.001f;
  const std::array<float, 10> mask = {1, 0, 1, 1, 1, 0.5f, 0.2f, 1, 1, -1};
  const std::array<float, 10> amount = {
      0, 1, std::nextafter(threshold, 0.0f), threshold,
      std::nextafter(threshold, 1.0f), 0.8f, 0.7f, 1, 1.5f, 1};
  Buffer<float> weights(mask.size(), 2);
  for (int j = 0; j < int(mask.size()); ++j) {
    weights(j, 0) = mask[j];
    weights(j, 1) = amount[j];
  }
  Color source = {0.67f, 0.31f, 0.19f};
  Var i, c;
  Func output;
  output(i, c) = whitening::apply(atlas, source[0], source[1], source[2], c,
                                  weights(i, 0), weights(i, 1));
  Buffer<float> actual = output.realize({int(mask.size()), 3});
  bool changed_above_threshold = false;
  for (int j = 0; j < int(mask.size()); ++j) {
    float alpha = mask[j] * amount[j];
    for (int cc = 0; cc < 3; ++cc) {
      if (alpha <= threshold) {
        require(actual(j, cc) == source[cc],
                "zero mask/amount, negative alpha, and <=.001 preserve original exactly");
      } else {
        double expected = source[cc] * (1 - double(alpha)) +
                          reference(raw, source, cc) * alpha;
        require(std::abs(actual(j, cc) - expected) < 4e-6,
                "alpha is mask*amount; original GLSL mix including alpha > 1");
        if (j == 4 && actual(j, cc) != source[cc]) changed_above_threshold = true;
      }
    }
  }
  require(changed_above_threshold, "next float above .001 executes whitening");
  std::puts("mask*amount and strict .001 branch: passed (including exact no-op)");
}

} // namespace

int main(int argc, char **argv) {
  std::filesystem::path asset;
  if (argc > 1) {
    asset = argv[1];
  } else {
#ifdef PM_SKIN_WHITEN_LUT_PATH
    asset = PM_SKIN_WHITEN_LUT_PATH;
#else
    asset = std::filesystem::path(__FILE__).parent_path().parent_path() /
            "assets/pixcake/skin-whiten.rgb";
#endif
  }
  std::ifstream file(asset, std::ios::binary);
  std::vector<uint8_t> raw((std::istreambuf_iterator<char>(file)), {});
  require(raw.size() == 512 * 512 * 3, "independent raw asset read");
  auto atlas = argc > 1 ? whitening::load_lut(asset) : whitening::lut();
  loader_test(asset, atlas, raw);
  nodes_test(atlas, raw);
  interpolation_test(atlas, raw);
  apply_test(atlas, raw);
  std::puts("Original PixCake SKIN_WHITEN CPU JIT numeric contracts passed");
}
