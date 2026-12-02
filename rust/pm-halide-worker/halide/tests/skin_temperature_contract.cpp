#include "../generator/graph/skin_whiten.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace lut = pixelmaster::graph::skin_whiten;
using Color = std::array<float, 3>;
using Raw = std::vector<uint8_t>;
using Amounts = std::array<float, 4>;
constexpr double tolerance = 1e-5;

void require(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}

bool same_bits(float a, float b) {
  return std::memcmp(&a, &b, sizeof(float)) == 0;
}

Raw read_raw(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary);
  Raw raw((std::istreambuf_iterator<char>(file)), {});
  require(raw.size() == 512 * 512 * 3, "independent raw RGB read: wrong size");
  return raw;
}

// Test-only oracle: original normalized GL coordinates, eight weighted vertices,
// and interleaved file bytes. No production lookup/apply or planar loader here.
double original_lookup(const Raw &raw, Color rgb, int c) {
  double z = double(rgb[2]) * 63;
  double low = std::floor(z), fraction = z - low, sum = 0;
  for (int dz = 0; dz != 2; ++dz) {
    double slice = dz ? std::ceil(z) : low;
    double tile_y = std::floor(slice / 8), tile_x = slice - tile_y * 8;
    double u = tile_x * 0.125 + 0.0009765625 + (0.125 - 0.001953125) * rgb[0];
    double v = tile_y * 0.125 + 0.0009765625 + (0.125 - 0.001953125) * rgb[1];
    double px = u * 512 - 0.5, py = v * 512 - 0.5;
    int ix = int(std::floor(px)), iy = int(std::floor(py));
    for (int dy = 0; dy != 2; ++dy) {
      for (int dx = 0; dx != 2; ++dx) {
        double weight = (dz ? fraction : 1 - fraction) *
                        (dx ? px - ix : 1 - (px - ix)) *
                        (dy ? py - iy : 1 - (py - iy));
        int x = std::clamp(ix + dx, 0, 511), y = std::clamp(iy + dy, 0, 511);
        sum += weight * raw[(y * 512 + x) * 3 + c] / 255.0;
      }
    }
  }
  return sum;
}

Color original_apply(const Raw &raw, Color rgb, float mask, float amount) {
  float alpha = mask * amount;
  if (alpha <= 0.001f) return rgb;
  Color result;
  for (int c = 0; c != 3; ++c)
    result[c] = float(double(rgb[c]) * (1 - double(alpha)) +
                      original_lookup(raw, rgb, c) * alpha);
  return result;
}

struct Assets {
  // Order is part of the target adapter contract: negative first, positive second.
  std::array<Halide::Buffer<uint8_t>, 6> atlas = {lut::lut(), lut::ruddy_lut(),
      lut::cold_lut(), lut::warm_lut(), lut::tint_green_lut(), lut::tint_magenta_lut()};
  std::array<Raw, 6> raw;
  const std::array<const char *, 6> names = {"white", "ruddy", "cold", "warm", "tint-green", "tint-magenta"};

  Assets() {
    auto root = std::filesystem::path(__FILE__).parent_path().parent_path() / "assets/pixcake";
    std::array<std::filesystem::path, 6> paths = {root / "skin-whiten.rgb", root / "skin-ruddy.rgb",
        root / "skin-cold.rgb", root / "skin-warm.rgb", root / "skin-tint-green.rgb", root / "skin-tint-magenta.rgb"};
#ifdef PM_SKIN_WHITEN_LUT_PATH
    paths[0] = PM_SKIN_WHITEN_LUT_PATH;
#endif
#ifdef PM_SKIN_RUDDY_LUT_PATH
    paths[1] = PM_SKIN_RUDDY_LUT_PATH;
#endif
#ifdef PM_SKIN_COLD_LUT_PATH
    paths[2] = PM_SKIN_COLD_LUT_PATH;
#endif
#ifdef PM_SKIN_WARM_LUT_PATH
    paths[3] = PM_SKIN_WARM_LUT_PATH;
#endif
#ifdef PM_SKIN_TINT_GREEN_LUT_PATH
    paths[4] = PM_SKIN_TINT_GREEN_LUT_PATH;
#endif
#ifdef PM_SKIN_TINT_MAGENTA_LUT_PATH
    paths[5] = PM_SKIN_TINT_MAGENTA_LUT_PATH;
#endif
    for (int a = 0; a != 6; ++a) {
      raw[a] = read_raw(paths[a]);
      for (int y = 0; y != 512; ++y)
        for (int x = 0; x != 512; ++x)
          for (int c = 0; c != 3; ++c)
            require(atlas[a](x, y, c) == raw[a][(y * 512 + x) * 3 + c],
                    "loader changed/flipped interleaved raw bytes");
    }
  }
};

void packed_contract(const Assets &assets) {
  const std::array<Halide::Buffer<uint8_t>, 2> packed = {lut::temperature_lut(), lut::tint_lut()};
  for (int a = 0; a != 2; ++a) {
    const auto &atlas = packed[a];
    require(atlas.dimensions() == 3 && atlas.dim(0).min() == 0 &&
        atlas.dim(1).min() == 0 && atlas.dim(2).min() == 0 &&
        atlas.dim(0).extent() == 512 && atlas.dim(1).extent() == 512 &&
        atlas.dim(2).extent() == 6 && atlas.dim(0).stride() == 1 &&
        atlas.dim(1).stride() == 512 && atlas.dim(2).stride() == 512 * 512,
        "packed directions must be zero-based planar 512x512x6");
    for (int c = 0; c != 6; ++c)
      for (int y = 0; y != 512; ++y)
        for (int x = 0; x != 512; ++x)
          require(atlas(x, y, c) == assets.raw[2 + a * 2 + c / 3][(y * 512 + x) * 3 + c % 3],
              "packed negative/positive planes differ from original raw assets");
    bool rejected = false;
    try {
      (void)lut::lookup(atlas, 0.5f, 0.5f, 0.5f, 0);
    } catch (const std::runtime_error &) { rejected = true; }
    require(rejected, "six-channel buffer must require a three-channel Func slice");
  }
  // Invalid byte lengths are covered by the existing skin_whiten_contract loader test.
  for (auto invalid : {Halide::Buffer<uint8_t>(64, 64, 3),
                      Halide::Buffer<uint8_t>::make_interleaved(512, 512, 3)}) {
    bool rejected = false;
    try {
      (void)lut::detail::pack_direction_luts(invalid, assets.atlas[3]);
    } catch (const std::runtime_error &) { rejected = true; }
    require(rejected, "packed getter must reject invalid source extent/stride");
  }
  std::puts("PASS two packed 512x512x6 constant atlases: all negative/positive planes byte-exact; extent/stride validation retained");
}

void schedule(Halide::Func f, Halide::Var x, Halide::Var c, bool gpu) {
  if (gpu) {
    Halide::Var xi, ci;
    f.gpu_tile(x, c, xi, ci, 256, 1);
  } else {
    f.vectorize(x, 8).parallel(c);
  }
}

void cube_contract(const Assets &assets, Halide::Target target, bool gpu) {
  using namespace Halide;
  for (int a = 2; a != 6; ++a) {
    // Keep JIT device allocations scoped before CUDA runtime teardown at process exit.
    auto atlas = assets.atlas[a].copy();
    Var x, c;
    Func output;
    output(x, c) = lut::lookup(atlas, cast<float>(x % 64) / 63.0f,
        cast<float>((x / 64) % 64) / 63.0f, cast<float>(x / 4096) / 63.0f, c);
    require(output.infer_arguments().empty(), "constant LUT added a runtime ABI input");
    schedule(output, x, c, gpu);
    Buffer<float> actual = output.realize({64 * 64 * 64, 3}, target);
    actual.copy_to_host();
    double node_error = 0, gl_error = 0;
    for (int i = 0; i != 64 * 64 * 64; ++i) {
      int r = i % 64, g = (i / 64) % 64, b = i / 4096;
      Color rgb = {r / 63.0f, g / 63.0f, b / 63.0f};
      int xx = (b % 8) * 64 + r, yy = (b / 8) * 64 + g;
      for (int cc = 0; cc != 3; ++cc) {
        double value = actual(i, cc);
        require(std::isfinite(value), "nonfinite cube result");
        node_error = std::max(node_error, std::abs(value - assets.raw[a][(yy * 512 + xx) * 3 + cc] / 255.0));
        gl_error = std::max(gl_error, std::abs(value - original_lookup(assets.raw[a], rgb, cc)));
      }
    }
    require(node_error < tolerance && gl_error < tolerance, "full 64^3 LUT cube mismatch");
    std::printf("PASS %s 64^3 nodes x 3 channels: raw max_error=%.9g GL max_error=%.9g\n",
        assets.names[a], node_error, gl_error);
  }
}

struct Sample { Color rgb; float alpha, mask; };

Color original_chain(const Assets &assets, Sample s, Amounts amounts, std::array<int, 4> order) {
  std::array<int, 4> chosen = {0, 1, amounts[2] < 0 ? 2 : 3, amounts[3] < 0 ? 4 : 5};
  Color rgb = s.rgb;
  for (int stage : order)
    rgb = original_apply(assets.raw[chosen[stage]], rgb, s.mask, std::abs(amounts[stage]));
  return rgb;
}

void chain_contract(const Assets &assets, Halide::Target target, bool gpu) {
  using namespace Halide;
  std::vector<Sample> samples;
  const std::array<Color, 7> colors = {{{0.94f,0.79f,0.68f}, {0.78f,0.54f,0.40f},
      {0.57f,0.35f,0.24f}, {0.30f,0.17f,0.11f}, {0.67f,0.31f,0.19f}, {0,0,0}, {1,1,1}}};
  float below = std::nextafter(0.001f, 0.0f), above = std::nextafter(0.001f, 1.0f);
  for (auto rgb : colors)
    for (float mask : {0.0f, below, 0.001f, above, 0.002f, 0.25f, 0.5f, 1.0f})
      samples.push_back({rgb, 0.37f, mask});
  // Every blue tile/slice boundary, and red/green endpoints and fractional texels.
  for (int b = 0; b != 64; ++b)
    for (float offset : {-0.0001f, 0.0f, 0.0001f, 0.5f})
      for (float rg : {0.0f, 0.237f, 0.681f, 1.0f})
        samples.push_back({{rg, 1 - rg, std::clamp((b + offset) / 63.0f, 0.0f, 1.0f)}, 1, 1});
  std::mt19937 rng(0x7416u);
  auto unit = [&]() { return float(rng() >> 8) / 16777215.0f; };
  for (int i = 0; i != 66000; ++i)
    samples.push_back({{unit(), unit(), unit()}, unit(), i % 11 ? unit() : 0.0f});
  // Signed zero checks bitwise identity; alpha never gates the RGB stage.
  samples.push_back({{-0.0f, 0.5f, 1.0f}, -0.0f, 0});
  samples.push_back({colors[1], 0, 1});
  samples.push_back({colors[1], 1, 1});
  int count = int(samples.size());
  Buffer<float> input(count, 4), coverage(count);
  for (int i = 0; i != count; ++i) {
    for (int c = 0; c != 3; ++c) input(i, c) = samples[i].rgb[c];
    input(i, 3) = samples[i].alpha;
    coverage(i) = samples[i].mask;
  }
  auto white_atlas = assets.atlas[0].copy(), ruddy_atlas = assets.atlas[1].copy();
  auto temperature_atlas = lut::temperature_lut().copy(), tint_atlas = lut::tint_lut().copy();
  Var x, c, u, v, k;
  Param<float> white, ruddy, temperature, tint;
  Func selected_temperature, selected_tint;
  selected_temperature(u, v, k) = temperature_atlas(u, v, k + select(temperature < 0, 0, 3));
  selected_tint(u, v, k) = tint_atlas(u, v, k + select(tint < 0, 0, 3));
  Func whitened, reddened, tempered, output;
  whitened(x, c) = lut::apply(white_atlas, input(x, 0), input(x, 1), input(x, 2), c, coverage(x), white);
  reddened(x, c) = lut::apply(ruddy_atlas, whitened(x, 0), whitened(x, 1), whitened(x, 2), c, coverage(x), ruddy);
  tempered(x, c) = lut::apply(selected_temperature, reddened(x, 0), reddened(x, 1), reddened(x, 2), c, coverage(x), abs(temperature));
  Expr adjusted = lut::apply(selected_tint, tempered(x, 0), tempered(x, 1), tempered(x, 2), min(c, 2), coverage(x), abs(tint));
  output(x, c) = select(c == 3, input(x, 3), adjusted);
  for (Func f : {whitened, reddened, tempered}) {
    f.compute_root().bound(c, 0, 3);
    schedule(f, x, c, gpu);
  }
  schedule(output, x, c, gpu);
  require(output.infer_arguments().size() == 4, "four embedded atlases must expose only four amount params");
  output.compile_jit(target);
  std::vector<Amounts> amounts = {{0,0,0,0}, {0,0,-1,0}, {0,0,1,0}, {0,0,0,-1}, {0,0,0,1},
      {0,0,-1,-1}, {0,0,-1,1}, {0,0,1,-1}, {0,0,1,1},
      {1,1,-1,-1}, {1,1,-1,1}, {1,1,1,-1}, {1,1,1,1},
      {0,0,below,0}, {0,0,0.001f,0}, {0,0,above,0},
      {0,0,-below,0}, {0,0,-0.001f,0}, {0,0,-above,0},
      {0,0,0,below}, {0,0,0,0.001f}, {0,0,0,above},
      {0,0,0,-below}, {0,0,0,-0.001f}, {0,0,0,-above},
      {0,0,0,1.25f}, {0,0,0,-1.25f}, {0.35f,0.8f,-0.6f,0.7f}, {0.35f,0.8f,0.6f,-0.7f}};
  for (int i = 0; i != 4; ++i) amounts.push_back({unit(), unit(), 2 * unit() - 1, 2 * unit() - 1});
  Buffer<float> actual(count, 4);
  double max_error = 0;
  std::array<double, 3> order_delta{};
  std::array<double, 2> sign_delta{};
  std::array<bool, 4> threshold_changed{};
  bool transparent_changed = false, unclamped_alpha_changed = false;
  size_t exact_noops = 0;
  for (auto degree : amounts) {
    white.set(degree[0]); ruddy.set(degree[1]); temperature.set(degree[2]); tint.set(degree[3]);
    output.realize(actual, target);
    actual.copy_to_host();
    for (int i = 0; i != count; ++i) {
      Sample s = samples[i];
      Color expected = original_chain(assets, s, degree, {0,1,2,3});
      bool noop = true;
      for (float amount : degree) noop = noop && s.mask * std::abs(amount) <= 0.001f;
      for (int cc = 0; cc != 3; ++cc) {
        float value = actual(i, cc);
        require(std::isfinite(value), "nonfinite chain result");
        double error = std::abs(double(value) - expected[cc]);
        max_error = std::max(max_error, error);
        if (error >= tolerance) {
          std::fprintf(stderr, "chain mismatch sample=%d channel=%d amounts=[%g,%g,%g,%g] expected=%.9g actual=%.9g error=%.9g\n",
              i, cc, degree[0], degree[1], degree[2], degree[3], expected[cc], value, error);
          throw std::runtime_error("four-stage original GL oracle mismatch");
        }
        if (noop) require(same_bits(value, s.rgb[cc]), "disabled/masked/threshold RGB must be bitwise identity");
        if (degree[0] == 0 && degree[1] == 0 && s.mask == 1) {
          if (std::abs(degree[2]) == above && value != s.rgb[cc]) threshold_changed[degree[2] < 0 ? 0 : 1] = true;
          if (std::abs(degree[3]) == above && value != s.rgb[cc]) threshold_changed[degree[3] < 0 ? 2 : 3] = true;
        }
        if (i == count - 2 && degree == Amounts{0,0,-1,1} && value != s.rgb[cc]) transparent_changed = true;
      }
      if (noop) ++exact_noops;
      require(same_bits(actual(i, 3), s.alpha), "caller-owned source alpha must remain bitwise exact");
      // A small fixed subset suffices to reject all adjacent stage swaps and wrong signs.
      if (i < 56 && degree[0] > 0 && degree[1] > 0 && std::abs(degree[2]) > 0.1f && std::abs(degree[3]) > 0.1f) {
        const std::array<std::array<int, 4>, 3> swapped = {{{1,0,2,3}, {0,2,1,3}, {0,1,3,2}}};
        for (int swap = 0; swap != 3; ++swap) {
          Color wrong = original_chain(assets, s, degree, swapped[swap]);
          for (int cc = 0; cc != 3; ++cc)
            order_delta[swap] = std::max(order_delta[swap], double(std::abs(expected[cc] - wrong[cc])));
        }
        for (int axis = 0; axis != 2; ++axis) {
          Amounts wrong_degree = degree;
          wrong_degree[axis + 2] *= -1;
          Color wrong = original_chain(assets, s, wrong_degree, {0,1,2,3});
          for (int cc = 0; cc != 3; ++cc)
            sign_delta[axis] = std::max(sign_delta[axis], double(std::abs(expected[cc] - wrong[cc])));
        }
      }
      if (i < 56 && std::abs(degree[3]) > 1) {
        Amounts clamped = degree;
        clamped[3] = std::copysign(1.0f, degree[3]);
        Color wrong = original_chain(assets, s, clamped, {0,1,2,3});
        for (int cc = 0; cc != 3; ++cc)
          if (std::abs(expected[cc] - wrong[cc]) > 1e-4f) unclamped_alpha_changed = true;
      }
    }
    for (int cc = 0; cc != 3; ++cc)
      require(same_bits(actual(count - 2, cc), actual(count - 1, cc)), "source alpha incorrectly gates RGB");
  }
  for (bool changed : threshold_changed) require(changed, "next float above .001 must execute on each signed LUT");
  for (double delta : order_delta) require(delta > 1e-4, "contract failed to reject an adjacent stage swap");
  for (double delta : sign_delta) require(delta > 0.01, "contract failed to reject wrong target sign mapping");
  require(exact_noops >= 66000, "insufficient exact no-op coverage");
  require(transparent_changed, "transparent RGB must still receive temperature/tint");
  require(unclamped_alpha_changed, "contract failed to reject an extra alpha clamp");
  std::printf("PASS %d RGBA samples x %zu amount tuples: GL max_error=%.9g (<1e-5), %zu bitwise no-op pixels\n",
      count, amounts.size(), max_error, exact_noops);
  std::printf("PASS adjacent-order counterexample deltas white/ruddy=%.9g ruddy/temp=%.9g temp/tint=%.9g\n",
      order_delta[0], order_delta[1], order_delta[2]);
  std::printf("PASS wrong-sign deltas temperature=%.9g tint=%.9g; strict .001 gates, unclamped alpha, caller alpha preservation/independence\n",
      sign_delta[0], sign_delta[1]);
}
} // namespace

int main(int argc, char **argv) {
  try {
    std::string backend = argc == 2 ? argv[1] : "cpu";
    require(argc <= 2 && (backend == "cpu" || backend == "cuda" || backend == "opencl"),
        "usage: skin_temperature_contract [cpu|cuda|opencl]");
    bool gpu = backend != "cpu";
    Halide::Target target = Halide::get_host_target();
    if (backend == "cuda") target.set_feature(Halide::Target::CUDA);
    if (backend == "opencl") target.set_feature(Halide::Target::OpenCL);
    std::printf("Halide %s JIT target: %s\n", backend.c_str(), target.to_string().c_str());
    Assets assets;
    packed_contract(assets);
    cube_contract(assets, target, gpu);
    chain_contract(assets, target, gpu);
    std::puts("PASS readable SkinAdjust temperature/tint target adapter: negative cold/green, positive warm/magenta; white -> ruddy -> temperature -> tint");
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
}
