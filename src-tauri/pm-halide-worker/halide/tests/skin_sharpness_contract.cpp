#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../generator/graph/skin_sharpness.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>

namespace ss = pixelmaster::graph::skin_sharpness;
using Halide::Buffer;
using Pixel = std::array<float, 4>;
using Samples = std::array<Pixel, 9>;
constexpr int W = 32, H = 8;
constexpr float Radius = .7300000190734863f;
const float CountFactor = float(468) * .01f;
struct Settings { float alpha, threshold, factor; };
const std::array<Settings, 11> settings{{
    {0.f, float(0) / 255.f, CountFactor}, {1.f, 0.f, CountFactor},
    {.4f, .125f, CountFactor}, {1.5f, .125f, CountFactor},
    {-.5f, .125f, CountFactor}, {1.f, -.125f, CountFactor},
    {1.f, .125f, 0.f}, {1.f, .125f, -2.f},
    {1.f, .125f, 1.f}, {1e-20f, 0.f, CountFactor},
    {-0.f, 0.f, CountFactor}}};
constexpr int offsets[9][2]{{0,0}, {-1,0}, {1,0}, {0,-1}, {0,1},
                           {1,1}, {-1,-1}, {-1,1}, {1,-1}};

static bool same_bits(float a, float b) { return std::memcmp(&a, &b, sizeof a) == 0; }

static Pixel reference(const Pixel &src, const Pixel &base, const Pixel &blur,
                       float red, const Settings &u) {
  Pixel out = src;
  const float amount = u.alpha * red;
  if (amount > 0.f) {
    for (int c = 0; c < 3; ++c) {
      const float d = base[c] - blur[c];
      const float negative = std::max(-d - u.threshold, 0.f);
      const float positive = std::max(d - u.threshold, 0.f);
      const float sharpened = std::clamp(src[c] + u.factor * (positive - negative), 0.f, 1.f);
      out[c] = src[c] * (1.f - amount) + sharpened * amount;
    }
  }
  return out;
}

static Pixel reference_gauss(const Samples &s) {
  // Explicit independent scalar transcription of the original shader sequence.
  Pixel out = s[0];
  for (int c = 0; c < 3; ++c) {
    float v = .25f * s[0][c];
    v += .125f * s[1][c]; v += .125f * s[2][c];
    v += .125f * s[3][c]; v += .125f * s[4][c];
    v += .0625f * s[5][c]; v += .0625f * s[6][c];
    v += .0625f * s[7][c]; v += .0625f * s[8][c];
    out[c] = v;
  }
  return out;
}

// Explicit synthetic sampler for tests only: pixel centers at integer positions,
// RGBA32F linear/clamp. This is not evidence of the original host sampler state.
static float sample(const Buffer<float> &texture, float px, float py, int c) {
  const int ix = int(std::floor(px)), iy = int(std::floor(py));
  const float tx = px - std::floor(px), ty = py - std::floor(py);
  auto at = [&](int x, int y) {
    return texture(std::clamp(x, 0, W - 1), std::clamp(y, 0, H - 1), c);
  };
  const float a = at(ix, iy) * (1.f - tx) + at(ix + 1, iy) * tx;
  const float b = at(ix, iy + 1) * (1.f - tx) + at(ix + 1, iy + 1) * tx;
  return a * (1.f - ty) + b * ty;
}

static void texture_fixture(Buffer<float> &texture) {
  for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x)
    for (int c = 0; c < 4; ++c)
      texture(x, y, c) = float((x * (19 + c * 3) + y * (37 + c * 11) + 13 * c) % 251) / 250.f;
}

static void sampled_fixture(const Buffer<float> &texture, Buffer<float> &samples) {
  for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x)
    for (int k = 0; k < 9; ++k) for (int c = 0; c < 4; ++c)
      samples(x, y, c, k) = sample(texture, float(x) + Radius * offsets[k][0],
                                   float(y) + Radius * offsets[k][1], c);
}

static void fixtures(Buffer<float> &src, Buffer<float> &base, Buffer<float> &blur,
                     Buffer<float> &mask, Buffer<float> &samples) {
  Buffer<float> texture(W, H, 4); texture_fixture(texture); sampled_fixture(texture, samples);
  const float weights[]{0.f, -0.f, -.5f, .25f, .75f, 1.f, 1.5f, -1.5f};
  const float differences[]{0.f, .125f, -.125f, std::nextafter(.125f, 0.f),
      std::nextafter(.125f, 1.f), std::nextafter(-.125f, 0.f),
      std::nextafter(-.125f, -1.f), .5f, -.5f};
  for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
    for (int c = 0; c < 4; ++c) {
      src(x, y, c) = float((x * 31 + y * 17 + c * 43) % 257) / 256.f;
      // Zero blur makes the float neighbors of +/-threshold exactly representable.
      blur(x, y, c) = 0.f;
      base(x, y, c) = differences[(x + c * 2 + y) % 9];
      mask(x, y, c) = weights[(x + c + y) % 8];
    }
    src(x, y, 3) = x % 3 == 0 ? -0.f : src(x, y, 3);
    if (x == 10) src(x, y, 0) = 1.5f;
    if (x == 11) src(x, y, 1) = -.25f;
    if (x == 12) { src(x, y, 0) = 1.5f; base(x, y, 0) = 1.f; mask(x, y, 0) = .5f; }
    if (x == 13) { src(x, y, 0) = -.5f; base(x, y, 0) = -1.f; mask(x, y, 0) = .5f; }
    if (x == 14) { src(x, y, 0) = .8f; base(x, y, 0) = .5f; mask(x, y, 0) = 1.5f; }
    if (x == 15) mask(x, y, 0) = 1.f;
    if (x == 16) base(x, y, 0) = blur(x, y, 0) = .7f;
    if (x == 17) { blur(x, y, 0) = .6f; base(x, y, 0) = .2f; }
    if (x == 18) { blur(x, y, 0) = .2f; base(x, y, 0) = .6f; }
    if (x == 26) {
      mask(x, y, 0) = 1.f;
      for (int c = 0; c < 3; ++c) {
        src(x, y, c) = 0.f; base(x, y, c) = .5f; blur(x, y, c) = 0.f;
      }
    }
    if (x >= 19 && x < 26) {
      mask(x, y, 0) = 1.f;
      for (int c = 0; c < 3; ++c) {
        src(x, y, c) = .125f;
        base(x, y, c) = differences[x - 19]; blur(x, y, c) = 0.f;
      }
    }
  }
  // Each tap gets its own impulse; all neighbor alphas deliberately disagree.
  for (int x = 0; x < 9; ++x) for (int k = 0; k < 9; ++k)
    for (int c = 0; c < 4; ++c)
      samples(x, 0, c, k) = c == 3 ? (k == 0 ? -0.f : .7f) : (x == k ? 1.f : 0.f);
}

struct Graph {
  Halide::Param<float> alpha, threshold, factor;
  Halide::Func output;
  Graph(const Buffer<float> &src, const Buffer<float> &base, const Buffer<float> &blur,
        const Buffer<float> &mask, const Buffer<float> &samples,
        const Halide::Target &target, bool gpu) {
    Halide::Var x, y, c;
    ss::RGBA s, b, blurred;
    ss::GaussSamples taps;
    for (int k = 0; k < 4; ++k) {
      s[k] = src(x, y, k); b[k] = base(x, y, k); blurred[k] = blur(x, y, k);
      for (int n = 0; n < 9; ++n) taps[n][k] = samples(x, y, k, n);
    }
    const auto enhanced = ss::enhance(s, b, blurred, mask(x, y, 0), {alpha, threshold, factor});
    const auto gauss = ss::simple_gauss(taps);
    output(x, y, c) = Halide::mux(c, {enhanced[0], enhanced[1], enhanced[2], enhanced[3],
                                    gauss[0], gauss[1], gauss[2], gauss[3]});
    if (gpu) {
      Halide::Var bx, by, tx, ty;
      output.bound(c, 0, 8).gpu_tile(x, y, bx, by, tx, ty, 16, 8,
                                    Halide::TailStrategy::GuardWithIf);
    }
    output.compile_jit(target);
  }
  Buffer<float> run(const Settings &u, const Halide::Target &target) {
    alpha.set(u.alpha); threshold.set(u.threshold); factor.set(u.factor);
    Buffer<float> out(W, H, 8);
    output.realize(out, target); out.copy_to_host();
    return out;
  }
};

static void contract(const Halide::Target &target, bool gpu) {
  Buffer<float> src(W, H, 4), base(W, H, 4), blur(W, H, 4), mask(W, H, 4), taps(W, H, 4, 9);
  fixtures(src, base, blur, mask, taps);
  Graph graph(src, base, blur, mask, taps, target, gpu);
  double sharp_worst = 0, gauss_worst = 0;
  size_t comparisons = 0, exact = 0, outside = 0;
  for (const auto &u : settings) {
    auto out = graph.run(u, target);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
      Pixel s, b, bl; Samples samples;
      for (int c = 0; c < 4; ++c) {
        s[c] = src(x, y, c); b[c] = base(x, y, c); bl[c] = blur(x, y, c);
        for (int k = 0; k < 9; ++k) samples[k][c] = taps(x, y, c, k);
      }
      const auto want = reference(s, b, bl, mask(x, y, 0), u);
      const auto gaussian = reference_gauss(samples);
      for (int c = 0; c < 8; ++c) {
        const float expected = c < 4 ? want[c] : gaussian[c - 4];
        const float got = out(x, y, c);
        const double error = std::abs(double(got) - expected);
        auto &worst = c < 4 ? sharp_worst : gauss_worst;
        worst = std::max(worst, error);
        if (!std::isfinite(got) || error > 5e-5) {
          std::cerr << "mismatch x=" << x << " y=" << y << " c=" << c
                    << " alpha=" << u.alpha << " threshold=" << u.threshold
                    << " got=" << got << " expected=" << expected << '\n';
          throw std::runtime_error("skin sharpness scalar contract failed");
        }
        if (c == 3 || c == 7 || (c < 3 && !(u.alpha * mask(x, y, 0) > 0.f)) ||
            (c < 3 && x >= 19 && x < 26 && u.alpha == 1.f &&
             u.threshold == .125f && u.factor == 1.f)) {
          assert(same_bits(got, expected)); ++exact;
        }
        if (c < 3 && x == 26 && u.alpha == 1e-20f) {
          assert(got > 0.f && same_bits(got, expected)); ++exact;
        }
        if (c < 3) outside += got < 0.f || got > 1.f;
        ++comparisons;
      }
      if (y == 0 && x < 9) {
        const float weight = x == 0 ? .25f : x < 5 ? .125f : .0625f;
        for (int c = 4; c < 7; ++c) assert(same_bits(out(x, y, c), weight));
      }
    }
  }
  assert(outside > 0 && exact > 0);
  // Separate sentinels for clamp-before-mix and absence of final/amount clamps.
  auto clipped = reference({1.5f, -.5f, .8f, -0.f}, {1.f, -1.f, .5f, 0.f},
                            {0.f, 0.f, 0.f, 0.f}, .5f, {1.f, 0.f, CountFactor});
  assert(clipped[0] == 1.25f && clipped[1] == -.25f);
  auto extrapolated = reference({.8f, .5f, .5f, -0.f}, {1.f, 0.f, 0.f, 0.f},
                                {0.f, 0.f, 0.f, 0.f}, 1.5f, {1.f, 0.f, CountFactor});
  assert(extrapolated[0] > 1.f);
  assert(CountFactor == 4.679999828338623f && Radius == .7300000190734863f);
  std::cout << comparisons << " RGBA comparisons; sharp_max=" << sharp_worst
            << "; gauss_max=" << gauss_worst << "; exact_gate_alpha=" << exact
            << "; outside=" << outside << "; factor=" << CountFactor << "; radius=" << Radius << '\n';
}

int main(int argc, char **argv) {
  try {
    const std::string backend = argc == 2 ? argv[1] : "cpu";
    if (argc > 2 || (backend != "cpu" && backend != "cuda" && backend != "opencl"))
      throw std::invalid_argument("usage: pm_skin_sharpness_contract [cpu|cuda|opencl]");
    auto target = Halide::get_host_target().with_feature(Halide::Target::StrictFloat);
    if (backend == "cuda") {
      target.set_feature(Halide::Target::CUDA);
      target.set_feature(Halide::Target::CUDACapability86);
    } else if (backend == "opencl") target.set_feature(Halide::Target::OpenCL);
    contract(target, backend != "cpu");
    std::cout << backend << " SKIN_SHARPNESS_CONTRACT_PASS (original samples only; no host/grid adapter)\n";
    return 0;
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
