#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../generator/graph/silkworm.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace sw = pixelmaster::graph::silkworm;
using Halide::Buffer;
using Pixel = std::array<float, 4>;
constexpr int W = 64, Variants = 16, H = Variants * Variants;
constexpr std::array<sw::ShaderChannels, Variants> channels{
    sw::ShaderChannels::DefaultR, sw::ShaderChannels::R, sw::ShaderChannels::G,
    sw::ShaderChannels::B, sw::ShaderChannels::A, sw::ShaderChannels::RG,
    sw::ShaderChannels::RB, sw::ShaderChannels::RA, sw::ShaderChannels::GB,
    sw::ShaderChannels::GA, sw::ShaderChannels::BA, sw::ShaderChannels::RGB,
    sw::ShaderChannels::RGA, sw::ShaderChannels::RBA, sw::ShaderChannels::GBA,
    sw::ShaderChannels::RGBA};
// Independent lists of original shader operands, not the component's bit mapping.
const std::array<std::vector<int>, Variants> operands{{
    {0}, {0}, {1}, {2}, {3}, {0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3},
    {2, 3}, {0, 1, 2}, {0, 1, 3}, {0, 2, 3}, {1, 2, 3}, {0, 1, 2, 3}}};

struct Settings {
  float alpha, normal;
  std::array<float, 3> gamma;
};
const std::array<Settings, 9> settings{{
    {0.f, 1.73f, {1.29f, .61f, 2.11f}},
    {1.f, 1.73f, {1.29f, .61f, 2.11f}},
    {.25f, 1.73f, {1.29f, .61f, 2.11f}},
    {1.5f, 1.73f, {1.29f, .61f, 2.11f}},
    {-.5f, 1.73f, {1.29f, .61f, 2.11f}},
    {1.f, 1.f, {1.f, 1.f, 1.f}},
    {1.f, .25f, {0.f, 0.f, 0.f}},
    {.01f, 1.73f, {1.29f, .61f, 2.11f}},
    {std::nextafter(.01f, 1.f), 1.73f, {1.29f, .61f, 2.11f}}}};

static void fixtures(Buffer<float> &src, Buffer<float> &mask) {
  const float weights[]{0.f, -0.f, -.25f, .01f, std::nextafter(.01f, 0.f),
                        std::nextafter(.01f, 1.f), .4f, 1.f, 1.5f, -1.25f, .75f};
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      for (int c = 0; c < 4; ++c) {
        src(x, y, c) = float((x * (31 + c * 7) + 19 * c) % 254 + 1) / 255.f;
        mask(x, y, c) = weights[(x + c * 3) % 11];
      }
      if (x == 0)
        for (int c = 0; c < 4; ++c) mask(x, y, c) = 0.f;
      if (x == 1)
        for (int c = 0; c < 4; ++c) mask(x, y, c) = -.25f;
      if (x == 2)
        for (int c = 0; c < 4; ++c) mask(x, y, c) = 1.f;
      if (x == 3)
        for (int c = 0; c < 4; ++c) mask(x, y, c) = .01f;
      if (x == 4)
        for (int c = 0; c < 4; ++c) mask(x, y, c) = std::nextafter(.01f, 1.f);
      if (x == 5) src(x, y, 0) = 1.5f;
      // Exact normalized byte endpoints; zero is only used with positive exponents.
      if (x == 6) src(x, y, 0) = 1.f;
      if (x == 7) src(x, y, 0) = 0.f;
      if (x == 8) src(x, y, 3) = -0.f;
    }
}

static float reference_weight(const Pixel &mask, int selection) {
  const auto &terms = operands[selection];
  float sum = mask[terms[0]];
  for (size_t i = 1; i < terms.size(); ++i) sum += mask[terms[i]];
  return terms.size() == 1 ? sum : std::clamp(sum, 0.f, 1.f);
}

static Pixel reference(const Pixel &src, float nm, float gm, const Settings &u) {
  float nw = nm * u.alpha, gw = gm * u.alpha;
  Pixel out = src;
  for (int c = 0; c < 3; ++c) {
    if (nw > .01f) out[c] = out[c] * (1.f - nw) + src[c] * u.normal * nw;
    if (gw > .01f) out[c] = out[c] * (1.f - gw) + std::pow(src[c], u.gamma[c]) * gw;
  }
  return out;
}

struct Graph {
  Halide::Param<float> alpha, normal, gr, gg, gb;
  Halide::Func output;
  Graph(const Buffer<float> &src, const Buffer<float> &mask,
        const Halide::Target &target, bool gpu) {
    Halide::Var x, y, c;
    sw::RGBA source, sampled;
    for (int k = 0; k < 4; ++k) {
      source[k] = src(x, y, k);
      sampled[k] = mask(x, y, k);
    }
    std::vector<Halide::Expr> weights;
    for (auto choice : channels) weights.push_back(sw::weight(sampled, choice));
    Halide::Expr nw = Halide::mux(y / Variants, weights);
    Halide::Expr gw = Halide::mux(y % Variants, weights);
    sw::Uniforms u{alpha, normal, {gr, gg, gb}};
    auto result = sw::enhance(source, nw, gw, u);
    auto defaults = sw::apply(source, sampled, u);
    for (int k = 0; k < 4; ++k)
      result[k] = Halide::select(y == 0, defaults[k], result[k]);
    output(x, y, c) = Halide::mux(c, {result[0], result[1], result[2], result[3], nw, gw});
    if (gpu) {
      Halide::Var bx, by, tx, ty;
      output.bound(c, 0, 6).gpu_tile(x, y, bx, by, tx, ty, 16, 16,
                                    Halide::TailStrategy::GuardWithIf);
    }
    output.compile_jit(target);
  }
  Buffer<float> run(const Settings &u, const Halide::Target &target) {
    alpha.set(u.alpha); normal.set(u.normal);
    gr.set(u.gamma[0]); gg.set(u.gamma[1]); gb.set(u.gamma[2]);
    Buffer<float> out(W, H, 6);
    output.realize(out, target);
    out.copy_to_host();
    return out;
  }
};

static bool same_bits(float a, float b) { return std::memcmp(&a, &b, sizeof a) == 0; }

static void contract(const Halide::Target &target, bool gpu) {
  Buffer<float> src(W, H, 4), mask(W, H, 4);
  fixtures(src, mask);
  Graph graph(src, mask, target, gpu);
  double worst = 0;
  size_t comparisons = 0, exact = 0, extrapolated = 0;
  for (const auto &u : settings) {
    if (u.gamma[0] == 0.f) {
      // GLSL pow(0, 0) is undefined; the zero-exponent case uses positive bases.
      for (int y = 0; y < H; ++y) src(7, y, 0) = 1.f / 255.f;
      src.set_host_dirty();
    }
    auto out = graph.run(u, target);
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x) {
        Pixel s, m;
        for (int c = 0; c < 4; ++c) { s[c] = src(x, y, c); m[c] = mask(x, y, c); }
        float nw = reference_weight(m, y / Variants), gw = reference_weight(m, y % Variants);
        assert(same_bits(out(x, y, 4), nw) && same_bits(out(x, y, 5), gw));
        auto want = reference(s, nw, gw, u);
        for (int c = 0; c < 4; ++c) {
          double error = std::abs(double(out(x, y, c)) - want[c]);
          worst = std::max(worst, error);
          if (!std::isfinite(out(x, y, c)) || error > 5e-5) {
            std::cerr << "mismatch x=" << x << " selections=" << y / Variants << ','
                      << y % Variants << " c=" << c << " alpha=" << u.alpha
                      << " got=" << out(x, y, c) << " expected=" << want[c] << '\n';
            throw std::runtime_error("SilkWorm scalar contract failed");
          }
          if (c == 3 || (!(nw * u.alpha > .01f) && !(gw * u.alpha > .01f))) {
            assert(same_bits(out(x, y, c), s[c]));
            ++exact;
          }
          extrapolated += out(x, y, c) > 1.f || out(x, y, c) < 0.f;
          ++comparisons;
        }
      }
  }
  assert(extrapolated > 0 && exact > 0);
  sw::RGBA sample{.2f, .3f, .4f, .5f};
  for (int invalid : {-1, 16, 255}) {
    bool rejected = false;
    try { (void)sw::weight(sample, static_cast<sw::ShaderChannels>(invalid)); }
    catch (const std::invalid_argument &) { rejected = true; }
    assert(rejected);
  }
  // Distinguish the original-source gamma target from gamma(normal_result).
  auto correct = reference({.25f, .5f, .75f, .37f}, .5f, .5f, {1.f, 2.f, {2.f, 2.f, 2.f}});
  assert(std::abs(correct[0] - (.375f * .5f + std::pow(.375f, 2.f) * .5f)) > .03f);
  std::cout << "256 shader selection pairs, " << comparisons << " RGBA comparisons; max="
            << worst << "; exact gated/alpha=" << exact << "; unclamped=" << extrapolated << '\n';
}

int main(int argc, char **argv) {
  try {
    std::string backend = argc == 2 ? argv[1] : "cpu";
    if (argc > 2 || (backend != "cpu" && backend != "cuda" && backend != "opencl"))
      throw std::invalid_argument("usage: pm_silkworm_contract [cpu|cuda|opencl]");
    auto target = Halide::get_host_target().with_feature(Halide::Target::StrictFloat);
    if (backend == "cuda") {
      target.set_feature(Halide::Target::CUDA);
      target.set_feature(Halide::Target::CUDACapability86);
    } else if (backend == "opencl") target.set_feature(Halide::Target::OpenCL);
    contract(target, backend != "cpu");
    std::cout << backend << " SILKWORM_CONTRACT_PASS (sampled arithmetic only; native masks/UV unproven)\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
