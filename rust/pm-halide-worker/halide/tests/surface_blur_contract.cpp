#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../generator/graph/surface_blur.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace sb = pixelmaster::graph::surface_blur;
using Halide::Buffer;
constexpr int Count = 4352; // 4096 deterministic tuples + 256 edge fixtures.
constexpr double Bound = 5e-5;

static bool same_bits(float a, float b) {
  return std::memcmp(&a, &b, sizeof a) == 0;
}

// Independent scalar transcription with explicit float stages and double error measurement.
static std::array<float, 3> reference(const Buffer<float> &in, int i, bool basic) {
  std::array<float, 3> sum{in(i, 0), in(i, 1), in(i, 2)};
  std::array<float, 3> norm{1.f, 1.f, 1.f};
  const float threshold = in(i, basic ? 29 : 28);
  for (int n = 0; n < 8; ++n) {
    float shared = 0.f;
    if (basic) {
      const float r = in(i, 4 + 3 * n) - in(i, 0);
      const float g = in(i, 5 + 3 * n) - in(i, 1);
      const float b = in(i, 6 + 3 * n) - in(i, 2);
      const float rr = r * r, gg = g * g, bb = b * b;
      const float rg = rr + gg, squared = rg + bb;
      const float distance = std::sqrt(squared);
      const float ratio = distance / threshold;
      const float t = std::clamp(ratio, 0.f, 1.f);
      const float tt = t * t, twice = 2.f * t, tail = 3.f - twice;
      const float smooth = tt * tail;
      shared = 1.f - smooth;
    }
    for (int c = 0; c < 3; ++c) {
      const float neighbor = in(i, 4 + 3 * n + c);
      float weight = shared;
      if (!basic) {
        const float difference = in(i, c) - neighbor;
        const float scaled = std::abs(difference) * threshold;
        const float raw = 1.f - scaled;
        weight = std::max(0.f, raw);
      }
      const float product = neighbor * weight;
      sum[c] = sum[c] + product;
      norm[c] = norm[c] + weight;
    }
  }
  for (int c = 0; c < 3; ++c) sum[c] = sum[c] / norm[c];
  return sum;
}

static int types() {
  using namespace Halide;
  const Expr invalid[]{Expr(), cast<uint8_t>(1), Expr(1), cast<double>(1.f),
                       Internal::Broadcast::make(Expr(1.f), 2)};
  int rejected = 0;
  for (bool basic : {false, true}) {
    for (const Expr &bad : invalid) {
      for (int argument = 0; argument < 29; ++argument) {
        std::array<Expr, 29> args;
        args.fill(Expr(.5f));
        args[argument] = bad;
        sb::RGBA center{args[0], args[1], args[2], args[3]};
        sb::Neighbors neighbors;
        for (int n = 0; n < 8; ++n)
          for (int c = 0; c < 3; ++c) neighbors[n][c] = args[4 + 3 * n + c];
        try {
          if (basic) (void)sb::apply_basic_sampled(center, neighbors, args[28]);
          else (void)sb::apply_sampled(center, neighbors, args[28]);
        } catch (const std::invalid_argument &) { ++rejected; }
      }
    }
  }
  return rejected;
}

static void fixtures(Buffer<float> &in) {
  const float regular[]{0.f, -0.f, -4.f, -.5f, .25f, 1.f, 2.f, 8.f};
  const float basic[]{.125f, .5f, 1.f, 2.f, 4.f};
  uint32_t state = 0x90A93u;
  for (int i = 0; i < Count; ++i) {
    for (int a = 0; a < 28; ++a) {
      state = state * 1664525u + 1013904223u;
      in(i, a) = float((state >> 8) & 65535u) / 32768.f - .5f;
    }
    in(i, 3) = i % 4 == 0 ? -0.f : float(i % 1024 - 512) / 256.f;
    in(i, 28) = regular[i % 8];
    in(i, 29) = basic[i % 5];
  }
  for (int i = 4096; i < Count; ++i) {
    for (int c = 0; c < 3; ++c) {
      in(i, c) = .25f * float(c + 1);
      for (int n = 0; n < 8; ++n) in(i, 4 + 3 * n + c) = in(i, c);
    }
    if (i < 4128) continue; // Constant images, including non-unit thresholds.
    if (i < 4160) {
      const float distances[]{0.f, .5f, std::nextafter(.5f, 0.f),
                              std::nextafter(.5f, 1.f)};
      for (int a = 0; a < 28; ++a) if (a != 3) in(i, a) = 0.f;
      for (int n = 0; n < 8; ++n) in(i, 4 + 3 * n) = distances[i % 4];
      in(i, 28) = 2.f;
      in(i, 29) = .5f;
    } else if (i < 4192) {
      // Ordered cancellation: moving the .25 across the large terms changes the result.
      const float ordered[]{1e7f, .25f, -1e7f, .5f, 1.f, -1.f, 0.f, 0.f};
      for (int c = 0; c < 3; ++c) {
        in(i, c) = 0.f;
        for (int n = 0; n < 8; ++n) in(i, 4 + 3 * n + c) = ordered[n];
      }
      in(i, 28) = 0.f;
      in(i, 29) = 1e12f;
    } else if (i < 4256) {
      const int permutations[4][3]{{0, 1, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
      const int *p = permutations[(i - 4192) % 4];
      for (int c = 0; c < 3; ++c) {
        in(i, c) = float(p[c] + 1) * .125f;
        for (int n = 0; n < 8; ++n)
          in(i, 4 + 3 * n + c) = float((n + 1) * (p[c] + 1)) / 32.f;
      }
      in(i, 28) = .5f;
      in(i, 29) = 2.f;
    } else if (i < 4320) {
      for (int c = 0; c < 3; ++c) {
        in(i, c) = float(c + 2) * .1f;
        for (int n = 0; n < 8; ++n) in(i, 4 + 3 * n + c) = float(c + 2) * .2f;
      }
      if (i % 2) in(i, 4) = 1.5f;
      in(i, 28) = .5f;
      in(i, 29) = 2.f;
    } else {
      for (int c = 0; c < 3; ++c) {
        const float outside[]{2.f, -1.f, 1.5f};
        in(i, c) = outside[c];
        for (int n = 0; n < 8; ++n) in(i, 4 + 3 * n + c) = outside[c];
      }
    }
  }
}

static int contract(const Halide::Target &target, const std::string &backend) {
  using namespace Halide;
  assert(target.has_feature(Target::StrictFloat));
  const int rejected = types();
  Buffer<float> input(Count, 30);
  fixtures(input);
  Var x;
  sb::RGBA center;
  sb::Neighbors neighbors;
  for (int c = 0; c < 4; ++c) center[c] = input(x, c);
  for (int n = 0; n < 8; ++n)
    for (int c = 0; c < 3; ++c) neighbors[n][c] = input(x, 4 + 3 * n + c);
  const auto regular = sb::apply_sampled(center, neighbors, input(x, 28));
  const auto basic = sb::apply_basic_sampled(center, neighbors, input(x, 29));
  std::vector<Expr> values;
  for (const auto &result : {regular, basic}) {
    for (const Expr &value : result) {
      assert(value.defined() && value.type() == Float(32));
      values.push_back(value);
    }
  }
  Func output;
  output(x) = Tuple(values);
  output.bound(x, 0, Count);
  if (backend == "cpu") output.vectorize(x, 8);
  else {
    Var block, thread;
    output.gpu_tile(x, block, thread, 128, TailStrategy::GuardWithIf);
  }
  output.compile_jit(target);
  Realization realized = output.realize({Count}, target);
  std::vector<Buffer<float>> out;
  for (int c = 0; c < 8; ++c) {
    out.push_back(realized[c]);
    out.back().copy_to_host();
  }
  size_t failures = rejected == 290 ? 0 : 1;
  std::array<double, 2> worst{0., 0.};
  std::array<size_t, 2> rgb{0, 0}, alpha{0, 0}, outside{0, 0};
  size_t constant_checks = 0, order_checks = 0, boundary_checks = 0;
  size_t permutation_checks = 0, independent_checks = 0, coupled_checks = 0;
  auto check = [&](bool ok) { failures += !ok; };
  for (int method = 0; method < 2; ++method) {
    for (int i = 0; i < Count; ++i) {
      const auto expected = reference(input, i, method == 1);
      for (int c = 0; c < 3; ++c) {
        const float got = out[4 * method + c](i);
        const double error = std::abs(double(got) - double(expected[c]));
        if (!std::isfinite(got) || error > Bound) {
          if (failures < 8) std::cerr << "method=" << method << " i=" << i << " c=" << c
                                    << " got=" << got << " expected=" << expected[c] << '\n';
          ++failures;
        }
        worst[method] = std::max(worst[method], error);
        ++rgb[method];
        outside[method] += got < 0.f || got > 1.f;
        if (i >= 4096 && i < 4128) {
          check(std::abs(double(got) - input(i, c)) <= Bound);
          ++constant_checks;
        }
        if (i >= 4160 && i < 4192) {
          check(std::abs(double(got) - 1. / 18.) <= Bound);
          ++order_checks;
        }
        if (i >= 4192 && i < 4256) {
          const int permutations[4][3]{{0, 1, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
          const int p = permutations[(i - 4192) % 4][c];
          const int base = i - (i - 4192) % 4;
          check(std::abs(double(got) - out[4 * method + p](base)) <= Bound);
          ++permutation_checks;
        }
        if (i >= 4128 && i < 4160 && (i % 4 == 0 || i % 4 == 1)) {
          check(got == 0.f);
          ++boundary_checks;
        }
      }
      const bool exact = same_bits(out[4 * method + 3](i), input(i, 3));
      alpha[method] += exact;
      check(exact);
    }
  }
  for (int i = 4256; i < 4320; i += 2) {
    for (int c = 1; c < 3; ++c) {
      check(same_bits(out[c](i), out[c](i + 1)));
      ++independent_checks;
      check(std::abs(out[4 + c](i) - out[4 + c](i + 1)) > 1e-5f);
      ++coupled_checks;
    }
  }
  check(outside[0] > 0 && outside[1] > 0);
  std::cout << std::setprecision(17)
            << "{\"backend\":\"" << backend << "\",\"fixtures_per_method\":" << Count
            << ",\"rgb_comparisons\":[" << rgb[0] << ',' << rgb[1]
            << "],\"max_actual_rgb_abs_error\":[" << worst[0] << ',' << worst[1]
            << "],\"rgb_bound\":" << Bound << ",\"alpha_exact\":[" << alpha[0] << ',' << alpha[1]
            << "],\"type_rejects\":" << rejected << ",\"constant_checks\":" << constant_checks
            << ",\"order_checks\":" << order_checks << ",\"boundary_checks\":" << boundary_checks
            << ",\"permutation_checks\":" << permutation_checks
            << ",\"channel_independence_checks\":" << independent_checks
            << ",\"basic_coupling_checks\":" << coupled_checks
            << ",\"outside_rgb\":[" << outside[0] << ',' << outside[1]
            << "],\"failures\":" << failures << "}\n";
  return failures ? 1 : 0;
}

int main(int argc, char **argv) {
  try {
    const std::string backend = argc == 2 ? argv[1] : "cpu";
    if (argc > 2 || (backend != "cpu" && backend != "cuda" && backend != "opencl"))
      throw std::invalid_argument("usage: pm_surface_blur_contract [cpu|cuda|opencl]");
    auto target = Halide::get_host_target().with_feature(Halide::Target::StrictFloat);
    if (backend == "cuda") {
      target.set_feature(Halide::Target::CUDA);
      target.set_feature(Halide::Target::CUDACapability86);
    } else if (backend == "opencl") target.set_feature(Halide::Target::OpenCL);
    return contract(target, backend);
  } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
