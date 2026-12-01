#include "../generator/graph/matte_refinement.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>

namespace mr = pixelmaster::graph::matte_refinement;
using Halide::Buffer;
constexpr int RandomCount = 4096, GridCount = 7 * 7 * 5 * 5;
constexpr int Count = 8 + GridCount + RandomCount;
constexpr double Bound = 5e-5;

static void require(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}

// Independent scalar double oracle: separate clamps, then all-four-channel mix.
static double reference(float origin, float result, float mask, float strength) {
  const double mask_alpha = std::clamp(double(mask), 0.0, 1.0);
  const double weight = std::clamp(double(strength), 0.0, 1.0) * mask_alpha;
  return double(origin) * (1.0 - weight) + double(result) * weight;
}

static int type_rejects() {
  using namespace Halide;
  const Expr invalid[]{Expr(), cast<uint8_t>(1), Expr(1), cast<double>(1.f),
                       Internal::Broadcast::make(Expr(1.f), 2)};
  int rejected = 0;
  for (const Expr &bad : invalid) {
    for (int argument = 0; argument < 10; ++argument) {
      std::array<Expr, 10> args;
      args.fill(Expr(.5f));
      args[argument] = bad;
      bool threw = false;
      try {
        (void)mr::apply_sampled({args[0], args[1], args[2], args[3]},
                                {args[4], args[5], args[6], args[7]}, args[8], args[9]);
      } catch (const std::invalid_argument &) { threw = true; }
      require(threw, "invalid argument accepted");
      rejected += threw;
    }
  }
  require(rejected == 50, "type rejection coverage");
  return rejected;
}

static void fixtures(Buffer<float> &in) {
  const float clamps[]{-2.f, -0.f, 0.f, .25f, .5f, 1.f, 2.f};
  const float alphas[]{-0.f, 0.f, .25f, .5f, 1.f};
  std::mt19937 rng(0x91b);
  auto random = [&]() { return float(rng() >> 8) / 16777216.f; };
  for (int i = 0; i < Count; ++i) {
    for (int c = 0; c < 3; ++c) {
      in(i, c) = random() * 8.f - 4.f;
      in(i, 4 + c) = random() * 8.f - 4.f;
    }
    if (i < 8 + GridCount) {
      const int j = std::max(0, i - 8);
      in(i, 3) = alphas[(j / 49) % 5];
      in(i, 7) = alphas[(j / 245) % 5];
      in(i, 8) = clamps[j % 7];
      in(i, 9) = clamps[(j / 7) % 7];
    } else {
      in(i, 3) = alphas[rng() % 5];
      in(i, 7) = alphas[rng() % 5];
      in(i, 8) = random() * 5.f - 2.f;
      in(i, 9) = random() * 5.f - 2.f;
    }
  }
  const float origin[]{2.f, -1.f, .25f, .25f};
  const float result[]{4.f, -3.f, .75f, 1.f};
  const float masks[]{2.f, .25f, -1.f, 1.f, 0.f, 1.f, .5f, .5f};
  const float strengths[]{.25f, 2.f, -1.f, 1.f, 1.f, 0.f, .5f, 1.f};
  for (int i = 0; i < 8; ++i) {
    for (int c = 0; c < 4; ++c) {
      in(i, c) = origin[c];
      in(i, 4 + c) = result[c];
    }
    in(i, 8) = masks[i];
    in(i, 9) = strengths[i];
  }
  // Finite mix even when a result-minus-origin rewrite would overflow F32.
  for (int c = 0; c < 3; ++c) {
    in(7, c) = -std::ldexp(1.f, 127);
    in(7, 4 + c) = std::ldexp(1.f, 127);
  }
  in(7, 3) = 0.f;
  in(7, 7) = 1.f;
}

static void contract(const Halide::Target &target, const std::string &backend) {
  using namespace Halide;
  const int rejected = type_rejects();
  require(target.has_feature(Target::StrictFloat), "StrictFloat target required");
  Buffer<float> input(Count, 10);
  fixtures(input);
  Var x;
  mr::RGBA origin, result;
  for (int c = 0; c < 4; ++c) {
    origin[c] = input(x, c);
    result[c] = input(x, 4 + c);
  }
  const auto mixed = mr::apply_sampled(origin, result, input(x, 8), input(x, 9));
  for (const Expr &value : mixed) require(value.type() == Float(32), "output not scalar F32");
  Func output;
  output(x) = Tuple(mixed[0], mixed[1], mixed[2], mixed[3]);
  output.bound(x, 0, Count);
  if (backend == "cpu") output.vectorize(x, 8, TailStrategy::GuardWithIf);
  else {
    Var block, thread;
    output.gpu_tile(x, block, thread, 128, TailStrategy::GuardWithIf);
  }
  Realization realized = output.realize({Count}, target);
  std::array<Buffer<float>, 4> out{realized[0], realized[1], realized[2], realized[3]};
  for (auto &buffer : out) buffer.copy_to_host();
  double max_rgba = 0, max_alpha = 0;
  size_t comparisons = 0, failures = 0, outside = 0, alpha_changed = 0, nonfinite = 0;
  size_t endpoint_checks = 0, negative_zero_inputs = 0;
  for (int i = 0; i < Count; ++i) {
    for (int arg = 0; arg < 10; ++arg) {
      require(std::isfinite(input(i, arg)), "non-finite fixture");
      negative_zero_inputs += input(i, arg) == 0.f && std::signbit(input(i, arg));
    }
    for (int c = 0; c < 4; ++c) {
      const double expected = reference(input(i, c), input(i, 4 + c), input(i, 8), input(i, 9));
      const float got = out[c](i);
      const double error = std::abs(double(got) - expected);
      const bool failed = !std::isfinite(got) || !std::isfinite(expected) || error > Bound;
      failures += failed;
      if (failed && failures <= 4)
        std::cerr << "mismatch i=" << i << " c=" << c << " got=" << got
                  << " expected=" << expected << " error=" << error << '\n';
      nonfinite += !std::isfinite(got) || !std::isfinite(expected);
      max_rgba = std::max(max_rgba, std::isfinite(error) ? error : 0.0);
      if (c == 3) max_alpha = std::max(max_alpha, std::isfinite(error) ? error : 0.0);
      outside += got < 0.f || got > 1.f;
      alpha_changed += c == 3 && got != input(i, 3);
      ++comparisons;
      // Numeric equality at endpoints; no unconditional signed-zero bit-copy claim.
      if (input(i, 8) <= 0.f || input(i, 9) <= 0.f) {
        failures += got != input(i, c);
        ++endpoint_checks;
      } else if (input(i, 8) >= 1.f && input(i, 9) >= 1.f) {
        failures += got != input(i, 4 + c);
        ++endpoint_checks;
      }
    }
  }
  const float witnesses[8][4]{
      {2.5f, -1.5f, .375f, .4375f}, {2.5f, -1.5f, .375f, .4375f},
      {2.f, -1.f, .25f, .25f}, {4.f, -3.f, .75f, 1.f},
      {2.f, -1.f, .25f, .25f}, {2.f, -1.f, .25f, .25f},
      {2.5f, -1.5f, .375f, .4375f}, {0.f, 0.f, 0.f, .5f}};
  size_t witness_checks = 0;
  for (int i = 0; i < 8; ++i) {
    for (int c = 0; c < 4; ++c) {
      // Positive/negative nonzero binary witnesses are bit-exact; zeros numeric only.
      const float got = out[c](i), expected = witnesses[i][c];
      failures += expected == 0.f ? got != 0.f : std::memcmp(&got, &expected, sizeof got) != 0;
      ++witness_checks;
    }
  }
  failures += outside == 0 || alpha_changed == 0 || endpoint_checks == 0 || negative_zero_inputs == 0;
  std::cout << std::setprecision(17)
            << "{\"backend\":\"" << backend << "\",\"target\":\"" << target.to_string()
            << "\",\"tuples\":" << Count << ",\"random_cases\":" << RandomCount
            << ",\"rgba_comparisons\":" << comparisons << ",\"max_rgba_abs_error\":" << max_rgba
            << ",\"max_alpha_abs_error\":" << max_alpha << ",\"absolute_bound\":" << Bound
            << ",\"endpoint_checks\":" << endpoint_checks << ",\"exact_binary_witness_checks\":" << witness_checks
            << ",\"outside_unit_range\":" << outside << ",\"alpha_changed\":" << alpha_changed
            << ",\"negative_zero_inputs\":" << negative_zero_inputs << ",\"type_rejects\":" << rejected
            << ",\"nonfinite\":" << nonfinite << ",\"failures\":" << failures << ",\"pass\":" << (failures == 0 ? "true" : "false") << "}\n";
  require(failures == 0, "matte-refinement scalar contract failed");
}

int main(int argc, char **argv) {
  try {
    const std::string backend = argc == 2 ? argv[1] : "cpu";
    if (argc > 2 || (backend != "cpu" && backend != "cuda" && backend != "opencl"))
      throw std::invalid_argument("usage: pm_matte_refinement_contract [cpu|cuda|opencl]");
    auto target = Halide::get_host_target().with_feature(Halide::Target::StrictFloat);
    if (backend == "cuda") {
      target.set_feature(Halide::Target::CUDA);
      target.set_feature(Halide::Target::CUDACapability86);
    } else if (backend == "opencl") target.set_feature(Halide::Target::OpenCL);
    contract(target, backend);
    return 0;
  } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
