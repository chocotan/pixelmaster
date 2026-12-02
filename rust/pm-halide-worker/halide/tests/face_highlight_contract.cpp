#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../generator/graph/face_highlight.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>

namespace fh = pixelmaster::graph::face_highlight;
using Halide::Buffer;
constexpr int Count = 32768;
constexpr double Bound = 5e-5;

static bool same_bits(float a, float b) {
  return std::memcmp(&a, &b, sizeof a) == 0;
}

// Independent scalar double transcription: clamp precedes the GLSL mix.
static double reference(float source, float curve, float mask, float extra, float degree) {
  const double adjusted = std::clamp(double(source) +
      (double(curve) - double(source)) * double(degree), 0.0, 1.0);
  const double weight = double(mask) * double(extra);
  return double(source) * (1.0 - weight) + adjusted * weight;
}

static void types() {
  using namespace Halide;
  const Expr invalid[]{cast<uint8_t>(1), Expr(1), cast<double>(1.f), Expr(),
                       Internal::Broadcast::make(Expr(1.f), 2)};
  int rejected = 0;
  for (const Expr &bad : invalid) {
    for (int argument = 0; argument < 10; ++argument) {
      std::array<Expr, 10> args;
      args.fill(Expr(.5f));
      args[argument] = bad;
      bool threw = false;
      try {
        (void)fh::apply_sampled({args[0], args[1], args[2], args[3]},
                                {args[4], args[5], args[6]}, args[7], args[8], args[9]);
      } catch (const std::invalid_argument &) { threw = true; }
      assert(threw);
      ++rejected;
    }
  }
  assert(rejected == 50);
}

static void fixtures(Buffer<float> &input) {
  const float masks[]{0.f, .05f, .5f, 1.f, -.5f, 2.f, -0.f, .25f};
  const float degrees[]{-1.f, 0.f, .25f, 1.f, 2.f, 4.f, -0.f, .5f};
  for (int i = 0; i < Count; ++i) {
    for (int c = 0; c < 3; ++c) {
      input(i, c) = float((i * (13 + c * 2) + 17 * c) % 257) / 256.f;
      input(i, 4 + c) = float((i * (31 + c * 2) + 71 * c) % 257) / 256.f;
    }
    input(i, 3) = i % 4 == 0 ? -0.f : float((i * 23) % 1025 - 512) / 256.f;
    input(i, 7) = masks[i % 8];
    input(i, 8) = masks[(i / 8) % 8];
    input(i, 9) = degrees[(i / 64) % 8];
    if (i >= Count / 2) {
      if (i % 3 == 0) input(i, 0) = 1.25f;
      if (i % 3 == 1) input(i, 1) = -.25f;
      if (i % 5 == 0) input(i, 4) = 1.5f;
      if (i % 5 == 1) input(i, 5) = -.5f;
    }
  }
  // Hardcoded witnesses test the graph itself, not just the reference.
  for (int i = 0; i < 8; ++i) {
    for (int c = 0; c < 3; ++c) { input(i, c) = .5f; input(i, 4 + c) = 1.f; }
    input(i, 7) = .5f; input(i, 8) = 1.f; input(i, 9) = 4.f;
  }
  input(1, 7) = 2.f; input(1, 9) = 1.f;  // No final clamp: 1.5.
  input(2, 0) = 1.25f; input(2, 7) = 1.f; input(2, 9) = 0.f; // Still clamped.
  input(3, 7) = -.5f; input(3, 9) = 1.f; // Negative mask still mixes: .25.
  input(4, 9) = -1.f;                    // Negative degree still runs: .25.
  input(5, 7) = -.5f; input(5, 8) = -.5f; input(5, 9) = 1.f; // Product: .625.
  input(6, 7) = -0.f; input(6, 8) = -.5f; input(6, 9) = -0.f;
  input(7, 0) = -0.f; input(7, 4) = -0.f; input(7, 9) = -0.f;
}

static void contract(const Halide::Target &target, bool gpu) {
  using namespace Halide;
  assert(target.has_feature(Target::StrictFloat));
  types();
  Buffer<float> input(Count, 10);
  fixtures(input);
  Var x;
  fh::RGBA source;
  fh::RGB curve;
  for (int c = 0; c < 4; ++c) source[c] = input(x, c);
  for (int c = 0; c < 3; ++c) curve[c] = input(x, 4 + c);
  const auto result = fh::apply_sampled(source, curve, input(x, 7), input(x, 8), input(x, 9));
  for (const Expr &value : result) assert(value.type() == Float(32));
  // All input leaves and constants are scalar F32; no F64 rounding proxy.
  Func output;
  output(x) = Tuple(result[0], result[1], result[2], result[3]);
  output.bound(x, 0, Count);
  if (gpu) {
    Var block, thread;
    output.gpu_tile(x, block, thread, 128, TailStrategy::GuardWithIf);
  } else {
    output.vectorize(x, 8);
  }
  output.compile_jit(target);
  Realization realized = output.realize({Count}, target);
  std::array<Buffer<float>, 4> out{realized[0], realized[1], realized[2], realized[3]};
  for (auto &buffer : out) buffer.copy_to_host();
  double worst = 0;
  size_t comparisons = 0, exact_alpha = 0, exact_identity = 0, outside = 0;
  for (int i = 0; i < Count; ++i) {
    for (int c = 0; c < 3; ++c) {
      const float got = out[c](i);
      const double expected = reference(input(i, c), input(i, 4 + c),
                                        input(i, 7), input(i, 8), input(i, 9));
      const double error = std::abs(double(got) - expected);
      if (!std::isfinite(got) || error > Bound) {
        std::cerr << "mismatch i=" << i << " c=" << c << " got=" << got
                  << " expected=" << expected << " error=" << error << '\n';
        throw std::runtime_error("face-highlight scalar contract failed");
      }
      worst = std::max(worst, error);
      ++comparisons;
      outside += got < 0.f || got > 1.f;
      const float src = input(i, c);
      if (src > 0.f && src <= 1.f &&
          (input(i, 7) == 0.f || input(i, 8) == 0.f ||
           (input(i, 9) == 0.f && (input(i, 7) * input(i, 8) == .5f ||
                                    input(i, 7) * input(i, 8) == 1.f)))) {
        assert(same_bits(got, src));
        ++exact_identity;
      }
    }
    assert(same_bits(out[3](i), input(i, 3)));
    ++exact_alpha;
  }
  assert(out[0](0) == .75f && out[0](1) == 1.5f && out[0](2) == 1.f);
  assert(out[0](3) == .25f && out[0](4) == .25f && out[0](5) == .625f);
  assert(exact_alpha == Count && exact_identity > 0 && outside > 0);
  std::cout << std::setprecision(17) << "tuples=" << Count << " rgb_comparisons=" << comparisons
            << " max_abs_error=" << worst << " bound=" << Bound
            << " exact_alpha=" << exact_alpha << " exact_identity=" << exact_identity
            << " outside=" << outside << " rejected_types=50 witnesses=6\n";
}

int main(int argc, char **argv) {
  try {
    const std::string backend = argc == 2 ? argv[1] : "cpu";
    if (argc > 2 || (backend != "cpu" && backend != "cuda" && backend != "opencl"))
      throw std::invalid_argument("usage: pm_face_highlight_contract [cpu|cuda|opencl]");
    auto target = Halide::get_host_target().with_feature(Halide::Target::StrictFloat);
    if (backend == "cuda") {
      target.set_feature(Halide::Target::CUDA);
      target.set_feature(Halide::Target::CUDACapability86);
    } else if (backend == "opencl") target.set_feature(Halide::Target::OpenCL);
    contract(target, backend != "cpu");
    std::cout << backend << " FACE_HIGHLIGHT_CONTRACT_PASS (supplied samples only)\n";
    return 0;
  } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
