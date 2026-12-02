#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../generator/graph/face_highlight_compare.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <limits>
#include <string>

namespace fc = pixelmaster::graph::face_highlight_compare;
using Halide::Buffer;

static int rejections() {
  using namespace Halide;
  const Expr invalid[]{Expr(), Expr(1), Expr(1.f), cast<int8_t>(1),
                       cast<uint16_t>(1), cast<double>(1.f),
                       Internal::Broadcast::make(cast<uint8_t>(1), 2)};
  int rejected = 0;
  for (const Expr &bad : invalid) {
    for (bool first : {true, false}) {
      bool threw = false;
      try { (void)fc::compare_byte(first ? bad : cast<uint8_t>(1),
                                  first ? cast<uint8_t>(1) : bad); }
      catch (const std::invalid_argument &) { threw = true; }
      assert(threw); ++rejected;
    }
  }
  for (double bad : {-1., 256., .5, 254.5,
                     std::numeric_limits<double>::infinity(),
                     -std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()}) {
    bool threw = false;
    try { (void)fc::cutoff_byte(bad); }
    catch (const std::invalid_argument &) { threw = true; }
    assert(threw); ++rejected;
  }
  assert(fc::cutoff_byte(-0.) == 0 && fc::cutoff_byte(255.) == 255);
  return rejected;
}

// Independent transcription of op2's unsigned PMINUB/PCMPEQB branch.
static uint8_t reference(uint8_t a, uint8_t b) {
  return std::min(a, b) == b ? uint8_t(0xff) : uint8_t(0);
}

static void contract(const Halide::Target &target, bool gpu) {
  using namespace Halide;
  const int rejected = rejections();
  assert(rejected == 21);
  Buffer<uint8_t> gray(256, 256), cutoffs(256);
  for (int cutoff = 0; cutoff < 256; ++cutoff) {
    cutoffs(cutoff) = fc::cutoff_byte(static_cast<double>(cutoff));
    for (int value = 0; value < 256; ++value) gray(value, cutoff) = uint8_t(value);
  }
  Var x, y;
  const Expr compared = fc::compare_byte(gray(x, y), cutoffs(y));
  assert(compared.type() == UInt(8));
  Func output;
  output(x, y) = Tuple(compared,
      fc::compare_byte(gray(x, y), cast<uint8_t>(fc::cutoff_byte(0.))),
      fc::compare_byte(gray(x, y), cast<uint8_t>(fc::cutoff_byte(255.))));
  output.bound(x, 0, 256).bound(y, 0, 256);
  if (gpu) {
    Var bx, by, tx, ty;
    output.gpu_tile(x, y, bx, by, tx, ty, 16, 16, TailStrategy::GuardWithIf);
  } else output.vectorize(x, 16).parallel(y);
  output.compile_jit(target);
  Realization realized = output.realize({256, 256}, target);
  std::array<Buffer<uint8_t>, 3> out{realized[0], realized[1], realized[2]};
  for (auto &buffer : out) {
    buffer.copy_to_host();
    assert(buffer.dimensions() == 2 && buffer.width() == 256 && buffer.height() == 256);
  }
  size_t pairs = 0, endpoint_values = 0, nonbinary = 0, differences = 0;
  for (int b = 0; b < 256; ++b) for (int a = 0; a < 256; ++a) {
    differences += out[0](a, b) != reference(uint8_t(a), uint8_t(b));
    differences += out[1](a, b) != 255;
    differences += out[2](a, b) != (a == 255 ? 255 : 0);
    for (const auto &buffer : out) nonbinary += buffer(a, b) != 0 && buffer(a, b) != 255;
    ++pairs; endpoint_values += 2;
  }
  assert(out[0](0, 0) == 255 && out[0](255, 255) == 255);
  assert(out[0](128, 128) == 255 && out[0](127, 128) == 0);
  assert(out[0](129, 128) == 255);
  assert(pairs == 65536 && endpoint_values == 131072 && differences == 0 && nonbinary == 0);
  std::cout << "pairs=" << pairs << " endpoint_values=" << endpoint_values
            << " differences=" << differences << " nonbinary=" << nonbinary
            << " rejected_types=14 rejected_cutoffs=7 output_depth=UInt8 channels=1\n";
}

int main(int argc, char **argv) {
  try {
    const std::string backend = argc == 2 ? argv[1] : "cpu";
    if (argc > 2 || (backend != "cpu" && backend != "cuda" && backend != "opencl"))
      throw std::invalid_argument("usage: pm_face_highlight_compare_contract [cpu|cuda|opencl]");
    auto target = Halide::get_host_target().with_feature(Halide::Target::StrictFloat);
    if (backend == "cuda") {
      target.set_feature(Halide::Target::CUDA);
      target.set_feature(Halide::Target::CUDACapability86);
    } else if (backend == "opencl") target.set_feature(Halide::Target::OpenCL);
    contract(target, backend != "cpu");
    std::cout << backend << " FACE_HIGHLIGHT_COMPARE_CONTRACT_PASS (supplied GrayU8 only)\n";
    return 0;
  } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
