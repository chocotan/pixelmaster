#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../generator/graph/face_highlight_histogram.h"
#include <array>
#include <cassert>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>

namespace fh = pixelmaster::graph::face_highlight_histogram;
using namespace Halide;

static uint32_t bits(float value) {
  uint32_t result;
  std::memcpy(&result, &value, sizeof(result));
  return result;
}

static int reject_contracts() {
  Var x, y, z;
  Func valid, undefined, one, three, tuple, floating, signed_byte, wide;
  valid(x, y) = cast<uint8_t>(x + y);
  one(x) = cast<uint8_t>(x);
  three(x, y, z) = cast<uint8_t>(x + y + z);
  tuple(x, y) = Tuple(cast<uint8_t>(x), cast<uint8_t>(y));
  floating(x, y) = cast<float>(x);
  signed_byte(x, y) = cast<int8_t>(x);
  wide(x, y) = cast<uint16_t>(x);
  int rejected = 0;
  for (const Func &bad : {undefined, one, three, tuple, floating, signed_byte, wide}) {
    for (bool first : {false, true}) {
      bool threw = false;
      try { (void)fh::histogram(first ? bad : valid, first ? valid : bad, 1, 1); }
      catch (const std::invalid_argument &) { threw = true; }
      assert(threw); ++rejected;
    }
  }
  constexpr int32_t maximum = std::numeric_limits<int32_t>::max();
  for (const auto shape : {std::array<int32_t,2>{0,1}, {1,0}, {-1,1}, {1,-1},
                           {1001,1000}, {1000001,1}, {maximum,maximum}, {maximum,2}}) {
    bool threw = false;
    try { (void)fh::histogram(valid, valid, shape[0], shape[1]); }
    catch (const std::invalid_argument &) { threw = true; }
    assert(threw); ++rejected;
  }
  assert(rejected == 22);
  return rejected;
}

struct Totals {
  uint64_t fixtures = 0, pixels = 0, count_comparisons = 0, float_bit_comparisons = 0;
  uint64_t selected = 0, fingerprint = 1469598103934665603ULL;
};

// Fixture-only scalar reference, using actual logical bounds and strides.
static std::array<int32_t, 256> reference(const Buffer<uint8_t> &gray,
                                         const Buffer<uint8_t> &mask,
                                         int width, int height, uint64_t &selected) {
  std::array<int32_t, 256> result{};
  selected = 0;
  for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
    if (mask(x, y) == 0) continue;
    ++result[gray(x, y)];
    ++selected;
  }
  return result;
}

class Fixture {
  int width, height;
  ImageParam gray{UInt(8), 2}, mask{UInt(8), 2};
  Pipeline pipeline;
  Target target;
public:
  Fixture(int w, int h, const Target &t, bool gpu) : width(w), height(h), target(t) {
    Var x, y;
    Func g, m;
    g(x, y) = gray(x, y); m(x, y) = mask(x, y);
    auto result = fh::histogram(g, m, width, height);
    assert(result.counts.types()[0] == Int(32));
    assert(result.bins.types()[0] == Float(32));
    Var bin = result.bins.args()[0];
    result.counts.compute_root();
    if (gpu) {
      Var block, thread;
      RVar linear, rb, rt;
      const auto rv = result.counts.rvars();
      assert(rv.size() == 2);
      result.counts.gpu_tile(bin, block, thread, 256);
      result.counts.update().atomic().fuse(rv[0], rv[1], linear)
          .gpu_tile(linear, rb, rt, 256, TailStrategy::GuardWithIf);
      result.bins.gpu_tile(bin, block, thread, 256);
    } else {
      result.counts.vectorize(bin, 16);
      // Integer atomics keep every addition exact regardless of row order.
      result.counts.update().atomic().parallel(result.counts.rvars()[1]);
      result.bins.vectorize(bin, 16);
    }
    pipeline = Pipeline({result.counts, result.bins});
    pipeline.compile_jit(target);
  }
  void check(Buffer<uint8_t> g, Buffer<uint8_t> m, Totals &totals,
             int mass_bin = -1, int mass_count = -1) {
    uint64_t selected = 0;
    const auto expected = reference(g, m, width, height, selected);
    if (mass_bin >= 0) assert(expected[mass_bin] == mass_count);
    gray.set(g); mask.set(m);
    Buffer<int32_t> counts(256);
    Buffer<float> bins(256);
    pipeline.realize(Realization({counts, bins}), target);
    counts.copy_to_host(); bins.copy_to_host();
    int64_t sum = 0;
    for (int i = 0; i < 256; ++i) {
      assert(counts(i) == expected[i]);
      assert(bits(bins(i)) == bits(static_cast<float>(expected[i])));
      assert(counts(i) >= 0 && counts(i) <= 1000000);
      assert(bins(i) == static_cast<float>(counts(i)));
      assert(bits(bins(i)) != bits(static_cast<float>(expected[i]) / (width * height)) ||
             expected[i] == 0 || width * height == 1);
      sum += counts(i);
      totals.fingerprint = (totals.fingerprint ^ bits(bins(i))) * 1099511628211ULL;
      ++totals.count_comparisons; ++totals.float_bit_comparisons;
    }
    assert(sum == static_cast<int64_t>(selected));
    totals.selected += selected;
    totals.pixels += uint64_t(width) * height;
    ++totals.fixtures;
  }
  void reject_small_mask(Buffer<uint8_t> g) {
    gray.set(g); mask.set(Buffer<uint8_t>(width-1, height));
    bool threw = false;
    try {
      Buffer<int32_t> counts(256); Buffer<float> bins(256);
      pipeline.realize(Realization({counts, bins}), target);
    } catch (const Halide::Error &) { threw = true; }
    assert(threw);
  }
};

static void contract(const Target &target, bool gpu) {
  const int rejected = reject_contracts();
  Totals totals;
  Buffer<uint8_t> witness(256, 256), witness_mask(256, 256);
  for (int y = 0; y < 256; ++y) for (int x = 0; x < 256; ++x) {
    witness(x, y) = uint8_t(x); witness_mask(x, y) = uint8_t(y);
  }
  Fixture all_pairs(256, 256, target, gpu);
  all_pairs.check(witness, witness_mask, totals, 128, 255);
  witness_mask.fill(0);
  all_pairs.check(witness, witness_mask, totals, 128, 0);
  // Reuse the same compiled pipeline: clearing must occur on every realization.
  witness.fill(17); witness_mask.fill(2);
  all_pairs.check(witness, witness_mask, totals, 17, 65536);
  witness.fill(255); witness_mask.fill(128);
  all_pairs.check(witness, witness_mask, totals, 255, 65536);

  for (const auto shape : {std::array<int,2>{1,1}, {1,17}, {19,1}, {3,5}, {31,7}}) {
    const int w = shape[0], h = shape[1];
    Buffer<uint8_t> backing_g(w+9, h+4), backing_m(w+13, h+6);
    backing_g.fill(251); backing_m.fill(255);
    Buffer<uint8_t> g(backing_g.cropped(0, 3, w).cropped(1, 2, h));
    Buffer<uint8_t> m(backing_m.cropped(0, 5, w).cropped(1, 3, h));
    g.set_min(0,0); m.set_min(0,0);
    constexpr std::array<uint8_t,7> masks{0,1,2,127,128,254,255};
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
      g(x,y) = uint8_t(31*x+19*y); m(x,y) = masks[(x+3*y)%masks.size()];
    }
    Fixture fixture(w,h,target,gpu);
    fixture.check(g,m,totals);
  }

  Buffer<uint8_t> big(1000,1000), big_mask(1000,1000);
  Fixture million(1000,1000,target,gpu);
  big.fill(0); big_mask.fill(1);
  million.check(big,big_mask,totals,0,1000000);
  constexpr std::array<uint8_t,6> nonzero{1,2,127,128,254,255};
  big.fill(255);
  for (int y=0; y<1000; ++y) for (int x=0; x<1000; ++x)
    big_mask(x,y) = nonzero[(x+5*y)%nonzero.size()];
  million.check(big,big_mask,totals,255,1000000);
  big_mask.fill(0);
  million.check(big,big_mask,totals,255,0);
  big.fill(1); big_mask.fill(254);
  million.check(big,big_mask,totals,1,1000000);
  // Bounds checking rejects an input that cannot cover the declared logical domain.
  all_pairs.reject_small_mask(witness);
  assert(totals.fixtures == 13 && totals.count_comparisons == 13*256);
  assert(totals.float_bit_comparisons == totals.count_comparisons);
  std::cout << "{\"status\":\"PASS\",\"fixtures\":" << totals.fixtures
            << ",\"pixels\":" << totals.pixels
            << ",\"selected_mass\":" << totals.selected
            << ",\"count_comparisons\":" << totals.count_comparisons
            << ",\"float_bit_comparisons\":" << totals.float_bit_comparisons
            << ",\"differences\":0,\"rejected_api\":" << rejected
            << ",\"rejected_buffer_bounds\":1,\"fingerprint\":" << totals.fingerprint
            << ",\"counter_type\":\"Int32\",\"output_type\":\"Float32\","
               "\"normalization\":false,\"original_execution\":false,"
               "\"Windows_loaded_binding_observed\":false,\"whole_mask_qualified\":false}\n";
}

int main(int argc, char **argv) {
  try {
    const std::string backend = argc == 2 ? argv[1] : "cpu";
    if (argc > 2 || (backend != "cpu" && backend != "cuda" && backend != "opencl"))
      throw std::invalid_argument("usage: pm_face_highlight_histogram_contract [cpu|cuda|opencl]");
    auto target = get_host_target().with_feature(Target::StrictFloat);
    if (backend == "cuda") {
      target.set_feature(Target::CUDA); target.set_feature(Target::CUDACapability86);
    } else if (backend == "opencl") target.set_feature(Target::OpenCL);
    contract(target, backend != "cpu");
    return 0;
  } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
