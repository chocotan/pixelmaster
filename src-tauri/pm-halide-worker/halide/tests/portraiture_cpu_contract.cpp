#include "../generator/graph/portraiture_cpu.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

void require(bool condition, const char *message) {
  if (!condition) {
    std::fprintf(stderr, "portraiture_cpu contract: %s\n", message);
    std::exit(1);
  }
}

int host_r(int q) { return (q >> 2) + ((~q & 3) == 0); }
int host_average(int sum, int count) { return host_r((sum << 2) / count); }

pixelmaster::graph::portraiture_cpu::detail::LutSet test_luts() {
  using namespace pixelmaster::graph::portraiture_cpu::detail;
  LutSet luts;
  luts.chroma_strength = 128;
  for (int level = 0; level < 7; ++level) {
    luts.strength[level] = 128;
    luts.mode[level] = 0;
    luts.luma[level].fill(64);
    luts.chroma[level].fill(64);
  }
  return luts;
}

void primitive_tests() {
  using namespace pixelmaster::graph::portraiture_cpu;
  using namespace pixelmaster::graph::portraiture_cpu::detail;
  Var x, y;
  Func rounding;
  rounding(x) = R(x - 32);
  Buffer<int32_t> rounded = rounding.realize({65});
  for (int q = -32; q <= 32; ++q) {
    require(rounded(q + 32) == host_r(q), "R(q) mismatch including negatives");
  }

  std::puts("portraiture_cpu: R assertions done");
  Plane constant{Func(), 8, 6};
  constant.f(x, y) = cast<int16_t>(37);
  Plane reduced = downsample(constant);
  Buffer<int16_t> small = reduced.f.realize({4, 3});
  for (int yy = 0; yy < 3; ++yy) {
    for (int xx = 0; xx < 4; ++xx) {
      require(small(xx, yy) == 37, "constant 2x2/2x3/3x2/3x3 downsample");
    }
  }

  std::puts("portraiture_cpu: constant downsample done");
  Buffer<int16_t> odd_pixels(5, 3);
  for (int yy = 0; yy < 3; ++yy) {
    for (int xx = 0; xx < 5; ++xx) {
      odd_pixels(xx, yy) = static_cast<int16_t>(1 + xx + 10 * yy);
    }
  }
  ImageParam odd_input(Int(16), 2);
  odd_input.set(odd_pixels);
  Plane odd_plane{odd_input, 5, 3};
  Plane odd_reduced = downsample(odd_plane);
  Buffer<int16_t> odd_out = odd_reduced.f.realize({3, 2});
  auto odd_at = [&](int xx, int yy) -> int {
    int row = yy + (xx >= 5);
    int column = xx >= 5 ? 0 : xx;
    return row >= 3 ? odd_pixels(4, 2) : odd_pixels(column, row);
  };
  for (int yy = 0; yy < 2; ++yy) {
    for (int xx = 0; xx < 3; ++xx) {
      int sum;
      if (xx == 0 && yy == 0) {
        sum = odd_at(0, 0) + odd_at(1, 0) + odd_at(0, 1) + odd_at(1, 1);
      } else if (yy == 0) {
        sum = 0;
        for (int dy = 0; dy <= 1; ++dy)
          for (int dx = -1; dx <= 1; ++dx) sum += odd_at(2 * xx + dx, dy);
        sum = 1020 * sum / 1530;
      } else if (xx == 0) {
        sum = 0;
        for (int dy = -1; dy <= 1; ++dy)
          for (int dx = 0; dx <= 1; ++dx) sum += odd_at(dx, 2 * yy + dy);
        sum = 1020 * sum / 1530;
      } else {
        sum = 0;
        for (int dy = -1; dy <= 1; ++dy)
          for (int dx = -1; dx <= 1; ++dx) sum += odd_at(2 * xx + dx, 2 * yy + dy);
        sum = 1020 * sum / 2295;
      }
      require(odd_out(xx, yy) == host_r(sum),
              "odd non-uniform downsample without div/mod");
    }
  }

  std::puts("portraiture_cpu: odd downsample done");
  Plane mask{Func(), 5, 5};
  mask.f(x, y) = cast<uint8_t>(select(
      x == 2 && y == 2, 3,
      select((x == 1 && y == 2) || (x == 3 && y == 2), 2, 0)));
  Plane refined = refine(mask, 2, 1, 2);
  Buffer<uint8_t> refined_out = refined.f.realize({5, 5});
  require(refined_out(2, 2) == 1, "5x5 count=3 must apply center-2");
  require(refined_out(0, 0) == 0, "refine border remains source");
  Plane chroma_refined = refine(mask, 1, 0, 1);
  Buffer<uint8_t> chroma_out = chroma_refined.f.realize({5, 5});
  require(chroma_out(2, 2) == 1, "3x3 count>1 must apply center-2");
  require(chroma_out(1, 2) == 2,
          "chroma Refine keeps the same two-pixel border as luma");

  Func directional;
  directional(x) = direction_f(120, x);
  Buffer<int32_t> directional_out = directional.realize({6});
  const int expected[6] = {120, 15, 60, 90, 120, 120};
  for (int q = 0; q < 6; ++q) {
    require(directional_out(q) == expected[q],
            "direction_f table, especially q=4 identity");
  }
  Func directional_negative;
  directional_negative(x) = direction_f(-121, x);
  Buffer<int32_t> negative_out = directional_negative.realize({6});
  const int expected_negative[6] = {-121, -16, -61, -90, -121, -121};
  for (int q = 0; q < 6; ++q) {
    require(negative_out(q) == expected_negative[q],
            "direction_f must preserve negative arithmetic shifts");
  }

  Plane asymmetric{Func(), 4, 4};
  asymmetric.f(x, y) = cast<int16_t>(x + 10 * y);
  Func guided;
  guided(x, y) = half_guide(asymmetric, x, y);
  Buffer<int32_t> guided_out = guided.realize({4, 4});
  for (int yy = 0; yy < 4; ++yy) {
    for (int xx = 0; xx < 4; ++xx) {
      int expected = (xx & ~1) + 10 * (yy >> 1);
      if (guided_out(xx, yy) != expected) {
        std::fprintf(stderr, "half_guide(%d,%d)=%d, expected %d\n", xx, yy,
                     guided_out(xx, yy), expected);
        require(false, "non-symmetric half-resolution guide coordinates");
      }
    }
  }

  std::puts("portraiture_cpu: refine/direction/guide assertions done");
  LutSet luts = test_luts();
  luts.strength[4] = 64;
  luts.strength[6] = 64;
  std::puts("portraiture_cpu: direction_f done");
  Func level4, level6;
  level4(x) = apply_luma_strength(1000, 900, 4, luts);
  level6(x) = apply_luma_strength(1000, 900, 6, luts);
  Buffer<int32_t> level4_out = level4.realize({1});
  Buffer<int32_t> level6_out = level6.realize({1});
  require(level4_out(0) == 900, "level4 must return mean directly");
  require(level6_out(0) == 950, "level6 uses fixed-point strength mix");

  Func shift0, shift1;
  Expr sample = select(x == 0, 0, select(x == 1, 0x800, 0x1000));
  shift0(x) = upsample_luma_strength(sample, 0, luts);
  shift1(x) = upsample_luma_strength(sample, 1, luts);
  Buffer<int32_t> shift0_out = shift0.realize({3});
  Buffer<int32_t> shift1_out = shift1.realize({3});
  require(shift0_out(0) == 2 && shift0_out(1) == 128 && shift0_out(2) == 128,
          "UpSample level0 dark/bin1/bin2 strengths");
  require(shift1_out(0) == 4 && shift1_out(1) == 128 && shift1_out(2) == 128,
          "UpSample level1 shift-count machine semantics");

  std::puts("portraiture_cpu: strength done");
  Plane source{Func(), 5, 5}, active{Func(), 5, 5}, direction{Func(), 5, 5},
      fallback{Func(), 5, 5};
  source.f(x, y) = cast<int16_t>(10);
  active.f(x, y) = cast<uint8_t>(0);
  direction.f(x, y) = cast<uint8_t>(1);
  fallback.f(x, y) = cast<int16_t>(777);
  Plane inactive = cal_dir_luma(source, direction, active, source, 4, false,
                                luts, &fallback);
  Buffer<int16_t> inactive_out = inactive.f.realize({5, 5});
  require(inactive_out(2, 2) == 777,
          "Top inactive luma must preserve first-pass destination");

  std::puts("portraiture_cpu: strength/fallback assertions done");
  std::puts("portraiture_cpu: inactive fallback done");
  Buffer<int16_t> pixels(7, 7);
  pixels.fill(100);
  const int dx[16] = {-1, 1, -1, 1, -1, 1, 0, 0,
                      -1, 1, -1, 1, -1, 0, -1, 0};
  const int dy[16] = {-1, 1, 1, -1, 0, 0, -1, 1,
                      -1, 0, 0, -1, -1, 1, 1, -1};
  for (int i = 0; i < 16; ++i) {
    pixels(3 + dx[i], 3 + dy[i]) =
        static_cast<int16_t>(100 + 3 * i + dx[i] + 2 * dy[i]);
  }
  ImageParam pixel_input(Int(16), 2);
  pixel_input.set(pixels);
  Plane chroma_source{pixel_input, 7, 7}, guide{Func(), 7, 7},
      chroma_direction{Func(), 7, 7}, activity_mask{Func(), 7, 7},
      plane_mask{Func(), 7, 7};
  guide.f(x, y) = cast<int16_t>(0);
  activity_mask.f(x, y) = cast<uint8_t>(1);
  plane_mask.f(x, y) = cast<uint8_t>(1);
  Param<int32_t> selected_direction;
  chroma_direction.f(x, y) = cast<uint8_t>(selected_direction);
  Func filtered;
  filtered(x, y) = chroma_filter(guide, chroma_source, &chroma_direction,
                                 &activity_mask, &plane_mask, 1, luts, x, y);
  for (int d = 1; d <= 8; ++d) {
    std::printf("portraiture_cpu: chroma direction %d\n", d);
    selected_direction.set(d);
    Buffer<int32_t> value = filtered.realize({7, 7});
    int first = 2 * (d - 1), second = first + 1;
    int expected = host_average(
        100 + pixels(3 + dx[first], 3 + dy[first]) +
            pixels(3 + dx[second], 3 + dy[second]),
        3);
    if (value(3, 3) != expected) {
      std::fprintf(stderr, "chroma direction %d produced %d, expected %d\n", d,
                   value(3, 3), expected);
      require(false, "chroma direction must select exactly one helper pair");
    }
  }
}

void pipeline_test() {
  using namespace pixelmaster::graph::portraiture_cpu;
  constexpr int W = 51, H = 51;
  Buffer<uint8_t> source(W, H, 3);
  Buffer<float> coverage(W, H);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      for (int c = 0; c < 3; ++c) {
        source(x, y, c) = static_cast<uint8_t>(
            (x * 3 + y * 5 + c * 47 + ((x + y) & 1) * 11) & 0xff);
      }
    }
  }
  coverage.fill(1.0f);

  ImageParam input(UInt(8), 3), skin(Float(32), 2);
  Param<int32_t> width, height, u0, u1, u2, lut_scale, class_override;
  std::puts("portraiture_cpu: constructing five-level pipeline");
  Result result = process(input, width, height, u0, u1, u2, lut_scale,
                          class_override, skin);
  require(!result.stages.empty(), "dependency-ordered stages must be exposed");
  std::printf("portraiture_cpu: scheduling %zu stages\n", result.stages.size());
  for (size_t i = 0; i < result.stages.size(); ++i) {
    std::printf("  stage %zu: %s\n", i, result.stages[i].name().c_str());
    result.stages[i].compute_root();
  }
  input.set(source);
  skin.set(coverage);
  width.set(W);
  height.set(H);
  u0.set(0);
  u1.set(0);
  u2.set(0);
  lut_scale.set(1);
  class_override.set(0);
  std::puts("portraiture_cpu: compile_jit begin");
  result.rgb.compile_jit(get_host_target());
  std::puts("portraiture_cpu: compile_jit done; first realize");
  Buffer<uint8_t> first = result.rgb.realize({W, H, 3});
  std::puts("portraiture_cpu: second realize");
  Buffer<uint8_t> second = result.rgb.realize({W, H, 3});
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      for (int c = 0; c < 3; ++c) {
        require(first(x, y, c) == second(x, y, c),
                "full pipeline must be deterministic");
      }
    }
  }

  coverage.fill(0.0f);
  skin.set(coverage);
  std::puts("portraiture_cpu: zero-coverage realize");
  Buffer<uint8_t> identity = result.rgb.realize({W, H, 3});
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      for (int c = 0; c < 3; ++c) {
        require(identity(x, y, c) == source(x, y, c),
                "zero external coverage must preserve source");
      }
    }
  }
}

} // namespace

int main() {
  try {
    std::puts("portraiture_cpu: primitive tests begin");
    primitive_tests();
    std::puts("portraiture_cpu: primitive tests done");
    pipeline_test();
    std::puts("portraiture_cpu primitive and five-level JIT contracts passed");
    return 0;
  } catch (const Halide::RuntimeError &error) {
    std::fprintf(stderr, "portraiture_cpu runtime error: %s\n", error.what());
    return 3;
  } catch (const Halide::CompileError &error) {
    std::fprintf(stderr, "portraiture_cpu compile error: %s\n", error.what());
    return 2;
  } catch (const Halide::InternalError &error) {
    std::fprintf(stderr, "portraiture_cpu internal error: %s\n", error.what());
    return 2;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "portraiture_cpu exception: %s\n", error.what());
    return 2;
  }
}
