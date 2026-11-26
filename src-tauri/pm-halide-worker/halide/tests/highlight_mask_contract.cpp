#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../generator/graph/highlight_mask.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace hm = pixelmaster::graph::highlight_mask;
using Halide::Buffer;
constexpr int Count = 4096 + 128;
constexpr double Bound = 5e-5;

static bool same_bits(float a, float b) {
  return std::memcmp(&a, &b, sizeof a) == 0;
}

static hm::RGBA invoke(const std::array<Halide::Expr, 20> &v) {
  return hm::apply_sampled({v[0], v[1], v[2], v[3]}, {v[4], v[5]},
      v[6], v[7], v[8], v[9], v[10], {v[11], v[12]}, {v[13], v[14]},
      {v[15], v[16]}, {v[17], v[18]}, v[19]);
}

// Separate scalar float stages retain dot/length then /distance, including two sqrts.
static float float_reference(const Buffer<float> &in, int i, float &exponent) {
  float factor = in(i, 6);
  if (in(i, 9) > .5f) {
    const float ax = in(i, 11) * in(i, 19), ay = in(i, 12);
    const float bx = in(i, 13) * in(i, 19), by = in(i, 14);
    const float cx = in(i, 4) * in(i, 19), cy = in(i, 5);
    const float dx = in(i, 15) * in(i, 19), dy = in(i, 16);
    const float ex = in(i, 17) * in(i, 19), ey = in(i, 18);
    const float bax = bx - ax, bay = by - ay, cax = cx - ax, cay = cy - ay;
    const float edx = ex - dx, edy = ey - dy, cdx = cx - dx, cdy = cy - dy;
    const float dotx = bax * cax, doty = bay * cay, dot = dotx + doty;
    const float xx = bax * bax, yy = bay * bay, squared = xx + yy;
    const float length = std::sqrt(squared);
    const float projection = dot / length;
    const float abx = ax - bx, aby = ay - by;
    const float rx = abx * abx, ry = aby * aby, rsquared = rx + ry;
    const float r = std::sqrt(rsquared);
    const float t = std::clamp(projection / r, 0.f, 1.f);
    const float dot1x = edx * cdx, dot1y = edy * cdy, dot1 = dot1x + dot1y;
    const float x1 = edx * edx, y1 = edy * edy, squared1 = x1 + y1;
    const float length1 = std::sqrt(squared1);
    const float projection1 = dot1 / length1;
    const float e_dx = ex - dx, e_dy = ey - dy;
    const float r1x = e_dx * e_dx, r1y = e_dy * e_dy, rsquared1 = r1x + r1y;
    const float r1 = std::sqrt(rsquared1);
    const float t1 = std::clamp(projection1 / r1, 0.f, 1.f);
    const float grad = std::max(t1, t);
    const float mask = in(i, 10) > .5f ? 1.f - grad : grad;
    factor = factor * mask;
  }
  const float red = in(i, 0) * .299f, green = in(i, 1) * .587f;
  const float rg = red + green, blue = in(i, 2) * .114f, lum = rg + blue;
  const float ten = factor * 10.f, scaled = ten * .693147f;
  const float delta = lum - in(i, 7), numerator = scaled * delta;
  const float width = in(i, 8) - in(i, 7);
  exponent = numerator / width;
  return std::max(1.f, std::exp(exponent));
}

// F64 oracle independently forms each original line projection; no squared-length rewrite.
static double double_reference(const Buffer<float> &in, int i) {
  double factor = in(i, 6);
  if (in(i, 9) > .5f) {
    const double aspect = in(i, 19);
    const std::array<double, 2> c{double(in(i, 4)) * aspect, in(i, 5)};
    double t[2];
    for (int n = 0; n < 2; ++n) {
      const int j = 11 + 4 * n;
      const std::array<double, 2> a{double(in(i, j)) * aspect, in(i, j + 1)};
      const std::array<double, 2> b{double(in(i, j + 2)) * aspect, in(i, j + 3)};
      const double x = b[0] - a[0], y = b[1] - a[1];
      const double dot = x * (c[0] - a[0]) + y * (c[1] - a[1]);
      const double projection = dot / std::sqrt(x * x + y * y);
      const double rx = n == 0 ? a[0] - b[0] : b[0] - a[0];
      const double ry = n == 0 ? a[1] - b[1] : b[1] - a[1];
      const double distance = std::sqrt(rx * rx + ry * ry);
      t[n] = std::clamp(projection / distance, 0., 1.);
    }
    const double grad = std::max(t[1], t[0]);
    factor *= in(i, 10) > .5f ? 1. - grad : grad;
  }
  const double lum = (double(in(i, 0)) * .299 + double(in(i, 1)) * .587)
                    + double(in(i, 2)) * .114;
  const double exponent = (((factor * 10.) * .693147) * (lum - in(i, 7))) /
                          (double(in(i, 8)) - in(i, 7));
  return std::max(1., std::exp(exponent));
}

static int types() {
  using namespace Halide;
  const Expr invalid[]{Expr(), cast<uint8_t>(1), Expr(1), cast<double>(1.f),
                       Internal::Broadcast::make(Expr(1.f), 2)};
  int rejected = 0;
  for (const Expr &bad : invalid) {
    for (int argument = 0; argument < 20; ++argument) {
      std::array<Expr, 20> v;
      v.fill(Expr(.5f));
      v[argument] = bad;
      try { (void)invoke(v); }
      catch (const std::invalid_argument &) { ++rejected; }
    }
  }
  return rejected;
}

static void fixtures(Buffer<float> &in) {
  uint32_t state = 0x100B99u;
  auto random = [&]() {
    state = state * 1664525u + 1013904223u;
    return float(state >> 8) / 16777216.f;
  };
  const float flags[]{.5f, std::nextafter(.5f, 0.f), std::nextafter(.5f, 1.f), 1.f};
  for (int i = 0; i < Count; ++i) {
    for (int a = 0; a < 20; ++a) in(i, a) = random();
    in(i, 3) = i % 4 == 0 ? -0.f : float(i % 37 - 18) / 7.f;
    in(i, 4) = random() * 2.f - .5f;
    in(i, 5) = random() * 2.f - .5f;
    in(i, 6) = random() * .8f - .4f;
    in(i, 7) = random() * .2f;
    in(i, 8) = in(i, 7) + 1.f;
    in(i, 9) = flags[i % 4]; in(i, 10) = flags[(i / 4) % 4];
    in(i, 11) = random() * .25f; in(i, 12) = random() * .25f;
    in(i, 13) = .75f + random() * .25f; in(i, 14) = random();
    in(i, 15) = random() * .25f; in(i, 16) = random() * .25f;
    in(i, 17) = random(); in(i, 18) = .75f + random() * .25f;
    in(i, 19) = .5f + random() * 2.f;
  }
  const float base[20]{.75f, .75f, .75f, 1.f, .25f, .75f, .4f, .2f, 1.f,
                       1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f};
  for (int j = 0; j < 128; ++j) {
    const int i = 4096 + j, group = j / 16, k = j % 16;
    for (int a = 0; a < 20; ++a) in(i, a) = base[a];
    if (group == 0) {
      in(i, 9) = flags[k % 4]; in(i, 10) = flags[k / 4];
    } else if (group == 1) {
      in(i, 4) = .125f; in(i, 5) = .75f;
      in(i, 10) = flags[k % 4];
    } else if (group == 2) {
      in(i, 9) = .5f;
      if (k % 2) {
        in(i, 4) = -2.f; in(i, 5) = 3.f; in(i, 10) = 1.f;
        in(i, 11) = -.5f; in(i, 14) = .5f; in(i, 19) = 2.5f;
      }
    } else if (group == 3) {
      in(i, 13) = 1.f; in(i, 14) = 1.f;
      in(i, 17) = 1.f; in(i, 18) = 1.f;
      in(i, 4) = .8f; in(i, 5) = .2f;
      in(i, 19) = k % 2 ? 2.f : .5f;
    } else if (group == 4) {
      in(i, 4) = k % 2 ? 2.f : -1.f;
      in(i, 5) = k % 2 ? 3.f : -2.f;
    } else if (group == 5) {
      in(i, 4) = k % 2 ? .8f : .2f;
      in(i, 5) = k % 2 ? .2f : .8f;
    } else if (group == 6) {
      const float lum[]{.1f, .2f, .6f, 1.f};
      for (int c = 0; c < 3; ++c) in(i, c) = lum[k % 4];
      in(i, 9) = 0.f;
    } else {
      const float alpha[]{0.f, -0.f, -4.f, .25f, 1.f, 2.f, 8.f, -1.f};
      in(i, 3) = alpha[k % 8];
    }
  }
}

static int contract(const Halide::Target &target, const std::string &backend) {
  using namespace Halide;
  assert(target.has_feature(Target::StrictFloat));
  const int rejected = types();
  Buffer<float> input(Count, 20);
  fixtures(input);
  Var x;
  std::array<Expr, 20> args;
  for (int a = 0; a < 20; ++a) args[a] = input(x, a);
  const auto result = invoke(args);
  std::vector<Expr> values(result.begin(), result.end());
  for (const Expr &value : result) assert(value.defined() && value.type() == Float(32));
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
  for (int c = 0; c < 4; ++c) {
    out.push_back(realized[c]); out.back().copy_to_host();
  }
  size_t failures = 0, zero_exact = 0, rgb_float = 0, rgb_double = 0;
  size_t flag_checks = 0, reverse_checks = 0, disabled_checks = 0, aspect_checks = 0;
  size_t clamp_checks = 0, max_checks = 0, threshold_checks = 0, alpha_checks = 0;
  size_t above_one = 0;
  double worst_float = 0., worst_double = 0.;
  auto check = [&](bool ok) { failures += !ok; };
  check(rejected == 100);
  for (int i = 0; i < Count; ++i) {
    float exponent;
    const float f = float_reference(input, i, exponent);
    const double d = double_reference(input, i);
    check(std::isfinite(exponent) && exponent >= -5.f && exponent <= 4.f);
    for (int n = 0; n < 2; ++n) {
      const int a = 11 + n * 4;
      const float dx = input(i, a + 2) * input(i, 19) - input(i, a) * input(i, 19);
      const float dy = input(i, a + 3) - input(i, a + 1);
      check(input(i, 19) > 0.f && std::isfinite(dx) && std::isfinite(dy) &&
            dx * dx + dy * dy > 0.f && input(i, 8) > input(i, 7));
    }
    for (int c = 0; c < 3; ++c) {
      const float got = out[c](i);
      const double ef = std::abs(double(got) - (c == 0 ? double(f) : 0.));
      const double ed = std::abs(double(got) - (c == 0 ? d : 0.));
      check(std::isfinite(got) && ef <= Bound && ed <= Bound);
      worst_float = std::max(worst_float, ef); worst_double = std::max(worst_double, ed);
      ++rgb_float; ++rgb_double;
    }
    for (int c = 1; c < 4; ++c) {
      const bool exact = same_bits(out[c](i), 0.f);
      check(exact); zero_exact += exact;
    }
    check(out[0](i) >= 1.f);
    above_one += out[0](i) > 1.f;
    if (i < 4096) continue;
    const int j = i - 4096, group = j / 16, k = j % 16;
    auto expected_red = [&](double factor, double lum) {
      return std::max(1., std::exp((((factor * 10.) * .693147) * (lum - .2)) / .8));
    };
    if (group == 0 || group == 1) {
      const double mask = input(i, 10) > .5f ? .25 : .75;
      const double factor = .4 * (input(i, 9) > .5f ? mask : 1.);
      check(std::abs(double(out[0](i)) - expected_red(factor, .75)) <= Bound);
      if (group == 0) ++flag_checks; else ++reverse_checks;
    } else if (group == 2 && k % 2) {
      check(same_bits(out[0](i), out[0](i - 1))); ++disabled_checks;
    } else if (group == 3 && k % 2) {
      check(out[0](i) > out[0](i - 1) + .1f); ++aspect_checks;
    } else if (group == 4) {
      const double expected = expected_red(k % 2 ? .4 : 0., .75);
      check(std::abs(double(out[0](i)) - expected) <= Bound); ++clamp_checks;
    } else if (group == 5) {
      check(std::abs(double(out[0](i)) - expected_red(.4 * .8, .75)) <= Bound);
      ++max_checks;
    } else if (group == 6) {
      check(std::abs(double(out[0](i)) - expected_red(.4, input(i, 0))) <= Bound);
      ++threshold_checks;
    } else if (group == 7 && k % 2) {
      check(same_bits(out[0](i), out[0](i - 1))); ++alpha_checks;
    }
  }
  check(above_one > 0);
  check(flag_checks == 16 && reverse_checks == 16 && disabled_checks == 8 &&
        aspect_checks == 8 && clamp_checks == 16 && max_checks == 16 &&
        threshold_checks == 16 && alpha_checks == 8);
  std::cout << std::setprecision(17)
            << "{\"backend\":\"" << backend << "\",\"fixtures\":" << Count
            << ",\"random_cases\":4096,\"witness_cases\":128,\"rgb_float_comparisons\":" << rgb_float
            << ",\"rgb_double_comparisons\":" << rgb_double
            << ",\"max_rgb_float_abs_error\":" << worst_float
            << ",\"max_rgb_double_abs_error\":" << worst_double
            << ",\"rgb_bound\":" << Bound << ",\"GBA_positive_zero_exact\":" << zero_exact
            << ",\"type_rejects\":" << rejected << ",\"flag_checks\":" << flag_checks
            << ",\"reverse_checks\":" << reverse_checks << ",\"disabled_independence_checks\":" << disabled_checks
            << ",\"aspect_checks\":" << aspect_checks << ",\"UV_clamp_checks\":" << clamp_checks
            << ",\"two_gradient_max_checks\":" << max_checks << ",\"threshold_checks\":" << threshold_checks
            << ",\"alpha_independence_checks\":" << alpha_checks << ",\"red_above_one\":" << above_one
            << ",\"failures\":" << failures << "}\n";
  return failures ? 1 : 0;
}

int main(int argc, char **argv) {
  try {
    const std::string backend = argc == 2 ? argv[1] : "cpu";
    if (argc > 2 || (backend != "cpu" && backend != "cuda" && backend != "opencl"))
      throw std::invalid_argument("usage: pm_highlight_mask_contract [cpu|cuda|opencl]");
    auto target = Halide::get_host_target().with_feature(Halide::Target::StrictFloat);
    if (backend == "cuda") {
      target.set_feature(Halide::Target::CUDA);
      target.set_feature(Halide::Target::CUDACapability86);
    } else if (backend == "opencl") target.set_feature(Halide::Target::OpenCL);
    return contract(target, backend);
  } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
