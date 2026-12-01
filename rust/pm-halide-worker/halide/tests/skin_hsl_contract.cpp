#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../generator/graph/skin_hsl.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace sh = pixelmaster::graph::skin_hsl;
using Triple = std::array<float, 3>;
using Tables = std::array<std::array<float, 74>, 3>;
constexpr double Bound = 5e-5;
constexpr int Profiles = 4;

// Independent scalar branch oracle; its reverse conversion uses generic sectors.
static Triple to_reference(const Triple &rgb) {
  float hi = rgb[0], lo = rgb[0];
  for (float v : rgb) { hi = std::max(hi, v); lo = std::min(lo, v); }
  if (hi == lo) return {0.f, hi, lo};
  int sector = 0;
  while (rgb[sector] != hi) ++sector;
  const float delta = hi - lo;
  const float numerator = rgb[(sector + 1) % 3] - rgb[(sector + 2) % 3];
  float hue = numerator / delta;
  hue = hue + float(2 * sector);
  if (hue < 0.f) hue += 6.f;
  return {hue, hi, lo};
}

static Triple from_reference(const Triple &hmm) {
  const float h = hmm[0] == 6.f ? 0.f : hmm[0];
  const int sector = int(h);
  const float fraction = h - float(sector), delta = hmm[1] - hmm[2];
  const float up = hmm[2] + fraction * delta;
  const float down = hmm[1] - fraction * delta;
  const float hi = hmm[1], lo = hmm[2];
  switch (sector) {
    case 0: return {hi, up, lo};
    case 1: return {down, hi, lo};
    case 2: return {lo, hi, up};
    case 3: return {lo, down, hi};
    case 4: return {up, lo, hi};
    default: return {hi, lo, down};
  }
}

static float interpolate(const std::array<float, 74> &table, float hue) {
  const float scaled = hue * 12.f;
  const int index = int(scaled);
  assert(index >= 0 && index <= 72 && index + 1 <= 73);
  const float fraction = scaled - float(index);
  const float delta = table[index + 1] - table[index];
  const float part = fraction * delta;
  return table[index] + part;
}

static Triple tune_reference(Triple hmm, const Tables &tables) {
  const float diff = hmm[1] - hmm[2];
  if (diff == 0.f) return hmm;
  const float hue = interpolate(tables[0], hmm[0]);
  float light = interpolate(tables[2], hmm[0]);
  if (light != 0.f) {
    const float a = 2.f - diff;
    const float b = a * diff;
    const float c = 2.f - b;
    const float biquadratic = b * c;
    const float tail = 2.f - biquadratic;
    const float weight = biquadratic * tail;
    light = light * weight;
    for (int channel : {2, 1}) {
      for (int repeat = 0; repeat < 2; ++repeat) {
        const float complement = 1.f - hmm[channel];
        const float product = complement * light;
        const float factor = product + 1.f;
        hmm[channel] = hmm[channel] * factor;
      }
    }
  }
  const float sat = interpolate(tables[1], hmm[0]);
  if (sat > 0.f) {
    assert(hmm[1] != 0.f);
    const float delta = hmm[1] - hmm[2];
    const float satur = delta / hmm[1];
    const float scaled = hmm[1] * 16.f;
    const float mult = std::min(scaled, 1.f);
    const float complement = 1.f - hmm[2];
    const float mapped = sat * 0.83333331f;
    const float a = complement * mapped;
    const float tail = 2.f - mult;
    const float weight = tail * mult;
    const float b = a * weight;
    const float remaining = 1.f - satur;
    const float c = b * remaining;
    const float k = 1.f - c;
    assert(std::isfinite(k) && k != 0.f);
    const float ratio = satur / k;
    const float amount = ratio * hmm[1];
    hmm[2] = hmm[1] - amount;
  } else {
    const float sum = hmm[2] + hmm[1];
    const float avg = sum * .5f;
    for (int channel : {2, 1}) {
      const float offset = hmm[channel] - avg;
      const float amount = offset * sat;
      hmm[channel] = hmm[channel] + amount;
    }
  }
  hmm[0] = hue;
  for (float v : hmm) assert(std::isfinite(v));
  return hmm;
}

static std::array<Tables, Profiles> table_fixtures() {
  std::array<Tables, Profiles> all{};
  for (int p = 0; p < Profiles; ++p) for (int i = 0; i < 74; ++i) {
    all[p][0][i] = float((i * 17 + 11) % 73) / 12.f;
    all[p][1][i] = p == 0 ? .625f : p == 1 ? -.75f :
                      p == 2 ? float(i % 7 - 3) / 4.f : 0.f;
    all[p][2][i] = p == 0 ? 0.f : p == 1 ? .5f :
                      p == 2 ? -.375f : float(i % 9 - 4) / 8.f;
  }
  return all;
}

struct Sample { Triple rgb, hmm; };
static std::vector<Sample> fixtures() {
  std::vector<Sample> rows;
  uint32_t state = 0x94A97u;
  auto random = [&]() {
    state = state * 1664525u + 1013904223u;
    return float(state >> 8) / 16777215.f;
  };
  for (int i = 0; i < 4096; ++i) {
    Triple rgb{random(), random(), random()};
    const float a = random(), b = random();
    rows.push_back({rgb, {random() * 6.f, std::max(a, b), std::min(a, b)}});
  }
  // All RGB orderings, ties, grays and endpoints, paired with every hue sector.
  for (float r : {0.f, .25f, .5f, 1.f})
    for (float g : {0.f, .25f, .5f, 1.f})
      for (float b : {0.f, .25f, .5f, 1.f})
        for (int h = 0; h <= 6; ++h)
          rows.push_back({{r, g, b}, {float(h), std::max({r, g, b}), std::min({r, g, b})}});
  // Boundaries and neighbors cover n=0..72 and the required terminal lookup bin 73.
  for (int bin = 0; bin <= 72; ++bin) {
    const float h = float(bin) / 12.f;
    for (float neighbor : {std::nextafter(h, 0.f), h, std::nextafter(h, 6.f)})
      for (const auto &range : {std::array<float, 2>{1.f, 0.f},
                                 std::array<float, 2>{.75f, .25f},
                                 std::array<float, 2>{.5f, .5f},
                                 std::array<float, 2>{0.f, 0.f},
                                 std::array<float, 2>{1.f, 1.f},
                                 std::array<float, 2>{1.f / 16.f, 1.f / 32.f}})
        rows.push_back({{.8f, .3f, .1f}, {neighbor, range[0], range[1]}});
  }
  return rows;
}

static int type_rejections(int &attempts) {
  using namespace Halide;
  Var x, y;
  std::array<Func, 3> maps;
  for (auto &map : maps) map(x) = .5f;
  const Expr bad[]{Expr(), Expr(1), cast<uint8_t>(1), cast<double>(1.f),
                   Internal::Broadcast::make(Expr(1.f), 2)};
  int rejected = 0;
  for (const Expr &v : bad) for (int c = 0; c < 3; ++c) for (int api = 0; api < 3; ++api) {
    sh::RGB input{.2f, .8f, .1f};
    input[c] = v;
    ++attempts;
    try {
      if (api == 0) (void)sh::to_hue_max_min(input);
      else if (api == 1) (void)sh::from_hue_max_min(input);
      else (void)sh::tune_hue_max_min(input, maps);
    } catch (const std::invalid_argument &) { ++rejected; }
  }
  std::array<Func, 6> invalid;
  invalid[1]() = .5f;
  invalid[2](x, y) = .5f;
  invalid[3](x) = Tuple(.5f, .25f);
  invalid[4](x) = 1;
  invalid[5](x) = cast<double>(.5f);
  for (const auto &bad_map : invalid) for (int c = 0; c < 3; ++c) {
    auto wrong = maps;
    wrong[c] = bad_map;
    ++attempts;
    try { (void)sh::tune_hue_max_min({.2f, .8f, .1f}, wrong); }
    catch (const std::invalid_argument &) { ++rejected; }
  }
  return rejected;
}

static int contract(const Halide::Target &target, const std::string &backend) {
  using namespace Halide;
  assert(target.has_feature(Target::StrictFloat));
  int attempts = 0;
  const int rejected = type_rejections(attempts);
  const auto rows = fixtures();
  const auto tables = table_fixtures();
  const int count = int(rows.size());
  Buffer<float> input(count, 6);
  for (int i = 0; i < count; ++i) for (int c = 0; c < 3; ++c) {
    input(i, c) = rows[i].rgb[c];
    input(i, c + 3) = rows[i].hmm[c];
  }
  Var x, n;
  const sh::RGB rgb{input(x, 0), input(x, 1), input(x, 2)};
  const sh::HueMaxMin hmm{input(x, 3), input(x, 4), input(x, 5)};
  std::vector<Expr> values;
  for (const auto &triple : {sh::to_hue_max_min(rgb), sh::from_hue_max_min(hmm)})
    for (const auto &v : triple) values.push_back(v);
  std::array<std::array<Buffer<float>, 3>, Profiles> storage;
  for (int p = 0; p < Profiles; ++p) {
    std::array<Func, 3> maps;
    for (int m = 0; m < 3; ++m) {
      storage[p][m] = Buffer<float>(74);
      for (int i = 0; i < 74; ++i) storage[p][m](i) = tables[p][m][i];
      maps[m](n) = storage[p][m](n);
    }
    for (const auto &v : sh::tune_hue_max_min(hmm, maps)) values.push_back(v);
  }
  for (const Expr &v : values) assert(v.defined() && v.type() == Float(32));
  Func output;
  output(x) = Tuple(values);
  output.bound(x, 0, count);
  if (backend == "cpu") output.vectorize(x, 8, TailStrategy::GuardWithIf);
  else {
    Var block, thread;
    output.gpu_tile(x, block, thread, 128, TailStrategy::GuardWithIf);
  }
  output.compile_jit(target);
  Realization realized = output.realize({count}, target);
  std::vector<Buffer<float>> out;
  for (size_t i = 0; i < values.size(); ++i) {
    out.push_back(realized[i]);
    out.back().copy_to_host();
  }
  size_t failures = rejected != attempts || attempts != 63;
  std::array<double, 3> worst{};
  std::array<size_t, 3> comparisons{};
  size_t gray_identity = 0, positive_sat = 0, negative_sat = 0, light_zero = 0, light_nonzero = 0;
  std::array<bool, 74> bins{};
  auto check = [&](bool ok) { failures += !ok; };
  auto compare = [&](int api, int component, int row, float expected) {
    const float got = out[component](row);
    const double error = std::abs(double(got) - double(expected));
    const bool ok = std::isfinite(got) && error <= Bound;
    if (!ok && failures < 8)
      std::cerr << "api=" << api << " row=" << row << " got=" << got << " expected=" << expected << '\n';
    check(ok);
    worst[api] = std::max(worst[api], error);
    ++comparisons[api];
  };
  for (int i = 0; i < count; ++i) {
    const auto a = to_reference(rows[i].rgb), b = from_reference(rows[i].hmm);
    for (int c = 0; c < 3; ++c) { compare(0, c, i, a[c]); compare(1, 3 + c, i, b[c]); }
    for (int p = 0; p < Profiles; ++p) {
      const auto expected = tune_reference(rows[i].hmm, tables[p]);
      const bool gray = rows[i].hmm[1] == rows[i].hmm[2];
      if (!gray) {
        const int index = int(rows[i].hmm[0] * 12.f);
        bins[index] = bins[index + 1] = true;
        const float sat = interpolate(tables[p][1], rows[i].hmm[0]);
        const float light = interpolate(tables[p][2], rows[i].hmm[0]);
        positive_sat += sat > 0.f;
        negative_sat += sat < 0.f;
        light_zero += light == 0.f;
        light_nonzero += light != 0.f;
      }
      for (int c = 0; c < 3; ++c) {
        compare(2, 6 + 3 * p + c, i, expected[c]);
        if (gray) { check(out[6 + 3 * p + c](i) == rows[i].hmm[c]); ++gray_identity; }
      }
    }
  }
  const size_t table_bins = std::count(bins.begin(), bins.end(), true);
  check(table_bins == 74 && gray_identity > 0 && positive_sat > 0 && negative_sat > 0 &&
        light_zero > 0 && light_nonzero > 0);
  // Actual candidate witnesses: .8/.3/.1 has max=.8,min=.1, not S=.777...,L=.45.
  size_t not_standard_hsl_witnesses = 0;
  for (int i = 0; i < count; ++i) if (rows[i].rgb == Triple{.8f, .3f, .1f}) {
    check(std::abs(out[1](i) - .8f) <= Bound && std::abs(out[2](i) - .1f) <= Bound);
    check(std::abs(out[1](i) - (7.f / 9.f)) > 1e-3f && std::abs(out[2](i) - .45f) > .1f);
    ++not_standard_hsl_witnesses;
  }
  check(not_standard_hsl_witnesses > 0);
  std::cout << std::setprecision(17)
            << "{\"backend\":\"" << backend << "\",\"fixtures\":" << count
            << ",\"comparisons_per_api\":[" << comparisons[0] << ',' << comparisons[1] << ',' << comparisons[2]
            << "],\"max_abs_error_per_api\":[" << worst[0] << ',' << worst[1] << ',' << worst[2]
            << "],\"bound\":" << Bound << ",\"type_map_rejections\":" << rejected
            << ",\"rejection_attempts\":" << attempts << ",\"table_bins\":" << table_bins
            << ",\"gray_identity_checks\":" << gray_identity << ",\"positive_sat\":" << positive_sat
            << ",\"negative_sat\":" << negative_sat << ",\"light_zero\":" << light_zero
            << ",\"light_nonzero\":" << light_nonzero
            << ",\"not_standard_hsl_witnesses\":" << not_standard_hsl_witnesses
            << ",\"failures\":" << failures << "}\n";
  return failures ? 1 : 0;
}

int main(int argc, char **argv) {
  try {
    const std::string backend = argc == 2 ? argv[1] : "cpu";
    if (argc > 2 || (backend != "cpu" && backend != "cuda" && backend != "opencl"))
      throw std::invalid_argument("usage: pm_skin_hsl_contract [cpu|cuda|opencl]");
    auto target = Halide::get_host_target().with_feature(Halide::Target::StrictFloat);
    if (backend == "cuda") {
      target.set_feature(Halide::Target::CUDA);
      target.set_feature(Halide::Target::CUDACapability86);
    } else if (backend == "opencl") target.set_feature(Halide::Target::OpenCL);
    return contract(target, backend);
  } catch (const Halide::Error &error) { std::cerr << error.what() << '\n'; return 1; }
    catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
