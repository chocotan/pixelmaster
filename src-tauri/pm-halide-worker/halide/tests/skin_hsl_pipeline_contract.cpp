#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../generator/graph/skin_hsl_pipeline.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace sp = pixelmaster::graph::skin_hsl_pipeline;
using Triple = std::array<float, 3>;
using Quad = std::array<float, 4>;
using Mat = std::array<float, 9>;
using Tables = std::array<std::array<float, 74>, 3>;
constexpr double Bound = 5e-5;
constexpr int Profiles = 3;

// Analytic, continuous fixture mappings only; these are NOT original gamma asset math.
static float gamma_reference(float x, int channel) {
  switch (channel) {
    case 0: return .02f + .96f * x;
    case 1: return x * x;
    case 2: return x * (.75f + .25f * x);
    default: return x * (.5f + .5f * x);
  }
}
static Halide::Expr gamma_fixture(Halide::Expr x, int channel) {
  using Halide::strict_float;
  switch (channel) {
    case 0: return strict_float(.02f + strict_float(.96f * x));
    case 1: return strict_float(x * x);
    case 2: return strict_float(x * strict_float(.75f + strict_float(.25f * x)));
    default: return strict_float(x * strict_float(.5f + strict_float(.5f * x)));
  }
}
static float clamp01(float v) { return std::clamp(v, 0.f, 1.f); }
static uint32_t bits(float v) { uint32_t u; std::memcpy(&u, &v, sizeof(u)); return u; }
static Triple multiply_reference(const Triple &v, const Mat &m) {
  Triple out{};
  for (int column = 0; column < 3; ++column)
    for (int row = 0; row < 3; ++row) out[column] += v[row] * m[column * 3 + row];
  return out;
}

// Independent generic channel sort; tie/gray branch behavior is checked separately below.
static Triple tone_reference(Triple v, int channel) {
  for (float &x : v) x = clamp01(x);
  std::array<int, 3> order{0, 1, 2};
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return v[a] > v[b]; });
  const float hi = v[order[0]], lo = v[order[2]];
  if (hi == lo) return {gamma_reference(v[0], channel), gamma_reference(v[1], channel),
                        gamma_reference(v[2], channel)};
  Triple out;
  out[order[0]] = gamma_reference(hi, channel);
  out[order[2]] = gamma_reference(lo, channel);
  out[order[1]] = out[order[2]] +
      ((out[order[0]] - out[order[2]]) * (v[order[1]] - lo) / (hi - lo));
  return out;
}
static Triple to_reference(const Triple &rgb) {
  const auto range = std::minmax_element(rgb.begin(), rgb.end());
  const float hi = *range.second, lo = *range.first;
  if (hi == lo) return {0.f, hi, lo};
  const int sector = int(std::find(rgb.begin(), rgb.end(), hi) - rgb.begin());
  float hue = (rgb[(sector + 1) % 3] - rgb[(sector + 2) % 3]) / (hi - lo);
  hue += float(2 * sector);
  if (hue < 0.f) hue += 6.f;
  return {hue, hi, lo};
}
static Triple from_reference(const Triple &hmm) {
  const float h = hmm[0] == 6.f ? 0.f : hmm[0];
  const int sector = int(h);
  const float fraction = h - float(sector), delta = hmm[1] - hmm[2];
  const float up = hmm[2] + fraction * delta, down = hmm[1] - fraction * delta;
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
  assert(index >= 0 && index <= 72);
  return table[index] + (scaled - float(index)) * (table[index + 1] - table[index]);
}
static size_t reference_extrema_outside_unit = 0;
static Triple tune_reference(Triple hmm, const Tables &tables) {
  const float diff = hmm[1] - hmm[2];
  if (diff == 0.f) return hmm;
  const float hue = interpolate(tables[0], hmm[0]);
  float light = interpolate(tables[2], hmm[0]);
  if (light != 0.f) {
    const float d = (2.f - diff) * diff, b = d * (2.f - d);
    light *= b * (2.f - b);
    for (int c : {1, 2}) for (int repeat = 0; repeat < 2; ++repeat)
      hmm[c] *= (1.f - hmm[c]) * light + 1.f;
  }
  const float sat = interpolate(tables[1], hmm[0]);
  if (sat > 0.f) {
    const float s = (hmm[1] - hmm[2]) / hmm[1], m = std::min(hmm[1] * 16.f, 1.f);
    const float k = 1.f - (1.f - hmm[2]) * (sat * .83333331f) * ((2.f - m) * m) * (1.f - s);
    assert(std::isfinite(k) && k != 0.f);
    hmm[2] = hmm[1] - s / k * hmm[1];
  } else {
    const float avg = (hmm[2] + hmm[1]) * .5f;
    for (int c : {1, 2}) hmm[c] += (hmm[c] - avg) * sat;
  }
  hmm[0] = hue;
  // The source clamps in the later Run stage, not after F32 median/tuner arithmetic.
  for (float value : hmm) assert(std::isfinite(value));
  assert(hmm[0] >= 0.f && hmm[0] <= 6.f && hmm[2] <= hmm[1]);
  reference_extrema_outside_unit += hmm[2] < 0.f || hmm[1] > 1.f;
  return hmm;
}
static Triple convert_reference(const Quad &source, const Mat &to, const Mat &from,
                                const Tables &tables) {
  Triple v;
  for (int c = 0; c < 3; ++c) v[c] = gamma_reference(source[c], 1);
  v = tone_reference(multiply_reference(v, to), 3);
  v = from_reference(tune_reference(to_reference(v), tables));
  v = multiply_reference(tone_reference(v, 2), from);
  for (float &x : v) x = gamma_reference(clamp01(x), 0);
  return v;
}

static const std::array<Mat, 3> To{{
  {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f},
  {.8f, .1f, .05f, .04f, .9f, .08f, .15f, .02f, .8f},
  {1.3f, -.2f, .1f, -.1f, 1.2f, .15f, .2f, -.1f, 1.1f}}};
static const std::array<Mat, 3> From{{
  {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f},
  {1.1f, -.08f, .03f, .06f, .95f, -.04f, -.12f, .1f, 1.15f},
  {1.2f, -.1f, -.1f, .1f, 1.1f, .2f, -.1f, .15f, 1.25f}}};
static std::array<Tables, Profiles> table_fixtures() {
  std::array<Tables, Profiles> result{};
  for (int p = 0; p < Profiles; ++p) for (int i = 0; i < 74; ++i) {
    result[p][0][i] = float(std::min(i, 72)) / 12.f;
    result[p][1][i] = p == 0 ? 0.f : p == 1 ? .45f : -.6f;
    result[p][2][i] = p == 0 ? 0.f : p == 1 ? -.2f : .3f;
  }
  return result;
}
struct Sample { Quad source; float mask, alpha; int matrix; };
static std::vector<Sample> fixtures() {
  std::vector<Sample> rows;
  uint32_t state = 0x99101u;
  auto random = [&]() { state = state * 1664525u + 1013904223u; return float(state >> 8) / 16777215.f; };
  for (int i = 0; i < 4096; ++i)
    rows.push_back({{random(), random(), random(), i % 2 ? -0.f : .7f},
                    .01f + 1.5f * random(), -1.f + 4.f * random(), i % 3});
  // Full Cartesian cube includes all six strict orders, all two-way ties and grays.
  for (float r : {-0.f, .25f, .5f, 1.f}) for (float g : {-0.f, .25f, .5f, 1.f})
    for (float b : {-0.f, .25f, .5f, 1.f}) for (int matrix = 0; matrix < 3; ++matrix)
      for (float mask : {-1.f, 0.f, std::nextafter(.001f, 0.f), .001f,
                          std::nextafter(.001f, 1.f), .4f, 1.f, 1.5f})
        for (float alpha : {-1.f, 0.f, 1.f, 3.f})
          rows.push_back({{r, g, b, rows.size() % 2 ? -0.f : 0.f}, mask, alpha, matrix});
  return rows;
}

static int type_rejections(int &attempts) {
  using namespace Halide;
  Var n, y;
  sp::RGBA source{.2f, .4f, .8f, .5f};
  sp::Matrix identity;
  for (int j = 0; j < 9; ++j) identity[j] = j % 4 == 0 ? 1.f : 0.f;
  sp::Maps maps;
  for (auto &m : maps) m(n) = .5f;
  const Expr bad[]{Expr(), Expr(1), cast<uint8_t>(1), cast<double>(1.f),
                   Internal::Broadcast::make(Expr(1.f), 2)};
  int rejected = 0;
  auto reject = [&](auto invoke) {
    ++attempts;
    try { invoke(); } catch (const std::invalid_argument &) { ++rejected; }
  };
  auto apply = [&](int api, const sp::RGBA &s, const sp::Matrix &to, const sp::Matrix &from,
                   const sp::Maps &m, Expr mask, Expr alpha, auto gamma) {
    if (api == 0) (void)sp::apply_sampled(s, to, from, m, mask, alpha, gamma);
    else (void)sp::apply_palette_sampled(s, to, from, m, mask, gamma);
  };
  for (const Expr &v : bad) {
    for (int api = 0; api < 2; ++api) {
      for (int c = 0; c < 4; ++c) {
        auto s = source; s[c] = v;
        reject([&] { apply(api, s, identity, identity, maps, .5f, 1.f, gamma_fixture); });
      }
      for (int side = 0; side < 2; ++side) for (int c = 0; c < 9; ++c) {
        auto m = identity; m[c] = v;
        reject([&] { apply(api, source, side == 0 ? m : identity, side == 1 ? m : identity,
                           maps, .5f, 1.f, gamma_fixture); });
      }
      reject([&] { apply(api, source, identity, identity, maps, v, 1.f, gamma_fixture); });
      if (api == 0) reject([&] { apply(api, source, identity, identity, maps, .5f, v, gamma_fixture); });
      for (int channel = 0; channel < 4; ++channel)
        reject([&] { apply(api, source, identity, identity, maps, .5f, 1.f,
            [&](Expr x, int c) { return c == channel ? v : gamma_fixture(x, c); }); });
    }
    for (int c = 0; c < 6; ++c) {
      auto fp = source;
      if (c < 4) fp[c] = v;
      reject([&] { (void)sp::palette_mask_weight(c == 4 ? v : Expr(.5f), fp, c == 5 ? v : Expr(.5f)); });
    }
  }
  std::array<Func, 6> invalid;
  invalid[1]() = .5f; invalid[2](n, y) = .5f; invalid[3](n) = Tuple(.5f, .25f);
  invalid[4](n) = 1; invalid[5](n) = cast<double>(.5f);
  for (const auto &bad_map : invalid) for (int c = 0; c < 3; ++c) for (int api = 0; api < 2; ++api) {
    auto wrong = maps; wrong[c] = bad_map;
    reject([&] { apply(api, source, identity, identity, wrong, .5f, 1.f, gamma_fixture); });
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
  const auto &boundary = rows.at(3608);
  Triple boundary_linear;
  for (int c = 0; c < 3; ++c) boundary_linear[c] = gamma_reference(boundary.source[c], 1);
  const auto boundary_hmm = to_reference(tone_reference(multiply_reference(boundary_linear, To[2]), 3));
  assert(bits(boundary_hmm[1]) == 0x3f800001u);
  const int count = int(rows.size());
  Buffer<float> data(count, 24);
  for (int i = 0; i < count; ++i) {
    for (int c = 0; c < 4; ++c) data(i, c) = rows[i].source[c];
    data(i, 4) = rows[i].mask; data(i, 5) = rows[i].alpha;
    for (int c = 0; c < 9; ++c) {
      data(i, 6 + c) = To[rows[i].matrix][c]; data(i, 15 + c) = From[rows[i].matrix][c];
    }
  }
  Var x, n;
  const sp::RGBA source{data(x, 0), data(x, 1), data(x, 2), data(x, 3)};
  const sp::RGB rgb{source[0], source[1], source[2]};
  sp::Matrix to, from;
  for (int j = 0; j < 9; ++j) { to[j] = data(x, 6 + j); from[j] = data(x, 15 + j); }
  std::vector<Expr> values;
  std::array<std::array<Buffer<float>, 3>, Profiles> storage;
  for (int p = 0; p < Profiles; ++p) {
    sp::Maps maps;
    for (int m = 0; m < 3; ++m) {
      storage[p][m] = Buffer<float>(74);
      for (int j = 0; j < 74; ++j) storage[p][m](j) = tables[p][m][j];
      maps[m](n) = storage[p][m](n);
    }
    const auto skin = sp::apply_sampled(source, to, from, maps, data(x, 4), data(x, 5), gamma_fixture);
    const auto palette = sp::apply_palette_sampled(source, to, from, maps, data(x, 4), gamma_fixture);
    values.insert(values.end(), skin.begin(), skin.end());
    values.insert(values.end(), palette.begin(), palette.end());
  }
  auto gamma = gamma_fixture;
  for (int channel : {3, 2}) {
    const auto toned = sp::detail::tone(rgb, channel, gamma);
    values.insert(values.end(), toned.begin(), toned.end());
  }
  const auto multiplied = sp::detail::row_multiply(rgb, to);
  values.insert(values.end(), multiplied.begin(), multiplied.end());
  values.push_back(sp::palette_mask_weight(data(x, 4), source, source[1]));
  for (const Expr &v : values) assert(v.defined() && v.type() == Float(32));
  Func output;
  output(x) = Tuple(values);
  output.bound(x, 0, count);
  if (backend == "cpu") output.vectorize(x, 8, TailStrategy::GuardWithIf);
  else { Var block, thread; output.gpu_tile(x, block, thread, 128, TailStrategy::GuardWithIf); }
  output.compile_jit(target);
  Realization result = output.realize({count}, target);
  std::vector<Buffer<float>> out;
  for (size_t j = 0; j < values.size(); ++j) { out.push_back(result[j]); out.back().copy_to_host(); }
  size_t failures = 0, comparisons = 0, alpha_checks = 0, bypass_checks = 0, tie_checks = 0;
  size_t tie_nonzero_bit_checks = 0, tie_clamped_zero_checks = 0;
  size_t transpose_witnesses = 0, clamp_witnesses = 0, clamp_order_witnesses = 0;
  size_t palette_unclamped_witnesses = 0, fp_witnesses = 0;
  std::array<size_t, 6> permutation_rows{};
  double worst = 0;
  auto check = [&](bool ok) { failures += !ok; };
  auto compare = [&](const char *label, int row, int component, float expected) {
    const float actual = out[component](row);
    const double error = std::abs(double(actual) - double(expected));
    const bool ok = std::isfinite(actual) && std::isfinite(expected) && error <= Bound;
    if (!ok && failures < 12) std::cerr << label << " row=" << row << " component=" << component
      << " actual=" << std::setprecision(9) << actual << " expected=" << expected << " error=" << error << '\n';
    check(ok); ++comparisons; worst = std::max(worst, error);
  };
  check(attempts == 341 && rejected == attempts);
  for (int i = 0; i < count; ++i) {
    const auto &row = rows[i];
    const Triple rgbf{row.source[0], row.source[1], row.source[2]};
    const auto &m = To[row.matrix];
    for (int p = 0; p < Profiles; ++p) {
      const auto converted = convert_reference(row.source, m, From[row.matrix], tables[p]);
      for (int api = 0; api < 2; ++api) {
        const int offset = p * 8 + api * 4;
        for (int c = 0; c < 3; ++c) {
          float expected = row.source[c];
          if (row.mask > .001f) {
            const float blended = api == 0 ? clamp01(row.source[c] +
                (converted[c] - row.source[c]) * row.alpha) : converted[c];
            expected = row.source[c] * (1.f - row.mask) + blended * row.mask;
          }
          compare(api == 0 ? "skin-full" : "palette-full", i, offset + c, expected);
          if (row.mask <= .001f) { check(bits(out[offset + c](i)) == bits(row.source[c])); ++bypass_checks; }
          if (api == 0 && row.mask > .001f) {
            if (row.alpha == 3.f && std::abs(out[offset + c](i) - out[offset + 4 + c](i)) > .01f)
              ++clamp_witnesses;
            const float wrong = clamp01(row.source[c] +
                ((converted[c] - row.source[c]) * row.alpha) * row.mask);
            if (std::abs(out[offset + c](i) - wrong) > .01f) ++clamp_order_witnesses;
          }
          if (api == 1 && (out[offset + c](i) < 0.f || out[offset + c](i) > 1.f))
            ++palette_unclamped_witnesses;
        }
        check(bits(out[offset + 3](i)) == bits(row.source[3])); ++alpha_checks;
      }
    }
    for (int t = 0; t < 2; ++t) {
      const int channel = t == 0 ? 3 : 2, offset = 24 + t * 3;
      const auto expected = tone_reference(rgbf, channel);
      for (int c = 0; c < 3; ++c) compare("tone-sort", i, offset + c, expected[c]);
      if (rgbf[0] >= rgbf[1] && rgbf[1] == rgbf[2]) {
        // Shader's special tie arm samples R/G directly and copies G to B.
        for (int c = 0; c < 3; ++c) {
          const float expected = gamma_reference(rgbf[c == 2 ? 1 : c], channel);
          if (expected == 0.f) {
            // GLSL clamp does not promise a sign for equal positive/negative zero.
            check(out[offset + c](i) == 0.f);
            ++tie_clamped_zero_checks;
          } else {
            check(bits(out[offset + c](i)) == bits(expected));
            ++tie_nonzero_bit_checks;
          }
        }
        tie_checks += 3;
      }
    }
    const auto expected_matrix = multiply_reference(rgbf, m);
    Mat transpose;
    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) transpose[a * 3 + b] = m[b * 3 + a];
    const auto wrong_orientation = multiply_reference(rgbf, transpose);
    for (int c = 0; c < 3; ++c) {
      compare("row-matrix", i, 30 + c, expected_matrix[c]);
      if (std::abs(out[30 + c](i) - wrong_orientation[c]) > .01f) ++transpose_witnesses;
    }
    const float fp = std::max(row.source[3] * .39f + row.source[1] * .39f +
                              row.source[2] * .39f + row.source[1] * .39f, row.mask);
    compare("palette-fp-mask", i, 33, fp);
    fp_witnesses += fp > row.mask;
    if (rgbf[0] != rgbf[1] && rgbf[0] != rgbf[2] && rgbf[1] != rgbf[2]) {
      const int order = rgbf[0] >= rgbf[1] ? (rgbf[1] > rgbf[2] ? 0 : rgbf[2] > rgbf[0] ? 1 : 2)
                                         : (rgbf[0] >= rgbf[2] ? 3 : rgbf[2] > rgbf[1] ? 4 : 5);
      ++permutation_rows[order];
    }
  }
  for (size_t nrows : permutation_rows) check(nrows > 0);
  check(alpha_checks > 0 && bypass_checks > 0 && tie_checks > 0 && transpose_witnesses > 0 &&
        clamp_witnesses > 0 && clamp_order_witnesses > 0 && palette_unclamped_witnesses > 0 && fp_witnesses > 0);
  check(comparisons == size_t(count) * 28 && alpha_checks == size_t(count) * 6);
  check(reference_extrema_outside_unit > 0);
  check(tie_nonzero_bit_checks + tie_clamped_zero_checks == tie_checks);
  check(tie_clamped_zero_checks == 1728);
  std::cout << std::setprecision(17) << "{\"backend\":\"" << backend << "\",\"fixtures\":" << count
    << ",\"random_fixtures\":4096,\"comparisons_actual\":" << comparisons
    << ",\"comparisons_expected\":" << size_t(count) * 28 << ",\"max_abs_rgb_error\":" << worst
    << ",\"bound\":" << Bound << ",\"type_map_callback_rejections_actual\":" << rejected
    << ",\"type_map_callback_rejections_expected\":341,\"rejection_attempts\":" << attempts
    << ",\"alpha_bit_checks\":" << alpha_checks << ",\"bypass_bit_checks\":" << bypass_checks
    << ",\"tone_tie_value_checks\":" << tie_checks
    << ",\"tone_tie_nonzero_bit_checks\":" << tie_nonzero_bit_checks
    << ",\"tone_clamped_zero_exact_value_checks\":" << tie_clamped_zero_checks
    << ",\"transpose_witnesses\":" << transpose_witnesses
    << ",\"skin_palette_clamp_witnesses\":" << clamp_witnesses
    << ",\"clamp_before_mask_witnesses\":" << clamp_order_witnesses
    << ",\"reference_extrema_outside_unit\":" << reference_extrema_outside_unit
    << ",\"median_overshoot_fixed_bits\":\"3f800001\""
    << ",\"palette_unclamped_witnesses\":" << palette_unclamped_witnesses
    << ",\"parsing_mask_witnesses\":" << fp_witnesses
    << ",\"permutation_rows\":[";
  for (int j = 0; j < 6; ++j) std::cout << (j ? "," : "") << permutation_rows[j];
  std::cout << "],\"failures\":" << failures << "}\n";
  return failures ? 1 : 0;
}

int main(int argc, char **argv) {
  try {
    const std::string backend = argc == 2 ? argv[1] : "cpu";
    if (argc > 2 || (backend != "cpu" && backend != "cuda" && backend != "opencl"))
      throw std::invalid_argument("usage: pm_skin_hsl_pipeline_contract [cpu|cuda|opencl]");
    auto target = Halide::get_host_target().with_feature(Halide::Target::StrictFloat);
    if (backend == "cuda") {
      target.set_feature(Halide::Target::CUDA); target.set_feature(Halide::Target::CUDACapability86);
    } else if (backend == "opencl") target.set_feature(Halide::Target::OpenCL);
    return contract(target, backend);
  } catch (const Halide::Error &error) { std::cerr << error.what() << '\n'; return 1; }
    catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
