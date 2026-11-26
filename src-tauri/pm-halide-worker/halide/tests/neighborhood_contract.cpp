// Compile-only independent scalar-F32 contract for the six Neighborhood mains.
// No header helper is used by the oracle; all callbacks and inputs are exported.
#include "../generator/graph/neighborhood.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = pixelmaster::graph::neighborhood;
using Halide::Buffer;
using Halide::Expr;
using Halide::Func;
using Halide::Realization;
using Halide::Target;
using Halide::Tuple;
using Halide::Var;
using F2 = std::array<float, 2>;
using F3 = std::array<float, 3>;
using F4 = std::array<float, 4>;

constexpr int fields = 9;          // uv.x uv.y a b c callback-base RGBA
constexpr int random_rows = 4096;
constexpr int boundary_rows = 33;
constexpr int rows = random_rows + boundary_rows;
constexpr int ternary_rows = 19683; // 3^9 exhaustive small median inputs
constexpr int lanes = 8;
constexpr float tolerance = 5e-5f;
static const float CX[4] = {0.03125f, 0.0625f, 0.09375f, 0.125f};
static const float CY[4] = {-0.03125f, -0.046875f, -0.0625f, -0.078125f};
static const float CXY[4] = {0.0078125f, 0.015625f, 0.0234375f, 0.03125f};

static float add(float a, float b) { volatile float r = a + b; return r; }
static float sub(float a, float b) { volatile float r = a - b; return r; }
static float mul(float a, float b) { volatile float r = a * b; return r; }
static float negf(float a) { volatile float r = -a; return r; }
static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static Expr rne(Expr x) { return pixelmaster::graph::uv_rounding::f32(x); }
static Expr wide(Expr x) { return pixelmaster::graph::uv_rounding::wide(x); }

struct Call { F2 uv; F4 color; };

static F4 sample_cpu(F2 p, const std::array<float, fields> &v,
                     std::vector<Call> &calls) {
  F4 a;
  for (int c = 0; c < 4; ++c) {
    float x = mul(p[0], CX[c]);
    float y = mul(p[1], CY[c]);
    float prod = mul(p[0], p[1]);
    float nonlin = mul(prod, CXY[c]);
    float xy = add(x, y);
    float sum = add(xy, nonlin);
    a[c] = add(v[5 + c], sum);
  }
  calls.push_back({p, a});
  return a;
}

static float mask_cpu(const F4 &m, nb::MaskChannel ch) {
  using M = nb::MaskChannel;
  float v;
  switch (ch) {
  case M::Default: case M::R: return m[0];
  case M::G: return m[1];
  case M::B: return m[2];
  case M::A: return m[3];
  case M::RG: v = add(m[0], m[1]); break;
  case M::RB: v = add(m[0], m[2]); break;
  case M::RA: v = add(m[0], m[3]); break;
  case M::GB: v = add(m[1], m[2]); break;
  case M::GA: v = add(m[1], m[3]); break;
  case M::BA: v = add(m[2], m[3]); break;
  case M::RGB: v = add(add(m[0], m[1]), m[2]); break;
  case M::RGA: v = add(add(m[0], m[1]), m[3]); break;
  case M::RBA: v = add(add(m[0], m[2]), m[3]); break;
  case M::GBA: v = add(add(m[1], m[2]), m[3]); break;
  case M::RGBA: v = add(add(add(m[0], m[1]), m[2]), m[3]); break;
  default: throw std::runtime_error("bad mask enum");
  }
  return std::min(std::max(v, 0.f), 1.f);
}

static F3 median9(std::array<F3, 9> p) {
  F3 out;
  for (int c = 0; c < 3; ++c) {
    std::array<float, 9> a;
    for (int k = 0; k < 9; ++k) a[k] = p[k][c];
    std::sort(a.begin(), a.end());
    out[c] = a[4];
  }
  return out;
}

// Independent scalar transcription. Median is computed by sorting, not by the
// source exchange network; alpha is the center callback alpha.
static F4 oracle(int group, const std::array<float, fields> &v, int kernel_size,
                 nb::MaskChannel mask, std::vector<Call> &calls) {
  F2 uv = {v[0], v[1]};
  if (group == 0) {
    F2 base;
    for (int c = 0; c < 2; ++c) {
      float half = mul(v[2 + c], 0.5f);
      float span = mul(half, float(kernel_size - 1));
      base[c] = sub(uv[c], span);
    }
    F4 mean = {0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < kernel_size; ++j) for (int i = 0; i < kernel_size; ++i) {
      F2 p = {add(base[0], mul(v[2], float(i))),
              add(base[1], mul(v[3], float(j)))};
      F4 c = sample_cpu(p, v, calls);
      for (int k = 0; k < 4; ++k) mean[k] = add(mean[k], c[k]);
    }
    for (int k = 0; k < 4; ++k) mean[k] = mul(mean[k], v[4]);
    return mean;
  }
  if (group == 1) {
    F2 o = {v[2], v[3]};
    F4 res = sample_cpu({add(uv[0], negf(o[0])), add(uv[1], negf(o[1]))}, v, calls);
    const F2 taps[3] = {F2{add(uv[0], o[0]), add(uv[1], negf(o[1]))},
                        F2{add(uv[0], negf(o[0])), add(uv[1], o[1])},
                        F2{add(uv[0], o[0]), add(uv[1], o[1])}};
    for (const auto &p : taps) {
      F4 c = sample_cpu(p, v, calls);
      for (int k = 0; k < 4; ++k) res[k] = add(res[k], c[k]);
    }
    for (int k = 0; k < 4; ++k) res[k] = mul(0.25f, res[k]);
    return res;
  }
  if (group == 2) {
    float hor = v[2], ver = v[3];
    float hn = negf(hor), vn = negf(ver);
    auto get = [&](float dx, float dy) {
      F4 c = sample_cpu({add(uv[0], dx), add(uv[1], dy)}, v, calls);
      return F3{c[0], c[1], c[2]};
    };
    std::array<F3, 9> p;
    p[0] = get(hn, vn);
    p[1] = get(0.f, vn);
    p[2] = get(hor, vn);
    p[3] = get(hn, 0.f);
    F4 center = sample_cpu(uv, v, calls);
    p[4] = F3{center[0], center[1], center[2]};
    p[5] = get(hor, 0.f);
    p[6] = get(hn, ver);
    p[7] = get(0.f, ver);
    p[8] = get(hor, ver);
    F3 med = median9(p);
    return F4{med[0], med[1], med[2], center[3]};
  }
  if (group == 3 || group == 4) {
    bool maximum = group == 3;
    F3 res = maximum ? F3{0.f, 0.f, 0.f} : F3{1.f, 1.f, 1.f};
    for (int r = -1; r <= 1; ++r) for (int c = -1; c <= 1; ++c) {
      float x = add(add(uv[0], mul(float(c), v[2])), mul(float(r), 0.f));
      float y = add(add(uv[1], mul(float(c), 0.f)), mul(float(r), v[3]));
      F4 cur = sample_cpu({x, y}, v, calls);
      for (int k = 0; k < 3; ++k)
        res[k] = maximum ? std::max(res[k], cur[k]) : std::min(res[k], cur[k]);
    }
    F4 center = sample_cpu(uv, v, calls);
    return F4{res[0], res[1], res[2], center[3]};
  }
  // group 5: ErodeStackedChannel.
  F4 res = {1.f, 1.f, 1.f, 1.f};
  for (int r = -1; r <= 1; ++r) for (int c = -1; c <= 1; ++c) {
    float x = add(add(uv[0], mul(float(c), v[2])), mul(float(r), 0.f));
    float y = add(add(uv[1], mul(float(c), 0.f)), mul(float(r), v[3]));
    F4 cur = sample_cpu({x, y}, v, calls);
    float m = mask_cpu(cur, mask);
    for (int k = 0; k < 4; ++k) res[k] = std::min(res[k], m);
  }
  return res;
}

struct Variant {
  int group;
  int kernel_size;
  nb::MaskChannel mask;
  int seed;
  std::string name;
};

static void fill_inputs(Buffer<float> &in, const Variant &var) {
  std::mt19937 rng(0x111u + unsigned(var.seed));
  std::uniform_real_distribution<float> unit(-1.5f, 1.5f);
  std::uniform_real_distribution<float> uv_range(-2.5f, 2.5f);
  std::uniform_real_distribution<float> step(-1.5f, 1.5f);
  const float edges[] = {-0.f, 0.f, 0.5f,
                         std::nextafter(0.5f, 0.f),
                         std::nextafter(0.5f, 1.f), 1.f,
                         std::nextafter(1.f, 0.f),
                         std::nextafter(1.f, 2.f), -1.f, 2.f, -2.f,
                         1e-6f, -1e-6f};
  for (int i = 0; i < rows; ++i) {
    for (int k = 0; k < fields; ++k) in(i, k) = unit(rng);
    in(i, 0) = uv_range(rng); in(i, 1) = uv_range(rng);
    if (var.group == 0 || var.group == 1) {
      in(i, 2) = step(rng) * 0.25f; in(i, 3) = step(rng) * 0.25f;
    } else {
      in(i, 2) = step(rng); in(i, 3) = step(rng);
    }
    for (int c = 0; c < 4; ++c) in(i, 5 + c) = var.group == 5 ? unit(rng) + 0.5f : unit(rng);
    if (var.group == 0) {
      in(i, 4) = unit(rng);
      if (i % 7 == 0 && var.kernel_size > 0)
        in(i, 4) = 1.f / float(var.kernel_size * var.kernel_size);
    } else {
      in(i, 4) = 0.f;
    }
    if (i < boundary_rows) {
      in(i, 0) = edges[i % 13]; in(i, 1) = edges[(i + 3) % 13];
      in(i, 2) = edges[(i + 5) % 13]; in(i, 3) = edges[(i + 7) % 13];
      in(i, 4) = edges[(i + 9) % 13];
      for (int c = 0; c < 4; ++c) in(i, 5 + c) = edges[(i + c * 2) % 13];
      if (i == 0) for (int k = 0; k < fields; ++k) in(i, k) = -0.f;
      if (i == 1) { for (int k = 0; k < fields; ++k) in(i, k) = 0.f; }
      if (i == 2) {
        in(i, 0) = 1.f; in(i, 1) = 1.f; in(i, 2) = 0.5f; in(i, 3) = 0.5f;
        for (int c = 0; c < 4; ++c) in(i, 5 + c) = 1.f;
      }
      if (i == 6) for (int c = 0; c < 4; ++c) in(i, 5 + c) = 0.5f; // ties
      if (i == 7) { in(i, 5) = 1e6f; in(i, 6) = -1e6f; in(i, 7) = 0.f; in(i, 8) = 0.25f; }
      if (i == 8) { in(i, 5) = 1.f; in(i, 6) = 1.f; in(i, 7) = 1.f; in(i, 8) = 1.f; }
    }
  }
}

static Expr callback_expr(const nb::UV &p, const std::array<Expr, fields> &v, int c) {
  Expr x = rne(wide(p[0]) * wide(Expr(CX[c])));
  Expr y = rne(wide(p[1]) * wide(Expr(CY[c])));
  Expr prod = rne(wide(p[0]) * wide(p[1]));
  Expr nonlin = rne(wide(prod) * wide(Expr(CXY[c])));
  Expr xy = rne(wide(x) + wide(y));
  Expr sum = rne(wide(xy) + wide(nonlin));
  return rne(wide(v[5 + c]) + wide(sum));
}

static int check_variant(const Variant &var, const Target &target) {
  int errors = 0;
  Buffer<float> input(rows, fields);
  fill_inputs(input, var);
  Var x("x");
  std::array<Expr, fields> v;
  for (int k = 0; k < fields; ++k) v[k] = input(x, k);
  std::vector<std::pair<nb::UV, nb::RGBA>> expr_calls;
  nb::Sampler record = [&](const nb::UV &p) {
    nb::RGBA out;
    for (int c = 0; c < 4; ++c) out[c] = callback_expr(p, v, c);
    expr_calls.push_back({p, out});
    return out;
  };
  nb::Result result;
  int expected_calls = 0;
  if (var.group == 0) {
    result = nb::mean_blur({v[0], v[1]}, record, {v[2], v[3]}, var.kernel_size, v[4]);
    expected_calls = var.kernel_size > 0 ? var.kernel_size * var.kernel_size : 0;
  } else if (var.group == 1) {
    result = nb::mean_box_2x2({v[0], v[1]}, record, {v[2], v[3]});
    expected_calls = 4;
  } else if (var.group == 2) {
    result = nb::median_blur_3x3({v[0], v[1]}, record, v[2], v[3]);
    expected_calls = 9;
  } else if (var.group == 3) {
    result = nb::dilate({v[0], v[1]}, record, v[2], v[3]);
    expected_calls = 10;
  } else if (var.group == 4) {
    result = nb::erode({v[0], v[1]}, record, v[2], v[3]);
    expected_calls = 10;
  } else {
    result = nb::erode_stacked_channel({v[0], v[1]}, record, v[2], v[3], var.mask);
    expected_calls = 9;
  }
  if (int(expr_calls.size()) != expected_calls)
    throw std::runtime_error("header callback count differs from source loop count");

  auto close = [&](Expr e) {
    std::vector<std::pair<std::string, Expr>> lets;
    Expr body = result.rgba[0];
    while (auto l = body.as<Halide::Internal::Let>()) {
      lets.emplace_back(l->name, l->value);
      body = l->body;
    }
    for (auto i = lets.rbegin(); i != lets.rend(); ++i)
      e = Halide::Internal::Let::make(i->first, i->second, e);
    return e;
  };
  std::vector<Expr> outputs(result.rgba.begin(), result.rgba.end());
  outputs.push_back(Halide::cast<float>(result.valid));
  for (auto e : v) outputs.push_back(e);
  for (const auto &c : expr_calls) {
    for (auto e : c.first) outputs.push_back(close(e));
    for (auto e : c.second) outputs.push_back(close(e));
  }
  Func out;
  out(x) = Tuple(outputs);
  if (target.has_gpu_feature()) {
    Var bx, tx;
    out.gpu_tile(x, bx, tx, lanes, Halide::TailStrategy::GuardWithIf);
  } else {
    out.vectorize(x, lanes, Halide::TailStrategy::GuardWithIf);
  }
  Realization got = out.realize({rows}, target);
  for (size_t k = 0; k < outputs.size(); ++k) got[k].copy_to_host();

  auto near = [&](float actual, float expected, int i, int c, const char *what) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual - expected) > tolerance) {
      if (errors < 8)
        std::cerr << var.name << " n=" << rows << " row=" << i << " " << what
                  << "[" << c << "] actual=" << actual << " expected=" << expected << "\n";
      ++errors;
    }
  };
  const int start = 5 + fields;
  const int center_index = var.group == 2 ? 4 : (var.group == 3 || var.group == 4 ? 9 : -1);
  for (int i = 0; i < rows; ++i) {
    std::array<float, fields> values;
    for (int k = 0; k < fields; ++k) values[k] = input(i, k);
    std::vector<Call> expected;
    F4 want = oracle(var.group, values, var.kernel_size, var.mask, expected);
    nb::check_valid(Buffer<float>(got[4])(i) == 1.f);
    for (int c = 0; c < 4; ++c)
      near(Buffer<float>(got[c])(i), want[c], i, c, "rgba");
    for (int k = 0; k < fields; ++k) {
      float actual = Buffer<float>(got[5 + k])(i);
      near(actual, values[k], i, k, "input");
      if (bits(actual) != bits(values[k])) ++errors;
    }
    if (int(expected.size()) != int(expr_calls.size()))
      throw std::runtime_error("oracle callback count differs from header");
    for (size_t k = 0; k < expected.size(); ++k) {
      for (int a = 0; a < 2; ++a)
        near(Buffer<float>(got[start + int(k) * 6 + a])(i), expected[k].uv[a], i,
             int(k) * 6 + a, "callback_uv");
      for (int c = 0; c < 4; ++c)
        near(Buffer<float>(got[start + int(k) * 6 + 2 + c])(i), expected[k].color[c],
             i, int(k) * 6 + 2 + c, "callback_rgba");
    }
    if (center_index >= 0) {
      const int alpha_export = start + center_index * 6 + 5;
      if (bits(Buffer<float>(got[3])(i)) != bits(Buffer<float>(got[alpha_export])(i)))
        ++errors;
    }
  }
  return errors;
}

// 3^9 ternary 3x3 inputs. The callback maps the nine exact sample positions to
// the nine row digits, so every tie pattern is exercised against a sorted median.
static int check_median_exhaustive(const Target &target) {
  int errors = 0;
  Buffer<float> digits(ternary_rows, 9);
  for (int i = 0; i < ternary_rows; ++i) {
    int code = i;
    for (int k = 0; k < 9; ++k) {
      digits(i, k) = float(code % 3) * 0.5f;
      code /= 3;
    }
  }
  Var x("x");
  std::array<Expr, 9> d;
  for (int k = 0; k < 9; ++k) d[k] = digits(x, k);
  std::vector<std::pair<nb::UV, nb::RGBA>> expr_calls;
  nb::Sampler sampler = [&](const nb::UV &p) {
    Expr ix = rne(wide(p[0]) + wide(1.f));
    Expr iy = rne(wide(p[1]) + wide(1.f));
    Expr code = rne(wide(ix) + wide(rne(wide(3.f) * wide(iy))));
    Expr selected = Expr(0.f);
    for (int k = 0; k < 9; ++k)
      selected = Halide::select(code == Expr(float(k)), d[k], selected);
    nb::RGBA out = {selected, rne(wide(1.f) - wide(selected)),
                    rne(wide(0.5f) * wide(selected)), selected};
    expr_calls.push_back({p, out});
    return out;
  };
  nb::Result result = nb::median_blur_3x3({Expr(0.f), Expr(0.f)}, sampler,
                                          Expr(1.f), Expr(1.f));
  auto close = [&](Expr e) {
    std::vector<std::pair<std::string, Expr>> lets;
    Expr body = result.rgba[0];
    while (auto l = body.as<Halide::Internal::Let>()) {
      lets.emplace_back(l->name, l->value);
      body = l->body;
    }
    for (auto i = lets.rbegin(); i != lets.rend(); ++i)
      e = Halide::Internal::Let::make(i->first, i->second, e);
    return e;
  };
  std::vector<Expr> outputs(result.rgba.begin(), result.rgba.end());
  outputs.push_back(Halide::cast<float>(result.valid));
  for (auto e : d) outputs.push_back(e);
  for (const auto &c : expr_calls) {
    for (auto e : c.first) outputs.push_back(close(e));
    for (auto e : c.second) outputs.push_back(close(e));
  }
  Func out;
  out(x) = Tuple(outputs);
  if (target.has_gpu_feature()) {
    Var bx, tx;
    out.gpu_tile(x, bx, tx, lanes, Halide::TailStrategy::GuardWithIf);
  } else {
    out.vectorize(x, lanes, Halide::TailStrategy::GuardWithIf);
  }
  Realization got = out.realize({ternary_rows}, target);
  for (size_t k = 0; k < outputs.size(); ++k) got[k].copy_to_host();
  const int start = 5 + 9;
  auto near = [&](float actual, float expected, int i, int c) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual - expected) > tolerance) {
      if (errors < 8)
        std::cerr << "median_exhaustive row=" << i << " col=" << c
                  << " actual=" << actual << " expected=" << expected << "\n";
      ++errors;
    }
  };
  for (int i = 0; i < ternary_rows; ++i) {
    std::array<float, 9> dv;
    for (int k = 0; k < 9; ++k) dv[k] = digits(i, k);
    std::vector<Call> expected;
    auto exh_sample = [&](F2 p) {
      int ix = int(std::lround(p[0] + 1.f));
      int iy = int(std::lround(p[1] + 1.f));
      int idx = ix + 3 * iy;
      float s = dv[idx];
      F4 color = {s, sub(1.f, s), mul(0.5f, s), s};
      expected.push_back({p, color});
      return color;
    };
    auto get = [&](F2 p) { F4 c = exh_sample(p); return F3{c[0], c[1], c[2]}; };
    std::array<F3, 9> p;
    p[0] = get({-1.f, -1.f}); p[1] = get({0.f, -1.f}); p[2] = get({1.f, -1.f});
    p[3] = get({-1.f, 0.f});  F4 center = exh_sample({0.f, 0.f});
    p[4] = F3{center[0], center[1], center[2]};
    p[5] = get({1.f, 0.f});   p[6] = get({-1.f, 1.f});
    p[7] = get({0.f, 1.f});   p[8] = get({1.f, 1.f});
    F3 med = median9(p);
    nb::check_valid(Buffer<float>(got[4])(i) == 1.f);
    for (int c = 0; c < 3; ++c) near(Buffer<float>(got[c])(i), med[c], i, c);
    for (int k = 0; k < 9; ++k) {
      near(Buffer<float>(got[5 + k])(i), dv[k], i, 5 + k);
      if (bits(Buffer<float>(got[5 + k])(i)) != bits(dv[k])) ++errors;
    }
    if (int(expected.size()) != int(expr_calls.size()))
      throw std::runtime_error("median exhaustive callback count");
    for (size_t k = 0; k < expected.size(); ++k) {
      for (int a = 0; a < 2; ++a)
        near(Buffer<float>(got[start + int(k) * 6 + a])(i), expected[k].uv[a], i,
             start + int(k) * 6 + a);
      for (int c = 0; c < 4; ++c)
        near(Buffer<float>(got[start + int(k) * 6 + 2 + c])(i), expected[k].color[c],
             i, start + int(k) * 6 + 2 + c);
    }
    if (bits(Buffer<float>(got[3])(i)) != bits(Buffer<float>(got[start + 4 * 6 + 5])(i)))
      ++errors;
  }
  return errors;
}

static int api_checks() {
  using namespace Halide;
  int errors = 0;
  const Expr vector = cast(Float(32, 4), Internal::Ramp::make(Expr(0.f), Expr(1.f), 4));
  if (!vector.defined() || vector.type() != Float(32, 4))
    throw std::runtime_error("legal Float32x4 fixture was not legal IR");
  nb::UV uv = {0.f, 0.f};
  nb::Sampler good = [](const nb::UV &) { return nb::RGBA{0.f, 1.f, 2.f, 3.f}; };
  std::vector<Expr> bad = {Expr(), Expr(1), cast<double>(1.f), cast<bool>(true), vector};
  auto rejects = [&](auto f) {
    try { f(); ++errors; } catch (const std::invalid_argument &) {}
  };
  for (auto b : bad) {
    rejects([&] { nb::mean_blur({b, 0.f}, good, {0.f, 0.f}, 1, 1.f); });
    rejects([&] { nb::mean_blur(uv, good, {0.f, b}, 1, 1.f); });
    rejects([&] { nb::mean_blur(uv, good, uv, 1, b); });
    rejects([&] { nb::mean_box_2x2({b, 0.f}, good, uv); });
    rejects([&] { nb::mean_box_2x2(uv, good, {b, 0.f}); });
    rejects([&] { nb::median_blur_3x3(uv, good, b, 1.f); });
    rejects([&] { nb::median_blur_3x3(uv, good, 1.f, b); });
    rejects([&] { nb::dilate(uv, good, b, 1.f); });
    rejects([&] { nb::erode(uv, good, b, 1.f); });
    rejects([&] { nb::erode(uv, good, 1.f, b); });
    rejects([&] { nb::erode_stacked_channel(uv, good, b, 1.f); });
    for (int c = 0; c < 4; ++c) {
      nb::Sampler wrong = [=](const nb::UV &) {
        nb::RGBA r = {0.f, 1.f, 2.f, 3.f};
        r[c] = b;
        return r;
      };
      rejects([&] { nb::mean_blur(uv, wrong, uv, 1, 1.f); });
      rejects([&] { nb::mean_box_2x2(uv, wrong, uv); });
      rejects([&] { nb::median_blur_3x3(uv, wrong, 1.f, 1.f); });
      rejects([&] { nb::dilate(uv, wrong, 1.f, 1.f); });
      rejects([&] { nb::erode(uv, wrong, 1.f, 1.f); });
      rejects([&] { nb::erode_stacked_channel(uv, wrong, 1.f, 1.f); });
    }
  }
  rejects([&] { nb::mean_blur(uv, nb::Sampler{}, uv, 1, 1.f); });
  rejects([&] { nb::mean_box_2x2(uv, nb::Sampler{}, uv); });
  rejects([&] { nb::median_blur_3x3(uv, nb::Sampler{}, 1.f, 1.f); });
  rejects([&] { nb::dilate(uv, nb::Sampler{}, 1.f, 1.f); });
  rejects([&] { nb::erode_stacked_channel(uv, nb::Sampler{}, 1.f, 1.f); });
  rejects([&] { nb::erode_stacked_channel(uv, good, 1.f, 1.f, static_cast<nb::MaskChannel>(-1)); });
  rejects([&] { nb::erode_stacked_channel(uv, good, 1.f, 1.f, static_cast<nb::MaskChannel>(16)); });
  rejects([&] { nb::mean_blur(uv, good, uv, std::numeric_limits<int>::min(), 1.f); });
  rejects([&] { nb::mean_blur(uv, good, uv, 2000, 1.f); });
  try { nb::check_valid(false); ++errors; } catch (const std::domain_error &) {}
  nb::check_valid(true);
  int taps = 0;
  nb::Sampler counter = [&](const nb::UV &) { ++taps; return nb::RGBA{0.f, 0.f, 0.f, 0.f}; };
  (void)nb::mean_blur(uv, counter, {0.125f, -0.25f}, 5, 1.f / 25.f);
  if (taps != 25) ++errors;
  taps = 0;
  (void)nb::mean_blur(uv, counter, {0.125f, -0.25f}, 0, 1.f);
  if (taps != 0) ++errors;
  taps = 0;
  (void)nb::mean_blur(uv, counter, {0.125f, -0.25f}, -1, 1.f);
  if (taps != 0) ++errors;
  std::vector<nb::Result> results;
  results.push_back(nb::mean_blur(uv, good, uv, 1, 1.f));
  results.push_back(nb::mean_box_2x2(uv, good, uv));
  results.push_back(nb::median_blur_3x3(uv, good, 1.f, 1.f));
  results.push_back(nb::dilate(uv, good, 1.f, 1.f));
  results.push_back(nb::erode(uv, good, 1.f, 1.f));
  results.push_back(nb::erode_stacked_channel(uv, good, 1.f, 1.f));
  for (const auto &r : results)
    if (!r.valid.defined() || r.valid.type() != Bool()) ++errors;
  return errors;
}

static int validity_checks(const Target &target) {
  using namespace Halide;
  int errors = 0;
  Buffer<float> data(8);
  data(0) = 0.f;
  data(1) = std::numeric_limits<float>::quiet_NaN();
  data(2) = std::numeric_limits<float>::infinity();
  data(3) = -std::numeric_limits<float>::infinity();
  data(4) = 0.25f; data(5) = -0.f; data(6) = 1.f; data(7) = 0.5f;
  Var x("x");
  Expr a = data(x);
  nb::UV uv = {0.f, 0.f};
  nb::Sampler good = [](const nb::UV &) { return nb::RGBA{0.25f, 0.5f, 0.75f, 1.f}; };
  nb::Sampler bad = [&](const nb::UV &) { return nb::RGBA{a, 0.5f, 0.75f, 1.f}; };
  std::vector<nb::Result> results;
  results.push_back(nb::mean_blur({a, 0.f}, good, {0.f, 0.f}, 1, 1.f));
  results.push_back(nb::mean_blur(uv, good, {0.f, 0.f}, 1, a));
  results.push_back(nb::mean_box_2x2({a, 0.f}, good, uv));
  results.push_back(nb::mean_box_2x2(uv, good, {a, 0.f}));
  results.push_back(nb::median_blur_3x3(uv, good, a, 1.f));
  results.push_back(nb::median_blur_3x3(uv, good, 1.f, a));
  results.push_back(nb::dilate(uv, bad, 1.f, 1.f));
  results.push_back(nb::erode(uv, good, a, 1.f));
  results.push_back(nb::erode_stacked_channel(uv, bad, 1.f, 1.f));
  results.push_back(nb::erode_stacked_channel(uv, good, a, 1.f));
  std::vector<Expr> flags;
  for (auto &r : results) flags.push_back(cast<int32_t>(r.valid));
  Func out;
  out(x) = Tuple(flags);
  if (target.has_gpu_feature()) {
    Var bx, tx;
    out.gpu_tile(x, bx, tx, lanes, TailStrategy::GuardWithIf);
  } else {
    out.vectorize(x, lanes, TailStrategy::GuardWithIf);
  }
  Realization got = out.realize({8}, target);
  for (size_t k = 0; k < flags.size(); ++k) got[k].copy_to_host();
  for (size_t group = 0; group < results.size(); ++group) {
    for (int i = 0; i < 8; ++i) {
      bool valid = Buffer<int32_t>(got[group])(i) != 0;
      bool expect = !(i >= 1 && i <= 3);
      if (valid != expect) ++errors;
      try { nb::check_valid(valid); if (!valid) ++errors; }
      catch (const std::domain_error &) { if (valid) ++errors; }
    }
  }
  return errors;
}

int main(int argc, char **argv) {
  std::string backend = "cpu";
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--backend" && i + 1 < argc) backend = argv[++i];
    else { std::cerr << "usage: neighborhood_contract --backend cpu|cuda|opencl\n"; return 2; }
  }
  if (backend != "cpu" && backend != "cuda" && backend != "opencl") return 2;
  Target target = Halide::get_host_target().with_feature(Target::StrictFloat);
  if (backend == "cuda") target.set_feature(Target::CUDA);
  if (backend == "opencl") { target.set_feature(Target::OpenCL); target.set_feature(Target::CLDoubles); }
  std::vector<Variant> variants;
  for (int k : {-1, 0, 1, 2, 3, 5})
    variants.push_back({0, k, nb::MaskChannel::Default, 10 + k, "MeanBlur/k" + std::to_string(k)});
  variants.push_back({1, 0, nb::MaskChannel::Default, 20, "MeanBox2x2"});
  variants.push_back({2, 0, nb::MaskChannel::Default, 30, "MedianBlur3x3"});
  variants.push_back({3, 0, nb::MaskChannel::Default, 40, "Dilate"});
  variants.push_back({4, 0, nb::MaskChannel::Default, 50, "Erode"});
  for (int m = 0; m < 16; ++m)
    variants.push_back({5, 0, nb::MaskChannel(m), 60 + m, "ErodeStackedChannel/m" + std::to_string(m)});
  int errors = 0;
  int groups[6] = {0, 0, 0, 0, 0, 0};
  try { errors += api_checks(); groups[0] += 0; }
  catch (const Halide::Error &e) { std::cerr << "api Halide error: " << e.what() << "\n"; ++errors; }
  catch (const std::exception &e) { std::cerr << "api error: " << e.what() << "\n"; ++errors; }
  try { errors += validity_checks(target); }
  catch (const Halide::Error &e) { std::cerr << "validity Halide error: " << e.what() << "\n"; ++errors; }
  catch (const std::exception &e) { std::cerr << "validity error: " << e.what() << "\n"; ++errors; }
  try {
    errors += check_median_exhaustive(target);
    groups[2] += ternary_rows;
  } catch (const Halide::Error &e) {
    std::cerr << "median_exhaustive HALIDE " << e.what() << "\n"; ++errors;
  } catch (const std::exception &e) {
    std::cerr << "median_exhaustive FAIL " << e.what() << "\n"; ++errors;
  }
  for (const auto &var : variants) {
    try {
      int e = check_variant(var, target);
      errors += e;
      groups[var.group] += rows;
      if (e && errors <= 12) std::cerr << var.name << " errors=" << e << "\n";
    } catch (const Halide::Error &e) {
      std::cerr << var.name << " HALIDE " << e.what() << "\n"; ++errors;
    } catch (const std::exception &e) {
      std::cerr << var.name << " FAIL " << e.what() << "\n"; ++errors;
    }
  }
  std::cout << "{\"backend\":\"" << backend << "\",\"errors\":" << errors
            << ",\"tolerance\":" << std::setprecision(8) << tolerance
            << ",\"random_rows\":" << random_rows
            << ",\"boundary_rows\":" << boundary_rows
            << ",\"median_exhaustive_rows\":" << ternary_rows
            << ",\"groups\":[{\"name\":\"MeanBlur\",\"rows\":" << groups[0]
            << "},{\"name\":\"MeanBox2x2\",\"rows\":" << groups[1]
            << "},{\"name\":\"MedianBlur3x3\",\"rows\":" << groups[2]
            << "},{\"name\":\"Dilate\",\"rows\":" << groups[3]
            << "},{\"name\":\"Erode\",\"rows\":" << groups[4]
            << "},{\"name\":\"ErodeStackedChannel\",\"rows\":" << groups[5]
            << "}]}\n";
  return errors ? 1 : 0;
}
