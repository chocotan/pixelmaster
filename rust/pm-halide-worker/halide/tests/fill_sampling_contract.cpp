#include "../generator/graph/fill_sampling.h"
#include "packed_outputs.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace Halide;
namespace fp = pixelmaster::graph::fill_sampling;
namespace mc = pixelmaster::graph::mask_consumers;
namespace fs = std::filesystem;
using Color = std::array<float, 4>;
using Pair = std::array<float, 2>;
using Row = std::array<float, 16>;
constexpr float ABS = 5e-5f;
constexpr int LF = 16; // liquify input columns
constexpr int MF = 8;  // mask input columns
static const std::array<const char *, 4> RGBA_LABEL{"r", "g", "b", "a"};

// Independent oracle: volatile F32 steps with a per-step finiteness check that
// mirrors uv_remap::detail::Stage::let. No helper under test is called here.
struct F32 {
  bool valid = true;
  float ck(float x) { valid = valid && std::isfinite(x); return x; }
  float add(float a, float b) { volatile float v = a + b; return ck(v); }
  float sub(float a, float b) { volatile float v = a - b; return ck(v); }
  float mul(float a, float b) { volatile float v = a * b; return ck(v); }
  float div(float a, float b) {
    if (b == 0.f) valid = false;
    volatile float den = b == 0.f ? 1.f : b;
    volatile float v = a / den;
    return ck(v);
  }
};
static float absv(float x) { return std::fabs(x); }
static float inf() { return std::numeric_limits<float>::infinity(); }
static float qnan() { return std::numeric_limits<float>::quiet_NaN(); }
static uint32_t bits(float x) { uint32_t b; std::memcpy(&b, &x, 4); return b; }
static void need(bool b, const std::string &s) { if (!b) throw std::runtime_error(s); }
static void near(float actual, float expected, const std::string &where) {
  need(std::isfinite(actual) && std::isfinite(expected) &&
           std::fabs(actual - expected) <= ABS,
       where + " fixed absolute tolerance");
}
// Only unused white-arm computed traces lack a NaN payload guarantee.
static void same(float actual, float expected, const std::string &where,
                 bool unused_white = false) {
  if (std::isfinite(actual) && std::isfinite(expected))
    near(actual, expected, where);
  else if (unused_white)
    need((std::isnan(actual) && std::isnan(expected)) ||
             (std::isinf(actual) && std::isinf(expected) &&
              std::signbit(actual) == std::signbit(expected)),
         where + " unused non-finite class/sign");
  else
    need(bits(actual) == bits(expected), where + " non-finite copy bits");
}
static float gaussian(F32 &s, float x, float sigma) {
  const float xx = s.mul(x, x);
  const float twice_sigma = s.mul(2.f, sigma);
  const float den = s.mul(twice_sigma, sigma);
  const float q = s.div(-xx, den);
  return s.ck(float(std::exp(double(q))));
}

// Asymmetric, source-dependent sample bodies shared by oracle and IR.
static Color source(F32 &s, float x, float y, const float *c) {
  return {s.add(c[0], s.add(s.mul(x, .173f), s.mul(s.mul(y, y), .071f))),
          s.sub(s.add(c[1], s.mul(y, .219f)), s.mul(s.mul(x, y), .033f)),
          s.add(c[2], s.mul(s.mul(x, y), .087f)),
          s.ck(c[3])};
}
// Only .xy is arithmetic; .zw are raw supplied poison (never enters validity).
static Color field(F32 &s, float x, float y, const float *d) {
  return {s.add(d[0], s.add(s.mul(x, .31f), s.mul(y, .17f))),
          s.sub(d[1], s.add(s.mul(y, .23f), s.mul(s.mul(x, y), .11f))),
          d[2], d[3]};
}
static fp::RGBA expr_source(Expr x, Expr y, const std::array<Expr, 4> &c) {
  return {c[0] + (x * .173f + (y * y) * .071f),
          (c[1] + y * .219f) - (x * y) * .033f,
          c[2] + (x * y) * .087f,
          c[3]};
}
static fp::RGBA expr_field(Expr x, Expr y, const std::array<Expr, 4> &d) {
  return {d[0] + (x * .31f + y * .17f),
          d[1] - (y * .23f + (x * y) * .11f),
          d[2],
          d[3]};
}

struct Tap { float x, y; Color c; };
struct Expected {
  Color rgba{};
  Pair uv{};
  bool valid = true;
  bool white = false;
  std::vector<Tap> taps;
};

// LiquifyWarp main. RenderTexture is the shared uv_remap nine-tap identity; the
// oracle recomputes it here so the helper is not part of the expectation.
static Expected oracle_liquify(const Row &r, const fp::Flags &f) {
  Expected e;
  F32 s;
  const float u = s.ck(r[0]), v = s.ck(r[1]);
  const float mag = r[2];
  const float sx = r[3], sy = r[4];
  Pair tc{u, v};
  if (f.warp_filed) {
    s.ck(mag);
    Color fv = field(s, u, v, &r[9]);
    e.taps.push_back({u, v, fv});
    tc = {s.add(u, s.div(fv[0], mag)), s.add(v, s.div(fv[1], mag))};
  }
  const bool inside = f.pin_edges ||
      (tc[0] > 0.f && tc[0] < 1.f && tc[1] > 0.f && tc[1] < 1.f);
  const bool onlyfill = f.only_fill_edges && !f.pin_edges;
  const Pair at = f.pin_edges ? tc : (onlyfill ? Pair{u, v} : tc);
  const bool before = s.valid;
  Color c{};
  if (f.catmull_rom) {
    std::array<std::array<float, 3>, 2> pos, weight;
    for (int k = 0; k < 2; ++k) {
      const float size = k ? sy : sx;
      if (inside) { s.ck(size); s.valid = s.valid && size > 0.f; }
      const float samplePos = s.mul(at[k], size);
      const float floored = s.sub(samplePos, .5f);
      const float texPos1 = s.add(std::floor(floored), .5f);
      const float t = s.sub(samplePos, texPos1);
      const float w0 = s.mul(t, s.add(-.5f, s.mul(t, s.sub(1.f, s.mul(.5f, t)))));
      const float w1 = s.add(1.f, s.mul(s.mul(t, t), s.add(-2.5f, s.mul(1.5f, t))));
      const float w2 = s.mul(t, s.add(.5f, s.mul(t, s.sub(2.f, s.mul(1.5f, t)))));
      const float w3 = s.mul(s.mul(t, t), s.add(-.5f, s.mul(.5f, t)));
      const float w12 = s.add(w1, w2);
      const float offset12 = s.div(w2, s.add(w1, w2));
      pos[k][0] = s.div(s.sub(texPos1, 1.f), size);
      pos[k][1] = s.div(s.add(texPos1, offset12), size);
      pos[k][2] = s.div(s.add(texPos1, 2.f), size);
      weight[k] = {w0, w12, w3};
    }
    Color result{0.f, 0.f, 0.f, 0.f};
    for (int y = 0; y < 3; ++y)
      for (int x = 0; x < 3; ++x) {
        Color t = source(s, pos[0][x], pos[1][y], &r[5]);
        e.taps.push_back({pos[0][x], pos[1][y], t});
        for (int ch = 0; ch < 4; ++ch)
          result[ch] = s.add(result[ch],
                             s.mul(s.mul(t[ch], weight[0][x]), weight[1][y]));
      }
    c = result;
  } else {
    c = source(s, at[0], at[1], &r[5]);
    e.taps.push_back({at[0], at[1], c});
  }
  e.valid = inside ? s.valid : before;
  e.white = !inside;
  e.uv = at;
  e.rgba = inside ? c : Color{1.f, 1.f, 1.f, 1.f};
  return e;
}

struct OraclePlan {
  bool valid = true;
  float kernel_sum = 0.f;
  Pair step{0.f, 0.f};
  std::vector<Pair> displacement;
  std::vector<float> weight;
};
// Independent replay of the source uniform loops: dis += step, not j*step.
static OraclePlan oracle_plan(float radius, float width, float height, bool horizontal) {
  F32 s;
  const float sigma = s.ck(radius);
  float stepf = s.div(sigma, 100.0f);
  stepf = stepf > 1.0f ? stepf : 1.0f;
  const float texel_x = s.div(1.0f, s.ck(width));
  const float texel_y = s.div(1.0f, s.ck(height));
  OraclePlan plan;
  plan.step = horizontal ? Pair{s.mul(stepf, texel_x), 0.f}
                         : Pair{0.f, s.mul(stepf, texel_y)};
  float kernel_sum = 0.5f;
  for (float i = stepf; i <= sigma; i = s.add(i, stepf))
    kernel_sum = s.add(kernel_sum, gaussian(s, i, sigma));
  plan.kernel_sum = s.mul(kernel_sum, 2.0f);
  float dis_x = 0.f, dis_y = 0.f;
  for (float j = stepf; j <= sigma; j = s.add(j, stepf)) {
    dis_x = s.add(dis_x, plan.step[0]);
    dis_y = s.add(dis_y, plan.step[1]);
    plan.displacement.push_back({dis_x, dis_y});
    plan.weight.push_back(gaussian(s, j, sigma));
  }
  plan.valid = s.valid && plan.kernel_sum > 0.f;
  return plan;
}

static Color mask_source(F32 &s, float x, float y, const float *c, bool constant) {
  if (constant) return {s.ck(c[0]), s.ck(c[1]), s.ck(c[2]), s.ck(c[3])};
  return source(s, x, y, c);
}
static Expected oracle_mask(const Row &r, float radius, float width, float height,
                            int type, bool constant = false) {
  Expected e;
  F32 s;
  const float u = s.ck(r[0]), v = s.ck(r[1]);
  Color c;
  if (radius < 1.f) {
    c = mask_source(s, u, v, &r[2], constant);
    e.taps.push_back({u, v, c});
    e.valid = s.valid; // early return exposes the whole sample domain
  } else {
    const OraclePlan p = oracle_plan(radius, width, height, type > 0);
    s.valid = s.valid && p.valid;
    c = mask_source(s, u, v, &r[2], constant);
    e.taps.push_back({u, v, c});
    for (size_t k = 0; k < p.displacement.size(); ++k) {
      const float px = s.add(u, p.displacement[k][0]);
      const float py = s.add(v, p.displacement[k][1]);
      Color a = mask_source(s, px, py, &r[2], constant);
      e.taps.push_back({px, py, a});
      const float mx = s.sub(u, p.displacement[k][0]);
      const float my = s.sub(v, p.displacement[k][1]);
      Color b = mask_source(s, mx, my, &r[2], constant);
      e.taps.push_back({mx, my, b});
      for (int ch = 0; ch < 4; ++ch)
        c[ch] = s.add(c[ch], s.mul(s.add(a[ch], b[ch]), p.weight[k]));
    }
    for (int ch = 0; ch < 4; ++ch) c[ch] = s.div(c[ch], p.kernel_sum);
    e.valid = s.valid;
  }
  e.uv = {u, v};
  e.rgba = c;
  return e;
}

// Edge rows only run in the base N=4129 batch: rows 4096..4128 are 33 edges.
static void boundary_liquify(Row &r, int b) {
  const float ulp0 = std::nextafter(0.f, -1.f);
  const float minus1ulp = std::nextafter(0.f, -1.f);
  switch (b) {
    case 0: r[0] = .5f; r[1] = .5f; r[9] = r[10] = 0.f; break;
    case 1: r[0] = 0.f; r[1] = .5f; break;
    case 2: r[0] = 1.f; r[1] = .5f; break;
    case 3: r[0] = minus1ulp; r[1] = .5f; break;
    case 4: r[0] = std::nextafter(1.f, 0.f); r[1] = .5f; break;
    case 5: r[0] = std::nextafter(0.f, 1.f); r[1] = .5f; break;
    case 6: r[0] = std::nextafter(1.f, 2.f); r[1] = .5f; break;
    case 7: r[0] = -0.f; r[1] = .5f; break;
    case 8: r[0] = .5f; r[1] = 0.f; break;
    case 9: r[0] = .5f; r[1] = 1.f; break;
    case 10: r[0] = .5f; r[1] = minus1ulp; break;
    case 11: r[0] = .5f; r[1] = std::nextafter(1.f, 0.f); break;
    case 12: r[0] = .5f; r[1] = std::nextafter(1.f, 2.f); break;
    case 13:
      r[0] = .5f; r[1] = .5f; r[2] = 1.f; r[9] = -.6f; r[10] = 0.f;
      break;
    case 14:
      r[0] = .5f; r[1] = .5f; r[2] = 1.f; r[9] = .6f; r[10] = 0.f;
      break;
    case 15:
      r[0] = .5f; r[1] = .5f; r[2] = 1.f; r[9] = std::nextafter(-.5f, -1.f);
      r[10] = 0.f;
      break;
    case 16:
      r[0] = .5f; r[1] = .5f; r[2] = 1.f; r[9] = std::nextafter(.5f, 0.f);
      r[10] = 0.f;
      break;
    case 17: r[2] = 0.f; r[9] = .1f; r[10] = .1f; break;
    case 18: r[2] = 0.f; r[9] = r[10] = 0.f; break;
    case 19: r[2] = inf(); r[9] = r[10] = 0.f; break;
    case 20: r[11] = inf(); r[12] = qnan(); break;
    case 21: r[9] = qnan(); break;
    case 22: r[9] = inf(); break;
    case 23: r[0] = qnan(); break;
    case 24: r[1] = inf(); break;
    case 25: r[0] = r[1] = .5f; r[2] = 1.f; r[3] = 0.f; r[9] = r[10] = 0.f; break;
    case 26: r[0] = r[1] = .5f; r[2] = 1.f; r[4] = 0.f; r[9] = r[10] = 0.f; break;
    case 27: r[0] = r[1] = .5f; r[3] = -1.f; r[9] = r[10] = 0.f; break;
    case 28: r[0] = r[1] = .5f; r[4] = inf(); r[9] = r[10] = 0.f; break;
    case 29: r[0] = r[1] = .5f; r[3] = qnan(); r[9] = r[10] = 0.f; break;
    case 30:
      r[0] = r[1] = .5f; r[2] = std::numeric_limits<float>::denorm_min();
      r[9] = 1.f; r[10] = 0.f;
      break;
    case 31:
      r[0] = .5f; r[1] = .5f; r[2] = -1.f; r[9] = -.2f; r[10] = 0.f;
      break;
    case 32:
      r[0] = .5f; r[1] = std::nextafter(1.f, 0.f); r[9] = r[10] = 0.f;
      break;
    default: (void)ulp0; break;
  }
}
static void boundary_mask(Row &r, int b) {
  switch (b) {
    case 0: r[0] = 0.f; r[1] = 0.f; break;
    case 1: r[0] = 1.f; r[1] = 1.f; break;
    case 2: r[0] = -0.f; r[1] = -0.f; break;
    case 3: r[0] = std::nextafter(0.f, -1.f); r[1] = std::nextafter(1.f, 2.f); break;
    case 4: r[0] = std::nextafter(0.f, 1.f); r[1] = std::nextafter(1.f, 0.f); break;
    case 5: r[0] = qnan(); r[1] = .5f; break;
    case 6: r[0] = .5f; r[1] = inf(); break;
    case 7: r[0] = inf(); r[1] = -inf(); break;
    case 8: r[0] = -1.f; r[1] = 2.f; break;
    case 9: r[0] = .25f; r[1] = .75f; break;
    case 10: r[2] = std::numeric_limits<float>::denorm_min(); break;
    case 11: r[2] = -5.f; r[3] = 3e4f; break;
    case 12: r[4] = -0.f; r[5] = -0.f; break;
    case 13: r[2] = std::numeric_limits<float>::max(); break;
    default: break;
  }
}

static std::vector<Row> rows(int count, bool liquify) {
  std::mt19937 rng(liquify ? 117u : 217u);
  std::uniform_real_distribution<float> x(-.25f, .6f);
  std::uniform_real_distribution<float> u01(0.f, 1.f);
  std::vector<Row> rr(count);
  for (int i = 0; i < count; ++i) {
    Row &r = rr[i];
    for (float &v : r) v = x(rng);
    r[0] = u01(rng);
    r[1] = u01(rng);
    if (liquify) {
      r[2] = .5f + u01(rng);
      r[3] = 17.f + 40.f * u01(rng);
      r[4] = 29.f + 40.f * u01(rng);
    }
    const int b = count == 4129 && i >= 4096 ? i - 4096 : -1;
    if (b >= 0) {
      if (liquify) boundary_liquify(r, b);
      else boundary_mask(r, b);
    }
  }
  return rr;
}

static Target target(const std::string &name) {
  Target t = get_host_target();
  t.set_feature(Target::StrictFloat);
  if (name == "cuda") {
    t.set_feature(Target::CUDA);
    t.set_feature(Target::CUDACapability86);
  } else if (name == "opencl") {
    t.set_feature(Target::OpenCL);
    t.set_feature(Target::CLDoubles);
  } else if (name != "cpu") {
    throw std::invalid_argument("target must be cpu/cuda/opencl");
  }
  return t;
}
static void schedule(Func &f, Var n, const Target &t) {
  if (t.has_gpu_feature()) {
    Var block, lane;
    f.gpu_tile(n, block, lane, 8, TailStrategy::GuardWithIf);
  } else {
    f.vectorize(n, 8, TailStrategy::GuardWithIf);
  }
}

struct Call { fp::UVExpr uv; fp::RGBA c; };

struct Exports {
  std::vector<Expr> values;
  void add(Expr v) { values.push_back(v); }
};
// One packed Buffer with the shared stage prefix bound once (tests/packed_outputs.h).
static Realization realize_packed(const Exports &ex, int count, const Target &t,
                                  Expr root, const Var &n) {
  Var column;
  Func f;
  f(n, column) = packed_outputs(column, ex.values, root);
  f.bound(column, 0, int(ex.values.size()));
  schedule(f, n, t);
  Realization out = f.realize({count, int(ex.values.size())}, t);
  out[0].copy_to_host();
  return out;
}

static constexpr int L_IN = 16, L_OUT = 16, L_UV = 20, L_VALID = 22;
static constexpr int L_WHITE = 23, L_TRACE = 24;

static void check_liquify(Realization &out, int count, const fp::Flags &f,
                          const std::vector<Row> &rr, int ntrace,
                          const std::string &tag) {
  Buffer<float> got = out[0];
  int invalid = 0;
  for (int row = 0; row < count; ++row) {
    const Expected e = oracle_liquify(rr[row], f);
    const bool actual = got(row, L_VALID) != 0.f;
    need(actual == e.valid, tag + " row " + std::to_string(row) + " validity");
    bool rejected = false;
    try { fp::check_valid(actual); } catch (const std::domain_error &) { rejected = true; }
    need(rejected == !e.valid, tag + " host validity check");
    for (int k = 0; k < L_IN; ++k)
      need(bits(got(row, k)) == bits(rr[row][k]), tag + " backend input copy bits");
    need(bits(got(row, L_WHITE)) == bits(e.white ? 1.f : 0.f), tag + " white bit");
    need((int)e.taps.size() == ntrace, tag + " constructed tap count");
    if (e.valid) {
      near(got(row, L_UV), e.uv[0], tag + " sample u");
      near(got(row, L_UV + 1), e.uv[1], tag + " sample v");
      if (e.white) {
        for (int k = 0; k < 4; ++k)
          need(bits(got(row, L_OUT + k)) == bits(1.f), tag + " white rgba bits");
      } else if (!f.catmull_rom) {
        const int t0 = f.warp_filed ? 1 : 0;
        for (int k = 0; k < 4; ++k)
          need(bits(got(row, L_OUT + k)) == bits(got(row, L_TRACE + 6 * t0 + 2 + k)),
               tag + " direct copy bits");
        for (int k = 0; k < 4; ++k)
          near(got(row, L_OUT + k), e.rgba[k], tag + " direct rgba");
      } else {
        for (int k = 0; k < 4; ++k)
          near(got(row, L_OUT + k), e.rgba[k], tag + " catmull rgba");
      }
      for (int k = 0; k < ntrace; ++k) {
        const bool unused_white = e.white && k >= (f.warp_filed ? 1 : 0);
        same(got(row, L_TRACE + 6 * k), e.taps[k].x, tag + " tap u", unused_white);
        same(got(row, L_TRACE + 6 * k + 1), e.taps[k].y, tag + " tap v", unused_white);
        for (int c = 0; c < 4; ++c)
          same(got(row, L_TRACE + 6 * k + 2 + c), e.taps[k].c[c],
               tag + " tap rgba", unused_white && c != 3);
      }
    }
    if (!e.valid) ++invalid;
  }
  std::cout << tag << " N=" << count << " PASS invalid=" << invalid << '\n';
}

static void run_liquify(int count, const fp::Flags &f, const Target &t) {
  const auto rr = rows(count, true);
  Buffer<float> input(count, LF);
  for (int n = 0; n < count; ++n)
    for (int k = 0; k < LF; ++k) input(n, k) = rr[n][k];
  ImageParam p(Float(32), 2);
  p.set(input);
  Var n;
  std::vector<Call> calls;
  fp::Sampler src = [&](Expr x, Expr y) {
    fp::RGBA c = expr_source(x, y, {p(n, 5), p(n, 6), p(n, 7), p(n, 8)});
    calls.push_back({fp::UVExpr{x, y}, c});
    return c;
  };
  fp::Sampler fld = [&](Expr x, Expr y) {
    fp::RGBA c = expr_field(x, y, {p(n, 9), p(n, 10), p(n, 11), p(n, 12)});
    calls.push_back({fp::UVExpr{x, y}, c});
    return c;
  };
  fp::Result r = fp::liquify_warp(src, fld, {p(n, 0), p(n, 1)}, p(n, 2),
                                  {p(n, 3), p(n, 4)}, f);
  const int expected = (f.warp_filed ? 1 : 0) + (f.catmull_rom ? 9 : 1);
  need((int)calls.size() == expected, "liquify callback construction count");
  Exports ex;
  for (int k = 0; k < LF; ++k) ex.add(p(n, k));
  for (int k = 0; k < 4; ++k) ex.add(r.rgba[k]);
  ex.add(r.sample_uv[0]);
  ex.add(r.sample_uv[1]);
  ex.add(cast<float>(r.valid));
  ex.add(cast<float>(r.white));
  for (const Call &c : calls) {
    ex.add(c.uv[0]);
    ex.add(c.uv[1]);
    for (const Expr &v : c.c) ex.add(v);
  }
  Realization out = realize_packed(ex, count, t, r.rgba[0], n);
  std::string tag = std::string("liquify-") +
      (t.has_feature(Target::CUDA) ? "cuda" : t.has_feature(Target::OpenCL) ? "opencl" : "cpu") +
      "-wf" + std::to_string(f.warp_filed) + "-pin" + std::to_string(f.pin_edges) +
      "-of" + std::to_string(f.only_fill_edges) + "-cat" + std::to_string(f.catmull_rom);
  check_liquify(out, count, f, rr, expected, tag);
}

static constexpr int M_IN = 8, M_OUT = 8, M_VALID = 12, M_TRACE = 13;

static void check_mask(Realization &out, int count, float radius, float width,
                       float height, int type, const std::vector<Row> &rr,
                       int ntrace, const std::string &tag, bool constant) {
  Buffer<float> got = out[0];
  int invalid = 0;
  for (int row = 0; row < count; ++row) {
    const Expected e = oracle_mask(rr[row], radius, width, height, type, constant);
    const bool actual = got(row, M_VALID) != 0.f;
    need(actual == e.valid, tag + " row " + std::to_string(row) + " validity");
    bool rejected = false;
    try { fp::check_valid(actual); } catch (const std::domain_error &) { rejected = true; }
    need(rejected == !e.valid, tag + " host validity check");
    for (int k = 0; k < M_IN; ++k)
      need(bits(got(row, k)) == bits(rr[row][k]), tag + " backend input copy bits");
    need((int)e.taps.size() == ntrace, tag + " constructed tap count");
    if (constant)
      for (int c = 0; c < 4; ++c)
        near(got(row, M_OUT + c), e.rgba[c], tag + " constant rgba despite invalid coords");
    if (e.valid) {
      for (int c = 0; c < 4; ++c) near(got(row, M_OUT + c), e.rgba[c], tag + " rgba");
      if (radius < 1.f)
        for (int c = 0; c < 4; ++c)
          need(bits(got(row, M_OUT + c)) == bits(got(row, M_TRACE + 2 + c)),
               tag + " early copy bits");
      for (int k = 0; k < ntrace; ++k) {
        same(got(row, M_TRACE + 6 * k), e.taps[k].x, tag + " tap u");
        same(got(row, M_TRACE + 6 * k + 1), e.taps[k].y, tag + " tap v");
        for (int c = 0; c < 4; ++c)
          same(got(row, M_TRACE + 6 * k + 2 + c), e.taps[k].c[c], tag + " tap rgba");
      }
    }
    if (!e.valid) ++invalid;
  }
  std::cout << tag << " N=" << count << " PASS invalid=" << invalid << '\n';
}

static void run_mask(int count, float radius, int type, float width, float height,
                     const Target &t, const std::vector<Row> *override_rows = nullptr,
                     bool constant = false) {
  const auto rr = override_rows ? *override_rows : rows(count, false);
  need(int(rr.size()) == count, "mask override row count");
  Buffer<float> input(count, MF);
  for (int n = 0; n < count; ++n)
    for (int k = 0; k < MF; ++k) input(n, k) = rr[n][k];
  ImageParam p(Float(32), 2);
  p.set(input);
  Var n;
  std::vector<Call> calls;
  fp::Sampler tex = [&](Expr x, Expr y) {
    const fp::RGBA context{p(n, 2), p(n, 3), p(n, 4), p(n, 5)};
    fp::RGBA c = constant ? context : expr_source(x, y, context);
    calls.push_back({fp::UVExpr{x, y}, c});
    return c;
  };
  int expected = 1;
  if (radius >= 1.f) {
    const OraclePlan op = oracle_plan(radius, width, height, type > 0);
    expected = 1 + 2 * int(op.displacement.size());
    // Independent plan oracle: the helper is only compared, never consulted.
    const mc::BlurPlan plan = mc::blur_plan(radius, width, height, type > 0);
    need(op.valid, "independent plan used intermediates finite");
    if (radius == 101.f)
      need(op.displacement.size() == 99, "radius 101 must replay 99 taps, not 100");
    if (radius == 100.f)
      need(op.displacement.size() == 100 && expected == 201,
           "radius 100 must replay 100 pairs / 201 samples");
    need(plan.displacement.size() == op.displacement.size(), "plan tap count");
    need(plan.weight.size() == op.weight.size(), "plan weight count");
    near(plan.kernel_sum, op.kernel_sum, "plan kernel sum");
    near(plan.step[0], op.step[0], "plan step x");
    near(plan.step[1], op.step[1], "plan step y");
    for (size_t k = 0; k < op.weight.size(); ++k) {
      near(plan.weight[k], op.weight[k], "plan weight");
      near(plan.displacement[k][0], op.displacement[k][0], "plan dis x");
      near(plan.displacement[k][1], op.displacement[k][1], "plan dis y");
    }
  }
  fp::MaskResult r = fp::mask_emergence(tex, {p(n, 0), p(n, 1)}, radius,
                                        width, height, type);
  need((int)calls.size() == expected, "mask callback construction count");
  Exports ex;
  for (int k = 0; k < MF; ++k) ex.add(p(n, k));
  for (int k = 0; k < 4; ++k) ex.add(r.rgba[k]);
  ex.add(cast<float>(r.valid));
  for (const Call &c : calls) {
    ex.add(c.uv[0]);
    ex.add(c.uv[1]);
    for (const Expr &v : c.c) ex.add(v);
  }
  Realization out = realize_packed(ex, count, t, r.rgba[0], n);
  std::string tag = std::string("mask-") +
      (t.has_feature(Target::CUDA) ? "cuda" : t.has_feature(Target::OpenCL) ? "opencl" : "cpu") +
      "-r" + std::to_string(bits(radius)) + "-t" + std::to_string(type) +
      "-w" + std::to_string(bits(width)) + "-h" + std::to_string(bits(height));
  check_mask(out, count, radius, width, height, type, rr, expected, tag, constant);
}

static void run_mask_probes(const Target &t, int probe) {
  std::vector<Row> rr(8);
  for (Row &r : rr) r = Row{.5f, .5f, .2f, .3f, .4f, .5f};
  if (probe == 0) {
    rr[0][2] = inf();
    rr[1][5] = qnan();
    rr[2][2] = std::numeric_limits<float>::max();
    for (int k = 0; k < 8; ++k)
      need(oracle_mask(rr[k], 1.f, 64.f, 64.f, 1).valid == (k >= 3),
           "independent used RGBA / pair-add overflow probe classification");
    run_mask(8, 1.f, 1, 64.f, 64.f, t, &rr);
    return;
  }
  rr[0][0] = std::numeric_limits<float>::max();
  if (probe == 1) {
    const float width = std::numeric_limits<float>::min();
    for (int k = 0; k < 8; ++k)
      need(oracle_mask(rr[k], 1.f, width, 64.f, 1, true).valid == (k != 0),
           "independent coordinate overflow hidden by finite constant callback");
    run_mask(8, 1.f, 1, width, 64.f, t, &rr, true);
    return;
  }
  // Early copy uses neither reciprocal sizes nor the Gaussian denominator.
  const float tiny = std::numeric_limits<float>::denorm_min();
  run_mask(8, -std::numeric_limits<float>::max(), 1, tiny, tiny, t, &rr, true);
}

static void negative_types() {
  fp::UVExpr uv{Expr(.5f), Expr(.5f)};
  fp::UVExpr size{Expr(64.f), Expr(64.f)};
  const fp::Flags off;
  fp::Flags field_on;
  field_on.warp_filed = true;
  fp::Sampler ok = [](Expr x, Expr y) { return fp::RGBA{x, y, Expr(.3f), Expr(.4f)}; };
  fp::Sampler bad = [](Expr x, Expr y) { return fp::RGBA{x, y, Expr(1), Expr(.4f)}; };
  auto reject = [&](const char *what, auto fn) {
    bool rejected = false;
    try { fn(); } catch (const Halide::Error &) { rejected = true; }
    catch (const std::exception &) { rejected = true; }
    need(rejected, std::string("negative probe accepted: ") + what);
  };
  // Legal F32x4 IR (int Ramp cast) and F64/Bool/Int32/undefined are all rejected.
  Expr vec = cast(Float(32, 4), Internal::Ramp::make(0, 1, 4));
  for (Expr b : {Expr(1), Expr(1.0), vec, Expr(), cast<bool>(true)}) {
    reject("uv", [&] { fp::liquify_warp(ok, ok, {b, Expr(.5f)}, Expr(1.f), size, off); });
    reject("uv v", [&] { fp::liquify_warp(ok, ok, {Expr(.5f), b}, Expr(1.f), size, off); });
    reject("mag", [&] { fp::liquify_warp(ok, ok, uv, b, size, off); });
    reject("size", [&] { fp::liquify_warp(ok, ok, uv, Expr(1.f), {b, Expr(1.f)}, off); });
    reject("size v", [&] { fp::liquify_warp(ok, ok, uv, Expr(1.f), {Expr(1.f), b}, off); });
    reject("src", [&] { fp::liquify_warp(bad, ok, uv, Expr(1.f), size, off); });
    for (int channel = 0; channel < 4; ++channel) {
      fp::Sampler bad_field = [=](Expr x, Expr y) {
        fp::RGBA c{x, y, Expr(.3f), Expr(.4f)};
        c[channel] = b;
        return c;
      };
      reject("field", [&] { fp::liquify_warp(ok, bad_field, uv, Expr(1.f), size, field_on); });
    }
    reject("mask uv", [&] { fp::mask_emergence(ok, {b, Expr(.5f)}, 1.f, 64.f, 64.f, 1); });
    reject("mask tex", [&] { fp::mask_emergence(bad, uv, 1.f, 64.f, 64.f, 1); });
  }
  reject("mag off", [&] { fp::liquify_warp(ok, ok, uv, Expr(1), size, off); });
  reject("missing src", [&] { fp::liquify_warp(fp::Sampler{}, ok, uv, Expr(1.f), size, off); });
  reject("missing field", [&] {
    fp::Flags on; on.warp_filed = true;
    fp::liquify_warp(ok, fp::Sampler{}, uv, Expr(1.f), size, on);
  });
  reject("missing mask", [&] { fp::mask_emergence(fp::Sampler{}, uv, 1.f, 64.f, 64.f, 1); });
  for (float badn : {qnan(), inf(), -inf()})
    reject("radius", [&] { fp::mask_emergence(ok, uv, badn, 64.f, 64.f, 1); });
  reject("width0", [&] { fp::mask_emergence(ok, uv, 1.f, 0.f, 64.f, 1); });
  reject("height0", [&] { fp::mask_emergence(ok, uv, 1.f, 64.f, 0.f, 1); });
  reject("widthinf", [&] { fp::mask_emergence(ok, uv, 1.f, inf(), 64.f, 1); });
  reject("heightnan", [&] { fp::mask_emergence(ok, uv, 1.f, 64.f, qnan(), 1); });
  reject("blur reciprocal overflow", [&] {
    fp::mask_emergence(ok, uv, 1.f, std::numeric_limits<float>::denorm_min(), 64.f, 1);
  });
  reject("blur Gaussian denominator overflow", [&] {
    fp::mask_emergence(ok, uv, 1.4e19f, 64.f, 64.f, 1);
  });
  // Positive construction only (no realize/JIT/lowering).
  (void)fp::liquify_warp(ok, bad, uv, Expr(inf()), size, off);
  (void)fp::liquify_warp(ok, fp::Sampler{}, uv, Expr(0.f), size, off);
  (void)fp::liquify_warp(ok, ok, uv, Expr(1.f), size, fp::Flags{true, true, true, true});
  (void)fp::mask_emergence(ok, uv, -1.f, 64.f, 64.f, -1);
  (void)fp::mask_emergence(ok, uv, 0.f, 64.f, 64.f, -1);
  (void)fp::mask_emergence(ok, uv, 0.f, std::numeric_limits<float>::denorm_min(),
                           std::numeric_limits<float>::denorm_min(), 1);
  (void)fp::mask_emergence(ok, uv, 1.f, 1.f, 1.f, 2);
  (void)fp::mask_emergence(ok, uv, 101.f, 641.f, 479.f, 1);
}

int main(int argc, char **argv) {
  if (argc != 3) {
    std::cerr << "usage: sampling_contract cpu|cuda|opencl export-directory\n";
    return 2;
  }
  int failed = 0;
  try { negative_types(); }
  catch (const Halide::Error &e) { std::cerr << "negative Halide: " << e.what() << '\n'; ++failed; }
  catch (const std::exception &e) { std::cerr << "negative: " << e.what() << '\n'; ++failed; }
  try {
    const Target t = target(argv[1]);
    const fs::path dir = argv[2];
    fs::create_directories(dir);
    for (int wf = 0; wf < 2; ++wf)
      for (int pin = 0; pin < 2; ++pin)
        for (int of = 0; of < 2; ++of)
          for (int cat = 0; cat < 2; ++cat) {
            const fp::Flags f{bool(wf), bool(pin), bool(of), bool(cat)};
            try { run_liquify(4129, f, t); }
            catch (const Halide::Error &e) { std::cerr << "liquify: " << e.what() << '\n'; ++failed; }
            catch (const std::exception &e) { std::cerr << "liquify: " << e.what() << '\n'; ++failed; }
          }
    const fp::Flags tails[] = {fp::Flags{}, fp::Flags{true, false, false, false},
                               fp::Flags{false, false, false, true},
                               fp::Flags{true, false, false, true}};
    for (const fp::Flags &f : tails)
      for (int n : {7, 8, 9}) {
        try { run_liquify(n, f, t); }
        catch (const Halide::Error &e) { std::cerr << "liquify tail: " << e.what() << '\n'; ++failed; }
        catch (const std::exception &e) { std::cerr << "liquify tail: " << e.what() << '\n'; ++failed; }
      }
    const float radii[] = {-1.f, 0.f, .25f, std::nextafter(1.f, 0.f), 1.f,
                           std::nextafter(1.f, 2.f)};
    for (float rad : radii)
      for (int type : {-1, 0, 1, 2}) {
        try { run_mask(8, rad, type, 641.f, 479.f, t); }
        catch (const Halide::Error &e) { std::cerr << "mask: " << e.what() << '\n'; ++failed; }
        catch (const std::exception &e) { std::cerr << "mask: " << e.what() << '\n'; ++failed; }
      }
    try { run_mask(4129, 0.f, 0, 641.f, 479.f, t); }
    catch (const Halide::Error &e) { std::cerr << "mask copy base: " << e.what() << '\n'; ++failed; }
    catch (const std::exception &e) { std::cerr << "mask copy base: " << e.what() << '\n'; ++failed; }
    try { run_mask(7, 0.f, -1, 641.f, 479.f, t); }
    catch (const Halide::Error &e) { std::cerr << "mask copy tail: " << e.what() << '\n'; ++failed; }
    catch (const std::exception &e) { std::cerr << "mask copy tail: " << e.what() << '\n'; ++failed; }
    try { run_mask(9, 0.f, 1, 641.f, 479.f, t); }
    catch (const Halide::Error &e) { std::cerr << "mask copy tail: " << e.what() << '\n'; ++failed; }
    catch (const std::exception &e) { std::cerr << "mask copy tail: " << e.what() << '\n'; ++failed; }
    try { run_mask(8, 100.f, 1, 641.f, 479.f, t); }
    catch (const Halide::Error &e) { std::cerr << "mask 100-pair: " << e.what() << '\n'; ++failed; }
    catch (const std::exception &e) { std::cerr << "mask 100-pair: " << e.what() << '\n'; ++failed; }
    for (int probe : {0, 1, 2}) {
      try { run_mask_probes(t, probe); }
      catch (const Halide::Error &e) { std::cerr << "mask finite-domain probe " << probe << ": " << e.what() << '\n'; ++failed; }
      catch (const std::exception &e) { std::cerr << "mask finite-domain probe " << probe << ": " << e.what() << '\n'; ++failed; }
    }
    for (int n : {7, 8, 9}) {
      try { run_mask(n, 101.f, 1, 641.f, 479.f, t); }
      catch (const Halide::Error &e) { std::cerr << "mask 99-tap: " << e.what() << '\n'; ++failed; }
      catch (const std::exception &e) { std::cerr << "mask 99-tap: " << e.what() << '\n'; ++failed; }
    }
  } catch (const Halide::Error &e) { std::cerr << e.what() << '\n'; ++failed; }
  catch (const std::exception &e) { std::cerr << e.what() << '\n'; ++failed; }
  return failed ? 1 : 0;
}
