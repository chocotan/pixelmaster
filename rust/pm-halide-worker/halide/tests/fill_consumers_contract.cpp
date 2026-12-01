#include "../generator/graph/fill_consumers.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>
using namespace Halide;
namespace fc = pixelmaster::graph::fill_consumers;
namespace fs = std::filesystem;
using Row = std::array<float, 16>;
using Color = std::array<float, 4>;
using Pair = std::array<float, 2>;
constexpr float ABS = 5e-5f;
constexpr int Fields = 16;
static const std::array<const char *, 4> RGBA_LABEL{"r", "g", "b", "a"};

// Independent oracle: volatile F32 steps with a per-step finiteness check that
// mirrors uv_remap::detail::Stage::let.
struct F32 {
  bool valid = true;
  float ck(float x) { valid = valid && std::isfinite(x); return x; }
  float add(float a, float b) { volatile float v = a + b; return ck(v); }
  float sub(float a, float b) { volatile float v = a - b; return ck(v); }
  float mul(float a, float b) { volatile float v = a * b; return ck(v); }
  float minv(float a, float b) { return ck(std::min(a, b)); }
};
static float absv(float x) { return std::fabs(x); }
static float clamp01(F32 &s, float x) { return s.ck(std::min(std::max(x, 0.f), 1.f)); }
static float inf() { return std::numeric_limits<float>::infinity(); }
static float qnan() { return std::numeric_limits<float>::quiet_NaN(); }

// Provided-source body shared by every consumer: rgb depends on the sample UV,
// alpha is the supplied context alpha (so exact HDR/negative values are testable).
static Color source(F32 &s, float x, float y, const float *c) {
  return {s.add(c[0], s.add(s.mul(x, .173f), s.mul(s.mul(y, y), .071f))),
          s.sub(s.add(c[1], s.mul(y, .219f)), s.mul(s.mul(x, y), .033f)),
          s.add(c[2], s.mul(s.mul(x, y), .087f)),
          s.ck(c[3])};
}
static float mask_g(F32 &s, float u, float v, float ctx) {
  return s.add(ctx, s.add(s.mul(u, .157f), s.mul(s.mul(v, v), .043f)));
}

struct Expected {
  Color rgba{};
  bool valid = true;
  bool selected = true;
  std::vector<float> trace;
};

static Expected oracle_backfill(const Row &r) {
  Expected e; F32 s; std::vector<float> &t = e.trace;
  float u = s.ck(r[0]), v = s.ck(r[1]);
  Color sc = source(s, u, v, &r[2]);
  t.insert(t.end(), {u, v, sc[0], sc[1], sc[2], sc[3]});
  Color bk = source(s, u, v, &r[6]);
  t.insert(t.end(), {u, v, bk[0], bk[1], bk[2], bk[3]});
  float a = sc[3];
  for (int k = 0; k < 3; ++k) e.rgba[k] = s.add(s.mul(bk[k], s.sub(1.f, a)), s.mul(sc[k], a));
  e.rgba[3] = s.ck(bk[3]);
  e.valid = s.valid;
  return e;
}
static Expected oracle_cutout(const Row &r) {
  Expected e; F32 s; std::vector<float> &t = e.trace;
  float u = s.ck(r[0]), v = s.ck(r[1]);
  float mu = s.ck(r[2]), mv = s.ck(r[3]);
  Color sc = source(s, u, v, &r[4]);
  float g = mask_g(s, mu, mv, r[8]);
  t.insert(t.end(), {u, v, sc[0], sc[1], sc[2], sc[3]});
  t.insert(t.end(), {mu, mv, g});
  e.rgba = {sc[0], sc[1], sc[2], s.minv(sc[3], s.sub(1.f, g))};
  e.valid = s.valid;
  return e;
}
static Expected oracle_lens(const Row &r) {
  Expected e; std::vector<float> &t = e.trace;
  F32 su;
  float ru0 = su.ck(r[0]), ru1 = su.ck(r[1]);
  float gu0 = su.ck(r[4]), gu1 = su.ck(r[5]);
  float bu0 = su.ck(r[8]), bu1 = su.ck(r[9]);
  // Independent trackers for only the channels the header selects.
  F32 sr;
  float rr = sr.add(r[12], sr.add(sr.mul(ru0, .173f), sr.mul(sr.mul(ru1, ru1), .071f)));
  F32 sa;
  float ra = sa.ck(r[15]);
  F32 sg;
  float gg = sg.sub(sg.add(r[13], sg.mul(gu1, .219f)), sg.mul(sg.mul(gu0, gu1), .033f));
  F32 sb;
  float bb = sb.add(r[14], sb.mul(sb.mul(bu0, bu1), .087f));
  t.insert(t.end(), {ru0, ru1, rr, ra});
  t.insert(t.end(), {gu0, gu1, gg});
  t.insert(t.end(), {bu0, bu1, bb});
  bool sample_valid = su.valid && sr.valid && sa.valid && sg.valid && sb.valid;
  F32 gd;
  float rz = gd.ck(r[2]), rw = gd.ck(r[3]);
  float gz = gd.ck(r[6]), gw = gd.ck(r[7]);
  float bz = gd.ck(r[10]), bw = gd.ck(r[11]);
  float rcz = clamp01(gd, rz), rcw = clamp01(gd, rw);
  float gcz = clamp01(gd, gz), gcw = clamp01(gd, gw);
  float bcz = clamp01(gd, bz), bcw = clamp01(gd, bw);
  float dx = gd.add(gd.add(absv(gd.sub(rz, rcz)), absv(gd.sub(gz, gcz))), absv(gd.sub(bz, bcz)));
  float dy = gd.add(gd.add(absv(gd.sub(rw, rcw)), absv(gd.sub(gw, gcw))), absv(gd.sub(bw, bcw)));
  e.selected = gd.add(dx, dy) < 0.001f;
  if (e.selected) {
    e.rgba = {rr, gg, bb, ra};
    e.valid = gd.valid && sample_valid;
  } else {
    e.rgba = {1.f, 1.f, 1.f, 1.f};
    e.valid = gd.valid;
  }
  return e;
}

enum class Fn { BackFill, CutOut, Lens };

static void boundary_backfill(Row &r, int b) {
  switch (b) {
    case 0: break;
    case 1: r[0] = -0.f; r[1] = 0.f; break;
    case 2: r[0] = 1.f; r[1] = 1.f; r[5] = .5f; break;
    case 3: r[0] = -.1f; r[1] = 1.1f; break;
    case 4: r[2] = -5.f; r[3] = 3e4f; break;
    case 5: r[5] = 0.f; break;
    case 6: r[5] = 1.f; break;
    case 7: r[5] = -0.f; break;
    case 8: r[5] = -1.f; break;
    case 9: r[5] = 2.f; break;
    case 10: r[9] = -0.f; break;
    case 11: r[9] = 3.5f; break;
    case 12: r[5] = inf(); break;
    case 13: r[6] = inf(); break;
    case 14: r[0] = qnan(); break;
    case 15: r[2] = std::numeric_limits<float>::max(); break;
    case 16: r[5] = std::numeric_limits<float>::max(); break;
    case 17: r[9] = std::numeric_limits<float>::max(); break;
    case 18: r[5] = std::numeric_limits<float>::denorm_min(); break;
    case 19: r[8] = -inf(); break;
    case 20: r[1] = qnan(); break;
    case 21: r[2] = -0.f; r[3] = -0.f; r[4] = -0.f; break;
    case 22: r[6] = -0.f; r[7] = -0.f; r[8] = -0.f; break;
    case 23: r[5] = 1.f; r[2] = -0.f; break;
    case 24: r[5] = 0.f; r[6] = std::numeric_limits<float>::max() / 2.f; break;
    case 25: r[5] = -2.f; r[2] = -0.f; break;
    case 26: r[5] = std::nextafter(1.f, 0.f); break;
    case 27: r[5] = std::nextafter(0.f, 1.f); break;
    case 28: r[2] = std::numeric_limits<float>::max(); r[5] = 2.f; break;
    case 29: r[2] = std::numeric_limits<float>::max(); r[5] = std::numeric_limits<float>::max(); break;
    case 30: r[5] = 1.f; r[3] = inf(); break;
    case 31: r[6] = -0.f; r[9] = -0.f; r[5] = 1.f; break;
    case 32:
      r[0] = .5f; r[1] = .5f; r[2] = -3.f; r[3] = 5.f; r[4] = -0.f;
      r[5] = 1.5f; r[6] = 2.f; r[7] = -2.f; r[8] = 0.f; r[9] = -.5f;
      break;
    default: break;
  }
}
static void boundary_cutout(Row &r, int b) {
  switch (b) {
    case 0: break;
    case 1: r[0] = -0.f; r[1] = 0.f; break;
    case 2: r[2] = 1.f; r[3] = 1.f; break;
    case 3: r[2] = -.1f; r[3] = 1.1f; break;
    case 4: r[8] = 0.f; break;
    case 5: r[8] = 1.f; break;
    case 6: r[8] = -0.f; break;
    case 7: r[8] = 2.f; break;
    case 8: r[8] = -1.f; break;
    case 9: r[9] = inf(); break;
    case 10: r[10] = qnan(); break;
    case 11: r[11] = -inf(); break;
    case 12: r[8] = inf(); break;
    case 13: r[8] = qnan(); break;
    case 14: r[7] = -0.f; break;
    case 15: r[7] = -1.f; break;
    case 16: r[7] = .25f; r[8] = .5f; break;
    case 17: r[4] = -5.f; r[5] = 3e4f; break;
    case 18: r[7] = inf(); break;
    case 19: r[0] = qnan(); break;
    case 20: r[2] = qnan(); break;
    case 21: r[4] = std::numeric_limits<float>::max(); break;
    case 22: r[7] = std::numeric_limits<float>::max(); r[8] = 0.f; break;
    case 23: r[7] = .3f; r[8] = std::nextafter(1.f, 0.f); break;
    case 24: r[8] = std::numeric_limits<float>::denorm_min(); break;
    case 25: r[7] = std::nextafter(1.f, 0.f); r[8] = 0.f; break;
    case 26: r[7] = 0.f; r[8] = -1.f; break;
    case 27: r[7] = -0.f; r[8] = 0.f; break;
    case 28: r[5] = -inf(); break;
    case 29: r[10] = qnan(); r[8] = .5f; break;
    case 30: r[7] = 2.f; r[8] = .5f; break;
    case 31: r[0] = 0.f; r[1] = 0.f; r[2] = 1.f; r[3] = 1.f; break;
    case 32: r[7] = 0.f; r[8] = std::numeric_limits<float>::max(); break;
    default: break;
  }
}
static void boundary_lens(Row &r, int b) {
  auto set_zw = [&](float z, float w) {
    r[2] = z; r[3] = w; r[6] = z; r[7] = w; r[10] = z; r[11] = w;
  };
  switch (b) {
    case 0: break;
    case 1: set_zw(0.f, 0.f); r[0] = .25f; r[1] = .75f; break;
    case 2: set_zw(1.f, 1.f); break;
    case 3: set_zw(std::nextafter(0.f, -1.f), std::nextafter(0.f, -1.f)); break;
    case 4: set_zw(std::nextafter(1.f, 2.f), std::nextafter(1.f, 2.f)); break;
    case 5: set_zw(-1.f, -1.f); break;
    case 6: set_zw(2.f, 2.f); break;
    case 7: r[2] = 0.f; r[3] = -0.f; break;
    // Guard distance is the amount clamping removed: use out-of-range values.
    case 8: r[2] = -.001f; break;
    case 9: r[2] = -std::nextafter(.001f, 0.f); break;
    case 10: r[2] = -std::nextafter(.001f, 1.f); break;
    case 11: r[3] = 1.001f; break;
    case 12: r[2] = qnan(); break;
    case 13: r[3] = inf(); break;
    case 14: r[12] = inf(); break;
    case 15: r[12] = inf(); set_zw(-1.f, -1.f); break;
    case 16: r[13] = qnan(); set_zw(-1.f, -1.f); break;
    case 17: r[14] = -inf(); break;
    case 18: r[15] = -0.f; break;
    case 19: r[15] = -3.f; break;
    case 20: r[12] = -5.f; r[13] = -3e4f; r[14] = 1e5f; break;
    case 21: r[2] = -0.f; r[3] = -0.f; r[6] = -0.f; r[7] = -0.f; r[10] = -0.f; r[11] = -0.f; break;
    case 22: r[2] = -.0002f; break;
    case 23: r[7] = -.0002f; break;
    case 24: r[10] = -.0002f; break;
    case 25: r[11] = -.0002f; break;
    case 26: r[2] = -.0003f; r[6] = -.0003f; r[10] = -.0003f; break;
    case 27: r[2] = -.0004f; r[6] = -.0004f; r[10] = -.0003f; break;
    case 28: r[0] = 0.f; r[1] = 1.f; r[4] = 1.f; r[5] = 0.f; r[8] = 0.f; r[9] = 0.f; break;
    case 29: r[11] = qnan(); break;
    case 30: r[15] = std::nextafter(0.f, -1.f); break;
    case 31:
      r[2] = 0.f; r[3] = 1.f; r[6] = 1.f; r[7] = 0.f;
      r[10] = std::nextafter(1.f, 0.f); r[11] = std::nextafter(0.f, 1.f);
      break;
    case 32: set_zw(3.f, -3.f); break;
    default: break;
  }
}

static std::vector<Row> rows(Fn fn, int count) {
  std::mt19937 rng(117u + unsigned(fn));
  std::uniform_real_distribution<float> u(0.f, 1.f);
  std::vector<Row> rr(count);
  for (int i = 0; i < count; ++i) {
    Row &r = rr[i];
    for (float &x : r) x = -.25f + .6f * u(rng);
    r[0] = u(rng); r[1] = u(rng);
    if (fn == Fn::BackFill) {
      r[5] = .2f + .6f * u(rng);
      r[9] = .2f + .6f * u(rng);
    } else if (fn == Fn::CutOut) {
      r[2] = u(rng); r[3] = u(rng);
      r[7] = .2f + .6f * u(rng);
      r[8] = .2f + .6f * u(rng);
    } else {
      for (int k = 0; k < 12; k += 4) {
        r[k] = u(rng); r[k + 1] = u(rng); r[k + 2] = .5f; r[k + 3] = .5f;
      }
      r[15] = .2f + .5f * u(rng);
    }
    int b = count <= 9 ? i : (i >= 4096 ? i - 4096 : -1);
    if (b >= 0) {
      if (fn == Fn::BackFill) boundary_backfill(r, b);
      else if (fn == Fn::CutOut) boundary_cutout(r, b);
      else boundary_lens(r, b);
    }
  }
  return rr;
}

static Target target(const std::string &name) {
  Target t = get_host_target();
  t.set_feature(Target::StrictFloat);
  if (name == "cuda") { t.set_feature(Target::CUDA); t.set_feature(Target::CUDACapability86); }
  else if (name == "opencl") { t.set_feature(Target::OpenCL); t.set_feature(Target::CLDoubles); }
  else if (name != "cpu") throw std::invalid_argument("target must be cpu/cuda/opencl");
  return t;
}
static void schedule(Func &f, Var n, const Target &t) {
  if (t.has_gpu_feature()) { Var block, lane; f.gpu_tile(n, block, lane, 8, TailStrategy::GuardWithIf); }
  else f.vectorize(n, 8, TailStrategy::GuardWithIf);
}
static uint32_t bits(float x) { uint32_t b; std::memcpy(&b, &x, 4); return b; }
static void need(bool b, const std::string &s) { if (!b) throw std::runtime_error(s); }
static void near(float actual, float expected, const std::string &where) {
  need(std::isfinite(actual) && std::isfinite(expected) && std::fabs(actual - expected) <= ABS,
       where + " fixed absolute tolerance");
}
static void checked(const std::string &where, float actual, float expected) {
  near(actual, expected, where);
}

// Same supplied-source algebra as the oracle, expressed through the shared Stage.
static fc::RGBA expression_source(fc::Stage &s, Expr x, Expr y, const std::array<Expr, 4> &c) {
  return {s.add(c[0], s.add(s.mul(x, .173f), s.mul(s.mul(y, y), .071f))),
          s.sub(s.add(c[1], s.mul(y, .219f)), s.mul(s.mul(x, y), .033f)),
          s.add(c[2], s.mul(s.mul(x, y), .087f)),
          c[3]};
}
static Expr expression_mask_g(fc::Stage &s, Expr u, Expr v, Expr ctx) {
  return s.add(ctx, s.add(s.mul(u, .157f), s.mul(s.mul(v, v), .043f)));
}

struct Exports {
  std::vector<Expr> values;
  std::vector<std::string> labels;
  int trace_base = 0;
  void add(Expr v, const std::string &label) { values.push_back(v); labels.push_back(label); }
};

static void compare(Realization &out, const Exports &ex, int count, Fn fn,
                    const std::vector<Row> &rr, const fs::path &csv_path) {
  auto value = [&](int row, int field) { Buffer<float> b = out[field]; return b(row); };
  std::ofstream csv(csv_path);
  csv << std::setprecision(9) << "row";
  for (size_t k = 0; k < ex.labels.size(); ++k) {
    if ((int)k == ex.trace_base) csv << ",oracle_valid";
    csv << ',' << ex.labels[k];
  }
  csv << '\n';
  int invalid = 0;
  for (int row = 0; row < count; ++row) {
    Expected e;
    int valid_field = 0, out_field = 0;
    switch (fn) {
      case Fn::BackFill: e = oracle_backfill(rr[row]); valid_field = Fields + 6; out_field = Fields + 2; break;
      case Fn::CutOut: e = oracle_cutout(rr[row]); valid_field = Fields + 6; out_field = Fields + 2; break;
      case Fn::Lens: e = oracle_lens(rr[row]); valid_field = Fields + 4; out_field = Fields; break;
    }
    bool actual = value(row, valid_field) != 0.f;
    need(actual == e.valid, ex.labels[0] + " row " + std::to_string(row) + " selected validity");
    bool rejected = false;
    try { fc::check_valid(actual); } catch (const std::domain_error &) { rejected = true; }
    need(rejected == !e.valid, "host validity check");
    for (int k = 0; k < Fields; ++k)
      need(bits(value(row, k)) == bits(rr[row][k]), "backend input copy bits");
    if (e.valid) {
      if (fn != Fn::Lens)
        for (int k = 0; k < 2; ++k)
          need(bits(value(row, out_field - 2 + k)) == bits(rr[row][k]), "exported sample UV bits");
      for (int k = 0; k < 4; ++k) checked("RGBA", value(row, out_field + k), e.rgba[k]);
      need((int)e.trace.size() == (int)ex.values.size() - ex.trace_base, "trace column count");
      for (size_t i = 0; i < e.trace.size(); ++i) {
        float expected = e.trace[i];
        float actual = value(row, ex.trace_base + (int)i);
        if (fn == Fn::Lens && !e.selected && !std::isfinite(expected)) {
          if (std::isnan(expected)) need(std::isnan(actual), "unselected trace NaN class");
          else need(std::isinf(actual) && std::signbit(actual) == std::signbit(expected),
                    "unselected trace infinity class/sign");
        } else {
          checked("trace", actual, expected);
        }
      }
      if (fn == Fn::BackFill)
        need(bits(value(row, out_field + 3)) == bits(value(row, ex.trace_base + 11)), "copied backup alpha bits");
      if (fn == Fn::CutOut)
        for (int k = 0; k < 3; ++k)
          need(bits(value(row, out_field + k)) == bits(value(row, ex.trace_base + 2 + k)), "copied source RGB bits");
      if (fn == Fn::Lens && e.selected) {
        need(bits(value(row, out_field + 0)) == bits(value(row, ex.trace_base + 2)), "copied R.r bits");
        need(bits(value(row, out_field + 1)) == bits(value(row, ex.trace_base + 6)), "copied G.g bits");
        need(bits(value(row, out_field + 2)) == bits(value(row, ex.trace_base + 9)), "copied B.b bits");
        need(bits(value(row, out_field + 3)) == bits(value(row, ex.trace_base + 3)), "copied R.a bits");
      }
    }
    if (fn == Fn::Lens && !e.selected)
      for (int k = 0; k < 4; ++k) need(bits(value(row, out_field + k)) == bits(1.f), "white arm exact bits");
    if (!e.valid) ++invalid;
    csv << row;
    for (size_t k = 0; k < ex.values.size(); ++k) {
      if ((int)k == ex.trace_base) csv << ',' << int(e.valid);
      csv << ',' << value(row, (int)k);
    }
    csv << '\n';
  }
  std::cout << "fill_" << int(fn) << " N=" << count << " PASS invalid=" << invalid << '\n';
}

static Realization pipeline(const Exports &ex, int count, const Target &t, const Var &n) {
  Func f;
  f(n) = Tuple(ex.values);
  schedule(f, n, t);
  Realization out = f.realize({count}, t);
  for (size_t k = 0; k < ex.values.size(); ++k) out[k].copy_to_host();
  return out;
}

static void run_backfill(int count, const Target &t, const fs::path &dir) {
  auto rr = rows(Fn::BackFill, count);
  Buffer<float> input(count, Fields);
  for (int n = 0; n < count; ++n) for (int k = 0; k < Fields; ++k) input(n, k) = rr[n][k];
  ImageParam p(Float(32), 2); p.set(input); Var n;
  fc::Stage scope;
  std::vector<fc::UVExpr> calls; std::vector<fc::RGBA> samples;
  fc::Sampler src_cb = [&](Expr x, Expr y) {
    calls.push_back(fc::UVExpr{x, y});
    fc::RGBA c = expression_source(scope, x, y, {p(n, 2), p(n, 3), p(n, 4), p(n, 5)});
    samples.push_back(c); return c;
  };
  fc::Sampler bck_cb = [&](Expr x, Expr y) {
    calls.push_back(fc::UVExpr{x, y});
    fc::RGBA c = expression_source(scope, x, y, {p(n, 6), p(n, 7), p(n, 8), p(n, 9)});
    samples.push_back(c); return c;
  };
  fc::Result r = fc::back_fill(src_cb, bck_cb, {p(n, 0), p(n, 1)}, &scope);
  need(calls.size() == 2, "backfill sampler invocation count");
  Exports ex;
  for (int k = 0; k < Fields; ++k) ex.add(p(n, k), "input" + std::to_string(k));
  ex.add(r.sample_uv[0], "sample_u");
  ex.add(r.sample_uv[1], "sample_v");
  for (int k = 0; k < 4; ++k) ex.add(r.rgba[k], std::string("out_") + RGBA_LABEL[k]);
  ex.add(cast<float>(r.valid), "valid");
  ex.trace_base = (int)ex.values.size();
  for (size_t i = 0; i < calls.size(); ++i) {
    const std::string pre = "tap" + std::to_string(i);
    ex.add(scope.seal(calls[i][0]), pre + "_u");
    ex.add(scope.seal(calls[i][1]), pre + "_v");
    for (int k = 0; k < 4; ++k) ex.add(scope.seal(samples[i][k]), pre + "_" + RGBA_LABEL[k]);
  }
  Realization out = pipeline(ex, count, t, n);
  compare(out, ex, count, Fn::BackFill, rr, dir / ("backfill_N" + std::to_string(count) + ".csv"));
}

static void run_cutout(int count, const Target &t, const fs::path &dir) {
  auto rr = rows(Fn::CutOut, count);
  Buffer<float> input(count, Fields);
  for (int n = 0; n < count; ++n) for (int k = 0; k < Fields; ++k) input(n, k) = rr[n][k];
  ImageParam p(Float(32), 2); p.set(input); Var n;
  fc::Stage scope;
  std::vector<fc::UVExpr> calls; std::vector<fc::RGBA> samples;
  fc::Sampler src_cb = [&](Expr x, Expr y) {
    calls.push_back(fc::UVExpr{x, y});
    fc::RGBA c = expression_source(scope, x, y, {p(n, 4), p(n, 5), p(n, 6), p(n, 7)});
    samples.push_back(c); return c;
  };
  fc::Sampler mask_cb = [&](Expr x, Expr y) {
    calls.push_back(fc::UVExpr{x, y});
    // The unused channels stay raw loads, so Inf/NaN there never enters the IR.
    fc::RGBA c{p(n, 9), expression_mask_g(scope, x, y, p(n, 8)), p(n, 10), p(n, 11)};
    samples.push_back(c); return c;
  };
  fc::Result r = fc::cut_out(src_cb, mask_cb, {p(n, 0), p(n, 1)}, {p(n, 2), p(n, 3)}, &scope);
  need(calls.size() == 2, "cutout sampler invocation count");
  Exports ex;
  for (int k = 0; k < Fields; ++k) ex.add(p(n, k), "input" + std::to_string(k));
  ex.add(r.sample_uv[0], "sample_u");
  ex.add(r.sample_uv[1], "sample_v");
  for (int k = 0; k < 4; ++k) ex.add(r.rgba[k], std::string("out_") + RGBA_LABEL[k]);
  ex.add(cast<float>(r.valid), "valid");
  ex.trace_base = (int)ex.values.size();
  ex.add(scope.seal(calls[0][0]), "src_u");
  ex.add(scope.seal(calls[0][1]), "src_v");
  for (int k = 0; k < 4; ++k) ex.add(scope.seal(samples[0][k]), std::string("src_") + RGBA_LABEL[k]);
  ex.add(scope.seal(calls[1][0]), "mask_u");
  ex.add(scope.seal(calls[1][1]), "mask_v");
  ex.add(scope.seal(samples[1][1]), "mask_g");
  Realization out = pipeline(ex, count, t, n);
  compare(out, ex, count, Fn::CutOut, rr, dir / ("cutout_N" + std::to_string(count) + ".csv"));
}

static void run_lens_rows(const std::vector<Row> &rr, const Target &t, const fs::path &dir,
                          const std::string &csv_name) {
  int count = (int)rr.size();
  Buffer<float> input(count, Fields);
  for (int n = 0; n < count; ++n) for (int k = 0; k < Fields; ++k) input(n, k) = rr[n][k];
  ImageParam p(Float(32), 2); p.set(input); Var n;
  fc::Stage scope;
  std::vector<fc::UVExpr> calls; std::vector<fc::RGBA> samples;
  fc::Sampler src_cb = [&](Expr x, Expr y) {
    calls.push_back(fc::UVExpr{x, y});
    // Own local Stage: unused channel arithmetic must not poison consumer validity.
    fc::Stage local;
    fc::RGBA c = expression_source(local, x, y, {p(n, 12), p(n, 13), p(n, 14), p(n, 15)});
    fc::RGBA sealed{local.seal(c[0]), local.seal(c[1]), local.seal(c[2]), local.seal(c[3])};
    samples.push_back(sealed); return sealed;
  };
  fc::Vec4 R{p(n, 0), p(n, 1), p(n, 2), p(n, 3)};
  fc::Vec4 G{p(n, 4), p(n, 5), p(n, 6), p(n, 7)};
  fc::Vec4 B{p(n, 8), p(n, 9), p(n, 10), p(n, 11)};
  fc::WarpResult r = fc::lens_warp(src_cb, R, G, B, &scope);
  need(calls.size() == 3, "lens sampler invocation count");
  Exports ex;
  for (int k = 0; k < Fields; ++k) ex.add(p(n, k), "input" + std::to_string(k));
  for (int k = 0; k < 4; ++k) ex.add(r.rgba[k], std::string("out_") + RGBA_LABEL[k]);
  ex.add(cast<float>(r.valid), "valid");
  ex.trace_base = (int)ex.values.size();
  ex.add(scope.seal(calls[0][0]), "R_u");
  ex.add(scope.seal(calls[0][1]), "R_v");
  ex.add(scope.seal(samples[0][0]), "R_r");
  ex.add(scope.seal(samples[0][3]), "R_a");
  ex.add(scope.seal(calls[1][0]), "G_u");
  ex.add(scope.seal(calls[1][1]), "G_v");
  ex.add(scope.seal(samples[1][1]), "G_g");
  ex.add(scope.seal(calls[2][0]), "B_u");
  ex.add(scope.seal(calls[2][1]), "B_v");
  ex.add(scope.seal(samples[2][2]), "B_b");
  Realization out = pipeline(ex, count, t, n);
  compare(out, ex, count, Fn::Lens, rr, dir / csv_name);
}

static void run_lens(int count, const Target &t, const fs::path &dir) {
  run_lens_rows(rows(Fn::Lens, count), t, dir, "lens_N" + std::to_string(count) + ".csv");
}

// Explicit producer-style rows; no anatomical claim. Rows 0..3 keep every
// selected channel finite while unused G.red overflows. Rows 4..5 make the
// selected R.red overflow and rows 6..7 the selected G.green, so exported
// validity must be false.
static void regression_lens_channels(const Target &t, const fs::path &dir) {
  std::vector<Row> rr(8);
  for (int i = 0; i < 8; ++i) {
    Row r{};
    r[0] = .5f; r[1] = .5f; r[2] = .5f; r[3] = .5f;
    r[4] = 0.f; r[5] = 1e20f; r[6] = .5f; r[7] = .5f;
    r[8] = .5f; r[9] = .5f; r[10] = .5f; r[11] = .5f;
    r[12] = .25f; r[13] = .5f; r[14] = .75f; r[15] = .5f;
    if (i >= 4 && i < 6) { r[0] = 0.f; r[1] = 1e20f; }
    if (i >= 6) { r[4] = 1e20f; r[5] = 1e20f; }
    rr[i] = r;
  }
  run_lens_rows(rr, t, dir, "lens_channels_N8.csv");
}

static void negative_types() {
  fc::UVExpr uv{Expr(.5f), Expr(.5f)};
  fc::Vec4 v4{Expr(.5f), Expr(.5f), Expr(.5f), Expr(.5f)};
  fc::Sampler ok = [](Expr x, Expr y) { return fc::RGBA{x, y, Expr(.3f), Expr(.4f)}; };
  fc::Sampler bad = [](Expr x, Expr y) { return fc::RGBA{x, y, Expr(1), Expr(.4f)}; };
  auto reject = [&](auto fn) {
    bool rejected = false;
    try { fn(); } catch (const Halide::Error &) { rejected = true; } catch (const std::exception &) { rejected = true; }
    need(rejected, "negative probe was accepted");
  };
  // Legal F32x4 IR and F64/Bool/Int32 operands must still be rejected.
  Expr vec = Internal::Cast::make(Float(32, 4), Internal::Ramp::make(Expr(0), Expr(1), 4));
  for (Expr badv : {Expr(1), Expr(1.0), vec, Expr(), Halide::cast<bool>(true)}) {
    reject([&] { fc::back_fill(ok, ok, {badv, Expr(.5f)}); });
    reject([&] { fc::back_fill(bad, ok, uv); });
    reject([&] { fc::back_fill(ok, bad, uv); });
    reject([&] { fc::cut_out(ok, ok, {badv, Expr(.5f)}, uv); });
    reject([&] { fc::cut_out(ok, ok, uv, {Expr(.5f), badv}); });
    reject([&] { fc::cut_out(bad, ok, uv, uv); });
    reject([&] { fc::cut_out(ok, bad, uv, uv); });
    reject([&] { fc::lens_warp(bad, v4, v4, v4); });
    for (int slot = 0; slot < 12; ++slot) {
      std::array<fc::Vec4, 3> coords{v4, v4, v4};
      coords[slot / 4][slot % 4] = badv;
      reject([&] { fc::lens_warp(ok, coords[0], coords[1], coords[2]); });
    }
  }
  reject([&] { fc::back_fill(fc::Sampler{}, ok, uv); });
  reject([&] { fc::back_fill(ok, fc::Sampler{}, uv); });
  reject([&] { fc::cut_out(fc::Sampler{}, ok, uv, uv); });
  reject([&] { fc::cut_out(ok, fc::Sampler{}, uv, uv); });
  reject([&] { fc::lens_warp(fc::Sampler{}, v4, v4, v4); });
  // Positive construction only (no realize/JIT/lowering).
  (void)fc::back_fill(ok, ok, uv);
  (void)fc::cut_out(ok, ok, uv, uv);
  (void)fc::lens_warp(ok, v4, v4, v4);
}

int main(int argc, char **argv) {
  if (argc != 3) { std::cerr << "usage: fill_contract cpu|cuda|opencl export-directory\n"; return 2; }
  int failed = 0;
  try { negative_types(); }
  catch (const Halide::Error &e) { std::cerr << "negative Halide: " << e.what() << '\n'; ++failed; }
  catch (const std::exception &e) { std::cerr << "negative: " << e.what() << '\n'; ++failed; }
  try {
    Target t = target(argv[1]);
    fs::path dir = argv[2];
    fs::create_directories(dir);
    for (int n : {4129, 8, 7, 9}) {
      struct Job { const char *name; void (*run)(int, const Target &, const fs::path &); };
      const Job jobs[] = {{"backfill", run_backfill}, {"cutout", run_cutout}, {"lens", run_lens}};
      for (const Job &job : jobs) {
        try { job.run(n, t, dir); }
        catch (const Halide::Error &e) { std::cerr << job.name << " N=" << n << " Halide: " << e.what() << '\n'; ++failed; }
        catch (const std::exception &e) { std::cerr << job.name << " N=" << n << ": " << e.what() << '\n'; ++failed; }
      }
    }
    try { regression_lens_channels(t, dir); }
    catch (const Halide::Error &e) { std::cerr << "lens_channels Halide: " << e.what() << '\n'; ++failed; }
    catch (const std::exception &e) { std::cerr << "lens_channels: " << e.what() << '\n'; ++failed; }
  } catch (const Halide::Error &e) { std::cerr << e.what() << '\n'; ++failed; }
  catch (const std::exception &e) { std::cerr << e.what() << '\n'; ++failed; }
  return failed ? 1 : 0;
}
