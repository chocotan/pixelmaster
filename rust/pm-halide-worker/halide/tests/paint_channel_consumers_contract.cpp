#include "../generator/graph/paint_channel_consumers.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>
using namespace Halide;
namespace pc = pixelmaster::graph::paint_channel_consumers;
constexpr int N = 4129, B = 33;
constexpr float TOL = 5e-5f;
static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static void need(bool b, const std::string &s) { if (!b) throw std::runtime_error(s); }

struct F32 {
  bool valid = true;
  float use(float x) { valid = valid && std::isfinite(x); return x; }
  float add(float a, float b) { volatile float r = a + b; return use(r); }
  float sub(float a, float b) { volatile float r = a - b; return use(r); }
  float mul(float a, float b) { volatile float r = a * b; return use(r); }
  float div(float a, float b) {
    if (!std::isfinite(b) || b == 0.f) { valid = false; return 0.f; }
    volatile float r = a / b;
    return use(r);
  }
  float minf(float a, float b) { float ua = use(a), ub = use(b); return ua < ub ? ua : ub; }
  float clampf(float x, float lo, float hi) {
    float ux = use(x);
    return ux < lo ? lo : (ux > hi ? hi : ux);
  }
  float sqrtf_pos(float x) {
    float ux = use(x);
    if (!valid || ux < 0.f) { valid = false; return 0.f; }
    volatile float r = std::sqrt(ux);
    return use(r);
  }
};

enum : int { U = 0, V = 1, US = 2, VS = 3, OP = 4, AL = 5, EM = 6, REV = 7, W = 8 };
using Row = std::array<float, W>;
struct Out { std::array<float, 4> rgba{}; bool valid = true; std::array<bool, 4> exact{}; };

static std::array<float, 4> sample_src(F32 &f, float u, float v) {
  return {f.use(u), f.use(v), f.add(u, v), f.sub(u, v)};
}
static Out oracle_paint_base(const Row &r) {
  F32 f; float u = f.use(r[US]), v = f.use(r[VS]);
  auto c = sample_src(f, u, v);
  return {c, f.valid, {true, true, true, true}};
}

static Out oracle_patch_copy(const Row &r) {
  F32 f; float u = f.use(r[U]), v = f.use(r[V]);
  auto c = sample_src(f, u, v);
  return {c, f.valid, {true, true, true, true}};
}

static Out oracle_single_channel(const Row &r, pc::LimitMode mode) {
  F32 f;
  float u = f.use(r[U]);
  (void)f.use(r[V]);
  float mask = f.use(u); // sample_src.r
  float op = f.use(r[OP]), alpha = f.use(r[AL]);
  if (mode != pc::LimitMode::None) {
    float us = f.use(r[US]), vs = f.use(r[VS]);
    float lim_raw = (mode == pc::LimitMode::WithAlpha) ? f.add(vs, 0.25f) : f.mul(us, 0.5f);
    int rev = int(r[REV]);
    float lim_val = (rev == 1) ? f.sub(1.f, lim_raw) : lim_raw;
    alpha = f.minf(alpha, lim_val);
  }
  float out_r = f.mul(f.mul(op, mask), alpha);
  return {{out_r, 0.f, 0.f, 1.f}, f.valid, {false, true, true, true}};
}

static Out oracle_smooth_single_channel(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]), alpha = f.use(r[AL]), em_u = f.use(r[EM]);
  float dx = f.sub(u, 0.5f), dy = f.sub(v, 0.5f);
  float r2 = f.add(f.mul(dx, dx), f.mul(dy, dy));
  float root = f.sqrtf_pos(r2);
  float dist = f.sub(0.5f, root);
  float em_r = f.mul(em_u, 0.5f);
  float mask = 1.f;
  if (f.valid && em_r > dist) {
    if (!(em_r > 0.f)) {
      f.valid = false;
    } else {
      float t = f.clampf(f.div(dist, em_r), 0.f, 1.f);
      float ss = f.mul(f.mul(t, t), f.sub(3.f, f.mul(2.f, t)));
      mask = f.mul(ss, ss);
    }
  }
  float out_r = f.mul(mask, alpha);
  return {{out_r, 0.f, 0.f, 1.f}, f.valid, {false, true, true, true}};
}

static Out oracle_luma_to_alpha(const Row &r) {
  F32 f; float u = f.use(r[U]), v = f.use(r[V]);
  float c0 = f.use(u), c1 = f.use(v), c2 = f.add(u, v);
  float luma = f.add(f.add(f.mul(c0, 0.2989f), f.mul(c1, 0.5870f)), f.mul(c2, 0.1140f));
  return {{c0, c1, c2, luma}, f.valid, {true, true, true, false}};
}

static std::vector<Row> rows() {
  std::mt19937 g(12601);
  std::uniform_real_distribution<float> u(-0.4f, 1.4f), p(0.0f, 1.0f), em(0.02f, 1.2f);
  std::vector<Row> a(N);
  for (int n = 0; n < N; ++n) {
    Row &r = a[n];
    r = {0.25f, 0.5f, 0.3f, 0.6f, 0.8f, 0.7f, 0.4f, float(n % 2)};
    if (n >= B) {
      r[U] = u(g); r[V] = u(g); r[US] = u(g); r[VS] = u(g);
      r[OP] = p(g); r[AL] = p(g); r[EM] = em(g); r[REV] = float(n % 2);
    } else {
      switch (n) {
        case 0: r = {0.5f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.f}; break; // center with em=0 -> valid
        case 1: r = {0.0f, 0.0f, 0.25f, 0.75f, 1.0f, 1.0f, 0.0f, 1.f}; break; // corner with em=0 -> smooth invalid
        case 2: r = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, -0.2f, 0.f}; break; // center with em<0 -> valid
        case 3: r = {0.0f, 0.0f, 0.1f, 0.2f, 0.5f, 0.5f, -0.2f, 1.f}; break; // corner with em<0 -> smooth invalid
        case 4: r = {0.2f, 0.8f, std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.5f, 0.5f, 0.5f, 0.f}; break;
        case 5: r = {0.2f, 0.8f, 0.4f, std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.5f, 0.5f, 1.f}; break;
        case 6: r = {std::numeric_limits<float>::infinity(), 0.5f, 0.2f, 0.3f, 0.5f, 0.5f, 0.5f, 0.f}; break;
        case 7: r = {1e38f, 1.0f, 0.2f, 0.3f, 0.5f, 0.5f, 0.5f, 0.f}; break;
        case 8: r = {0.5f, 0.5f, 0.5f, 0.5f, 1.0f, 1.0f, 1.0f, 1.f}; break;
        case 9: r = {0.9f, 0.5f, 0.2f, 0.8f, 0.75f, 0.6f, 0.3f, 0.f}; break;
        default:
          r[U] = std::nextafter(0.5f, 1.0f);
          r[V] = std::nextafter(0.5f, 0.0f);
          r[EM] = 0.25f + 0.02f * float(n - 10);
          break;
      }
    }
  }
  return a;
}

static void check_api_rejections() {
  bool threw = false;
  try { pc::check_valid(false); } catch (const std::domain_error &) { threw = true; }
  need(threw, "check_valid(false) must throw");
  pc::check_valid(true);
  threw = false;
  try { pc::paint_base(pc::Sampler{}, {Expr(0.f), Expr(0.f)}); } catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing sampler must throw");
  threw = false;
  auto dummy = [](Expr u, Expr v) -> pc::RGBA { return {u, v, u, v}; };
  try {
    pc::single_channel(dummy, pc::Sampler{}, {Expr(0.f), Expr(0.f)}, {Expr(0.f), Expr(0.f)},
                       Expr(1.f), Expr(1.f), pc::LimitMode::WithAlpha, Expr(0));
  } catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing limit sampler for WithAlpha must throw");
  threw = false;
  try {
    pc::single_channel(dummy, dummy, {Expr(0.f), Expr(0.f)}, {Expr(0.f), Expr(0.f)},
                       Expr(1.f), Expr(1.f), static_cast<pc::LimitMode>(99), Expr(0));
  } catch (const std::invalid_argument &) { threw = true; }
  need(threw, "invalid LimitMode must throw");
  threw = false;
  try {
    pc::single_channel(dummy, dummy, {Expr(0.f), Expr(0.f)}, {Expr(0.f), Expr(0.f)},
                       Expr(1.f), Expr(1.f), pc::LimitMode::WithRed, Expr(1.0f));
  } catch (const std::invalid_argument &) { threw = true; }
  need(threw, "float u_reverseLimitArea must throw");
  // Vector type rejection probe
  threw = false;
  try {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    pc::smooth_single_channel({vec, Expr(0.f)}, Expr(1.f), Expr(0.5f));
  } catch (const std::invalid_argument &) { threw = true; }
  need(threw, "vector Expr must throw");
}

static void run(int which, const Target &t, const std::string &backend, const std::string &dir) {
  auto input = rows();
  Buffer<float> data(W, N);
  for (int n = 0; n < N; ++n)
    for (int k = 0; k < W; ++k) data(k, n) = input[n][k];
  ImageParam in(Float(32), 2);
  in.set(data);
  Var x("x"), c("c");
  auto rd = [&](int k) { return in(k, x); };
  Expr poison_nan = std::numeric_limits<float>::quiet_NaN();
  auto tex_full = [&](Expr u, Expr v) -> pc::RGBA { return {u, v, u + v, u - v}; };
  auto tex_r_only = [&](Expr u, Expr /*v*/) -> pc::RGBA { return {u, poison_nan, poison_nan, poison_nan}; };
  auto tex_rgb_only = [&](Expr u, Expr v) -> pc::RGBA { return {u, v, u + v, poison_nan}; };
  auto tex_lim_a = [&](Expr /*u*/, Expr v) -> pc::RGBA { return {poison_nan, poison_nan, poison_nan, v + 0.25f}; };
  auto tex_lim_r = [&](Expr u, Expr /*v*/) -> pc::RGBA { return {u * 0.5f, poison_nan, poison_nan, poison_nan}; };

  pc::Result res;
  if (which == 0) res = pc::paint_base(tex_full, {rd(US), rd(VS)});
  else if (which == 1) res = pc::patch_copy(tex_full, {rd(U), rd(V)});
  else if (which == 2) res = pc::single_channel(tex_r_only, pc::Sampler{}, {rd(U), rd(V)}, {rd(US), rd(VS)}, rd(OP), rd(AL), pc::LimitMode::None, Expr(0));
  else if (which == 3) res = pc::single_channel(tex_r_only, tex_lim_a, {rd(U), rd(V)}, {rd(US), rd(VS)}, rd(OP), rd(AL), pc::LimitMode::WithAlpha, cast<int32_t>(rd(REV)));
  else if (which == 4) res = pc::single_channel(tex_r_only, tex_lim_r, {rd(U), rd(V)}, {rd(US), rd(VS)}, rd(OP), rd(AL), pc::LimitMode::WithRed, cast<int32_t>(rd(REV)));
  else if (which == 5) res = pc::smooth_single_channel({rd(U), rd(V)}, rd(AL), rd(EM));
  else res = pc::luma_to_alpha(tex_rgb_only, {rd(U), rd(V)});

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  Func out("paint_channel_runtime");
  out(x, c) = mux(c, vals);
  out.bound(c, 0, 5);
  if (t.has_gpu_feature()) {
    Var xo, xi;
    out.gpu_tile(x, xo, xi, 64, TailStrategy::GuardWithIf);
  } else {
    out.vectorize(x, 8, TailStrategy::GuardWithIf);
  }
  Buffer<float> a(N, 5);
  out.realize(a, t);
  a.copy_to_host();

  static const char *names[7] = {
      "paint_base", "patch_copy", "single_channel_none",
      "single_channel_limit_alpha", "single_channel_limit_red",
      "smooth_single_channel", "luma_to_alpha"};
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = (which == 0) ? oracle_paint_base(input[n])
          : (which == 1) ? oracle_patch_copy(input[n])
          : (which == 2) ? oracle_single_channel(input[n], pc::LimitMode::None)
          : (which == 3) ? oracle_single_channel(input[n], pc::LimitMode::WithAlpha)
          : (which == 4) ? oracle_single_channel(input[n], pc::LimitMode::WithRed)
          : (which == 5) ? oracle_smooth_single_channel(input[n])
                         : oracle_luma_to_alpha(input[n]);
    uint32_t exp_valid = e.valid ? bits(1.f) : bits(0.f);
    if (bits(a(n, 4)) != exp_valid) { ++failures; continue; }
    if (!e.valid) continue;
    for (int k = 0; k < 4; ++k) {
      if (e.exact[k]) {
        if (bits(a(n, k)) != bits(e.rgba[k])) ++failures;
        continue;
      }
      double err = std::fabs(double(a(n, k)) - double(e.rgba[k]));
      maxerr = std::max(maxerr, err);
      if (err > TOL) ++failures;
    }
  }
  if (!dir.empty()) {
    std::filesystem::create_directories(dir);
    std::ofstream j(dir + "/" + std::string(names[which]) + "_" + backend + ".json");
    j << "{\"backend\":\"" << backend << "\",\"mode\":\"" << names[which]
      << "\",\"failures\":" << failures << ",\"max_abs_error\":" << maxerr << "}\n";
    need(!j.fail(), "export close");
  }
  std::cout << names[which] << " " << backend << " failures=" << failures << " max_abs=" << maxerr << "\n";
  need(failures == 0, std::string("runtime comparison failed for ") + names[which]);
}

int main(int argc, char **argv) {
  if (argc != 2 && argc != 3) return 2;
  std::string bk = argv[1], dir = argc == 3 ? argv[2] : "";
  if (bk != "cpu" && bk != "cuda" && bk != "opencl") return 2;
  Target t = get_host_target().with_feature(Target::StrictFloat);
  if (bk == "cuda") t = t.with_feature(Target::CUDA).with_feature(Target::CUDACapability86);
  if (bk == "opencl") t = t.with_feature(Target::OpenCL).with_feature(Target::CLDoubles);
  try {
    check_api_rejections();
    for (int w = 0; w < 7; ++w) run(w, t, bk, dir);
  } catch (const Halide::Error &e) {
    std::cerr << "Halide " << e.what() << "\n";
    return 1;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  return 0;
}
