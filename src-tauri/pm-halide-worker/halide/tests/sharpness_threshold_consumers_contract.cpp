#include "../generator/graph/sharpness_threshold_consumers.h"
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
namespace st = pixelmaster::graph::sharpness_threshold_consumers;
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
  float maxf(float a, float b) { float ua = use(a), ub = use(b); return ua > ub ? ua : ub; }
  float absf(float a) { float ua = use(a); return std::fabs(ua); }
  float clampf(float x, float lo, float hi) {
    float ux = use(x);
    return ux < lo ? lo : (ux > hi ? hi : ux);
  }
};

enum : int { U = 0, V = 1, P0 = 2, P1 = 3, P2 = 4, W = 5 };
using Row = std::array<float, W>;
struct Out { std::array<float, 4> rgba{}; bool valid = true; std::array<bool, 4> exact{}; };

static std::array<float, 4> sample_src(F32 &f, float u, float v) {
  return {f.use(u), f.use(v), f.mul(f.add(u, v), 0.5f), f.add(f.mul(u, 0.25f), 0.5f)};
}
static std::array<float, 3> sample_base(F32 &f, float u, float v) {
  return {f.mul(u, 0.9f), f.add(v, 0.1f), f.sub(u, f.mul(v, 0.5f))};
}
static std::array<float, 3> sample_blur(F32 &f, float u, float v) {
  return {f.mul(u, 0.6f), f.sub(v, 0.05f), f.mul(v, 0.4f)};
}

static Out oracle_sharpness(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  auto src = sample_src(f, u, v);
  auto base = sample_base(f, u, v);
  auto blur = sample_blur(f, u, v);
  float alpha = f.use(r[P0]), thresh = f.use(r[P1]), factor = f.use(r[P2]);
  float oma = f.sub(1.f, alpha);
  Out o;
  for (int k = 0; k < 3; ++k) {
    float diff = f.sub(base[k], blur[k]);
    float nd = f.maxf(f.sub(f.use(-diff), thresh), 0.f);
    float pd = f.maxf(f.sub(diff, thresh), 0.f);
    float d2 = f.sub(pd, nd);
    float res = f.clampf(f.add(src[k], f.mul(factor, d2)), 0.f, 1.f);
    o.rgba[k] = f.add(f.mul(src[k], oma), f.mul(res, alpha));
  }
  o.rgba[3] = src[3];
  o.valid = f.valid;
  o.exact = {false, false, false, true};
  return o;
}

static float oracle_hard_thresh(F32 &f, float val, float low, float high) {
  if (!f.valid) return 0.f;
  if (val <= low || val > high) return 0.f;
  float num = f.sub(val, low);
  float den = f.maxf(f.sub(1.f, low), 1e-6f);
  return f.div(num, den);
}

static Out oracle_light_threshold(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  auto src = sample_src(f, u, v);
  float low = f.use(r[P0]), high = f.use(r[P1]);
  float hr = oracle_hard_thresh(f, src[0], low, high);
  float hg = oracle_hard_thresh(f, src[1], low, high);
  float hb = oracle_hard_thresh(f, src[2], low, high);
  float sum_orig = f.maxf(f.add(f.add(src[0], src[1]), src[2]), 1e-6f);
  float sum_th = f.add(f.add(hr, hg), hb);
  float scale = f.div(sum_th, sum_orig);
  Out o;
  for (int k = 0; k < 3; ++k) o.rgba[k] = f.mul(src[k], scale);
  o.rgba[3] = src[3];
  o.valid = f.valid;
  o.exact = {false, false, false, true};
  return o;
}

static Out oracle_lbs_blend(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  auto small = sample_base(f, u, v);
  auto big = sample_src(f, u, v);
  float depth = f.mul(u, 0.6f); // sample_blur.r
  float dm = f.use(r[P0]), dt = f.use(r[P1]), er = f.use(r[P2]);
  float diff = f.absf(f.sub(depth, dm));
  float alpha = f.clampf(f.mul(f.sub(diff, dt), er), 0.f, 1.f);
  float oma = f.sub(1.f, alpha);
  Out o;
  for (int k = 0; k < 3; ++k) o.rgba[k] = f.add(f.mul(big[k], oma), f.mul(small[k], alpha));
  o.rgba[3] = big[3];
  o.valid = f.valid;
  o.exact = {false, false, false, true};
  return o;
}

static std::vector<Row> rows() {
  std::mt19937 g(12602);
  std::uniform_real_distribution<float> uv(-0.2f, 1.2f), p0(0.0f, 1.0f), p1(0.0f, 1.0f), p2(-2.0f, 4.0f);
  std::vector<Row> a(N);
  for (int n = 0; n < N; ++n) {
    Row &r = a[n];
    r = {0.3f, 0.6f, 0.5f, 0.1f, 1.5f};
    if (n >= B) {
      r[U] = uv(g); r[V] = uv(g); r[P0] = p0(g); r[P1] = p1(g); r[P2] = p2(g);
    } else {
      switch (n) {
        case 0: r = {0.f, 0.f, 0.f, 0.f, 0.f}; break;
        case 1: r = {1.f, 1.f, 1.f, 1.f, 2.f}; break;
        case 2: r = {0.5f, 0.5f, 0.5f, 0.5f, 1.f}; break; // exact boundary value == low == high
        case 3: r = {0.2f, 0.8f, 0.9999995f, 1.0f, 3.f}; break; // 1.0 - low < 1e-6 clamp
        case 4: r = {0.2f, 0.8f, 0.8f, 0.2f, 2.f}; break; // low > high
        case 5: r = {std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.5f, 0.1f, 1.f}; break;
        case 6: r = {0.5f, std::numeric_limits<float>::infinity(), 0.5f, 0.1f, 1.f}; break;
        case 7: r = {0.5f, 0.5f, 0.5f, 0.1f, std::numeric_limits<float>::quiet_NaN()}; break;
        case 8: r = {1e38f, 1e38f, 0.5f, 0.1f, 1.f}; break;
        case 9: r = {-0.5f, -0.5f, 0.2f, 0.9f, 5.f}; break; // sumOriginal <= 0 clamped to 1e-6
        default:
          r[U] = std::nextafter(0.5f, 1.f);
          r[V] = std::nextafter(0.5f, 0.f);
          r[P0] = 0.05f * float(n % 20);
          r[P1] = 0.05f * float((n + 7) % 20);
          r[P2] = 0.25f * float((n % 12) - 4);
          break;
      }
    }
  }
  return a;
}

static void check_api_rejections() {
  bool threw = false;
  try { st::check_valid(false); } catch (const std::domain_error &) { threw = true; }
  need(threw, "check_valid(false) must throw");
  st::check_valid(true);
  auto dummy = [](Expr u, Expr v) -> st::RGBA { return {u, v, u, v}; };
  threw = false;
  try { st::sharpness(st::Sampler{}, dummy, dummy, {Expr(0.f), Expr(0.f)}, Expr(1.f), Expr(0.f), Expr(1.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing sampler in sharpness must throw");
  threw = false;
  try { st::light_threshold(st::Sampler{}, {Expr(0.f), Expr(0.f)}, Expr(0.f), Expr(1.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing sampler in light_threshold must throw");
  threw = false;
  try { st::lbs_blend(dummy, dummy, st::Sampler{}, {Expr(0.f), Expr(0.f)}, Expr(0.5f), Expr(0.1f), Expr(2.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing sampler in lbs_blend must throw");
  threw = false;
  try {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    st::light_threshold(dummy, {vec, Expr(0.f)}, Expr(0.f), Expr(1.f));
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
  auto tex_src = [&](Expr u, Expr v) -> st::RGBA { return {u, v, (u + v) * 0.5f, u * 0.25f + 0.5f}; };
  auto tex_base_rgb = [&](Expr u, Expr v) -> st::RGBA { return {u * 0.9f, v + 0.1f, u - v * 0.5f, poison_nan}; };
  auto tex_blur_rgb = [&](Expr u, Expr v) -> st::RGBA { return {u * 0.6f, v - 0.05f, v * 0.4f, poison_nan}; };
  auto tex_mask_r = [&](Expr u, Expr /*v*/) -> st::RGBA { return {u * 0.6f, poison_nan, poison_nan, poison_nan}; };

  st::Result res;
  if (which == 0) res = st::sharpness(tex_src, tex_base_rgb, tex_blur_rgb, {rd(U), rd(V)}, rd(P0), rd(P1), rd(P2));
  else if (which == 1) res = st::light_threshold(tex_src, {rd(U), rd(V)}, rd(P0), rd(P1));
  else res = st::lbs_blend(tex_base_rgb, tex_src, tex_mask_r, {rd(U), rd(V)}, rd(P0), rd(P1), rd(P2));

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  Func out("sharpness_threshold_runtime");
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

  static const char *names[3] = {"sharpness", "light_threshold", "lbs_blend"};
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = (which == 0) ? oracle_sharpness(input[n])
          : (which == 1) ? oracle_light_threshold(input[n])
                         : oracle_lbs_blend(input[n]);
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
    for (int w = 0; w < 3; ++w) run(w, t, bk, dir);
  } catch (const Halide::Error &e) {
    std::cerr << "Halide " << e.what() << "\n";
    return 1;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  return 0;
}
