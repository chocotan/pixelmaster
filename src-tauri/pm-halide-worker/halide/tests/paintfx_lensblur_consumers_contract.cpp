#include "../generator/graph/paintfx_lensblur_consumers.h"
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
namespace pl = pixelmaster::graph::paintfx_lensblur_consumers;
namespace urnd = pixelmaster::graph::uv_rounding;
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
    float ua = use(a), ub = use(b);
    if (!valid || ub == 0.f) { valid = false; return 0.f; }
    volatile float r = ua / ub;
    return use(r);
  }
  float maxf(float a, float b) { float ua = use(a), ub = use(b); return ua > ub ? ua : ub; }
  float clampf(float x, float lo, float hi) { float ux = use(x); return ux < lo ? lo : (ux > hi ? hi : ux); }
  float expf_f32(float x) { float ux = use(x); if (!valid) return 0.f; volatile float r = std::exp(ux); return use(r); }
};

enum : int { U = 0, V = 1, P0 = 2, P1 = 3, P2 = 4, P3 = 5, P4 = 6, P5 = 7, W = 8 };
using Row = std::array<float, W>;
struct Out { std::array<float, 4> rgba{}; bool valid = true; std::array<bool, 4> exact{}; };

static std::array<float, 4> sample_tex(F32 &f, float u, float v) {
  return {
    f.clampf(f.add(f.mul(u, 0.7f), 0.15f), 0.f, 1.f),
    f.clampf(f.add(f.mul(v, 0.6f), 0.2f), 0.f, 1.f),
    f.clampf(f.mul(f.add(u, v), 0.4f), 0.f, 1.f),
    f.clampf(f.add(f.mul(u, 0.25f), 0.5f), 0.f, 1.f)
  };
}

static Out oracle_tensor_gaussian(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float tsx = f.use(r[P0]), tsy = f.use(r[P1]);
  float sigma = f.maxf(f.use(r[P2]), 0.5f);
  float inv2s2 = f.div(1.f, f.mul(f.mul(2.f, sigma), sigma));
  std::array<float, 3> acc{0.f, 0.f, 0.f};
  float wsum = 0.f;
  for (int j = -4; j <= 4; ++j) {
    for (int i = -4; i <= 4; ++i) {
      float r2 = static_cast<float>(i * i + j * j);
      float w = f.expf_f32(f.mul(-r2, inv2s2));
      float tx = f.add(u, f.mul(static_cast<float>(i), tsx));
      float ty = f.add(v, f.mul(static_cast<float>(j), tsy));
      auto t = sample_tex(f, f.use(tx), f.use(ty));
      float F = f.sub(f.mul(t[1], 2.f), 1.f);
      acc[0] = f.add(acc[0], f.mul(t[0], w));
      acc[1] = f.add(acc[1], f.mul(F, w));
      acc[2] = f.add(acc[2], f.mul(t[2], w));
      wsum = f.add(wsum, w);
    }
  }
  Out o;
  o.rgba = {f.div(acc[0], wsum), f.add(f.mul(f.div(acc[1], wsum), 0.5f), 0.5f), f.div(acc[2], wsum), 1.f};
  o.exact = {false, false, false, true};
  o.valid = f.valid;
  return o;
}

static Out oracle_usm(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  auto orig = sample_tex(f, u, v);
  float amt = f.use(r[P3]), uext = f.use(r[P4]);
  std::array<float, 3> blurred{0.f, 0.f, 0.f};
  if (uext > 0.5f) {
    blurred[0] = f.mul(u, 0.5f); blurred[1] = f.mul(v, 0.5f); blurred[2] = f.add(f.mul(u, 0.2f), 0.1f);
  } else {
    float tsx = f.use(r[P0]), tsy = f.use(r[P1]), urad = f.use(r[P2]);
    int R = static_cast<int>(std::floor(std::min(std::max(f.add(urad, 0.5f), 0.f), 13.f)));
    if (R < 1) R = 1;
    if (R > 12) R = 12;
    float sigma = static_cast<float>(R);
    float inv2s2 = f.div(1.f, f.mul(f.mul(2.f, sigma), sigma));
    float wsum = 0.f;
    for (int j = -R; j <= R; ++j) {
      for (int i = -R; i <= R; ++i) {
        int r2_i = i * i + j * j;
        if (r2_i > R * R) continue;
        float w = f.expf_f32(f.mul(static_cast<float>(-r2_i), inv2s2));
        float tx = f.add(u, f.mul(static_cast<float>(i), tsx));
        float ty = f.add(v, f.mul(static_cast<float>(j), tsy));
        auto c = sample_tex(f, f.use(tx), f.use(ty));
        for (int k = 0; k < 3; ++k) blurred[k] = f.add(blurred[k], f.mul(c[k], w));
        wsum = f.add(wsum, w);
      }
    }
    for (int k = 0; k < 3; ++k) blurred[k] = f.div(blurred[k], wsum);
  }
  Out o;
  for (int k = 0; k < 3; ++k) o.rgba[k] = f.clampf(f.add(orig[k], f.mul(amt, f.sub(orig[k], blurred[k]))), 0.f, 1.f);
  o.rgba[3] = orig[3];
  o.exact = {false, false, false, true};
  o.valid = f.valid;
  return o;
}

static Out oracle_desharpen(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float tsx = f.use(r[P0]), tsy = f.use(r[P1]), urad = f.use(r[P2]), amt = f.use(r[P3]);
  int R = static_cast<int>(std::floor(std::min(std::max(f.add(urad, 0.5f), 0.f), 9.f)));
  if (R < 1) R = 1;
  if (R > 8) R = 8;
  float s1 = static_cast<float>(R), s2 = f.mul(s1, 1.41421356f);
  float inv2s1 = f.div(1.f, f.mul(f.mul(2.f, s1), s1));
  float inv2s2 = f.div(1.f, f.mul(f.mul(2.f, s2), s2));
  float r1sq = f.mul(s1, s1), r2sq = f.mul(2.f, r1sq);
  std::array<float, 3> sum1{0.f, 0.f, 0.f}, sum2{0.f, 0.f, 0.f};
  float w1s = 0.f, w2s = 0.f;
  for (int j = -12; j <= 12; ++j) {
    for (int i = -12; i <= 12; ++i) {
      int r2_i = i * i + j * j;
      if (r2_i > 128) continue;
      float r2 = static_cast<float>(r2_i);
      float w1 = (r2 > r1sq) ? 0.f : f.expf_f32(f.mul(-r2, inv2s1));
      float w2 = (r2 > r2sq) ? 0.f : f.expf_f32(f.mul(-r2, inv2s2));
      if (f.add(w1, w2) == 0.f) continue;
      float tx = f.add(u, f.mul(static_cast<float>(i), tsx));
      float ty = f.add(v, f.mul(static_cast<float>(j), tsy));
      auto c = sample_tex(f, f.use(tx), f.use(ty));
      for (int k = 0; k < 3; ++k) {
        sum1[k] = f.add(sum1[k], f.mul(c[k], w1));
        sum2[k] = f.add(sum2[k], f.mul(c[k], w2));
      }
      w1s = f.add(w1s, w1); w2s = f.add(w2s, w2);
    }
  }
  auto orig = sample_tex(f, u, v);
  float omt = f.sub(1.f, amt);
  Out o;
  for (int k = 0; k < 3; ++k) {
    float desh = f.sub(f.mul(2.f, f.div(sum1[k], w1s)), f.div(sum2[k], w2s));
    o.rgba[k] = f.add(f.mul(orig[k], omt), f.mul(desh, amt));
  }
  o.rgba[3] = orig[3];
  o.exact = {false, false, false, true};
  o.valid = f.valid;
  return o;
}

static Out oracle_mask_box(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float sx = f.use(r[P0]), sy = f.use(r[P1]), radius = f.use(r[P5]);
  (void)sample_tex(f, u, v);
  Out o;
  if (!f.valid || radius > 4.f) { o.valid = false; return o; }
  float sum = 0.f;
  for (int ky = 0; ky <= 8; ++ky) {
    float ly = f.add(-radius, static_cast<float>(ky));
    if (ly > radius) break;
    for (int kx = 0; kx <= 8; ++kx) {
      float lx = f.add(-radius, static_cast<float>(kx));
      if (lx > radius) break;
      float tx = f.add(u, f.mul(lx, sx));
      float ty = f.add(v, f.mul(ly, sy));
      sum = f.add(sum, sample_tex(f, f.use(tx), f.use(ty))[0]);
    }
  }
  float lens = f.add(f.mul(radius, 2.f), 1.f);
  float avg = f.div(sum, f.mul(lens, lens));
  o.rgba = {avg, avg, avg, 1.f};
  o.exact = {false, false, false, true};
  o.valid = f.valid;
  return o;
}

static std::vector<Row> rows() {
  std::mt19937 g(13201);
  std::uniform_real_distribution<float> uv(0.05f, 0.95f), rad(0.5f, 6.f), amt(0.f, 2.f), mrad(0.f, 4.f);
  std::vector<Row> a(N);
  for (int n = 0; n < N; ++n) {
    Row &r = a[n];
    if (n >= B) {
      r[U] = uv(g); r[V] = uv(g);
      r[P0] = 0.01f; r[P1] = 0.01f;
      r[P2] = rad(g); r[P3] = amt(g);
      r[P4] = (n % 3 == 0) ? 1.f : 0.f;
      r[P5] = (n % 5 == 0) ? 2.f : mrad(g);
    } else {
      r = {0.3f, 0.6f, 0.01f, 0.01f, 2.f, 1.f, 0.f, 2.f};
      switch (n) {
        case 0: r = {0.f, 0.f, 0.01f, 0.01f, 0.f, 0.f, 0.f, 0.f}; break;       // R clamped to 1, radius=0
        case 1: r = {0.5f, 0.5f, 0.01f, 0.01f, 15.f, 2.5f, 1.f, 4.f}; break;    // external blur, max_radius=4
        case 2: r = {0.5f, 0.5f, 0.01f, 0.01f, 3.5f, 0.5f, 0.f, 1.5f}; break;   // fractional radius=1.5
        case 3: r = {0.5f, 0.5f, 0.01f, 0.01f, 1.f, 1.f, 0.f, -0.5f}; break;    // mask_box radius=-0.5 -> div-by-zero
        case 4: r = {0.5f, 0.5f, 0.01f, 0.01f, 1.f, 1.f, 0.f, 5.f}; break;      // mask_box radius > max_radius -> invalid
        case 5: r = {std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.01f, 0.01f, 2.f, 1.f, 0.f, 2.f}; break;
        case 6: r = {0.5f, std::numeric_limits<float>::infinity(), 0.01f, 0.01f, 2.f, 1.f, 0.f, 2.f}; break;
        case 7: r = {3.0e38f, 0.5f, 0.01f, 0.01f, 2.f, 1.f, 0.f, 2.f}; break;  // clean overflow on *2
        default:
          r[U] = std::nextafter(0.5f, 1.f); r[V] = std::nextafter(0.5f, 0.f);
          r[P2] = 1.f + float(n % 8); r[P4] = (n % 2 == 0) ? 1.f : 0.f; r[P5] = float(n % 5);
          break;
      }
    }
  }
  return a;
}

static void check_api_rejections() {
  bool threw = false;
  try { pl::check_valid(false); } catch (const std::domain_error &) { threw = true; }
  need(threw, "check_valid(false) must throw");
  pl::check_valid(true);
  auto dummy = [](Expr u, Expr v) -> pl::RGBA { return {u, v, u, v}; };
  pl::UVExpr z2{Expr(0.f), Expr(0.f)};
  threw = false;
  try { pl::tensor_gaussian(pl::Sampler{}, z2, z2, Expr(2.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "tensor_gaussian missing sampler must throw");
  threw = false;
  try { pl::usm(dummy, pl::Sampler{}, z2, z2, Expr(2.f), Expr(1.f), Expr(0.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "usm missing s_blurTex must throw");
  threw = false;
  try { pl::desharpen(pl::Sampler{}, z2, z2, Expr(2.f), Expr(0.5f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "desharpen missing sampler must throw");
  threw = false;
  try { pl::lb_human_parsing_mask_box(dummy, dummy, z2, z2, z2, -1); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "mask_box max_radius=-1 must throw");
  threw = false;
  try { pl::lb_human_parsing_mask_box(dummy, dummy, z2, z2, z2, 9); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "mask_box max_radius=9 must throw");
  threw = false;
  try {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    pl::tensor_gaussian(dummy, {vec, Expr(0.f)}, z2, Expr(2.f));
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
  auto r_add = [](Expr a, Expr b) { return urnd::f32(urnd::wide(a) + urnd::wide(b)); };
  auto r_mul = [](Expr a, Expr b) { return urnd::f32(urnd::wide(a) * urnd::wide(b)); };
  Expr poison_nan = std::numeric_limits<float>::quiet_NaN();

  auto tex_full = [&](Expr u, Expr v) -> pl::RGBA {
    return {
      clamp(r_add(r_mul(u, 0.7f), 0.15f), 0.f, 1.f),
      clamp(r_add(r_mul(v, 0.6f), 0.2f), 0.f, 1.f),
      clamp(r_mul(r_add(u, v), 0.4f), 0.f, 1.f),
      clamp(r_add(r_mul(u, 0.25f), 0.5f), 0.f, 1.f)
    };
  };
  auto tex_blur = [&](Expr u, Expr v) -> pl::RGBA {
    return {r_mul(u, 0.5f), r_mul(v, 0.5f), r_add(r_mul(u, 0.2f), 0.1f), poison_nan};
  };
  auto tex_rad = [&](Expr /*u*/, Expr /*v*/) -> pl::RGBA {
    return {poison_nan, poison_nan, rd(P5), poison_nan};
  };

  pl::Result res;
  if (which == 0) res = pl::tensor_gaussian(tex_full, {rd(U), rd(V)}, {rd(P0), rd(P1)}, rd(P2));
  else if (which == 1) res = pl::usm(tex_full, tex_blur, {rd(U), rd(V)}, {rd(P0), rd(P1)}, rd(P2), rd(P3), rd(P4));
  else if (which == 2) res = pl::desharpen(tex_full, {rd(U), rd(V)}, {rd(P0), rd(P1)}, rd(P2), rd(P3));
  else res = pl::lb_human_parsing_mask_box(tex_rad, tex_full, {rd(U), rd(V)}, {rd(U), rd(V)}, {rd(P0), rd(P1)}, 4);

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  Func out("paintfx_lensblur_runtime");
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

  static const char *names[4] = {"tensor_gaussian", "usm", "desharpen", "lb_human_parsing_mask_box"};
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = (which == 0) ? oracle_tensor_gaussian(input[n])
          : (which == 1) ? oracle_usm(input[n])
          : (which == 2) ? oracle_desharpen(input[n])
                         : oracle_mask_box(input[n]);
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
    for (int w = 0; w < 4; ++w) run(w, t, bk, dir);
  } catch (const Halide::Error &e) {
    std::cerr << "Halide " << e.what() << "\n";
    return 1;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  return 0;
}
