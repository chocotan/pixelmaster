#include "../generator/graph/lensblur_mask_consumers.h"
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
namespace lb = pixelmaster::graph::lensblur_mask_consumers;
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
  float maxf(float a, float b) { float ua = use(a), ub = use(b); return ua > ub ? ua : ub; }
  float absf(float a) { float ua = use(a); return std::fabs(ua); }
  float clampf(float x, float lo, float hi) { float ux = use(x); return ux < lo ? lo : (ux > hi ? hi : ux); }
  float sqrtf_pos(float x) {
    float ux = use(x);
    if (!valid || ux < 0.f) { valid = false; return 0.f; }
    volatile float r = std::sqrt(ux);
    return use(r);
  }
};

enum : int { U = 0, V = 1, US = 2, VS = 3, P0 = 4, P1 = 5, P2 = 6, P3 = 7, W = 8 };
using Row = std::array<float, W>;
struct Out { std::array<float, 4> rgba{}; bool valid = true; std::array<bool, 4> exact{}; };

static std::array<float, 4> sample_org(F32 &f, float u, float v) {
  return {f.use(u), f.use(v), f.mul(f.add(u, v), 0.5f), f.add(f.mul(u, 0.25f), 0.5f)};
}
static std::array<float, 3> sample_blur(F32 &f, float u, float v) {
  return {f.mul(u, 0.8f), f.add(f.mul(v, 0.6f), 0.1f), f.sub(u, f.mul(v, 0.4f))};
}

static Out oracle_blend_width_depth(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float idx = f.use(r[P0]), dm = f.use(r[P1]), dt = f.use(r[P2]), er = f.use(r[P3]);
  float d0 = f.mul(u, 0.5f);
  float depth = f.mul(d0, 255.f);
  float diff = f.absf(f.sub(depth, dm));
  float alpha = f.clampf(f.mul(f.sub(diff, dt), er), 0.f, 1.f);
  if (f.valid) {
    if (idx < 0.5f) {
      float fa_r = f.sub(u, 0.3f);
      alpha = f.maxf(alpha, fa_r > 0.f ? 1.f : 0.f);
    } else {
      float mk_r = f.sub(v, 0.4f);
      alpha = f.maxf(alpha, mk_r > 0.f ? 1.f : 0.f);
    }
  }
  auto blur = sample_blur(f, u, v);
  auto org = sample_org(f, u, v);
  float oma = f.sub(1.f, alpha);
  Out o;
  for (int k = 0; k < 3; ++k) o.rgba[k] = f.clampf(f.add(f.mul(org[k], oma), f.mul(blur[k], alpha)), 0.f, 1.f);
  o.rgba[3] = org[3];
  o.valid = f.valid;
  o.exact = {false, false, false, true};
  return o;
}

static Out oracle_show_mask(const Row &r) {
  F32 f;
  float us = f.use(r[US]), vs = f.use(r[VS]);
  auto rgba = sample_org(f, us, vs);
  float u = f.use(r[U]), v = f.use(r[V]);
  auto mask = sample_blur(f, u, v);
  float al = f.use(r[P0]), ty = f.use(r[P1]);
  if (f.valid && ty == 4.f) {
    for (int k = 0; k < 3; ++k) mask[k] = f.mul(mask[k], 2.f);
  }
  float oma = f.sub(1.f, al);
  Out o;
  for (int k = 0; k < 3; ++k) o.rgba[k] = f.add(f.mul(rgba[k], oma), f.mul(mask[k], al));
  o.rgba[3] = rgba[3];
  o.valid = f.valid;
  o.exact = {false, false, false, true};
  return o;
}

static Out oracle_update_radius(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]), fld = f.use(r[P0]);
  float depth = f.mul(u, 0.5f);
  (void)f.use(depth);
  float rad[3] = {f.add(depth, 0.1f), f.mul(depth, 0.8f), f.sub(1.f, depth)};
  Out o;
  o.rgba[0] = depth;
  o.exact[0] = true;
  if (f.valid && fld > 0.f) {
    float dx = f.sub(u, 0.5f), dy = f.sub(v, 0.5f);
    float r2 = f.add(f.mul(dx, dx), f.mul(dy, dy));
    float dis = f.clampf(f.sub(0.7071f, f.sqrtf_pos(r2)), 0.f, 1.f);
    float scale = f.sub(1.f, f.mul(f.mul(fld, dis), dis));
    for (int k = 0; k < 3; ++k) o.rgba[k + 1] = f.mul(rad[k], scale);
    o.exact[1] = o.exact[2] = o.exact[3] = false;
  } else {
    for (int k = 0; k < 3; ++k) { o.rgba[k + 1] = rad[k]; o.exact[k + 1] = true; }
  }
  o.valid = f.valid;
  return o;
}

static std::vector<Row> rows() {
  std::mt19937 g(12701);
  std::uniform_real_distribution<float> uv(-0.2f, 1.2f), p0(0.f, 1.f), dm(0.f, 255.f), dt(0.f, 40.f), er(0.f, 0.2f);
  std::vector<Row> a(N);
  for (int n = 0; n < N; ++n) {
    Row &r = a[n];
    r = {0.3f, 0.6f, 0.4f, 0.7f, float(n % 2), 120.f, 10.f, 0.05f};
    if (n >= B) {
      r[U] = uv(g); r[V] = uv(g); r[US] = uv(g); r[VS] = uv(g);
      r[P0] = (n % 3 == 0) ? 0.f : p0(g);
      r[P1] = (n % 4 == 0) ? 4.f : dm(g);
      r[P2] = dt(g); r[P3] = er(g);
    } else {
      switch (n) {
        case 0: r = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}; break;
        case 1: r = {0.5f, 0.5f, 0.5f, 0.5f, 1.f, 4.f, 0.f, 1.f}; break;
        case 2: r = {0.5f, 0.5f, 0.2f, 0.8f, -0.5f, 3.f, 5.f, 0.1f}; break;
        case 3: r = {0.2f, 0.8f, 0.3f, 0.4f, 0.25f, 4.f, 2.f, 0.2f}; break;
        case 4: r = {std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.3f, 0.4f, 0.5f, 1.f, 1.f, 0.1f}; break;
        case 5: r = {0.5f, std::numeric_limits<float>::infinity(), 0.3f, 0.4f, 0.5f, 1.f, 1.f, 0.1f}; break;
        case 6: r = {0.5f, 0.5f, std::numeric_limits<float>::quiet_NaN(), 0.4f, 0.5f, 4.f, 1.f, 0.1f}; break;
        case 7: r = {1e38f, 0.5f, 0.3f, 0.4f, 0.25f, 100.f, 1.f, 0.1f}; break;
        case 8: r = {0.3f, 0.4f, 0.5f, 0.6f, 0.0f, 128.f, 10.f, 0.05f}; break;
        case 9: r = {0.3f, 0.4f, 0.5f, 0.6f, 1.0f, 128.f, 10.f, 0.05f}; break;
        default:
          r[U] = std::nextafter(0.5f, 1.f);
          r[V] = std::nextafter(0.5f, 0.f);
          r[P0] = (n % 2 == 0) ? 0.25f : 0.75f;
          r[P1] = (n % 3 == 0) ? 4.f : 64.f;
          break;
      }
    }
  }
  return a;
}

static void check_api_rejections() {
  bool threw = false;
  try { lb::check_valid(false); } catch (const std::domain_error &) { threw = true; }
  need(threw, "check_valid(false) must throw");
  lb::check_valid(true);
  auto dummy = [](Expr u, Expr v) -> lb::RGBA { return {u, v, u, v}; };
  threw = false;
  try { lb::lb_blend_width_depth(dummy, dummy, dummy, lb::Sampler{}, dummy, {Expr(0.f), Expr(0.f)}, Expr(0.f), Expr(0.f), Expr(0.f), Expr(1.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing alpha_img must throw");
  threw = false;
  try { lb::lb_show_mask(lb::Sampler{}, dummy, {Expr(0.f), Expr(0.f)}, {Expr(0.f), Expr(0.f)}, Expr(0.5f), Expr(4.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing s_texture must throw");
  threw = false;
  try { lb::lb_update_radius(dummy, lb::Sampler{}, {Expr(0.f), Expr(0.f)}, Expr(0.5f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing s_radius_tex must throw");
  threw = false;
  try {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    lb::lb_update_radius(dummy, dummy, {vec, Expr(0.f)}, Expr(0.5f));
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
  auto tex_org = [&](Expr u, Expr v) -> lb::RGBA { return {u, v, (u + v) * 0.5f, u * 0.25f + 0.5f}; };
  auto tex_blur = [&](Expr u, Expr v) -> lb::RGBA { return {u * 0.8f, v * 0.6f + 0.1f, u - v * 0.4f, poison_nan}; };
  auto tex_depth = [&](Expr u, Expr /*v*/) -> lb::RGBA { return {u * 0.5f, poison_nan, poison_nan, poison_nan}; };
  auto tex_alpha = [&](Expr u, Expr /*v*/) -> lb::RGBA { return {u - 0.3f, poison_nan, poison_nan, poison_nan}; };
  auto tex_mask = [&](Expr /*u*/, Expr v) -> lb::RGBA { return {v - 0.4f, poison_nan, poison_nan, poison_nan}; };
  auto tex_rad = [&](Expr d, Expr /*v*/) -> lb::RGBA { return {poison_nan, d + 0.1f, d * 0.8f, 1.0f - d}; };

  lb::Result res;
  if (which == 0) res = lb::lb_blend_width_depth(tex_blur, tex_org, tex_depth, tex_alpha, tex_mask, {rd(U), rd(V)}, rd(P0), rd(P1), rd(P2), rd(P3));
  else if (which == 1) res = lb::lb_show_mask(tex_org, tex_blur, {rd(US), rd(VS)}, {rd(U), rd(V)}, rd(P0), rd(P1), {poison_nan, poison_nan, poison_nan, poison_nan});
  else res = lb::lb_update_radius(tex_depth, tex_rad, {rd(U), rd(V)}, rd(P0));

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  Func out("lensblur_mask_runtime");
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

  static const char *names[3] = {"lb_blend_width_depth", "lb_show_mask", "lb_update_radius"};
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = (which == 0) ? oracle_blend_width_depth(input[n])
          : (which == 1) ? oracle_show_mask(input[n])
                         : oracle_update_radius(input[n]);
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
