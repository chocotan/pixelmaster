#include "../generator/graph/label_overlay_post_consumers.h"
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
namespace lop = pixelmaster::graph::label_overlay_post_consumers;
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
  float clampf(float x, float lo, float hi) { float ux = use(x); return ux < lo ? lo : (ux > hi ? hi : ux); }
  float floorf_f32(float x) { float ux = use(x); volatile float r = std::floor(ux); return use(r); }
  float sinf_f32(float x) { float ux = use(x); if (!valid) return 0.f; volatile float r = std::sin(ux); return use(r); }
  float mix_f32(float a, float b, float t) { return add(mul(a, sub(1.f, t)), mul(b, t)); }
  float powf_glsl(float base, float exp) {
    float ub = use(base), ue = use(exp);
    if (!valid || !((ub > 0.f) || (ub == 0.f && ue > 0.f))) { valid = false; return 0.f; }
    if (ub == 0.f) return 0.f;
    volatile float r = std::pow(ub, ue);
    return use(r);
  }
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

static Out oracle_single_label(const Row &r) {
  F32 f;
  Out o;
  o.rgba = {f.use(r[P0]), f.use(r[P1]), f.use(r[P2]), f.use(r[P3])};
  o.exact = {true, true, true, true};
  o.valid = f.valid;
  return o;
}

static Out oracle_multi_color(const Row &r) {
  F32 f;
  Out o;
  o.rgba = {f.use(r[P0]), f.use(r[P1]), f.use(r[P2]), 1.f};
  o.exact = {true, true, true, true};
  o.valid = f.valid;
  return o;
}

static Out oracle_basic_tex(const Row &r) {
  F32 f;
  Out o;
  o.rgba = sample_tex(f, f.use(r[U]), f.use(r[V]));
  o.exact = {true, true, true, true};
  o.valid = f.valid;
  return o;
}

static bool fract_safe(float u, float v) {
  for (float sc : {600.f, 1200.f, 1800.f}) {
    double d = double(u * sc) * double(12.9898f) + double(v * sc) * double(78.233f);
    double val = std::sin(d) * double(43758.5453f);
    if (std::abs(val - std::round(val)) < 0.02) return false;
  }
  return true;
}

static std::vector<Row> rows() {
  std::mt19937 g(13402);
  std::uniform_real_distribution<float> uv(0.05f, 0.95f), al(0.f, 1.f), am(0.2f, 1.5f);
  std::vector<Row> a(N);
  for (int n = 0; n < N; ++n) {
    Row &r = a[n];
    if (n >= B) {
      float u, v;
      do { u = uv(g); v = uv(g); } while (!fract_safe(u, v));
      r[U] = u; r[V] = v;
      r[P0] = am(g);
      r[P1] = (n % 4 == 0) ? 0.f : (n % 5 == 0 ? 0.5f : al(g));
      r[P2] = (n % 7 == 0) ? 0.f : al(g);
      r[P3] = al(g); r[P4] = al(g); r[P5] = al(g);
    } else {
      r = {0.31f, 0.63f, 1.f, 0.25f, 0.5f, 0.3f, 0.7f, 0.8f};
      while (!fract_safe(r[U], r[V])) r[U] += 0.0013f;
      switch (n) {
        case 0: r = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}; break;       // zero shadow + eff.a=0 -> cacl div0
        case 1: r = {0.31f, 0.63f, 1.f, 0.5f, -0.2f, 0.f, 0.8f, 0.8f}; break; // negative shadow -> invalid pow
        case 2: r = {0.31f, 0.63f, 1.f, 0.5f, 0.6f, 0.f, 0.9f, 0.1f}; break;  // backColor.a < 0.004 branch
        case 3: r = {0.31f, 0.63f, 1.f, 0.001f, 0.6f, 0.f, 0.9f, 0.8f}; break; // 1 - maskAlpha > 0.996 branch
        case 4: r = {0.31f, 0.63f, 1.f, 1.f, 0.6f, 0.f, 0.8f, 0.8f}; break;  // maskAlpha == 1.0 -> exact copy
        case 5: r = {std::numeric_limits<float>::quiet_NaN(), 0.5f, 1.f, 0.2f, 0.5f, 0.2f, 0.5f, 0.5f}; break;
        case 6: r = {0.5f, std::numeric_limits<float>::infinity(), 1.f, 0.2f, 0.5f, 0.2f, 0.5f, 0.5f}; break;
        case 7: r = {3.0e38f, 0.5f, 1.f, 0.2f, 0.5f, 0.2f, 0.5f, 0.5f}; break;
        default:
          r[U] = std::nextafter(0.51f, 1.f); r[V] = std::nextafter(0.47f, 0.f);
          while (!fract_safe(r[U], r[V])) r[U] += 0.0017f;
          r[P1] = (n % 2 == 0) ? 0.3f : 0.001f;
          r[P2] = (n % 3 == 0) ? 0.f : 0.6f;
          r[P5] = 0.7f;
          break;
      }
    }
  }
  return a;
}

static void check_api_rejections() {
  bool threw = false;
  try { lop::check_valid(false); } catch (const std::domain_error &) { threw = true; }
  need(threw, "check_valid(false) must throw");
  lop::check_valid(true);
  lop::UVExpr z2{Expr(0.f), Expr(0.f)};
  threw = false;
  try { lop::basic_texture_mapping(lop::Sampler{}, z2); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "basic_texture_mapping missing sampler must throw");
  threw = false;
  try {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    lop::single_label({vec, Expr(0.f), Expr(0.f), Expr(1.f)});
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

  auto tex_full = [&](Expr u, Expr v) -> lop::RGBA {
    return {
      clamp(r_add(r_mul(u, 0.7f), 0.15f), 0.f, 1.f),
      clamp(r_add(r_mul(v, 0.6f), 0.2f), 0.f, 1.f),
      clamp(r_mul(r_add(u, v), 0.4f), 0.f, 1.f),
      clamp(r_add(r_mul(u, 0.25f), 0.5f), 0.f, 1.f)
    };
  };

  lop::Result res;
  if (which == 0) res = lop::single_label({rd(P0), rd(P1), rd(P2), rd(P3)});
  else if (which == 1) res = lop::multi_color({rd(P0), rd(P1), rd(P2)});
  else res = lop::basic_texture_mapping(tex_full, {rd(U), rd(V)});

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  Func out("label_overlay_post_runtime");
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

  static const char *names[3] = {
    "single_label", "multi_color", "basic_texture_mapping"
  };
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = (which == 0) ? oracle_single_label(input[n])
          : (which == 1) ? oracle_multi_color(input[n])
                         : oracle_basic_tex(input[n]);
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
