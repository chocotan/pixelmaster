#include "../generator/graph/lensblur_bokeh_consumers.h"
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
namespace lbb = pixelmaster::graph::lensblur_bokeh_consumers;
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
  float sqrtf_pos(float x) {
    float ux = use(x);
    if (!valid || ux < 0.f) { valid = false; return 0.f; }
    volatile float r = std::sqrt(ux);
    return use(r);
  }
  float cosf_f32(float x) {
    float ux = use(x);
    if (!valid) return 0.f;
    volatile float r = std::cos(ux);
    return use(r);
  }
  float sinf_f32(float x) {
    float ux = use(x);
    if (!valid) return 0.f;
    volatile float r = std::sin(ux);
    return use(r);
  }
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

static std::array<float, 4> sample_tex_full(F32 &f, float u, float v) {
  return {
    f.add(f.mul(u, 0.75f), 0.125f),
    f.add(f.mul(v, 0.5f), 0.25f),
    f.mul(f.add(u, v), 0.375f),
    f.add(f.mul(u, 0.25f), f.mul(v, 0.5f))
  };
}

static std::array<float, 3> sample_tex_rgb_gamma(F32 &f, float u, float v) {
  return {
    f.add(f.mul(u, 0.5f), 0.125f),
    f.add(f.mul(v, 0.6f), 0.2f),
    f.mul(f.add(u, v), 0.4f)
  };
}

static Out oracle_bokeh0(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float ax = f.use(r[P0]), ay = f.use(r[P1]), rot = f.use(r[P2]);
  float lx = f.sub(f.mul(u, 2.f), 1.f);
  float ly = f.use(-f.sub(f.mul(v, 2.f), 1.f));
  float c = f.cosf_f32(rot);
  float sn = f.sinf_f32(rot);
  float rx = f.sub(f.mul(lx, c), f.mul(ly, sn));
  float ry = f.add(f.mul(lx, sn), f.mul(ly, c));
  float sx = f.mul(rx, ax);
  float sy = f.use(-f.mul(ry, ay));
  float ux = f.mul(f.add(sx, 1.f), 0.5f);
  float uy = f.mul(f.add(sy, 1.f), 0.5f);
  auto col = sample_tex_full(f, f.use(ux), f.use(uy));
  Out o;
  o.rgba = col;
  o.valid = f.valid;
  return o;
}

static Out oracle_bokeh2(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float vpx = f.use(r[P0]), vpy = f.use(r[P1]);
  float car = f.use(r[P2]), cag = f.use(r[P3]);
  float xyx = f.sub(f.mul(u, 2.f), 1.f);
  float xyy = f.sub(f.mul(v, 2.f), 1.f);
  float uvpx = f.mul(u, vpx);
  float uvpy = f.mul(v, vpy);
  auto col = sample_tex_full(f, u, v);
  Out o;
  o.rgba = {col[0], col[1], col[2], 1.f};
  o.exact = {false, true, false, true};
  if (car != 0.f) {
    float dot_xy = f.add(f.mul(xyx, xyx), f.mul(xyy, xyy));
    if (!f.valid || !(dot_xy > 0.f)) { f.valid = false; o.valid = false; return o; }
    float dis = f.sqrtf_pos(dot_xy);
    float limit = f.mul(dis, dis);
    float nx = f.div(xyx, dis);
    float ny = f.div(xyy, dis);
    float xynx = f.mul(nx, limit);
    float xyny = f.mul(ny, limit);
    float rux = f.clampf(f.div(f.add(uvpx, f.mul(xynx, car)), vpx), 0.f, 1.f);
    float ruy = f.clampf(f.div(f.add(uvpy, f.mul(xyny, car)), vpy), 0.f, 1.f);
    float bux = f.clampf(f.div(f.add(uvpx, f.mul(xynx, cag)), vpx), 0.f, 1.f);
    float buy = f.clampf(f.div(f.add(uvpy, f.mul(xyny, cag)), vpy), 0.f, 1.f);
    o.rgba[0] = sample_tex_full(f, f.use(rux), f.use(ruy))[0];
    o.rgba[2] = sample_tex_full(f, f.use(bux), f.use(buy))[2];
  } else {
    o.exact = {true, true, true, true};
  }
  o.valid = f.valid;
  return o;
}

static Out oracle_box_blur(const Row &r, int ksize) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float ox = f.use(r[P4]), oy = f.use(r[P5]);
  auto center = sample_tex_full(f, u, v);
  float sum = 0.f;
  for (int i = -ksize; i <= ksize; ++i) {
    float fi = static_cast<float>(i);
    float tx = f.add(u, f.mul(fi, ox));
    float ty = f.add(v, f.mul(fi, oy));
    float a = sample_tex_full(f, f.use(tx), f.use(ty))[3];
    sum = f.add(sum, a);
  }
  float denom = f.add(f.mul(static_cast<float>(ksize), 2.f), 1.f);
  Out o;
  o.rgba = {center[0], center[1], center[2], f.div(sum, denom)};
  o.exact = {true, true, true, false};
  o.valid = f.valid;
  return o;
}

static Out oracle_lbs_gamma(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float gr = f.use(r[P0]), gg = f.use(r[P1]);
  auto col = sample_tex_rgb_gamma(f, u, v);
  float th = f.add(f.mul(f.sub(1.f, gg), 0.45f), 0.4f);
  float omt = f.sub(1.f, th);
  Out o;
  for (int k = 0; k < 3; ++k) {
    float dst = f.powf_glsl(col[k], gr);
    float tmp = f.clampf(f.div(f.sub(dst, th), omt), 0.f, 1.f);
    float ratio = f.mul(f.mul(f.mul(gg, tmp), tmp), 5.f);
    o.rgba[k] = f.add(dst, ratio);
  }
  o.rgba[3] = 1.f;
  o.exact = {false, false, false, true};
  o.valid = f.valid;
  return o;
}

static std::vector<Row> rows() {
  std::mt19937 g(12901);
  std::uniform_real_distribution<float> uv(0.05f, 0.95f), asp(0.5f, 1.5f), rot(-3.14f, 3.14f);
  std::uniform_real_distribution<float> vp(8.f, 128.f), ca(-4.f, 4.f), off(-0.08f, 0.08f), gam(0.2f, 2.5f), deg(0.f, 1.f);
  std::vector<Row> a(N);
  for (int n = 0; n < N; ++n) {
    Row &r = a[n];
    if (n >= B) {
      r[U] = uv(g); r[V] = uv(g);
      r[P0] = (n % 11 == 0) ? 1.f : asp(g);
      r[P1] = deg(g);
      r[P2] = (n % 5 == 0) ? 0.f : rot(g);
      r[P3] = ca(g);
      r[P4] = off(g); r[P5] = off(g);
      if (n % 7 == 0) { r[P0] = vp(g); r[P1] = vp(g); }
      if (n % 9 == 0) { r[P0] = gam(g); r[P1] = deg(g); }
    } else {
      switch (n) {
        case 0: r = {0.f, 0.f, 1.f, 1.f, 0.f, 0.f, 0.01f, 0.01f}; break;
        case 1: r = {0.5f, 0.5f, 64.f, 64.f, 0.f, 0.f, 0.02f, -0.02f}; break; // CA.r == 0 at center -> valid
        case 2: r = {0.5f, 0.5f, 64.f, 64.f, 2.f, -1.5f, 0.02f, -0.02f}; break; // CA.r != 0 at center -> invalid
        case 3: r = {0.25f, 0.75f, 0.f, 64.f, 1.5f, -1.f, 0.01f, 0.01f}; break; // vp.x == 0
        case 4: r = {std::numeric_limits<float>::quiet_NaN(), 0.5f, 1.f, 1.f, 0.5f, 0.5f, 0.01f, 0.01f}; break;
        case 5: r = {0.5f, std::numeric_limits<float>::infinity(), 1.f, 1.f, 0.5f, 0.5f, 0.01f, 0.01f}; break;
        case 6: r = {0.5f, 0.5f, 1.f, 0.5f, std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.01f, 0.01f}; break;
        case 7: r = {-0.5f, 0.5f, 2.f, 0.5f, 0.5f, 0.5f, 0.01f, 0.01f}; break; // negative base for gamma
        case 8: r = {-0.25f, 0.5f, 2.f, 0.5f, 0.5f, 0.5f, 0.01f, 0.01f}; break; // zero base (u*0.5 + 0.125 == 0) with exp=2
        case 9: r = {-0.25f, 0.5f, 0.f, 0.5f, 0.5f, 0.5f, 0.01f, 0.01f}; break; // 0^0 -> invalid
        case 10: r = {-0.25f, 0.5f, -1.f, 0.5f, 0.5f, 0.5f, 0.01f, 0.01f}; break; // 0^-1 -> invalid
        case 11: r = {0.3f, 0.4f, 1.2f, -1.f / 3.f, 0.5f, 0.5f, 0.f, 0.f}; break; // th near 1.0
        case 12: r = {3e38f, 0.5f, 2.f, 0.5f, 1.f, 0.5f, 0.01f, 0.01f}; break;
        default:
          r = {std::nextafter(0.5f, 1.f), std::nextafter(0.5f, 0.f),
               1.1f + 0.05f * float(n % 4), 0.3f + 0.1f * float(n % 5),
               (n % 2 == 0) ? 0.f : 1.5707963f, -0.8f, 0.01f * float((n % 3) + 1), -0.01f};
          break;
      }
    }
  }
  return a;
}

static void check_api_rejections() {
  bool threw = false;
  try { lbb::check_valid(false); } catch (const std::domain_error &) { threw = true; }
  need(threw, "check_valid(false) must throw");
  lbb::check_valid(true);
  auto dummy = [](Expr u, Expr v) -> lbb::RGBA { return {u, v, u, v}; };
  threw = false;
  try { lbb::lb_show_bokeh0(lbb::Sampler{}, {Expr(0.f), Expr(0.f)}, {Expr(1.f), Expr(1.f)}, Expr(0.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "lb_show_bokeh0 missing sampler must throw");
  threw = false;
  try { lbb::lb_show_bokeh2(lbb::Sampler{}, {Expr(0.f), Expr(0.f)}, {Expr(64.f), Expr(64.f)}, {Expr(0.f), Expr(0.f), Expr(0.f), Expr(0.f)}); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "lb_show_bokeh2 missing sampler must throw");
  threw = false;
  try { lbb::lb_box_blur(lbb::Sampler{}, {Expr(0.f), Expr(0.f)}, {Expr(0.01f), Expr(0.01f)}, 2); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "lb_box_blur missing sampler must throw");
  threw = false;
  try { lbb::lb_box_blur(dummy, {Expr(0.f), Expr(0.f)}, {Expr(0.01f), Expr(0.01f)}, -1); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "lb_box_blur kernel_size=-1 must throw");
  threw = false;
  try { lbb::lb_box_blur(dummy, {Expr(0.f), Expr(0.f)}, {Expr(0.01f), Expr(0.01f)}, 9); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "lb_box_blur kernel_size=9 must throw");
  threw = false;
  try { lbb::lbs_gamma(lbb::Sampler{}, {Expr(0.f), Expr(0.f)}, {Expr(1.f), Expr(0.5f)}); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "lbs_gamma missing sampler must throw");
  threw = false;
  try {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    lbb::lbs_gamma(dummy, {vec, Expr(0.f)}, {Expr(1.f), Expr(0.5f)});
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
  auto r_add = [](Expr a, Expr b) { return pixelmaster::graph::uv_rounding::f32(pixelmaster::graph::uv_rounding::wide(a) + pixelmaster::graph::uv_rounding::wide(b)); };
  auto r_mul = [](Expr a, Expr b) { return pixelmaster::graph::uv_rounding::f32(pixelmaster::graph::uv_rounding::wide(a) * pixelmaster::graph::uv_rounding::wide(b)); };
  auto tex_full = [&](Expr u, Expr v) -> lbb::RGBA {
    return {r_add(r_mul(u, 0.75f), 0.125f), r_add(r_mul(v, 0.5f), 0.25f), r_mul(r_add(u, v), 0.375f), r_add(r_mul(u, 0.25f), r_mul(v, 0.5f))};
  };
  auto tex_no_alpha = [&](Expr u, Expr v) -> lbb::RGBA {
    return {r_add(r_mul(u, 0.75f), 0.125f), r_add(r_mul(v, 0.5f), 0.25f), r_mul(r_add(u, v), 0.375f), poison_nan};
  };
  auto tex_gamma = [&](Expr u, Expr v) -> lbb::RGBA {
    return {r_add(r_mul(u, 0.5f), 0.125f), r_add(r_mul(v, 0.6f), 0.2f), r_mul(r_add(u, v), 0.4f), poison_nan};
  };

  lbb::Result res;
  if (which == 0) res = lbb::lb_show_bokeh0(tex_full, {rd(U), rd(V)}, {rd(P0), rd(P1)}, rd(P2));
  else if (which == 1) res = lbb::lb_show_bokeh2(tex_no_alpha, {rd(U), rd(V)}, {rd(P0), rd(P1)}, {rd(P2), rd(P3), poison_nan, poison_nan});
  else if (which == 2) res = lbb::lb_box_blur(tex_full, {rd(U), rd(V)}, {rd(P4), rd(P5)}, 0);
  else if (which == 3) res = lbb::lb_box_blur(tex_full, {rd(U), rd(V)}, {rd(P4), rd(P5)}, 3);
  else if (which == 4) res = lbb::lb_box_blur(tex_full, {rd(U), rd(V)}, {rd(P4), rd(P5)}, 8);
  else res = lbb::lbs_gamma(tex_gamma, {rd(U), rd(V)}, {rd(P0), rd(P1)});

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  Func out("lensblur_bokeh_runtime");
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

  static const char *names[6] = {"lb_show_bokeh0", "lb_show_bokeh2", "lb_box_blur_k0", "lb_box_blur_k3", "lb_box_blur_k8", "lbs_gamma"};
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = (which == 0) ? oracle_bokeh0(input[n])
          : (which == 1) ? oracle_bokeh2(input[n])
          : (which == 2) ? oracle_box_blur(input[n], 0)
          : (which == 3) ? oracle_box_blur(input[n], 3)
          : (which == 4) ? oracle_box_blur(input[n], 8)
                         : oracle_lbs_gamma(input[n]);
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
    for (int w = 0; w < 6; ++w) run(w, t, bk, dir);
  } catch (const Halide::Error &e) {
    std::cerr << "Halide " << e.what() << "\n";
    return 1;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  return 0;
}
