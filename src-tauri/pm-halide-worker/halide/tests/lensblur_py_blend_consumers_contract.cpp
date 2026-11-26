#include "../generator/graph/lensblur_py_blend_consumers.h"
#include "../generator/graph/uv_rounding.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace lpb = pixelmaster::graph::lensblur_py_blend_consumers;
using namespace Halide;

namespace {
constexpr int N = 4129, W = 8;
constexpr double TOL = 5e-5;

enum Col { U = 0, V, P0, P1, P2, P3, P4, P5 };

static uint32_t bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
static void need(bool ok, const std::string &m) {
  if (!ok) throw std::runtime_error(m);
}

struct F32 {
  bool valid = true;
  float chk(double x) {
    float f = static_cast<float>(x);
    if (!std::isfinite(f)) valid = false;
    return f;
  }
  float let(float x) {
    if (!std::isfinite(x)) valid = false;
    return x;
  }
  float add(float a, float b) { return chk(double(let(a)) + double(let(b))); }
  float sub(float a, float b) { return chk(double(let(a)) - double(let(b))); }
  float mul(float a, float b) { return chk(double(let(a)) * double(let(b))); }
  float div(float a, float b) {
    let(a);
    let(b);
    if (b == 0.0f) {
      valid = false;
      return a;
    }
    return chk(double(a) / double(b));
  }
  float mix(float x, float y, float a) { return add(mul(x, sub(1.0f, a)), mul(y, a)); }
  float fract(float x) { return sub(x, let(std::floor(let(x)))); }
  float clamp01(float x) {
    let(x);
    return std::min(1.0f, std::max(0.0f, x));
  }
  float pow_pos(float base, float exp) {
    let(base);
    let(exp);
    if (!(base >= 0.0f) || !(base > 0.0f || exp > 0.0f)) {
      valid = false;
      return 0.0f;
    }
    if (base == 0.0f) return let(0.0f);
    return let(std::pow(base, exp));
  }
};

using Row = std::array<float, W>;
struct Out {
  std::array<float, 4> rgba;
  bool valid;
  std::array<bool, 4> exact;
};

using pixelmaster::graph::uv_rounding::f32;
using pixelmaster::graph::uv_rounding::wide;
static Expr r_add(Expr a, Expr b) { return f32(wide(a) + wide(b)); }
static Expr r_sub(Expr a, Expr b) { return f32(wide(a) - wide(b)); }
static Expr r_mul(Expr a, Expr b) { return f32(wide(a) * wide(b)); }

static std::array<float, 4> h_tex(float u, float v) {
  F32 q;
  float cu = q.clamp01(u), cv = q.clamp01(v);
  float cuv = q.clamp01(q.mul(q.add(cu, cv), 0.5f));
  return {q.add(0.1f, q.mul(0.8f, cu)),
          q.add(0.15f, q.mul(0.75f, cv)),
          q.add(0.2f, q.mul(0.6f, cuv)),
          q.add(0.25f, q.mul(0.5f, cu))};
}
static std::array<float, 4> h_rad(float u, float v) {
  F32 q;
  float deg = q.sub(q.clamp01(u), 0.5f);
  float rad = q.add(0.5f, q.mul(2.0f, q.clamp01(v)));
  return {0.0f, deg, rad, 0.0f};
}
static std::array<float, 4> h_mask(float u, float v) {
  F32 q;
  return {q.clamp01(q.mul(q.add(u, v), 0.5f)), 0.0f, 0.0f, 0.0f};
}
static std::array<float, 4> h_ribbon(float u, float /*v*/) {
  F32 q;
  float cu = q.clamp01(u);
  return {q.add(0.2f, q.mul(0.6f, cu)),
          q.add(0.3f, q.mul(0.5f, q.sub(1.0f, cu))),
          q.add(0.1f, q.mul(0.7f, cu)), 0.0f};
}

static std::vector<Row> rows() {
  std::vector<Row> r(N);
  for (int i = 0; i < N; ++i) {
    auto &x = r[i];
    x[U] = 0.03f + 0.94f * float((i * 47) % 101) / 100.0f;
    x[V] = 0.03f + 0.94f * float((i * 73) % 97) / 96.0f;
    x[P0] = 0.2f;                            // beginY / show_alpha
    x[P1] = 0.85f;                           // endY
    x[P2] = 0.9f;                            // alpha / u_ribbon_position
    x[P3] = (i % 3 == 0) ? 0.0f : 0.6f;      // graduality
    x[P4] = 0.5f; x[P5] = 0.8f;
    if (i % 7 == 1) x[P3] = 1.25f;           // triggers max(1e-5, 1.0 - 1.25*0.8) clamp
  }
  r[N - 2][P2] = 3.0e38f;                    // overflow alpha in bg_reflection
  r[N - 1][P3] = 3.0e38f; r[N - 1][P2] = 3.0e38f;
  return r;
}

static Out oracle_lb_py_mask(const Row &x) {
  F32 s;
  float u = s.let(x[U]), v = s.let(x[V]);
  auto rtex = h_rad(u, v);
  float deg = s.let(rtex[1]), rad = s.let(rtex[2]);
  if (deg < 0.0f) rad = s.sub(0.0f, rad);
  float nr = s.sub(0.0f, rad);
  return {{nr, 0.0f, 0.0f, 1.0f}, s.valid, {true, true, true, true}};
}

static Out oracle_lb_up_sample_blend(const Row &x) {
  F32 s;
  float u = s.let(x[U]), v = s.let(x[V]);
  auto sm = h_tex(u, v);
  for (int c = 0; c < 3; ++c) s.let(sm[c]);
  return {{sm[0], sm[1], sm[2], 1.0f}, s.valid, {true, true, true, true}};
}

static Out oracle_bg_reflection(const Row &x) {
  F32 s;
  float u = s.let(x[U]), v = s.let(x[V]);
  float bY = s.let(x[P0]), eY = s.let(x[P1]), al = s.let(x[P2]), gr = s.let(x[P3]);
  float mA = s.let(h_mask(u, v)[0]);
  auto ref = h_tex(u, v);
  for (int c = 0; c < 4; ++c) s.let(ref[c]);
  float gA = 1.0f;
  if (gr > 0.0f) {
    float span = std::max(1e-5f, s.sub(eY, bY));
    float tyn = s.clamp01(s.div(s.sub(v, bY), span));
    float fy = s.add(s.mul(tyn, 0.5f), 0.25f);
    float hy = s.sub(1.0f, s.mul(gr, 0.8f));
    float den = std::max(1e-5f, hy);
    float crv = std::min(1.0f, s.pow_pos(s.div(fy, den), s.div(1.0f, 2.2f)));
    float grat = s.mix(gr, 1.0f, crv);
    gA = s.mul(s.sub(1.0f, grat), 4.0f);
  }
  float resA = s.mul(s.mul(s.mul(s.clamp01(gA), al), mA), ref[3]);
  return {{ref[0], ref[1], ref[2], resA}, s.valid, {true, true, true, false}};
}

static Out oracle_glow_blend_ribbon(const Row &x) {
  F32 s;
  float u = s.let(x[U]), v = s.let(x[V]), rp = s.let(x[P2]);
  auto src = h_tex(u, v);
  for (int c = 0; c < 4; ++c) s.let(src[c]);
  auto gc = h_ribbon(rp, 0.5f);
  for (int c = 0; c < 3; ++c) s.let(gc[c]);
  auto rt = [&]() {
    float px = s.fract(s.mul(u, 123.34f)), py = s.fract(s.mul(v, 345.45f));
    float d = s.add(s.mul(px, s.add(px, 34.345f)), s.mul(py, s.add(py, 34.345f)));
    float h = s.fract(s.mul(s.add(px, d), s.add(py, d)));
    return s.sub(s.let(std::floor(s.mul(h, 3.0f))), 1.0f);
  };
  float v1 = s.div(rt(), 255.0f), v2 = s.div(rt(), 255.0f), v3 = s.div(rt(), 255.0f);
  auto glow = h_mask(u, v); // reuse deterministic RGB generator below via tex
  glow = h_tex(1.0f - u, v);
  std::array<float, 3> g{s.add(s.let(glow[0]), v1), s.add(s.let(glow[1]), v2), s.add(s.let(glow[2]), v3)};
  std::array<float, 3> bl{};
  for (int c = 0; c < 3; ++c) {
    float tinted = (g[c] < 0.5f) ? s.mul(s.mul(2.0f, g[c]), gc[c])
                                 : s.sub(1.0f, s.mul(s.mul(2.0f, s.sub(1.0f, g[c])), s.sub(1.0f, gc[c])));
    float gcur = s.mix(g[c], tinted, 1.0f);
    bl[c] = s.clamp01(s.sub(s.add(src[c], gcur), s.mul(src[c], gcur)));
  }
  return {{bl[0], bl[1], bl[2], src[3]}, s.valid, {false, false, false, true}};
}

static void check_api_rejections() {
  lpb::Sampler dummy = [](Expr u, Expr) -> lpb::RGBA { return {u, Expr(0.f), Expr(0.f), Expr(1.f)}; };
  lpb::UVExpr uv{Expr(0.5f), Expr(0.5f)};
  lpb::Vec4 v4{Expr(0.f), Expr(1.f), Expr(0.f), Expr(1.f)};
  bool threw = false;
  try {
    lpb::lb_py_mask(lpb::Sampler{}, uv, v4);
  } catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing sampler in lb_py_mask must throw");
  threw = false;
  try {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    lpb::bg_reflection(dummy, dummy, {vec, Expr(0.f)}, Expr(0.f), Expr(1.f), Expr(1.f), Expr(0.5f));
  } catch (const std::invalid_argument &) { threw = true; }
  need(threw, "vector Expr in bg_reflection must throw");
  threw = false;
  try {
    lpb::glow_blend_ribbon(dummy, lpb::Sampler{}, dummy, uv, Expr(0.5f));
  } catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing sampler in glow_blend_ribbon must throw");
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
  Expr pnan = std::numeric_limits<float>::quiet_NaN();

  auto tex_rgb = [&](Expr u, Expr v) -> lpb::RGBA {
    Expr cu = clamp(u, 0.0f, 1.0f), cv = clamp(v, 0.0f, 1.0f);
    Expr cuv = clamp(r_mul(r_add(cu, cv), 0.5f), 0.0f, 1.0f);
    return {r_add(0.1f, r_mul(0.8f, cu)),
            r_add(0.15f, r_mul(0.75f, cv)),
            r_add(0.2f, r_mul(0.6f, cuv)),
            r_add(0.25f, r_mul(0.5f, cu))};
  };
  auto tex_rad = [&](Expr u, Expr v) -> lpb::RGBA {
    return {pnan, r_sub(clamp(u, 0.0f, 1.0f), 0.5f),
            r_add(0.5f, r_mul(2.0f, clamp(v, 0.0f, 1.0f))), pnan};
  };
  auto tex_mask = [&](Expr u, Expr v) -> lpb::RGBA {
    return {clamp(r_mul(r_add(u, v), 0.5f), 0.0f, 1.0f), pnan, pnan, pnan};
  };
  auto tex_rib = [&](Expr u, Expr /*v*/) -> lpb::RGBA {
    Expr cu = clamp(u, 0.0f, 1.0f);
    return {r_add(0.2f, r_mul(0.6f, cu)),
            r_add(0.3f, r_mul(0.5f, r_sub(1.0f, cu))),
            r_add(0.1f, r_mul(0.7f, cu)), pnan};
  };
  auto tex_glow = [&](Expr u, Expr v) -> lpb::RGBA {
    return tex_rgb(1.0f - u, v);
  };

  lpb::Result res;
  if (which == 0) {
    res = lpb::lb_py_mask(tex_rad, {rd(U), rd(V)}, {pnan, pnan, pnan, pnan});
  } else if (which == 1) {
    res = lpb::lb_up_sample_blend(tex_rgb, tex_rgb, {rd(U), rd(V)}, pnan);
  } else if (which == 2) {
    res = lpb::bg_reflection(tex_mask, tex_rgb, {rd(U), rd(V)}, rd(P0), rd(P1), rd(P2), rd(P3));
  } else {
    res = lpb::glow_blend_ribbon(tex_rgb, tex_glow, tex_rib, {rd(U), rd(V)}, rd(P2));
  }

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  Func out("lensblur_py_blend_runtime");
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

  static const char *names[4] = {
      "lb_py_mask", "lb_up_sample_blend", "bg_reflection", "glow_blend_ribbon"};
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = (which == 0) ? oracle_lb_py_mask(input[n])
          : (which == 1) ? oracle_lb_up_sample_blend(input[n])
          : (which == 2) ? oracle_bg_reflection(input[n])
                         : oracle_glow_blend_ribbon(input[n]);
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
} // namespace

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
