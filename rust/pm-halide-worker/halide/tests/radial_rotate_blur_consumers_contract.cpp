#include "../generator/graph/radial_rotate_blur_consumers.h"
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
namespace rrb = pixelmaster::graph::radial_rotate_blur_consumers;
constexpr int N = 4129, B = 33;
constexpr float TOL = 5e-5f;
static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static void need(bool b, const std::string &s) { if (!b) throw std::runtime_error(s); }

struct F32 {
  bool valid = true;
  float use(float x) { valid = valid && std::isfinite(x); return x; }
  float add(float a, float b) { volatile float r = float(double(use(a)) + double(use(b))); return use(r); }
  float sub(float a, float b) { volatile float r = float(double(use(a)) - double(use(b))); return use(r); }
  float mul(float a, float b) { volatile float r = float(double(use(a)) * double(use(b))); return use(r); }
  float div(float a, float b) {
    float ua = use(a), ub = use(b);
    if (!valid || ub == 0.f) { valid = false; return 0.f; }
    volatile float r = float(double(ua) / double(ub));
    return use(r);
  }
  float maxf(float a, float b) { float ua = use(a), ub = use(b); return ua > ub ? ua : ub; }
  float clampf(float x, float lo, float hi) { float ux = use(x); return ux < lo ? lo : (ux > hi ? hi : ux); }
  float floorf_op(float x) { volatile float r = std::floor(use(x)); return use(r); }
  float fract(float x) { return sub(x, floorf_op(x)); }
  float sqrtf_pos(float x) {
    float ux = use(x);
    if (!valid || ux < 0.f) { valid = false; return 0.f; }
    volatile float r = std::sqrt(ux);
    return use(r);
  }
  float cosf_op(float x) { float ux = use(x); if (!valid) return 0.f; volatile float r = std::cos(ux); return use(r); }
  float sinf_op(float x) { float ux = use(x); if (!valid) return 0.f; volatile float r = std::sin(ux); return use(r); }
  float mix(float a, float b, float t) { return add(mul(a, sub(1.f, t)), mul(b, t)); }
  float smoothstep(float e0, float e1, float x) {
    float t = clampf(div(sub(x, e0), sub(e1, e0)), 0.f, 1.f);
    return mul(mul(t, t), sub(3.f, mul(2.f, t)));
  }
};

enum : int { U = 0, V = 1, FX = 2, FY = 3, P0 = 4, P1 = 5, P2 = 6, P3 = 7, P4 = 8, P5 = 9, P6 = 10, P7 = 11, W = 12 };
using Row = std::array<float, W>;
struct Out { std::array<float, 4> rgba{}; bool valid = true; std::array<bool, 4> exact{}; };

static std::array<float, 4> sample_src(F32 &f, float u, float v) {
  float cu = f.clampf(u, -2.f, 2.f), cv = f.clampf(v, -2.f, 2.f);
  return {
    f.add(f.mul(cu, 0.35f), 0.45f),
    f.add(f.mul(cv, 0.4f), 0.35f),
    f.add(f.mul(f.sub(cu, cv), 0.2f), 0.5f),
    f.add(f.mul(f.add(cu, cv), 0.15f), 0.5f)
  };
}

static float oracle_grad(F32 &f, float ux, float uy, float asp) {
  float sp1x = 0.2f, sp1y = 0.2f, ep1x = 0.8f, ep1y = 0.3f;
  float sp2x = 0.1f, sp2y = 0.8f, ep2x = 0.7f, ep2y = 0.4f;
  float ax = f.mul(sp1x, asp), ay = sp1y, bx = f.mul(ep1x, asp), by = ep1y;
  float cx = f.mul(ux, asp), cy = uy;
  float bax = f.sub(bx, ax), bay = f.sub(by, ay), cax = f.sub(cx, ax), cay = f.sub(cy, ay);
  float dx = f.mul(sp2x, asp), dy = sp2y, ex = f.mul(ep2x, asp), ey = ep2y;
  float edx = f.sub(ex, dx), edy = f.sub(ey, dy), cdx = f.sub(cx, dx), cdy = f.sub(cy, dy);
  float lba = f.sqrtf_pos(f.maxf(f.add(f.mul(bax, bax), f.mul(bay, bay)), 0.f));
  float t = f.div(f.add(f.mul(bax, cax), f.mul(bay, cay)), lba);
  float r = f.sqrtf_pos(f.maxf(f.add(f.mul(f.sub(ax, bx), f.sub(ax, bx)), f.mul(f.sub(ay, by), f.sub(ay, by))), 0.f));
  t = f.clampf(f.div(t, r), 0.f, 1.f);
  float led = f.sqrtf_pos(f.maxf(f.add(f.mul(edx, edx), f.mul(edy, edy)), 0.f));
  float t1 = f.div(f.add(f.mul(edx, cdx), f.mul(edy, cdy)), led);
  float r1 = f.sqrtf_pos(f.maxf(f.add(f.mul(f.sub(ex, dx), f.sub(ex, dx)), f.mul(f.sub(ey, dy), f.sub(ey, dy))), 0.f));
  t1 = f.clampf(f.div(t1, r1), 0.f, 1.f);
  return f.maxf(t1, t);
}

static Out oracle_radial_blur(const Row &r, int ns) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float alpha = f.use(r[P0]), ba = f.use(r[P1]), cx = f.use(r[P2]), cy = f.use(r[P3]);
  float rad = f.use(r[P4]), en = f.use(r[P5]), rev = f.use(r[P6]), asp = f.use(r[P7]);
  float mb = f.mul(f.clampf(u, -2.f, 2.f), 0.25f);
  float rm = f.mul(f.clampf(v, -2.f, 2.f), 0.25f);
  float mask = f.clampf(f.add(mb, rm), 0.f, 1.f);
  auto src = sample_src(f, u, v);
  float ox = f.sub(u, cx), oy = f.sub(v, cy);
  float rtx = u, rty = v, rcx = cx, rcy = cy;
  if (f.valid) {
    if (asp > 1.f) { rtx = f.mul(rtx, asp); rcx = f.mul(rcx, asp); }
    else { rty = f.div(rty, asp); rcy = f.div(rcy, asp); }
  }
  float ddx = f.sub(rtx, rcx), ddy = f.sub(rty, rcy);
  float dtc = f.sub(f.sqrtf_pos(f.maxf(f.add(f.mul(ddx, ddx), f.mul(ddy, ddy)), 0.f)), rad);
  Out o;
  if (!f.valid || dtc <= 0.f) {
    o.rgba = src; o.valid = f.valid; o.exact = {true, true, true, true};
    return o;
  }
  float olen = f.sqrtf_pos(f.maxf(f.add(f.mul(ox, ox), f.mul(oy, oy)), 0.f));
  float dirx = f.div(ox, olen), diry = f.div(oy, olen);
  float bf = ba;
  if (f.valid && en > 0.5f) {
    float g = oracle_grad(f, u, v, asp);
    bf = f.mul(ba, (rev > 0.5f) ? f.sub(1.f, g) : g);
  }
  float acc[3]{0.f, 0.f, 0.f}, tw = 0.f, nf = float(ns);
  for (int i = 0; i < ns; ++i) {
    float w = f.div(1.f, nf);
    float sc = f.div(f.mul(f.mul(dtc, float(i)), bf), nf);
    float su = f.clampf(f.sub(u, f.mul(dirx, sc)), 0.f, 1.f);
    float sv = f.clampf(f.sub(v, f.mul(diry, sc)), 0.f, 1.f);
    auto tap = sample_src(f, su, sv);
    for (int k = 0; k < 3; ++k) acc[k] = f.add(acc[k], f.mul(tap[k], w));
    tw = f.add(tw, w);
  }
  float mt = f.mul(alpha, f.sub(1.f, mask));
  for (int k = 0; k < 3; ++k) o.rgba[k] = f.mix(src[k], f.div(acc[k], tw), mt);
  o.rgba[3] = f.mix(src[3], 1.f, mt);
  o.valid = f.valid;
  return o;
}

static Out oracle_rotate_blur(const Row &r, int ns, bool linear, bool circle) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float alpha = f.use(r[P0]), ba = f.use(r[P1]), cx = f.use(r[P2]), cy = f.use(r[P3]);
  float rad = f.use(r[P4]), en = f.use(r[P5]), rev = f.use(r[P6]), asp = f.use(r[P7]);
  auto src = sample_src(f, u, v);
  float mb = f.mul(f.clampf(u, -2.f, 2.f), 0.25f);
  float rm = f.mul(f.clampf(v, -2.f, 2.f), 0.25f);
  float mask = f.clampf(f.add(mb, rm), 0.f, 1.f);
  float rtx = u, rty = v, rcx = cx, rcy = cy;
  if (f.valid) {
    if (asp > 1.f) { rtx = f.mul(rtx, asp); rcx = f.mul(rcx, asp); }
    else { rty = f.div(rty, asp); rcy = f.div(rcy, asp); }
  }
  float ddx = f.sub(rtx, rcx), ddy = f.sub(rty, rcy);
  float rtc = f.sqrtf_pos(f.maxf(f.add(f.mul(ddx, ddx), f.mul(ddy, ddy)), 0.f));
  float dtc = f.sub(rtc, rad);
  float bf = ba;
  if (f.valid && en > 0.5f) {
    float g = oracle_grad(f, u, v, asp);
    bf = f.mul(ba, (rev > 0.5f) ? f.sub(1.f, g) : g);
  }
  float acc[3]{0.f, 0.f, 0.f}, tw = 0.f;
  if (f.valid && dtc >= 0.f) {
    float nf = float(ns);
    float astep = linear ? f.div(f.mul(bf, dtc), f.mul(f.maxf(rtc, 1e-5f), nf))
                         : f.div(f.mul(bf, dtc), nf);
    float ox = circle ? f.sub(rtx, rcx) : f.sub(u, cx);
    float oy = circle ? f.sub(rty, rcy) : f.sub(v, cy);
    for (int i = 0; i < ns; ++i) {
      float ang = f.mul(float(i), astep);
      float cT = f.cosf_op(ang), sT = f.sinf_op(ang);
      float rxo = f.sub(f.mul(cT, ox), f.mul(sT, oy));
      float ryo = f.add(f.mul(sT, ox), f.mul(cT, oy));
      float su, sv;
      if (circle) {
        su = f.add(rcx, rxo); sv = f.add(rcy, ryo);
        if (asp > 1.f) su = f.div(su, asp);
        else sv = f.mul(sv, asp);
      } else {
        su = f.add(cx, rxo); sv = f.add(cy, ryo);
      }
      float w = f.div(1.f, nf);
      auto tap = sample_src(f, su, sv);
      for (int k = 0; k < 3; ++k) acc[k] = f.add(acc[k], f.mul(tap[k], w));
      tw = f.add(tw, w);
    }
  } else if (f.valid) {
    acc[0] = src[0]; acc[1] = src[1]; acc[2] = src[2]; tw = 1.f;
  }
  float mt = f.mul(alpha, f.sub(1.f, mask));
  Out o;
  for (int k = 0; k < 3; ++k) o.rgba[k] = f.mix(src[k], f.div(acc[k], tw), mt);
  o.rgba[3] = f.mix(src[3], src[3], mt);
  o.valid = f.valid;
  return o;
}

static Out oracle_checkerboard(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]), fx = f.use(r[FX]), fy = f.use(r[FY]);
  float deg = f.use(r[P0]), cs = f.use(r[P1]), op = f.use(r[P2]), grad = f.use(r[P3]);
  auto src = sample_src(f, u, v);
  auto modc = src;
  if (f.valid && op > 0.f && cs > 0.f) {
    float cpx = f.div(fx, cs), cpy = f.div(fy, cs);
    float pat = f.mul(f.cosf_op(f.mul(cpx, 3.14159f)), f.cosf_op(f.mul(cpy, 3.14159f)));
    float hw = f.mix(0.001f, 0.9f, grad);
    float df = f.sub(1.f, f.smoothstep(f.sub(0.15f, hw), f.add(0.15f, hw), pat));
    float dk = f.sub(1.f, f.mul(op, df));
    for (int k = 0; k < 3; ++k) modc[k] = f.mul(src[k], dk);
  }
  Out o;
  for (int k = 0; k < 4; ++k) o.rgba[k] = f.mix(src[k], modc[k], deg);
  o.valid = f.valid;
  return o;
}

static std::vector<Row> rows() {
  std::mt19937 g(13102);
  std::uniform_real_distribution<float> uv(0.02f, 0.98f), fc(0.5f, 64.5f), p01(0.05f, 1.f);
  std::vector<Row> a(N);
  for (int n = 0; n < N; ++n) {
    Row &r = a[n];
    r = {0.2f, 0.8f, 3.5f, 4.5f, 0.8f, 4.0f, 0.5f, 0.5f, 0.2f, 0.f, 0.f, 1.33f};
    if (n >= B) {
      r[U] = uv(g); r[V] = uv(g); r[FX] = fc(g); r[FY] = fc(g);
      r[P0] = p01(g); r[P1] = 0.5f + p01(g) * 16.f;
      r[P2] = (n % 5 == 0) ? 0.5f : p01(g);
      r[P3] = (n % 5 == 0) ? 0.5f : p01(g);
      r[P4] = (n % 4 == 0) ? 0.05f : 0.25f;
      r[P5] = (n % 3 == 0) ? 1.f : 0.f;
      r[P6] = (n % 6 == 0) ? 1.f : 0.f;
      r[P7] = (n % 2 == 0) ? 1.5f : 0.75f;
    } else {
      switch (n) {
        case 0: r = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.f, 0.5f, 0.5f, 0.1f, 0.f, 0.f, 1.f}; break; // P1==0 invalid in GlitchBlockMask
        case 1: r = {0.5f, 0.5f, 1.5f, 1.5f, 0.5f, 0.5f, 0.5f, 0.5f, -0.1f, 1.f, 0.f, 1.f}; break; // offset==0 with dtc>0 in RadialBlur!
        case 2: r = {0.5f, 0.5f, 2.5f, 2.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.2f, 1.f, 0.f, 0.f}; break; // aspect==0 invalid!
        case 3: r = {std::numeric_limits<float>::quiet_NaN(), 0.5f, 1.5f, 1.5f, 0.5f, 4.f, 0.5f, 0.5f, 0.1f, 0.f, 0.f, 1.f}; break;
        case 4: r = {0.5f, std::numeric_limits<float>::infinity(), 1.5f, 1.5f, 0.5f, 4.f, 0.5f, 0.5f, 0.1f, 0.f, 0.f, 1.f}; break;
        case 5: r = {0.2f, 0.3f, 0.5f, 0.5f, 1.f, 4.f, 0.8f, 0.5f, 0.2f, 1.f, 1.f, 1.5f}; break;
        case 6: r = {0.55f, 0.55f, 2.5f, 3.5f, 0.8f, 2.f, 0.5f, 0.5f, 0.3f, 0.f, 0.f, 0.8f}; break; // inside radius (dtc < 0)
        case 7: r = {0.1f, 0.9f, -1.5f, 2.5f, 0.5f, 3.f, 0.9f, 1.f, 0.1f, 1.f, 0.f, 1.2f}; break; // negative frag coord in GlitchBlockMask
        default:
          r[U] = std::nextafter(0.2f, 1.f);
          r[V] = std::nextafter(0.8f, 0.f);
          r[P1] = 4.0f;
          r[P7] = (n % 2 == 0) ? 1.25f : 0.8f;
          break;
      }
    }
  }
  return a;
}

static void check_api_rejections() {
  bool threw = false;
  try { rrb::check_valid(false); } catch (const std::domain_error &) { threw = true; }
  need(threw, "check_valid(false) must throw");
  rrb::check_valid(true);
  auto dummy = [](Expr u, Expr v) -> rrb::RGBA { return {u, v, u, v}; };
  rrb::UVExpr z2{Expr(0.f), Expr(0.f)};
  threw = false;
  try { rrb::radial_blur(rrb::Sampler{}, dummy, dummy, z2, Expr(1.f), Expr(0.5f), 0, z2, Expr(0.1f), Expr(0.f), Expr(0.f), z2, z2, z2, z2, Expr(1.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "radial_blur num_samples=0 must throw");
  threw = false;
  try { rrb::radial_blur(dummy, rrb::Sampler{}, dummy, z2, Expr(1.f), Expr(0.5f), 17, z2, Expr(0.1f), Expr(0.f), Expr(0.f), z2, z2, z2, z2, Expr(1.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "radial_blur num_samples=17 must throw");
  threw = false;
  try { rrb::rotate_blur(dummy, dummy, rrb::Sampler{}, z2, Expr(1.f), Expr(0.5f), 0, z2, Expr(0.1f), Expr(0.f), Expr(0.f), z2, z2, z2, z2, Expr(1.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "rotate_blur num_samples=0 must throw");
  threw = false;
  try { rrb::rotate_blur(dummy, dummy, dummy, z2, Expr(1.f), Expr(0.5f), 17, z2, Expr(0.1f), Expr(0.f), Expr(0.f), z2, z2, z2, z2, Expr(1.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "rotate_blur num_samples=17 must throw");
  threw = false;
  try { rrb::checkerboard_grid(rrb::Sampler{}, z2, z2, Expr(1.f), Expr(4.f), Expr(0.5f), Expr(0.5f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "checkerboard_grid missing sampler must throw");
  threw = false;
  try {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    rrb::checkerboard_grid(dummy, {vec, Expr(0.f)}, z2, Expr(1.f), Expr(4.f), Expr(0.5f), Expr(0.5f));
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
  auto r_sub = [](Expr a, Expr b) { return pixelmaster::graph::uv_rounding::f32(pixelmaster::graph::uv_rounding::wide(a) - pixelmaster::graph::uv_rounding::wide(b)); };
  auto r_mul = [](Expr a, Expr b) { return pixelmaster::graph::uv_rounding::f32(pixelmaster::graph::uv_rounding::wide(a) * pixelmaster::graph::uv_rounding::wide(b)); };
  auto tex_src = [&](Expr u, Expr v) -> rrb::RGBA {
    Expr cu = clamp(u, -2.f, 2.f), cv = clamp(v, -2.f, 2.f);
    return {r_add(r_mul(cu, 0.35f), 0.45f), r_add(r_mul(cv, 0.4f), 0.35f), r_add(r_mul(r_sub(cu, cv), 0.2f), 0.5f), r_add(r_mul(r_add(cu, cv), 0.15f), 0.5f)};
  };
  auto tex_mb = [&](Expr u, Expr /*v*/) -> rrb::RGBA {
    Expr cu = clamp(u, -2.f, 2.f);
    return {r_mul(cu, 0.25f), poison_nan, poison_nan, poison_nan};
  };
  auto tex_rm = [&](Expr /*u*/, Expr v) -> rrb::RGBA {
    Expr cv = clamp(v, -2.f, 2.f);
    return {r_mul(cv, 0.25f), poison_nan, poison_nan, poison_nan};
  };

  rrb::UVExpr uv{rd(U), rd(V)}, fc{rd(FX), rd(FY)}, ctr{rd(P2), rd(P3)};
  rrb::UVExpr sp1{Expr(0.2f), Expr(0.2f)}, ep1{Expr(0.8f), Expr(0.3f)};
  rrb::UVExpr sp2{Expr(0.1f), Expr(0.8f)}, ep2{Expr(0.7f), Expr(0.4f)};

  rrb::Result res;
  if (which == 0) res = rrb::radial_blur(tex_src, tex_mb, tex_rm, uv, rd(P0), rd(P1), 4, ctr, rd(P4), rd(P5), rd(P6), sp1, ep1, sp2, ep2, rd(P7));
  else if (which == 1) res = rrb::rotate_blur(tex_src, tex_mb, tex_rm, uv, rd(P0), rd(P1), 4, ctr, rd(P4), rd(P5), rd(P6), sp1, ep1, sp2, ep2, rd(P7), false, false);
  else if (which == 2) res = rrb::rotate_blur(tex_src, tex_mb, tex_rm, uv, rd(P0), rd(P1), 8, ctr, rd(P4), rd(P5), rd(P6), sp1, ep1, sp2, ep2, rd(P7), true, false);
  else if (which == 3) res = rrb::rotate_blur(tex_src, tex_mb, tex_rm, uv, rd(P0), rd(P1), 4, ctr, rd(P4), rd(P5), rd(P6), sp1, ep1, sp2, ep2, rd(P7), true, true);
  else res = rrb::checkerboard_grid(tex_src, uv, fc, rd(P0), rd(P1), rd(P2), rd(P3));

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  Func out("radial_rotate_runtime");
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

  static const char *names[5] = {"radial_blur", "rotate_blur_default", "rotate_blur_linear", "rotate_blur_linear_circle", "checkerboard_grid"};
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = (which == 0) ? oracle_radial_blur(input[n], 4)
          : (which == 1) ? oracle_rotate_blur(input[n], 4, false, false)
          : (which == 2) ? oracle_rotate_blur(input[n], 8, true, false)
          : (which == 3) ? oracle_rotate_blur(input[n], 4, true, true)
                         : oracle_checkerboard(input[n]);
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
    for (int w = 0; w < 5; ++w) run(w, t, bk, dir);
  } catch (const Halide::Error &e) {
    std::cerr << "Halide " << e.what() << "\n";
    return 1;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  return 0;
}
