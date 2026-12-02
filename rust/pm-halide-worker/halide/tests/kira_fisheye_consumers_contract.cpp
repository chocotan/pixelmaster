#include "../generator/graph/kira_fisheye_consumers.h"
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
namespace kf = pixelmaster::graph::kira_fisheye_consumers;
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
  float minf(float a, float b) { float ua = use(a), ub = use(b); return ua < ub ? ua : ub; }
  float clampf(float x, float lo, float hi) { float ux = use(x); return ux < lo ? lo : (ux > hi ? hi : ux); }
  float floorf_op(float x) { volatile float r = std::floor(use(x)); return use(r); }
  float sqrtf_pos(float x) {
    float ux = use(x);
    if (!valid || ux < 0.f) { valid = false; return 0.f; }
    volatile float r = std::sqrt(ux);
    return use(r);
  }
  float tanf_op(float x) {
    float ux = use(x);
    if (!valid) return 0.f;
    volatile float r = std::tan(ux);
    return use(r);
  }
  float pow_pos(float b, float e) {
    float ub = use(b), ue = use(e);
    if (!valid || !(ub > 0.f || (ub == 0.f && ue > 0.f))) { valid = false; return 0.f; }
    volatile float r = std::pow(ub, ue);
    return use(r);
  }
  float mix(float a, float b, float t) {
    return add(mul(a, sub(1.f, t)), mul(b, t));
  }
  float smoothstep(float e0, float e1, float x) {
    float t = clampf(div(sub(x, e0), sub(e1, e0)), 0.f, 1.f);
    return mul(mul(t, t), sub(3.f, mul(2.f, t)));
  }
};

enum : int { U = 0, V = 1, P0 = 2, P1 = 3, P2 = 4, P3 = 5, P4 = 6, P5 = 7, P6 = 8, P7 = 9, W = 10 };
using Row = std::array<float, W>;
struct Out { std::array<float, 4> rgba{}; bool valid = true; std::array<bool, 4> exact{}; };

static std::array<float, 4> sample_tex(F32 &f, float u, float v) {
  float cu = f.clampf(u, -2.f, 2.f), cv = f.clampf(v, -2.f, 2.f);
  return {
    f.add(f.mul(cu, 0.4f), 0.5f),
    f.add(f.mul(cv, 0.35f), 0.45f),
    f.add(f.mul(f.sub(cu, cv), 0.25f), 0.5f),
    f.add(f.mul(f.add(cu, cv), 0.125f), 0.5f)
  };
}

static Out oracle_kira_downsample(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float ox = f.use(r[P0]), oy = f.use(r[P1]), premult = f.use(r[P2]);
  auto c0 = sample_tex(f, f.add(u, -ox), f.add(v, -oy));
  auto c1 = sample_tex(f, f.add(u, ox), f.add(v, -oy));
  auto c2 = sample_tex(f, f.add(u, -ox), f.add(v, oy));
  auto c3 = sample_tex(f, f.add(u, ox), f.add(v, oy));
  float w0 = f.mix(c0[3], 1.f, premult);
  float w1 = f.mix(c1[3], 1.f, premult);
  float w2 = f.mix(c2[3], 1.f, premult);
  float w3 = f.mix(c3[3], 1.f, premult);
  Out o;
  for (int k = 0; k < 3; ++k) {
    float sum = f.add(f.add(f.add(f.mul(c0[k], w0), f.mul(c1[k], w1)), f.mul(c2[k], w2)), f.mul(c3[k], w3));
    o.rgba[k] = f.mul(0.25f, sum);
  }
  o.rgba[3] = f.mul(0.25f, f.add(f.add(f.add(c0[3], c1[3]), c2[3]), c3[3]));
  o.valid = f.valid;
  return o;
}

static Out oracle_basic_default(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  Out o;
  o.rgba = sample_tex(f, u, v);
  o.valid = f.valid;
  o.exact = {true, true, true, true};
  return o;
}

static Out oracle_basic_catmull(const Row &r) {
  F32 f;
  float uv[2] = {f.use(r[U]), f.use(r[V])};
  float sz[2] = {f.use(r[P0]), f.use(r[P1])};
  float pos[2][3]{}, weight[2][3]{};
  for (int k = 0; k < 2; ++k) {
    float sp = f.mul(uv[k], sz[k]);
    float tp1 = f.add(f.floorf_op(f.sub(sp, 0.5f)), 0.5f);
    float fr = f.sub(sp, tp1);
    float w0 = f.mul(fr, f.add(-0.5f, f.mul(fr, f.sub(1.f, f.mul(0.5f, fr)))));
    float w1 = f.add(1.f, f.mul(f.mul(fr, fr), f.add(-2.5f, f.mul(1.5f, fr))));
    float w2 = f.mul(fr, f.add(0.5f, f.mul(fr, f.sub(2.f, f.mul(1.5f, fr)))));
    float w3 = f.mul(f.mul(fr, fr), f.add(-0.5f, f.mul(0.5f, fr)));
    float w12 = f.add(w1, w2);
    float off12 = f.div(w2, w12);
    pos[k][0] = f.div(f.sub(tp1, 1.f), sz[k]);
    pos[k][1] = f.div(f.add(tp1, off12), sz[k]);
    pos[k][2] = f.div(f.add(tp1, 2.f), sz[k]);
    weight[k][0] = w0; weight[k][1] = w12; weight[k][2] = w3;
  }
  Out o;
  o.rgba = {0.f, 0.f, 0.f, 0.f};
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 3; ++x) {
      auto t = sample_tex(f, pos[0][x], pos[1][y]);
      for (int c = 0; c < 4; ++c)
        o.rgba[c] = f.add(o.rgba[c], f.mul(f.mul(t[c], weight[0][x]), weight[1][y]));
    }
  }
  o.valid = f.valid;
  return o;
}

static Out oracle_fisheye(const Row &r, int tw, int th) {
  F32 f;
  float u0 = f.use(r[U]), v0 = f.use(r[V]);
  float R = f.use(r[P0]), val = f.use(r[P1]), p = f.use(r[P2]), disto = f.use(r[P3]), cs = f.use(r[P4]);
  float ftw = f.use(float(tw)), fth = f.use(float(th));
  float ratio = f.div(ftw, fth);
  float u1 = u0, v1 = v0;
  if (f.valid) {
    if (ratio > 1.f) v1 = f.add(f.div(f.sub(v1, 0.5f), ratio), 0.5f);
    if (ratio < 1.f) u1 = f.add(f.mul(f.sub(u1, 0.5f), ratio), 0.5f);
  }
  u1 = f.add(f.div(f.sub(u1, 0.5f), cs), 0.5f);
  v1 = f.add(f.div(f.sub(v1, 0.5f), cs), 0.5f);
  float u2 = u1, v2 = v1;
  float n = f.mul(R, f.sub(1.f, f.div(p, 2.f)));
  float dx = f.sub(u1, 0.5f), dy = f.sub(v1, 0.5f);
  float dist_c = f.sqrtf_pos(f.maxf(f.add(f.mul(dx, dx), f.mul(dy, dy)), 0.f));
  if (f.valid && dist_c <= n) {
    float rate = f.mul(val, p);
    if (f.valid && rate > 0.001f) {
      float power = f.div(f.mul(f.div(3.1415926f, n), rate), 10.f);
      float nx = f.div(dx, dist_c), ny = f.div(dy, dist_c);
      float trp = f.tanf_op(f.mul(dist_c, power));
      float tnp = f.tanf_op(f.mul(n, power));
      u1 = f.add(f.div(f.mul(f.mul(nx, trp), n), tnp), 0.5f);
      v1 = f.add(f.div(f.mul(f.mul(ny, trp), n), tnp), 0.5f);
    } else if (f.valid) {
      u1 = u0; v1 = v0;
    }
  }
  float ldx = f.sub(u2, 0.5f), ldy = f.sub(v2, 0.5f);
  float l = f.sqrtf_pos(f.maxf(f.add(f.mul(ldx, ldx), f.mul(ldy, ldy)), 0.f));
  float w_dist = f.pow_pos(f.smoothstep(0.f, 1.f, f.div(l, 0.5f)), disto);
  u1 = f.mix(u2, u1, w_dist);
  v1 = f.mix(v2, v1, w_dist);
  u1 = f.add(f.mul(f.sub(u1, 0.5f), cs), 0.5f);
  v1 = f.add(f.mul(f.sub(v1, 0.5f), cs), 0.5f);
  if (f.valid) {
    if (ratio > 1.f) v1 = f.add(f.mul(f.sub(v1, 0.5f), ratio), 0.5f);
    if (ratio < 1.f) u1 = f.add(f.div(f.sub(u1, 0.5f), ratio), 0.5f);
  }
  auto cut = sample_tex(f, u1, v1);
  auto inp = sample_tex(f, u0, v0);
  Out o;
  bool use_cut = f.mul(val, p) > 0.0001f;
  bool oob = (u1 < 0.f || u1 > 1.f || v1 < 0.f || v1 > 1.f);
  if (use_cut) {
    o.rgba = cut;
    if (oob) { o.rgba[3] = 0.f; o.exact[3] = true; }
  } else {
    o.rgba = inp;
    o.exact[3] = true;
  }
  float edge = f.mul(1.f, f.sub(1.f, f.div(p, 2.f)));
  float k1 = f.mul(f.pow_pos(f.maxf(f.sub(edge, l), 0.f), 0.2f), 1.2f);
  float min_dim = f.minf(ftw, fth);
  float aa = f.clampf(f.div(1.5f, f.mul(cs, min_dim)), 0.f, 0.05f);
  float vig = f.mix(1.f, k1, f.smoothstep(f.sub(edge, aa), f.add(edge, aa), l));
  for (int k = 0; k < 3; ++k) o.rgba[k] = f.mul(o.rgba[k], vig);
  o.valid = f.valid;
  return o;
}

static Out oracle_fisheye_reverse(const Row &r) {
  F32 f;
  float u0 = f.use(r[U]), v0 = f.use(r[V]);
  float val = f.use(r[P0]), bnd = f.use(r[P1]), cx = f.use(r[P2]), cy = f.use(r[P3]);
  float dx = f.sub(u0, cx), dy = f.sub(v0, cy);
  float dist = f.sqrtf_pos(f.maxf(f.add(f.mul(dx, dx), f.mul(dy, dy)), 0.f));
  auto src = sample_tex(f, u0, v0);
  Out o;
  if (!f.valid || val < 0.001f || dist < 0.0001f) {
    o.rgba = src; o.valid = f.valid; o.exact = {true, true, true, true};
    return o;
  }
  float fx = f.maxf(cx, f.sub(1.f, cx)), fy = f.maxf(cy, f.sub(1.f, cy));
  float R = f.sqrtf_pos(f.maxf(f.add(f.mul(fx, fx), f.mul(fy, fy)), 0.f));
  if (!f.valid || R < 0.0001f) {
    o.rgba = src; o.valid = f.valid; o.exact = {true, true, true, true};
    return o;
  }
  float t = f.clampf(f.div(dist, R), 0.f, 1.f);
  float dmin = f.minf(f.minf(cx, f.sub(1.f, cx)), f.minf(cy, f.sub(1.f, cy)));
  float safeMax = f.maxf(f.sub(f.div(dmin, R), 0.001f), 0.002f);
  float b = f.maxf(f.mul(bnd, safeMax), 0.001f);
  constexpr float sb = -1.5f;
  float fv = 0.f;
  if (f.valid) {
    if (t < b) {
      float u = f.div(t, b), u2 = f.mul(u, u);
      float q = f.mul(u2, f.sub(f.mul(2.f, u), 3.f));
      float p = f.add(q, u);
      fv = f.add(f.add(q, 1.f), f.mul(f.mul(sb, b), p));
    } else {
      float omb = f.sub(1.f, b);
      float u = f.div(f.sub(t, b), omb), u2 = f.mul(u, u);
      float q = f.mul(u2, f.sub(f.mul(2.f, u), 3.f));
      float p = f.add(q, u);
      fv = f.add(q, f.mul(f.mul(sb, omb), p));
    }
  }
  float factor = f.add(1.f, f.mul(val, fv));
  o.rgba = sample_tex(f, f.add(f.mul(dx, factor), cx), f.add(f.mul(dy, factor), cy));
  o.valid = f.valid;
  return o;
}

static std::vector<Row> rows() {
  std::mt19937 g(12801);
  std::uniform_real_distribution<float> uv(0.02f, 0.98f), p_pos(0.2f, 1.5f), p_unit(0.f, 1.f);
  std::vector<Row> a(N);
  for (int n = 0; n < N; ++n) {
    Row &r = a[n];
    // Default valid parameters
    r = {0.31f, 0.67f, 0.7f, 0.6f, 0.4f, 1.1f, 0.9f, 0.f, 64.f, 64.f};
    if (n >= B) {
      r[U] = (n % 11 == 0) ? (uv(g) * 1.4f - 0.2f) : uv(g);
      r[V] = (n % 13 == 0) ? (uv(g) * 1.4f - 0.2f) : uv(g);
      r[P0] = (n % 5 == 0) ? 0.05f : p_pos(g);
      r[P1] = (n % 7 == 0) ? 0.0f : p_unit(g);
      r[P2] = p_unit(g);
      r[P3] = 0.3f + p_unit(g) * 1.5f;
      r[P4] = 0.5f + p_unit(g) * 0.8f;
      r[P5] = float((n % 16) + 1);
      r[P6] = float(((n * 3) % 3) == 0 ? 128 : 64);
      r[P7] = float(((n * 5) % 3) == 0 ? 128 : 64);
    } else {
      switch (n) {
        case 0: r = {0.5f, 0.5f, 0.8f, 0.0f, 0.5f, 1.0f, 1.0f, 0.f, 64.f, 64.f}; break; // l==0, rate==0, disto>0
        case 1: r = {0.5f, 0.5f, 0.8f, 0.7f, 0.4f, 1.0f, 1.0f, 0.f, 64.f, 64.f}; break; // normalize(0) invalid in fisheye!
        case 2: r = {0.5f, 0.5f, 0.8f, 0.0f, 0.5f, 0.0f, 1.0f, 0.f, 64.f, 64.f}; break; // pow(0, 0) invalid in fisheye!
        case 3: r = {0.5f, 0.5f, 0.8f, 0.0f, 0.5f, -1.0f, 1.0f, 0.f, 64.f, 64.f}; break; // pow(0, -1) invalid!
        case 4: r = {0.2f, 0.3f, 0.8f, 0.5f, 0.5f, 1.0f, 0.0f, 0.f, 64.f, 64.f}; break; // circleSize == 0
        case 5: r = {0.2f, 0.3f, 0.8f, 0.5f, 0.5f, 1.0f, 1.0f, 0.f, 64.f, 0.f}; break;  // texH == 0
        case 6: r = {0.2f, 0.3f, 0.8f, 0.5f, 0.5f, 1.0f, 1.0f, 0.f, 0.f, 64.f}; break;  // texW == 0
        case 7: r = {0.2f, 0.3f, 0.8f, 0.5f, 0.5f, 1.0f, -1.0f, 0.f, 64.f, 64.f}; break; // aa == 0
        case 8: r = {std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.5f, 0.5f, 0.5f, 1.f, 1.f, 0.f, 64.f, 64.f}; break;
        case 9: r = {0.5f, std::numeric_limits<float>::infinity(), 0.5f, 0.5f, 0.5f, 1.f, 1.f, 0.f, 64.f, 64.f}; break;
        case 10: r = {1e38f, 0.5f, 0.5f, 0.5f, 0.5f, 1.f, 1.f, 0.f, 64.f, 64.f}; break;
        case 11: r = {0.1f, 0.1f, 0.9f, 0.8f, 0.5f, 1.f, 0.8f, 0.f, 128.f, 64.f}; break; // inputRatio > 1 & OOB
        case 12: r = {0.9f, 0.9f, 0.9f, 0.8f, 0.5f, 1.f, 0.8f, 0.f, 64.f, 128.f}; break; // inputRatio < 1 & OOB
        case 13: r = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 1.f, 0.f, 64.f, 64.f}; break; // dist < 0.0001 in FisheyeReverse
        case 14: r = {0.5f, 0.5f, 0.f, 0.5f, 0.f, 0.f, 1.f, 0.f, 64.f, 64.f}; break; // R == 0 when center=(0,0)? wait P2=0, P3=0 -> R=sqrt(2)
        case 15: r = {0.5f, 0.5f, 0.5f, 2.5f, 0.5f, 0.5f, 1.f, 0.f, 64.f, 64.f}; break; // b >= 1 in FisheyeReverse
        default:
          r[U] = std::nextafter(0.25f, 1.f);
          r[V] = std::nextafter(0.75f, 0.f);
          r[P0] = (n % 2 == 0) ? 0.5f : 8.0f;
          r[P1] = (n % 3 == 0) ? 0.0005f : 0.7f;
          r[P2] = (n % 4 == 0) ? 0.0001f : 0.5f;
          break;
      }
    }
  }
  return a;
}

static void check_api_rejections() {
  bool threw = false;
  try { kf::check_valid(false); } catch (const std::domain_error &) { threw = true; }
  need(threw, "check_valid(false) must throw");
  kf::check_valid(true);
  auto dummy = [](Expr u, Expr v) -> kf::RGBA { return {u, v, u, v}; };
  threw = false;
  try { kf::kira_alpha_box_downsample(kf::Sampler{}, {Expr(0.f), Expr(0.f)}, {Expr(0.f), Expr(0.f)}, Expr(0.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing sampler must throw");
  threw = false;
  try { kf::basic(static_cast<kf::BasicMode>(99), dummy, {Expr(0.f), Expr(0.f)}); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "invalid BasicMode must throw");
  threw = false;
  try { kf::fisheye(dummy, {Expr(0.f), Expr(0.f)}, Expr(0.5f), Expr(0.5f), Expr(0.5f), Expr(1.f), Expr(1.f), Expr(64.f), Expr(64)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "float texW in fisheye must throw");
  threw = false;
  try {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    kf::fisheye_reverse(dummy, {vec, Expr(0.f)}, Expr(0.5f), Expr(0.5f), {Expr(0.5f), Expr(0.5f)});
  } catch (const std::invalid_argument &) { threw = true; }
  need(threw, "vector Expr must throw");
}

static void run(int which, const Target &t, const std::string &backend, const std::string &dir) {
  auto input = rows();
  Buffer<float> data(W, N);
  Buffer<int32_t> wh(2, N);
  for (int n = 0; n < N; ++n) {
    for (int k = 0; k < W; ++k) data(k, n) = input[n][k];
    wh(0, n) = int(input[n][P6]);
    wh(1, n) = int(input[n][P7]);
  }
  ImageParam in(Float(32), 2), wh_in(Int(32), 2);
  in.set(data);
  wh_in.set(wh);
  Var x("x"), c("c");
  auto rd = [&](int k) { return in(k, x); };
  auto r_add = [](Expr a, Expr b) { return pixelmaster::graph::uv_rounding::f32(pixelmaster::graph::uv_rounding::wide(a) + pixelmaster::graph::uv_rounding::wide(b)); };
  auto r_sub = [](Expr a, Expr b) { return pixelmaster::graph::uv_rounding::f32(pixelmaster::graph::uv_rounding::wide(a) - pixelmaster::graph::uv_rounding::wide(b)); };
  auto r_mul = [](Expr a, Expr b) { return pixelmaster::graph::uv_rounding::f32(pixelmaster::graph::uv_rounding::wide(a) * pixelmaster::graph::uv_rounding::wide(b)); };
  auto tex = [&](Expr u, Expr v) -> kf::RGBA {
    Expr cu = clamp(u, -2.f, 2.f), cv = clamp(v, -2.f, 2.f);
    return {r_add(r_mul(cu, 0.4f), 0.5f),
            r_add(r_mul(cv, 0.35f), 0.45f),
            r_add(r_mul(r_sub(cu, cv), 0.25f), 0.5f),
            r_add(r_mul(r_add(cu, cv), 0.125f), 0.5f)};
  };

  kf::Result res;
  if (which == 0) res = kf::kira_alpha_box_downsample(tex, {rd(U), rd(V)}, {rd(P0), rd(P1)}, rd(P2));
  else if (which == 1) res = kf::basic(kf::BasicMode::Default, tex, {rd(U), rd(V)});
  else if (which == 2) res = kf::basic(kf::BasicMode::CatmullRom, tex, {rd(U), rd(V)}, rd(P0), rd(P1));
  else if (which == 3) res = kf::fisheye(tex, {rd(U), rd(V)}, rd(P0), rd(P1), rd(P2), rd(P3), rd(P4), wh_in(0, x), wh_in(1, x));
  else res = kf::fisheye_reverse(tex, {rd(U), rd(V)}, rd(P0), rd(P1), {rd(P2), rd(P3)});

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  Func out("kira_fisheye_runtime");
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

  static const char *names[5] = {"kira_alpha_box_downsample", "basic_default", "basic_catmull_rom", "fisheye", "fisheye_reverse"};
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = (which == 0) ? oracle_kira_downsample(input[n])
          : (which == 1) ? oracle_basic_default(input[n])
          : (which == 2) ? oracle_basic_catmull(input[n])
          : (which == 3) ? oracle_fisheye(input[n], int(input[n][P6]), int(input[n][P7]))
                         : oracle_fisheye_reverse(input[n]);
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
