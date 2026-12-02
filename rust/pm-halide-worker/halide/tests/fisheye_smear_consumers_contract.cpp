#include "../generator/graph/fisheye_smear_consumers.h"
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
namespace fs = pixelmaster::graph::fisheye_smear_consumers;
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
  float absf(float a) { float ua = use(a); return std::fabs(ua); }
  float clampf(float x, float lo, float hi) { float ux = use(x); return ux < lo ? lo : (ux > hi ? hi : ux); }
  float sqrtf_pos(float x) {
    float ux = use(x);
    if (!valid || ux < 0.f) { valid = false; return 0.f; }
    volatile float r = std::sqrt(ux);
    return use(r);
  }
  float tanf_f32(float x) {
    float ux = use(x);
    if (!valid) return 0.f;
    volatile float r = std::tan(ux);
    return use(r);
  }
  float smoothstep_f32(float e0, float e1, float x) {
    float ue0 = use(e0), ue1 = use(e1), ux = use(x);
    if (!valid || !(ue0 < ue1)) { valid = false; return 0.f; }
    float t = clampf(div(sub(ux, ue0), sub(ue1, ue0)), 0.f, 1.f);
    return mul(mul(t, t), sub(3.f, mul(2.f, t)));
  }
  float mix_f32(float a, float b, float t) {
    return add(mul(a, sub(1.f, t)), mul(b, t));
  }
};

enum : int { U = 0, V = 1, P0 = 2, P1 = 3, P2 = 4, P3 = 5, P4 = 6, P5 = 7, P6 = 8, P7 = 9, W = 10 };
using Row = std::array<float, W>;
struct Out { std::array<float, 4> rgba{}; bool valid = true; std::array<bool, 4> exact{}; };

static std::array<float, 4> sample_tex(F32 &f, float u, float v) {
  return {
    f.add(f.mul(u, 0.5f), 0.25f),
    f.add(f.mul(v, 0.5f), 0.25f),
    f.mul(f.add(u, v), 0.25f),
    f.add(f.mul(u, 0.25f), 0.5f)
  };
}

static std::array<float, 2> fix_ratio(F32 &f, std::array<float, 2> uv, float ratio, std::array<float, 2> c) {
  if (ratio > 1.f) uv[1] = f.add(f.div(f.sub(uv[1], c[1]), ratio), c[1]);
  else if (ratio < 1.f) uv[0] = f.add(f.mul(f.sub(uv[0], c[0]), ratio), c[0]);
  return uv;
}

static std::array<float, 2> restore_ratio(F32 &f, std::array<float, 2> uv, float ratio, std::array<float, 2> c) {
  if (ratio > 1.f) uv[1] = f.add(f.mul(f.sub(uv[1], c[1]), ratio), c[1]);
  else if (ratio < 1.f) uv[0] = f.add(f.div(f.sub(uv[0], c[0]), ratio), c[0]);
  return uv;
}

static Out oracle_spherical_aberration(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float R = f.use(r[P0]), val = f.use(r[P1]), ratio = f.use(r[P2]), csize = f.use(r[P3]);
  float prad = f.use(r[P4]), pop = 0.2f, pf = f.use(r[P5]), bnd = f.use(r[P6]);
  std::array<float, 2> center{f.use(r[P7]), 0.5f};
  auto fuv = fix_ratio(f, {u, v}, ratio, center);
  float fdx = f.sub(fuv[0], center[0]), fdy = f.sub(fuv[1], center[1]);
  float dist = f.sqrtf_pos(f.add(f.mul(fdx, fdx), f.mul(fdy, fdy)));
  float fh = f.mul(pf, 0.5f);
  float ie = f.sub(prad, fh), oe = f.add(prad, fh);
  float sm = f.smoothstep_f32(ie, oe, dist);
  float df = f.mix_f32(pop, 1.f, sm);
  float aval = f.mul(val, df);
  std::array<float, 2> uvs{
    f.add(f.div(f.sub(fuv[0], center[0]), csize), center[0]),
    f.add(f.div(f.sub(fuv[1], center[1]), csize), center[1])};
  float dx = f.sub(uvs[0], center[0]), dy = f.sub(uvs[1], center[1]);
  float dotd = f.add(f.mul(dx, dx), f.mul(dy, dy));
  float fdist = f.sqrtf_pos(dotd);
  std::array<float, 2> uvf = uvs;
  if (f.valid && fdist <= R && f.absf(aval) >= 0.001f) {
    float aamt = f.absf(aval);
    float power = f.div(f.mul(f.div(3.1415926f, R), aamt), 10.f);
    if (aval > 0.f) {
      if (!(dotd > 0.f)) f.valid = false;
      else {
        float nx = f.div(dx, fdist), ny = f.div(dy, fdist);
        float td = f.tanf_f32(f.mul(fdist, power)), tr = f.tanf_f32(f.mul(R, power));
        float sc = f.div(f.mul(td, R), tr);
        uvf = {f.add(f.mul(nx, sc), center[0]), f.add(f.mul(ny, sc), center[1])};
      }
    } else {
      float t = f.div(fdist, R);
      float b = f.clampf(bnd, 0.001f, 0.999f);
      float fn = (t < b) ? f.sub(1.f, f.div(t, b)) : f.div(-f.sub(t, b), f.sub(1.f, b));
      float fac = f.add(1.f, f.mul(aamt, fn));
      uvf = {f.add(f.mul(dx, fac), center[0]), f.add(f.mul(dy, fac), center[1])};
    }
  }
  uvf = {f.add(f.mul(f.sub(uvf[0], center[0]), csize), center[0]),
         f.add(f.mul(f.sub(uvf[1], center[1]), csize), center[1])};
  uvf = restore_ratio(f, uvf, ratio, center);
  auto in_c = sample_tex(f, u, v);
  auto d_c = sample_tex(f, uvf[0], uvf[1]);
  bool oob = uvf[0] < 0.f || uvf[0] > 1.f || uvf[1] < 0.f || uvf[1] > 1.f;
  if (oob) d_c[3] = 0.f;
  Out o;
  if (f.absf(aval) > 0.001f) {
    o.rgba = d_c;
    o.exact[3] = oob;
  } else {
    o.rgba = in_c;
    o.exact = {true, true, true, true};
  }
  o.valid = f.valid;
  return o;
}

static Out oracle_lens_rim(const Row &r, bool light_size) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  int iw = static_cast<int>(r[P0]), ih = static_cast<int>(r[P1]);
  float tw = f.use(static_cast<float>(iw)), th = f.use(static_cast<float>(ih));
  float bsize = f.use(r[P2]), csize = f.use(r[P3]), lsize = f.use(r[P4]);
  float ir = f.div(tw, th);
  auto uv1 = fix_ratio(f, {u, v}, ir, {0.5f, 0.5f});
  uv1 = {f.add(f.div(f.sub(uv1[0], 0.5f), csize), 0.5f),
         f.add(f.div(f.sub(uv1[1], 0.5f), csize), 0.5f)};
  float mx = f.sub(uv1[0], 0.5f), my = f.sub(uv1[1], 0.5f);
  float dotm = f.add(f.mul(mx, mx), f.mul(my, my));
  Out o;
  if (!f.valid || !(dotm > 0.f)) { o.valid = false; return o; }
  float d = f.sqrtf_pos(dotm);
  float flag = f.smoothstep_f32(0.3f, 0.5f, d);
  float nflag = f.smoothstep_f32(0.49f, 0.5f, d);
  float mdim = f.maxf(th, tw);
  std::array<float, 2> bs{f.div(f.div(mx, d), mdim), f.div(f.div(my, d), mdim)};
  uv1 = {f.add(f.mul(f.sub(uv1[0], 0.5f), csize), 0.5f),
         f.add(f.mul(f.sub(uv1[1], 0.5f), csize), 0.5f)};
  if (light_size) {
    std::array<float, 2> nuv{f.add(f.mul(f.sub(uv1[0], 0.5f), lsize), 0.5f),
                             f.add(f.mul(f.sub(uv1[1], 0.5f), lsize), 0.5f)};
    uv1 = {f.mix_f32(uv1[0], nuv[0], nflag), f.mix_f32(uv1[1], nuv[1], nflag)};
    float sm = f.mix_f32(bsize, -12.f, nflag);
    bs = {f.mul(bs[0], sm), f.mul(bs[1], sm)};
  } else {
    bs = {f.mul(bs[0], bsize), f.mul(bs[1], bsize)};
  }
  std::array<float, 3> res{0.f, 0.f, 0.f};
  float aw = 0.f, w = 1.f;
  for (int i = 1; i <= 8; ++i) {
    float ks = f.mul(f.mul(0.5f, static_cast<float>(i)), flag);
    auto tap_uv = restore_ratio(f, {f.add(uv1[0], f.mul(ks, bs[0])), f.add(uv1[1], f.mul(ks, bs[1]))}, ir, {0.5f, 0.5f});
    auto tap = sample_tex(f, tap_uv[0], tap_uv[1]);
    for (int k = 0; k < 3; ++k) res[k] = f.add(res[k], f.mul(tap[k], w));
    aw = f.add(aw, w);
    w = f.mul(w, 0.9f);
  }
  for (int k = 0; k < 3; ++k) o.rgba[k] = f.div(res[k], aw);
  o.rgba[3] = sample_tex(f, u, v)[3];
  o.exact = {false, false, false, true};
  o.valid = f.valid;
  return o;
}

static float gradient_f32(F32 &f, float u, float v, float sp1x, float sp1y, float ep1x, float ep1y, float aspect) {
  float ax = f.mul(sp1x, aspect), ay = sp1y;
  float bx = f.mul(ep1x, aspect), by = ep1y;
  float cx = f.mul(u, aspect), cy = v;
  float bax = f.sub(bx, ax), bay = f.sub(by, ay);
  float cax = f.sub(cx, ax), cay = f.sub(cy, ay);
  float dx = f.mul(0.2f, aspect), dy = 0.2f;
  float ex = f.mul(0.8f, aspect), ey = 0.8f;
  float edx = f.sub(ex, dx), edy = f.sub(ey, dy);
  float cdx = f.sub(cx, dx), cdy = f.sub(cy, dy);
  float lba = f.sqrtf_pos(f.add(f.mul(bax, bax), f.mul(bay, bay)));
  float t = f.clampf(f.div(f.div(f.add(f.mul(bax, cax), f.mul(bay, cay)), lba), lba), 0.f, 1.f);
  float led = f.sqrtf_pos(f.add(f.mul(edx, edx), f.mul(edy, edy)));
  float t1 = f.clampf(f.div(f.div(f.add(f.mul(edx, cdx), f.mul(edy, cdy)), led), led), 0.f, 1.f);
  return f.maxf(t1, t);
}

static Out oracle_smear(const Row &r, bool motion) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float u_alpha = f.use(r[P0]), bamount = f.use(r[P1]);
  float mvx = f.use(r[P2]), mvy = f.use(r[P3]);
  float en_g = f.use(r[P4]), grev = f.use(r[P5]);
  float sp1x = f.use(r[P6]), ep1x = f.use(r[P7]);
  float aspect = 1.25f;
  auto src = sample_tex(f, u, v);
  float mb = f.clampf(f.mul(u, 0.4f), 0.f, 1.f);
  float rm = f.clampf(f.mul(v, 0.4f), 0.f, 1.f);
  float mask = f.clampf(f.add(mb, rm), 0.f, 1.f);
  float bf = bamount;
  if (f.valid && en_g > 0.5f) {
    float g = gradient_f32(f, u, v, sp1x, 0.2f, ep1x, 0.7f, aspect);
    bf = f.mul(bamount, (grev > 0.5f) ? f.sub(1.f, g) : g);
  }
  std::array<float, 3> acc{0.f, 0.f, 0.f};
  float tw = 0.f;
  if (!motion) {
    int ns_i = 4; float ns = 4.f;
    for (int i = 0; i < ns_i; ++i) {
      float sw = f.div(1.f, ns);
      float fi = static_cast<float>(i);
      float ox = f.div(f.mul(f.mul(mvx, fi), bf), ns);
      float oy = f.div(f.mul(f.mul(mvy, fi), bf), ns);
      auto tap = sample_tex(f, f.add(u, ox), f.add(v, oy));
      for (int k = 0; k < 3; ++k) acc[k] = f.add(acc[k], f.mul(tap[k], sw));
      tw = f.add(tw, sw);
    }
  } else {
    int ns_i = 6; float ns = 6.f;
    for (int i = -ns_i / 2; i < ns_i / 2; ++i) {
      float fi = static_cast<float>(i);
      float sw = f.sub(1.f, f.div(f.absf(fi), ns));
      float ox = f.div(f.mul(f.mul(mvx, fi), bf), ns);
      float oy = f.div(f.mul(f.mul(mvy, fi), bf), ns);
      auto tap = sample_tex(f, f.add(u, ox), f.add(v, oy));
      for (int k = 0; k < 3; ++k) acc[k] = f.add(acc[k], f.mul(tap[k], sw));
      tw = f.add(tw, sw);
    }
  }
  float mt = f.mul(u_alpha, f.sub(1.f, mask));
  Out o;
  for (int k = 0; k < 3; ++k) o.rgba[k] = f.mix_f32(src[k], f.div(acc[k], tw), mt);
  o.rgba[3] = f.mix_f32(src[3], motion ? src[3] : 1.f, mt);
  o.valid = f.valid;
  return o;
}

static std::vector<Row> rows(int which) {
  std::mt19937 g(13002 + which);
  std::uniform_real_distribution<float> uv(0.05f, 0.95f), rad(0.3f, 0.9f), val(-3.f, 3.f), rat(0.5f, 1.5f);
  std::vector<Row> a(N);
  for (int n = 0; n < N; ++n) {
    Row &r = a[n];
    if (n >= B) {
      r[U] = uv(g); r[V] = uv(g);
      if (which == 0) {
        r[P0] = rad(g); r[P1] = (n % 7 == 0) ? 0.f : val(g); r[P2] = rat(g); r[P3] = 0.8f + 0.3f * (n % 3);
        r[P4] = 0.25f; r[P5] = 0.2f; r[P6] = 0.5f; r[P7] = 0.5f;
      } else if (which == 1 || which == 2) {
        r[P0] = float(64 + (n % 3) * 32); r[P1] = float(96 - (n % 3) * 16);
        r[P2] = val(g); r[P3] = 0.8f + 0.2f * (n % 3); r[P4] = 1.1f;
      } else {
        r[P0] = 0.5f; r[P1] = 0.1f; r[P2] = 0.05f; r[P3] = -0.04f;
        r[P4] = (n % 2 == 0) ? 0.f : 1.f; r[P5] = (n % 3 == 0) ? 1.f : 0.f;
        r[P6] = 0.1f; r[P7] = 0.9f;
      }
    } else {
      r = {0.3f, 0.7f, 0.6f, 1.5f, 1.2f, 1.f, 0.2f, 0.2f, 0.5f, 0.5f};
      switch (n) {
        case 0: r = {0.5f, 0.5f, 0.6f, 2.f, 1.f, 1.f, 0.1f, 0.2f, 0.5f, 0.5f}; break;       // (0.5, 0.5) center
        case 1: r = {0.2f, 0.8f, 0.6f, 0.f, 1.f, 1.f, 0.2f, 0.2f, 0.5f, 0.5f}; break;       // value == 0 -> exact copy
        case 2: r = {0.2f, 0.8f, 0.6f, 2.f, 1.f, 1.f, 0.2f, 0.f, 0.5f, 0.5f}; break;        // protectFeather == 0 -> invalid smoothstep
        case 3: r = {0.2f, 0.8f, 0.6f, 2.f, 1.f, 1.f, 0.2f, -0.1f, 0.5f, 0.5f}; break;      // protectFeather < 0 -> invalid smoothstep
        case 4: r = {0.02f, 0.02f, 0.8f, -3.f, 0.75f, 1.f, 0.1f, 0.1f, 0.3f, 0.5f}; break;  // negative amount + OOB
        case 5: r = {0.9f, 0.9f, 0.3f, 2.5f, 1.5f, 1.f, 0.2f, 0.2f, 0.5f, 0.5f}; break;     // dist > R
        case 6: r = {0.3f, 0.7f, 0.6f, 2.f, 0.f, 1.f, 0.2f, 0.2f, 0.5f, 0.5f}; break;       // u_ratio == 0
        case 7: r = {0.3f, 0.7f, 64.f, 0.f, 2.f, 1.f, 1.1f, 0.2f, 0.5f, 0.5f}; break;       // texH == 0 in LensRimShading
        case 8: r = {0.3f, 0.7f, 1.f, 0.1f, 0.05f, 0.05f, 0.f, 0.f, 0.2f, 0.2f}; break;     // degenerate gradient disabled -> valid
        case 9: r = {0.3f, 0.7f, 1.f, 0.1f, 0.05f, 0.05f, 1.f, 0.f, 0.2f, 0.2f}; break;     // degenerate gradient enabled -> invalid
        case 10: r = {std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.6f, 1.f, 1.f, 1.f, 0.2f, 0.2f, 0.5f, 0.5f}; break;
        case 11: r = {0.5f, std::numeric_limits<float>::infinity(), 0.6f, 1.f, 1.f, 1.f, 0.2f, 0.2f, 0.5f, 0.5f}; break;
        default:
          if (which == 1 || which == 2) { r[P0] = 64.f; r[P1] = 64.f; }
          else if (which >= 3) { r[P0] = 0.8f; r[P4] = (n % 2 == 0) ? 1.f : 0.f; r[P5] = (n % 3 == 0) ? 1.f : 0.f; r[P6] = 0.1f; r[P7] = 0.8f; }
          r[U] = std::nextafter(0.5f, 1.f); r[V] = std::nextafter(0.5f, 0.f);
          break;
      }
    }
  }
  return a;
}

static void check_api_rejections() {
  bool threw = false;
  try { fs::check_valid(false); } catch (const std::domain_error &) { threw = true; }
  need(threw, "check_valid(false) must throw");
  fs::check_valid(true);
  auto dummy = [](Expr u, Expr v) -> fs::RGBA { return {u, v, u, v}; };
  fs::UVExpr z2{Expr(0.f), Expr(0.f)};
  threw = false;
  try { fs::spherical_aberration(fs::Sampler{}, z2, Expr(0.5f), Expr(1.f), Expr(1.f), Expr(1.f), Expr(0.2f), Expr(0.5f), Expr(0.2f), Expr(0.5f), z2); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "spherical_aberration missing sampler must throw");
  threw = false;
  try { fs::lens_rim_shading(dummy, z2, Expr(64.f), Expr(64), Expr(1.f), Expr(1.f), Expr(1.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "non-int32 texW must throw");
  threw = false;
  try { fs::background_smear(dummy, dummy, dummy, z2, Expr(1.f), Expr(0.1f), z2, 0, Expr(0.f), Expr(0.f), z2, z2, z2, z2, Expr(1.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "background_smear num_samples=0 must throw");
  threw = false;
  try { fs::background_smear(dummy, dummy, dummy, z2, Expr(1.f), Expr(0.1f), z2, 17, Expr(0.f), Expr(0.f), z2, z2, z2, z2, Expr(1.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "background_smear num_samples=17 must throw");
  threw = false;
  try { fs::motion_blur(dummy, dummy, dummy, z2, Expr(1.f), Expr(0.1f), z2, 3, Expr(0.f), Expr(0.f), z2, z2, z2, z2, Expr(1.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "motion_blur odd num_samples=3 must throw");
  threw = false;
  try { fs::motion_blur(dummy, dummy, dummy, z2, Expr(1.f), Expr(0.1f), z2, 18, Expr(0.f), Expr(0.f), z2, z2, z2, z2, Expr(1.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "motion_blur num_samples=18 must throw");
  threw = false;
  try {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    fs::lens_rim_shading(dummy, {vec, Expr(0.f)}, Expr(64), Expr(64), Expr(1.f), Expr(1.f), Expr(1.f));
  } catch (const std::invalid_argument &) { threw = true; }
  need(threw, "vector Expr must throw");
}

static void run(int which, const Target &t, const std::string &backend, const std::string &dir) {
  auto input = rows(which);
  Buffer<float> data(W, N);
  for (int n = 0; n < N; ++n)
    for (int k = 0; k < W; ++k) data(k, n) = input[n][k];
  ImageParam in(Float(32), 2);
  in.set(data);
  Var x("x"), c("c");
  auto rd = [&](int k) { return in(k, x); };
  Expr poison_nan = std::numeric_limits<float>::quiet_NaN();

  auto tex_full = [&](Expr u, Expr v) -> fs::RGBA {
    return {u * 0.5f + 0.25f, v * 0.5f + 0.25f, (u + v) * 0.25f, u * 0.25f + 0.5f};
  };
  auto tex_mb = [&](Expr u, Expr /*v*/) -> fs::RGBA { return {clamp(u * 0.4f, 0.f, 1.f), poison_nan, poison_nan, poison_nan}; };
  auto tex_rm = [&](Expr /*u*/, Expr v) -> fs::RGBA { return {clamp(v * 0.4f, 0.f, 1.f), poison_nan, poison_nan, poison_nan}; };

  fs::Result res;
  if (which == 0) {
    res = fs::spherical_aberration(tex_full, {rd(U), rd(V)}, rd(P0), rd(P1), rd(P2), rd(P3),
                                   rd(P4), Expr(0.2f), rd(P5), rd(P6), {rd(P7), Expr(0.5f)});
  } else if (which == 1) {
    res = fs::lens_rim_shading(tex_full, {rd(U), rd(V)}, cast<int32_t>(rd(P0)), cast<int32_t>(rd(P1)),
                               rd(P2), poison_nan, rd(P3), false);
  } else if (which == 2) {
    res = fs::lens_rim_shading(tex_full, {rd(U), rd(V)}, cast<int32_t>(rd(P0)), cast<int32_t>(rd(P1)),
                               rd(P2), poison_nan, rd(P3), true, rd(P4));
  } else if (which == 3) {
    res = fs::background_smear(tex_full, tex_mb, tex_rm, {rd(U), rd(V)}, rd(P0), rd(P1), {rd(P2), rd(P3)},
                               4, rd(P4), rd(P5), {rd(P6), Expr(0.2f)}, {rd(P7), Expr(0.7f)},
                               {Expr(0.2f), Expr(0.2f)}, {Expr(0.8f), Expr(0.8f)}, Expr(1.25f));
  } else {
    res = fs::motion_blur(tex_full, tex_mb, tex_rm, {rd(U), rd(V)}, rd(P0), rd(P1), {rd(P2), rd(P3)},
                          6, rd(P4), rd(P5), {rd(P6), Expr(0.2f)}, {rd(P7), Expr(0.7f)},
                          {Expr(0.2f), Expr(0.2f)}, {Expr(0.8f), Expr(0.8f)}, Expr(1.25f));
  }

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  Func out("fisheye_smear_runtime");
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

  static const char *names[5] = {
    "spherical_aberration",
    "lens_rim_shading_default",
    "lens_rim_shading_lightsize",
    "background_smear",
    "motion_blur"
  };
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = (which == 0) ? oracle_spherical_aberration(input[n])
          : (which == 1) ? oracle_lens_rim(input[n], false)
          : (which == 2) ? oracle_lens_rim(input[n], true)
          : (which == 3) ? oracle_smear(input[n], false)
                         : oracle_smear(input[n], true);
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
