#include "../generator/graph/glow_threshold_consumers.h"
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
namespace gt = pixelmaster::graph::glow_threshold_consumers;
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
  float minf(float a, float b) { float ua = use(a), ub = use(b); return ua < ub ? ua : ub; }
  float maxf(float a, float b) { float ua = use(a), ub = use(b); return ua > ub ? ua : ub; }
  float absf(float a) { float ua = use(a); return std::fabs(ua); }
  float clampf(float x, float lo, float hi) { float ux = use(x); return ux < lo ? lo : (ux > hi ? hi : ux); }
  float floorf_f32(float x) { float ux = use(x); volatile float r = std::floor(ux); return use(r); }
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

static std::array<float, 3> sample_lut(F32 &f, float u, float v) {
  return {
    f.add(f.mul(u, 0.6f), f.mul(v, 0.2f)),
    f.add(f.mul(u, 0.4f), f.mul(v, 0.3f)),
    f.add(f.mul(u, 0.5f), f.mul(v, 0.25f))
  };
}

static Out oracle_norm_gamma_inv(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float src_a = f.use(r[P0]);
  float org_a = f.use(r[P1]);
  Out o;
  o.rgba[3] = org_a;
  o.exact[3] = true;
  if (!f.valid) { o.valid = false; return o; }
  if (src_a > 0.f) {
    float lut_max = f.use(r[P2]);
    float rgb[3] = {f.mul(u, 1.5f), f.mul(v, 1.2f), f.add(u, v)};
    for (int k = 0; k < 3; ++k) {
      float d = f.div(rgb[k], src_a);
      float idx_i = f.floorf_f32(d);
      float idx_x = f.sub(d, idx_i);
      float idx_v = f.mul(idx_i, lut_max);
      o.rgba[k] = sample_lut(f, f.use(idx_x), f.use(idx_v))[k];
    }
  } else {
    o.rgba[0] = f.add(u, 0.1f);
    o.rgba[1] = f.add(v, 0.2f);
    o.rgba[2] = f.mul(u, 0.5f);
    o.exact[0] = o.exact[1] = o.exact[2] = true;
  }
  o.valid = f.valid;
  return o;
}

static Out oracle_threshold_rgb_gamma(const Row &r, int u_gamma) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float src[4] = {
    f.use(u),
    f.use(v),
    f.add(f.mul(u, 0.5f), f.mul(v, 0.5f)),
    f.add(f.mul(u, 0.25f), 0.5f)
  };
  float thresh = f.use(r[P2]), smooth = f.use(r[P3]);
  Out o;
  for (int k = 0; k < 3; ++k) {
    if (f.valid && src[k] < thresh) {
      float q = f.div(src[k], thresh);
      o.rgba[k] = f.mul(f.mul(q, src[k]), smooth);
      o.exact[k] = false;
    } else {
      o.rgba[k] = src[k];
      o.exact[k] = (u_gamma != 1);
    }
  }
  o.rgba[3] = src[3];
  o.exact[3] = (u_gamma != 1);
  if (f.valid && u_gamma == 1) {
    float gv = f.use(r[P4]);
    for (int k = 0; k < 4; ++k) {
      o.rgba[k] = f.powf_glsl(o.rgba[k], gv);
      o.exact[k] = false;
    }
  }
  o.valid = f.valid;
  return o;
}

static Out oracle_outher_glow(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float src[3] = {f.use(u), f.use(v), f.mul(f.add(u, v), 0.5f)};
  float inew = f.use(r[P0]);
  Out o;
  o.rgba[3] = 1.f;
  o.exact = {false, false, false, true};
  if (!f.valid) { o.valid = false; return o; }
  if (inew < 0.5f) {
    float th = f.use(r[P1]), lmin = f.use(r[P2]), umask = f.use(r[P3]);
    float og[3];
    for (int k = 0; k < 3; ++k) og[k] = f.powf_glsl(src[k], th);
    float gray0 = f.add(f.add(f.mul(src[0], 0.298912f), f.mul(src[1], 0.586611f)), f.mul(src[2], 0.114478f));
    float lum = f.clampf(gray0, 0.f, 1.f);
    if (f.valid && umask > 0.5f) {
      float um = f.clampf(f.add(u, 0.2f), 0.f, 1.f);
      lum = f.mul(lum, um);
    }
    lum = f.powf_glsl(lum, th);
    float scale = f.div(1.f, f.sub(1.f, lmin));
    for (int k = 0; k < 3; ++k) {
      float prod = f.mul(og[k], lum);
      float tmp = f.maxf(f.sub(prod, lmin), 0.f);
      o.rgba[k] = f.mul(tmp, scale);
    }
  } else {
    float br = f.use(r[P4]);
    for (int k = 0; k < 3; ++k) o.rgba[k] = f.mul(src[k], br);
  }
  o.valid = f.valid;
  return o;
}

static std::array<float, 3> mix_rgb_f32(F32 &f, const std::array<float, 3> &a, const std::array<float, 3> &b, float t) {
  float omt = f.sub(1.f, t);
  return {
    f.add(f.mul(a[0], omt), f.mul(b[0], t)),
    f.add(f.mul(a[1], omt), f.mul(b[1], t)),
    f.add(f.mul(a[2], omt), f.mul(b[2], t))
  };
}

static std::array<float, 3> rgb_to_hcv_f32(F32 &f, const std::array<float, 3> &rgb) {
  constexpr float eps = 0.001f;
  bool gb_lt = rgb[1] < rgb[2];
  float p0 = gb_lt ? rgb[2] : rgb[1];
  float p1 = gb_lt ? rgb[1] : rgb[2];
  float p2 = gb_lt ? -1.f : 0.f;
  float p3 = gb_lt ? 0.66666667f : -0.33333333f;
  bool r_lt = rgb[0] < p0;
  float q0 = r_lt ? p0 : rgb[0];
  float q1 = p1;
  float q2 = r_lt ? p3 : p2;
  float q3 = r_lt ? rgb[0] : p0;
  float c = f.sub(q0, f.minf(q3, q1));
  float denom = f.add(f.mul(6.f, c), eps);
  float h = f.absf(f.add(f.div(f.sub(q3, q1), denom), q2));
  return {h, c, q0};
}

static std::array<float, 3> rgb_to_hsl_f32(F32 &f, const std::array<float, 3> &rgb) {
  constexpr float eps = 0.001f;
  auto hcv = rgb_to_hcv_f32(f, rgb);
  float l = f.sub(hcv[2], f.mul(hcv[1], 0.5f));
  float abs_l = f.absf(f.sub(f.mul(l, 2.f), 1.f));
  float s = f.div(hcv[1], f.add(f.sub(1.f, abs_l), eps));
  return {hcv[0], s, l};
}

static std::array<float, 3> hsl_to_rgb_f32(F32 &f, const std::array<float, 3> &hsl) {
  float x = f.mul(hsl[0], 6.f);
  float r0 = f.clampf(f.sub(f.absf(f.sub(x, 3.f)), 1.f), 0.f, 1.f);
  float g0 = f.clampf(f.sub(2.f, f.absf(f.sub(x, 2.f))), 0.f, 1.f);
  float b0 = f.clampf(f.sub(2.f, f.absf(f.sub(x, 4.f))), 0.f, 1.f);
  float c = f.mul(f.sub(1.f, f.absf(f.sub(f.mul(2.f, hsl[2]), 1.f))), hsl[1]);
  return {
    f.clampf(f.add(f.mul(f.sub(r0, 0.5f), c), hsl[2]), 0.f, 1.f),
    f.clampf(f.add(f.mul(f.sub(g0, 0.5f), c), hsl[2]), 0.f, 1.f),
    f.clampf(f.add(f.mul(f.sub(b0, 0.5f), c), hsl[2]), 0.f, 1.f)
  };
}

static std::array<float, 3> blend3_f32(F32 &f, const std::array<float, 3> &c, float pos) {
  if (pos < 0.f) return mix_rgb_f32(f, {0.f, 0.f, 0.f}, c, f.add(pos, 1.f));
  if (pos > 0.f) return mix_rgb_f32(f, c, {1.f, 1.f, 1.f}, pos);
  return c;
}

static Out oracle_show_range(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  std::array<float, 3> col = {f.clampf(u, 0.f, 1.f), f.clampf(v, 0.f, 1.f), f.clampf(f.mul(f.add(u, v), 0.5f), 0.f, 1.f)};
  float src_a = f.use(r[P1]);
  float adj0 = f.use(r[P2]), adj1 = f.use(r[P3]), adj2 = f.use(r[P4]), adj3 = f.use(r[P5]);
  Out o;
  o.rgba[3] = src_a;
  o.exact = {false, false, false, true};
  if (!f.valid) { o.valid = false; return o; }
  if (adj3 <= 0.5f) {
    float dH = f.div(adj0, 360.f);
    float dS = f.div(adj1, 100.f);
    float dL = f.div(adj2, 100.f);
    std::array<float, 3> nrgb;
    if (dL > 0.f) {
      float omt = f.sub(1.f, dL);
      for (int k = 0; k < 3; ++k) nrgb[k] = f.sub(1.f, f.mul(f.sub(1.f, col[k]), omt));
    } else {
      float g = f.add(1.f, dL);
      for (int k = 0; k < 3; ++k) nrgb[k] = f.mul(col[k], g);
    }
    auto hsl = rgb_to_hsl_f32(f, nrgb);
    float h = f.add(hsl[0], dH);
    if (h > 1.f) h = f.sub(h, 1.f);
    if (h < 0.f) h = f.add(h, 1.f);
    float s = (dS >= 0.f) ? f.div(hsl[1], f.sub(1.f, dS)) : f.mul(hsl[1], f.add(1.f, dS));
    s = f.minf(f.maxf(s, 0.f), 1.f);
    auto rgb = hsl_to_rgb_f32(f, {h, s, hsl[2]});
    for (int k = 0; k < 3; ++k) o.rgba[k] = rgb[k];
  } else {
    auto hsl = rgb_to_hsl_f32(f, col);
    float hue_c = f.div(adj0, 360.f);
    auto hue_rgb = hsl_to_rgb_f32(f, {hue_c, 1.f, 0.5f});
    float alpha = f.div(adj1, 100.f);
    auto mixed = mix_rgb_f32(f, {0.5f, 0.5f, 0.5f}, hue_rgb, alpha);
    float factor = f.div(adj2, 100.f);
    std::array<float, 3> rgb;
    if (factor <= -1.f) rgb = {0.f, 0.f, 0.f};
    else if (factor >= 1.f) rgb = {1.f, 1.f, 1.f};
    else if (factor >= 0.f) rgb = blend3_f32(f, mixed, f.add(f.mul(f.mul(2.f, f.sub(1.f, factor)), f.sub(hsl[2], 1.f)), 1.f));
    else rgb = blend3_f32(f, mixed, f.sub(f.mul(f.mul(2.f, f.add(1.f, factor)), hsl[2]), 1.f));
    for (int k = 0; k < 3; ++k) o.rgba[k] = rgb[k];
  }
  o.valid = f.valid;
  return o;
}

static std::vector<Row> rows(int which) {
  std::mt19937 g(12902 + which);
  std::uniform_real_distribution<float> uv(0.05f, 0.95f), sa(0.1f, 1.f), oa(0.f, 1.f), th(0.1f, 0.8f);
  std::uniform_real_distribution<float> gv(0.4f, 2.2f), adjh(-180.f, 360.f), adjs(-100.f, 95.f), adjl(-100.f, 100.f);
  std::vector<Row> a(N);
  for (int n = 0; n < N; ++n) {
    Row &r = a[n];
    if (n >= B) {
      r[U] = uv(g); r[V] = uv(g);
      if (which == 0) {
        r[P0] = (n % 3 == 0) ? 0.f : sa(g);
        r[P1] = oa(g);
        r[P2] = 0.25f;
      } else if (which == 1 || which == 2) {
        r[P2] = th(g); r[P3] = th(g); r[P4] = gv(g);
      } else if (which == 3) {
        r[P0] = (n % 2 == 0) ? 0.f : 1.f;
        r[P1] = gv(g);
        r[P2] = th(g) * 0.5f;
        r[P3] = (n % 4 == 0) ? 1.f : 0.f;
        r[P4] = gv(g);
      } else {
        r[P1] = oa(g);
        r[P2] = adjh(g); r[P3] = adjs(g); r[P4] = adjl(g);
        r[P5] = (n % 2 == 0) ? 0.f : 1.f;
      }
    } else {
      r = {0.3f, 0.6f, 0.5f, 0.5f, 0.5f, 0.5f, 1.2f, 0.f};
      switch (n) {
        case 0: r = {0.f, 0.f, 0.f, 0.25f, 0.f, 0.f, 0.f, 0.f}; break;
        case 1: r = {0.5f, 0.5f, 1.f, 0.75f, 0.25f, 1.f, 1.f, 1.f}; break;
        case 2: r = {0.2f, 0.8f, 0.f, 0.5f, 0.f, 0.5f, 0.f, 0.f}; break; // threshold==0 with positive src -> valid
        case 3: r = {-0.2f, 0.5f, 0.f, 1.f, 0.f, 0.5f, 2.f, 0.f}; break; // threshold==0 with negative src -> div-by-zero invalid
        case 4: r = {std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 1.f, 0.f}; break;
        case 5: r = {0.5f, std::numeric_limits<float>::infinity(), 0.5f, 0.5f, 0.5f, 0.5f, 1.f, 0.f}; break;
        case 6: r = {-0.3f, 0.4f, 0.f, 1.f, 0.5f, 0.5f, 2.f, 0.f}; break; // negative base for pow
        case 7: r = {0.f, 0.5f, 0.f, 1.f, 0.5f, 0.5f, 0.f, 0.f}; break; // 0^0 -> invalid in gamma/outherglow
        case 8: r = {0.f, 0.5f, 0.f, 1.f, 0.5f, 0.5f, -1.f, 0.f}; break; // 0^-1 -> invalid
        case 9: r = {0.4f, 0.5f, 0.f, 1.f, 1.f, 1.f, 1.f, 0.f}; break; // Levels_min == 1.0 -> invalid in old branch
        case 10: r = {0.4f, 0.5f, 1.f, 1.f, 1.f, 1.f, 1.5f, 0.f}; break; // Levels_min == 1.0 in new branch -> valid
        case 11: r = {0.5f, 0.5f, 0.5f, 0.5f, 180.f, 100.f, 0.f, 0.f}; break; // delta_S == 1.0 -> div-by-zero in HueSaturation
        case 12: r = {0.5f, 0.5f, 0.5f, 0.5f, 180.f, 100.f, -100.f, 1.f}; break; // factor <= -1 in Colorized
        case 13: r = {0.5f, 0.5f, 0.5f, 0.5f, 180.f, 100.f, 100.f, 1.f}; break; // factor >= 1 in Colorized
        case 14: r = {0.5f, 0.5f, 0.5f, 0.5f, 180.f, 50.f, 50.f, 1.f}; break; // factor >= 0 in Colorized
        case 15: r = {0.5f, 0.5f, 0.5f, 0.5f, 180.f, 50.f, -50.f, 1.f}; break; // factor < 0 in Colorized
        case 16: r = {0.2f, 0.3f, 0.5f, 0.5f, 90.f, -20.f, 20.f, 0.f}; break;
        case 17: r = {1e38f, 0.5f, 1.f, 0.5f, 0.5f, 0.5f, 2.f, 0.f}; break;
        default:
          r[U] = std::nextafter(0.5f, 1.f);
          r[V] = std::nextafter(0.5f, 0.f);
          r[P0] = (n % 2 == 0) ? 0.f : 0.75f;
          r[P1] = 0.5f;
          r[P2] = 0.4f;
          r[P3] = 0.6f;
          r[P4] = (which == 1 || which == 2) ? ((n % 2 == 0) ? 1.5f : 0.75f)
                                              : ((n % 2 == 0) ? 1.5f : -25.f);
          r[P5] = (n % 3 == 0) ? 1.f : 0.f;
          break;
      }
    }
  }
  return a;
}

static void check_api_rejections() {
  bool threw = false;
  try { gt::check_valid(false); } catch (const std::domain_error &) { threw = true; }
  need(threw, "check_valid(false) must throw");
  gt::check_valid(true);
  auto dummy = [](Expr u, Expr v) -> gt::RGBA { return {u, v, u, v}; };
  threw = false;
  try { gt::lbs_normalize_and_gamma_inv(gt::Sampler{}, dummy, dummy, {Expr(0.f), Expr(0.f)}, Expr(0.25f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing s_src_tex must throw");
  threw = false;
  try { gt::threshold_rgb_gamma(gt::Sampler{}, {Expr(0.f), Expr(0.f)}, Expr(0.5f), Expr(0.5f), Expr(0), Expr(1.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing threshold sampler must throw");
  threw = false;
  try { gt::threshold_rgb_gamma(dummy, {Expr(0.f), Expr(0.f)}, Expr(0.5f), Expr(0.5f), Expr(1.f), Expr(1.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "non-int32 u_gamma must throw");
  threw = false;
  try { gt::glow_outher_glow(dummy, gt::Sampler{}, {Expr(0.f), Expr(0.f)}, Expr(1.f), Expr(0.f), Expr(0.f), Expr(0.f), Expr(1.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing user_mask must throw");
  threw = false;
  try { gt::glow_show_range(gt::Sampler{}, {Expr(0.f), Expr(0.f)}, {Expr(0.f), Expr(0.f), Expr(0.f), Expr(0.f)}); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing glow_show_range sampler must throw");
  threw = false;
  try {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    gt::glow_show_range(dummy, {vec, Expr(0.f)}, {Expr(0.f), Expr(0.f), Expr(0.f), Expr(0.f)});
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

  auto tex_src_norm = [&](Expr u, Expr v) -> gt::RGBA {
    Expr a = rd(P0);
    return {select(a > 0.f, u * 1.5f, poison_nan),
            select(a > 0.f, v * 1.2f, poison_nan),
            select(a > 0.f, u + v, poison_nan),
            a};
  };
  auto tex_org_norm = [&](Expr u, Expr v) -> gt::RGBA {
    Expr a = rd(P0);
    return {select(a > 0.f, poison_nan, u + 0.1f),
            select(a > 0.f, poison_nan, v + 0.2f),
            select(a > 0.f, poison_nan, u * 0.5f),
            rd(P1)};
  };
  auto tex_lut = [&](Expr u, Expr v) -> gt::RGBA {
    return {u * 0.6f + v * 0.2f, u * 0.4f + v * 0.3f, u * 0.5f + v * 0.25f, poison_nan};
  };
  auto tex_thresh = [&](Expr u, Expr v) -> gt::RGBA {
    return {u, v, u * 0.5f + v * 0.5f, u * 0.25f + 0.5f};
  };
  auto tex_og = [&](Expr u, Expr v) -> gt::RGBA {
    return {u, v, (u + v) * 0.5f, poison_nan};
  };
  auto tex_um = [&](Expr u, Expr /*v*/) -> gt::RGBA {
    return {clamp(u + 0.2f, 0.f, 1.f), poison_nan, poison_nan, poison_nan};
  };
  auto tex_sr = [&](Expr u, Expr v) -> gt::RGBA {
    return {clamp(u, 0.f, 1.f), clamp(v, 0.f, 1.f), clamp((u + v) * 0.5f, 0.f, 1.f), rd(P1)};
  };

  gt::Result res;
  if (which == 0) res = gt::lbs_normalize_and_gamma_inv(tex_src_norm, tex_org_norm, tex_lut, {rd(U), rd(V)}, rd(P2));
  else if (which == 1) res = gt::threshold_rgb_gamma(tex_thresh, {rd(U), rd(V)}, rd(P2), rd(P3), Expr(0), rd(P4));
  else if (which == 2) res = gt::threshold_rgb_gamma(tex_thresh, {rd(U), rd(V)}, rd(P2), rd(P3), Expr(1), rd(P4));
  else if (which == 3) res = gt::glow_outher_glow(tex_og, tex_um, {rd(U), rd(V)}, rd(P1), rd(P2), rd(P3), rd(P0), rd(P4));
  else res = gt::glow_show_range(tex_sr, {rd(U), rd(V)}, {rd(P2), rd(P3), rd(P4), rd(P5)});

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  Func out("glow_threshold_runtime");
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
    "lbs_normalize_and_gamma_inv",
    "threshold_rgb_gamma_off",
    "threshold_rgb_gamma_on",
    "glow_outher_glow",
    "glow_show_range"
  };
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = (which == 0) ? oracle_norm_gamma_inv(input[n])
          : (which == 1) ? oracle_threshold_rgb_gamma(input[n], 0)
          : (which == 2) ? oracle_threshold_rgb_gamma(input[n], 1)
          : (which == 3) ? oracle_outher_glow(input[n])
                         : oracle_show_range(input[n]);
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
