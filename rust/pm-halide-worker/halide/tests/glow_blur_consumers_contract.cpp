#include "../generator/graph/glow_blur_consumers.h"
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
namespace gb = pixelmaster::graph::glow_blur_consumers;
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
  float expf_f32(float x) { float ux = use(x); if (!valid) return 0.f; volatile float r = std::exp(ux); return use(r); }
  float sqrtf_pos(float x) {
    float ux = use(x);
    if (!valid || ux < 0.f) { valid = false; return 0.f; }
    volatile float r = std::sqrt(ux);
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

static std::array<float, 4> sample_tex(F32 &f, float u, float v) {
  return {
    f.clampf(f.add(f.mul(u, 0.7f), 0.15f), 0.f, 1.f),
    f.clampf(f.add(f.mul(v, 0.6f), 0.2f), 0.f, 1.f),
    f.clampf(f.mul(f.add(u, v), 0.4f), 0.f, 1.f),
    f.clampf(f.add(f.mul(u, 0.25f), 0.5f), 0.f, 1.f)
  };
}

static std::array<float, 3> mix_rgb_f32(F32 &f, const std::array<float, 3> &a, const std::array<float, 3> &b, float t) {
  float omt = f.sub(1.f, t);
  return {
    f.add(f.mul(a[0], omt), f.mul(b[0], t)),
    f.add(f.mul(a[1], omt), f.mul(b[1], t)),
    f.add(f.mul(a[2], omt), f.mul(b[2], t))
  };
}

static std::array<float, 3> rgb_to_hsl_f32(F32 &f, const std::array<float, 3> &rgb) {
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
  float h = f.absf(f.add(f.div(f.sub(q3, q1), f.add(f.mul(6.f, c), eps)), q2));
  float l = f.sub(q0, f.mul(c, 0.5f));
  float s = f.div(c, f.add(f.sub(1.f, f.absf(f.sub(f.mul(l, 2.f), 1.f))), eps));
  return {h, s, l};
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

static Out oracle_blur_sigma(const Row &r, int u_sample) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float sigma = f.use(r[P0]), sx = f.use(r[P1]), sy = f.use(r[P2]);
  float adj3 = f.use(r[P3]), ir = f.use(r[P4]);
  auto src = sample_tex(f, u, v);
  float wsum = 1.f;
  std::array<float, 3> blur = {src[0], src[1], src[2]};
  for (int i = 1; i <= u_sample; ++i) {
    float i_f = static_cast<float>(i);
    float w = f.expf_f32(f.mul(i_f * i_f, sigma));
    float ox = f.mul(sx, i_f), oy = f.mul(sy, i_f);
    auto n_tap = sample_tex(f, f.sub(u, ox), f.sub(v, oy));
    auto p_tap = sample_tex(f, f.add(u, ox), f.add(v, oy));
    for (int k = 0; k < 3; ++k) {
      blur[k] = f.add(blur[k], f.mul(n_tap[k], w));
      blur[k] = f.add(blur[k], f.mul(p_tap[k], w));
    }
    wsum = f.add(wsum, f.mul(2.f, w));
  }
  for (int k = 0; k < 3; ++k) blur[k] = f.div(blur[k], wsum);
  if (f.valid && adj3 > 0.5f) {
    float a0 = f.use(r[P5]), a1 = 50.f, a2 = 25.f;
    auto hsl = rgb_to_hsl_f32(f, blur);
    auto hrgb = hsl_to_rgb_f32(f, {f.div(a0, 360.f), 1.f, 0.5f});
    auto mixed = mix_rgb_f32(f, {0.5f, 0.5f, 0.5f}, hrgb, f.div(a1, 100.f));
    float fac = f.div(a2, 100.f);
    if (fac <= -1.f) blur = {0.f, 0.f, 0.f};
    else if (fac >= 1.f) blur = {1.f, 1.f, 1.f};
    else if (fac >= 0.f) blur = blend3_f32(f, mixed, f.add(f.mul(f.mul(2.f, f.sub(1.f, fac)), f.sub(hsl[2], 1.f)), 1.f));
    else blur = blend3_f32(f, mixed, f.sub(f.mul(f.mul(2.f, f.add(1.f, fac)), hsl[2]), 1.f));
  }
  Out o;
  for (int k = 0; k < 3; ++k) o.rgba[k] = f.mul(blur[k], ir);
  o.rgba[3] = src[3];
  o.exact = {false, false, false, true};
  o.valid = f.valid;
  return o;
}

static float acr3_f32(F32 &f, float y, int ch) {
  if (y <= 0.f) return 0.f;
  if (y >= 1.f) return 1.f;
  float idx = f.floorf_f32(f.mul(y, 65535.f));
  float row = f.floorf_f32(f.div(idx, 256.f));
  float col = f.sub(idx, f.mul(256.f, f.floorf_f32(f.div(idx, 256.f))));
  float tx = f.div(f.add(col, 0.5f), 256.f);
  float ty = f.div(f.add(row, 0.5f), 256.f);
  return ch == 0 ? f.add(f.mul(tx, 0.7f), f.mul(ty, 0.3f))
                 : f.add(f.mul(tx, 0.4f), f.mul(ty, 0.5f));
}

static std::array<float, 3> rgb_tone_f32(F32 &f, std::array<float, 3> in, int ch) {
  float r = in[0], g = in[1], b = in[2];
  auto interp = [&](int ilg, int imd, int ism) {
    float lg = in[ilg], md = in[imd], sm = in[ism];
    float dlg = acr3_f32(f, lg, ch), dsm = acr3_f32(f, sm, ch);
    float dmd = f.add(dsm, f.div(f.mul(f.sub(dlg, dsm), f.sub(md, sm)), f.sub(lg, sm)));
    std::array<float, 3> res;
    res[ilg] = dlg; res[imd] = dmd; res[ism] = dsm;
    return res;
  };
  if (r >= g) {
    if (g > b) return interp(0, 1, 2);
    if (b > r) return interp(2, 0, 1);
    if (b > g) return interp(0, 2, 1);
    float d = acr3_f32(f, r, ch);
    return {d, d, d};
  }
  if (r >= b) return interp(1, 0, 2);
  if (b > g) return interp(2, 1, 0);
  return interp(1, 2, 0);
}

static std::array<float, 3> mat3_f32(F32 &f, const std::array<float, 9> &m, const std::array<float, 3> &v) {
  return {
    f.add(f.add(f.mul(m[0], v[0]), f.mul(m[3], v[1])), f.mul(m[6], v[2])),
    f.add(f.add(f.mul(m[1], v[0]), f.mul(m[4], v[1])), f.mul(m[7], v[2])),
    f.add(f.add(f.mul(m[2], v[0]), f.mul(m[5], v[1])), f.mul(m[8], v[2]))
  };
}

static Out oracle_gamma(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  std::array<float, 3> src = {f.use(u), f.use(v), f.use(r[P0])};
  std::array<float, 3> lin;
  for (int k = 0; k < 3; ++k) {
    lin[k] = (src[k] <= 0.04045f)
           ? f.div(src[k], 12.92f)
           : f.powf_glsl(f.div(f.add(src[k], 0.055f), 1.055f), 2.4f);
  }
  constexpr std::array<float, 9> m{
    0.5290189743f, 0.0982636809f, 0.0168586187f,
    0.3302165866f, 0.8732445240f, 0.1177721843f,
    0.1407644302f, 0.0284917951f, 0.8653692007f};
  auto pro = mat3_f32(f, m, lin);
  auto dst = rgb_tone_f32(f, pro, 0);
  Out o;
  o.rgba = {dst[0], dst[1], dst[2], 1.f};
  o.exact = {false, false, false, true};
  o.valid = f.valid;
  return o;
}

static Out oracle_gamma_inv(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  std::array<float, 3> src = {f.use(u), f.use(v), f.use(r[P0])};
  float src_a = f.use(r[P1]);
  auto acr = rgb_tone_f32(f, src, 1);
  constexpr std::array<float, 9> m{
    2.0342894558905487f, -0.22892475329199691f, -0.0084694439045312001f,
    -0.72730814868845073f, 1.2317165835073633f, -0.15332600054865642f,
    -0.30698130720209871f, -0.0027918302153664733f, 1.1617954444531875f};
  auto ls = mat3_f32(f, m, acr);
  Out o;
  for (int k = 0; k < 3; ++k) {
    float c = f.clampf(ls[k], 0.f, 1.f);
    o.rgba[k] = (c <= 0.0031308f)
              ? f.mul(c, 12.92f)
              : f.sub(f.mul(1.055f, f.powf_glsl(c, f.div(1.f, 2.4f))), 0.055f);
  }
  o.rgba[3] = src_a;
  o.exact = {false, false, false, true};
  o.valid = f.valid;
  return o;
}

static Out oracle_radial_blur(const Row &r, int num_samples) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float deg = f.use(r[P0]), sx = f.use(r[P1]), sy = f.use(r[P2]);
  float ns = static_cast<float>(num_samples);
  auto c = sample_tex(f, u, v);
  std::array<float, 3> all_c = {f.div(c[0], ns), f.div(c[1], ns), f.div(c[2], ns)};
  float all_w = f.div(1.f, ns);
  float dx = f.sub(u, 0.5f), dy = f.sub(v, 0.5f);
  float dot_d = f.add(f.mul(dx, dx), f.mul(dy, dy));
  Out o;
  if (!f.valid || !(dot_d > 0.f)) { o.valid = false; return o; }
  float dis = f.sqrtf_pos(dot_d);
  float dirx = f.div(dx, dis), diry = f.div(dy, dis);
  float rx = f.mul(f.mul(f.mul(dirx, sx), dis), deg);
  float ry = f.mul(f.mul(f.mul(diry, sy), dis), deg);
  for (int i = 1; i <= num_samples; ++i) {
    float i_f = static_cast<float>(i);
    float w = f.div(i_f, ns);
    float tx = f.clampf(f.sub(u, f.mul(rx, i_f)), 0.f, 1.f);
    float ty = f.clampf(f.sub(v, f.mul(ry, i_f)), 0.f, 1.f);
    auto tap = sample_tex(f, tx, ty);
    for (int k = 0; k < 3; ++k) all_c[k] = f.add(all_c[k], f.mul(tap[k], w));
    all_w = f.add(all_w, w);
  }
  o.rgba = {f.div(all_c[0], all_w), f.div(all_c[1], all_w), f.div(all_c[2], all_w), 1.f};
  o.exact = {false, false, false, true};
  o.valid = f.valid;
  return o;
}

static std::vector<Row> rows(int which) {
  std::mt19937 g(13001 + which);
  std::uniform_real_distribution<float> uv(0.02f, 0.98f), sig(-0.5f, -0.01f), st(-0.02f, 0.02f), ir(0.2f, 1.5f);
  constexpr float m_pro[9]{
    0.5290189743f, 0.0982636809f, 0.0168586187f,
    0.3302165866f, 0.8732445240f, 0.1177721843f,
    0.1407644302f, 0.0284917951f, 0.8653692007f};
  auto clear_65535 = [&](float y) {
    if (y <= 0.f || y >= 1.f) return true;
    float s = y * 65535.f;
    float frac = s - std::floor(s);
    return frac >= 0.05f && frac <= 0.95f;
  };
  auto safe_gamma_row = [&](float r0, float g0, float b0) {
    if (!clear_65535(r0) || !clear_65535(g0) || !clear_65535(b0)) return false;
    float s3[3] = {r0, g0, b0};
    float lin[3]{};
    for (int k = 0; k < 3; ++k)
      lin[k] = (s3[k] <= 0.04045f) ? (s3[k] / 12.92f) : std::pow((s3[k] + 0.055f) / 1.055f, 2.4f);
    for (int row = 0; row < 3; ++row) {
      float p = m_pro[row] * lin[0] + m_pro[row + 3] * lin[1] + m_pro[row + 6] * lin[2];
      if (!clear_65535(p)) return false;
    }
    return true;
  };
  std::vector<Row> a(N);
  for (int n = 0; n < N; ++n) {
    Row &r = a[n];
    if (n >= B) {
      for (;;) {
        r[U] = uv(g); r[V] = uv(g);
        if (which <= 1) {
          r[P0] = sig(g); r[P1] = st(g); r[P2] = st(g);
          r[P3] = (n % 2 == 0) ? 0.f : 1.f;
          r[P4] = ir(g); r[P5] = 180.f;
          break;
        } else if (which == 2 || which == 3) {
          r[P0] = uv(g); r[P1] = uv(g);
          if (safe_gamma_row(r[U], r[V], r[P0])) break;
        } else {
          r[P0] = ir(g); r[P1] = st(g); r[P2] = st(g);
          break;
        }
      }
    } else {
      r = {0.3f, 0.6f, 0.2f, 0.5f, 0.01f, 0.f, 1.f, 90.f};
      switch (n) {
        case 0: r = {0.f, 0.f, 0.f, 0.5f, 0.01f, 0.f, 1.f, 0.f}; break;       // (0,0,0) Case 4 r==g==b and ACR3 <=0
        case 1: r = {1.f, 1.f, 1.f, 0.75f, 0.01f, 1.f, 1.f, 180.f}; break;    // (1,1,1) Case 4 and ACR3 >=1
        case 2: r = {0.5f, 0.5f, 0.5f, 0.01f, 0.01f, 0.f, 1.f, 0.f}; break;   // RadialBlur (0.5, 0.5) -> invalid
        case 3: r = {0.8f, 0.5f, 0.2f, 0.01f, 0.01f, 1.f, 1.f, 45.f}; break;  // Case 1: r >= g > b
        case 4: r = {0.5f, 0.2f, 0.8f, 0.01f, 0.01f, 1.f, 1.f, 45.f}; break;  // Case 2: b > r >= g
        case 5: r = {0.8f, 0.2f, 0.5f, 0.01f, 0.01f, 1.f, 1.f, 45.f}; break;  // Case 3: r >= b > g
        case 6: r = {0.5f, 0.8f, 0.2f, 0.01f, 0.01f, 1.f, 1.f, 45.f}; break;  // Case 5: g > r >= b
        case 7: r = {0.2f, 0.5f, 0.8f, 0.01f, 0.01f, 1.f, 1.f, 45.f}; break;  // Case 6: b > g > r
        case 8: r = {0.2f, 0.8f, 0.5f, 0.01f, 0.01f, 1.f, 1.f, 45.f}; break;  // Case 7: g >= b > r
        case 9: r = {std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.1f, 0.01f, 0.01f, 0.f, 1.f, 0.f}; break;
        case 10: r = {0.5f, std::numeric_limits<float>::infinity(), 0.1f, 0.01f, 0.01f, 0.f, 1.f, 0.f}; break;
        case 11: r = {0.02f, 0.001f, 0.03f, 0.01f, 0.01f, 0.f, 1.f, 0.f}; break; // sRGB_to_Linear / Linear_to_sRGB low branch
        case 12: r = {3e38f, 0.5f, 0.2f, 0.01f, 0.01f, 0.f, 1.f, 0.f}; break;
        default:
          r[U] = std::nextafter(0.5f, 1.f);
          r[V] = std::nextafter(0.5f, 0.f);
          r[P0] = (which <= 1) ? -0.1f : 0.4f;
          r[P3] = (n % 2 == 0) ? 0.f : 1.f;
          break;
      }
    }
  }
  return a;
}

static void check_api_rejections() {
  bool threw = false;
  try { gb::check_valid(false); } catch (const std::domain_error &) { threw = true; }
  need(threw, "check_valid(false) must throw");
  gb::check_valid(true);
  auto dummy = [](Expr u, Expr v) -> gb::RGBA { return {u, v, u, v}; };
  auto z4 = gb::RGBA{Expr(0.f), Expr(0.f), Expr(0.f), Expr(0.f)};
  threw = false;
  try { gb::glow_blur_sigma(gb::Sampler{}, {Expr(0.f), Expr(0.f)}, 2, Expr(-0.1f), {Expr(0.f), Expr(0.f)}, z4, Expr(1.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "glow_blur_sigma missing sampler must throw");
  threw = false;
  try { gb::glow_blur_sigma(dummy, {Expr(0.f), Expr(0.f)}, -1, Expr(-0.1f), {Expr(0.f), Expr(0.f)}, z4, Expr(1.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "u_sample=-1 must throw");
  threw = false;
  try { gb::glow_blur_sigma(dummy, {Expr(0.f), Expr(0.f)}, 13, Expr(-0.1f), {Expr(0.f), Expr(0.f)}, z4, Expr(1.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "u_sample=13 must throw");
  threw = false;
  try { gb::glow_gamma(dummy, gb::Sampler{}, {Expr(0.f), Expr(0.f)}); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing acr3_lut must throw");
  threw = false;
  try { gb::glow_gamma_inv(dummy, gb::Sampler{}, {Expr(0.f), Expr(0.f)}); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing acr3_lut_forward must throw");
  threw = false;
  try { gb::glow_radial_blur(dummy, {Expr(0.f), Expr(0.f)}, Expr(0.5f), 0, {Expr(0.1f), Expr(0.1f)}); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "num_samples=0 must throw");
  threw = false;
  try { gb::glow_radial_blur(dummy, {Expr(0.f), Expr(0.f)}, Expr(0.5f), 17, {Expr(0.1f), Expr(0.1f)}); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "num_samples=17 must throw");
  threw = false;
  try {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    gb::glow_gamma(dummy, dummy, {vec, Expr(0.f)});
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

  auto r_add = [](Expr a, Expr b) { return pixelmaster::graph::uv_rounding::f32(pixelmaster::graph::uv_rounding::wide(a) + pixelmaster::graph::uv_rounding::wide(b)); };
  auto r_mul = [](Expr a, Expr b) { return pixelmaster::graph::uv_rounding::f32(pixelmaster::graph::uv_rounding::wide(a) * pixelmaster::graph::uv_rounding::wide(b)); };
  auto tex_full = [&](Expr u, Expr v) -> gb::RGBA {
    return {
      clamp(r_add(r_mul(u, 0.7f), 0.15f), 0.f, 1.f),
      clamp(r_add(r_mul(v, 0.6f), 0.2f), 0.f, 1.f),
      clamp(r_mul(r_add(u, v), 0.4f), 0.f, 1.f),
      clamp(r_add(r_mul(u, 0.25f), 0.5f), 0.f, 1.f)
    };
  };
  auto tex_no_alpha = [&](Expr u, Expr v) -> gb::RGBA {
    return {
      clamp(r_add(r_mul(u, 0.7f), 0.15f), 0.f, 1.f),
      clamp(r_add(r_mul(v, 0.6f), 0.2f), 0.f, 1.f),
      clamp(r_mul(r_add(u, v), 0.4f), 0.f, 1.f),
      poison_nan
    };
  };
  auto tex_gamma_in = [&](Expr /*u*/, Expr /*v*/) -> gb::RGBA {
    return {rd(U), rd(V), rd(P0), poison_nan};
  };
  auto tex_ginv_in = [&](Expr /*u*/, Expr /*v*/) -> gb::RGBA {
    return {rd(U), rd(V), rd(P0), rd(P1)};
  };
  auto tex_lut = [&](Expr u, Expr v) -> gb::RGBA {
    return {r_add(r_mul(u, 0.7f), r_mul(v, 0.3f)), r_add(r_mul(u, 0.4f), r_mul(v, 0.5f)), poison_nan, poison_nan};
  };

  gb::Result res;
  if (which == 0) res = gb::glow_blur_sigma(tex_full, {rd(U), rd(V)}, 0, rd(P0), {rd(P1), rd(P2)}, {rd(P5), Expr(50.f), Expr(25.f), rd(P3)}, rd(P4));
  else if (which == 1) res = gb::glow_blur_sigma(tex_full, {rd(U), rd(V)}, 4, rd(P0), {rd(P1), rd(P2)}, {rd(P5), Expr(50.f), Expr(25.f), rd(P3)}, rd(P4));
  else if (which == 2) res = gb::glow_gamma(tex_gamma_in, tex_lut, {rd(U), rd(V)});
  else if (which == 3) res = gb::glow_gamma_inv(tex_ginv_in, tex_lut, {rd(U), rd(V)});
  else if (which == 4) res = gb::glow_radial_blur(tex_no_alpha, {rd(U), rd(V)}, rd(P0), 1, {rd(P1), rd(P2)});
  else res = gb::glow_radial_blur(tex_no_alpha, {rd(U), rd(V)}, rd(P0), 8, {rd(P1), rd(P2)});

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  Func out("glow_blur_runtime");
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

  static const char *names[6] = {
    "glow_blur_sigma_0", "glow_blur_sigma_4",
    "glow_gamma", "glow_gamma_inv",
    "glow_radial_blur_1", "glow_radial_blur_8"
  };
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = (which == 0) ? oracle_blur_sigma(input[n], 0)
          : (which == 1) ? oracle_blur_sigma(input[n], 4)
          : (which == 2) ? oracle_gamma(input[n])
          : (which == 3) ? oracle_gamma_inv(input[n])
          : (which == 4) ? oracle_radial_blur(input[n], 1)
                         : oracle_radial_blur(input[n], 8);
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
