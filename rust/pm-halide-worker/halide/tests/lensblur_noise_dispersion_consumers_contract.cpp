#include "../generator/graph/lensblur_noise_dispersion_consumers.h"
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
namespace lnd = pixelmaster::graph::lensblur_noise_dispersion_consumers;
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
  float minf(float a, float b) { float ua = use(a), ub = use(b); return ua < ub ? ua : ub; }
  float maxf(float a, float b) { float ua = use(a), ub = use(b); return ua > ub ? ua : ub; }
  float absf(float a) { float ua = use(a); return std::fabs(ua); }
  float clampf(float x, float lo, float hi) { float ux = use(x); return ux < lo ? lo : (ux > hi ? hi : ux); }
  float sqrtf_pos(float x) {
    float ux = use(x);
    if (!valid || ux < 0.f) { valid = false; return 0.f; }
    volatile float r = std::sqrt(ux);
    return use(r);
  }
  float mix_f32(float a, float b, float t) { return add(mul(a, sub(1.f, t)), mul(b, t)); }
  float smoothstep_f32(float e0, float e1, float x) {
    float ue0 = use(e0), ue1 = use(e1), ux = use(x);
    if (!valid || !(ue0 < ue1)) { valid = false; return 0.f; }
    float t = clampf(div(sub(ux, ue0), sub(ue1, ue0)), 0.f, 1.f);
    return mul(mul(t, t), sub(3.f, mul(2.f, t)));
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

static Out oracle_lf_noise(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  auto rgba = sample_tex(f, u, v);
  float depth = f.clampf(f.mul(u, 0.8f), 0.f, 1.f);
  std::array<float, 3> ncol{depth, f.sub(1.f, depth), f.mul(depth, 0.5f)};
  float ba = f.use(r[P0]), show = f.use(r[P1]), fmin = f.use(r[P2]), fmax = f.use(r[P3]), foff = f.use(r[P4]);
  if (f.valid && show > 0.5f) {
    float w1 = f.smoothstep_f32(f.sub(fmin, foff), fmin, depth);
    float w2 = f.smoothstep_f32(f.add(fmax, foff), fmax, depth);
    float wa = f.mul(w1, w2);
    for (int k = 0; k < 3; ++k) ncol[k] = f.mix_f32(ncol[k], 1.f, wa);
  }
  Out o;
  for (int k = 0; k < 3; ++k) o.rgba[k] = f.mix_f32(rgba[k], ncol[k], ba);
  o.rgba[3] = rgba[3];
  o.exact = {false, false, false, true};
  o.valid = f.valid;
  return o;
}

static Out oracle_max_radius(const Row &r, int sr) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]), iw = 16.f, ih = 16.f;
  auto rad_samp = [&](float x, float y) -> std::array<float, 4> {
    return {0.f, f.add(f.mul(x, 0.5f), f.mul(y, 0.25f)), 0.f, f.clampf(f.mul(f.add(x, y), 2.f), 0.f, 4.f)};
  };
  float dp = rad_samp(u, v)[1];
  float max_r = 0.f, min_d = dp, max_d = dp;
  for (int ly_i = -sr; ly_i <= sr; ++ly_i) {
    for (int lx_i = -sr; lx_i <= sr; ++lx_i) {
      float lx = static_cast<float>(lx_i), ly = static_cast<float>(ly_i);
      float tx = f.add(u, f.div(lx, iw)), ty = f.add(v, f.div(ly, ih));
      auto q = rad_samp(f.use(tx), f.use(ty));
      float dis = f.sqrtf_pos(f.add(f.mul(lx, lx), f.mul(ly, ly)));
      if (dis <= q[3] && max_r < q[3]) max_r = q[3];
      if (dis <= q[3] && q[1] < min_d) min_d = q[1];
      if (dis <= q[3] && max_d < q[1]) max_d = q[1];
    }
  }
  Out o;
  o.rgba = {max_r, min_d, f.maxf(0.f, f.sub(max_d, min_d)), dp};
  o.exact = {false, false, false, true};
  o.valid = f.valid;
  return o;
}

static Out oracle_layer_sum(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]), radius = f.use(r[P5]);
  auto r1 = sample_tex(f, u, v);
  auto r2 = std::array<float, 4>{f.mul(u, 0.5f), f.mul(v, 0.5f), f.add(u, 0.1f), f.add(v, 0.2f)};
  Out o;
  float rfl = std::floor(radius);
  if (!f.valid || radius < 0.f || rfl > 4.f) { o.valid = false; return o; }
  int sr = static_cast<int>(rfl);
  float sum = 0.f;
  for (int ly = -4; ly <= 4; ++ly) {
    for (int lx = -4; lx <= 4; ++lx) {
      float tx = f.add(u, f.div(static_cast<float>(lx), 16.f));
      float ty = f.add(v, f.div(static_cast<float>(ly), 16.f));
      float m = sample_tex(f, f.use(tx), f.use(ty))[0];
      if (ly >= -sr && ly <= sr && lx >= -sr && lx <= sr) sum = f.add(sum, m);
    }
  }
  float lens = f.add(f.mul(static_cast<float>(sr), 2.f), 1.f);
  float alpha = f.minf(f.div(sum, f.mul(lens, lens)), 1.f);
  for (int k = 0; k < 4; ++k) o.rgba[k] = f.mix_f32(r2[k], r1[k], alpha);
  o.valid = f.valid;
  return o;
}

static std::array<float, 3> rgb_to_hsl_cd(F32 &f, const std::array<float, 3> &rgb) {
  constexpr float eps = 1e-7f;
  bool gb_lt = rgb[1] < rgb[2];
  float p0 = gb_lt ? rgb[2] : rgb[1], p1 = gb_lt ? rgb[1] : rgb[2];
  float p2 = gb_lt ? -1.f : 0.f, p3 = gb_lt ? (2.f / 3.f) : (-1.f / 3.f);
  bool r_lt = rgb[0] < p0;
  float q0 = r_lt ? p0 : rgb[0], q1 = p1;
  float q2 = r_lt ? p3 : p2, q3 = r_lt ? rgb[0] : p0;
  float c = f.sub(q0, f.minf(q3, q1));
  float h = f.absf(f.add(f.div(f.sub(q3, q1), f.add(f.mul(6.f, c), eps)), q2));
  float lum = f.sub(q0, f.mul(c, 0.5f));
  float sat = f.div(c, f.add(f.sub(1.f, f.absf(f.sub(f.mul(2.f, lum), 1.f))), eps));
  return {h, sat, lum};
}

static std::array<float, 3> hsl_to_rgb_cd(F32 &f, const std::array<float, 3> &hsl) {
  float x = f.mul(6.f, hsl[0]);
  float r0 = f.clampf(f.sub(f.absf(f.sub(x, 3.f)), 1.f), 0.f, 1.f);
  float g0 = f.clampf(f.sub(2.f, f.absf(f.sub(x, 2.f))), 0.f, 1.f);
  float b0 = f.clampf(f.sub(2.f, f.absf(f.sub(x, 4.f))), 0.f, 1.f);
  float c = f.mul(f.sub(1.f, f.absf(f.sub(f.mul(2.f, hsl[2]), 1.f))), hsl[1]);
  return {
    f.add(f.mul(f.sub(r0, 0.5f), c), hsl[2]),
    f.add(f.mul(f.sub(g0, 0.5f), c), hsl[2]),
    f.add(f.mul(f.sub(b0, 0.5f), c), hsl[2])
  };
}

static float blend_cd(F32 &f, float base, float blend) {
  return (blend == 1.f) ? blend : f.minf(f.div(base, f.sub(1.f, blend)), 1.f);
}
static float blend_cb(F32 &f, float base, float blend) {
  return (blend == 0.f) ? blend : f.maxf(f.sub(1.f, f.div(f.sub(1.f, base), blend)), 0.f);
}

static Out oracle_circle_dispersion(const Row &r, lnd::BlendMode mode) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]), csize = f.use(r[P0]);
  auto res = sample_tex(f, u, v);
  float nu = f.add(f.div(f.sub(u, 0.5f), csize), 0.5f);
  float nv = f.add(f.div(f.sub(v, 0.5f), csize), 0.5f);
  auto sucai = std::array<float, 4>{
    f.clampf(f.add(f.mul(nu, 0.8f), 0.1f), 0.f, 1.f),
    f.clampf(f.add(f.mul(nv, 0.7f), 0.15f), 0.f, 1.f),
    f.clampf(f.mul(f.add(nu, nv), 0.3f), 0.f, 1.f),
    f.use(r[P1])
  };
  std::array<float, 3> ref{};
  if (mode == lnd::BlendMode::Hue) {
    auto bh = rgb_to_hsl_cd(f, {res[0], res[1], res[2]}), sh = rgb_to_hsl_cd(f, {sucai[0], sucai[1], sucai[2]});
    ref = hsl_to_rgb_cd(f, {sh[0], bh[1], bh[2]});
  } else if (mode == lnd::BlendMode::Color) {
    auto sh = rgb_to_hsl_cd(f, {sucai[0], sucai[1], sucai[2]}), bh = rgb_to_hsl_cd(f, {res[0], res[1], res[2]});
    ref = hsl_to_rgb_cd(f, {sh[0], sh[1], bh[2]});
  } else {
    for (int k = 0; k < 3; ++k) {
      float b = res[k], bl = sucai[k];
      if (mode == lnd::BlendMode::SoftLight) {
        if (bl < 0.5f) ref[k] = f.add(f.mul(f.mul(2.f, b), bl), f.mul(f.mul(b, b), f.sub(1.f, f.mul(2.f, bl))));
        else ref[k] = f.add(f.mul(f.sqrtf_pos(b), f.sub(f.mul(2.f, bl), 1.f)), f.mul(f.mul(2.f, b), f.sub(1.f, bl)));
      } else if (mode == lnd::BlendMode::ColorDodge) ref[k] = blend_cd(f, b, bl);
      else if (mode == lnd::BlendMode::ColorBurn) ref[k] = blend_cb(f, b, bl);
      else if (mode == lnd::BlendMode::VividLight) ref[k] = (bl < 0.5f) ? blend_cb(f, b, f.mul(2.f, bl)) : blend_cd(f, b, f.mul(2.f, f.sub(bl, 0.5f)));
      else if (mode == lnd::BlendMode::HardMix) {
        float vl = (bl < 0.5f) ? blend_cb(f, b, f.mul(2.f, bl)) : blend_cd(f, b, f.mul(2.f, f.sub(bl, 0.5f)));
        ref[k] = (vl < 0.5f) ? 0.f : 1.f;
      } else if (mode == lnd::BlendMode::HardReflect) ref[k] = (bl == 1.f) ? bl : f.minf(f.div(f.mul(b, b), f.sub(1.f, bl)), 1.f);
      else if (mode == lnd::BlendMode::HardGlow) ref[k] = (b == 1.f) ? b : f.minf(f.div(f.mul(bl, bl), f.sub(1.f, b)), 1.f);
      else if (mode == lnd::BlendMode::Overlay) ref[k] = (b < 0.5f) ? f.mul(f.mul(2.f, b), bl) : f.sub(1.f, f.mul(f.mul(2.f, f.sub(1.f, b)), f.sub(1.f, bl)));
      else ref[k] = bl;
    }
  }
  Out o;
  for (int k = 0; k < 3; ++k) o.rgba[k] = f.mix_f32(res[k], ref[k], sucai[3]);
  o.rgba[3] = res[3];
  o.exact = {false, false, false, true};
  o.valid = f.valid;
  return o;
}

static std::vector<Row> rows() {
  std::mt19937 g(13202);
  std::uniform_real_distribution<float> uv(0.05f, 0.95f), rad(0.f, 4.f);
  std::vector<Row> a(N);
  for (int n = 0; n < N; ++n) {
    Row &r = a[n];
    if (n >= B) {
      r[U] = uv(g); r[V] = uv(g);
      r[P0] = 0.7f; r[P1] = 0.f; r[P2] = 0.25f; r[P3] = 0.75f; r[P4] = -0.1f;
      r[P5] = (n % 4 == 0) ? 2.f : rad(g);
    } else {
      r = {0.3f, 0.6f, 0.7f, 0.f, 0.25f, 0.75f, -0.1f, 2.f};
      switch (n) {
        case 0: r = {0.f, 0.f, 1.f, 0.f, 0.2f, 0.8f, 0.1f, 0.f}; break;       // zero uv + radius=0
        case 1: r = {0.5f, 0.5f, 0.8f, 1.f, 0.2f, 0.8f, 0.1f, 4.f}; break;     // show_in_focus=1 with reversed smoothstep -> invalid
        case 2: r = {0.5f, 0.5f, 0.8f, 1.f, 0.2f, 0.8f, -0.1f, 4.f}; break;    // reversed focal_min smoothstep -> invalid
        case 3: r = {0.5f, 0.5f, 0.f, 0.f, 0.2f, 0.8f, 0.1f, 2.f}; break;      // circleSize=0 -> invalid
        case 4: r = {0.5f, 0.5f, 0.7f, 0.f, 0.2f, 0.8f, 0.1f, -0.5f}; break;   // negative layer_sum radius -> invalid
        case 5: r = {0.5f, 0.5f, 0.7f, 0.f, 0.2f, 0.8f, 0.1f, 5.f}; break;     // > max_radius -> invalid
        case 6: r = {std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.7f, 0.f, 0.2f, 0.8f, 0.1f, 2.f}; break;
        case 7: r = {0.5f, std::numeric_limits<float>::infinity(), 0.7f, 0.f, 0.2f, 0.8f, 0.1f, 2.f}; break;
        case 8: r = {3.0e38f, 0.5f, 0.7f, 0.f, 0.2f, 0.8f, 0.1f, 2.f}; break;  // clean overflow
        default:
          r[U] = std::nextafter(0.5f, 1.f); r[V] = std::nextafter(0.5f, 0.f);
          r[P0] = 0.85f; r[P1] = 0.f; r[P5] = float(n % 5);
          break;
      }
    }
  }
  return a;
}

static void check_api_rejections() {
  bool threw = false;
  try { lnd::check_valid(false); } catch (const std::domain_error &) { threw = true; }
  need(threw, "check_valid(false) must throw");
  lnd::check_valid(true);
  auto dummy = [](Expr u, Expr v) -> lnd::RGBA { return {u, v, u, v}; };
  lnd::UVExpr z2{Expr(0.f), Expr(0.f)};
  lnd::RGBA z4{Expr(0.f), Expr(0.f), Expr(0.f), Expr(0.f)};
  threw = false;
  try { lnd::lb_lf_noise(dummy, lnd::Sampler{}, dummy, z2, z2, Expr(0.5f), z4); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "lb_lf_noise missing s_depth_tex must throw");
  threw = false;
  try { lnd::lb_max_radius(dummy, z2, z4, -1); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "search_radius=-1 must throw");
  threw = false;
  try { lnd::lb_max_radius(dummy, z2, z4, 9); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "search_radius=9 must throw");
  threw = false;
  try { lnd::lb_layer_sum(dummy, dummy, dummy, lnd::Sampler{}, z2, z2, z2, 4); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "lb_layer_sum missing s_radius_tex must throw");
  threw = false;
  try { lnd::lb_layer_sum(dummy, dummy, dummy, dummy, z2, z2, z2, 9); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "lb_layer_sum max_radius=9 must throw");
  threw = false;
  try { lnd::circle_dispersion(dummy, lnd::Sampler{}, z2, z2, Expr(1.f), lnd::BlendMode::Normal); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "circle_dispersion missing sucaiTexture must throw");
  threw = false;
  try { lnd::circle_dispersion(dummy, dummy, z2, z2, Expr(1.f), static_cast<lnd::BlendMode>(999)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "invalid BlendMode must throw");
  threw = false;
  try {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    lnd::circle_dispersion(dummy, dummy, {vec, Expr(0.f)}, z2, Expr(1.f), lnd::BlendMode::Normal);
  } catch (const std::invalid_argument &) { threw = true; }
  need(threw, "vector Expr must throw");
  // Instantiate all 30 BlendModes cleanly
  for (int m = 0; m <= static_cast<int>(lnd::BlendMode::Default); ++m)
    (void)lnd::circle_dispersion(dummy, dummy, z2, z2, Expr(1.f), static_cast<lnd::BlendMode>(m));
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
  auto r_sub = [](Expr a, Expr b) { return urnd::f32(urnd::wide(a) - urnd::wide(b)); };
  auto r_mul = [](Expr a, Expr b) { return urnd::f32(urnd::wide(a) * urnd::wide(b)); };
  Expr poison_nan = std::numeric_limits<float>::quiet_NaN();

  auto tex_full = [&](Expr u, Expr v) -> lnd::RGBA {
    return {
      clamp(r_add(r_mul(u, 0.7f), 0.15f), 0.f, 1.f),
      clamp(r_add(r_mul(v, 0.6f), 0.2f), 0.f, 1.f),
      clamp(r_mul(r_add(u, v), 0.4f), 0.f, 1.f),
      clamp(r_add(r_mul(u, 0.25f), 0.5f), 0.f, 1.f)
    };
  };
  auto tex_depth = [&](Expr u, Expr /*v*/) -> lnd::RGBA {
    return {clamp(r_mul(u, 0.8f), 0.f, 1.f), poison_nan, poison_nan, poison_nan};
  };
  auto tex_col = [&](Expr d, Expr /*v*/) -> lnd::RGBA {
    return {d, r_sub(1.f, d), r_mul(d, 0.5f), poison_nan};
  };
  auto tex_rad_img = [&](Expr u, Expr v) -> lnd::RGBA {
    Expr s4 = r_mul(r_add(u, v), 2.f);
    Expr safe_r = select(!is_nan(s4) && !is_inf(s4), clamp(s4, 0.f, 4.f), s4);
    return {poison_nan, r_add(r_mul(u, 0.5f), r_mul(v, 0.25f)), poison_nan, safe_r};
  };
  auto tex_new = [&](Expr u, Expr v) -> lnd::RGBA {
    return {r_mul(u, 0.5f), r_mul(v, 0.5f), r_add(u, 0.1f), r_add(v, 0.2f)};
  };
  auto tex_rad_b = [&](Expr /*u*/, Expr /*v*/) -> lnd::RGBA {
    return {poison_nan, poison_nan, rd(P5), poison_nan};
  };
  auto tex_sucai = [&](Expr u, Expr v) -> lnd::RGBA {
    return {
      clamp(r_add(r_mul(u, 0.8f), 0.1f), 0.f, 1.f),
      clamp(r_add(r_mul(v, 0.7f), 0.15f), 0.f, 1.f),
      clamp(r_mul(r_add(u, v), 0.3f), 0.f, 1.f),
      rd(P1)
    };
  };

  static const lnd::BlendMode cd_modes[6] = {
    lnd::BlendMode::SoftLight, lnd::BlendMode::ColorDodge, lnd::BlendMode::ColorBurn,
    lnd::BlendMode::VividLight, lnd::BlendMode::Hue, lnd::BlendMode::HardReflect
  };

  lnd::Result res;
  if (which == 0) res = lnd::lb_lf_noise(tex_full, tex_depth, tex_col, {rd(U), rd(V)}, {rd(U), rd(V)}, rd(P0), {rd(P1), rd(P2), rd(P3), rd(P4)});
  else if (which == 1) res = lnd::lb_max_radius(tex_rad_img, {rd(U), rd(V)}, {Expr(16.f), Expr(16.f), Expr(1.f), Expr(1.f)}, 0);
  else if (which == 2) res = lnd::lb_max_radius(tex_rad_img, {rd(U), rd(V)}, {Expr(16.f), Expr(16.f), Expr(1.f), Expr(1.f)}, 3);
  else if (which == 3) res = lnd::lb_layer_sum(tex_full, tex_new, tex_full, tex_rad_b, {rd(U), rd(V)}, {rd(U), rd(V)}, {Expr(16.f), Expr(16.f)}, 4);
  else res = lnd::circle_dispersion(tex_full, tex_sucai, {rd(U), rd(V)}, {rd(U), rd(V)}, rd(P0), cd_modes[which - 4]);

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  Func out("lensblur_noise_dispersion_runtime");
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

  static const char *names[10] = {
    "lb_lf_noise", "lb_max_radius_0", "lb_max_radius_3", "lb_layer_sum",
    "cd_softlight", "cd_colordodge", "cd_colorburn", "cd_vividlight", "cd_hue", "cd_hardreflect"
  };
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = (which == 0) ? oracle_lf_noise(input[n])
          : (which == 1) ? oracle_max_radius(input[n], 0)
          : (which == 2) ? oracle_max_radius(input[n], 3)
          : (which == 3) ? oracle_layer_sum(input[n])
                         : oracle_circle_dispersion(input[n], cd_modes[which - 4]);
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
    for (int w = 0; w < 10; ++w) run(w, t, bk, dir);
  } catch (const Halide::Error &e) {
    std::cerr << "Halide " << e.what() << "\n";
    return 1;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  return 0;
}
