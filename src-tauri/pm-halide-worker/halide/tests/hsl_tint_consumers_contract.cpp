#include "../generator/graph/hsl_tint_consumers.h"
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
namespace ht = pixelmaster::graph::hsl_tint_consumers;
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
  float clampf(float x, float lo, float hi) { float ux = use(x); return ux < lo ? lo : (ux > hi ? hi : ux); }
  float floorf_f32(float x) { float ux = use(x); volatile float r = std::floor(ux); return use(r); }
  float mix_f32(float a, float b, float t) { return add(mul(a, sub(1.f, t)), mul(b, t)); }
};

enum : int { U = 0, V = 1, P0 = 2, P1 = 3, P2 = 4, P3 = 5, P4 = 6, P5 = 7, W = 8 };
using Row = std::array<float, W>;
struct Out { std::array<float, 4> rgba{}; bool valid = true; std::array<bool, 4> exact{}; };

static std::array<float, 4> sample_org(F32 &f, float u, float v) {
  return {
    f.clampf(f.add(f.mul(u, 0.7f), 0.15f), 0.f, 1.f),
    f.clampf(f.add(f.mul(v, 0.6f), 0.2f), 0.f, 1.f),
    f.clampf(f.mul(f.add(u, v), 0.4f), 0.f, 1.f),
    f.clampf(f.add(f.mul(u, 0.25f), 0.5f), 0.f, 1.f)
  };
}

static float sample_gamma_lut(F32 &f, float x) {
  return f.add(f.mul(f.clampf(x, 0.f, 1.f), 0.8f), 0.1f);
}

static float sample_lut256_f32(F32 &f, float val, float bias) {
  float cur = f.mul(val, 65535.f);
  float y = f.div(f.maxf(f.minf(256.f, f.floorf_f32(f.div(f.floorf_f32(cur), 256.f))), 0.f), 256.f);
  float x = f.div(f.maxf(f.minf(256.f, f.sub(f.floorf_f32(cur), f.mul(y, 256.f))), 0.f), 256.f);
  return f.add(f.mul(x, 0.4f), f.add(f.mul(y, 0.5f), bias));
}

static float cal_mid_f32(F32 &f, float maxv, float midv, float minv, float mmax, float mmin) {
  float diff = f.sub(maxv, minv);
  if (mmax > mmin) return f.add(mmin, f.div(f.mul(f.sub(midv, minv), f.sub(mmax, mmin)), diff));
  return f.add(mmax, f.div(f.mul(f.sub(midv, maxv), f.sub(mmin, mmax)), diff));
}

static std::array<float, 3> tone_map_f32(F32 &f, const std::array<float, 3> &in, float bias) {
  float r = in[0], g = in[1], b = in[2];
  float mx = f.maxf(r, f.maxf(g, b)), mn = f.minf(r, f.minf(g, b));
  if (mx == mn) {
    float v = sample_lut256_f32(f, mn, bias);
    return {v, v, v};
  }
  float mxm = sample_lut256_f32(f, mx, bias), mnm = sample_lut256_f32(f, mn, bias);
  std::array<float, 3> out{};
  if (mx == r) {
    out[0] = mxm;
    if (mn == g) { out[2] = cal_mid_f32(f, mx, b, mn, mxm, mnm); out[1] = mnm; }
    else { out[1] = cal_mid_f32(f, mx, g, mn, mxm, mnm); out[2] = mnm; }
  } else if (mx == g) {
    out[1] = mxm;
    if (mn == r) { out[2] = cal_mid_f32(f, mx, b, mn, mxm, mnm); out[0] = mnm; }
    else { out[0] = cal_mid_f32(f, mx, r, mn, mxm, mnm); out[2] = mnm; }
  } else {
    out[2] = mxm;
    if (mn == g) { out[0] = cal_mid_f32(f, mx, r, mn, mxm, mnm); out[1] = mnm; }
    else { out[1] = cal_mid_f32(f, mx, g, mn, mxm, mnm); out[0] = mnm; }
  }
  return out;
}

static std::array<float, 3> forward_tone_f32(F32 &f, const std::array<float, 3> &org) {
  float gr = sample_gamma_lut(f, org[0]), gg = sample_gamma_lut(f, org[1]), gb = sample_gamma_lut(f, org[2]);
  float rr = f.add(f.add(f.mul(gr, 0.529258310f), f.mul(gg, 0.33015621f)), f.mul(gb, 0.140585480f));
  float rg = f.add(f.add(f.mul(gr, 0.098386407f), f.mul(gg, 0.87345207f)), f.mul(gb, 0.028161526f));
  float rb = f.add(f.add(f.mul(gr, 0.016864598f), f.mul(gg, 0.11764175f)), f.mul(gb, 0.865493660f));
  return tone_map_f32(f, {rr, rg, rb}, 0.05f);
}

static std::array<float, 3> inverse_tone_f32(F32 &f, const std::array<float, 3> &in) {
  auto c = tone_map_f32(f, in, 0.08f);
  float ir = f.add(f.add(f.mul(c[0], 2.03448720f), f.mul(c[1], -0.72769541f)), f.mul(c[2], -0.30679179f));
  float ig = f.add(f.add(f.mul(c[0], -0.22889137f), f.mul(c[1], 1.23179183f)), f.mul(c[2], -0.00290047f));
  float ib = f.add(f.add(f.mul(c[0], -0.00853112f), f.mul(c[1], -0.15325110f)), f.mul(c[2], 1.16178221f));
  return {sample_lut256_f32(f, ir, 0.02f), sample_lut256_f32(f, ig, 0.02f), sample_lut256_f32(f, ib, 0.02f)};
}

static Out oracle_hsl_tuner(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float smap = f.use(r[P0]), lmap_in = f.use(r[P1]);
  auto org = sample_org(f, u, v);
  auto rc = forward_tone_f32(f, {org[0], org[1], org[2]});
  // rgb2hsl_tuner
  float fmin = rc[0], fmid = rc[1], fmax = rc[2];
  bool g1 = (fmax > fmid); if (!g1) { fmax = rc[1]; fmid = rc[2]; }
  bool g2 = (fmid > fmin); if (!g2) { float tmp = fmid; fmid = fmin; fmin = tmp; }
  bool g3 = (fmax > fmid); if (!g3) { float tmp = fmax; fmax = fmid; fmid = tmp; }
  float hue = (fmax == fmin) ? 0.f : f.div(f.sub(fmid, fmin), f.sub(fmax, fmin));
  if (g3) hue = f.sub(2.f, hue);
  if (g2) hue = f.sub(4.f, hue);
  if (g1) hue = f.sub(6.f, hue);
  float minv = fmin, maxv = fmax, diffv = f.sub(maxv, minv);
  if (f.valid && diffv != 0.f) {
    float cx = f.div(f.mul(hue, 12.f), 73.f);
    float hm = f.add(f.mul(cx, 5.f), 0.2f);
    if (lmap_in != 0.f) {
      float inner = f.mul(f.sub(2.f, diffv), diffv);
      float bq = f.mul(inner, f.sub(2.f, inner));
      float lm = f.mul(lmap_in, f.mul(bq, f.sub(2.f, bq)));
      float fmn = f.mul(minv, f.add(f.mul(f.sub(1.f, minv), lm), 1.f));
      float fmx = f.mul(maxv, f.add(f.mul(f.sub(1.f, maxv), lm), 1.f));
      minv = f.mul(fmn, f.add(f.mul(lm, f.sub(1.f, fmn)), 1.f));
      maxv = f.mul(fmx, f.add(f.mul(lm, f.sub(1.f, fmx)), 1.f));
    }
    if (smap > 0.f) {
      float sv = f.div(f.sub(maxv, minv), maxv);
      float mm = f.minf(f.mul(maxv, 16.f), 1.f);
      float mt = f.mul(f.sub(2.f, mm), mm);
      float st = f.mul(f.mul(f.mul(f.sub(1.f, minv), f.mul(smap, 0.83333331f)), mt), f.sub(1.f, sv));
      minv = f.sub(maxv, f.mul(f.div(sv, f.sub(1.f, st)), maxv));
    } else if (smap < 0.f) {
      float av = f.mul(f.add(minv, maxv), 0.5f);
      minv = f.add(minv, f.mul(f.sub(minv, av), smap));
      maxv = f.add(maxv, f.mul(f.sub(maxv, av), smap));
    }
    hue = hm;
  }
  // hsl2rgb_tuner
  if (hue > 6.f) { hue = f.sub(hue, 6.f); if (hue > 6.f) hue = f.sub(hue, 6.f); }
  bool hg1 = (hue > 3.f); if (hg1) hue = f.sub(6.f, hue);
  bool hg2 = (hue > 2.f); if (hg2) hue = f.sub(4.f, hue);
  bool hg3 = (hue > 1.f); if (hg3) hue = f.sub(2.f, hue);
  float rmid = f.add(f.mul(hue, f.sub(maxv, minv)), minv), rmax = maxv, rmin = minv;
  if (hg3) std::swap(rmid, rmax);
  if (hg2) std::swap(rmin, rmax);
  if (hg1) std::swap(rmid, rmin);
  auto fin = inverse_tone_f32(f, {rmax, rmid, rmin});
  Out o;
  o.rgba = {fin[0], fin[1], fin[2], org[3]};
  o.exact = {false, false, false, true};
  o.valid = f.valid;
  return o;
}

static Out oracle_temp_tint(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float utemp = f.use(r[P0]), utint = f.use(r[P1]);
  auto org = sample_org(f, u, v);
  auto rc = forward_tone_f32(f, {org[0], org[1], org[2]});
  constexpr std::array<float, 9> cm{0.9f, 0.05f, 0.05f, 0.02f, 0.95f, 0.03f, 0.04f, 0.06f, 0.9f};
  auto apply = [&](float gr, float gg, float gb) {
    float s0 = f.mul(rc[0], gr), s1 = f.mul(rc[1], gg), s2 = f.mul(rc[2], gb);
    return std::array<float, 3>{
      f.add(f.add(f.mul(cm[0], s0), f.mul(cm[1], s1)), f.mul(cm[2], s2)),
      f.add(f.add(f.mul(cm[3], s0), f.mul(cm[4], s1)), f.mul(cm[5], s2)),
      f.add(f.add(f.mul(cm[6], s0), f.mul(cm[7], s1)), f.mul(cm[8], s2))
    };
  };
  auto d1 = apply(1.0f, 1.0f, 1.0f), d2 = apply(0.95f, 1.05f, 1.0f);
  auto d3 = apply(1.1f, 1.0f, 0.9f), d4 = apply(1.05f, 1.02f, 0.95f);
  float w1 = f.mul(f.sub(1.f, utemp), f.sub(1.f, utint));
  float w2 = f.mul(f.sub(1.f, utemp), utint);
  float w3 = f.mul(utemp, f.sub(1.f, utint));
  float w4 = f.mul(utemp, utint);
  std::array<float, 3> bl{};
  for (int k = 0; k < 3; ++k)
    bl[k] = f.add(f.add(f.add(f.mul(w1, d1[k]), f.mul(w2, d2[k])), f.mul(w3, d3[k])), f.mul(w4, d4[k]));
  auto fin = inverse_tone_f32(f, bl);
  Out o;
  o.rgba = {fin[0], fin[1], fin[2], org[3]};
  o.exact = {false, false, false, true};
  o.valid = f.valid;
  return o;
}

static Out oracle_glow_fuse(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float inten = f.use(r[P0]), br = f.use(r[P1]), dr = f.use(r[P2]);
  auto core = sample_org(f, u, v);
  std::array<float, 3> blur{f.mul(u, 0.5f), f.mul(v, 0.5f), f.add(f.mul(u, 0.25f), 0.1f)};
  std::array<float, 3> cg{f.minf(f.mul(core[0], br), 1.f), f.minf(f.mul(core[1], br), 1.f), f.minf(f.mul(core[2], br), 1.f)};
  float g = f.clampf(f.add(f.add(f.mul(cg[0], 0.298912f), f.mul(cg[1], 0.586611f)), f.mul(cg[2], 0.114478f)), 0.f, 1.f);
  if (f.valid && br > 1.f) g = f.minf(f.mul(g, br), 1.f);
  Out o;
  for (int k = 0; k < 3; ++k) {
    float ck = f.mul(g, inten);
    float d = (ck == 1.f) ? ck : f.minf(f.div(blur[k], f.sub(1.f, ck)), 1.f);
    o.rgba[k] = f.mix_f32(blur[k], d, dr);
  }
  o.rgba[3] = 1.f;
  o.exact = {false, false, false, true};
  o.valid = f.valid;
  return o;
}

static Out oracle_bg_reflection_mix(const Row &r, int is_trans, int is_mono) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  auto eff = sample_org(f, u, v);
  float pmask = f.use(r[P3]);
  float rmask = f.use(r[P4]);
  std::array<float, 3> refl{f.clampf(f.add(u, 0.1f), 0.f, 1.f), f.clampf(f.add(v, 0.2f), 0.f, 1.f), f.clampf(f.mul(u, 0.5f), 0.f, 1.f)};
  if (is_mono == 1) {
    float gr = f.add(f.add(f.mul(refl[0], 0.299f), f.mul(refl[1], 0.587f)), f.mul(refl[2], 0.114f));
    refl = {gr, gr, gr};
  }
  std::array<float, 4> orig{f.mul(u, 0.4f), f.mul(v, 0.4f), 0.5f, 1.f};
  Out o;
  if (is_trans == 1) {
    float omf = f.sub(1.f, pmask), omr = f.sub(1.f, rmask);
    float sec = f.sub(1.f, f.mul(omf, omr));
    float den = f.maxf(sec, 1e-5f);
    for (int k = 0; k < 3; ++k) {
      float fst = f.add(f.mul(pmask, eff[k]), f.mul(f.mul(rmask, refl[k]), omf));
      o.rgba[k] = f.div(fst, den);
    }
    o.rgba[3] = sec;
  } else if (f.mul(rmask, f.sub(1.f, pmask)) > 0.f) {
    std::array<float, 4> bg{};
    for (int k = 0; k < 3; ++k) bg[k] = f.mix_f32(f.mul(eff[k], eff[3]), refl[k], rmask);
    bg[3] = f.mix_f32(f.mul(eff[3], eff[3]), 1.f, rmask);
    if (rmask > 0.003922f) for (int k = 0; k < 3; ++k) bg[k] = f.clampf(bg[k], 0.f, 1.f);
    for (int k = 0; k < 4; ++k) o.rgba[k] = f.mix_f32(bg[k], orig[k], pmask);
  } else {
    o.rgba = eff;
    o.exact = {true, true, true, true};
  }
  o.valid = f.valid;
  return o;
}

static std::vector<Row> rows() {
  std::mt19937 g(13401);
  std::uniform_real_distribution<float> uv(0.05f, 0.95f), sg(-0.8f, 0.8f), dr(0.f, 1.f);
  std::vector<Row> a(N);
  for (int n = 0; n < N; ++n) {
    Row &r = a[n];
    if (n >= B) {
      r[U] = uv(g); r[V] = uv(g);
      r[P0] = (n % 3 == 0) ? 0.f : sg(g);
      r[P1] = (n % 2 == 0) ? 0.f : sg(g);
      r[P2] = dr(g);
      r[P3] = (n % 5 == 0) ? 1.f : dr(g);
      r[P4] = (n % 4 == 0) ? 0.f : dr(g);
      r[P5] = 0.5f;
    } else {
      r = {0.3f, 0.6f, 0.3f, 0.2f, 0.5f, 0.4f, 0.6f, 0.5f};
      switch (n) {
        case 0: r = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}; break;
        case 1: r = {0.5f, 0.5f, 0.5f, 0.5f, 1.f, 1.f, 1.f, 0.f}; break;
        case 2: r = {0.2f, 0.8f, 1.f, 1.f, 1.f, 0.5f, 0.002f, 0.f}; break; // rmask <= 0.003922, inten=1
        case 3: r = {std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.2f, 0.2f, 0.5f, 0.5f, 0.5f, 0.f}; break;
        case 4: r = {0.5f, std::numeric_limits<float>::infinity(), 0.2f, 0.2f, 0.5f, 0.5f, 0.5f, 0.f}; break;
        case 5: r = {3.0e38f, 0.5f, 0.2f, 0.2f, 0.5f, 0.5f, 0.5f, 0.f}; break;
        default:
          r[U] = std::nextafter(0.5f, 1.f); r[V] = std::nextafter(0.5f, 0.f);
          r[P0] = (n % 2 == 0) ? 0.4f : -0.4f;
          r[P1] = (n % 3 == 0) ? 0.f : 1.4f;
          r[P4] = (n % 2 == 0) ? 0.f : 0.7f;
          break;
      }
    }
  }
  return a;
}

static void check_api_rejections() {
  bool threw = false;
  try { ht::check_valid(false); } catch (const std::domain_error &) { threw = true; }
  need(threw, "check_valid(false) must throw");
  ht::check_valid(true);
  auto dummy = [](Expr u, Expr v) -> ht::RGBA { return {u, v, u, v}; };
  ht::UVExpr z2{Expr(0.f), Expr(0.f)};
  std::array<Expr, 3> g3{Expr(1.f), Expr(1.f), Expr(1.f)};
  std::array<Expr, 9> cm{Expr(1.f), Expr(0.f), Expr(0.f), Expr(0.f), Expr(1.f), Expr(0.f), Expr(0.f), Expr(0.f), Expr(1.f)};
  threw = false;
  try { ht::hsl_tuner(dummy, ht::Sampler{}, dummy, dummy, dummy, dummy, dummy, dummy, z2); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "hsl_tuner missing LUT must throw");
  threw = false;
  try { ht::temp_tint(dummy, dummy, dummy, ht::Sampler{}, dummy, z2, g3, g3, g3, g3, Expr(0.f), Expr(0.f), cm); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "temp_tint missing LUT must throw");
  threw = false;
  try { ht::glow_fuse(dummy, ht::Sampler{}, z2, Expr(1.f), Expr(1.f), {Expr(0.f), Expr(1.f), Expr(1.f), Expr(0.5f)}, Expr(0.f), Expr(0.5f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "glow_fuse missing blur_img must throw");
  threw = false;
  try { ht::bg_reflection_mix(dummy, dummy, dummy, ht::Sampler{}, z2, Expr(0), Expr(0)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "bg_reflection_mix missing originTexture must throw");
  threw = false;
  try { ht::bg_reflection_mix(dummy, dummy, dummy, dummy, z2, Expr(0.f), Expr(0)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "bg_reflection_mix non-int32 IsTransparent must throw");
  threw = false;
  try {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    ht::hsl_tuner(dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, {vec, Expr(0.f)});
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
  Expr poison_nan = std::numeric_limits<float>::quiet_NaN();

  auto tex_org = [&](Expr u, Expr v) -> ht::RGBA {
    return {
      clamp(r_add(r_mul(u, 0.7f), 0.15f), 0.f, 1.f),
      clamp(r_add(r_mul(v, 0.6f), 0.2f), 0.f, 1.f),
      clamp(r_mul(r_add(u, v), 0.4f), 0.f, 1.f),
      clamp(r_add(r_mul(u, 0.25f), 0.5f), 0.f, 1.f)
    };
  };
  auto tex_gamma = [&](Expr u, Expr /*v*/) -> ht::RGBA {
    return {clamp(u, 0.f, 1.f) * 0.8f + 0.1f, poison_nan, poison_nan, poison_nan};
  };
  auto make_lut256 = [&](float bias) {
    return [&, bias](Expr u, Expr v) -> ht::RGBA {
      return {u * 0.4f + (v * 0.5f + bias), poison_nan, poison_nan, poison_nan};
    };
  };
  auto tex_hlut = [&](Expr u, Expr /*v*/) -> ht::RGBA { return {u * 5.f + 0.2f, poison_nan, poison_nan, poison_nan}; };
  auto tex_slut = [&](Expr /*u*/, Expr /*v*/) -> ht::RGBA { return {rd(P0), poison_nan, poison_nan, poison_nan}; };
  auto tex_llut = [&](Expr /*u*/, Expr /*v*/) -> ht::RGBA { return {rd(P1), poison_nan, poison_nan, poison_nan}; };
  auto tex_blur = [&](Expr u, Expr v) -> ht::RGBA { return {u * 0.5f, v * 0.5f, u * 0.25f + 0.1f, poison_nan}; };
  auto tex_pm = [&](Expr /*u*/, Expr /*v*/) -> ht::RGBA { return {rd(P3), poison_nan, poison_nan, poison_nan}; };
  auto tex_refl = [&](Expr u, Expr v) -> ht::RGBA {
    return {clamp(u + 0.1f, 0.f, 1.f), clamp(v + 0.2f, 0.f, 1.f), clamp(u * 0.5f, 0.f, 1.f), rd(P4)};
  };
  auto tex_orig = [&](Expr u, Expr v) -> ht::RGBA { return {u * 0.4f, v * 0.4f, 0.5f, 1.f}; };

  std::array<Expr, 9> cmat{0.9f, 0.05f, 0.05f, 0.02f, 0.95f, 0.03f, 0.04f, 0.06f, 0.9f};
  ht::Result res;
  if (which == 0) {
    res = ht::hsl_tuner(tex_org, tex_gamma, make_lut256(0.05f), tex_hlut, tex_slut, tex_llut,
                        make_lut256(0.08f), make_lut256(0.02f), {rd(U), rd(V)});
  } else if (which == 1) {
    res = ht::temp_tint(tex_org, tex_gamma, make_lut256(0.05f), make_lut256(0.08f), make_lut256(0.02f),
                        {rd(U), rd(V)}, {1.f, 1.f, 1.f}, {0.95f, 1.05f, 1.f},
                        {1.1f, 1.f, 0.9f}, {1.05f, 1.02f, 0.95f}, rd(P0), rd(P1), cmat);
  } else if (which == 2) {
    res = ht::glow_fuse(tex_org, tex_blur, {rd(U), rd(V)}, rd(P0), rd(P1),
                        {poison_nan, poison_nan, poison_nan, poison_nan}, poison_nan, rd(P2));
  } else if (which == 3) {
    res = ht::bg_reflection_mix(tex_org, tex_pm, tex_refl, tex_orig, {rd(U), rd(V)}, Expr(1), Expr(1));
  } else {
    res = ht::bg_reflection_mix(tex_org, tex_pm, tex_refl, tex_orig, {rd(U), rd(V)}, Expr(0), Expr(0));
  }

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  Func out("hsl_tint_runtime");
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
    "hsl_tuner", "temp_tint", "glow_fuse", "bg_reflection_mix_trans_mono", "bg_reflection_mix_opaque"
  };
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = (which == 0) ? oracle_hsl_tuner(input[n])
          : (which == 1) ? oracle_temp_tint(input[n])
          : (which == 2) ? oracle_glow_fuse(input[n])
          : (which == 3) ? oracle_bg_reflection_mix(input[n], 1, 1)
                         : oracle_bg_reflection_mix(input[n], 0, 0);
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
