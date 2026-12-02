#include "../generator/graph/kira_composite_consumers.h"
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
namespace kc = pixelmaster::graph::kira_composite_consumers;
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
  float absf(float a) { return std::fabs(use(a)); }
  float clampf(float x, float lo, float hi) {
    float ux = use(x);
    return ux < lo ? lo : (ux > hi ? hi : ux);
  }
  float cosf_v(float a) { volatile float r = std::cos(use(a)); return use(r); }
  float sinf_v(float a) { volatile float r = std::sin(use(a)); return use(r); }
  float sqrtf_pos(float x) {
    float ux = use(x);
    if (!valid || ux < 0.f) { valid = false; return 0.f; }
    volatile float r = std::sqrt(ux);
    return use(r);
  }
  float mix_f32(float a, float b, float t) { return add(mul(a, sub(1.f, t)), mul(b, t)); }
};

enum : int { U = 0, V = 1, P0 = 2, P1 = 3, P2 = 4, P3 = 5, P4 = 6, P5 = 7, P6 = 8, W = 9 };
using Row = std::array<float, W>;
struct Out { std::array<float, 4> rgba{}; bool valid = true; std::array<bool, 4> exact{}; };

static std::array<float, 4> sample_src_f(F32 &f, float u, float v) {
  return {
    f.clampf(f.add(f.mul(u, 0.7f), 0.15f), 0.f, 1.f),
    f.clampf(f.add(f.mul(v, 0.6f), 0.2f), 0.f, 1.f),
    f.clampf(f.mul(f.add(u, v), 0.4f), 0.f, 1.f),
    f.clampf(f.add(f.mul(u, 0.25f), 0.5f), 0.f, 1.f)
  };
}

static std::array<float, 4> sample_kira_f(F32 &f, float u, float v, float blend_a) {
  float r = f.clampf(f.add(f.mul(u, 0.8f), 0.1f), 0.f, 1.f);
  float g = f.clampf(f.add(f.mul(v, 0.7f), 0.15f), 0.f, 1.f);
  float b = f.clampf(f.mul(f.add(u, v), 0.35f), 0.f, 1.f);
  return {r, g, b, f.clampf(blend_a, 0.f, 1.f)};
}

static std::array<float, 4> sample_mask_f(F32 &f, float u, float v) {
  return {
    f.clampf(f.mul(u, 0.6f), 0.f, 1.f),
    f.clampf(f.mul(v, 0.5f), 0.f, 1.f),
    f.clampf(f.add(f.mul(u, 0.2f), 0.1f), 0.f, 1.f),
    f.clampf(f.add(f.mul(v, 0.3f), 0.2f), 0.f, 1.f)
  };
}

static float blend_cd(F32 &f, float base, float bl) {
  if (bl == 1.f) return bl;
  return f.minf(f.div(base, f.sub(1.f, bl)), 1.f);
}
static float blend_cb(F32 &f, float base, float bl) {
  if (bl == 0.f) return bl;
  return f.maxf(f.sub(1.f, f.div(f.sub(1.f, base), bl)), 0.f);
}
static float blend_vl(F32 &f, float base, float bl) {
  return (bl < 0.5f) ? blend_cb(f, base, f.mul(2.f, bl)) : blend_cd(f, base, f.mul(2.f, f.sub(bl, 0.5f)));
}
static float blend_rf(F32 &f, float base, float bl) {
  if (bl == 1.f) return bl;
  return f.minf(f.div(f.mul(base, base), f.sub(1.f, bl)), 1.f);
}

static float blend_ch(F32 &f, float b, float bl, kc::BlendMode m) {
  switch (m) {
    case kc::BlendMode::Normal: case kc::BlendMode::Default: return bl;
    case kc::BlendMode::Darken: return f.minf(bl, b);
    case kc::BlendMode::Multiply: return f.mul(b, bl);
    case kc::BlendMode::ColorBurn: return blend_cb(f, b, bl);
    case kc::BlendMode::LinearBurn: case kc::BlendMode::Subtract: return f.maxf(f.sub(f.add(b, bl), 1.f), 0.f);
    case kc::BlendMode::Lighten: return f.maxf(bl, b);
    case kc::BlendMode::Screen: return f.sub(1.f, f.mul(f.sub(1.f, b), f.sub(1.f, bl)));
    case kc::BlendMode::ColorDodge: return blend_cd(f, b, bl);
    case kc::BlendMode::LinearDodge: case kc::BlendMode::Add: return f.minf(f.add(b, bl), 1.f);
    case kc::BlendMode::Overlay:
      return (b < 0.5f) ? f.mul(f.mul(2.f, b), bl) : f.sub(1.f, f.mul(f.mul(2.f, f.sub(1.f, b)), f.sub(1.f, bl)));
    case kc::BlendMode::SoftLight:
      return (bl < 0.5f)
           ? f.add(f.mul(f.mul(2.f, b), bl), f.mul(f.mul(b, b), f.sub(1.f, f.mul(2.f, bl))))
           : f.add(f.mul(f.sqrtf_pos(b), f.sub(f.mul(2.f, bl), 1.f)), f.mul(f.mul(2.f, b), f.sub(1.f, bl)));
    case kc::BlendMode::HardLight:
      return (bl < 0.5f) ? f.mul(f.mul(2.f, bl), b) : f.sub(1.f, f.mul(f.mul(2.f, f.sub(1.f, bl)), f.sub(1.f, b)));
    case kc::BlendMode::VividLight: return blend_vl(f, b, bl);
    case kc::BlendMode::LinearLight:
      return (bl < 0.5f) ? f.maxf(f.sub(f.add(b, f.mul(2.f, bl)), 1.f), 0.f)
                         : f.minf(f.add(b, f.mul(2.f, f.sub(bl, 0.5f))), 1.f);
    case kc::BlendMode::PinLight:
      return (bl < 0.5f) ? f.minf(f.mul(2.f, bl), b) : f.maxf(f.mul(2.f, f.sub(bl, 0.5f)), b);
    case kc::BlendMode::HardMix: return (blend_vl(f, b, bl) < 0.5f) ? 0.f : 1.f;
    case kc::BlendMode::Difference: return f.absf(f.sub(b, bl));
    case kc::BlendMode::Exclusion: return f.sub(f.add(b, bl), f.mul(f.mul(2.f, b), bl));
    case kc::BlendMode::Average: return f.div(f.add(b, bl), 2.f);
    case kc::BlendMode::Negation: return f.sub(1.f, f.absf(f.sub(f.sub(1.f, b), bl)));
    case kc::BlendMode::HardReflect: return blend_rf(f, b, bl);
    case kc::BlendMode::HardGlow: return blend_rf(f, bl, b);
    case kc::BlendMode::HardPhoenix: return f.add(f.sub(f.minf(b, bl), f.maxf(b, bl)), 1.f);
  }
  return bl;
}

struct CaseSpec {
  bool texture_based;
  bool sticker_premult;
  bool with_mask;
  kc::MaskMode mask_mode;
  bool flip_mask;
  kc::AnchorMode anchor;
  kc::BlendMode blend;
  int max_stamps;
};

static const CaseSpec SPECS[8] = {
  {false, false, false, kc::MaskMode::Default, false, kc::AnchorMode::Center,      kc::BlendMode::Normal,     8},
  {false, false, false, kc::MaskMode::Default, false, kc::AnchorMode::LeftTop,     kc::BlendMode::SoftLight,  8},
  {false, false, true,  kc::MaskMode::RG,      false, kc::AnchorMode::RightBottom, kc::BlendMode::ColorDodge, 8},
  {false, false, true,  kc::MaskMode::RGBA,    true,  kc::AnchorMode::RightTop,    kc::BlendMode::ColorBurn,  8},
  {true,  false, false, kc::MaskMode::Default, false, kc::AnchorMode::LeftBottom,  kc::BlendMode::VividLight, 8},
  {true,  true,  false, kc::MaskMode::Default, false, kc::AnchorMode::Center,      kc::BlendMode::Overlay,    8},
  {true,  true,  true,  kc::MaskMode::RGB,     false, kc::AnchorMode::Default,     kc::BlendMode::HardReflect,8},
  {true,  false, true,  kc::MaskMode::A,       true,  kc::AnchorMode::Default,     kc::BlendMode::HardPhoenix,8},
};

static std::array<float, 4> stamp_data_f(F32 &f, int i, float cx0, float scale0) {
  if (i == 0) return {cx0, 0.5f, scale0, 0.25f};
  float fi = static_cast<float>(i);
  return {
    f.add(0.2f, f.mul(0.12f, fi)),
    f.add(0.25f, f.mul(0.1f, fi)),
    0.8f,
    f.mul(0.15f, fi)
  };
}

static Out oracle(const Row &r, const CaseSpec &sp) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float opa0 = f.use(r[P0]), scale0 = f.use(r[P1]), aspect = f.use(r[P2]);
  float dw = f.use(r[P3]), blend_a = f.use(r[P4]), cx0 = f.use(r[P5]);
  int sc_cnt = static_cast<int>(r[P6]);
  auto src = sample_src_f(f, u, v);
  if (sc_cnt > sp.max_stamps) f.valid = false;
  if (sp.texture_based) {
    (void)f.div(0.5f, dw);
  }
  float factor = f.clampf(opa0, 0.f, 1.f);
  if (sp.with_mask) {
    auto mc = sample_mask_f(f, u, v);
    float mw = mc[0];
    if (sp.mask_mode == kc::MaskMode::RG) mw = f.clampf(f.add(mc[0], mc[1]), 0.f, 1.f);
    else if (sp.mask_mode == kc::MaskMode::RGB) mw = f.clampf(f.add(f.add(mc[0], mc[1]), mc[2]), 0.f, 1.f);
    else if (sp.mask_mode == kc::MaskMode::RGBA) mw = f.clampf(f.add(f.add(f.add(mc[0], mc[1]), mc[2]), mc[3]), 0.f, 1.f);
    else if (sp.mask_mode == kc::MaskMode::A) mw = mc[3];
    if (!sp.flip_mask) mw = f.sub(1.f, mw);
    factor = f.mul(factor, mw);
  }

  std::array<float, 3> ref{src[0], src[1], src[2]};
  for (int i = 0; i < sp.max_stamps; ++i) {
    if (i >= sc_cnt) break;
    if (sp.texture_based) {
      (void)f.div(f.add(static_cast<float>(i), 0.5f), dw);
    }
    auto d = stamp_data_f(f, i, cx0, scale0);
    float lx = f.sub(u, d[0]), ly = f.sub(v, d[1]);
    float sc = d[2], rot = d[3];
    float nrot = -rot;
    float cs = f.cosf_v(nrot), sn = f.sinf_v(nrot);
    float lpx = f.mul(lx, aspect), lpy = ly;
    float rpx = f.add(f.mul(cs, lpx), f.mul(sn, lpy));
    float rpy = f.add(f.mul(-sn, lpx), f.mul(cs, lpy));
    float ruvx = f.div(rpx, aspect), ruvy = rpy;
    float rotx = f.div(ruvx, f.mul(0.6f, sc));
    float roty = f.div(ruvy, f.mul(0.6f, sc));
    float ox = 0.5f, oy = 0.5f;
    if (sp.anchor == kc::AnchorMode::LeftTop) { ox = 0.f; oy = 0.f; }
    else if (sp.anchor == kc::AnchorMode::RightTop) { ox = 1.f; oy = 0.f; }
    else if (sp.anchor == kc::AnchorMode::LeftBottom) { ox = 0.f; oy = 1.f; }
    else if (sp.anchor == kc::AnchorMode::RightBottom) { ox = 1.f; oy = 1.f; }
    float sux = (ox == 0.f) ? rotx : f.add(rotx, ox);
    float suy = (oy == 0.f) ? roty : f.add(roty, oy);
    if (sux >= 0.f && sux <= 1.f && suy >= 0.f && suy <= 1.f) {
      auto bc = sample_kira_f(f, sux, suy, blend_a);
      if (sp.sticker_premult) {
        float den = f.maxf(bc[3], 1e-4f);
        for (int c = 0; c < 3; ++c) bc[c] = f.clampf(f.div(bc[c], den), 0.f, 1.f);
      }
      float opa = f.clampf(bc[3], 0.f, 1.f);
      auto base = ref;
      for (int c = 0; c < 3; ++c) {
        float bl = blend_ch(f, base[c], bc[c], sp.blend);
        ref[c] = f.mix_f32(base[c], bl, opa);
      }
    }
  }
  Out o;
  for (int c = 0; c < 3; ++c) o.rgba[c] = f.mix_f32(src[c], ref[c], factor);
  o.rgba[3] = src[3];
  o.exact = {false, false, false, true};
  o.valid = f.valid;
  return o;
}

static std::vector<Row> rows() {
  std::mt19937 g(13601);
  std::uniform_real_distribution<float> uv(0.05f, 0.95f), sc(0.4f, 1.5f);
  std::vector<Row> a(N);
  for (int n = 0; n < N; ++n) {
    Row &r = a[n];
    if (n >= B) {
      r[U] = uv(g); r[V] = uv(g);
      r[P0] = 0.8f; r[P1] = sc(g); r[P2] = 1.25f;
      r[P3] = 8.f; r[P4] = 0.7f; r[P5] = 0.5f;
      r[P6] = static_cast<float>(n % 4);
    } else {
      r = {0.5f, 0.5f, 0.85f, 1.f, 1.2f, 8.f, 0.75f, 0.5f, 2.f};
      switch (n) {
        case 0: r = {0.f, 0.f, 0.5f, 0.f, 0.f, 8.f, 0.5f, 0.5f, 0.f}; break;    // stampCount=0 skips zero scale/aspect!
        case 1: r = {0.5f, 0.5f, 0.8f, 0.f, 1.f, 8.f, 0.5f, 0.5f, 2.f}; break;  // scale=0 active -> invalid
        case 2: r = {0.5f, 0.5f, 0.8f, 1.f, 0.f, 8.f, 0.5f, 0.5f, 2.f}; break;  // aspect=0 active -> invalid
        case 3: r = {0.5f, 0.5f, 0.8f, 1.f, 1.f, 0.f, 0.5f, 0.5f, 1.f}; break;  // dataTextureWidth=0 -> invalid for TB
        case 4: r = {0.5f, 0.5f, 0.8f, 1.f, 1.f, 8.f, 0.5f, 0.5f, 9.f}; break;  // stampCount > max_stamps -> invalid
        case 5: r = {0.5f, 0.5f, 0.8f, 1.f, 1.f, 8.f, 0.f, 0.5f, 2.f}; break;   // sticker alpha=0 premult check
        case 6: r = {0.5f, 0.5f, 0.8f, 1.f, 1.f, 8.f, 1.f, 0.5f, 2.f}; break;   // sticker alpha=1 dodge/burn boundary
        case 7: r = {std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.8f, 1.f, 1.f, 8.f, 0.5f, 0.5f, 1.f}; break;
        case 8: r = {0.5f, std::numeric_limits<float>::infinity(), 0.8f, 1.f, 1.f, 8.f, 0.5f, 0.5f, 1.f}; break;
        case 9: r = {3.0e38f, 0.5f, 0.8f, 1.f, 1.f, 8.f, 0.5f, 0.5f, 1.f}; break; // clean overflow
        default: r[P6] = static_cast<float>(n % 5); break;
      }
    }
  }
  return a;
}

static void check_api_rejections() {
  bool threw = false;
  try { kc::check_valid(false); } catch (const std::domain_error &) { threw = true; }
  need(threw, "check_valid(false) must throw");
  kc::check_valid(true);

  Var x("x"), y("y"), z("z");
  Target t = get_host_target();
  auto dummy = [](Expr u, Expr v) -> kc::RGBA { return {u, v, u, v}; };
  auto sd = [](Expr) -> kc::RGBA { return {Expr(0.5f), Expr(0.5f), Expr(1.f), Expr(0.f)}; };
  kc::UVExpr z2{Expr(0.f), Expr(0.f)};
  Expr cnt = Expr(1);

  auto rej = [&](auto fn, const char *msg) {
    bool ok = false;
    try { fn(); } catch (const std::invalid_argument &) { ok = true; }
    need(ok, msg);
  };
  rej([&] { kc::kira(kc::Sampler{}, dummy, sd, z2, cnt, Expr(1.f), z2, Expr(1.f), kc::AnchorMode::Center, kc::BlendMode::Normal, 4, {x}, t); }, "missing s_texture");
  rej([&] { kc::kira(dummy, kc::Sampler{}, sd, z2, cnt, Expr(1.f), z2, Expr(1.f), kc::AnchorMode::Center, kc::BlendMode::Normal, 4, {x}, t); }, "missing s_kiratexture");
  rej([&] { kc::kira(dummy, dummy, kc::StampDataLookup{}, z2, cnt, Expr(1.f), z2, Expr(1.f), kc::AnchorMode::Center, kc::BlendMode::Normal, 4, {x}, t); }, "missing stamp_data");
  rej([&] { kc::kira_texture_based(dummy, dummy, kc::Sampler{}, z2, cnt, z2, Expr(1.f), Expr(8.f), false, kc::AnchorMode::Center, kc::BlendMode::Normal, 4, {x}, t); }, "missing s_dataTexture");
  rej([&] { kc::kira_with_mask(dummy, dummy, kc::Sampler{}, sd, z2, cnt, Expr(1.f), z2, Expr(1.f), kc::MaskMode::R, false, kc::AnchorMode::Center, kc::BlendMode::Normal, 4, {x}, t); }, "missing s_mask");
  rej([&] { kc::kira(dummy, dummy, sd, z2, cnt, Expr(1.f), z2, Expr(1.f), kc::AnchorMode::Center, kc::BlendMode::Normal, 0, {x}, t); }, "max_stamps=0");
  rej([&] { kc::kira(dummy, dummy, sd, z2, cnt, Expr(1.f), z2, Expr(1.f), kc::AnchorMode::Center, kc::BlendMode::Normal, 101, {x}, t); }, "KIRA max_stamps=101");
  rej([&] { kc::kira_texture_based(dummy, dummy, dummy, z2, cnt, z2, Expr(1.f), Expr(8.f), false, kc::AnchorMode::Center, kc::BlendMode::Normal, 1001, {x}, t); }, "TB max_stamps=1001");
  rej([&] { kc::kira(dummy, dummy, sd, z2, cnt, Expr(1.f), z2, Expr(1.f), static_cast<kc::AnchorMode>(99), kc::BlendMode::Normal, 4, {x}, t); }, "bad AnchorMode");
  rej([&] { kc::kira(dummy, dummy, sd, z2, cnt, Expr(1.f), z2, Expr(1.f), kc::AnchorMode::Center, static_cast<kc::BlendMode>(999), 4, {x}, t); }, "bad BlendMode");
  rej([&] { kc::kira_with_mask(dummy, dummy, dummy, sd, z2, cnt, Expr(1.f), z2, Expr(1.f), static_cast<kc::MaskMode>(99), false, kc::AnchorMode::Center, kc::BlendMode::Normal, 4, {x}, t); }, "bad MaskMode");
  rej([&] { kc::kira(dummy, dummy, sd, z2, cnt, Expr(1.f), z2, Expr(1.f), kc::AnchorMode::Center, kc::BlendMode::Normal, 4, {}, t); }, "empty indices");
  rej([&] { kc::kira(dummy, dummy, sd, z2, cnt, Expr(1.f), z2, Expr(1.f), kc::AnchorMode::Center, kc::BlendMode::Normal, 4, {x, y, z}, t); }, ">2 indices");
  rej([&] { kc::kira(dummy, dummy, sd, z2, Expr(1.f), Expr(1.f), z2, Expr(1.f), kc::AnchorMode::Center, kc::BlendMode::Normal, 4, {x}, t); }, "float u_stampCount");
  rej([&] {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    kc::kira(dummy, dummy, sd, {vec, Expr(0.f)}, cnt, Expr(1.f), z2, Expr(1.f), kc::AnchorMode::Center, kc::BlendMode::Normal, 4, {x}, t);
  }, "vector Expr must throw");

  // Instantiate all 26 BlendModes, 6 Anchors, and 16 MaskModes cleanly.
  for (int m = 0; m <= static_cast<int>(kc::BlendMode::Default); ++m)
    (void)kc::kira(dummy, dummy, sd, z2, cnt, Expr(1.f), z2, Expr(1.f), kc::AnchorMode::Center, static_cast<kc::BlendMode>(m), 2, {x}, t);
  for (int a = 0; a <= static_cast<int>(kc::AnchorMode::Center); ++a)
    (void)kc::kira(dummy, dummy, sd, z2, cnt, Expr(1.f), z2, Expr(1.f), static_cast<kc::AnchorMode>(a), kc::BlendMode::Normal, 2, {x}, t);
  for (int k = 0; k <= static_cast<int>(kc::MaskMode::Default); ++k)
    (void)kc::kira_with_mask(dummy, dummy, dummy, sd, z2, cnt, Expr(1.f), z2, Expr(1.f), static_cast<kc::MaskMode>(k), (k & 1) != 0, kc::AnchorMode::Center, kc::BlendMode::Normal, 2, {x}, t);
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

  auto tex_src = [&](Expr u, Expr v) -> kc::RGBA {
    return {
      clamp(r_add(r_mul(u, 0.7f), 0.15f), 0.f, 1.f),
      clamp(r_add(r_mul(v, 0.6f), 0.2f), 0.f, 1.f),
      clamp(r_mul(r_add(u, v), 0.4f), 0.f, 1.f),
      clamp(r_add(r_mul(u, 0.25f), 0.5f), 0.f, 1.f)
    };
  };
  auto tex_kira = [&](Expr u, Expr v) -> kc::RGBA {
    return {
      clamp(r_add(r_mul(u, 0.8f), 0.1f), 0.f, 1.f),
      clamp(r_add(r_mul(v, 0.7f), 0.15f), 0.f, 1.f),
      clamp(r_mul(r_add(u, v), 0.35f), 0.f, 1.f),
      clamp(rd(P4), 0.f, 1.f)
    };
  };
  auto tex_mask = [&](Expr u, Expr v) -> kc::RGBA {
    return {
      clamp(r_mul(u, 0.6f), 0.f, 1.f),
      clamp(r_mul(v, 0.5f), 0.f, 1.f),
      clamp(r_add(r_mul(u, 0.2f), 0.1f), 0.f, 1.f),
      clamp(r_add(r_mul(v, 0.3f), 0.2f), 0.f, 1.f)
    };
  };
  auto stamp_fn = [&](Expr idx) -> kc::RGBA {
    Expr fi = cast<float>(idx);
    Expr cx = select(idx == 0, rd(P5), r_add(0.2f, r_mul(0.12f, fi)));
    Expr cy = select(idx == 0, Expr(0.5f), r_add(0.25f, r_mul(0.1f, fi)));
    Expr sc = select(idx == 0, rd(P1), Expr(0.8f));
    Expr rot = select(idx == 0, Expr(0.25f), r_mul(0.15f, fi));
    return {cx, cy, sc, rot};
  };
  auto tex_data = [&](Expr u, Expr v) -> kc::RGBA {
    Expr dw = rd(P3);
    Expr idx_f = r_mul(u, dw);
    Expr is_row0 = (v < 0.5f);
    Expr idx_r = clamp(cast<int32_t>(floor(idx_f)), 0, 16);
    kc::RGBA d = stamp_fn(idx_r);
    return {
      select(is_row0, d[0], rd(P0)),
      select(is_row0, d[1], poison_nan),
      select(is_row0, d[2], poison_nan),
      select(is_row0, d[3], poison_nan)
    };
  };

  const CaseSpec &sp = SPECS[which];
  Expr cnt = cast<int32_t>(rd(P6));
  kc::UVExpr st_sz{Expr(0.6f), Expr(0.6f)};
  kc::Result res;
  if (!sp.texture_based && !sp.with_mask) {
    res = kc::kira(tex_src, tex_kira, stamp_fn, {rd(U), rd(V)}, cnt, rd(P0), st_sz, rd(P2), sp.anchor, sp.blend, sp.max_stamps, {x}, t);
  } else if (!sp.texture_based && sp.with_mask) {
    res = kc::kira_with_mask(tex_src, tex_kira, tex_mask, stamp_fn, {rd(U), rd(V)}, cnt, rd(P0), st_sz, rd(P2), sp.mask_mode, sp.flip_mask, sp.anchor, sp.blend, sp.max_stamps, {x}, t);
  } else if (sp.texture_based && !sp.with_mask) {
    res = kc::kira_texture_based(tex_src, tex_kira, tex_data, {rd(U), rd(V)}, cnt, st_sz, rd(P2), rd(P3), sp.sticker_premult, sp.anchor, sp.blend, sp.max_stamps, {x}, t);
  } else {
    res = kc::kira_texture_based_with_mask(tex_src, tex_kira, tex_data, tex_mask, {rd(U), rd(V)}, cnt, st_sz, rd(P2), rd(P3), sp.sticker_premult, sp.mask_mode, sp.flip_mask, sp.anchor, sp.blend, sp.max_stamps, {x}, t);
  }

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  Func out("kira_composite_runtime");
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

  static const char *names[8] = {
    "kira_normal", "kira_softlight_lt", "kira_mask_rg_cd", "kira_mask_rgba_flip_cb",
    "kira_tb_vivid", "kira_tb_premult_ov", "kira_tb_mask_rgb_refl", "kira_tb_mask_a_flip_phx"
  };
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = oracle(input[n], sp);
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
    for (int w = 0; w < 8; ++w) run(w, t, bk, dir);
  } catch (const Halide::Error &e) {
    std::cerr << "Halide " << e.what() << "\n";
    return 1;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  return 0;
}
