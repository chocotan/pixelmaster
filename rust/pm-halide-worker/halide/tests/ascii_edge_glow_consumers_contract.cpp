#include "../generator/graph/ascii_edge_glow_consumers.h"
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

namespace aeg = pixelmaster::graph::ascii_edge_glow_consumers;
using namespace Halide;

namespace {
constexpr int N = 4129, W = 28;
constexpr double TOL = 5e-5;

enum Col {
  U = 0, V, FX, FY,
  P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15,
  P16, P17, P18, P19, P20, P21, P22, P23
};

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
  float sqrt_nonneg(float x) {
    let(x);
    if (!(x >= 0.0f)) {
      valid = false;
      return 0.0f;
    }
    return let(std::sqrt(x));
  }
  float hash21(float px, float py) {
    float x = fract(mul(px, 123.34f));
    float y = fract(mul(py, 456.21f));
    float d = add(mul(x, add(x, 45.32f)), mul(y, add(y, 45.32f)));
    return fract(mul(add(x, d), add(y, d)));
  }
  std::array<float, 3> rgb_to_hsl(std::array<float, 3> c) {
    float mx = std::max({c[0], c[1], c[2]});
    float mn = std::min({c[0], c[1], c[2]});
    float l = mul(add(mx, mn), 0.5f);
    float h = 0.0f, s = 0.0f, d = sub(mx, mn);
    if (d > 1e-5f) {
      s = (l > 0.5f) ? div(d, sub(sub(2.0f, mx), mn)) : div(d, add(mx, mn));
      if (mx == c[0]) h = add(div(sub(c[1], c[2]), d), c[1] < c[2] ? 6.0f : 0.0f);
      else if (mx == c[1]) h = add(div(sub(c[2], c[0]), d), 2.0f);
      else h = add(div(sub(c[0], c[1]), d), 4.0f);
      h = div(h, 6.0f);
    }
    return {h, s, l};
  }
  float hue_to_rgb(float p, float q, float t) {
    if (t < 0.0f) t = add(t, 1.0f);
    if (t > 1.0f) t = sub(t, 1.0f);
    if (t < div(1.0f, 6.0f)) return add(p, mul(mul(sub(q, p), 6.0f), t));
    if (t < 0.5f) return q;
    if (t < div(2.0f, 3.0f)) return add(p, mul(mul(sub(q, p), sub(div(2.0f, 3.0f), t)), 6.0f));
    return p;
  }
  std::array<float, 3> hsl_to_rgb(std::array<float, 3> hsl) {
    float h = hsl[0], sat = hsl[1], l = hsl[2];
    if (sat < 1e-5f) return {l, l, l};
    float q = (l < 0.5f) ? mul(l, add(1.0f, sat)) : sub(add(l, sat), mul(l, sat));
    float p = sub(mul(2.0f, l), q);
    return {hue_to_rgb(p, q, add(h, div(1.0f, 3.0f))),
            hue_to_rgb(p, q, h),
            hue_to_rgb(p, q, sub(h, div(1.0f, 3.0f)))};
  }
  std::array<float, 3> blend_overlay(std::array<float, 3> base, std::array<float, 3> tint) {
    std::array<float, 3> o{};
    for (int c = 0; c < 3; ++c) {
      float m = mul(mul(2.0f, base[c]), tint[c]);
      float sc = sub(1.0f, mul(mul(2.0f, sub(1.0f, base[c])), sub(1.0f, tint[c])));
      o[c] = (base[c] >= 0.5f) ? sc : m;
    }
    return o;
  }
  std::array<float, 3> blend_soft_light(std::array<float, 3> base, std::array<float, 3> tint) {
    std::array<float, 3> o{};
    for (int c = 0; c < 3; ++c) {
      float b = base[c], t = tint[c];
      float d = (b <= 0.25f) ? mul(add(mul(sub(mul(16.0f, b), 12.0f), b), 4.0f), b)
                             : sqrt_nonneg(b);
      o[c] = (t >= 0.5f) ? add(b, mul(sub(mul(2.0f, t), 1.0f), sub(d, b)))
                         : sub(b, mul(mul(sub(1.0f, mul(2.0f, t)), b), sub(1.0f, b)));
    }
    return o;
  }
  std::array<float, 3> apply_tint(std::array<float, 3> base, std::array<float, 3> tint, float mode) {
    if (mode < 0.5f) return tint;
    if (mode < 1.5f) return {mul(base[0], tint[0]), mul(base[1], tint[1]), mul(base[2], tint[2])};
    if (mode < 2.5f)
      return {sub(1.0f, mul(sub(1.0f, base[0]), sub(1.0f, tint[0]))),
              sub(1.0f, mul(sub(1.0f, base[1]), sub(1.0f, tint[1]))),
              sub(1.0f, mul(sub(1.0f, base[2]), sub(1.0f, tint[2])))};
    if (mode < 3.5f) return blend_overlay(base, tint);
    if (mode < 4.5f) return blend_soft_light(base, tint);
    if (mode < 5.5f) return blend_overlay(tint, base);
    auto bh = rgb_to_hsl(base), th = rgb_to_hsl(tint);
    if (mode < 6.5f) return hsl_to_rgb({th[0], th[1], bh[2]});
    if (mode < 7.5f) return hsl_to_rgb({th[0], bh[1], bh[2]});
    if (mode < 8.5f) return hsl_to_rgb({bh[0], th[1], bh[2]});
    return hsl_to_rgb({bh[0], bh[1], th[2]});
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
static Expr r_mul(Expr a, Expr b) { return f32(wide(a) * wide(b)); }

static std::array<float, 4> h_tex(float u, float v) {
  F32 q;
  float cu = q.clamp01(u), cv = q.clamp01(v);
  float cuv = q.clamp01(q.mul(q.add(cu, cv), 0.5f));
  float r = q.add(0.1f, q.mul(0.8f, cu));
  float g = q.add(0.15f, q.mul(0.75f, cv));
  float b = q.add(0.2f, q.mul(0.6f, cuv));
  float a = q.add(0.2f, q.mul(0.6f, cu));
  return {r, g, b, a};
}
[[maybe_unused]] static std::array<float, 4> h_small(float u, float v) {
  F32 q;
  return {q.add(0.15f, q.mul(0.65f, q.clamp01(u))),
          q.add(0.2f, q.mul(0.55f, q.clamp01(v))),
          q.add(0.25f, q.mul(0.5f, q.clamp01(u))), 1.0f};
}
static std::array<float, 4> h_atlas(float u, float v) {
  double val = (u > 0.1f && v > 0.1f) ? (0.3 + 0.6 * std::sin(double(u) * 3.1 + double(v) * 2.3) * 0.5 + 0.3) : 0.0;
  return {float(std::min(1.0, std::max(0.0, val))), 0.0f, 0.0f, 1.0f};
}
static std::array<float, 4> h_mask(float u, float v) {
  return {u + v > 0.45f ? 0.85f : 0.1f, 0.0f, 0.0f, 1.0f};
}

static std::vector<Row> rows() {
  std::vector<Row> r(N);
  for (int i = 0; i < N; ++i) {
    auto &x = r[i];
    x.fill(0.0f);
    x[U] = 0.04f + 0.91f * float((i * 53) % 101) / 100.0f;
    x[V] = 0.04f + 0.91f * float((i * 71) % 97) / 96.0f;
    x[FX] = 0.5f + float(i % 64);
    x[FY] = 0.5f + float((i / 64) % 64);
    x[P0] = 64.0f; x[P1] = 64.0f;            // u_canvas_size
    x[P2] = 6.0f;                            // u_font_size
    x[P3] = 3.0f;                            // u_stride
    x[P4] = 16.0f;                           // u_char_count
    x[P5] = 0.3f;                            // u_edge_emphasis / u_contrast
    x[P6] = float(i % 2);                    // u_invert
    x[P7] = 0.85f;                           // u_coverage
    x[P8] = 0.1f;                            // u_char_brightness / u_img_color_mix
    x[P9] = (i % 3 == 0) ? -0.25f : 0.25f;   // u_char_contrast
    x[P10] = 0.9f;                           // u_char_opacity / u_ascii_opacity
    x[P11] = 0.15f; x[P12] = 0.25f; x[P13] = 0.35f; // u_bg_color / u_ascii_color
    x[P14] = 0.7f;                           // u_bg_opacity / u_img_opacity
    x[P15] = (i % 4 == 0) ? 1.2f : 0.0f;     // u_bg_blur
    x[P16] = 0.8f; x[P17] = 0.4f; x[P18] = 0.2f; // u_color_tint
    x[P19] = 0.6f;                           // u_color_tint_opacity
    x[P20] = float(i % 10);                  // u_color_tint_blend (0..9)
    x[P21] = (i % 5 == 0) ? 0.35f : 0.0f;    // u_char_hue / u_degree=0.85 below
    x[P22] = float(i % 4);                   // u_mapping_mode (0..3) / u_band
    x[P23] = float((i / 4) % 4);             // u_overlay_mode (0..3) / u_factor
  }
  // Intentional invalid-domain tail rows
  r[N - 3][P4] = 0.5f;                       // u_char_count < 1
  r[N - 2][P22] = 0.0f;                      // u_band == 0 in edge_striations
  r[N - 1][P21] = 3.0e38f; r[N - 1][P9] = 3.0e38f; r[N - 1][P23] = 3.0e38f; // overflow
  return r;
}

static Out oracle_ascii_art(const Row &x) {
  F32 s;
  float u = s.let(x[U]), v = s.let(x[V]), fx = s.let(x[FX]), fy = s.let(x[FY]);
  float cw = s.let(x[P0]), ch = s.let(x[P1]);
  float u_font = s.let(x[P2]), u_cc = s.let(x[P4]), u_ee = s.let(x[P5]);
  float u_inv = s.let(x[P6]), u_cov = s.let(x[P7]), u_cb = s.let(x[P8]);
  float u_ccon = s.let(x[P9]), u_cop = s.let(x[P10]);
  std::array<float, 3> bg_c{s.let(x[P11]), s.let(x[P12]), s.let(x[P13])};
  float u_bgo = s.let(x[P14]), u_bgb = s.let(x[P15]);
  std::array<float, 3> tint{s.let(x[P16]), s.let(x[P17]), s.let(x[P18])};
  float u_to = s.let(x[P19]), u_tb = s.let(x[P20]), u_hue = s.let(x[P21]);
  float u_deg = 0.85f;
  if (!(u_cc >= 1.0f)) s.valid = false;
  auto orig = h_tex(u, v);
  for (int c = 0; c < 4; ++c) s.let(orig[c]);
  float fontPx = std::max(5.0f, u_font);
  float csx = s.mul(fontPx, 0.62f), csy = s.mul(fontPx, 1.15f);
  float cox = s.mul(s.let(std::floor(s.div(fx, csx))), csx);
  float coy = s.mul(s.let(std::floor(s.div(fy, csy))), csy);
  float ccu = s.div(s.add(cox, s.mul(csx, 0.5f)), cw);
  float ccv = s.div(s.add(coy, s.mul(csy, 0.5f)), ch);
  auto srcRGB = h_tex(ccu, ccv);
  float luma = s.add(s.add(s.mul(srcRGB[0], 0.299f), s.mul(srcRGB[1], 0.587f)), s.mul(srcRGB[2], 0.114f));
  float tsx = s.div(1.0f, cw), tsy = s.div(1.0f, ch);
  auto sl = [&](float su, float sv) {
    auto c = h_tex(s.clamp01(su), s.clamp01(sv));
    return s.add(s.add(s.mul(c[0], 0.299f), s.mul(c[1], 0.587f)), s.mul(c[2], 0.114f));
  };
  float tl = sl(s.sub(ccu, tsx), s.sub(ccv, tsy)), t = sl(ccu, s.sub(ccv, tsy)), tr = sl(s.add(ccu, tsx), s.sub(ccv, tsy));
  float l = sl(s.sub(ccu, tsx), ccv), r = sl(s.add(ccu, tsx), ccv);
  float bl = sl(s.sub(ccu, tsx), s.add(ccv, tsy)), b = sl(ccu, s.add(ccv, tsy)), br = sl(s.add(ccu, tsx), s.add(ccv, tsy));
  float gx = s.add(s.add(s.sub(s.sub(s.sub(0.0f, tl), s.mul(2.0f, l)), bl), tr), s.add(s.mul(2.0f, r), br));
  float gy = s.add(s.add(s.sub(s.sub(s.sub(0.0f, tl), s.mul(2.0f, t)), tr), bl), s.add(s.mul(2.0f, b), br));
  float edge = s.clamp01(s.sqrt_nonneg(s.add(s.mul(gx, gx), s.mul(gy, gy))));
  float P = s.clamp01(s.mul(s.mix(luma, s.sub(1.0f, luma), u_inv), s.sub(1.0f, s.mul(u_ee, edge))));
  float cm1 = s.sub(u_cc, 1.0f);
  float idx = std::min(cm1, std::max(0.0f, s.let(std::floor(s.mul(P, cm1)))));
  float lx = s.clamp01(s.div(s.sub(fx, cox), csx)), ly = s.clamp01(s.div(s.sub(fy, coy), csy));
  float cmask = s.mul(s.let(h_atlas(s.div(s.add(idx, lx), u_cc), ly)[0]), u_cov >= luma ? 1.0f : 0.0f);
  float cK = (u_ccon >= 0.0f) ? s.add(1.0f, u_ccon) : s.div(1.0f, std::max(s.sub(1.0f, u_ccon), 0.0001f));
  std::array<float, 3> chC{};
  for (int c = 0; c < 3; ++c)
    chC[c] = s.clamp01(s.add(s.mul(s.sub(s.add(srcRGB[c], s.mul(u_cb, 0.5f)), 0.5f), cK), 0.5f));
  if (u_hue > 0.0001f) {
    float hL = s.add(s.add(s.mul(chC[0], 0.299f), s.mul(chC[1], 0.587f)), s.mul(chC[2], 0.114f));
    std::array<float, 3> ho{0.f, 2.f / 3.f, 1.f / 3.f};
    for (int c = 0; c < 3; ++c) {
      float hp = std::fabs(s.sub(s.mul(s.fract(s.add(u_hue, ho[c])), 6.0f), 3.0f));
      float hr = s.clamp01(s.sub(hp, 1.0f));
      chC[c] = s.clamp01(s.mul(s.mul(hr, hL), 2.0f));
    }
  }
  std::array<float, 3> blr{orig[0], orig[1], orig[2]};
  if (u_bgb >= 0.5f) {
    float btx = s.div(u_bgb, cw), bty = s.div(u_bgb, ch), wsum = 0.0f;
    blr = {0.f, 0.f, 0.f};
    for (int iy = -2; iy <= 2; ++iy)
      for (int ix = -2; ix <= 2; ++ix) {
        float ox = float(ix) * 0.5f, oy = float(iy) * 0.5f;
        float w = s.let(std::exp(-0.5f * (ox * ox + oy * oy)));
        auto bt = h_tex(s.clamp01(s.add(u, s.mul(ox, btx))), s.clamp01(s.add(v, s.mul(oy, bty))));
        for (int c = 0; c < 3; ++c) blr[c] = s.add(blr[c], s.mul(bt[c], w));
        wsum = s.add(wsum, w);
      }
    for (int c = 0; c < 3; ++c) blr[c] = s.div(blr[c], wsum);
  }
  std::array<float, 3> fc{};
  float cmop = s.clamp01(s.mul(cmask, u_cop));
  for (int c = 0; c < 3; ++c) {
    float bbg = s.mix(bg_c[c], blr[c], u_bgo);
    fc[c] = s.mix(bbg, chC[c], cmop);
  }
  auto td = s.apply_tint(fc, tint, u_tb);
  for (int c = 0; c < 3; ++c) fc[c] = s.mix(orig[c], s.mix(fc[c], td[c], u_to), u_deg);
  return {{fc[0], fc[1], fc[2], orig[3]}, s.valid, {false, false, false, true}};
}

static Out oracle_ascii_lab_common(const Row &x, bool has_subj) {
  F32 s;
  float u = s.let(x[U]), v = s.let(x[V]), fx = s.let(x[FX]), fy = s.let(x[FY]);
  float cw = s.let(x[P0]), ch = s.let(x[P1]);
  float u_font = s.let(x[P2]), u_str = s.let(x[P3]), u_cc = s.let(x[P4]);
  float u_con = 1.2f, u_mix = s.let(x[P8]), u_ao = s.let(x[P10]), u_io = s.let(x[P14]);
  float u_mm = s.let(x[P22]), u_om = s.let(x[P23]);
  std::array<float, 3> ac{s.let(x[P11]), s.let(x[P12]), s.let(x[P13])};
  std::array<float, 3> bgc{s.let(x[P16]), s.let(x[P17]), s.let(x[P18])};
  float u_bgo = s.let(x[P19]), u_deg = 0.85f;
  if (!(u_cc >= 1.0f)) s.valid = false;
  auto orig = h_tex(u, v);
  for (int c = 0; c < 4; ++c) s.let(orig[c]);
  float stridePx = std::max(2.0f, u_str), fontPx = std::max(4.0f, u_font), gW = s.mul(fontPx, 0.5f);
  float ox0 = s.mul(s.let(std::floor(s.div(fx, stridePx))), stridePx);
  float oy0 = s.mul(s.let(std::floor(s.div(fy, stridePx))), stridePx);
  std::array<float, 3> fsrc{orig[0], orig[1], orig[2]};
  float fmask = 0.0f, found = 0.0f, cm1 = s.sub(u_cc, 1.0f);
  float hs = s.let(std::floor(s.mul(stridePx, 0.5f)));
  for (int dy = 0; dy <= 11; ++dy) {
    if (found > 0.5f || float(dy) * stridePx >= fontPx) continue;
    for (int dx = 0; dx <= 5; ++dx) {
      if (found > 0.5f || float(dx) * stridePx >= gW) continue;
      float cox = s.sub(ox0, s.mul(float(dx), stridePx)), coy = s.sub(oy0, s.mul(float(dy), stridePx));
      if (cox < -stridePx || coy < -stridePx) continue;
      float glx = s.div(s.sub(fx, cox), std::max(gW, 0.0001f));
      float gly = s.div(s.sub(fy, coy), std::max(fontPx, 0.0001f));
      if (glx < 0.0f || glx > 1.0f || gly < 0.0f || gly > 1.0f) continue;
      float ccu = s.div(s.add(s.add(cox, hs), 0.5f), cw);
      float ccv = s.div(s.add(s.add(coy, hs), 0.5f), ch);
      if (has_subj) {
        if (s.clamp01(h_mask(s.clamp01(ccu), s.clamp01(ccv))[0]) < 0.5f) continue;
      }
      auto cs = h_tex(s.clamp01(ccu), s.clamp01(ccv));
      float cl = s.add(s.add(s.mul(cs[0], 0.299f), s.mul(cs[1], 0.587f)), s.mul(cs[2], 0.114f));
      float cladj = s.clamp01(s.add(s.mul(s.sub(cl, 0.5f), u_con), 0.5f));
      float cidx = 0.0f, cskip = 0.0f;
      if (u_mm < 0.5f) cidx = s.let(std::floor(s.mul(cladj, cm1)));
      else if (u_mm < 1.5f) cidx = s.let(std::floor(s.mul(s.sub(1.0f, cladj), cm1)));
      else if (u_mm < 2.5f) {
        float ep = std::max(1.0f, s.mul(stridePx, 0.125f));
        float tsx = s.div(ep, cw), tsy = s.div(ep, ch);
        auto sl = [&](float su, float sv) {
          auto c = h_tex(s.clamp01(su), s.clamp01(sv));
          return s.add(s.add(s.mul(c[0], 0.299f), s.mul(c[1], 0.587f)), s.mul(c[2], 0.114f));
        };
        float tl = sl(s.sub(ccu, tsx), s.sub(ccv, tsy)), t = sl(ccu, s.sub(ccv, tsy)), tr = sl(s.add(ccu, tsx), s.sub(ccv, tsy));
        float l = sl(s.sub(ccu, tsx), ccv), r = sl(s.add(ccu, tsx), ccv);
        float bl = sl(s.sub(ccu, tsx), s.add(ccv, tsy)), b = sl(ccu, s.add(ccv, tsy)), br = sl(s.add(ccu, tsx), s.add(ccv, tsy));
        float gx = s.add(s.add(s.sub(s.sub(s.sub(0.0f, tl), s.mul(2.0f, l)), bl), tr), s.add(s.mul(2.0f, r), br));
        float gy = s.add(s.add(s.sub(s.sub(s.sub(0.0f, tl), s.mul(2.0f, t)), tr), bl), s.add(s.mul(2.0f, b), br));
        float em = s.clamp01(s.sqrt_nonneg(s.add(s.mul(gx, gx), s.mul(gy, gy))));
        cidx = s.let(std::floor(s.mul(em, cm1)));
        if (cidx < 1.0f) cskip = 1.0f;
      } else {
        float r1 = s.hash21(cox, coy), r2 = s.hash21(s.add(cox, 17.1f), s.add(coy, 33.7f));
        if (r1 > cladj) cskip = 1.0f;
        else cidx = s.add(1.0f, s.let(std::floor(s.mul(r2, cm1))));
      }
      cidx = std::min(cm1, std::max(0.0f, cidx));
      if (u_om > 2.5f && cidx < 0.5f) cidx = std::min(1.0f, cm1);
      float mk = h_atlas(s.clamp01(s.div(s.add(cidx, glx), u_cc)), s.clamp01(gly))[0];
      if (cskip > 0.5f) mk = 0.0f;
      if (mk > 0.01f) { fmask = mk; fsrc = {cs[0], cs[1], cs[2]}; found = 1.0f; }
    }
  }
  std::array<float, 3> chrgb{}, bg{}, out{};
  float cmx = s.clamp01(u_mix);
  for (int c = 0; c < 3; ++c) chrgb[c] = (u_om > 2.5f) ? fsrc[c] : s.mix(ac[c], fsrc[c], cmx);
  if (!has_subj) {
    bool sh = (u_om < 0.5f) || (u_om >= 1.5f && u_om < 2.5f);
    for (int c = 0; c < 3; ++c) bg[c] = sh ? s.mix(0.0f, orig[c], u_io) : 0.0f;
  } else {
    float bgo = s.clamp01(u_bgo);
    for (int c = 0; c < 3; ++c) bg[c] = s.mix(orig[c], bgc[c], bgo);
  }
  float al = s.clamp01(s.mul(fmask, u_ao));
  for (int c = 0; c < 3; ++c) out[c] = s.mix(orig[c], s.mix(bg[c], chrgb[c], al), u_deg);
  return {{out[0], out[1], out[2], orig[3]}, s.valid, {false, false, false, true}};
}

static Out oracle_edge_striations(const Row &x) {
  F32 s;
  float u = s.let(x[U]), v = s.let(x[V]);
  float band = s.let(x[P22]), factor = s.let(x[P23]), imgh = 64.0f;
  auto src = h_tex(u, v);
  for (int c = 0; c < 4; ++c) s.let(src[c]);
  float yh = s.mul(v, imgh), fy = s.let(std::floor(yh)), b2 = s.mul(band, 2.0f);
  float m = s.sub(fy, s.mul(b2, s.let(std::floor(s.div(fy, b2)))));
  std::array<float, 3> res{src[0], src[1], src[2]};
  if (m < band) {
    float dv = s.add(s.mul(yh, 23.14069f), s.mul(yh, 2.665144f));
    float rnd = s.fract(s.mul(s.let(std::cos(dv)), 12345.6789f));
    float mr = s.mul(rnd, s.let(h_mask(u, v)[0]));
    auto sh = h_tex(s.add(u, s.mul(s.mul(0.01f, mr), factor)), v);
    for (int c = 0; c < 3; ++c) res[c] = s.let(sh[c]);
  }
  return {{res[0], res[1], res[2], src[3]}, s.valid, {false, false, false, true}};
}

[[maybe_unused]] static Out oracle_glow_screen(const Row &x) {
  F32 s;
  float u = s.let(x[U]), v = s.let(x[V]);
  auto big = h_tex(u, v), sm = h_small(u, v);
  for (int c = 0; c < 4; ++c) s.let(big[c]);
  for (int c = 0; c < 3; ++c) s.let(sm[c]);
  float j0 = s.fract(s.mul(s.let(std::sin(s.add(s.mul(u, 12.9898f), s.mul(v, 78.233f)))), 43758.5453123f));
  float j1 = s.fract(s.mul(s.let(std::sin(s.add(s.mul(u, 23.4567f), s.mul(v, 89.123f)))), 87654.5678123f));
  float j2 = s.fract(s.mul(s.let(std::sin(s.add(s.mul(u, 34.5678f), s.mul(v, 90.234f)))), 12345.6789123f));
  std::array<float, 3> j{j0, j1, j2}, dst{};
  for (int c = 0; c < 3; ++c) {
    float sc = s.clamp01(s.add(sm[c], s.div(s.sub(j[c], 0.5f), 127.5f)));
    dst[c] = s.sub(1.0f, s.mul(s.sub(1.0f, big[c]), s.sub(1.0f, sc)));
  }
  return {{dst[0], dst[1], dst[2], big[3]}, s.valid, {false, false, false, true}};
}

static void check_api_rejections() {
  aeg::Sampler dummy = [](Expr u, Expr) -> aeg::RGBA { return {u, Expr(0.f), Expr(0.f), Expr(1.f)}; };
  aeg::UVExpr uv{Expr(0.5f), Expr(0.5f)};
  aeg::Vec3 v3{Expr(0.f), Expr(0.f), Expr(0.f)};
  bool threw = false;
  try {
    aeg::ascii_art(aeg::Sampler{}, dummy, uv, uv, uv, Expr(6.f), Expr(8.f), Expr(0.f), Expr(0.f),
                   Expr(1.f), Expr(0.f), Expr(0.f), Expr(1.f), v3, Expr(0.f), Expr(0.f),
                   v3, Expr(0.f), Expr(0.f), Expr(0.f), Expr(1.f));
  } catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing s_texture in ascii_art must throw");
  threw = false;
  try {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    aeg::edge_striations(dummy, dummy, {vec, Expr(0.f)}, Expr(4.f), Expr(1.f), Expr(64.f));
  } catch (const std::invalid_argument &) { threw = true; }
  need(threw, "vector Expr in edge_striations must throw");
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

  auto tex_rgb = [&](Expr u, Expr v) -> aeg::RGBA {
    Expr cu = clamp(u, 0.0f, 1.0f), cv = clamp(v, 0.0f, 1.0f);
    Expr cuv = clamp(r_mul(r_add(cu, cv), 0.5f), 0.0f, 1.0f);
    return {r_add(0.1f, r_mul(0.8f, cu)),
            r_add(0.15f, r_mul(0.75f, cv)),
            r_add(0.2f, r_mul(0.6f, cuv)),
            r_add(0.2f, r_mul(0.6f, cu))};
  };
  [[maybe_unused]] auto tex_small = [&](Expr u, Expr v) -> aeg::RGBA {
    Expr cu = clamp(u, 0.0f, 1.0f), cv = clamp(v, 0.0f, 1.0f);
    return {r_add(0.15f, r_mul(0.65f, cu)), r_add(0.2f, r_mul(0.55f, cv)),
            r_add(0.25f, r_mul(0.5f, cu)), pnan};
  };
  auto tex_atlas = [&](Expr u, Expr v) -> aeg::RGBA {
    Expr inside = (u > 0.1f) && (v > 0.1f);
    Expr val = clamp(0.3f + 0.6f * sin(u * 3.1f + v * 2.3f) * 0.5f + 0.3f, 0.0f, 1.0f);
    return {select(inside, val, 0.0f), pnan, pnan, pnan};
  };
  auto tex_mask = [&](Expr u, Expr v) -> aeg::RGBA {
    return {select(u + v > 0.45f, 0.85f, 0.1f), pnan, pnan, pnan};
  };

  aeg::Result res;
  if (which == 0) {
    res = aeg::ascii_art(tex_rgb, tex_atlas, {rd(U), rd(V)}, {rd(FX), rd(FY)},
                         {rd(P0), rd(P1)}, rd(P2), rd(P4), rd(P5), rd(P6), rd(P7),
                         rd(P8), rd(P9), rd(P10), {rd(P11), rd(P12), rd(P13)},
                         rd(P14), rd(P15), {rd(P16), rd(P17), rd(P18)}, rd(P19),
                         rd(P20), rd(P21), Expr(0.85f));
  } else if (which == 1) {
    res = aeg::ascii_lab(tex_rgb, tex_atlas, {rd(U), rd(V)}, {rd(FX), rd(FY)},
                         {rd(P0), rd(P1)}, rd(P2), rd(P3), rd(P4), Expr(1.2f),
                         rd(P8), rd(P10), rd(P14), rd(P22), rd(P23),
                         {rd(P11), rd(P12), rd(P13)}, Expr(0.85f), {x}, t);
  } else if (which == 2) {
    res = aeg::ascii_lab_subject(tex_rgb, tex_atlas, tex_mask, {rd(U), rd(V)}, {rd(FX), rd(FY)},
                                 {rd(P0), rd(P1)}, rd(P2), rd(P3), rd(P4), Expr(1.2f),
                                 rd(P8), rd(P10), rd(P22), rd(P23),
                                 {rd(P11), rd(P12), rd(P13)},
                                 {rd(P16), rd(P17), rd(P18)}, rd(P19), Expr(0.85f), {x}, t);
  } else if (which == 3) {
    res = aeg::edge_striations(tex_rgb, tex_mask, {rd(U), rd(V)}, rd(P22), rd(P23), Expr(64.0f));
  }

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  Func out("ascii_edge_glow_runtime");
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
      "ascii_art", "ascii_lab", "ascii_lab_subject", "edge_striations"};
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = (which == 0) ? oracle_ascii_art(input[n])
          : (which == 1) ? oracle_ascii_lab_common(input[n], false)
          : (which == 2) ? oracle_ascii_lab_common(input[n], true)
          : oracle_edge_striations(input[n]);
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
