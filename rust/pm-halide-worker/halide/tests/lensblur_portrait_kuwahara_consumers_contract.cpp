#include "../generator/graph/lensblur_portrait_kuwahara_consumers.h"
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

namespace lpk = pixelmaster::graph::lensblur_portrait_kuwahara_consumers;
using namespace Halide;

namespace {
constexpr int N = 4129, W = 32;
constexpr double TOL = 5e-5;
constexpr int MAX_RAD = 4;

enum Col {
  U = 0, V, US, VS,
  P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15,
  P16, P17, P18, P19, P20, P21, P22, P23, P24, P25, P26, P27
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
  float sqrt_nonneg(float x) {
    let(x);
    if (!(x >= 0.0f)) {
      valid = false;
      return 0.0f;
    }
    return let(std::sqrt(x));
  }
  float clamp01(float x) {
    let(x);
    return std::min(1.0f, std::max(0.0f, x));
  }
  float smoothstep(float e0, float e1, float x) {
    float t = clamp01(div(sub(x, e0), sub(e1, e0)));
    return mul(mul(t, t), sub(3.0f, mul(2.0f, t)));
  }
  std::array<float, 3> norm3(std::array<float, 3> v) {
    float n2 = add(add(mul(v[0], v[0]), mul(v[1], v[1])), mul(v[2], v[2]));
    float len = sqrt_nonneg(n2);
    return {div(v[0], len), div(v[1], len), div(v[2], len)};
  }
};

using Row = std::array<float, W>;
struct Out {
  std::array<float, 4> rgba;
  bool valid;
  std::array<bool, 4> exact;
};

static std::array<float, 4> h_tex(float u, float v) {
  F32 q;
  float r = q.clamp01(q.add(0.15f, q.mul(0.7f, q.clamp01(u))));
  float g = q.clamp01(q.add(0.2f, q.mul(0.6f, q.clamp01(v))));
  float b = q.clamp01(q.add(0.1f, q.mul(0.8f, q.clamp01(q.mul(q.add(u, v), 0.5f)))));
  float a = q.add(0.25f, q.mul(0.5f, q.clamp01(u)));
  return {r, g, b, a};
}
static std::array<float, 4> h_rad_tex(float u, float v) {
  float rad = 1.0f + 2.0f * std::min(1.0f, std::max(0.0f, 0.5f * (u + v)));
  return {0.0f, 0.0f, rad, 0.0f};
}
static std::array<float, 4> h_kern(float u, float v) {
  float k0 = std::max(0.05f, 1.0f - std::fabs(u - 0.5f));
  float k1 = std::max(0.05f, 1.0f - std::fabs(v - 0.5f));
  float k2 = 0.5f * (k0 + k1);
  return {k0, k1, k2, 0.0f};
}
static std::array<float, 4> h_mask(float u, float v) {
  return {u + v > 0.4f ? 0.8f : 0.0f, 0.0f, 0.0f, 0.0f};
}
static std::array<float, 4> h_tensor(float u, float v) {
  if (u > 0.78f && v > 0.78f) return {0.0f, 0.5f, 0.0f, 0.0f}; // isotropic/zero tensor edge
  float E = 0.2f + 0.6f * std::min(1.0f, std::max(0.0f, u));
  float Fenc = 0.25f + 0.5f * std::min(1.0f, std::max(0.0f, v));
  float G = 0.15f + 0.5f * std::min(1.0f, std::max(0.0f, 1.0f - u));
  return {E, Fenc, G, 0.0f};
}

static std::vector<Row> rows() {
  std::vector<Row> r(N);
  for (int i = 0; i < N; ++i) {
    auto &x = r[i];
    x.fill(0.0f);
    x[U] = 0.04f + 0.92f * float((i * 59) % 103) / 102.0f;
    x[V] = 0.04f + 0.92f * float((i * 83) % 97) / 96.0f;
    x[US] = 0.06f + 0.88f * float((i * 41) % 89) / 88.0f;
    x[VS] = 0.06f + 0.88f * float((i * 67) % 83) / 82.0f;

    // LB_Portrait params
    x[P0] = 2.0f; // fMaxRadius
    x[P1] = 64.0f; x[P2] = 64.0f; x[P3] = 16.0f; x[P4] = 16.0f; // img_size
    x[P5] = 1.0f; // degree
    x[P6] = (i % 2 == 0) ? 1.0f : 0.0f; // is_portrait
    x[P7] = (i % 3 == 0) ? 1.25f : 1.0f; // hight_light_degree
    x[P8] = 3.0f; x[P9] = 1.0f; // kernel_level_num, image_scale_ratio
    x[P10] = 0.3f; x[P11] = 0.7f; x[P12] = (i % 4 == 0) ? 1.0f : 0.0f; // gamma_degree

    // LB_ShowBokeh1 params (P13..P27)
    x[P13] = 128.0f; x[P14] = 128.0f; x[P15] = 4.0f; x[P16] = 4.0f; // viewSize
    x[P17] = 128.0f; x[P18] = 128.0f; x[P19] = 16.0f; x[P20] = 0.0f; // processSize
    x[P21] = 1.5f; // fBlurAmount / Kuwahara u_radius
    x[P22] = (i % 3 == 0) ? 0.4f : 0.0f; // field
    x[P23] = (i % 5 == 1) ? 0.15f : 0.0f; // astigmatism.x
    x[P24] = (i % 5 == 2) ? 0.2f : 0.0f; // astigmatism.y
    x[P25] = (i % 2 == 0) ? 0.12f : 0.0f; // CA_Longitudinal.r
    x[P26] = (i % 6 == 0) ? -0.6f : 0.6f; // focus_points
    x[P27] = (i % 3 == 1) ? 0.5f : 0.0f; // vignetting

    // Avoid axis.y == 0 when astigmatism > 0 (unless explicit invalid test)
    if ((x[P23] > 0.0f || x[P24] > 0.0f) && std::fabs(x[V] - 0.5f) < 0.03f) {
      x[V] = 0.72f;
    }
    if (i % 9 == 0) { // Out of bounds corner for ShowBokeh1
      x[U] = 0.01f; x[V] = 0.01f;
    }
  }
  // Tail invalid rows
  r[N - 4][P0] = 6.0f; r[N - 4][P6] = 1.0f; // search_radius > max_radius in lb_portrait
  r[N - 4][P19] = 0.0f; r[N - 4][U] = 0.5f; r[N - 4][V] = 0.5f; // tile_width == 0 in ShowBokeh1
  r[N - 3][P21] = 6.0f; r[N - 3][U] = 0.5f; r[N - 3][V] = 0.5f; // radius > max_radius in Kuwahara
  r[N - 2][P21] = 0.0f; r[N - 2][U] = 0.5f; r[N - 2][V] = 0.5f; // fBlurAmount == 0 in ShowBokeh1
  r[N - 1][P5] = 3.0e38f; r[N - 1][P6] = 1.0f; r[N - 1][P10] = 3.0e38f; r[N - 1][P12] = 1.0f; // overflow
  return r;
}

static Out oracle_lb_portrait(const Row &x) {
  F32 s;
  float uo = s.let(x[U]), vo = s.let(x[V]), us = s.let(x[US]), vs = s.let(x[VS]);
  float fMax = s.let(x[P0]), iw = s.let(x[P1]), ih = s.let(x[P2]);
  float deg = s.let(x[P5]), is_p = s.let(x[P6]), hl = s.let(x[P7]);
  std::array<float, 3> gd{s.let(x[P10]), s.let(x[P11]), s.let(x[P12])};
  auto src = h_tex(us, vs);
  for (int c = 0; c < 3; ++c) s.let(src[c]);
  float rad_p = s.let(h_rad_tex(uo, vo)[2]);
  float search_r = (is_p < 0.5f) ? rad_p : fMax;
  if (search_r > float(MAX_RAD)) s.valid = false;

  float dst_a = 0.0f;
  std::array<float, 3> sum_rgb{0.f, 0.f, 0.f}, sum_w{0.f, 0.f, 0.f};
  for (float ly = -search_r; ly <= search_r; ly = s.add(ly, 1.0f)) {
    for (float lx = -search_r; lx <= search_r; lx = s.add(lx, 1.0f)) {
      float cu = s.add(us, s.div(lx, iw)), cv = s.add(vs, s.div(ly, ih));
      float hm = (is_p > 0.5f) ? s.let(h_mask(cu, cv)[0]) : 1.0f;
      if (hm <= 0.0f) continue;
      dst_a = s.add(dst_a, 1.0f);
      float rq = std::fabs(s.let(h_rad_tex(cu, cv)[2]));
      float dis = s.sqrt_nonneg(s.add(s.mul(lx, lx), s.mul(ly, ly)));
      float w = s.add(s.mul(rq, 2.0f), 1.0f);
      float ex = s.let(std::exp(s.mul(s.sub(s.sub(rq, dis), 1.0f), -3.0f)));
      float ss = s.div(0.1f, s.add(0.1f, ex));
      float dis_w = s.div(ss, s.mul(w, w));
      if (dis_w <= 0.0f) continue;
      float klen = s.add(s.mul(rq, 2.0f), 1.0f);
      auto kv = h_kern(s.div(s.sub(rq, lx), klen), s.div(s.sub(rq, ly), klen));
      for (int c = 0; c < 3; ++c) s.let(kv[c]);
      float wt = s.mul(s.mul(s.mul(deg, hm), dis_w), 1.0f);
      auto tap = h_tex(cu, cv);
      for (int c = 0; c < 3; ++c) {
        s.let(tap[c]);
        float wc = s.mul(wt, kv[c]);
        sum_rgb[c] = s.add(sum_rgb[c], s.mul(tap[c], wc));
        sum_w[c] = s.add(sum_w[c], wc);
      }
    }
  }
  std::array<float, 3> dst{src[0], src[1], src[2]};
  for (int c = 0; c < 3; ++c) {
    if (sum_w[c] > 0.0f) dst[c] = s.div(sum_rgb[c], sum_w[c]);
  }
  if (gd[2] > 0.5f) {
    float gns = s.add(gd[0], gd[2]);
    for (int c = 0; c < 3; ++c) dst[c] = s.div(s.mul(gns, dst[c]), s.add(1.0f, s.mul(gd[0], dst[c])));
  }
  if (std::fabs(s.sub(hl, 1.0f)) > 0.0001f) {
    for (int c = 0; c < 3; ++c) dst[c] = s.pow_pos(dst[c], hl);
  }
  float out_a = s.mul(dst_a >= 0.5f ? 1.0f : 0.0f, s.smoothstep(0.0f, 1.0f, rad_p));
  return {{dst[0], dst[1], dst[2], out_a}, s.valid, {false, false, false, false}};
}

static Out oracle_lb_show_bokeh1(const Row &x) {
  F32 s;
  float u = s.let(x[U]), v = s.let(x[V]);
  float vw = s.let(x[P13]), vh = s.let(x[P14]), ox = s.let(x[P15]), oy = s.let(x[P16]);
  float pw = s.let(x[P17]), ph = s.let(x[P18]), pt = s.let(x[P19]);
  float fBlur = s.let(x[P21]), field = s.let(x[P22]);
  float astx = s.let(x[P23]), asty = s.let(x[P24]);
  float ca_r = s.let(x[P25]), focus_pts = s.let(x[P26]), vig = s.let(x[P27]);
  std::array<float, 3> col{0.f, 0.f, 0.f};

  int gx0 = int(s.mul(u, vw)), gy0 = int(s.mul(v, vh));
  if (gx0 > int(ox) && gx0 < int(s.sub(vw, ox)) && gy0 > int(oy) && gy0 < int(s.sub(vh, oy))) {
    int gx = int(s.mul(s.div(s.sub(float(gx0), ox), vw), pw));
    int gy = int(s.mul(s.div(s.sub(float(gy0), oy), vh), ph));
    int tw = int(pt);
    if (tw == 0) {
      s.valid = false;
    } else {
      int lcx = (gx / tw) * tw + tw / 2, lcy = (gy / tw) * tw + tw / 2;
      float gcx = s.sub(s.mul(s.div(float(lcx), pw), 2.0f), 1.0f);
      float gcy = s.sub(s.mul(s.div(float(lcy), ph), 2.0f), 1.0f);
      float dis_c = s.sqrt_nonneg(s.add(s.mul(gcx, gcx), s.mul(gcy, gcy)));
      float lqx = s.sub(s.mul(u, 2.0f), 1.0f), lqy = s.sub(s.mul(v, 2.0f), 1.0f);
      int lx = gx - tw * (gx / tw), ly = gy - tw * (gy / tw);
      float fx = s.div(float(lx), float(tw)), fy = s.div(float(ly), float(tw));
      float focus = focus_pts;
      if (field > 0.0f) {
        float dis = s.clamp01(s.sub(0.7071f, s.mul(dis_c, 0.5f)));
        focus = s.mul(focus, s.sub(1.0f, s.mul(s.mul(field, dis), dis)));
      }
      fx = s.sub(s.mul(fx, 2.0f), 1.0f);
      fy = s.sub(s.mul(fy, 2.0f), 1.0f);
      float fx01 = fx, fy01 = fy;
      if (astx > 0.0f || asty > 0.0f) {
        float ax = s.sub(float(gx), s.div(pw, 2.0f)), ay = s.sub(float(gy), s.div(ph, 2.0f));
        float ys = s.div(ay, std::fabs(ay));
        auto rA = s.norm3({s.mul(-1.0f, ys), s.mul(s.div(ax, ay), ys), 0.0f});
        auto dA = s.norm3({ax, ay, 0.0f});
        float nxs = s.div(ax, pw), nys = s.div(ay, ph);
        float dist_a = s.sqrt_nonneg(s.add(s.mul(nxs, nxs), s.mul(nys, nys)));
        float rT = s.mul(3.1415926f, astx), dT = s.mul(3.1415926f, asty);
        auto rotA = s.norm3({s.add(s.mul(rA[0], rT), s.mul(dA[0], dT)),
                             s.add(s.mul(rA[1], rT), s.mul(dA[1], dT)),
                             s.add(s.mul(rA[2], rT), s.mul(dA[2], dT))});
        float ang = s.mul(std::min(s.add(rT, dT), 3.1415926f), dist_a);
        auto uA = s.norm3(rotA);
        float ct = s.let(std::cos(ang)), st = s.let(std::sin(ang)), ci = s.sub(1.0f, ct);
        float r00 = s.add(ct, s.mul(s.mul(uA[0], uA[0]), ci));
        float r10 = s.add(s.mul(s.mul(uA[1], uA[0]), ci), s.mul(uA[2], st));
        float r01 = s.sub(s.mul(s.mul(uA[0], uA[1]), ci), s.mul(uA[2], st));
        float r11 = s.add(ct, s.mul(s.mul(uA[1], uA[1]), ci));
        float rx = s.add(s.mul(r00, fx), s.mul(r01, fy));
        float ry = s.add(s.mul(r10, fx), s.mul(r11, fy));
        fx = s.sub(s.mul(2.0f, fx), rx);
        fy = s.sub(s.mul(2.0f, fy), ry);
      }
      fx = s.div(fx, fBlur);
      fy = s.div(fy, fBlur);
      // fTiltShift = (0.2, 0.8, 0.0, 1.0) in run()
      float tsx = 0.2f, tsy = 0.8f;
      fx = s.mul(fx, s.add(s.mul(std::fabs(lqx), tsx), tsy));
      if (ca_r != 0.0f) {
        float ca_g = 0.2f, ca_b = -0.1f, ca_a = 0.1f, caf_x = 0.3f, caf_y = 0.0f;
        float ib = focus >= 0.0f ? 1.0f : 0.0f;
        float fr0 = s.add(focus, s.mul(ca_r, s.add(1.0f, s.mul(caf_x, s.sub(1.0f, ib)))));
        float fr = std::fabs(s.mul(fr0, s.add(1.0f, s.mul(s.mul(std::fabs(fr0), ca_g), ib))));
        float fg = std::fabs(focus);
        float fb0 = s.add(focus, ca_b);
        float fb = std::fabs(s.mul(fb0, s.add(1.0f, s.mul(s.mul(std::fabs(fb0), ca_a), ib))));
        float fm = std::max(fr, std::max(fg, fb));
        if (fm > 1.0f) { fr = s.div(fr, fm); fg = s.div(fg, fm); fb = s.div(fb, fm); }
        if (focus < 0.0f && caf_y < 0.5f) std::swap(fr, fb);
        auto tr = h_tex(s.mul(s.add(s.div(fx, fr), 1.0f), 0.5f), s.mul(s.add(s.div(fy, fr), 1.0f), 0.5f));
        auto tg = h_tex(s.mul(s.add(s.div(fx, fg), 1.0f), 0.5f), s.mul(s.add(s.div(fy, fg), 1.0f), 0.5f));
        auto tb = h_tex(s.mul(s.add(s.div(fx, fb), 1.0f), 0.5f), s.mul(s.add(s.div(fy, fb), 1.0f), 0.5f));
        col[0] = s.let(tr[0]); col[1] = s.let(tg[1]); col[2] = s.let(tb[2]);
      } else {
        float af = std::fabs(focus);
        auto t = h_tex(s.mul(s.add(s.div(fx, af), 1.0f), 0.5f), s.mul(s.add(s.div(fy, af), 1.0f), 0.5f));
        for (int c = 0; c < 3; ++c) col[c] = s.let(t[c]);
      }
      float wt = 1.0f;
      if (vig > 0.0f) {
        float vx = s.mul(s.mul(lqx, vig), 1.414f), vy = s.mul(s.mul(lqy, vig), 1.414f);
        float dvx = s.sub(vx, fx01), dvy = s.sub(vy, fy01);
        float vd = s.clamp01(s.sqrt_nonneg(s.add(s.mul(dvx, dvx), s.mul(dvy, dvy))));
        wt = s.mul(wt, s.sub(1.0f, s.smoothstep(1.414f - 0.4f, 1.414f, vd)));
      }
      for (int c = 0; c < 3; ++c) col[c] = s.mul(col[c], wt);
    }
  }
  return {{col[0], col[1], col[2], 1.0f}, s.valid, {false, false, false, true}};
}

static Out oracle_kuwahara_gen(const Row &x) {
  F32 s;
  float u = s.let(x[U]), v = s.let(x[V]);
  float tx = s.div(1.0f, 64.0f), ty = s.div(1.0f, 64.0f);
  float ur = s.let(x[P21]), ush = 10.0f;
  int rad = std::min(12, std::max(1, int(s.add(ur, 0.5f))));
  if (rad > MAX_RAD) s.valid = false;
  float fr = float(rad), sigma2 = s.mul(s.mul(fr, fr), 0.25f);
  std::array<std::array<float, 3>, 8> m{}, sq{};
  std::array<float, 8> wsum{};
  for (int j = -MAX_RAD; j <= MAX_RAD; ++j) {
    for (int i = -MAX_RAD; i <= MAX_RAD; ++i) {
      if (j < -rad || j > rad || i < -rad || i > rad) continue;
      float r2 = float(i * i + j * j);
      if (r2 > s.mul(fr, fr)) continue;
      auto tc = h_tex(s.add(u, s.mul(float(i), tx)), s.add(v, s.mul(float(j), ty)));
      for (int c = 0; c < 3; ++c) s.let(tc[c]);
      float w = s.let(std::exp(s.div(-r2, s.mul(2.0f, sigma2))));
      float ang = s.let(std::atan2(float(j), float(i)));
      if (ang < 0.0f) ang = s.add(ang, 6.2831853f);
      int sec = int(std::floor(s.div(ang, 0.7853982f)));
      if (sec >= 8) sec = 7;
      for (int c = 0; c < 3; ++c) {
        m[sec][c] = s.add(m[sec][c], s.mul(tc[c], w));
        sq[sec][c] = s.add(sq[sec][c], s.mul(s.mul(tc[c], tc[c]), w));
      }
      wsum[sec] = s.add(wsum[sec], w);
    }
  }
  std::array<float, 3> res{0.f, 0.f, 0.f};
  float wacc = 0.0f;
  for (int k = 0; k < 8; ++k) {
    if (wsum[k] <= 0.0f) continue;
    std::array<float, 3> mean{}, var{};
    for (int c = 0; c < 3; ++c) {
      mean[c] = s.div(m[k][c], wsum[k]);
      var[c] = std::max(s.sub(s.div(sq[k][c], wsum[k]), s.mul(mean[c], mean[c])), 0.0f);
    }
    float st = s.sqrt_nonneg(s.add(s.add(var[0], var[1]), var[2]));
    float wk = s.div(1.0f, s.add(1.0f, s.pow_pos(st, ush)));
    for (int c = 0; c < 3; ++c) res[c] = s.add(res[c], s.mul(mean[c], wk));
    wacc = s.add(wacc, wk);
  }
  auto cen = h_tex(u, v);
  for (int c = 0; c < 4; ++c) s.let(cen[c]);
  if (wacc > 0.0f) {
    for (int c = 0; c < 3; ++c) res[c] = s.div(res[c], wacc);
  } else {
    res = {cen[0], cen[1], cen[2]};
  }
  return {{res[0], res[1], res[2], cen[3]}, s.valid, {false, false, false, true}};
}

static Out oracle_kuwahara_anis(const Row &x) {
  F32 s;
  float u = s.let(x[U]), v = s.let(x[V]);
  float tx = s.div(1.0f, 64.0f), ty = s.div(1.0f, 64.0f);
  float ur = s.let(x[P21]), ush = 10.0f, ualpha = 1.0f;
  auto ten = h_tensor(u, v);
  for (int c = 0; c < 3; ++c) s.let(ten[c]);
  float E = ten[0], F = s.sub(s.mul(ten[1], 2.0f), 1.0f), G = ten[2];
  float th = s.mul(s.add(E, G), 0.5f);
  float disc = s.sqrt_nonneg(std::max(s.sub(s.mul(th, th), s.sub(s.mul(E, G), s.mul(F, F))), 0.0f));
  float l1 = s.add(th, disc), l2 = s.sub(th, disc);
  float ga = s.mul(0.5f, s.let(std::atan2(s.mul(2.0f, F), s.sub(E, G))));
  float ea = s.add(ga, 1.5707963f);
  float A = (s.add(l1, l2) > 1e-6f) ? s.div(s.sub(l1, l2), s.add(l1, l2)) : 0.0f;
  float alpha = std::max(ualpha, 1e-3f);
  float aAx = s.div(alpha, s.add(alpha, A)), bAx = s.div(s.add(alpha, A), alpha);
  float ce = s.let(std::cos(ea)), se = s.let(std::sin(ea));
  float ex = ce, ey = se, gx = -se, gy = ce;

  int rad = std::min(12, std::max(1, int(s.add(ur, 0.5f))));
  if (rad > MAX_RAD) s.valid = false;
  float fr = float(rad), sigma2 = s.mul(s.mul(fr, fr), 0.25f);
  std::array<std::array<float, 3>, 8> m{}, s2{};
  std::array<float, 8> wsum{};
  for (int j = -MAX_RAD; j <= MAX_RAD; ++j) {
    for (int i = -MAX_RAD; i <= MAX_RAD; ++i) {
      if (j < -rad || j > rad || i < -rad || i > rad) continue;
      float r2 = float(i * i + j * j);
      if (r2 > s.mul(fr, fr)) continue;
      float ang = s.let(std::atan2(float(j), float(i)));
      if (ang < 0.0f) ang = s.add(ang, 6.2831853f);
      int sec = int(std::floor(s.div(ang, 0.7853982f)));
      if (sec >= 8) sec = 7;
      float ox = s.add(s.mul(s.mul(float(i), bAx), ex), s.mul(s.mul(float(j), aAx), gx));
      float oy = s.add(s.mul(s.mul(float(i), bAx), ey), s.mul(s.mul(float(j), aAx), gy));
      auto tc = h_tex(s.add(u, s.mul(ox, tx)), s.add(v, s.mul(oy, ty)));
      for (int c = 0; c < 3; ++c) s.let(tc[c]);
      float w = s.let(std::exp(s.div(-r2, s.mul(2.0f, sigma2))));
      for (int c = 0; c < 3; ++c) {
        m[sec][c] = s.add(m[sec][c], s.mul(tc[c], w));
        s2[sec][c] = s.add(s2[sec][c], s.mul(s.mul(tc[c], tc[c]), w));
      }
      wsum[sec] = s.add(wsum[sec], w);
    }
  }
  std::array<float, 3> res{0.f, 0.f, 0.f};
  float wacc = 0.0f;
  for (int k = 0; k < 8; ++k) {
    if (wsum[k] <= 0.0f) continue;
    std::array<float, 3> mean{}, var{};
    for (int c = 0; c < 3; ++c) {
      mean[c] = s.div(m[k][c], wsum[k]);
      var[c] = std::max(s.sub(s.div(s2[k][c], wsum[k]), s.mul(mean[c], mean[c])), 0.0f);
    }
    float st = s.sqrt_nonneg(s.add(s.add(var[0], var[1]), var[2]));
    float wk = s.div(1.0f, s.add(1.0f, s.pow_pos(st, ush)));
    for (int c = 0; c < 3; ++c) res[c] = s.add(res[c], s.mul(mean[c], wk));
    wacc = s.add(wacc, wk);
  }
  auto cen = h_tex(u, v);
  for (int c = 0; c < 4; ++c) s.let(cen[c]);
  if (wacc > 0.0f) {
    for (int c = 0; c < 3; ++c) res[c] = s.div(res[c], wacc);
  } else {
    res = {cen[0], cen[1], cen[2]};
  }
  return {{res[0], res[1], res[2], cen[3]}, s.valid, {false, false, false, true}};
}

static void check_api_rejections() {
  lpk::Sampler dummy = [](Expr u, Expr) -> lpk::RGBA { return {u, Expr(0.f), Expr(0.f), Expr(1.f)}; };
  lpk::UVExpr uv{Expr(0.5f), Expr(0.5f)};
  lpk::Vec3 v3{Expr(0.f), Expr(0.f), Expr(0.f)};
  lpk::Vec4 v4{Expr(64.f), Expr(64.f), Expr(1.f), Expr(1.f)};
  bool threw = false;
  try {
    lpk::lb_portrait(dummy, dummy, dummy, lpk::Sampler{}, uv, uv, Expr(1.f), v4, Expr(1.f), Expr(0.f), Expr(1.f), Expr(1.f), Expr(1.f), v3, v4, MAX_RAD);
  } catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing s_hp_mask_tex must throw");
  threw = false;
  try {
    lpk::kuwahara_generalized(dummy, uv, uv, Expr(1.f), Expr(8.f), 0);
  } catch (const std::invalid_argument &) { threw = true; }
  need(threw, "max_radius < 1 must throw");
  threw = false;
  try {
    lpk::kuwahara_anisotropic(dummy, dummy, uv, uv, Expr(1.f), Expr(8.f), Expr(1.f), 7);
  } catch (const std::invalid_argument &) { threw = true; }
  need(threw, "max_radius > 6 must throw");
  threw = false;
  try {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    lpk::lb_show_bokeh1(dummy, {vec, Expr(0.f)}, v4, v4, Expr(1.f), Expr(0.f), uv, v4, uv, Expr(0.f), Expr(0.5f), v4);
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
  Expr pnan = std::numeric_limits<float>::quiet_NaN();

  auto tex_rgb = [&](Expr u, Expr v) -> lpk::RGBA {
    Expr cu = clamp(u, 0.0f, 1.0f), cv = clamp(v, 0.0f, 1.0f);
    Expr cuv = clamp(strict_float(strict_float(u + v) * 0.5f), 0.0f, 1.0f);
    return {clamp(strict_float(0.15f + strict_float(0.7f * cu)), 0.0f, 1.0f),
            clamp(strict_float(0.2f + strict_float(0.6f * cv)), 0.0f, 1.0f),
            clamp(strict_float(0.1f + strict_float(0.8f * cuv)), 0.0f, 1.0f),
            strict_float(0.25f + strict_float(0.5f * cu))};
  };
  auto tex_rad = [&](Expr u, Expr v) -> lpk::RGBA {
    return {pnan, pnan, 1.0f + 2.0f * clamp(0.5f * (u + v), 0.0f, 1.0f), pnan};
  };
  auto tex_kern = [&](Expr u, Expr v) -> lpk::RGBA {
    Expr k0 = max(0.05f, 1.0f - abs(u - 0.5f));
    Expr k1 = max(0.05f, 1.0f - abs(v - 0.5f));
    return {k0, k1, 0.5f * (k0 + k1), pnan};
  };
  auto tex_mask = [&](Expr u, Expr v) -> lpk::RGBA {
    return {select(u + v > 0.4f, 0.8f, 0.0f), pnan, pnan, pnan};
  };
  auto tex_tensor = [&](Expr u, Expr v) -> lpk::RGBA {
    Expr iso = (u > 0.78f) && (v > 0.78f);
    Expr E = select(iso, 0.0f, 0.2f + 0.6f * clamp(u, 0.0f, 1.0f));
    Expr Fe = select(iso, 0.5f, 0.25f + 0.5f * clamp(v, 0.0f, 1.0f));
    Expr G = select(iso, 0.0f, 0.15f + 0.5f * clamp(1.0f - u, 0.0f, 1.0f));
    return {E, Fe, G, pnan};
  };

  lpk::Result res;
  if (which == 0) {
    res = lpk::lb_portrait(tex_rgb, tex_rad, tex_kern, tex_mask,
                           {rd(U), rd(V)}, {rd(US), rd(VS)},
                           rd(P0), {rd(P1), rd(P2), rd(P3), rd(P4)},
                           rd(P5), rd(P6), rd(P7), rd(P8), rd(P9),
                           {rd(P10), rd(P11), rd(P12)},
                           {pnan, pnan, pnan, pnan}, MAX_RAD);
  } else if (which == 1) {
    res = lpk::lb_show_bokeh1(tex_rgb, {rd(U), rd(V)},
                              {rd(P13), rd(P14), rd(P15), rd(P16)},
                              {rd(P17), rd(P18), rd(P19), rd(P20)},
                              rd(P21), rd(P22), {rd(P23), rd(P24)},
                              {rd(P25), Expr(0.2f), Expr(-0.1f), Expr(0.1f)},
                              {Expr(0.3f), Expr(0.0f)}, rd(P27), rd(P26),
                              {Expr(0.2f), Expr(0.8f), Expr(0.0f), Expr(1.0f)});
  } else if (which == 2) {
    res = lpk::kuwahara_generalized(tex_rgb, {rd(U), rd(V)},
                                    {Expr(1.0f / 64.0f), Expr(1.0f / 64.0f)},
                                    rd(P21), Expr(10.0f), MAX_RAD);
  } else {
    res = lpk::kuwahara_anisotropic(tex_rgb, tex_tensor, {rd(U), rd(V)},
                                    {Expr(1.0f / 64.0f), Expr(1.0f / 64.0f)},
                                    rd(P21), Expr(10.0f), Expr(1.0f), MAX_RAD);
  }

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  Func out("lensblur_portrait_kuwahara_runtime");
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
      "lb_portrait", "lb_show_bokeh1", "kuwahara_generalized", "kuwahara_anisotropic"};
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = (which == 0) ? oracle_lb_portrait(input[n])
          : (which == 1) ? oracle_lb_show_bokeh1(input[n])
          : (which == 2) ? oracle_kuwahara_gen(input[n])
                         : oracle_kuwahara_anis(input[n]);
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
