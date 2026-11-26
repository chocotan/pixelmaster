#include "../generator/graph/paint_mask_geometry_consumers.h"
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
namespace pmg = pixelmaster::graph::paint_mask_geometry_consumers;
namespace ur = pixelmaster::graph::uv_rounding;
constexpr int N = 4129, B = 33;
constexpr float TOL = 5e-5f;
static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static void need(bool b, const std::string &s) { if (!b) throw std::runtime_error(s); }

static Expr r_add(Expr a, Expr b) { return ur::f32(ur::wide(a) + ur::wide(b)); }
static Expr r_sub(Expr a, Expr b) { return ur::f32(ur::wide(a) - ur::wide(b)); }
static Expr r_mul(Expr a, Expr b) { return ur::f32(ur::wide(a) * ur::wide(b)); }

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
  float absf(float x) { return std::fabs(use(x)); }
  float clampf(float x, float lo, float hi) { float ux = use(x); return ux < lo ? lo : (ux > hi ? hi : ux); }
  float sqrtf_pos(float x) {
    float ux = use(x);
    if (!valid || ux < 0.f) { valid = false; return 0.f; }
    volatile float r = std::sqrt(ux);
    return use(r);
  }
  float acosf_op(float x) {
    float ux = use(x);
    if (!valid || ux < -1.f || ux > 1.f) { valid = false; return 0.f; }
    volatile float r = std::acos(ux);
    return use(r);
  }
  float cosf_op(float x) { float ux = use(x); if (!valid) return 0.f; volatile float r = std::cos(ux); return use(r); }
  float sinf_op(float x) { float ux = use(x); if (!valid) return 0.f; volatile float r = std::sin(ux); return use(r); }
  float pow_pos(float b, float e) {
    float ub = use(b), ue = use(e);
    if (!valid || !(ub > 0.f || (ub == 0.f && ue > 0.f))) { valid = false; return 0.f; }
    volatile float r = std::pow(ub, ue);
    return use(r);
  }
  float mix(float a, float b, float t) { return add(mul(a, sub(1.f, t)), mul(b, t)); }
  float smoothstep(float e0, float e1, float x) {
    float t = clampf(div(sub(x, e0), sub(e1, e0)), 0.f, 1.f);
    return mul(mul(t, t), sub(3.f, mul(2.f, t)));
  }
};

enum : int { U = 0, V = 1, P0 = 2, P1 = 3, P2 = 4, P3 = 5, P4 = 6, P5 = 7, I0 = 8, I1 = 9, W = 10 };
using Row = std::array<float, W>;
struct Out { std::array<float, 4> rgba{}; bool valid = true; std::array<bool, 4> exact{}; };

static std::array<float, 4> sample_bg(F32 &f, float u, float v) {
  float cu = f.clampf(u, 0.f, 1.f), cv = f.clampf(v, 0.f, 1.f);
  return {
    f.add(f.mul(cu, 0.45f), 0.2f),
    f.add(f.mul(cv, 0.45f), 0.25f),
    f.add(f.mul(f.add(cu, cv), 0.2f), 0.2f),
    f.add(f.mul(cu, 0.3f), 0.5f)
  };
}
static std::array<float, 4> sample_last(F32 &f, float u, float v) {
  float cu = f.clampf(u, 0.f, 1.f), cv = f.clampf(v, 0.f, 1.f);
  return {f.mul(cu, 0.9f), f.mul(cv, 0.8f), 0.f, 1.f};
}

static Out oracle_ai_lens(const Row &r, pmg::AILensBlurMode mode) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float lf = f.use(r[P0]), rf = f.use(r[P1]), alpha = f.use(r[P2]);
  auto tc = sample_bg(f, u, v), lc = sample_last(f, u, v);
  float tR = tc[0], lR = lc[0];
  Out o;
  if (mode == pmg::AILensBlurMode::Default) {
    o.rgba = {0.f, 0.f, 0.f, 1.f}; o.exact = {true, true, true, true}; o.valid = f.valid;
    return o;
  }
  float t2 = f.div(f.add(lf, rf), 2.f);
  if (mode == pmg::AILensBlurMode::Add) {
    float tp = f.mul(alpha, tR), omr = f.sub(1.f, rf);
    float pt = 0.f;
    if (f.valid && tp >= 0.5f) pt = f.pow_pos(f.mul(f.sub(tp, 0.5f), f.div(1.f, 0.5f)), 3.f);
    float br_lf = (tp >= 0.5f) ? f.sub(lf, f.mul(pt, lf)) : f.sub(lR, f.mul(f.div(tp, 0.5f), f.sub(lR, lf)));
    float br_rf = (tp >= 0.5f) ? f.add(rf, f.mul(pt, omr)) : f.add(lR, f.mul(f.div(tp, 0.5f), f.sub(rf, lR)));
    float gt_b = (f.sub(lf, omr) > 0.1f) ? br_lf : ((lR < rf) ? br_rf : f.add(lR, f.mul(tp, f.sub(1.f, lR))));
    float le_b = (f.sub(omr, lf) > 0.1f) ? br_rf : ((lR > lf) ? br_lf : f.sub(lR, f.mul(tp, lR)));
    float rr = (lR > t2) ? gt_b : le_b;
    o.rgba = {(tp > 0.f) ? rr : lR, f.maxf(lc[1], tp), 0.f, 1.f};
    o.exact[2] = o.exact[3] = true;
    o.valid = f.valid;
    return o;
  }
  if (mode == pmg::AILensBlurMode::Sub) {
    float tp = f.mul(alpha, tR);
    float omp = 1.f;
    if (f.valid && tp < 0.9f) omp = f.sub(1.f, f.pow_pos(f.sub(1.f, f.div(tp, 0.9f)), 6.f));
    float gt_b = (tp >= 0.9f) ? f.sub(rf, f.mul(f.mul(f.sub(tp, 0.9f), 10.f), f.sub(rf, t2))) : f.sub(lR, f.mul(omp, f.sub(lR, rf)));
    float le_b = (tp >= 0.9f) ? f.add(lf, f.mul(f.mul(f.sub(tp, 0.9f), 10.f), f.sub(t2, lf))) : f.add(lR, f.mul(omp, f.sub(lf, lR)));
    float rr = (lR > t2) ? gt_b : le_b;
    o.rgba = {(tp > 0.f) ? rr : lR, f.maxf(lc[1], tp), 0.f, 1.f};
    o.exact[2] = o.exact[3] = true;
    o.valid = f.valid;
    return o;
  }
  float trm = f.add(0.60f, f.mul(0.06f, alpha));
  float tm = f.minf(1.f, f.mul(lR, f.sub(2.f, lR)));
  float sgb = f.sub(0.25f, f.mul(tm, 0.05f));
  float lrgb[3] = {trm, f.mul(tc[1], sgb), f.mul(tc[2], sgb)};
  if (lR > 0.f) {
    for (int k = 0; k < 3; ++k) o.rgba[k] = f.mix(tc[k], lrgb[k], tm);
    o.rgba[3] = 1.f; o.exact[3] = true;
  } else {
    o.rgba = tc; o.exact = {true, true, true, true};
  }
  o.valid = f.valid;
  return o;
}

static Out oracle_smart_select(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  auto bg = sample_bg(f, u, v);
  int flags = int(r[I0]), rk = int(r[I1]);
  bool bInv = (flags & 1) != 0, bHover = (flags & 2) != 0, bWarp = (flags & 4) != 0;
  bool bShow = (flags & 8) != 0, bAdd = (flags & 16) != 0, bDraw = (flags & 32) != 0;
  float wu = u, wv = v;
  if (bWarp) {
    wu = f.add(u, f.mul(f.sub(f.clampf(u, 0.f, 1.f), 0.5f), 0.05f));
    wv = f.add(v, f.mul(f.sub(f.clampf(v, 0.f, 1.f), 0.5f), 0.05f));
  }
  float mval = bShow ? f.mul(f.clampf(wu, 0.f, 1.f), 0.8f) : 0.f;
  float hval = bHover ? f.mul(f.clampf(wv, 0.f, 1.f), 0.7f) : 0.f;
  Out o;
  o.rgba = bg;
  if (rk == 0) {
    float cm[4]{1.f, 0.f, 0.f, 1.f};
    float ca = f.mul(mval, 0.53f);
    if (hval > 0.f) {
      if (bAdd != bDraw) {
        float wb = hval, wr = f.mul(mval, f.sub(1.f, hval)), wt = f.add(hval, wr);
        if (wt > 0.001f) {
          cm[0] = f.div(f.add(f.mul(0.0235f, wb), f.mul(1.f, wr)), wt);
          cm[1] = f.div(f.mul(0.4275f, wb), wt);
          cm[2] = f.div(f.mul(0.8314f, wb), wt);
        }
        ca = f.mix(ca, 0.45f, hval);
      } else {
        ca = (mval > 0.f) ? f.minf(f.add(ca, f.mul(hval, 0.25f)), 0.70f) : f.mul(hval, 0.25f);
      }
    }
    for (int c = 0; c < 4; ++c) o.rgba[c] = f.mix(bg[c], cm[c], ca);
  } else if (rk == 1) {
    float cm[4]{1.f, 0.f, 0.f, 1.f};
    float ca = 0.f;
    if (hval > 0.f) {
      if (bAdd != bDraw) { cm[0] = 0.0235f; cm[1] = 0.4275f; cm[2] = 0.8314f; ca = f.mul(hval, 0.45f); }
      else { ca = (mval > 0.f) ? f.mix(f.mul(hval, 0.25f), f.mul(hval, 0.53f), mval) : f.mul(hval, 0.25f); }
    }
    for (int c = 0; c < 4; ++c) o.rgba[c] = f.mix(bg[c], cm[c], ca);
  } else if (rk == 2) {
    float dw = f.mul(f.clampf(wu, 0.f, 1.f), 0.6f);
    if (bInv) dw = f.sub(1.f, dw);
    if (hval > 0.f) dw = bDraw ? f.minf(1.f, f.add(dw, hval)) : f.maxf(0.f, f.sub(dw, hval));
    float ca = bAdd ? f.minf(0.53f, f.mul(f.add(mval, dw), 0.53f)) : f.maxf(0.f, f.mul(f.sub(mval, dw), 0.53f));
    float cm[4]{1.f, 0.f, 0.f, 1.f};
    for (int c = 0; c < 4; ++c) o.rgba[c] = f.mix(bg[c], cm[c], ca);
  } else if (rk == 3) {
    float ca = bHover ? f.mul(hval, 0.53f) : f.mul(mval, 0.53f);
    float cm[4]{1.f, 0.f, 0.f, 1.f};
    for (int c = 0; c < 4; ++c) o.rgba[c] = f.mix(bg[c], cm[c], ca);
  } else {
    o.exact = {true, true, true, true};
  }
  o.valid = f.valid;
  return o;
}

static float sd_ellipse_oracle(F32 &f, float px0, float py0, float abx0, float aby0) {
  if (f.absf(f.sub(abx0, aby0)) < 0.00001f)
    return f.sub(f.sqrtf_pos(f.add(f.mul(px0, px0), f.mul(py0, py0))), abx0);
  float px = f.absf(px0), py = f.absf(py0), abx = abx0, aby = aby0;
  if (px > py) { std::swap(px, py); std::swap(abx, aby); }
  float l = f.sub(f.mul(aby, aby), f.mul(abx, abx));
  float m = f.div(f.mul(abx, px), l), n = f.div(f.mul(aby, py), l);
  float m2 = f.mul(m, m), n2 = f.mul(n, n);
  float c = f.mul(f.sub(f.add(m2, n2), 1.f), 0.3333333333f);
  float c3 = f.mul(f.mul(c, c), c);
  float d = f.add(c3, f.mul(m2, n2)), q = f.add(d, f.mul(m2, n2)), g = f.add(m, f.mul(m, n2));
  float co = 0.f;
  if (f.valid) {
    if (d < 0.f) {
      float h = f.mul(f.acosf_op(f.minf(f.div(q, c3), 1.f)), 0.3333333333f);
      float s = f.add(f.cosf_op(h), 2.f), t = f.mul(f.sinf_op(h), 1.732051f);
      float rx = f.sqrtf_pos(f.sub(m2, f.mul(c, f.add(s, t))));
      float ry = f.sqrtf_pos(f.sub(m2, f.mul(c, f.sub(s, t))));
      float sl = (l > 0.f) ? 1.f : ((l < 0.f) ? -1.f : 0.f);
      co = f.add(f.add(ry, f.mul(sl, rx)), f.div(f.absf(g), f.mul(rx, ry)));
    } else {
      float h = f.mul(f.mul(2.f, m), f.mul(n, f.sqrtf_pos(d)));
      float qph = f.add(q, h), qmh = f.sub(q, h);
      float s = f.mul(qph < 0.f ? -1.f : 1.f, f.pow_pos(f.absf(qph), 0.3333333333f));
      float t = f.mul(qmh < 0.f ? -1.f : 1.f, f.pow_pos(f.absf(qmh), 0.3333333333f));
      float rx = f.add(f.sub(-f.add(s, t), f.mul(c, 4.f)), f.mul(2.f, m2));
      float ry = f.mul(f.sub(s, t), f.use(std::sqrt(3.f)));
      float rm = f.sqrtf_pos(f.add(f.mul(rx, rx), f.mul(ry, ry)));
      co = f.add(f.div(ry, f.sqrtf_pos(f.sub(rm, rx))), f.div(f.mul(2.f, g), rm));
    }
  }
  co = f.mul(f.sub(co, m), 0.5f);
  float si = f.sqrtf_pos(f.maxf(f.sub(1.f, f.mul(co, co)), 0.f));
  float rx_f = f.mul(abx, co), ry_f = f.mul(aby, si);
  float dx = f.sub(rx_f, px), dy = f.sub(ry_f, py);
  return f.mul(f.sqrtf_pos(f.add(f.mul(dx, dx), f.mul(dy, dy))), (f.sub(py, ry_f) < 0.f) ? -1.f : 1.f);
}

static Out oracle_mask_geom(const Row &r, int gtype) {
  F32 f;
  float fc0 = f.use(r[U]), fc1 = f.use(r[V]);
  float rx = f.use(r[P0]), ry = f.use(r[P1]), x1 = f.use(r[P2]), y1 = f.use(r[P3]), x2 = f.use(r[P4]), y2 = f.use(r[P5]);
  int inv = int(r[I0]) & 1;
  float asp = f.div(rx, ry);
  float col = 0.f;
  if (gtype == 0) {
    float ux0 = f.sub(f.mul(f.sub(f.mul(fc0, 2.f), 1.f), asp), 0.05f);
    float uy0 = f.sub(f.sub(f.mul(fc1, 2.f), 1.f), -0.05f);
    float ux = f.add(f.mul(0.8f, ux0), f.mul(-0.6f, uy0));
    float uy = f.add(f.mul(0.6f, ux0), f.mul(0.8f, uy0));
    float sc = f.sub(2.f, f.div(x1, x2));
    float ra2x = f.minf(f.mul(x2, sc), f.mul(x2, 1.5f));
    float ra2y = f.minf(f.mul(y2, sc), f.mul(y2, 1.5f));
    float di = sd_ellipse_oracle(f, ux, uy, x1, y1);
    float dout = sd_ellipse_oracle(f, ux, uy, ra2x, ra2y);
    if (f.valid) {
      if (di < 0.f) col = 1.f;
      else if (dout < 0.f) col = f.sub(1.f, f.smoothstep(0.f, 1.f, f.div(di, f.sub(di, dout))));
    }
  } else {
    float ux0 = f.mul(f.sub(f.mul(fc0, 2.f), 1.f), asp);
    float uy0 = f.sub(f.mul(fc1, 2.f), 1.f);
    float ux = f.add(f.mul(0.8f, ux0), f.mul(-0.6f, uy0));
    float uy = f.add(f.mul(0.6f, ux0), f.mul(0.8f, uy0));
    float gvx = f.sub(0.6f, -0.5f), gvy = f.sub(0.5f, -0.4f);
    float t = f.div(f.add(f.mul(f.sub(ux, -0.5f), gvx), f.mul(f.sub(uy, -0.4f), gvy)), f.add(f.mul(gvx, gvx), f.mul(gvy, gvy)));
    float prop = f.clampf(t, 0.f, 1.f);
    float tei = f.pow_pos(prop, f.mul(0.5f, 3.f)), teo = f.pow_pos(prop, f.mul(0.4f, 3.f));
    float mt = f.mix(tei, teo, prop);
    float ss = f.mul(f.mul(mt, mt), f.sub(3.f, f.mul(2.f, mt)));
    col = f.mix(1.f, 0.f, ss);
  }
  float oc = (inv == 0) ? col : f.sub(1.f, col);
  Out o;
  o.rgba = {oc, oc, oc, 1.f};
  o.exact[3] = true;
  if (gtype == 0 && f.valid) {
    // Check if inside inner or outside outer for exact 0/1? Leave arithmetic tolerance for sd_ellipse boundary.
  }
  o.valid = f.valid;
  return o;
}

static Out oracle_mask_geom_v2(const Row &r, int gtype, const std::array<int, 25> &eu, const std::array<int, 25> &el,
                               const std::array<int, 20> &lin, const std::array<int, 24> &cu, const std::array<int, 24> &cl) {
  F32 f;
  float fc0 = f.use(r[U]), fc1 = f.use(r[V]);
  float rx = f.use(r[P0]), ry = f.use(r[P1]), ef = f.use(r[P2]), x2 = f.use(r[P3]), y2 = f.use(r[P4]), cw = f.use(r[P5]);
  int inv = int(r[I0]) & 1;
  float asp = f.div(rx, ry);
  constexpr float kOne = 0.003921568627451f;
  float out_c = 0.f;
  if (gtype == 0) {
    float ux0 = f.sub(f.mul(f.sub(f.mul(fc0, 2.f), 1.f), asp), 0.05f);
    float uy0 = f.sub(f.sub(f.mul(fc1, 2.f), 1.f), -0.05f);
    float ux = f.add(f.mul(0.8f, ux0), f.mul(-0.6f, uy0));
    float uy = f.add(f.mul(0.6f, ux0), f.mul(0.8f, uy0));
    float esc = f.mix(1.035f, 1.0555f, f.mul(f.sub(ef, 0.05f), 25.f));
    float fwe = f.mul(f.sub(f.mul(ef, 100.f), 5.f), 0.25f);
    float ra1x = f.mul(x2, esc), ra1y = f.mul(y2, esc);
    float xs = f.div(ux, ra1x), ys = f.div(uy, ra1y);
    float sdf = f.sub(1.f, f.sqrtf_pos(f.add(f.mul(xs, xs), f.mul(ys, ys))));
    float dp = f.sub(1.f, sdf);
    int ldp = 0, udp = 0; float mw = 1.f;
    if (dp <= 0.85f) {
      ldp = int(f.mul(dp, 1000.f)) / 50 * 50; udp = std::min(850, ldp + 50);
      mw = f.sub(f.mul(20.f, dp), float((ldp * 2) / 100));
    } else if (dp <= 0.975f) {
      ldp = int(f.mul(dp, 1000.f)) / 25 * 25; udp = std::min(975, ldp + 25);
      mw = f.mul(f.sub(dp, f.div(float(ldp), 1000.f)), 40.f);
    } else if (dp <= 0.985f) {
      ldp = 975; udp = 985; mw = f.mul(f.sub(dp, 0.975f), 100.f);
    } else {
      ldp = 985; udp = 1000; mw = f.mul(f.sub(dp, 0.985f), 66.666666667f);
    }
    auto gpx = [&](int dpi, bool up) {
      int idx = (dpi <= 850) ? (dpi / 50) : ((dpi <= 975) ? ((dpi - 875) / 25 + 18) : ((dpi == 985) ? 23 : 24));
      idx = std::min(std::max(idx, 0), 24);
      return f.mul(float(up ? eu[idx] : el[idx]), kOne);
    };
    float pv1 = f.mix(gpx(ldp, false), gpx(ldp, true), fwe);
    float pv2 = f.mix(gpx(udp, false), gpx(udp, true), fwe);
    float col0 = (sdf >= 0.f) ? f.mix(pv1, pv2, mw) : 0.f;
    out_c = (inv == 0) ? col0 : f.sub(1.f, col0);
  } else if (gtype == 1) {
    float ux0 = f.mul(f.sub(f.mul(fc0, 2.f), 1.f), asp), uy0 = f.sub(f.mul(fc1, 2.f), 1.f);
    float ux = f.add(f.mul(0.8f, ux0), f.mul(-0.6f, uy0));
    float uy = f.add(f.mul(0.6f, ux0), f.mul(0.8f, uy0));
    float gvx = f.sub(0.6f, -0.5f), gvy = f.sub(0.5f, -0.4f);
    float t = f.div(f.add(f.mul(f.sub(ux, -0.5f), gvx), f.mul(f.sub(uy, -0.4f), gvy)), f.add(f.mul(gvx, gvx), f.mul(gvy, gvy)));
    if (t <= 0.f) out_c = 1.f;
    else if (t > 1.f) out_c = 0.f;
    else if (t >= 0.9f) out_c = f.mul(float(lin[0]), kOne);
    else {
      float mwr = f.mul(f.sub(t, 0.9f), -20.f);
      int p1 = int(mwr) + 1;
      float mw = f.sub(mwr, f.sub(float(p1), 1.f));
      int c1 = std::min(std::max(p1, 0), 19), c2 = std::min(std::max(p1 + 1, 0), 19);
      out_c = f.mix(f.mul(float(lin[c1]), kOne), f.mul(float(lin[c2]), kOne), mw);
    }
  } else {
    float ux = f.mul(f.sub(f.mul(fc0, 2.f), 1.f), asp), uy = f.sub(f.mul(fc1, 2.f), 1.f);
    float dcx = f.sub(0.1f, ux), dcy = f.sub(-0.1f, uy);
    float dist = f.sqrtf_pos(f.add(f.mul(dcx, dcx), f.mul(dcy, dcy)));
    float rad = 0.7f;
    if (f.valid && dist > rad) {
      out_c = 0.f;
    } else if (f.valid) {
      float fwc = f.clampf(f.div(f.sub(cw, 0.743889f), -0.166765f), 0.f, 1.f);
      float dp = f.div(dist, rad);
      int ldp = 0, udp = 0; float mw = 1.f;
      if (dp <= 0.85f) {
        ldp = int(f.mul(dp, 1000.f)) / 50 * 50; udp = std::min(850, ldp + 50);
        mw = f.sub(f.mul(20.f, dp), float((ldp * 2) / 100));
      } else {
        ldp = int(f.mul(dp, 1000.f)) / 25 * 25; udp = std::min(1000, ldp + 25);
        mw = f.mul(f.sub(dp, f.div(float(ldp), 1000.f)), 40.f);
      }
      mw = f.clampf(mw, 0.f, 1.f);
      auto gpx = [&](int dpi, bool up) {
        int idx = (dpi <= 850) ? (dpi / 50) : ((dpi - 850) / 25 + 17);
        idx = std::min(std::max(idx, 0), 23);
        return f.mul(float(up ? cu[idx] : cl[idx]), kOne);
      };
      float pv1 = f.mix(gpx(ldp, false), gpx(ldp, true), fwc);
      float pv2 = f.mix(gpx(udp, false), gpx(udp, true), fwc);
      out_c = f.mix(pv1, pv2, mw);
    }
  }
  Out o;
  o.rgba = {out_c, out_c, out_c, 1.f};
  o.exact[3] = true;
  o.valid = f.valid;
  return o;
}

static std::vector<Row> rows() {
  std::mt19937 g(13302);
  std::uniform_real_distribution<float> uv(0.05f, 0.95f), p01(0.05f, 0.95f);
  std::vector<Row> a(N);
  for (int n = 0; n < N; ++n) {
    Row &r = a[n];
    r = {0.31f, 0.67f, 0.4f, 0.7f, 0.5f, 0.6f, 0.6f, 0.7f, float(n % 64), float(n % 4)};
    if (n >= B) {
      r[U] = uv(g); r[V] = uv(g);
      r[P0] = 0.25f + p01(g) * 0.4f;
      r[P1] = 0.55f + p01(g) * 0.4f;
      r[P2] = 0.55f + p01(g) * 0.60f;
      r[P3] = 0.15f + p01(g) * 0.20f;
      r[P4] = 0.35f + p01(g) * 0.4f;
      r[P5] = 0.5f + p01(g) * 0.4f;
      r[I0] = float(n % 64);
      r[I1] = float(n % 5);
    } else {
      switch (n) {
        case 0: r = {0.f, 0.f, 0.4f, 0.6f, 0.f, 0.2f, 0.4f, 0.5f, 0.f, 0.f}; break;
        case 1: r = {0.5f, 0.5f, 0.4f, 0.f, 0.5f, 0.3f, 0.5f, 0.5f, 1.f, 1.f}; break; // P1==0 -> iResolution.y==0 invalid in MaskGeometry
        case 2: r = {0.5f, 0.5f, 0.4f, 0.6f, 0.5f, 0.3f, 0.f, 0.5f, 0.f, 2.f}; break; // P4==0 -> x2==0 invalid in MaskGeometry
        case 3: r = {std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.4f, 0.6f, 0.5f, 0.3f, 0.5f, 0.5f, 0.f, 0.f}; break;
        case 4: r = {0.5f, std::numeric_limits<float>::infinity(), 0.4f, 0.6f, 0.5f, 0.3f, 0.5f, 0.5f, 0.f, 0.f}; break;
        case 5: r = {0.3f, 0.4f, 3.0e38f, 3.0e38f, 0.5f, 0.3f, 0.5f, 0.5f, 0.f, 0.f}; break;
        case 6: r = {0.5f, 0.5f, 0.8f, 0.6f, 0.07f, 0.4f, 0.4f, 0.65f, 63.f, 2.f}; break; // circle ab.x == ab.y in sdEllipse!
        case 7: r = {0.99f, 0.99f, 0.8f, 0.6f, 0.08f, 0.4f, 0.6f, 0.70f, 1.f, 3.f}; break; // outside radius in MaskGeometryV2 circle
        default:
          r[U] = std::nextafter(0.3f, 1.f); r[V] = std::nextafter(0.7f, 0.f);
          r[P0] = 0.8f; r[P1] = 0.6f; r[P2] = 0.07f; r[P3] = 0.3f; r[P4] = 0.5f; r[P5] = 0.65f;
          r[I0] = float(n % 64); r[I1] = float(n % 4);
          break;
      }
    }
  }
  return a;
}

static void check_api_rejections() {
  bool threw = false;
  try { pmg::check_valid(false); } catch (const std::domain_error &) { threw = true; }
  need(threw, "check_valid(false) must throw");
  pmg::check_valid(true);
  auto dummy = [](Expr u, Expr v) -> pmg::RGBA { return {u, v, u, v}; };
  pmg::UVExpr z2{Expr(0.f), Expr(0.f)};
  pmg::Matrix2 m2{Expr(1.f), Expr(0.f), Expr(0.f), Expr(1.f)};
  threw = false;
  try { pmg::ai_lens_blur_map(static_cast<pmg::AILensBlurMode>(99), dummy, dummy, z2, Expr(0.3f), Expr(0.7f), Expr(0.5f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "invalid AILensBlurMode must throw");
  threw = false;
  try { pmg::ai_lens_blur_map(pmg::AILensBlurMode::Add, pmg::Sampler{}, dummy, z2, Expr(0.3f), Expr(0.7f), Expr(0.5f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing sampler must throw");
  threw = false;
  try { pmg::smart_select_brush_preview(dummy, dummy, dummy, dummy, pmg::Sampler{}, z2, Expr(false), Expr(false), Expr(false), Expr(false), Expr(0), Expr(true), Expr(true)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing drawingMask sampler must throw");
  threw = false;
  try { pmg::smart_select_brush_preview(dummy, dummy, dummy, dummy, dummy, z2, Expr(0), Expr(false), Expr(false), Expr(false), Expr(0), Expr(true), Expr(true)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "non-Bool uniform must throw");
  threw = false;
  try { pmg::mask_geometry(z2, m2, z2, Expr(0.f), Expr(0), Expr(0.2f), Expr(0.3f), Expr(0.5f), Expr(0.6f), z2, z2, z2, Expr(0.5f), Expr(0.5f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "float uInvert must throw");
  threw = false;
  try {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    pmg::mask_geometry({vec, Expr(0.f)}, m2, z2, Expr(0), Expr(0), Expr(0.2f), Expr(0.3f), Expr(0.5f), Expr(0.6f), z2, z2, z2, Expr(0.5f), Expr(0.5f));
  } catch (const std::invalid_argument &) { threw = true; }
  need(threw, "vector Expr must throw");
}

static void run(int which, const Target &t, const std::string &backend, const std::string &dir) {
  auto input = rows();
  Buffer<float> data(W, N);
  Buffer<int32_t> ints(2, N);
  for (int n = 0; n < N; ++n) {
    for (int k = 0; k < W; ++k) data(k, n) = input[n][k];
    ints(0, n) = int(input[n][I0]);
    ints(1, n) = int(input[n][I1]);
  }
  ImageParam in(Float(32), 2), i_in(Int(32), 2);
  in.set(data); i_in.set(ints);
  Var x("x"), c("c");
  auto rd = [&](int k) { return in(k, x); };
  auto ird = [&](int k) { return i_in(k, x); };
  Expr poison_nan = std::numeric_limits<float>::quiet_NaN();
  auto tex_bg = [&](Expr u, Expr v) -> pmg::RGBA {
    Expr cu = clamp(u, 0.f, 1.f), cv = clamp(v, 0.f, 1.f);
    return {r_add(r_mul(cu, 0.45f), 0.2f), r_add(r_mul(cv, 0.45f), 0.25f),
            r_add(r_mul(r_add(cu, cv), 0.2f), 0.2f), r_add(r_mul(cu, 0.3f), 0.5f)};
  };
  auto tex_last = [&](Expr u, Expr v) -> pmg::RGBA {
    Expr cu = clamp(u, 0.f, 1.f), cv = clamp(v, 0.f, 1.f);
    return {r_mul(cu, 0.9f), r_mul(cv, 0.8f), poison_nan, poison_nan};
  };
  auto tex_last_mask = [&](Expr u, Expr /*v*/) -> pmg::RGBA {
    Expr cu = clamp(u, 0.f, 1.f);
    return {r_mul(cu, 0.9f), poison_nan, poison_nan, poison_nan};
  };
  auto tex_warp = [&](Expr u, Expr v) -> pmg::RGBA {
    Expr cu = clamp(u, 0.f, 1.f), cv = clamp(v, 0.f, 1.f);
    return {r_mul(r_sub(cu, 0.5f), 0.05f), r_mul(r_sub(cv, 0.5f), 0.05f), poison_nan, poison_nan};
  };
  auto tex_ch0 = [&](float s) {
    return [s, poison_nan](Expr u, Expr /*v*/) -> pmg::RGBA {
      Expr cu = clamp(u, 0.f, 1.f);
      return {r_mul(cu, s), poison_nan, poison_nan, poison_nan};
    };
  };
  auto tex_ch1 = [&](float s) {
    return [s, poison_nan](Expr /*u*/, Expr v) -> pmg::RGBA {
      Expr cv = clamp(v, 0.f, 1.f);
      return {r_mul(cv, s), poison_nan, poison_nan, poison_nan};
    };
  };

  std::array<int, 25> eu_i{}, el_i{};
  std::array<int, 20> lin_i{};
  std::array<int, 24> cu_i{}, cl_i{};
  std::array<Expr, 25> eu_e, el_e;
  std::array<Expr, 20> lin_e;
  std::array<Expr, 24> cu_e, cl_e;
  for (int i = 0; i < 25; ++i) {
    eu_i[i] = 240 - i * 8; el_i[i] = 250 - i * 9;
    eu_e[i] = Expr(eu_i[i]); el_e[i] = Expr(el_i[i]);
  }
  for (int i = 0; i < 20; ++i) { lin_i[i] = 255 - i * 12; lin_e[i] = Expr(lin_i[i]); }
  for (int i = 0; i < 24; ++i) {
    cu_i[i] = 245 - i * 9; cl_i[i] = 255 - i * 10;
    cu_e[i] = Expr(cu_i[i]); cl_e[i] = Expr(cl_i[i]);
  }
  pmg::Matrix2 rot{Expr(0.8f), Expr(0.6f), Expr(-0.6f), Expr(0.8f)};

  pmg::Result res;
  if (which == 0) res = pmg::ai_lens_blur_map(pmg::AILensBlurMode::Add, tex_bg, tex_last, {rd(U), rd(V)}, rd(P0), rd(P1), rd(P2));
  else if (which == 1) res = pmg::ai_lens_blur_map(pmg::AILensBlurMode::Sub, tex_bg, tex_last, {rd(U), rd(V)}, rd(P0), rd(P1), rd(P2));
  else if (which == 2) res = pmg::ai_lens_blur_map(pmg::AILensBlurMode::Mask, tex_bg, tex_last_mask, {rd(U), rd(V)}, rd(P0), rd(P1), rd(P2));
  else if (which == 3) res = pmg::ai_lens_blur_map(pmg::AILensBlurMode::Default, tex_bg, tex_last, {rd(U), rd(V)}, rd(P0), rd(P1), rd(P2));
  else if (which == 4) {
    Expr f = ird(0);
    res = pmg::smart_select_brush_preview(tex_bg, tex_ch0(0.8f), tex_ch1(0.7f), tex_warp, tex_ch0(0.6f), {rd(U), rd(V)},
                                          (f & 1) != 0, (f & 2) != 0, (f & 4) != 0, (f & 8) != 0, ird(1), (f & 16) != 0, (f & 32) != 0);
  } else if (which == 5) {
    res = pmg::mask_geometry({rd(U), rd(V)}, rot, {rd(P0), rd(P1)}, ird(0) & 1, 0,
                             rd(P2), rd(P3), rd(P4), rd(P5), {Expr(0.05f), Expr(-0.05f)},
                             {Expr(-0.5f), Expr(-0.4f)}, {Expr(0.6f), Expr(0.5f)}, Expr(0.5f), Expr(0.4f));
  } else if (which == 6) {
    res = pmg::mask_geometry({rd(U), rd(V)}, rot, {rd(P0), rd(P1)}, ird(0) & 1, 1,
                             rd(P2), rd(P3), rd(P4), rd(P5), {Expr(0.05f), Expr(-0.05f)},
                             {Expr(-0.5f), Expr(-0.4f)}, {Expr(0.6f), Expr(0.5f)}, Expr(0.5f), Expr(0.4f));
  } else {
    int gt = which - 7; // 0, 1, 2
    res = pmg::mask_geometry_v2(pmg::EllipseFeatherBand::F5_9, pmg::CircleFeatherBand::F9_16,
                                {rd(U), rd(V)}, rot, {rd(P0), rd(P1)}, ird(0) & 1, Expr(gt),
                                rd(P3), rd(P4), rd(P2), {Expr(0.05f), Expr(-0.05f)}, eu_e, el_e,
                                {Expr(-0.5f), Expr(-0.4f)}, {Expr(0.6f), Expr(0.5f)}, lin_e,
                                rd(P5), Expr(0.7f), {Expr(0.1f), Expr(-0.1f)}, cu_e, cl_e);
  }

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  Func out("paint_mask_geometry_runtime");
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
    "ai_lens_add", "ai_lens_sub", "ai_lens_mask", "ai_lens_default",
    "smart_select_preview", "mask_geom_ellipse", "mask_geom_linear",
    "mask_geom_v2_ellipse", "mask_geom_v2_linear", "mask_geom_v2_circle"
  };
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = (which == 0) ? oracle_ai_lens(input[n], pmg::AILensBlurMode::Add)
          : (which == 1) ? oracle_ai_lens(input[n], pmg::AILensBlurMode::Sub)
          : (which == 2) ? oracle_ai_lens(input[n], pmg::AILensBlurMode::Mask)
          : (which == 3) ? oracle_ai_lens(input[n], pmg::AILensBlurMode::Default)
          : (which == 4) ? oracle_smart_select(input[n])
          : (which == 5) ? oracle_mask_geom(input[n], 0)
          : (which == 6) ? oracle_mask_geom(input[n], 1)
                         : oracle_mask_geom_v2(input[n], which - 7, eu_i, el_i, lin_i, cu_i, cl_i);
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
