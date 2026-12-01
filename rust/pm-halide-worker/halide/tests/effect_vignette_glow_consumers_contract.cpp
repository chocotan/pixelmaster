#include "../generator/graph/effect_vignette_glow_consumers.h"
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
namespace evg = pixelmaster::graph::effect_vignette_glow_consumers;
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
  float expf_op(float x) { float ux = use(x); if (!valid) return 0.f; volatile float r = std::exp(ux); return use(r); }
  float cosf_op(float x) { float ux = use(x); if (!valid) return 0.f; volatile float r = std::cos(ux); return use(r); }
  float sinf_op(float x) { float ux = use(x); if (!valid) return 0.f; volatile float r = std::sin(ux); return use(r); }
  float pow_pos(float b, float e) {
    float ub = use(b), ue = use(e);
    if (!valid || !(ub > 0.f || (ub == 0.f && ue > 0.f))) { valid = false; return 0.f; }
    volatile float r = std::pow(ub, ue);
    return use(r);
  }
  float mix(float a, float b, float t) { return add(mul(a, sub(1.f, t)), mul(b, t)); }
};

enum : int { U = 0, V = 1, FX = 2, FY = 3, P0 = 4, P1 = 5, P2 = 6, P3 = 7, P4 = 8, P5 = 9, P6 = 10, P7 = 11, W = 12 };
using Row = std::array<float, W>;
struct Out { std::array<float, 4> rgba{}; bool valid = true; bool discarded = false; std::array<bool, 4> exact{}; };

static std::array<float, 4> sample_src(F32 &f, float u, float v) {
  float cu = f.clampf(u, 0.f, 1.f), cv = f.clampf(v, 0.f, 1.f);
  return {
    f.add(f.mul(cu, 0.45f), 0.25f),
    f.add(f.mul(cv, 0.45f), 0.25f),
    f.add(f.mul(f.add(cu, cv), 0.2f), 0.2f),
    f.add(f.mul(cu, 0.3f), 0.5f)
  };
}
static std::array<float, 4> sample_mip(F32 &f, float u, float v, float scale) {
  float cu = f.clampf(u, 0.f, 1.f), cv = f.clampf(v, 0.f, 1.f);
  return {
    f.add(f.mul(cu, scale), 0.1f),
    f.add(f.mul(cv, scale), 0.2f),
    f.add(f.mul(f.sub(cu, cv), 0.2f), 0.4f),
    f.add(f.mul(cv, 0.4f), 0.4f)
  };
}

static float srgb_lin(F32 &f, float c) {
  if (!f.valid) return 0.f;
  if (c <= 0.04045f) return f.div(c, 12.92f);
  return f.pow_pos(f.div(f.add(c, 0.055f), 1.055f), 2.4f);
}
static float lin_srgb(F32 &f, float c) {
  float ck = f.maxf(c, 0.f);
  if (!f.valid) return 0.f;
  if (ck <= 0.0031308f) return f.mul(ck, 12.92f);
  return f.sub(f.mul(1.055f, f.pow_pos(ck, f.div(1.f, 2.4f))), 0.055f);
}

static Out oracle_pcv(const Row &r, const std::array<float, 129> &inv_t, const std::array<float, 129> &fwd_t) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float amt = f.use(r[P0]), mN = f.use(r[P1]), rN = f.use(r[P2]), fN = f.use(r[P3]);
  float hl = f.use(r[P4]), asp = f.use(r[P5]), land = f.use(r[P6]), use_roi = f.use(r[P7]);
  auto col = sample_src(f, u, v);
  Out o;
  if (!f.valid || f.absf(amt) <= 0.0001f) {
    o.rgba = col; o.valid = f.valid; o.exact = {true, true, true, true};
    return o;
  }
  float un = u, vn = v;
  if (use_roi > 0.5f) {
    float p0x = 0.1f, p0y = 0.15f, p1x = 0.85f, p1y = 0.1f, p2x = 0.9f, p2y = 0.85f, p3x = 0.15f, p3y = 0.9f;
    float c0 = f.sub(f.mul(f.sub(p1x, p0x), f.sub(v, p0y)), f.mul(f.sub(p1y, p0y), f.sub(u, p0x)));
    float c1 = f.sub(f.mul(f.sub(p2x, p1x), f.sub(v, p1y)), f.mul(f.sub(p2y, p1y), f.sub(u, p1x)));
    float c2 = f.sub(f.mul(f.sub(p3x, p2x), f.sub(v, p2y)), f.mul(f.sub(p3y, p2y), f.sub(u, p2x)));
    float c3 = f.sub(f.mul(f.sub(p0x, p3x), f.sub(v, p3y)), f.mul(f.sub(p0y, p3y), f.sub(u, p3x)));
    bool an = (c0 <= 0.f && c1 <= 0.f && c2 <= 0.f && c3 <= 0.f);
    bool ap = (c0 >= 0.f && c1 >= 0.f && c2 >= 0.f && c3 >= 0.f);
    if (!an && !ap) { o.rgba = col; o.valid = f.valid; o.exact = {true, true, true, true}; return o; }
    float vax = f.sub(p1x, p0x), vay = f.sub(p1y, p0y), vbx = f.sub(p3x, p0x), vby = f.sub(p3y, p0y);
    float vcx = f.sub(f.add(f.sub(p0x, p1x), p2x), p3x), vcy = f.sub(f.add(f.sub(p0y, p1y), p2y), p3y);
    float vqx = f.sub(u, p0x), vqy = f.sub(v, p0y);
    float A = f.sub(f.mul(vax, vcy), f.mul(vay, vcx));
    float B = f.add(f.sub(f.mul(vax, vby), f.mul(vay, vbx)), f.sub(f.mul(vcx, vqy), f.mul(vcy, vqx)));
    float C = f.sub(f.mul(vbx, vqy), f.mul(vby, vqx));
    float s;
    if (f.absf(A) < 1e-7f) {
      s = (f.absf(B) < 1e-7f) ? 0.f : f.div(-C, B);
    } else {
      float sq = f.sqrtf_pos(f.maxf(f.sub(f.mul(B, B), f.mul(f.mul(4.f, A), C)), 0.f));
      float sa = f.div(f.add(-B, sq), f.mul(2.f, A)), sb = f.div(f.sub(-B, sq), f.mul(2.f, A));
      s = (sa >= -1e-4f && sa <= 1.f + 1e-4f) ? sa : sb;
    }
    s = f.clampf(s, 0.f, 1.f);
    float dx = f.add(vbx, f.mul(s, vcx)), dy = f.add(vby, f.mul(s, vcy));
    float t = (f.absf(dx) > f.absf(dy))
        ? f.div(f.sub(vqx, f.mul(s, vax)), f.absf(dx) < 1e-7f ? 1e-7f : dx)
        : f.div(f.sub(vqy, f.mul(s, vay)), f.absf(dy) < 1e-7f ? 1e-7f : dy);
    un = s; vn = f.clampf(t, 0.f, 1.f);
  }
  asp = f.maxf(asp, 1.f);
  float nx = f.sub(f.mul(un, 2.f), 1.f), ny = f.sub(f.mul(vn, 2.f), 1.f);
  float kp = f.pow_pos(asp, f.mul(-2.f, rN));
  float opk = f.add(1.f, kp);
  float Cx = (land > 0.5f) ? f.div(1.f, opk) : f.div(kp, opk);
  float Cy = (land > 0.5f) ? f.div(kp, opk) : f.div(1.f, opk);
  float d2 = 0.f;
  if (rN >= 0.f) {
    d2 = f.add(f.mul(f.mul(nx, nx), Cx), f.mul(f.mul(ny, ny), Cy));
  } else {
    float v12 = f.add(0.5f, f.mul(0.45f, rN));
    float il = f.maxf(0.f, f.sub(0.5f, f.mul(v12, asp))), is = f.mul(-0.45f, rN);
    float ix = (land > 0.5f) ? is : il, iy = (land > 0.5f) ? il : is;
    float fx = f.div(f.maxf(0.f, f.sub(f.mul(f.absf(nx), 0.5f), ix)), f.maxf(f.sub(0.5f, ix), 1e-6f));
    float fy = f.div(f.maxf(0.f, f.sub(f.mul(f.absf(ny), 0.5f), iy)), f.maxf(f.sub(0.5f, iy), 1e-6f));
    d2 = f.mul(0.5f, f.add(f.mul(fx, fx), f.mul(fy, fy)));
  }
  d2 = f.clampf(d2, 0.f, 1.f);
  float v15 = f.add(f.mul(f.mul(f.add(f.mul(mN, 0.25f), 0.75f), f.sub(f.mul(2.f, mN), 1.f)), 0.25989318568658965f), 0.7071067811865476f);
  float v15s = f.mul(v15, v15);
  float tau = f.div(f.sub(1.f, v15s), f.maxf(v15s, 1e-9f));
  float v12 = f.div(f.mul(1.5f, fN), f.add(f.mul(0.5f, fN), 1.f));
  float al = f.add(f.div(f.sub(1.f, v12), 8.f), v12);
  float v14 = f.div(1.f, f.mul(al, al));
  float denom = f.maxf(f.add(f.mul(f.sub(tau, 1.f), d2), 1.f), 1e-9f);
  float d2w = f.div(f.mul(tau, d2), denom);
  float t = f.sub(f.mul(2.f, d2w), 1.f);
  float raw = (t <= 0.f) ? f.mul(f.pow_pos(f.maxf(f.add(1.f, t), 1e-9f), v14), 0.5f)
            : (t < 1.f)  ? f.sub(1.f, f.mul(f.pow_pos(f.maxf(f.sub(1.f, t), 1e-9f), v14), 0.5f))
                         : 1.f;
  float LUT = (amt >= 0.f) ? f.sub(1.f, f.mul(srgb_lin(f, amt), srgb_lin(f, raw)))
                           : f.sub(1.f, f.mul(f.sub(1.f, srgb_lin(f, f.sub(1.f, raw))), f.sub(1.f, srgb_lin(f, f.add(amt, 1.f)))));
  float sl[3] = {srgb_lin(f, col[0]), srgb_lin(f, col[1]), srgb_lin(f, col[2])};
  float spp[3] = {
    f.add(f.add(f.mul(0.529360f, sl[0]), f.mul(0.330103f, sl[1])), f.mul(0.140661f, sl[2])),
    f.add(f.add(f.mul(0.098388f, sl[0]), f.mul(0.873463f, sl[1])), f.mul(0.028098f, sl[2])),
    f.add(f.add(f.mul(0.016851f, sl[0]), f.mul(0.117711f, sl[1])), f.mul(0.865681f, sl[2]))};
  auto lut_at = [&](const std::array<float, 129> &tb, float x) {
    float tv = f.mul(f.clampf(x, 0.f, 1.f), 128.f);
    int idx = std::min(int(tv), 127);
    float fr = f.sub(tv, float(idx));
    return f.add(f.mul(tb[idx], f.sub(1.f, fr)), f.mul(tb[idx + 1], fr));
  };
  float sc[3] = {lut_at(inv_t, spp[0]), lut_at(inv_t, spp[1]), lut_at(inv_t, spp[2])};
  float osc[3]{};
  if (amt >= 0.f) {
    for (int k = 0; k < 3; ++k) osc[k] = f.sub(1.f, f.mul(f.sub(1.f, sc[k]), LUT));
  } else {
    float mrgb = f.maxf(sc[0], f.maxf(sc[1], sc[2]));
    float thl = f.clampf(f.div(f.sub(mrgb, 0.18f), 0.82f), 0.f, 1.f);
    float gn = f.add(LUT, f.mul(f.mul(hl, thl), f.sub(1.f, LUT)));
    for (int k = 0; k < 3; ++k) osc[k] = f.mul(sc[k], gn);
  }
  float opp[3] = {lut_at(fwd_t, f.clampf(osc[0], 0.f, 1.f)), lut_at(fwd_t, f.clampf(osc[1], 0.f, 1.f)), lut_at(fwd_t, f.clampf(osc[2], 0.f, 1.f))};
  float ol[3] = {
    f.clampf(f.add(f.add(f.mul(2.034030f, opp[0]), f.mul(-0.727352f, opp[1])), f.mul(-0.306893f, opp[2])), 0.f, 1.f),
    f.clampf(f.add(f.add(f.mul(-0.228844f, opp[0]), f.mul(1.231730f, opp[1])), f.mul(-0.002795f, opp[2])), 0.f, 1.f),
    f.clampf(f.add(f.add(f.mul(-0.008475f, opp[0]), f.mul(-0.153327f, opp[1])), f.mul(1.161514f, opp[2])), 0.f, 1.f)};
  o.rgba = {lin_srgb(f, ol[0]), lin_srgb(f, ol[1]), lin_srgb(f, ol[2]), col[3]};
  o.exact[3] = true;
  o.valid = f.valid;
  return o;
}

static Out oracle_circular_blur(const Row &r, bool bokeh) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float rad = f.use(r[P0]), w = f.use(r[P1]), h = f.use(r[P2]), en = f.use(r[P3]), rev = f.use(r[P4]), asp = f.use(r[P5]);
  auto res = sample_src(f, u, v);
  float gr = rad;
  if (f.valid && en > 0.5f) {
    float ax = f.mul(0.2f, asp), ay = 0.2f, bx = f.mul(0.8f, asp), by = 0.3f;
    float cx = f.mul(u, asp), cy = v;
    float bax = f.sub(bx, ax), bay = f.sub(by, ay), cax = f.sub(cx, ax), cay = f.sub(cy, ay);
    float dx = f.mul(0.1f, asp), dy = 0.8f, ex = f.mul(0.7f, asp), ey = 0.4f;
    float edx = f.sub(ex, dx), edy = f.sub(ey, dy), cdx = f.sub(cx, dx), cdy = f.sub(cy, dy);
    float lba = f.sqrtf_pos(f.maxf(f.add(f.mul(bax, bax), f.mul(bay, bay)), 0.f));
    float t = f.clampf(f.div(f.div(f.add(f.mul(bax, cax), f.mul(bay, cay)), lba), lba), 0.f, 1.f);
    float led = f.sqrtf_pos(f.maxf(f.add(f.mul(edx, edx), f.mul(edy, edy)), 0.f));
    float t1 = f.clampf(f.div(f.div(f.add(f.mul(edx, cdx), f.mul(edy, cdy)), led), led), 0.f, 1.f);
    float g = f.maxf(t1, t);
    gr = f.mul(rad, (rev > 0.5f) ? f.sub(1.f, g) : g);
  }
  float ddiv = 1.f, scale = 0.45f;
  if (bokeh) {
    if (gr > 48.f) { ddiv = 8.f; scale = 0.15f; }
    else if (gr > 16.f) { ddiv = 4.f; scale = 0.25f; }
    else if (gr > 8.f) { ddiv = 2.f; scale = 0.35f; }
  }
  float srad = (ddiv == 1.f) ? gr : f.div(gr, ddiv);
  float ws = f.div(w, ddiv), hs = f.div(h, ddiv);
  int irad = int(srad);
  if (!f.valid || irad > 4) { Out o; o.valid = false; return o; }
  float sum[4]{0.f, 0.f, 0.f, 0.f}; int cnt = 0;
  float r2 = f.mul(srad, srad);
  for (int ix = -4; ix <= 4; ++ix) {
    for (int iy = -4; iy <= 4; ++iy) {
      float d2 = float(ix * ix + iy * iy);
      if (ix >= -irad && ix <= irad && iy >= -irad && iy <= irad && d2 <= r2) {
        float su = f.clampf(f.add(u, f.div(float(ix), ws)), 0.f, 1.f);
        float sv = f.clampf(f.add(v, f.div(float(iy), hs)), 0.f, 1.f);
        auto tap = (ddiv == 1.f) ? sample_src(f, su, sv) : sample_mip(f, su, sv, scale);
        for (int c = 0; c < 4; ++c) sum[c] = f.add(sum[c], tap[c]);
        ++cnt;
      }
    }
  }
  Out o;
  if (!f.valid || cnt <= 1) { o.rgba = res; o.valid = f.valid; o.exact = {true, true, true, true}; return o; }
  if (bokeh) {
    float factor = f.mul(f.clampf(u, 0.f, 1.f), 0.8f);
    for (int c = 0; c < 3; ++c) o.rgba[c] = f.clampf(f.mul(f.div(sum[c], float(cnt)), factor), 0.f, 1.f);
    o.rgba[3] = f.clampf(res[3], 0.f, 1.f);
  } else {
    for (int c = 0; c < 4; ++c) o.rgba[c] = f.div(sum[c], float(cnt));
  }
  o.valid = f.valid;
  return o;
}

static Out oracle_glow(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float str = f.use(r[P0]), num = f.use(r[P1]), ang = f.use(r[P2]), spx = f.use(r[P3]), spy = f.use(r[P4]);
  float resc = f.div(f.minf(spx, spy), 720.f);
  float ssx = f.div(spx, resc), ssy = f.div(spy, resc);
  float th = f.div(f.mul(ang, 3.1415926f), 180.f);
  float cT = f.cosf_op(th), sT = f.sinf_op(th);
  float sval = f.mul(str, 0.25f), asval = f.absf(sval);
  if (!f.valid || asval > 4.f) { Out o; o.valid = false; return o; }
  auto npdf = [&](float x, float sig) { return f.div(f.mul(0.4f, f.expf_op(f.div(f.mul(-0.5f, f.mul(x, x)), f.mul(sig, sig)))), sig); };
  auto gblur = [&](float coeff, float dx, float dy) {
    float rx = f.add(f.mul(dx, cT), f.mul(dy, sT)), ry = f.add(f.mul(dx, -sT), f.mul(dy, cT));
    float uux = f.mul(f.div(f.mul(coeff, rx), ssx), 4.f), uuy = f.mul(f.div(f.mul(coeff, ry), ssy), 4.f);
    float w0 = npdf(0.f, 4.f), sw = w0;
    auto cur = sample_src(f, u, v);
    std::array<float, 4> ctr{}, sum{0.f, 0.f, 0.f, 0.f};
    for (int c = 0; c < 4; ++c) ctr[c] = f.mul(f.pow_pos(cur[c], 1.f), w0);
    for (int i = 1; i <= 4; ++i) {
      if (float(i) <= asval) {
        auto rc = sample_src(f, f.add(u, f.mul(float(i), uux)), f.add(v, f.mul(float(i), uuy)));
        float w = npdf(f.mul(f.div(float(i), sval), 15.f), 4.f);
        for (int c = 0; c < 4; ++c) sum[c] = f.add(sum[c], f.mul(f.pow_pos(rc[c], 1.f), w));
        sw = f.add(sw, w);
      }
    }
    std::array<float, 4> out{};
    for (int c = 0; c < 4; ++c) out[c] = f.pow_pos(f.div(f.add(ctr[c], sum[c]), sw), 1.f);
    return out;
  };
  auto sb = [&](std::array<float, 4> a, std::array<float, 4> b) {
    std::array<float, 4> out{};
    for (int c = 0; c < 4; ++c) out[c] = f.sub(1.f, f.mul(f.sub(1.f, a[c]), f.sub(1.f, b[c])));
    return out;
  };
  auto bL = gblur(0.8f, 1.f, 0.f), bR = gblur(0.7f, -1.f, 0.f), bD = gblur(0.6f, 0.f, 1.f), bU = gblur(0.5f, 0.f, -1.f);
  auto bUL = gblur(0.4f, 1.f, -1.f), bUR = gblur(0.3f, -1.f, -1.f), bDL = gblur(0.2f, 1.f, 1.f), bDR = gblur(0.9f, -1.f, 1.f);
  auto bc = sb(sb(sb(bU, bD), bL), bR);
  auto bc1 = sb(sb(sb(sb(sb(bc, bUL), bUR), bDL), bDR), sample_src(f, u, v));
  float stp = (num < 0.5f) ? 0.f : 1.f;
  Out o;
  for (int c = 0; c < 4; ++c) o.rgba[c] = f.mix(bc[c], bc1[c], stp);
  o.valid = f.valid;
  return o;
}

static Out oracle_bg_anchor(const Row &r) {
  F32 f;
  float fx = f.use(r[FX]), fy = f.use(r[FY]), cx = f.use(r[P0]), cy = f.use(r[P1]), rad = f.use(r[P2]), w = f.use(r[P3]), h = f.use(r[P4]);
  float asp = f.div(w, h);
  float px = f.div(fx, w), py = f.div(f.div(fy, h), asp), ocy = f.div(cy, asp);
  float hr = f.mul(rad, 0.5f);
  float dist = f.maxf(f.sub(f.absf(f.sub(px, cx)), hr), f.sub(f.absf(f.sub(py, ocy)), hr));
  Out o;
  o.discarded = (dist > 0.f);
  o.rgba = o.discarded ? std::array<float, 4>{0.f, 0.f, 0.f, 0.f} : std::array<float, 4>{1.f, 0.f, 0.f, 0.5f};
  o.exact = {true, true, true, true};
  o.valid = f.valid;
  return o;
}

static std::vector<Row> rows() {
  std::mt19937 g(13301);
  std::uniform_real_distribution<float> uv(0.05f, 0.95f), fc(0.5f, 64.5f), p01(0.05f, 0.95f);
  std::vector<Row> a(N);
  for (int n = 0; n < N; ++n) {
    Row &r = a[n];
    r = {0.31f, 0.67f, 4.5f, 5.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 64.f, 64.f, 0.f};
    if (n >= B) {
      r[U] = uv(g); r[V] = uv(g); r[FX] = fc(g); r[FY] = fc(g);
      r[P0] = (n % 7 == 0) ? 0.f : ((n % 5 == 0) ? -0.6f : 0.7f);
      r[P1] = 0.4f + p01(g) * 0.5f;
      r[P2] = (n % 3 == 0) ? -0.3f : 0.6f;
      r[P3] = 0.2f + p01(g) * 0.7f;
      r[P4] = p01(g);
      r[P5] = (n % 2 == 0) ? 1.5f : 0.8f;
      r[P6] = float(n % 2);
      r[P7] = float((n / 2) % 2);
    } else {
      switch (n) {
        case 0: r = {0.5f, 0.5f, 3.5f, 3.5f, 0.f, 0.5f, 0.5f, 0.5f, 0.f, 1.f, 1.f, 0.f}; break;
        case 1: r = {0.5f, 0.5f, 3.5f, 3.5f, 2.f, 10.f, 10.f, 0.f, 0.f, 10.f, 10.f, 1.f}; break; // CircularBlur P1=10 > max_radius=4 -> invalid
        case 2: r = {0.5f, 0.5f, 3.5f, 3.5f, 20.f, 1.f, 1.f, 0.f, 64.f, 64.f, 0.f, 0.f}; break; // Glow P0=20 -> s=5 > max_steps=4 -> invalid
        case 3: r = {std::numeric_limits<float>::quiet_NaN(), 0.5f, 3.5f, 3.5f, 0.5f, 8.f, 8.f, 0.f, 64.f, 64.f, 0.f, 0.f}; break;
        case 4: r = {0.5f, std::numeric_limits<float>::infinity(), 3.5f, 3.5f, 0.5f, 8.f, 8.f, 0.f, 64.f, 64.f, 0.f, 0.f}; break;
        case 5: r = {0.3f, 0.4f, 3.0e38f, 3.5f, 0.5f, 8.f, 8.f, 0.f, 64.f, 64.f, 0.f, 0.f}; break;
        case 6: r = {0.3f, 0.4f, 3.5f, 3.5f, 0.5f, 0.f, 8.f, 0.f, 64.f, 64.f, 0.f, 0.f}; break; // width==0 invalid
        case 7: r = {0.3f, 0.4f, 3.5f, 3.5f, 0.5f, 8.f, 0.f, 0.f, 64.f, 64.f, 0.f, 0.f}; break; // height==0 invalid
        case 8: r = {0.02f, 0.02f, 1.5f, 1.5f, 0.8f, 0.5f, 0.5f, 0.5f, 0.5f, 1.4f, 1.f, 1.f}; break; // outside ROI in PCV
        default:
          r[U] = std::nextafter(0.5f, 1.f); r[V] = std::nextafter(0.5f, 0.f);
          r[P0] = 0.5f; r[P1] = 0.5f; r[P2] = 0.5f; r[P3] = 64.f; r[P4] = 64.f;
          break;
      }
    }
  }
  return a;
}

static void check_api_rejections() {
  bool threw = false;
  try { evg::check_valid(false); } catch (const std::domain_error &) { threw = true; }
  need(threw, "check_valid(false) must throw");
  evg::check_valid(true);
  auto dummy = [](Expr u, Expr v) -> evg::RGBA { return {u, v, u, v}; };
  evg::UVExpr z2{Expr(0.f), Expr(0.f)};
  evg::RGBA z4{Expr(0.f), Expr(0.f), Expr(0.f), Expr(0.f)};
  threw = false;
  try { evg::circular_blur(dummy, z2, Expr(1.f), Expr(8.f), Expr(8.f), 0, Expr(0.f), Expr(0.f), z2, z2, z2, z2, Expr(1.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "circular_blur max_radius=0 must throw");
  threw = false;
  try { evg::circular_blur(dummy, z2, Expr(1.f), Expr(8.f), Expr(8.f), 7, Expr(0.f), Expr(0.f), z2, z2, z2, z2, Expr(1.f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "circular_blur max_radius=7 must throw");
  threw = false;
  try { evg::circular_blur(dummy, z2, Expr(1.f), Expr(8.f), Expr(8.f), 4, Expr(0.f), Expr(0.f), z2, z2, z2, z2, Expr(1.f), true); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "circular_blur bokeh missing samplers must throw");
  std::array<Expr, 8> d8{Expr(1.f), Expr(1.f), Expr(1.f), Expr(1.f), Expr(1.f), Expr(1.f), Expr(1.f), Expr(1.f)};
  threw = false;
  try { evg::multi_directional_glow(dummy, z2, Expr(1.f), Expr(1.f), Expr(0.f), z4, d8, 0); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "multi_directional_glow max_steps=0 must throw");
  threw = false;
  try { evg::multi_directional_glow(dummy, z2, Expr(1.f), Expr(1.f), Expr(0.f), z4, d8, 17); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "multi_directional_glow max_steps=17 must throw");
  threw = false;
  try {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    evg::bg_shadow_anchor({vec, Expr(0.f)}, z2, Expr(0.5f), Expr(64.f), Expr(64.f));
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
  Expr poison_nan = std::numeric_limits<float>::quiet_NaN();
  auto tex_src = [&](Expr u, Expr v) -> evg::RGBA {
    Expr cu = clamp(u, 0.f, 1.f), cv = clamp(v, 0.f, 1.f);
    return {r_add(r_mul(cu, 0.45f), 0.25f), r_add(r_mul(cv, 0.45f), 0.25f),
            r_add(r_mul(r_add(cu, cv), 0.2f), 0.2f), r_add(r_mul(cu, 0.3f), 0.5f)};
  };
  auto tex_mip = [&](float scale) {
    return [scale](Expr u, Expr v) -> evg::RGBA {
      Expr cu = clamp(u, 0.f, 1.f), cv = clamp(v, 0.f, 1.f);
      return {r_add(r_mul(cu, scale), 0.1f), r_add(r_mul(cv, scale), 0.2f),
              r_add(r_mul(r_sub(cu, cv), 0.2f), 0.4f), r_add(r_mul(cv, 0.4f), 0.4f)};
    };
  };
  auto tex_hm = [&](Expr u, Expr /*v*/) -> evg::RGBA {
    Expr cu = clamp(u, 0.f, 1.f);
    return {r_mul(cu, 0.8f), poison_nan, poison_nan, poison_nan};
  };

  std::array<float, 129> inv_arr{}, fwd_arr{};
  std::array<evg::RGBA, 33> inv_e, fwd_e;
  for (int i = 0; i < 129; ++i) {
    float x01 = float(i) / 128.f;
    inv_arr[i] = x01 * 0.9f + 0.05f;
    fwd_arr[i] = x01 * 0.95f + 0.02f;
  }
  for (int i = 0; i < 33; ++i) {
    for (int k = 0; k < 4; ++k) {
      int idx = i * 4 + k;
      inv_e[i][k] = (idx < 129) ? Expr(inv_arr[idx]) : poison_nan;
      fwd_e[i][k] = (idx < 129) ? Expr(fwd_arr[idx]) : poison_nan;
    }
  }
  evg::UVExpr sp1{Expr(0.2f), Expr(0.2f)}, ep1{Expr(0.8f), Expr(0.3f)};
  evg::UVExpr sp2{Expr(0.1f), Expr(0.8f)}, ep2{Expr(0.7f), Expr(0.4f)};
  std::array<Expr, 8> coeffs{Expr(0.8f), Expr(0.7f), Expr(0.6f), Expr(0.5f), Expr(0.4f), Expr(0.3f), Expr(0.2f), Expr(0.9f)};

  evg::Result res;
  if (which == 0) {
    res = evg::post_crop_vignetting(tex_src, {rd(U), rd(V)}, rd(P0), rd(P1), rd(P2), rd(P3), rd(P4), rd(P5), rd(P6), rd(P7),
                                    {Expr(0.1f), Expr(0.15f), Expr(0.85f), Expr(0.1f)},
                                    {Expr(0.9f), Expr(0.85f), Expr(0.15f), Expr(0.9f)},
                                    inv_e, fwd_e);
  } else if (which == 1) {
    res = evg::circular_blur(tex_src, {rd(U), rd(V)}, rd(P0), rd(P1), rd(P2), 4, rd(P3), rd(P4), sp1, ep1, sp2, ep2, rd(P5), false);
  } else if (which == 2) {
    res = evg::circular_blur(tex_src, {rd(U), rd(V)}, rd(P0), rd(P1), rd(P2), 4, rd(P3), rd(P4), sp1, ep1, sp2, ep2, rd(P5), true,
                             tex_mip(0.35f), tex_mip(0.25f), tex_hm, tex_mip(0.15f));
  } else if (which == 3) {
    res = evg::multi_directional_glow(tex_src, {rd(U), rd(V)}, rd(P0), rd(P1), rd(P2),
                                      {rd(P3), rd(P4), poison_nan, poison_nan}, coeffs, 4);
  } else {
    res = evg::bg_shadow_anchor({rd(FX), rd(FY)}, {rd(P0), rd(P1)}, rd(P2), rd(P3), rd(P4));
  }

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  vals.push_back(cast<float>(res.discarded));
  Func out("effect_vignette_glow_runtime");
  out(x, c) = mux(c, vals);
  out.bound(c, 0, 6);
  if (t.has_gpu_feature()) {
    Var xo, xi;
    out.gpu_tile(x, xo, xi, 64, TailStrategy::GuardWithIf);
  } else {
    out.vectorize(x, 8, TailStrategy::GuardWithIf);
  }
  Buffer<float> a(N, 6);
  out.realize(a, t);
  a.copy_to_host();

  static const char *names[5] = {"post_crop_vignetting", "circular_blur_default", "circular_blur_bokeh", "multi_directional_glow", "bg_shadow_anchor"};
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = (which == 0) ? oracle_pcv(input[n], inv_arr, fwd_arr)
          : (which == 1) ? oracle_circular_blur(input[n], false)
          : (which == 2) ? oracle_circular_blur(input[n], true)
          : (which == 3) ? oracle_glow(input[n])
                         : oracle_bg_anchor(input[n]);
    uint32_t exp_valid = e.valid ? bits(1.f) : bits(0.f);
    if (bits(a(n, 4)) != exp_valid) { ++failures; continue; }
    if (!e.valid) continue;
    uint32_t exp_disc = e.discarded ? bits(1.f) : bits(0.f);
    if (bits(a(n, 5)) != exp_disc) { ++failures; continue; }
    if (e.discarded) continue;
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
