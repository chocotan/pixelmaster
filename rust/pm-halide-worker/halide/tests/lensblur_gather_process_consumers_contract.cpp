#include "../generator/graph/lensblur_gather_process_consumers.h"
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
namespace lgp = pixelmaster::graph::lensblur_gather_process_consumers;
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
  float sqrtf_pos(float x) {
    float ux = use(x);
    if (!valid || ux < 0.f) { valid = false; return 0.f; }
    volatile float r = std::sqrt(ux);
    return use(r);
  }
  float expf_v(float x) { volatile float r = std::exp(use(x)); return use(r); }
  float tanhf_v(float x) { volatile float r = std::tanh(use(x)); return use(r); }
  float cosf_v(float x) { volatile float r = std::cos(use(x)); return use(r); }
  float sinf_v(float x) { volatile float r = std::sin(use(x)); return use(r); }
  float powf_pos(float base, float exp) {
    float ub = use(base), ue = use(exp);
    if (!valid || !((ub > 0.f) || (ub == 0.f && ue > 0.f))) { valid = false; return 0.f; }
    volatile float r = std::pow(ub, ue);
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

enum : int { U = 0, V = 1, P0 = 2, P1 = 3, P2 = 4, P3 = 5, P4 = 6, P5 = 7, P6 = 8, W = 9 };
using Row = std::array<float, W>;
struct Out { std::array<float, 4> rgba{}; bool valid = true; std::array<bool, 4> exact{}; };

static std::array<float, 4> sample_tex_f(F32 &f, float u, float v) {
  return {
    f.clampf(f.add(f.mul(u, 0.7f), 0.15f), 0.f, 1.f),
    f.clampf(f.add(f.mul(v, 0.6f), 0.2f), 0.f, 1.f),
    f.clampf(f.mul(f.add(u, v), 0.4f), 0.f, 1.f),
    f.clampf(f.add(f.mul(u, 0.25f), 0.5f), 0.f, 1.f)
  };
}
static std::array<float, 4> sample_rad_f(F32 &f, float u, float v, float b_val, float a_val) {
  return {
    f.clampf(f.add(f.mul(u, 0.6f), 0.2f), 0.f, 1.f),
    f.add(f.mul(u, 0.4f), f.mul(v, 0.25f)),
    b_val,
    a_val
  };
}
static std::array<float, 4> sample_kern_f(F32 &f, float u, float v) {
  return {
    f.clampf(f.add(f.mul(u, 0.5f), 0.25f), 0.05f, 1.f),
    f.clampf(f.add(f.mul(v, 0.5f), 0.2f), 0.05f, 1.f),
    f.clampf(f.add(f.mul(u, 0.3f), 0.3f), 0.05f, 1.f),
    1.f
  };
}

static std::array<float, 3> apply_gam_hl_f(F32 &f, std::array<float, 3> dst,
                                             const std::array<float, 3> &gam, float hld) {
  if (gam[2] > 0.5f) {
    float ns = f.add(gam[0], gam[2]);
    for (int c = 0; c < 3; ++c)
      dst[c] = f.div(f.mul(ns, dst[c]), f.add(1.f, f.mul(gam[0], dst[c])));
  }
  if (f.absf(f.sub(hld, 1.f)) > 0.0001f) {
    for (int c = 0; c < 3; ++c) dst[c] = f.powf_pos(dst[c], hld);
  }
  return dst;
}

static Out oracle_gather(const Row &r, bool effects_on, int max_rad) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]), iw = 16.f, ih = 16.f;
  float fmr = f.use(r[P0]), deg = f.use(r[P1]), rad_b = f.use(r[P2]);
  auto src = sample_tex_f(f, u, v);
  auto rad_p = sample_rad_f(f, u, v, rad_b, rad_b);
  if (fmr > static_cast<float>(max_rad)) f.valid = false;
  float rot = effects_on ? 0.15f : 0.f;
  float vig = effects_on ? 0.5f : 0.f;
  float sm0 = effects_on ? 0.4f : 0.f, sm1 = effects_on ? 0.25f : 0.f;
  float sf = effects_on ? 0.3f : 0.f;
  float dbg0 = effects_on ? 1.f : 0.f;
  float sr = 0.f, sg = 0.f, sb = 0.f, swr = 0.f, swg = 0.f, swb = 0.f;
  for (int ky = 0; ky <= 2 * max_rad; ++ky) {
    for (int kx = 0; kx <= 2 * max_rad; ++kx) {
      float lx = f.add(-fmr, static_cast<float>(kx));
      float ly = f.add(-fmr, static_cast<float>(ky));
      if (!(fmr >= 0.f && lx <= fmr && ly <= fmr)) continue;
      float lcx = f.div(f.add(f.mul(u, iw), lx), iw);
      float lcy = f.div(f.add(f.mul(v, ih), ly), ih);
      auto rad_q = sample_rad_f(f, lcx, lcy, rad_b, rad_b);
      float rq = f.absf(rad_q[2]);
      float klen = f.add(f.mul(rq, 2.f), 1.f);
      float w = deg;
      if (w <= 0.f) continue;
      if (sm0 > 0.f) {
        float sw = f.smoothstep_f32(-0.001f, f.add(f.mul(sm0, 0.9f), 0.1f), w);
        float pw = f.powf_pos(f.sub(1.001f, w), f.mul(sm1, 4.f));
        w = f.mul(w, f.mul(sw, f.maxf(pw, 0.1f)));
      }
      if (w <= 0.f) continue;
      if (vig != 0.f) {
        float vs = f.mul(f.mul(2.f, 1.414f), vig);
        float lqx = f.mul(f.sub(lcx, 0.5f), vs), lqy = f.mul(f.sub(lcy, 0.5f), vs);
        float lpx = f.div(-lx, klen), lpy = f.div(-ly, klen);
        float dx = f.sub(lqx, lpx), dy = f.sub(lqy, lpy);
        float dist = f.sqrtf_pos(f.add(f.mul(dx, dx), f.mul(dy, dy)));
        w = f.mul(w, f.sub(1.f, f.smoothstep_f32(1.414f - 0.1f, 1.414f, dist)));
        if (w <= 0.f) continue;
      }
      if (dbg0 > 0.5f) w = f.mul(w, f.div(0.001f, f.add(f.absf(f.sub(rad_p[0], rad_q[0])), 0.3f)));
      float kcx = f.div(f.sub(rq, lx), klen), kcy = f.div(f.sub(rq, ly), klen);
      if (rot != 0.f) {
        float rx = f.sub(kcx, 0.5f), ry = f.sub(kcy, 0.5f);
        float th = f.mul(f.mul(2.f, 3.1415926f), rot);
        float cs = f.cosf_v(th), sn = f.sinf_v(th);
        kcx = f.add(f.add(f.mul(cs, rx), f.mul(sn, ry)), 0.5f);
        kcy = f.add(f.add(f.mul(-sn, rx), f.mul(cs, ry)), 0.5f);
      }
      auto kv = sample_kern_f(f, kcx, kcy);
      auto tx = sample_tex_f(f, lcx, lcy);
      std::array<float, 3> frgb{tx[0], tx[1], tx[2]};
      if (sf > 0.f) {
        float e1 = f.add(f.mul(sf, 1.25f), 0.001f);
        for (int c = 0; c < 3; ++c) {
          float tmp = f.mix_f32(src[c], tx[c], f.smoothstep_f32(0.f, e1, kv[c]));
          frgb[c] = f.mix_f32(tx[c], tmp, sf);
        }
      }
      float wr = f.mul(w, kv[0]), wg = f.mul(w, kv[1]), wb = f.mul(w, kv[2]);
      sr = f.add(sr, f.mul(frgb[0], wr)); sg = f.add(sg, f.mul(frgb[1], wg)); sb = f.add(sb, f.mul(frgb[2], wb));
      swr = f.add(swr, wr); swg = f.add(swg, wg); swb = f.add(swb, wb);
    }
  }
  Out o;
  o.rgba[0] = (swr > 0.f) ? f.div(sr, swr) : src[0];
  o.rgba[1] = (swg > 0.f) ? f.div(sg, swg) : src[1];
  o.rgba[2] = (swb > 0.f) ? f.div(sb, swb) : src[2];
  o.rgba[3] = 1.f;
  o.exact = {swr <= 0.f, swg <= 0.f, swb <= 0.f, true};
  o.valid = f.valid;
  return o;
}

static Out oracle_py_gather(const Row &r, bool gam_hl_on, float dbg0, int max_rad) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]), iw = 16.f, ih = 16.f;
  float mrp = f.use(r[P0]), ra = f.use(r[P2]), hpm = f.use(r[P3]);
  float mdeg = f.use(r[P4]);
  (void)sample_tex_f(f, u, v);
  (void)sample_rad_f(f, u, v, ra, ra);
  float tr = (mrp >= 0.f) ? std::floor(mrp) : std::ceil(mrp);
  if (!f.valid || tr > static_cast<float>(max_rad)) { return {{}, false, {}}; }
  int sr_i = static_cast<int>(f.clampf(tr, -1.f, static_cast<float>(max_rad)));
  float sr = 0.f, sg = 0.f, sb = 0.f, swr = 0.f, swg = 0.f, swb = 0.f;
  for (int ly_i = -sr_i; ly_i <= sr_i; ++ly_i) {
    for (int lx_i = -sr_i; lx_i <= sr_i; ++lx_i) {
      float lx = static_cast<float>(lx_i), ly = static_cast<float>(ly_i);
      float lcx = f.add(u, f.div(lx, iw)), lcy = f.add(v, f.div(ly, ih));
      auto rad_q = sample_rad_f(f, lcx, lcy, ra, ra);
      float dis = f.sqrtf_pos(f.add(f.mul(lx, lx), f.mul(ly, ly)));
      float w = (dis <= 0.f) ? 1.f : f.sub(1.f, f.smoothstep_f32(f.mul(rad_q[3], 0.9f), rad_q[3], dis));
      if (w <= 0.f) continue;
      w = f.mul(w, hpm);
      if (w <= 0.f) continue;
      w = 1.f;
      if (dbg0 < 0.5f) {
        float os = mdeg, oe = f.add(mdeg, 0.1f);
        if (os < oe) {
          float lw1 = f.sub(1.f, f.smoothstep_f32(os, oe, rad_q[1]));
          (void)f.smoothstep_f32(oe, f.add(oe, 0.05f), rad_q[1]);
          w = f.mul(w, lw1);
          if (w <= 0.f) continue;
        }
      }
      float klen = f.add(f.mul(rad_q[3], 2.f), 1.f);
      float kcx = f.div(f.sub(rad_q[3], lx), klen), kcy = f.div(f.sub(rad_q[3], ly), klen);
      auto kv = sample_kern_f(f, kcx, kcy);
      auto tx = sample_tex_f(f, lcx, lcy);
      float wr = f.mul(kv[0], w), wg = f.mul(kv[1], w), wb = f.mul(kv[2], w);
      sr = f.add(sr, f.mul(tx[0], wr)); sg = f.add(sg, f.mul(tx[1], wg)); sb = f.add(sb, f.mul(tx[2], wb));
      swr = f.add(swr, wr); swg = f.add(swg, wg); swb = f.add(swb, wb);
    }
  }
  std::array<float, 3> dst{
    (swr > 0.f) ? f.div(sr, swr) : 0.f,
    (swg > 0.f) ? f.div(sg, swg) : 0.f,
    (swb > 0.f) ? f.div(sb, swb) : 0.f
  };
  std::array<float, 3> gam = gam_hl_on ? std::array<float, 3>{0.5f, 0.1f, 0.8f} : std::array<float, 3>{0.f, 0.f, 0.2f};
  float hld = gam_hl_on ? 1.2f : 1.f;
  dst = apply_gam_hl_f(f, dst, gam, hld);
  return {{dst[0], dst[1], dst[2], 1.f}, f.valid, {false, false, false, true}};
}

static Out oracle_py_process(const Row &r, float is_port, float py_r, float py_g, int max_rad) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]), iw = 16.f, ih = 16.f;
  float cmr = f.use(r[P0]), deg = f.use(r[P1]), rad_b = f.use(r[P2]);
  float hpm = f.use(r[P3]), pd_a = f.use(r[P5]);
  std::array<float, 4> pre_dst{0.f, 0.f, 0.f, 0.f};
  if (py_r > 0.5f) pre_dst = {0.2f, 0.4f, 0.6f, pd_a};
  bool act_main = ((cmr >= 0.5f && cmr <= 4.f) || (pre_dst[3] > 0.f && pre_dst[3] < 1.f));
  std::array<float, 4> dst{0.f, 0.f, 0.f, 0.f};
  float rp_b_raw = 0.f;
  std::array<float, 3> gam{0.3f, 0.f, 0.8f};
  float hld = 1.15f;
  if (act_main) {
    auto src = sample_tex_f(f, u, v);
    auto rad_p = sample_rad_f(f, u, v, rad_b, rad_b);
    rp_b_raw = rad_p[2];
    float rp = f.mul(rad_p[2], 1.f);
    float in_focal = f.sub(1.f, f.expf_v(f.mul(f.mul(-rp, rp), 3.f)));
    float srad = (is_port < 0.5f) ? rp : cmr;
    if (srad > static_cast<float>(max_rad)) f.valid = false;
    float sr = 0.f, sg = 0.f, sb = 0.f, swr = 0.f, swg = 0.f, swb = 0.f;
    for (int ky = 0; ky <= 2 * max_rad; ++ky) {
      for (int kx = 0; kx <= 2 * max_rad; ++kx) {
        float lx = f.add(-srad, static_cast<float>(kx));
        float ly = f.add(-srad, static_cast<float>(ky));
        if (!(srad >= 0.f && lx <= srad && ly <= srad)) continue;
        float lcx = f.add(u, f.div(lx, iw)), lcy = f.add(v, f.div(ly, ih));
        float hm = (is_port > 0.5f) ? hpm : 1.f;
        if (hm <= 0.f) continue;
        auto rad_q = sample_rad_f(f, lcx, lcy, rad_b, rad_b);
        float rq = f.mul(rad_q[2], 1.f);
        float dis = f.sqrtf_pos(f.add(f.mul(lx, lx), f.mul(ly, ly)));
        float width = f.add(f.mul(rq, 2.f), 1.f);
        float exp_arg = f.mul(-f.sub(f.sub(rq, dis), 1.f), 3.f);
        float ss = f.div(0.1f, f.add(0.1f, f.expf_v(exp_arg)));
        float dw = f.div(ss, f.mul(width, width));
        if (dw <= 0.f) continue;
        float occ = rad_q[0];
        if (ly != 0.f || lx != 0.f) {
          float dd = f.sub(rad_q[0], rad_p[0]);
          float ro = f.add(0.5f, f.mul(0.5f, f.tanhf_v(f.mul(10.f, f.sub(dd, 0.1f)))));
          occ = f.add(f.mul(f.sub(1.f, in_focal), ro), in_focal);
        }
        if (occ <= 0.f) continue;
        float klen = f.add(f.mul(rq, 2.f), 1.f);
        if (klen <= 0.f) { f.valid = false; continue; }
        float kcx = f.div(f.sub(rq, lx), klen), kcy = f.div(f.sub(rq, ly), klen);
        auto kv = sample_kern_f(f, kcx, kcy);
        float w = f.mul(f.mul(f.mul(deg, hm), dw), occ);
        float wr = f.mul(w, kv[0]), wg = f.mul(w, kv[1]), wb = f.mul(w, kv[2]);
        auto tx = sample_tex_f(f, lcx, lcy);
        swr = f.add(swr, wr); swg = f.add(swg, wg); swb = f.add(swb, wb);
        sr = f.add(sr, f.mul(tx[0], wr)); sg = f.add(sg, f.mul(tx[1], wg)); sb = f.add(sb, f.mul(tx[2], wb));
      }
    }
    std::array<float, 3> md{
      (swr > 0.f) ? f.div(sr, swr) : src[0],
      (swg > 0.f) ? f.div(sg, swg) : src[1],
      (swb > 0.f) ? f.div(sb, swb) : src[2]
    };
    md = apply_gam_hl_f(f, md, gam, hld);
    dst = {md[0], md[1], md[2], 1.f};
  }
  if (py_r > 0.5f) {
    float ba = (pre_dst[3] < 0.99f) ? 0.f : 1.f;
    for (int c = 0; c < 4; ++c) dst[c] = f.mix_f32(dst[c], pre_dst[c], ba);
  }
  if (py_g > 0.5f) {
    if (dst[3] < 1.f) {
      auto src2 = sample_tex_f(f, u, v);
      auto fb = apply_gam_hl_f(f, {src2[0], src2[1], src2[2]}, gam, hld);
      dst = {fb[0], fb[1], fb[2], 1.f};
    }
    dst[3] = f.smoothstep_f32(0.f, 3.f, rp_b_raw);
  }
  return {dst, f.valid, {false, false, false, !act_main && py_g <= 0.5f && py_r <= 0.5f}};
}

static Out oracle_visualise(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  auto rgba = sample_tex_f(f, u, v);
  float depth = f.clampf(f.mul(u, 0.8f), 0.f, 1.f);
  std::array<float, 3> ncol{depth, f.sub(1.f, depth), f.mul(depth, 0.5f)};
  float show = f.use(r[P4]), fmin = 0.25f, fmax = 0.75f, foff = f.use(r[P6]);
  if (f.valid && show > 0.5f) {
    float w1 = f.smoothstep_f32(f.sub(fmin, foff), fmin, depth);
    float w2 = f.smoothstep_f32(f.add(fmax, foff), fmax, depth);
    float wa = f.mul(w1, w2);
    for (int c = 0; c < 3; ++c) ncol[c] = f.mix_f32(ncol[c], 1.f, wa);
  }
  float gray = f.add(f.add(f.mul(rgba[0], 0.299f), f.mul(rgba[1], 0.587f)), f.mul(rgba[2], 0.114f));
  float ba = f.use(r[P5]);
  Out o;
  for (int c = 0; c < 3; ++c) o.rgba[c] = f.mix_f32(gray, ncol[c], ba);
  o.rgba[3] = 1.f;
  o.exact = {false, false, false, true};
  o.valid = f.valid;
  return o;
}

static std::vector<Row> rows() {
  std::mt19937 g(13602);
  std::uniform_real_distribution<float> uv(0.05f, 0.95f);
  std::vector<Row> a(N);
  for (int n = 0; n < N; ++n) {
    Row &r = a[n];
    if (n >= B) {
      r[U] = uv(g); r[V] = uv(g);
      r[P0] = static_cast<float>(n % 4);
      r[P1] = 0.8f; r[P2] = 2.f; r[P3] = 1.f; r[P4] = 0.2f; r[P5] = 0.6f; r[P6] = 0.1f;
    } else {
      r = {0.5f, 0.5f, 2.f, 0.8f, 2.f, 1.f, 0.2f, 0.6f, 0.1f};
      switch (n) {
        case 0: r = {0.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.2f, 0.f, 0.1f}; break;       // zero uv + radius=0 + deg=0 + pre_dst.a=0
        case 1: r = {0.5f, 0.5f, 4.f, 0.8f, 2.f, 1.f, 0.2f, 0.5f, 0.1f}; break;    // > max_radius (for mr=3) -> invalid
        case 2: r = {0.5f, 0.5f, 2.f, 0.8f, 0.f, 1.f, 0.2f, 1.f, 0.1f}; break;     // rad=0 in PyGather -> smoothstep invalid
        case 3: r = {0.5f, 0.5f, 2.f, 0.8f, -0.5f, 1.f, 0.2f, 0.5f, 0.1f}; break;  // klen=0 in PyProcess -> div/log2 invalid
        case 4: r = {0.5f, 0.5f, 2.f, 0.8f, 2.f, 0.f, 0.2f, 0.5f, 0.1f}; break;    // hp_mask=0 early continue
        case 5: r = {0.5f, 0.5f, 1.f, 0.8f, 2.f, 1.f, 1.f, 0.5f, 0.1f}; break;     // show_in_focus=1 reversed smoothstep -> invalid
        case 6: r = {0.5f, 0.5f, 1.f, 0.8f, 2.f, 1.f, 1.f, 0.5f, -0.1f}; break;    // show_in_focus=1 reversed focal_min -> invalid
        case 7: r = {std::numeric_limits<float>::quiet_NaN(), 0.5f, 1.f, 0.8f, 2.f, 1.f, 0.f, 0.5f, 0.1f}; break;
        case 8: r = {0.5f, std::numeric_limits<float>::infinity(), 1.f, 0.8f, 2.f, 1.f, 0.f, 0.5f, 0.1f}; break;
        case 9: r = {3.0e38f, 0.5f, 1.f, 0.8f, 2.f, 1.f, 0.f, 0.5f, 0.1f}; break; // clean overflow
        default: r[P0] = static_cast<float>(n % 4); break;
      }
    }
  }
  return a;
}

static void check_api_rejections() {
  bool threw = false;
  try { lgp::check_valid(false); } catch (const std::domain_error &) { threw = true; }
  need(threw, "check_valid(false) must throw");
  lgp::check_valid(true);

  Var x("x"), y("y"), z("z");
  Target t = get_host_target();
  auto dummy = [](Expr u, Expr v) -> lgp::RGBA { return {u, v, u, v}; };
  lgp::UVExpr z2{Expr(0.f), Expr(0.f)};
  lgp::RGB z3{Expr(0.f), Expr(0.f), Expr(0.f)};
  lgp::RGBA z4{Expr(0.f), Expr(0.f), Expr(0.f), Expr(0.f)};
  Expr f0(0.f);

  auto rej = [&](auto fn, const char *msg) {
    bool ok = false;
    try { fn(); } catch (const std::invalid_argument &) { ok = true; }
    need(ok, msg);
  };
  rej([&] { lgp::lb_gather(lgp::Sampler{}, dummy, dummy, z2, z2, f0, z4, f0, f0, f0, f0, f0, z2, f0, f0, f0, z4, 3, {x}, t); }, "gather missing s_texture");
  rej([&] { lgp::lb_gather(dummy, lgp::Sampler{}, dummy, z2, z2, f0, z4, f0, f0, f0, f0, f0, z2, f0, f0, f0, z4, 3, {x}, t); }, "gather missing s_rad");
  rej([&] { lgp::lb_gather(dummy, dummy, lgp::Sampler{}, z2, z2, f0, z4, f0, f0, f0, f0, f0, z2, f0, f0, f0, z4, 3, {x}, t); }, "gather missing s_kern");
  rej([&] { lgp::lb_gather(dummy, dummy, dummy, z2, z2, f0, z4, f0, f0, f0, f0, f0, z2, f0, f0, f0, z4, -1, {x}, t); }, "gather max_radius=-1");
  rej([&] { lgp::lb_gather(dummy, dummy, dummy, z2, z2, f0, z4, f0, f0, f0, f0, f0, z2, f0, f0, f0, z4, 9, {x}, t); }, "gather max_radius=9");
  rej([&] { lgp::lb_py_gather(dummy, lgp::Sampler{}, dummy, dummy, dummy, z2, z2, f0, z4, f0, f0, f0, f0, z3, z4, 3, {x}, t); }, "pygather missing s_max_radius_tex");
  rej([&] { lgp::lb_py_gather(dummy, dummy, dummy, dummy, dummy, z2, z2, f0, z4, f0, f0, f0, f0, z3, z4, 9, {x}, t); }, "pygather max_radius=9");
  rej([&] { lgp::lb_py_process(dummy, dummy, dummy, lgp::Sampler{}, dummy, dummy, z2, z2, f0, z4, f0, f0, f0, f0, f0, f0, z4, z3, z4, z2, 3, {x}, t); }, "pyproc missing hp_mask");
  rej([&] { lgp::lb_py_process(dummy, dummy, dummy, dummy, dummy, dummy, z2, z2, f0, z4, f0, f0, f0, f0, f0, f0, z4, z3, z4, z2, 9, {x}, t); }, "pyproc max_radius=9");
  rej([&] { lgp::lb_py_process(dummy, dummy, dummy, dummy, dummy, dummy, z2, z2, f0, z4, f0, f0, f0, f0, f0, f0, z4, z3, z4, z2, 3, {}, t); }, "empty indices");
  rej([&] { lgp::lb_py_process(dummy, dummy, dummy, dummy, dummy, dummy, z2, z2, f0, z4, f0, f0, f0, f0, f0, f0, z4, z3, z4, z2, 3, {x, y, z}, t); }, ">2 indices");
  rej([&] { lgp::lb_visualise(dummy, lgp::Sampler{}, dummy, z2, z2, f0, z4); }, "vis missing depth");
  rej([&] { lgp::lb_visualise(dummy, dummy, lgp::Sampler{}, z2, z2, f0, z4); }, "vis missing color");
  rej([&] {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    lgp::lb_visualise(dummy, dummy, dummy, {vec, Expr(0.f)}, z2, f0, z4);
  }, "vector Expr must throw");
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

  auto tex_full = [&](Expr u, Expr v) -> lgp::RGBA {
    return {
      clamp(r_add(r_mul(u, 0.7f), 0.15f), 0.f, 1.f),
      clamp(r_add(r_mul(v, 0.6f), 0.2f), 0.f, 1.f),
      clamp(r_mul(r_add(u, v), 0.4f), 0.f, 1.f),
      clamp(r_add(r_mul(u, 0.25f), 0.5f), 0.f, 1.f)
    };
  };
  auto tex_rad = [&](Expr u, Expr v) -> lgp::RGBA {
    return {
      clamp(r_add(r_mul(u, 0.6f), 0.2f), 0.f, 1.f),
      r_add(r_mul(u, 0.4f), r_mul(v, 0.25f)),
      rd(P2),
      rd(P2)
    };
  };
  auto tex_kern = [&](Expr u, Expr v) -> lgp::RGBA {
    return {
      clamp(r_add(r_mul(u, 0.5f), 0.25f), 0.05f, 1.f),
      clamp(r_add(r_mul(v, 0.5f), 0.2f), 0.05f, 1.f),
      clamp(r_add(r_mul(u, 0.3f), 0.3f), 0.05f, 1.f),
      poison_nan
    };
  };
  auto tex_maxrad = [&](Expr /*u*/, Expr /*v*/) -> lgp::RGBA {
    return {rd(P0), rd(P4), Expr(0.5f), Expr(0.3f)};
  };
  auto tex_hpmask = [&](Expr /*u*/, Expr /*v*/) -> lgp::RGBA {
    return {rd(P3), poison_nan, poison_nan, poison_nan};
  };
  auto tex_predst = [&](Expr /*u*/, Expr /*v*/) -> lgp::RGBA {
    return {Expr(0.2f), Expr(0.4f), Expr(0.6f), rd(P5)};
  };
  auto tex_depth = [&](Expr u, Expr /*v*/) -> lgp::RGBA {
    return {clamp(r_mul(u, 0.8f), 0.f, 1.f), poison_nan, poison_nan, poison_nan};
  };
  auto tex_col = [&](Expr d, Expr /*v*/) -> lgp::RGBA {
    return {d, r_sub(1.f, d), r_mul(d, 0.5f), poison_nan};
  };

  lgp::RGBA img_sz{Expr(16.f), Expr(16.f), Expr(16.f), Expr(16.f)};
  lgp::RGBA dbg_off{Expr(0.f), Expr(0.f), Expr(0.f), Expr(0.f)};
  lgp::RGBA dbg_on{Expr(1.f), Expr(0.f), Expr(0.f), Expr(0.f)};
  lgp::Result res;

  if (which == 0) {
    res = lgp::lb_gather(tex_full, tex_rad, tex_kern, {rd(U), rd(V)}, {rd(U), rd(V)}, rd(P0), img_sz, rd(P1), Expr(4.f), Expr(1.f), Expr(0.f), Expr(0.f), {Expr(0.f), Expr(0.f)}, Expr(0.f), Expr(0.f), Expr(0.f), dbg_off, 0, {x}, t);
  } else if (which == 1) {
    res = lgp::lb_gather(tex_full, tex_rad, tex_kern, {rd(U), rd(V)}, {rd(U), rd(V)}, rd(P0), img_sz, rd(P1), Expr(4.f), Expr(1.f), Expr(0.15f), Expr(0.5f), {Expr(0.4f), Expr(0.25f)}, Expr(0.3f), Expr(0.f), Expr(0.f), dbg_on, 3, {x}, t);
  } else if (which == 2) {
    res = lgp::lb_py_gather(tex_full, tex_maxrad, tex_rad, tex_kern, tex_hpmask, {rd(U), rd(V)}, {rd(U), rd(V)}, Expr(3.f), img_sz, rd(P1), Expr(1.f), Expr(4.f), Expr(1.f), {Expr(0.f), Expr(0.f), Expr(0.2f)}, dbg_off, 3, {x}, t);
  } else if (which == 3) {
    res = lgp::lb_py_gather(tex_full, tex_maxrad, tex_rad, tex_kern, tex_hpmask, {rd(U), rd(V)}, {rd(U), rd(V)}, Expr(3.f), img_sz, rd(P1), Expr(1.2f), Expr(4.f), Expr(1.f), {Expr(0.5f), Expr(0.1f), Expr(0.8f)}, dbg_on, 3, {x}, t);
  } else if (which == 4) {
    res = lgp::lb_py_process(tex_full, tex_rad, tex_kern, tex_hpmask, tex_maxrad, tex_predst, {rd(U), rd(V)}, {rd(U), rd(V)}, rd(P0), img_sz, rd(P1), Expr(0.f), Expr(1.15f), Expr(4.f), Expr(1.f), Expr(1.f), {Expr(0.5f), Expr(4.f), Expr(0.5f), Expr(4.f)}, {Expr(0.3f), Expr(0.f), Expr(0.8f)}, dbg_off, {Expr(0.f), Expr(0.f)}, 3, {x}, t);
  } else if (which == 5) {
    res = lgp::lb_py_process(tex_full, tex_rad, tex_kern, tex_hpmask, tex_maxrad, tex_predst, {rd(U), rd(V)}, {rd(U), rd(V)}, rd(P0), img_sz, rd(P1), Expr(1.f), Expr(1.15f), Expr(4.f), Expr(1.f), Expr(1.f), {Expr(0.5f), Expr(4.f), Expr(0.5f), Expr(4.f)}, {Expr(0.3f), Expr(0.f), Expr(0.8f)}, dbg_off, {Expr(1.f), Expr(1.f)}, 3, {x}, t);
  } else {
    res = lgp::lb_visualise(tex_full, tex_depth, tex_col, {rd(U), rd(V)}, {rd(U), rd(V)}, rd(P5), {rd(P4), Expr(0.25f), Expr(0.75f), rd(P6)});
  }

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  Func out("lensblur_gather_process_runtime");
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

  static const char *names[7] = {
    "lb_gather_0", "lb_gather_fx_3", "lb_py_gather_0", "lb_py_gather_gam",
    "lb_py_process_nonport", "lb_py_process_port_py11", "lb_visualise"
  };
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = (which == 0) ? oracle_gather(input[n], false, 0)
          : (which == 1) ? oracle_gather(input[n], true, 3)
          : (which == 2) ? oracle_py_gather(input[n], false, 0.f, 3)
          : (which == 3) ? oracle_py_gather(input[n], true, 1.f, 3)
          : (which == 4) ? oracle_py_process(input[n], 0.f, 0.f, 0.f, 3)
          : (which == 5) ? oracle_py_process(input[n], 1.f, 1.f, 1.f, 3)
                         : oracle_visualise(input[n]);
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
    for (int w = 0; w < 7; ++w) run(w, t, bk, dir);
  } catch (const Halide::Error &e) {
    std::cerr << "Halide " << e.what() << "\n";
    return 1;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  return 0;
}
