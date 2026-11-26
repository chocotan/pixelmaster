#include "../generator/graph/lensblur_gamma_fuse_consumers.h"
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

namespace lgf = pixelmaster::graph::lensblur_gamma_fuse_consumers;
using namespace Halide;

namespace {
constexpr int N = 4129, W = 54;
constexpr double TOL = 5e-5;

enum Col {
  U = 0, V,
  P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15,
  P16, P17, P18, P19, P20, P21, // total 22 params (covers strength/depth/up/gamma/viewport)
  MG0 = 22, MG15 = 37,
  MI0 = 38, MI15 = 53
};

static uint32_t bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
static void need(bool ok, const std::string &m) {
  if (!ok) throw std::runtime_error(m);
}

// Strict IEEE-F32 oracle matching Halide Stage / Wide F64->F32 rounding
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
  float clamp_r(float x, float lo, float hi) {
    let(x);
    let(lo);
    let(hi);
    return std::min(hi, std::max(lo, x));
  }
  float sign(float x) {
    let(x);
    return x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f);
  }
  float mod(float a, float b) {
    float q = let(std::floor(div(a, b)));
    return sub(a, mul(b, q));
  }
  std::array<float, 4> mat4_mul(const std::array<float, 16> &m, const std::array<float, 4> &v) {
    std::array<float, 4> o{};
    for (int r = 0; r < 4; ++r) {
      float t0 = mul(m[0 * 4 + r], v[0]);
      float t1 = mul(m[1 * 4 + r], v[1]);
      float t2 = mul(m[2 * 4 + r], v[2]);
      float t3 = mul(m[3 * 4 + r], v[3]);
      o[r] = add(add(t0, t1), add(t2, t3));
    }
    return o;
  }
};

using Row = std::array<float, W>;
struct Out {
  std::array<float, 4> rgba;
  bool valid;
  std::array<bool, 4> exact;
};

// Host samplers matching Expr callbacks cleanly in IEEE F32
static std::array<float, 4> h_fg(float u, float v) {
  double a = 0.25 + 0.5 * std::sin(double(u) * 3.0 + double(v) * 2.0);
  double b = 0.35 + 0.4 * std::cos(double(v) * 4.0);
  double c = 0.5 * (double(u) + double(v));
  double al = (u > 0.4f) ? 0.6 : 0.0;
  return {float(std::min(0.95, std::max(0.05, a))),
          float(std::min(0.95, std::max(0.05, b))),
          float(std::min(0.95, std::max(0.05, c))), float(al)};
}
static std::array<float, 4> h_bg(float u, float v) {
  return {float(0.15 + 0.7 * std::min(1.0, std::max(0.0, double(u) * 0.8))),
          float(0.2 + 0.6 * std::min(1.0, std::max(0.0, double(v) * 0.9))),
          float(0.25 + 0.5 * std::min(1.0, std::max(0.0, (double(u) + double(v)) * 0.4))),
          0.8f};
}
static std::array<float, 4> h_org(float u, float v) {
  F32 q;
  float r = q.add(0.1f, q.mul(0.8f, q.clamp01(u)));
  float g = q.add(0.15f, q.mul(0.75f, q.clamp01(v)));
  float b = q.add(0.2f, q.mul(0.6f, q.clamp01(q.mul(q.add(u, v), 0.5f))));
  float a = q.add(0.25f, q.mul(0.0625f, std::floor(q.mul(q.clamp01(u), 8.0f))));
  return {r, g, b, a};
}
static std::array<float, 4> h_hp_mask_depth(float u, float v) {
  F32 q;
  float r = (u > 0.25f) ? q.clamp01(q.add(0.3f, q.mul(0.6f, q.clamp01(u)))) : 0.0f;
  float g = q.clamp01(q.add(0.2f, q.mul(0.6f, q.clamp01(v))));
  float b = q.clamp01(q.add(0.3f, q.mul(0.4f, q.clamp01(u))));
  return {r, g, b, 0.0f};
}
static std::array<float, 4> h_depth_paint(float u, float v) {
  return {float(std::min(1.0, std::max(0.0, 0.1 + 0.8 * double(u)))),
          float(v > 0.6f ? 0.5 : 0.0), 0.0f, 0.0f};
}
static std::array<float, 4> h_p_hsm(float u, float /*v*/) {
  float w = float(0.4 + 0.5 * std::min(1.0, std::max(0.0, double(u))));
  return {w, float(w * 0.9f), float(w * 1.1f), 0.0f};
}
static std::array<float, 4> h_noise_tex(float u, float v) {
  return {float(0.3 + 0.4 * std::fmod(std::fabs(double(u)) * 7.0 + std::fabs(double(v)) * 3.0, 1.0)),
          float(0.35 + 0.3 * std::fmod(std::fabs(double(u)) * 5.0 + std::fabs(double(v)) * 11.0, 1.0)),
          float(0.4 + 0.25 * std::fmod(std::fabs(double(u)) * 3.0 + std::fabs(double(v)) * 13.0, 1.0)),
          0.0f};
}
static std::array<float, 4> h_alpha(float u, float v) {
  return {float(u + v > 1.0f ? 0.7f : 0.0f), 0.0f, 0.0f, 0.0f};
}
static std::array<float, 4> h_rad_tex(float u, float v) {
  return {0.0f, float(0.5 + 0.4 * std::sin(double(u) * 4.0 + double(v) * 2.0)), 0.0f, 0.0f};
}
static std::array<float, 4> h_curve(float u, float v) {
  F32 q;
  float x = q.clamp01(q.add(q.mul(q.clamp01(u), 0.9f), q.mul(q.clamp01(v), 0.1f)));
  float c0 = q.mul(x, q.add(0.5f, q.mul(0.5f, x)));
  float c1 = q.add(0.1f, q.mul(0.8f, x));
  float c2 = q.mul(x, q.add(0.25f, q.mul(0.75f, x)));
  float c3 = q.add(0.05f, q.mul(0.9f, q.mul(x, x)));
  return {c0, c1, c2, c3};
}

// Strict-F32 Halide Expr helpers
using pixelmaster::graph::uv_rounding::f32;
using pixelmaster::graph::uv_rounding::wide;
static Expr r_add(Expr a, Expr b) { return f32(wide(a) + wide(b)); }
static Expr r_mul(Expr a, Expr b) { return f32(wide(a) * wide(b)); }

static std::vector<Row> rows() {
  std::vector<Row> r(N);
  for (int i = 0; i < N; ++i) {
    auto &x = r[i];
    x.fill(0.0f);
    x[U] = 0.05f + 0.9f * float((i * 73) % 101) / 100.0f;
    x[V] = 0.05f + 0.9f * float((i * 47) % 97) / 96.0f;
    // Defaults safe for all 4 shaders (overridden per edge test block below)
    x[P0] = 256.0f; x[P1] = 256.0f;          // dst_size / viewportSize
    x[P2] = 1.0f; x[P3] = 1.0f;              // ratio_width_height
    x[P4] = 256.0f; x[P5] = 256.0f;          // new_width_height
    x[P6] = 0.08f; x[P7] = 0.06f; x[P8] = 0.05f; // strength_rgb / gamma_degree1
    x[P9] = 0.2f; x[P10] = 0.8f; x[P11] = 10.0f; x[P12] = 0.02f; // depth_para
    x[P13] = (i % 2 == 0) ? 1.0f : 0.0f;     // fNoise / distortion
    x[P14] = 5.0f; x[P15] = 0.04f;           // radius_min_ratio / ca
    x[P16] = 128.0f; x[P17] = 10.0f; x[P18] = 0.05f; // up_para / gamma_degree3
    x[P19] = 0.3f; x[P20] = 0.7f; x[P21] = (i % 3 == 0) ? 1.0f : 0.0f; // extra / g2

    // Identity 4x4 matrices in column-major order + subtle perturbations
    for (int c = 0; c < 4; ++c)
      for (int row = 0; row < 4; ++row) {
        x[MG0 + c * 4 + row] = (c == row) ? 1.0f : 0.0f;
        x[MI0 + c * 4 + row] = (c == row) ? 1.0f : 0.0f;
      }
    if (i % 5 == 0) {
      x[MG0 + 0] = 0.9f; x[MG0 + 4] = 0.05f; x[MG0 + 1] = 0.05f; x[MG0 + 5] = 0.9f;
      x[MI0 + 0] = 0.95f; x[MI0 + 4] = -0.04f; x[MI0 + 1] = -0.04f; x[MI0 + 5] = 0.95f;
    }

    // Specific coverage cases
    if (i % 7 == 1) {
      x[P6] = 1.2f; x[P7] = 0.3f; x[P8] = 1.0f; // g1 enabled (gamma=1.2)
      x[P16] = 0.8f; x[P17] = 0.4f; x[P18] = 1.0f; // g3 enabled
      x[P19] = 0.25f; x[P20] = 0.75f; x[P21] = 1.0f; // g2 enabled
    } else if (i % 7 == 2) {
      x[P6] = 0.85f; x[P7] = 0.0f; x[P8] = 1.0f;
      x[P16] = 1.1f; x[P17] = 0.0f; x[P18] = 1.0f; // g3.g == 0 edge
      x[P19] = 0.4f; x[P20] = 0.6f; x[P21] = 0.0f;
      x[P13] = -0.8f; // negative distortion
    } else if (i % 7 == 3) {
      x[U] = 0.5f; x[V] = 0.5f; // triggers r==g==b exact tie case for curve LUT when scaled
      x[P13] = 0.4f; // positive distortion
      x[P14] = 1.5f; x[P15] = 2.0f; // xTransverse > 0
    } else if (i % 7 == 4) {
      x[P14] = 0.0f; x[P15] = 1.2f; // yTransverse > 0
      x[P13] = 0.0f;
    }
  }
  // Intentional invalid-domain rows at tail (checked identically by Halide & F32 oracle)
  r[N - 4][P0] = 0.0f; r[N - 4][P4] = 0.5f; r[N - 4][P13] = 1.0f; r[N - 4][P14] = 1.0f; // viewportSize=0 & new_width_height<1
  r[N - 3][P19] = 0.0f; r[N - 3][P20] = 0.0f; r[N - 3][P21] = 1.0f; // g2 denom = 0 in lb_gamma
  r[N - 2][P13] = 3.0e38f; // overflow when distortion * ... hits inf
  r[N - 1][P6] = 3.0e38f; r[N - 1][P8] = 1.0f; // overflow in gamma / addnoise
  return r;
}

static Out oracle_lb_fuse(const Row &x) {
  F32 s;
  float u = s.let(x[U]), v = s.let(x[V]);
  float dmin = s.let(x[P9]), dmax = s.let(x[P10]), dbase = s.let(x[P11]), dratio = s.let(x[P12]);
  float dmid = s.mul(s.add(dmin, dmax), 0.5f);
  float fNoise = s.let(x[P13]);
  float dst_w = s.let(x[P0]), dst_h = s.let(x[P1]);
  float rw = s.let(x[P2]), rh = s.let(x[P3]);
  float nw = s.let(x[P4]), nh = s.let(x[P5]);
  float sr = s.let(x[P6]), sg = s.let(x[P7]), sb = s.let(x[P8]);
  float rmin = s.let(x[P14]), rrat = s.let(x[P15]);
  float u0 = s.let(x[P16]), u1 = s.let(x[P17]), u2 = s.let(x[P18]);

  auto fg_s = h_fg(u, v);
  auto bg_s = h_bg(u, v);
  auto org_s = h_org(u, v);
  auto hp_s = h_hp_mask_depth(u, v);
  auto dp_s = h_depth_paint(u, v);
  auto al_s = h_alpha(u, v);
  for (int c = 0; c < 4; ++c) s.let(fg_s[c]);
  for (int c = 0; c < 3; ++c) { s.let(bg_s[c]); s.let(org_s[c]); s.let(hp_s[c]); }
  s.let(dp_s[0]); s.let(dp_s[1]); s.let(al_s[0]);

  float hp_depth = s.mul(hp_s[1], 255.0f);
  float depth = dp_s[0], paint_weight = dp_s[1];
  float mw0 = s.let(std::min(s.mul(hp_s[0], 1.1f), 1.0f));
  float mask_weight = s.mul(s.mul(s.sub(s.sub(3.0f, mw0), mw0), mw0), mw0);

  float depth255 = s.mul(depth, 255.0f);
  float ddiff = s.let(std::fabs(s.sub(depth255, u0)));
  float base_a = s.clamp01(s.mul(s.sub(ddiff, u1), u2));
  float up_fg_a = std::max(base_a, al_s[0] > 0.0f ? 1.0f : 0.0f);
  std::array<float, 3> fg_rgb{};
  for (int c = 0; c < 3; ++c) fg_rgb[c] = s.clamp01(s.mix(org_s[c], fg_s[c], up_fg_a));
  float fg_a = fg_s[3];

  float up_bg_a = std::max(base_a, hp_s[2]);
  std::array<float, 3> bg_rgb{};
  for (int c = 0; c < 3; ++c) bg_rgb[c] = s.clamp01(s.mix(org_s[c], bg_s[c], up_bg_a));

  fg_a = s.mul(s.mul(s.sub(s.sub(3.0f, fg_a), fg_a), fg_a), fg_a);
  if (fg_a > 0.0f) {
    float r2 = s.clamp01(s.mul(s.sub(std::fabs(s.sub(hp_depth, dmid)), dbase), dratio));
    mask_weight = s.add(s.mul(mask_weight, s.sub(1.0f, r2)), s.mul(fg_a, r2));
  }
  mask_weight = std::max(mask_weight, paint_weight);
  float ratio = s.clamp01(s.mul(s.sub(s.sub(hp_depth, dmid), dbase), dratio));
  std::array<float, 3> dst{};
  for (int c = 0; c < 3; ++c) {
    float nc = s.mix(bg_rgb[c], fg_rgb[c], mask_weight);
    dst[c] = s.clamp01(s.mix(nc, fg_rgb[c], ratio));
  }

  if (fNoise > 0.0f) {
    if (!(nw >= 1.0f && nh >= 1.0f)) s.valid = false;
    else {
      float ra = s.clamp01(s.mul(s.sub(std::fabs(s.sub(depth255, dmid)), rmin), rrat));
      if (depth < dmin) ra = s.mul(ra, 0.5f);
      float px = s.mul(u, dst_w), py = s.mul(v, dst_h);
      float Y = s.add(s.add(s.mul(0.257f, dst[0]), s.mul(0.504f, dst[1])), s.mul(0.098f, dst[2]));
      float V_yuv = s.sub(s.sub(s.mul(0.439f, dst[0]), s.mul(0.368f, dst[1])), s.mul(0.071f, dst[2]));
      float U_yuv = s.add(s.sub(s.mul(-0.148f, dst[0]), s.mul(0.291f, dst[1])), s.mul(0.439f, dst[2]));
      float hi = s.clamp01(s.div(Y, s.div(219.0f, 255.0f)));
      auto hw = h_p_hsm(hi, 0.5f);
      for (int c = 0; c < 3; ++c) s.let(hw[c]);
      float nx = s.clamp_r(s.mul(px, rw), 0.0f, s.sub(nw, 1.0f));
      float ny = s.clamp_r(s.mul(py, rh), 0.0f, s.sub(nh, 1.0f));
      nx = s.mod(nx, 1024.0f);
      ny = s.mod(ny, 1024.0f);
      auto nr = h_noise_tex(s.div(nx, 1024.0f), s.div(ny, 1024.0f));
      for (int c = 0; c < 3; ++c) s.let(nr[c]);
      float dr = s.mul(s.mul(s.mul(s.sub(nr[0], 0.5f), sr), ra), hw[0]);
      float dg = s.mul(s.mul(s.mul(s.sub(nr[1], 0.5f), sg), ra), hw[1]);
      float db = s.mul(s.mul(s.mul(s.sub(nr[2], 0.5f), sb), ra), hw[2]);
      Y = s.clamp_r(s.add(Y, dr), 0.0f, s.div(219.06f, 255.0f));
      V_yuv = s.clamp_r(s.add(V_yuv, dg), s.div(-111.96f, 255.0f), s.div(111.96f, 255.0f));
      U_yuv = s.clamp_r(s.add(U_yuv, db), s.div(-111.92f, 255.0f), s.div(111.92f, 255.0f));
      dst[0] = s.clamp01(s.add(s.mul(1.164f, Y), s.mul(1.596f, V_yuv)));
      dst[1] = s.clamp01(s.sub(s.sub(s.mul(1.164f, Y), s.mul(0.813f, V_yuv)), s.mul(0.391f, U_yuv)));
      dst[2] = s.clamp01(s.add(s.mul(1.164f, Y), s.mul(2.018f, U_yuv)));
    }
  }
  return {{dst[0], dst[1], dst[2], 1.0f}, s.valid, {false, false, false, true}};
}

static Out oracle_lb_gamma(const Row &x) {
  F32 s;
  float u = s.let(x[U]), v = s.let(x[V]);
  std::array<float, 3> g1{s.let(x[P6]), s.let(x[P7]), s.let(x[P8])};
  std::array<float, 3> g2{s.let(x[P19]), s.let(x[P20]), s.let(x[P21])};
  std::array<float, 3> g3{s.let(x[P16]), s.let(x[P17]), s.let(x[P18])};
  auto col = h_org(u, v);
  auto dep = h_hp_mask_depth(u, v);
  for (int c = 0; c < 3; ++c) s.let(col[c]);
  s.let(dep[0]);
  std::array<float, 3> dst{col[0], col[1], col[2]};
  if (g1[2] > 0.5f) {
    for (int c = 0; c < 3; ++c) dst[c] = s.pow_pos(col[c], g1[0]);
  }
  if (g2[2] > 0.5f) {
    for (int c = 0; c < 3; ++c) {
      float den = s.add(s.mul(g2[0], s.sub(1.0f, dst[c])), g2[1]);
      dst[c] = s.div(dst[c], den);
    }
  }
  if (g3[2] > 0.5f) {
    for (int c = 0; c < 3; ++c) dst[c] = s.pow_pos(dst[c], g3[0]);
    float th = s.add(s.mul(s.sub(1.0f, g3[1]), 0.45f), 0.4f);
    float den = s.sub(1.0f, th);
    for (int c = 0; c < 3; ++c) {
      float tmp = s.clamp01(s.div(s.sub(dst[c], th), den));
      dst[c] = s.add(dst[c], s.mul(s.mul(s.mul(g3[1], tmp), tmp), 5.0f));
    }
  }
  return {{dst[0], dst[1], dst[2], 1.0f}, s.valid, {false, false, false, true}};
}

static std::array<float, 3> h_bokeh_inv(F32 &s,
                                        const std::array<float, 3> &col,
                                        std::array<float, 3> dst,
                                        const std::array<float, 3> &g1,
                                        const std::array<float, 3> &g2,
                                        const std::array<float, 3> &g3) {
  if (g3[2] > 0.5f) {
    if (g3[1] != 0.0f) {
      float th = s.add(s.mul(s.sub(1.0f, g3[1]), 0.45f), 0.4f);
      float bt = s.div(s.mul(s.sub(1.0f, th), s.sub(1.0f, th)), s.mul(g3[1], 5.0f));
      for (int c = 0; c < 3; ++c) {
        if (dst[c] > th) {
          float rad = s.add(s.mul(bt, s.sub(col[c], th)), s.mul(s.mul(0.25f, bt), bt));
          dst[c] = s.add(s.sub(th, s.mul(0.5f, bt)), s.sqrt_nonneg(rad));
        } else {
          dst[c] = col[c];
        }
      }
    } else {
      dst = col;
    }
    for (int c = 0; c < 3; ++c) dst[c] = s.pow_pos(dst[c], g3[0]);
  }
  if (g2[2] > 0.5f) {
    float g2s = s.add(g2[0], g2[2]);
    for (int c = 0; c < 3; ++c) dst[c] = s.div(s.mul(g2s, dst[c]), s.add(1.0f, s.mul(g2[0], dst[c])));
  }
  if (g1[2] > 0.5f) {
    for (int c = 0; c < 3; ++c) dst[c] = s.pow_pos(dst[c], g1[0]);
  }
  return dst;
}

static Out oracle_lb_gamma_inv(const Row &x) {
  F32 s;
  float u = s.let(x[U]), v = s.let(x[V]);
  std::array<float, 3> g1{s.let(x[P6]), s.let(x[P7]), s.let(x[P8])};
  std::array<float, 3> g2{s.let(x[P19]), s.let(x[P20]), s.let(x[P21])};
  std::array<float, 3> g3{s.let(x[P16]), s.let(x[P17]), s.let(x[P18])};
  float xT = s.let(x[P14]), yT = s.let(x[P15]), ca = s.let(x[P11]), dist = s.let(x[P13]);
  float vw = s.let(x[P0]), vh = s.let(x[P1]);
  if (dist != 0.0f) {
    float dx = s.mul(s.sub(u, 0.5f), 2.0f), dy = s.mul(s.sub(v, 0.5f), 2.0f);
    if (dist >= 0.0f) {
      float ax = std::fabs(dx), ay = std::fabs(dy);
      float dis = s.sqrt_nonneg(s.add(s.mul(ax, ax), s.mul(ay, ay)));
      float ip = s.div(dist, 5.0f);
      dx = s.mul(s.sign(dx), s.sub(ax, s.mul(s.div(ax, s.add(dis, 1.0f)), ip)));
      dy = s.mul(s.sign(dy), s.sub(ay, s.mul(s.div(ay, s.add(dis, 1.0f)), ip)));
    } else {
      float dis = s.sqrt_nonneg(s.add(s.mul(dx, dx), s.mul(dy, dy)));
      float in = s.div(s.sub(0.0f, dist), 20.0f);
      dx = s.sub(dx, s.mul(s.mul(s.mul(dx, dis), dis), in));
      dy = s.sub(dy, s.mul(s.mul(s.mul(dy, dis), dis), in));
    }
    u = s.add(s.div(dx, 2.0f), 0.5f);
    v = s.add(s.div(dy, 2.0f), 0.5f);
  }
  auto col = h_org(u, v);
  for (int c = 0; c < 4; ++c) s.let(col[c]);
  std::array<float, 3> crgb{col[0], col[1], col[2]};
  std::array<float, 3> dst{};
  if (xT > 0.0f || yT > 0.0f) {
    auto rs = h_rad_tex(u, v);
    float focus = std::fabs(s.let(rs[1]));
    float limit = s.mul(ca, focus);
    float ox = s.mul(xT, limit), oy = s.mul(yT, limit);
    float ux = s.mul(u, vw), vy = s.mul(v, vh);
    float rux = s.clamp01(s.div(s.add(ux, ox), vw)), rvy = s.clamp01(s.div(s.add(vy, oy), vh));
    float gux = s.clamp01(s.div(s.add(ux, s.sub(0.0f, ox)), vw)), gvy = s.clamp01(s.div(s.add(vy, s.sub(0.0f, oy)), vh));
    auto rt = h_org(rux, rvy), gt = h_org(gux, gvy);
    for (int c = 0; c < 3; ++c) { s.let(rt[c]); s.let(gt[c]); }
    dst[0] = h_bokeh_inv(s, crgb, {rt[0], rt[1], rt[2]}, g1, g2, g3)[0];
    dst[1] = h_bokeh_inv(s, crgb, {gt[0], gt[1], gt[2]}, g1, g2, g3)[1];
    dst[2] = h_bokeh_inv(s, crgb, crgb, g1, g2, g3)[2];
  } else {
    dst = h_bokeh_inv(s, crgb, crgb, g1, g2, g3);
  }
  return {{dst[0], dst[1], dst[2], col[3]}, s.valid, {false, false, false, true}};
}

static std::array<float, 2> h_coor(F32 &s, float pos) {
  float idx = s.mul(s.clamp01(pos), 65535.0f);
  float y = s.let(std::floor(s.div(idx, 256.0f)));
  float x = s.let(std::floor(s.sub(idx, s.mul(y, 256.0f))));
  return {s.div(s.add(x, 0.5f), 256.0f), s.div(s.add(y, 0.5f), 256.0f)};
}
static std::array<float, 3> h_lut(F32 &s, std::array<float, 3> c, int ch) {
  auto tf = [&](float lg, float md, float sm) -> std::array<float, 3> {
    auto cl = h_coor(s, lg), cs = h_coor(s, sm);
    float dl = s.let(h_curve(cl[0], cl[1])[ch]);
    float ds = s.let(h_curve(cs[0], cs[1])[ch]);
    float dm = s.add(ds, s.div(s.mul(s.sub(dl, ds), s.sub(md, sm)), s.sub(lg, sm)));
    return {dl, dm, ds};
  };
  float r = c[0], g = c[1], b = c[2], dr, dg, db;
  if (r >= g) {
    if (g > b) { auto t = tf(r, g, b); dr = t[0]; dg = t[1]; db = t[2]; }
    else if (b > r) { auto t = tf(b, r, g); db = t[0]; dr = t[1]; dg = t[2]; }
    else if (b > g) { auto t = tf(r, b, g); dr = t[0]; db = t[1]; dg = t[2]; }
    else {
      auto cr = h_coor(s, r), cg = h_coor(s, g);
      dr = s.let(h_curve(cr[0], cr[1])[ch]);
      dg = s.let(h_curve(cg[0], cg[1])[ch]);
      db = dg;
    }
  } else {
    if (r >= b) { auto t = tf(g, r, b); dg = t[0]; dr = t[1]; db = t[2]; }
    else if (b > g) { auto t = tf(b, g, r); db = t[0]; dg = t[1]; dr = t[2]; }
    else { auto t = tf(g, b, r); dg = t[0]; db = t[1]; dr = t[2]; }
  }
  return {dr, dg, db};
}

static Out oracle_lb_src_gamma(const Row &x) {
  F32 s;
  float u = s.let(x[U]), v = s.let(x[V]);
  float deg = s.let(x[P17]);
  std::array<float, 16> mg{}, mi{};
  for (int k = 0; k < 16; ++k) { mg[k] = s.let(x[MG0 + k]); mi[k] = s.let(x[MI0 + k]); }
  float mask = s.let(h_hp_mask_depth(u, v)[0]);
  auto org = h_org(u, v);
  for (int c = 0; c < 3; ++c) s.let(org[c]);
  std::array<float, 4> col{0.f, 0.f, 0.f, 1.f};
  for (int c = 0; c < 3; ++c) {
    auto cc = h_coor(s, org[c]);
    col[c] = s.let(h_curve(cc[0], cc[1])[0]);
  }
  auto col2 = s.mat4_mul(mg, col);
  auto l1 = h_lut(s, {col2[0], col2[1], col2[2]}, 1);
  std::array<float, 3> grgb{s.clamp01(l1[0]), s.clamp01(l1[1]), s.clamp01(l1[2])};

  float gray = s.add(s.add(s.mul(0.299f, grgb[0]), s.mul(0.587f, grgb[1])), s.mul(0.114f, grgb[2]));
  float th = s.add(s.mul(s.sub(1.0f, deg), 0.45f), 0.4f);
  float cw0 = s.clamp01(s.div(s.sub(gray, th), s.sub(1.0f, th)));
  float cw = s.mul(s.mul(s.sub(s.sub(3.0f, cw0), cw0), cw0), cw0);
  float mw = s.sub(1.0f, mask);
  float weight = s.add(s.mul(s.mul(s.mul(s.mul(cw, 1.0f), mw), deg), 5.0f), 1.0f);
  std::array<float, 3> brgb{s.mul(grgb[0], weight), s.mul(grgb[1], weight), s.mul(grgb[2], weight)};

  std::array<float, 3> cb{s.clamp01(brgb[0]), s.clamp01(brgb[1]), s.clamp01(brgb[2])};
  auto l2 = h_lut(s, cb, 3);
  auto inv2 = s.mat4_mul(mi, {l2[0], l2[1], l2[2], 1.0f});
  std::array<float, 3> out{};
  for (int c = 0; c < 3; ++c) {
    auto cc = h_coor(s, inv2[c]);
    out[c] = s.clamp01(s.let(h_curve(cc[0], cc[1])[2]));
  }
  return {{out[0], out[1], out[2], 1.0f}, s.valid, {false, false, false, true}};
}

static void check_api_rejections() {
  lgf::Sampler dummy = [](Expr u, Expr) -> lgf::RGBA { return {u, Expr(0.f), Expr(0.f), Expr(1.f)}; };
  lgf::UVExpr uv{Expr(0.5f), Expr(0.5f)};
  lgf::Vec3 v3{Expr(1.f), Expr(1.f), Expr(1.f)};
  lgf::Vec4 v4{Expr(1.f), Expr(1.f), Expr(1.f), Expr(1.f)};
  lgf::Mat4 m4;
  m4.fill(Expr(0.f));
  bool threw = false;
  try {
    lgf::lb_fuse(lgf::Sampler{}, dummy, dummy, dummy, dummy, dummy, dummy, dummy, uv, uv, uv, uv, v3, v4, Expr(0.f), uv, v3);
  } catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing sampler in lb_fuse must throw");
  threw = false;
  try {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    lgf::lb_gamma(dummy, dummy, {vec, Expr(0.f)}, v3, v3, v3);
  } catch (const std::invalid_argument &) { threw = true; }
  need(threw, "vector Expr in lb_gamma must throw");
  threw = false;
  try {
    lgf::lb_src_gamma(dummy, dummy, lgf::Sampler{}, uv, m4, m4, Expr(0.5f));
  } catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing sampler in lb_src_gamma must throw");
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

  auto tex_fg = [&](Expr u, Expr v) -> lgf::RGBA {
    Expr a = clamp(0.25f + 0.5f * sin(u * 3.0f + v * 2.0f), 0.05f, 0.95f);
    Expr b = clamp(0.35f + 0.4f * cos(v * 4.0f), 0.05f, 0.95f);
    Expr c0 = clamp(0.5f * (u + v), 0.05f, 0.95f);
    Expr al = select(u > 0.4f, 0.6f, 0.0f);
    return {a, b, c0, al};
  };
  auto tex_bg = [&](Expr u, Expr v) -> lgf::RGBA {
    return {0.15f + 0.7f * clamp(u * 0.8f, 0.0f, 1.0f),
            0.2f + 0.6f * clamp(v * 0.9f, 0.0f, 1.0f),
            0.25f + 0.5f * clamp((u + v) * 0.4f, 0.0f, 1.0f), pnan};
  };
  auto tex_org = [&](Expr u, Expr v) -> lgf::RGBA {
    Expr cu = clamp(u, 0.0f, 1.0f);
    Expr cv = clamp(v, 0.0f, 1.0f);
    Expr cuv = clamp(r_mul(r_add(u, v), 0.5f), 0.0f, 1.0f);
    return {r_add(0.1f, r_mul(0.8f, cu)),
            r_add(0.15f, r_mul(0.75f, cv)),
            r_add(0.2f, r_mul(0.6f, cuv)),
            r_add(0.25f, r_mul(0.0625f, floor(r_mul(cu, 8.0f))))};
  };
  auto tex_hp = [&](Expr u, Expr v) -> lgf::RGBA {
    Expr cu = clamp(u, 0.0f, 1.0f);
    Expr cv = clamp(v, 0.0f, 1.0f);
    return {select(u > 0.25f, clamp(r_add(0.3f, r_mul(0.6f, cu)), 0.0f, 1.0f), 0.0f),
            clamp(r_add(0.2f, r_mul(0.6f, cv)), 0.0f, 1.0f),
            clamp(r_add(0.3f, r_mul(0.4f, cu)), 0.0f, 1.0f), pnan};
  };
  auto tex_dp = [&](Expr u, Expr v) -> lgf::RGBA {
    return {clamp(0.1f + 0.8f * u, 0.0f, 1.0f), select(v > 0.6f, 0.5f, 0.0f), pnan, pnan};
  };
  auto tex_hsm = [&](Expr u, Expr /*v*/) -> lgf::RGBA {
    Expr w = 0.4f + 0.5f * clamp(u, 0.0f, 1.0f);
    return {w, w * 0.9f, w * 1.1f, pnan};
  };
  auto tex_noise = [&](Expr u, Expr v) -> lgf::RGBA {
    Expr t1 = abs(u) * 7.0f + abs(v) * 3.0f;
    Expr t2 = abs(u) * 5.0f + abs(v) * 11.0f;
    Expr t3 = abs(u) * 3.0f + abs(v) * 13.0f;
    return {0.3f + 0.4f * (t1 - floor(t1)),
            0.35f + 0.3f * (t2 - floor(t2)),
            0.4f + 0.25f * (t3 - floor(t3)), pnan};
  };
  auto tex_alpha = [&](Expr u, Expr v) -> lgf::RGBA {
    return {select(u + v > 1.0f, 0.7f, 0.0f), pnan, pnan, pnan};
  };
  auto tex_rad = [&](Expr u, Expr v) -> lgf::RGBA {
    return {pnan, 0.5f + 0.4f * sin(u * 4.0f + v * 2.0f), pnan, pnan};
  };
  auto tex_curve = [&](Expr u, Expr v) -> lgf::RGBA {
    Expr xv = clamp(r_add(r_mul(clamp(u, 0.0f, 1.0f), 0.9f), r_mul(clamp(v, 0.0f, 1.0f), 0.1f)), 0.0f, 1.0f);
    return {r_mul(xv, r_add(0.5f, r_mul(0.5f, xv))),
            r_add(0.1f, r_mul(0.8f, xv)),
            r_mul(xv, r_add(0.25f, r_mul(0.75f, xv))),
            r_add(0.05f, r_mul(0.9f, r_mul(xv, xv)))};
  };

  lgf::Result res;
  if (which == 0) {
    res = lgf::lb_fuse(tex_fg, tex_bg, tex_org, tex_hp, tex_dp, tex_hsm, tex_noise, tex_alpha,
                       {rd(U), rd(V)}, {rd(P0), rd(P1)}, {rd(P2), rd(P3)}, {rd(P4), rd(P5)},
                       {rd(P6), rd(P7), rd(P8)}, {rd(P9), rd(P10), rd(P11), rd(P12)},
                       rd(P13), {rd(P14), rd(P15)}, {rd(P16), rd(P17), rd(P18)});
  } else if (which == 1) {
    res = lgf::lb_gamma(tex_org, tex_hp, {rd(U), rd(V)},
                        {rd(P6), rd(P7), rd(P8)}, {rd(P19), rd(P20), rd(P21)}, {rd(P16), rd(P17), rd(P18)});
  } else if (which == 2) {
    res = lgf::lb_gamma_inv(tex_org, tex_rad, {rd(U), rd(V)},
                            {rd(P6), rd(P7), rd(P8)}, {rd(P19), rd(P20), rd(P21)}, {rd(P16), rd(P17), rd(P18)},
                            rd(P14), rd(P15), rd(P11), rd(P13), {rd(P0), rd(P1)});
  } else {
    lgf::Mat4 mg, mi;
    for (int k = 0; k < 16; ++k) { mg[k] = rd(MG0 + k); mi[k] = rd(MI0 + k); }
    res = lgf::lb_src_gamma(tex_org, tex_curve, tex_hp, {rd(U), rd(V)}, mg, mi, rd(P17));
  }

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  Func out("lensblur_gamma_fuse_runtime");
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

  static const char *names[4] = {"lb_fuse", "lb_gamma", "lb_gamma_inv", "lb_src_gamma"};
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = (which == 0) ? oracle_lb_fuse(input[n])
          : (which == 1) ? oracle_lb_gamma(input[n])
          : (which == 2) ? oracle_lb_gamma_inv(input[n])
                         : oracle_lb_src_gamma(input[n]);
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
