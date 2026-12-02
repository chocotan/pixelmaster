#include "../generator/graph/blend_effect_consumers.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace Halide;
namespace cm = pixelmaster::graph::blend_effect_consumers;
using Color = std::array<float, 4>;
constexpr int N = 4129, BOUNDARIES = 33;
constexpr float TOL = 5e-5f;
static const float INF = std::numeric_limits<float>::infinity();
static const float NaNval = std::numeric_limits<float>::quiet_NaN();
static const uint32_t ZERO = 0x00000000u, ONE = 0x3f800000u;

static void need(bool b, const std::string &s) { if (!b) throw std::runtime_error(s); }
static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static void near(float a, float b, const std::string &label) {
  if (std::isnan(b)) { need(std::isnan(a), label + " expected NaN"); return; }
  if (std::isinf(b)) { need(bits(a) == bits(b), label + " expected signed Inf"); return; }
  need(std::isfinite(a) && std::fabs(a - b) <= TOL,
       label + " actual=" + std::to_string(a) + " expected=" + std::to_string(b));
}

// Independent volatile scalar F32 shader arithmetic. Every operation mirrors a
// bounded F32 intermediate; zero divisors match Stage::div's declared domain.
struct F32 {
  bool valid = true;
  float use(float v) { valid = valid && std::isfinite(v); return v; }
  float add(float a, float b) { volatile float r = a + b; return use(r); }
  float sub(float a, float b) { volatile float r = a - b; return use(r); }
  float mul(float a, float b) { volatile float r = a * b; return use(r); }
  float div(float a, float b) {
    const bool nonzero = b != 0.f;
    valid = valid && nonzero;
    volatile float d = nonzero ? b : 1.f;
    volatile float r = a / d;
    return use(r);
  }
  float clamp(float a, float lo, float hi) { return use(std::min(std::max(a, lo), hi)); }
  float sqrt(float a) { volatile float r = std::sqrt(a); return use(r); }
  float sin(float a) { volatile float r = std::sin(a); return use(r); }
  float cos(float a) { volatile float r = std::cos(a); return use(r); }
  float min(float a, float b) { use(a); use(b); return use(std::min(a, b)); }
  float max(float a, float b) { use(a); use(b); return use(std::max(a, b)); }
};
struct Out { Color rgba; bool valid; bool fallback; };

static float mix_oracle(F32 &f, float x, float y, float a) {
  return f.add(f.mul(x, f.sub(1.f, a)), f.mul(y, a));
}
static float smoothstep_oracle(F32 &f, float e0, float e1, float x) {
  float t = f.clamp(f.div(f.sub(x, e0), f.sub(e1, e0)), 0.f, 1.f);
  return f.mul(f.mul(t, t), f.sub(3.f, f.mul(2.f, t)));
}
template<class A, class B>
static float branch(F32 &outer, bool cond, const A &yes, const B &no) {
  if (cond) { F32 a; float v = yes(a); outer.valid = outer.valid && a.valid; return v; }
  F32 b; float v = no(b); outer.valid = outer.valid && b.valid; return v;
}

// ---------- row layouts ----------
// Blend: uv4, edge, degree, offset, src4, dst4, mask4.
enum : int { SU = 0, SV = 1, DU = 2, DV = 3, EDGE = 4, DEG = 5, OFF = 6,
             SRC = 7, DST = 11, MASK = 15, BW = 19 };
// Clone: uv2, duv2, src4, dst4, mask4.
enum : int { CSU = 0, CSV = 1, DUVX = 2, DUVY = 3, CSRC = 4, CDST = 8, CMSK = 12, CW = 16 };
// Symmetric: uv6, edge, angle, src4, dst4.
enum : int { XSU = 0, XSV = 1, XDU = 2, XDV = 3, XD2U = 4, XD2V = 5,
             XEDGE = 6, XANGLE = 7, XSRC = 8, XDST = 12, XW = 16 };

using BlendRow = std::array<float, BW>;
using CloneRow = std::array<float, CW>;
using SymRow = std::array<float, XW>;

// Export selectors and used-channel bits.
enum : uint32_t { U_UV = 1u, U_EDGE = 16u, U_DEG = 32u, U_OFF = 64u,
                  U_SRC = 2u, U_DST = 4u, U_MASK = 8u, U_DUV = 512u,
                  U_REVERSE = 256u, U_DST2 = 1024u, U_ANGLE = 2048u };
static const char *SCHEMA =
  "{\n"
  "  \"format\": 2,\n"
  "  \"byte_order\": \"little-endian U32\",\n"
  "  \"actual\": \"<tag>.u32 column-major: out RGBA4, valid, discarded, then raw row inputs\",\n"
  "  \"oracle\": \"<tag>.oracle.u32 row-major independent volatile-F32 expectations for every row, invalid rows included; records carry output, valid, discarded, used bits, used RGBA, expected sample coordinates and selector\",\n"
  "  \"blend_record\": [\"R\",\"G\",\"B\",\"A\",\"valid\",\"discarded\",\"used\",\"src4\",\"dst4\",\"mask4\",\"srcCoord2\",\"dstCoord2\",\"maskCoord2\",\"selector\"],\n"
  "  \"clone_record\": [\"R\",\"G\",\"B\",\"A\",\"valid\",\"discarded\",\"used\",\"src4\",\"dst4\",\"mask4\",\"srcCoord2\",\"dstCoord2\",\"maskCoord2\",\"selector\"],\n"
  "  \"symmetric_record\": [\"R\",\"G\",\"B\",\"A\",\"valid\",\"discarded\",\"used\",\"src4\",\"dst4\",\"srcCoord2\",\"dstCoord2\",\"dst2Coord2\",\"revCoord2\",\"selector\"],\n"
  "  \"used_bits\": {\"uv\":1,\"src\":2,\"dst\":4,\"mask\":8,\"edge\":16,\"degree\":32,\"offset\":64,\"reverse\":256,\"duv\":512,\"dst2\":1024,\"angle\":2048},\n"
  "  \"guards\": \"blend/clone strict inside is >0 && <1 on every guarded axis; symmetric direct symmetric fetch uses <0||>1 so 0 and 1 are direct\",\n"
  "  \"noise_frontier\": \"symmetric smoothOutsideTexture fract(sin) coordinate probes are exported as trace-only; they are not renormalized or fitted\"\n"
  "}\n";

// ---------- independent oracles ----------
static float mask_oracle(F32 &f, int type, float su, float sv, float du, float dv,
                         float edge, float offset) {
  if (type == 2) return smoothstep_oracle(f, f.sub(offset, edge), offset, f.sub(1.f, du));
  if (type == 3) return smoothstep_oracle(f, f.sub(offset, edge), offset, du);
  if (type == 4) return smoothstep_oracle(f, f.sub(offset, edge), offset, f.sub(1.f, dv));
  if (type == 5) return smoothstep_oracle(f, f.sub(offset, edge), offset, dv);
  if (type == 7)
    return f.sub(1.f, smoothstep_oracle(f, f.sub(.5f, f.div(edge, 2.f)), .5f,
                                        std::fabs(f.sub(su, .5f))));
  if (type == 8)
    return f.sub(1.f, smoothstep_oracle(f, f.sub(.5f, f.div(edge, 2.f)), .5f,
                                        std::fabs(f.sub(sv, .5f))));
  if (type == 9) {
    float ax = smoothstep_oracle(f, f.sub(.5f, f.div(edge, 2.f)), .5f,
                                 std::fabs(f.sub(su, .5f)));
    float ay = smoothstep_oracle(f, f.sub(.5f, f.div(edge, 2.f)), .5f,
                                 std::fabs(f.sub(sv, .5f)));
    return f.sub(1.f, f.max(ax, ay));
  }
  if (type == 10) {
    float dx = f.sub(su, .5f), dy = f.sub(sv, .5f);
    float dist = f.sqrt(f.add(f.mul(dx, dx), f.mul(dy, dy)));
    float inner = f.sub(1.4142f * .5f, f.mul(f.mul(edge, 1.4142f), .5f));
    return f.sub(1.f, smoothstep_oracle(f, inner, 1.4142f * .5f, dist));
  }
  return f.add(1.f, f.mul(edge, 0.f));
}

static float mode_oracle(F32 &f, cm::BlendMode mode, float sr, float dr, float w) {
  switch (mode) {
    case cm::BlendMode::Normal: return mix_oracle(f, dr, sr, w);
    case cm::BlendMode::SoftLight: {
      float temp = branch(f, dr > .25f,
        [&](F32 &a) { return a.sqrt(dr); },
        [&](F32 &b) { return b.mul(b.add(b.mul(b.sub(b.mul(16.f, dr), 12.f), dr), 4.f), dr); });
      float v = branch(f, sr > .5f,
        [&](F32 &a) { return a.add(dr, a.mul(a.sub(a.mul(2.f, sr), 1.f), a.sub(temp, dr))); },
        [&](F32 &b) {
          return b.sub(dr, b.mul(b.mul(b.sub(1.f, b.mul(2.f, sr)), dr), b.sub(1.f, dr)));
        });
      return mix_oracle(f, dr, v, w);
    }
    case cm::BlendMode::Multiply: return mix_oracle(f, dr, f.mul(sr, dr), w);
    case cm::BlendMode::Screen:
      return mix_oracle(f, dr, f.sub(1.f, f.mul(f.sub(1.f, sr), f.sub(1.f, dr))), w);
    case cm::BlendMode::Darken: return mix_oracle(f, dr, f.min(sr, dr), w);
    case cm::BlendMode::Lighten: return mix_oracle(f, dr, f.max(sr, dr), w);
    case cm::BlendMode::Overlay: {
      float v = branch(f, dr > .5f,
        [&](F32 &a) {
          return a.sub(1.f, a.mul(a.mul(2.f, a.sub(1.f, sr)), a.sub(1.f, dr)));
        },
        [&](F32 &b) { return b.mul(b.mul(2.f, sr), dr); });
      return mix_oracle(f, dr, v, w);
    }
    case cm::BlendMode::Dodge: {
      float denom = f.max(f.sub(1.f, sr), .001f);
      return mix_oracle(f, dr, f.clamp(f.div(dr, denom), 0.f, 1.f), w);
    }
  }
  throw std::runtime_error("bad blend mode oracle");
}

static Out blend_oracle(const BlendRow &r, int type, bool reverse, cm::BlendMode mode) {
  F32 f;
  for (int k = 0; k < 4; ++k) f.use(r[k]);
  float edge = f.use(r[EDGE]), degree = f.use(r[DEG]), offset = f.use(r[OFF]);
  if (offset > 0.f) offset = f.sub(1.f, offset);
  float mask_alpha = 1.f;
  if (type == 1) mask_alpha = f.use(r[MASK]);
  if (reverse) mask_alpha = f.sub(1.f, mask_alpha);
  float src[4];
  for (int k = 0; k < 4; ++k) src[k] = f.use(r[SRC + k]);
  float dst[3];
  for (int k = 0; k < 3; ++k) dst[k] = f.use(r[DST + k]);
  const bool inside = r[SU] > 0.f && r[SU] < 1.f && r[SV] > 0.f && r[SV] < 1.f &&
                      mask_alpha > .001f;
  if (!inside) return {{r[DST], r[DST + 1], r[DST + 2], 1.f}, f.valid, true};
  float sma = mask_oracle(f, type, r[SU], r[SV], r[DU], r[DV], edge, offset);
  float w = f.mul(f.mul(f.mul(src[3], mask_alpha), degree), sma);
  float rgb[3];
  for (int c = 0; c < 3; ++c) rgb[c] = mode_oracle(f, mode, src[c], dst[c], w);
  return {{rgb[0], rgb[1], rgb[2], 1.f}, f.valid, false};
}

// Clone uses one source texture at two coordinates. The contract texture callback
// returns row dst only at SrcUV and row src elsewhere; the oracle reproduces that
// selection from the exact F32 coordinates, including NaN and signed-zero rules.
static Out clone_oracle(const CloneRow &r, bool reverse, cm::CloneMode mode) {
  F32 f;
  f.use(r[CSU]); f.use(r[CSV]);
  float dx = f.use(r[DUVX]), dy = f.use(r[DUVY]);
  float alpha = f.use(r[CMSK]);
  if (reverse) alpha = f.sub(1.f, alpha);
  const bool dst_is_dst = !std::isnan(r[CSU]) && !std::isnan(r[CSV]);
  float dst[4], src[4];
  for (int k = 0; k < 4; ++k) dst[k] = f.use(dst_is_dst ? r[CDST + k] : r[CSRC + k]);
  float tx = f.add(r[CSU], dx), ty = f.add(r[CSV], dy);
  const bool inside = tx > 0.f && tx < 1.f && ty > 0.f && ty < 1.f;
  if (!inside) return {{dst[0], dst[1], dst[2], dst[3]}, f.valid, true};
  const bool at_src = (tx == r[CSU]) && (ty == r[CSV]);
  for (int k = 0; k < 4; ++k) src[k] = f.use(at_src ? r[CDST + k] : r[CSRC + k]);
  float rgb[3];
  for (int c = 0; c < 3; ++c) {
    if (mode == cm::CloneMode::Normal) {
      rgb[c] = mix_oracle(f, f.mul(dst[c], dst[3]), src[c], src[3]);
    } else {
      float base, screen;
      if (mode == cm::CloneMode::Multiply)
        base = f.mul(f.mul(src[c], dst[c]), dst[3]);
      else if (mode == cm::CloneMode::Screen) {
        screen = f.sub(1.f, f.mul(f.sub(1.f, src[c]), f.sub(1.f, dst[c])));
        base = f.mul(screen, dst[3]);
      } else if (mode == cm::CloneMode::Darken)
        base = f.mul(f.min(src[c], dst[c]), dst[3]);
      else
        base = f.mul(f.max(src[c], dst[c]), dst[3]);
      rgb[c] = f.add(mix_oracle(f, dst[c], base, src[3]),
                     f.mul(f.mul(src[c], src[3]), f.sub(1.f, dst[3])));
    }
  }
  float result_alpha = f.add(src[3], f.mul(dst[3], f.sub(1.f, src[3])));
  Color out;
  for (int c = 0; c < 3; ++c) out[c] = mix_oracle(f, rgb[c], dst[c], alpha);
  out[3] = mix_oracle(f, result_alpha, dst[3], alpha);
  return {out, f.valid, false};
}

static void blur_oracle(F32 &f, const float value[4], int channels,
                        float u, float v, float out[4]) {
  float dot = f.add(f.mul(u, 12.9898f), f.mul(v, 78.233f));
  float sine = f.sin(dot);
  float scaled = f.mul(sine, 43758.5453f);
  float frac = f.sub(scaled, std::floor(scaled));
  float noise = f.mul(frac, .1f);
  float nu = f.add(u, noise), nv = f.sub(v, noise);
  float sum[4] = {0.f, 0.f, 0.f, 0.f};
  for (int x = -2; x <= 2; ++x)
    for (int y = -2; y <= 2; ++y) {
      f.add(nu, float(x) * .1f);
      f.add(nv, float(y) * .1f);
      for (int k = 0; k < channels; ++k) sum[k] = f.add(sum[k], f.use(value[k]));
    }
  for (int k = 0; k < channels; ++k) out[k] = f.div(sum[k], 25.f);
}

static Out sym_oracle(const SymRow &r) {
  F32 f;
  for (int k = 0; k < 6; ++k) f.use(r[k]);
  float edge_in = f.use(r[XEDGE]), angle_in = f.use(r[XANGLE]);
  float edge = edge_in > 0.f ? edge_in : .5f;
  float angle = angle_in > 0.f ? angle_in : 0.f;
  float radians = f.mul(angle, 0.01745329238474369f);
  float ca = f.cos(radians), sa = f.sin(radians);
  float rotated = f.add(f.mul(f.sub(r[XDU], .5f), ca),
                        f.mul(f.sub(r[XDV], .5f), sa));
  float dst_alpha = smoothstep_oracle(f, f.sub(.5f, edge), f.add(.5f, edge),
                                      f.sub(.5f, rotated));
  // Source fetches dstColor at the first Dst UV before overwriting it.
  for (int k = 0; k < 4; ++k) f.use(r[XDST + k]);
  const bool dst2_out = r[XD2U] < 0.f || r[XD2U] > 1.f ||
                        r[XD2V] < 0.f || r[XD2V] > 1.f;
  float rev[2] = {f.sub(1.f, r[XD2U]), f.sub(1.f, r[XD2V])};
  float dst[4];
  if (dst2_out) blur_oracle(f, r.data() + XDST, 4, rev[0], rev[1], dst);
  else for (int k = 0; k < 4; ++k) dst[k] = f.use(r[XDST + k]);
  const bool src_out = r[XSU] < 0.f || r[XSU] > 1.f ||
                       r[XSV] < 0.f || r[XSV] > 1.f;
  float src[4] = {0.f, 0.f, 0.f, 0.f};
  if (src_out) blur_oracle(f, r.data() + XSRC, 3, r[XSU], r[XSV], src);
  else for (int k = 0; k < 3; ++k) src[k] = f.use(r[XSRC + k]);
  Color out;
  for (int c = 0; c < 3; ++c) out[c] = mix_oracle(f, dst[c], src[c], dst_alpha);
  out[3] = dst[3];
  return {out, f.valid, false};
}

// ---------- row generation ----------
static std::vector<BlendRow> blend_rows() {
  std::mt19937 gen(120); std::uniform_real_distribution<float> unit(0.f, 1.f);
  std::vector<BlendRow> all(N);
  for (int n = 0; n < N; ++n) {
    BlendRow &r = all[n];
    r = BlendRow{.25f, .25f, .75f, .75f, .25f, 1.f, 0.f,
                 .25f, .5f, .75f, 1.f, .1f, .2f, .3f, .4f,
                 1.f, 0.f, 0.f, 1.f};
    if (n >= BOUNDARIES) {
      r[SU] = unit(gen) * 3.f - 1.f; r[SV] = unit(gen) * 3.f - 1.f;
      r[DU] = unit(gen) * 3.f - 1.f; r[DV] = unit(gen) * 3.f - 1.f;
      r[EDGE] = unit(gen) * 1.5f; r[DEG] = unit(gen) * 2.f - .5f;
      r[OFF] = unit(gen) * 2.f - .5f;
      for (int k = SRC; k < SRC + 4; ++k) r[k] = unit(gen) * 2.f - .5f;
      for (int k = DST; k < DST + 4; ++k) r[k] = unit(gen) * 2.f - .5f;
      for (int k = MASK; k < MASK + 4; ++k) r[k] = unit(gen) * 1.5f - .25f;
      if (n % 23 == 0) r[MASK] = INF;
      if (n % 29 == 0) r[SRC + 3] = INF;
      if (n % 31 == 0) r[EDGE] = INF;
      continue;
    }
    switch (n) {
      case 0: r[SU] = 0.f; r[SV] = .5f; break;
      case 1: r[SU] = 1.f; r[SV] = .5f; break;
      case 2: r[SU] = .5f; r[SV] = 0.f; break;
      case 3: r[SU] = .5f; r[SV] = 1.f; break;
      case 4: r[SU] = std::nextafter(0.f, 1.f); r[SV] = std::nextafter(0.f, 1.f); break;
      case 5: r[SU] = std::nextafter(1.f, 0.f); r[SV] = std::nextafter(1.f, 0.f); break;
      case 6: r[SU] = -0.f; r[SV] = -0.f; break;
      case 7: r[SU] = -1.f; r[SV] = 2.f; break;
      case 8: r[SU] = INF; r[SV] = -INF; break;
      case 9: r[SU] = NaNval; r[SV] = .5f; break;
      case 10: r[EDGE] = 0.f; break;
      case 11: r[EDGE] = INF; break;
      case 12: r[EDGE] = -0.f; break;
      case 13: r[DEG] = 0.f; break;
      case 14: r[DEG] = 1.f; break;
      case 15: r[DEG] = -1.f; break;
      case 16: r[DEG] = 1e38f; break;
      case 17: r[OFF] = 0.f; break;
      case 18: r[OFF] = -0.f; break;
      case 19: r[OFF] = .5f; break;
      case 20: r[OFF] = 1.f; break;
      case 21: r[OFF] = -1.f; break;
      case 22: r[OFF] = INF; break;
      case 23: r[MASK] = 0.f; break;
      case 24: r[MASK] = .001f; break;
      case 25: r[MASK] = std::nextafter(.001f, 1.f); break;
      case 26: r[MASK] = 1.f; break;
      case 27: r[MASK] = -0.f; break;
      case 28: r[SRC + 3] = -0.f; break;
      case 29: r[SRC + 3] = INF; break;
      case 30: r[SRC] = NaNval; r[SRC + 1] = -INF; r[SRC + 2] = INF; break;
      case 31: r[DST] = -0.f; r[DST + 1] = 0.f; r[DST + 2] = -0.f; break;
      case 32: r[DST + 3] = INF; break; // BlendEffect never reads dst alpha.
    }
  }
  return all;
}

static std::vector<CloneRow> clone_rows() {
  std::mt19937 gen(220); std::uniform_real_distribution<float> unit(0.f, 1.f);
  std::vector<CloneRow> all(N);
  for (int n = 0; n < N; ++n) {
    CloneRow &r = all[n];
    r = CloneRow{.25f, .25f, .1f, .1f, .25f, .5f, .75f, 1.f,
                 .1f, .2f, .3f, .4f, 1.f, 0.f, 0.f, 1.f};
    if (n >= BOUNDARIES) {
      r[CSU] = unit(gen) * 3.f - 1.f; r[CSV] = unit(gen) * 3.f - 1.f;
      r[DUVX] = unit(gen) * 2.f - 1.f; r[DUVY] = unit(gen) * 2.f - 1.f;
      for (int k = CSRC; k < CSRC + 4; ++k) r[k] = unit(gen) * 2.f - .5f;
      for (int k = CDST; k < CDST + 4; ++k) r[k] = unit(gen) * 2.f - .5f;
      for (int k = CMSK; k < CMSK + 4; ++k) r[k] = unit(gen) * 1.5f - .25f;
      if (n % 23 == 0) r[CMSK] = INF;
      if (n % 29 == 0) r[CSRC + 3] = INF;
      if (n % 31 == 0) r[CDST + 3] = INF;
      continue;
    }
    switch (n) {
      case 0: r[DUVX] = 0.f; r[DUVY] = 0.f; break;
      case 1: r[CSU] = .5f; r[DUVX] = -.5f; break;
      case 2: r[CSU] = .75f; r[DUVX] = .25f; break;
      case 3: r[CSU] = 0.f; r[DUVX] = std::nextafter(0.f, 1.f); break;
      case 4: r[CSU] = 0.f; break;
      case 5: r[CSU] = 1.f; r[DUVX] = -.1f; break;
      case 6: r[CSU] = -0.f; r[CSV] = -0.f; break;
      case 7: r[CSU] = -1.f; break;
      case 8: r[CSU] = 2.f; break;
      case 9: r[CSV] = 0.f; r[DUVY] = 0.f; break;
      case 10: r[CSV] = 1.f; r[DUVY] = 0.f; break;
      case 11: r[DUVX] = INF; break;
      case 12: r[DUVY] = -INF; break;
      case 13: r[DUVX] = NaNval; break;
      case 14: r[CSRC + 3] = 0.f; break;
      case 15: r[CSRC + 3] = 1.f; break;
      case 16: r[CSRC + 3] = -0.f; break;
      case 17: r[CSRC + 3] = INF; break;
      case 18: r[CDST + 3] = 0.f; break;
      case 19: r[CDST + 3] = 1.f; break;
      case 20: r[CDST + 3] = -0.f; break;
      case 21: r[CDST + 3] = INF; break;
      case 22: r[CSRC] = 0.f; r[CSRC + 1] = 0.f; r[CSRC + 2] = 0.f; break;
      case 23: r[CSRC] = 1.f; r[CSRC + 1] = 1.f; r[CSRC + 2] = 1.f; break;
      case 24: r[CSRC] = -0.f; break;
      case 25: r[CSRC] = INF; break;
      case 26: r[CMSK] = 0.f; break;
      case 27: r[CMSK] = 1.f; break;
      case 28: r[CMSK] = .001f; break;
      case 29: r[CMSK] = std::nextafter(.001f, 1.f); break;
      case 30: r[CMSK] = -0.f; break;
      case 31: r[CMSK] = INF; break;
      case 32: r[CSU] = NaNval; break;
    }
  }
  return all;
}

static std::vector<SymRow> sym_rows() {
  std::mt19937 gen(320); std::uniform_real_distribution<float> unit(0.f, 1.f);
  std::vector<SymRow> all(N);
  for (int n = 0; n < N; ++n) {
    SymRow &r = all[n];
    r = SymRow{.25f, .25f, .25f, .25f, .25f, .25f, .25f, 0.f,
               .25f, .5f, .75f, 1.f, .1f, .2f, .3f, .4f};
    if (n >= BOUNDARIES) {
      for (int k = 0; k < 6; ++k) r[k] = unit(gen) * 3.f - 1.f;
      r[XEDGE] = unit(gen) * 1.5f; r[XANGLE] = unit(gen) * 400.f - 100.f;
      for (int k = XSRC; k < XSRC + 4; ++k) r[k] = unit(gen) * 2.f - .5f;
      for (int k = XDST; k < XDST + 4; ++k) r[k] = unit(gen) * 2.f - .5f;
      if (n % 23 == 0) r[XD2U] = unit(gen) * 2.4f - .2f;
      if (n % 29 == 0) r[XEDGE] = INF;
      if (n % 31 == 0) r[XSRC] = INF;
      continue;
    }
    switch (n) {
      case 0: r[XSU] = 0.f; break;
      case 1: r[XSU] = 1.f; break;
      case 2: r[XSU] = std::nextafter(0.f, 1.f); r[XSV] = std::nextafter(1.f, 0.f); break;
      case 3: r[XSU] = -0.f; r[XSV] = -0.f; break;
      case 4: r[XSU] = -1.f; break;
      case 5: r[XSU] = 2.f; break;
      case 6: r[XDU] = 0.f; break;
      case 7: r[XDU] = 1.f; break;
      case 8: r[XDU] = -0.f; break;
      case 9: r[XDV] = 1.f; break;
      case 10: r[XD2U] = 0.f; break;
      case 11: r[XD2U] = 1.f; break;
      case 12: r[XD2U] = std::nextafter(0.f, 1.f); break;
      case 13: r[XD2U] = std::nextafter(1.f, 0.f); break;
      case 14: r[XD2U] = -0.f; break;
      case 15: r[XD2V] = -0.f; break;
      case 16: r[XD2U] = -.5f; break;
      case 17: r[XD2V] = 1.5f; break;
      case 18: r[XD2U] = INF; break;
      case 19: r[XD2V] = -INF; break;
      case 20: r[XD2U] = NaNval; break;
      case 21: r[XEDGE] = 0.f; break;
      case 22: r[XEDGE] = -0.f; break;
      case 23: r[XEDGE] = std::nextafter(0.f, 1.f); break;
      case 24: r[XEDGE] = INF; break;
      case 25: r[XANGLE] = 0.f; break;
      case 26: r[XANGLE] = -0.f; break;
      case 27: r[XANGLE] = 90.f; break;
      case 28: r[XANGLE] = 180.f; break;
      case 29: r[XANGLE] = INF; break;
      case 30: r[XANGLE] = NaNval; break;
      case 31: r[XDST + 3] = -0.f; break;
      case 32: r[XSRC + 3] = INF; break; // Symmetric never reads src alpha.
    }
  }
  return all;
}

// ---------- exports ----------
static void dump(const std::string &dir, const std::string &tag, const Buffer<float> &a,
                 int length, int cols) {
  if (dir.empty()) return;
  std::string path = dir + "/" + tag + ".u32";
  std::ofstream binary(path, std::ios::binary);
  need(bool(binary), "cannot export backend data");
  for (int k = 0; k < cols; ++k)
    for (int n = 0; n < length; ++n) {
      uint32_t b = bits(a(n, k));
      binary.write(reinterpret_cast<const char *>(&b), 4);
    }
  binary.close();
  need(!binary.fail(), "cannot close backend export");
  need(std::filesystem::file_size(path) == std::size_t(length) * std::size_t(cols) * 4u,
       tag + " actual export byte length");
}
template <size_t W>
static void write_oracle(const std::string &dir, const std::string &tag,
                         const std::vector<std::array<uint32_t, W>> &rows) {
  if (dir.empty()) return;
  std::string path = dir + "/" + tag + ".oracle.u32";
  std::ofstream binary(path, std::ios::binary);
  need(bool(binary), "cannot export oracle data");
  for (const auto &row : rows)
    binary.write(reinterpret_cast<const char *>(row.data()), std::streamsize(4 * W));
  binary.close();
  need(!binary.fail(), tag + " oracle export close");
  need(std::filesystem::file_size(path) == rows.size() * 4u * W,
       tag + " oracle export byte length");
}
static void write_schema(const std::string &dir) {
  if (dir.empty()) return;
  std::string path = dir + "/export-schema.json";
  std::ofstream json(path, std::ios::binary);
  need(bool(json), "cannot export schema");
  json.write(SCHEMA, std::streamsize(std::strlen(SCHEMA)));
  json.close();
  need(!json.fail(), "schema export close");
  need(std::filesystem::file_size(path) == std::strlen(SCHEMA), "schema export byte length");
}
static void schedule(Func &f, Var x, const Target &target) {
  if (target.has_gpu_feature()) { Var xo, xi; f.gpu_tile(x, xo, xi, 64, TailStrategy::GuardWithIf); }
  else f.vectorize(x, 8, TailStrategy::GuardWithIf);
}

// ---------- runners ----------
static void run_blend(cm::BlendMode mode, int type, bool reverse, int length,
                      const Target &target, const std::string &dir) {
  auto input = blend_rows();
  Buffer<float> data(BW, N);
  for (int n = 0; n < N; ++n) for (int k = 0; k < BW; ++k) data(k, n) = input[n][k];
  ImageParam in(Float(32), 2); in.set(data);
  Var x("x"), c("c");
  auto rd = [&](int k) -> Expr { return in(k, x); };
  auto src = [&](Expr, Expr) -> cm::RGBA { return {rd(SRC), rd(SRC + 1), rd(SRC + 2), rd(SRC + 3)}; };
  auto dst = [&](Expr, Expr) -> cm::RGBA { return {rd(DST), rd(DST + 1), rd(DST + 2), rd(DST + 3)}; };
  auto mask = [&](Expr, Expr) -> cm::RGBA { return {rd(MASK), rd(MASK + 1), rd(MASK + 2), rd(MASK + 3)}; };
  cm::Result result = cm::blend_effect(src, dst, mask, {rd(SU), rd(SV)}, {rd(DU), rd(DV)},
                                       type, reverse, rd(EDGE), rd(DEG), rd(OFF), mode);
  std::vector<Expr> values(result.rgba.begin(), result.rgba.end());
  values.push_back(cast<float>(result.valid));
  values.push_back(cast<float>(result.discarded));
  for (int k = 0; k < BW; ++k) values.push_back(rd(k));
  std::string tag = "blend_m" + std::to_string(int(mode)) + "_t" + std::to_string(type) +
                    "_r" + (reverse ? "1" : "0") + "_N" + std::to_string(length);
  Func out(tag); out(x, c) = mux(c, values); schedule(out, x, target);
  Buffer<float> actual(length, int(values.size()));
  out.realize(actual, target); actual.copy_to_host();
  dump(dir, tag, actual, length, int(values.size()));
  std::vector<std::array<uint32_t, 27>> rows;
  uint32_t used = U_UV | U_EDGE | U_DEG | U_OFF | U_SRC | U_DST;
  if (type == 1) used |= U_MASK;
  if (reverse) used |= U_REVERSE;
  int valid_count = 0, fallback_count = 0;
  for (int n = 0; n < length; ++n) {
    for (int k = 0; k < BW; ++k)
      need(bits(actual(n, 6 + k)) == bits(input[n][k]), tag + " input bits");
    Out e = blend_oracle(input[n], type, reverse, mode);
    if (n == 0) need(e.fallback, tag + " strict-inside guard-false witness");
    if (type == 1 && !reverse && (n == 24 || n == 25))
      need(e.fallback == !(input[n][MASK] > .001f), tag + " mask>.001 boundary witness");
    need(bits(actual(n, 4)) == (e.valid ? ONE : ZERO), tag + " valid row " + std::to_string(n));
    need(bits(actual(n, 5)) == ZERO, tag + " fallback is not a discard");
    need(bits(actual(n, 3)) == ONE, tag + " A must be literal 1");
    if (e.fallback) {
      ++fallback_count;
      for (int k = 0; k < 3; ++k)
        need(bits(actual(n, k)) == bits(input[n][DST + k]), tag + " outside dst copy");
    } else if (e.valid) {
      for (int k = 0; k < 4; ++k) near(actual(n, k), e.rgba[k], tag + " rgba row " + std::to_string(n));
      ++valid_count;
    }
    std::array<uint32_t, 27> rec{};
    for (int k = 0; k < 4; ++k) rec[k] = bits(e.rgba[k]);
    rec[4] = e.valid ? ONE : ZERO; rec[5] = ZERO; rec[6] = used;
    for (int k = 0; k < 4; ++k) rec[7 + k] = bits(input[n][SRC + k]);
    for (int k = 0; k < 3; ++k) rec[11 + k] = bits(input[n][DST + k]);
    if (type == 1) rec[15] = bits(input[n][MASK]);
    rec[16] = bits(input[n][SU]); rec[17] = bits(input[n][SV]);
    rec[18] = bits(input[n][DU]); rec[19] = bits(input[n][DV]);
    if (type == 1) { rec[20] = bits(input[n][SU]); rec[21] = bits(input[n][SV]); }
    rec[26] = uint32_t(int(mode)) | (uint32_t(type) << 8) | (reverse ? 1u << 16 : 0u);
    rows.push_back(rec);
  }
  write_oracle(dir, tag, rows);
  need(valid_count > 0 || fallback_count == length, tag + " no valid rows");
}

static void run_clone(cm::CloneMode mode, bool reverse, int length,
                      const Target &target, const std::string &dir) {
  auto input = clone_rows();
  Buffer<float> data(CW, N);
  for (int n = 0; n < N; ++n) for (int k = 0; k < CW; ++k) data(k, n) = input[n][k];
  ImageParam in(Float(32), 2); in.set(data);
  Var x("x"), c("c");
  auto rd = [&](int k) -> Expr { return in(k, x); };
  auto src_uv = [&]() { return cm::UV{rd(CSU), rd(CSV)}; };
  cm::UV at = src_uv();
  auto source = [&](Expr u, Expr v) -> cm::RGBA {
    Expr at_src = (u == at[0]) && (v == at[1]);
    return {Halide::select(at_src, rd(CDST), rd(CSRC)),
            Halide::select(at_src, rd(CDST + 1), rd(CSRC + 1)),
            Halide::select(at_src, rd(CDST + 2), rd(CSRC + 2)),
            Halide::select(at_src, rd(CDST + 3), rd(CSRC + 3))};
  };
  auto mask = [&](Expr, Expr) -> cm::RGBA { return {rd(CMSK), rd(CMSK + 1), rd(CMSK + 2), rd(CMSK + 3)}; };
  cm::Result result = cm::clone_stamp_blend_effect(source, mask, at, reverse,
                                                   rd(DUVX), rd(DUVY), mode);
  std::vector<Expr> values(result.rgba.begin(), result.rgba.end());
  values.push_back(cast<float>(result.valid));
  values.push_back(cast<float>(result.discarded));
  for (int k = 0; k < CW; ++k) values.push_back(rd(k));
  std::string tag = "clone_m" + std::to_string(int(mode)) + "_r" + (reverse ? "1" : "0") +
                    "_N" + std::to_string(length);
  Func out(tag); out(x, c) = mux(c, values); schedule(out, x, target);
  Buffer<float> actual(length, int(values.size()));
  out.realize(actual, target); actual.copy_to_host();
  dump(dir, tag, actual, length, int(values.size()));
  std::vector<std::array<uint32_t, 27>> rows;
  uint32_t used = U_UV | U_DUV | U_SRC | U_DST | U_MASK;
  if (reverse) used |= U_REVERSE;
  int valid_count = 0;
  for (int n = 0; n < length; ++n) {
    for (int k = 0; k < CW; ++k)
      need(bits(actual(n, 6 + k)) == bits(input[n][k]), tag + " input bits");
    Out e = clone_oracle(input[n], reverse, mode);
    if (n == 7) need(e.fallback, tag + " texcoordD outside witness");
    need(bits(actual(n, 4)) == (e.valid ? ONE : ZERO), tag + " valid row " + std::to_string(n));
    need(bits(actual(n, 5)) == ZERO, tag + " fallback is not a discard");
    const bool dst_is_dst = !std::isnan(input[n][CSU]) && !std::isnan(input[n][CSV]);
    if (e.fallback)
      for (int k = 0; k < 4; ++k)
        need(bits(actual(n, k)) == bits(input[n][dst_is_dst ? CDST + k : CSRC + k]),
             tag + " outside source copy");
    else if (e.valid) {
      for (int k = 0; k < 4; ++k) near(actual(n, k), e.rgba[k], tag + " rgba row " + std::to_string(n));
      ++valid_count;
    }
    std::array<uint32_t, 27> rec{};
    for (int k = 0; k < 4; ++k) rec[k] = bits(e.rgba[k]);
    rec[4] = e.valid ? ONE : ZERO; rec[5] = ZERO; rec[6] = used;
    F32 txo; float tx = txo.add(input[n][CSU], input[n][DUVX]);
    F32 tyo; float ty = tyo.add(input[n][CSV], input[n][DUVY]);
    bool at_src = tx == input[n][CSU] && ty == input[n][CSV];
    for (int k = 0; k < 4; ++k) rec[7 + k] = bits(at_src ? input[n][CDST + k] : input[n][CSRC + k]);
    for (int k = 0; k < 4; ++k) rec[11 + k] = bits(dst_is_dst ? input[n][CDST + k] : input[n][CSRC + k]);
    rec[15] = bits(input[n][CMSK]);
    rec[16] = bits(tx); rec[17] = bits(ty);
    rec[18] = bits(input[n][CSU]); rec[19] = bits(input[n][CSV]);
    rec[20] = bits(input[n][CSU]); rec[21] = bits(input[n][CSV]);
    rec[26] = uint32_t(int(mode)) | (reverse ? 1u << 16 : 0u);
    rows.push_back(rec);
  }
  write_oracle(dir, tag, rows);
  need(valid_count > 0, tag + " no valid rows");
}

static void run_sym(int length, const Target &target, const std::string &dir) {
  auto input = sym_rows();
  Buffer<float> data(XW, N);
  for (int n = 0; n < N; ++n) for (int k = 0; k < XW; ++k) data(k, n) = input[n][k];
  ImageParam in(Float(32), 2); in.set(data);
  Var x("x"), c("c");
  auto rd = [&](int k) -> Expr { return in(k, x); };
  auto src = [&](Expr, Expr) -> cm::RGBA { return {rd(XSRC), rd(XSRC + 1), rd(XSRC + 2), rd(XSRC + 3)}; };
  auto dst = [&](Expr, Expr) -> cm::RGBA { return {rd(XDST), rd(XDST + 1), rd(XDST + 2), rd(XDST + 3)}; };
  cm::Result result = cm::symmetric_blend_effect(
      src, dst, {rd(XSU), rd(XSV)}, {rd(XDU), rd(XDV)}, {rd(XD2U), rd(XD2V)},
      rd(XEDGE), rd(XANGLE));
  std::vector<Expr> values(result.rgba.begin(), result.rgba.end());
  values.push_back(cast<float>(result.valid));
  values.push_back(cast<float>(result.discarded));
  for (int k = 0; k < XW; ++k) values.push_back(rd(k));
  std::string tag = "sym_N" + std::to_string(length);
  Func out(tag); out(x, c) = mux(c, values); schedule(out, x, target);
  Buffer<float> actual(length, int(values.size()));
  out.realize(actual, target); actual.copy_to_host();
  dump(dir, tag, actual, length, int(values.size()));
  std::vector<std::array<uint32_t, 25>> rows;
  const uint32_t used = U_UV | U_EDGE | U_ANGLE | U_SRC | U_DST | U_DST2;
  int valid_count = 0;
  for (int n = 0; n < length; ++n) {
    for (int k = 0; k < XW; ++k)
      need(bits(actual(n, 6 + k)) == bits(input[n][k]), tag + " input bits");
    Out e = sym_oracle(input[n]);
    need(bits(actual(n, 4)) == (e.valid ? ONE : ZERO), tag + " valid row " + std::to_string(n));
    need(bits(actual(n, 5)) == ZERO, tag + " symmetric never discards");
    const bool dst2_out = input[n][XD2U] < 0.f || input[n][XD2U] > 1.f ||
                          input[n][XD2V] < 0.f || input[n][XD2V] > 1.f;
    if (!dst2_out) // Direct dst fetch: alpha is an actual source-copied channel.
      need(bits(actual(n, 3)) == bits(input[n][XDST + 3]), tag + " direct dst alpha copy");
    if (e.valid) {
      for (int k = 0; k < 4; ++k) near(actual(n, k), e.rgba[k], tag + " rgba row " + std::to_string(n));
      ++valid_count;
    }
    std::array<uint32_t, 25> rec{};
    for (int k = 0; k < 4; ++k) rec[k] = bits(e.rgba[k]);
    rec[4] = e.valid ? ONE : ZERO; rec[5] = ZERO; rec[6] = used;
    for (int k = 0; k < 4; ++k) rec[7 + k] = bits(input[n][XSRC + k]);
    for (int k = 0; k < 4; ++k) rec[11 + k] = bits(input[n][XDST + k]);
    rec[15] = bits(input[n][XSU]); rec[16] = bits(input[n][XSV]);
    rec[17] = bits(input[n][XD2U]); rec[18] = bits(input[n][XD2V]);
    rec[19] = bits(1.f - input[n][XD2U]); rec[20] = bits(1.f - input[n][XD2V]);
    rec[21] = bits(input[n][XDU]); rec[22] = bits(input[n][XDV]);
    rec[23] = 0u; rec[24] = 0u;
    rows.push_back(rec);
  }
  write_oracle(dir, tag, rows);
  need(valid_count > 0, tag + " no valid rows");
}

// ---------- coordinate probes (caller-supplied callback behavior) ----------
static void run_probes(const Target &target, const std::string &dir) {
  Var x("x"), c("c"), xo, xi;
  auto sched = [&](Func &f) { schedule(f, x, target); };

  // Blend source coordinate: Normal weight 1, output equals the src UV.
  {
    std::vector<BlendRow> input(8);
    for (int n = 0; n < 8; ++n) {
      float u = .1f + .1f * n, v = .15f + .07f * n;
      input[n] = BlendRow{u, v, .2f + .05f * n, .3f + .03f * n, .25f, 1.f, 0.f,
                          .25f, .5f, .75f, 1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
    Buffer<float> data(BW, 8);
    for (int n = 0; n < 8; ++n) for (int k = 0; k < BW; ++k) data(k, n) = input[n][k];
    ImageParam in(Float(32), 2); in.set(data);
    auto rd = [&](int k) -> Expr { return in(k, x); };
    auto src = [](Expr u, Expr v) -> cm::RGBA { return {u, v, Expr(0.f), Expr(1.f)}; };
    auto zero = [](Expr, Expr) -> cm::RGBA { return {Expr(0.f), Expr(0.f), Expr(0.f), Expr(1.f)}; };
    auto one = [](Expr, Expr) -> cm::RGBA { return {Expr(1.f), Expr(0.f), Expr(0.f), Expr(1.f)}; };
    cm::Result r = cm::blend_effect(src, zero, one, {rd(SU), rd(SV)}, {rd(DU), rd(DV)},
                                    0, false, rd(EDGE), rd(DEG), rd(OFF), cm::BlendMode::Normal);
    std::vector<Expr> values(r.rgba.begin(), r.rgba.end());
    values.push_back(cast<float>(r.valid)); values.push_back(cast<float>(r.discarded));
    for (int k = 0; k < BW; ++k) values.push_back(rd(k));
    Func out("blendcoord_src"); out(x, c) = mux(c, values); sched(out);
    Buffer<float> a(8, int(values.size())); out.realize(a, target); a.copy_to_host();
    dump(dir, "blendcoord_src", a, 8, int(values.size()));
    for (int n = 0; n < 8; ++n) {
      need(bits(a(n, 4)) == ONE && bits(a(n, 5)) == ZERO, "blendcoord src flag");
      near(a(n, 0), input[n][SU], "blendcoord src u");
      near(a(n, 1), input[n][SV], "blendcoord src v");
      need(bits(a(n, 2)) == ZERO && bits(a(n, 3)) == ONE, "blendcoord src constant");
    }
  }
  // Blend destination coordinate: degree 0 makes the weight exactly zero.
  {
    std::vector<BlendRow> ba = blend_rows();
    std::vector<BlendRow> input(ba.begin(), ba.begin() + 8);
    for (auto &r : input) { r[SU] = .3f; r[SV] = .4f; r[DEG] = 0.f; }
    Buffer<float> data(BW, 8);
    for (int n = 0; n < 8; ++n) for (int k = 0; k < BW; ++k) data(k, n) = input[n][k];
    ImageParam in(Float(32), 2); in.set(data);
    auto rd = [&](int k) -> Expr { return in(k, x); };
    auto src = [](Expr, Expr) -> cm::RGBA { return {Expr(0.f), Expr(0.f), Expr(0.f), Expr(1.f)}; };
    auto dst = [](Expr u, Expr v) -> cm::RGBA { return {u, v, Expr(0.f), Expr(1.f)}; };
    auto one = [](Expr, Expr) -> cm::RGBA { return {Expr(1.f), Expr(0.f), Expr(0.f), Expr(1.f)}; };
    cm::Result r = cm::blend_effect(src, dst, one, {rd(SU), rd(SV)}, {rd(DU), rd(DV)},
                                    0, false, rd(EDGE), rd(DEG), rd(OFF), cm::BlendMode::Normal);
    std::vector<Expr> values(r.rgba.begin(), r.rgba.end());
    values.push_back(cast<float>(r.valid)); values.push_back(cast<float>(r.discarded));
    for (int k = 0; k < BW; ++k) values.push_back(rd(k));
    Func out("blendcoord_dst"); out(x, c) = mux(c, values); sched(out);
    Buffer<float> a(8, int(values.size())); out.realize(a, target); a.copy_to_host();
    dump(dir, "blendcoord_dst", a, 8, int(values.size()));
    for (int n = 0; n < 8; ++n) {
      need(bits(a(n, 4)) == ONE && bits(a(n, 5)) == ZERO, "blendcoord dst flag");
      near(a(n, 0), input[n][DU], "blendcoord dst u");
      near(a(n, 1), input[n][DV], "blendcoord dst v");
      need(bits(a(n, 2)) == ZERO && bits(a(n, 3)) == ONE, "blendcoord dst constant");
    }
  }

  // Clone coordinates: SrcUV destination fetch and texcoordD painted fetch.
  {
    auto rows = clone_rows();
    for (int n = 0; n < 8; ++n) {
      rows[n][CSU] = .2f + .05f * n; rows[n][CSV] = .3f + .04f * n;
      rows[n][DUVX] = .1f; rows[n][DUVY] = .05f;
    }
    Buffer<float> data(CW, N);
    for (int n = 0; n < N; ++n) for (int k = 0; k < CW; ++k) data(k, n) = rows[n][k];
    ImageParam in(Float(32), 2); in.set(data);
    auto rd = [&](int k) -> Expr { return in(k, x); };
    auto src = [](Expr u, Expr v) -> cm::RGBA { return {u, v, Expr(0.f), Expr(1.f)}; };
    auto m0 = [](Expr, Expr) -> cm::RGBA { return {Expr(0.f), Expr(0.f), Expr(0.f), Expr(1.f)}; };
    auto m1 = [](Expr, Expr) -> cm::RGBA { return {Expr(1.f), Expr(0.f), Expr(0.f), Expr(1.f)}; };
    cm::Result r0 = cm::clone_stamp_blend_effect(src, m0, {rd(CSU), rd(CSV)}, false,
                                                 rd(DUVX), rd(DUVY), cm::CloneMode::Normal);
    std::vector<Expr> values(r0.rgba.begin(), r0.rgba.end());
    values.push_back(cast<float>(r0.valid)); values.push_back(cast<float>(r0.discarded));
    for (int k = 0; k < CW; ++k) values.push_back(rd(k));
    Func out("clonecoord_dst"); out(x, c) = mux(c, values); sched(out);
    Buffer<float> a(8, int(values.size())); out.realize(a, target); a.copy_to_host();
    dump(dir, "clonecoord_dst", a, 8, int(values.size()));
    for (int n = 0; n < 8; ++n) {
      need(bits(a(n, 4)) == ONE && bits(a(n, 5)) == ZERO, "clonecoord dst flag");
      near(a(n, 0), rows[n][CSU] + rows[n][DUVX], "clonecoord painted u");
      near(a(n, 1), rows[n][CSV] + rows[n][DUVY], "clonecoord painted v");
      need(bits(a(n, 2)) == ZERO && bits(a(n, 3)) == ONE, "clonecoord painted constant");
    }
    cm::Result r1 = cm::clone_stamp_blend_effect(src, m1, {rd(CSU), rd(CSV)}, false,
                                                 rd(DUVX), rd(DUVY), cm::CloneMode::Normal);
    std::vector<Expr> v1(r1.rgba.begin(), r1.rgba.end());
    v1.push_back(cast<float>(r1.valid)); v1.push_back(cast<float>(r1.discarded));
    for (int k = 0; k < CW; ++k) v1.push_back(rd(k));
    Func o1("clonecoord_src"); o1(x, c) = mux(c, v1); sched(o1);
    Buffer<float> b(8, int(v1.size())); o1.realize(b, target); b.copy_to_host();
    dump(dir, "clonecoord_src", b, 8, int(v1.size()));
    for (int n = 0; n < 8; ++n) {
      need(bits(b(n, 4)) == ONE && bits(b(n, 5)) == ZERO, "clonecoord src flag");
      need(bits(b(n, 0)) == bits(rows[n][CSU]) && bits(b(n, 1)) == bits(rows[n][CSV]),
           "clonecoord dst coordinate copy");
      need(bits(b(n, 3)) == ONE, "clonecoord dst alpha");
    }
  }

  // Symmetric direct symmetric fetch uses (1-Dst2) and the first Dst rotation.
  {
    auto rows = sym_rows();
    for (int n = 0; n < 8; ++n) {
      rows[n][XSU] = .4f; rows[n][XSV] = .35f;
      rows[n][XDU] = 1.5f; rows[n][XDV] = .3f;
      rows[n][XD2U] = .2f + .05f * n; rows[n][XD2V] = .25f + .04f * n;
      rows[n][XEDGE] = .25f; rows[n][XANGLE] = 0.f;
    }
    Buffer<float> data(XW, N);
    for (int n = 0; n < N; ++n) for (int k = 0; k < XW; ++k) data(k, n) = rows[n][k];
    ImageParam in(Float(32), 2); in.set(data);
    auto rd = [&](int k) -> Expr { return in(k, x); };
    auto src = [](Expr u, Expr v) -> cm::RGBA { return {u, v, Expr(0.f), Expr(1.f)}; };
    auto dst = [](Expr u, Expr v) -> cm::RGBA { return {u, v, Expr(0.f), Expr(1.f)}; };
    cm::Result r = cm::symmetric_blend_effect(src, dst, {rd(XSU), rd(XSV)},
      {rd(XDU), rd(XDV)}, {rd(XD2U), rd(XD2V)}, rd(XEDGE), rd(XANGLE));
    std::vector<Expr> values(r.rgba.begin(), r.rgba.end());
    values.push_back(cast<float>(r.valid)); values.push_back(cast<float>(r.discarded));
    for (int k = 0; k < XW; ++k) values.push_back(rd(k));
    Func out("symcoord_rev"); out(x, c) = mux(c, values); sched(out);
    Buffer<float> a(8, int(values.size())); out.realize(a, target); a.copy_to_host();
    dump(dir, "symcoord_rev", a, 8, int(values.size()));
    for (int n = 0; n < 8; ++n) {
      need(bits(a(n, 4)) == ONE && bits(a(n, 5)) == ZERO, "symcoord rev flag");
      near(a(n, 0), 1.f - rows[n][XD2U], "symcoord rev u");
      near(a(n, 1), 1.f - rows[n][XD2V], "symcoord rev v");
      need(bits(a(n, 2)) == ZERO && bits(a(n, 3)) == ONE, "symcoord rev constant");
    }
  }
  // SmoothOutside coordinate traces: exported, not numerically fitted.
  {
    auto rows = sym_rows();
    for (int n = 0; n < 8; ++n) {
      rows[n][XSU] = .4f; rows[n][XSV] = .35f;
      rows[n][XDU] = (n % 2) ? -1.5f : 1.5f;
      rows[n][XDV] = .3f;
      rows[n][XD2U] = (n % 2) ? .2f : 1.2f;
      rows[n][XD2V] = (n % 2) ? .3f : -.2f;
      rows[n][XEDGE] = .25f; rows[n][XANGLE] = 0.f;
    }
    Buffer<float> data(XW, N);
    for (int n = 0; n < N; ++n) for (int k = 0; k < XW; ++k) data(k, n) = rows[n][k];
    ImageParam in(Float(32), 2); in.set(data);
    auto rd = [&](int k) -> Expr { return in(k, x); };
    auto src = [](Expr u, Expr v) -> cm::RGBA { return {u, v, Expr(0.f), Expr(1.f)}; };
    auto dst = [](Expr u, Expr v) -> cm::RGBA { return {u, v, Expr(0.f), Expr(1.f)}; };
    cm::Result r = cm::symmetric_blend_effect(src, dst, {rd(XSU), rd(XSV)},
      {rd(XDU), rd(XDV)}, {rd(XD2U), rd(XD2V)}, rd(XEDGE), rd(XANGLE));
    std::vector<Expr> values(r.rgba.begin(), r.rgba.end());
    values.push_back(cast<float>(r.valid)); values.push_back(cast<float>(r.discarded));
    for (int k = 0; k < XW; ++k) values.push_back(rd(k));
    Func out("symcoord_noise"); out(x, c) = mux(c, values); sched(out);
    Buffer<float> a(8, int(values.size())); out.realize(a, target); a.copy_to_host();
    dump(dir, "symcoord_noise", a, 8, int(values.size()));
    for (int n = 0; n < 8; ++n) {
      need(bits(a(n, 4)) == ONE && bits(a(n, 5)) == ZERO, "symcoord noise flag");
      need(bits(a(n, 3)) == ONE, "symcoord noise alpha");
    }
    std::cout << "SYMCOORD_NOISE trace_only=8 fract_sin_frontier=true\n";
  }
}

// ---------- API contract ----------
static void api_types() {
  auto good = [](Expr, Expr) -> cm::RGBA { return {Expr(.5f), Expr(.6f), Expr(.7f), Expr(.8f)}; };
  std::vector<Expr> bad{Expr(), Expr(1), cast<bool>(true), Expr(1.0),
                        Internal::Broadcast::make(Expr(1.f), 4)};
  int attempts = 0;
  for (auto b : bad) for (int where = 0; where < 14; ++where) {
    bool threw = false; ++attempts;
    try {
      cm::Sampler src = good, dst = good, mask = good;
      cm::UV uv{Expr(.1f), Expr(.2f)}, duv{Expr(.3f), Expr(.4f)}, d2{Expr(.5f), Expr(.6f)};
      Expr edge = Expr(.25f), degree = Expr(1.f), offset = Expr(0.f), angle = Expr(0.f);
      if (where == 0) uv[0] = b;
      if (where == 1) duv[1] = b;
      if (where == 2 || where == 3) src = [b](Expr, Expr) -> cm::RGBA { return {b, Expr(0), Expr(0), Expr(1)}; };
      if (where == 4) dst = [b](Expr, Expr) -> cm::RGBA { return {b, Expr(0), Expr(0), Expr(1)}; };
      if (where == 5) mask = [b](Expr, Expr) -> cm::RGBA { return {b, Expr(0), Expr(0), Expr(1)}; };
      if (where == 6) edge = b;
      if (where == 7) degree = b;
      if (where == 8) offset = b;
      if (where == 9) angle = b;
      if (where == 10) d2[0] = b;
      if (where == 11) d2[1] = b;
      if (where == 12) dst = [b](Expr, Expr) -> cm::RGBA { return {Expr(0), b, Expr(0), Expr(1)}; };
      if (where == 13) src = [b](Expr, Expr) -> cm::RGBA { return {Expr(0), Expr(0), Expr(0), b}; };
      cm::blend_effect(src, dst, mask, uv, duv, 1, true, edge, degree, offset, cm::BlendMode::Normal);
      cm::clone_stamp_blend_effect(src, mask, uv, true, edge, degree, cm::CloneMode::Normal);
      cm::symmetric_blend_effect(src, dst, uv, duv, d2, edge, angle);
    } catch (const std::invalid_argument &) { threw = true; }
    need(threw, "strict API accepted an illegal type/vector expression");
  }
  bool missing = false;
  try { cm::blend_effect({}, good, good, {Expr(0.f), Expr(0.f)}, {Expr(0.f), Expr(0.f)},
                         0, false, Expr(.25f), Expr(1.f), Expr(0.f), cm::BlendMode::Normal); }
  catch (const std::invalid_argument &) { missing = true; }
  need(missing, "missing source sampler accepted");
  bool missing_mask = false;
  try { cm::blend_effect(good, good, {}, {Expr(0.f), Expr(0.f)}, {Expr(0.f), Expr(0.f)},
                         1, false, Expr(.25f), Expr(1.f), Expr(0.f), cm::BlendMode::Normal); }
  catch (const std::invalid_argument &) { missing_mask = true; }
  need(missing_mask, "masked type accepted a missing mask sampler");
  bool bad_mode = false;
  try { cm::blend_effect(good, good, good, {Expr(.1f), Expr(.1f)}, {Expr(.2f), Expr(.2f)},
                         0, false, Expr(.25f), Expr(1.f), Expr(0.f),
                         static_cast<cm::BlendMode>(99)); }
  catch (const std::invalid_argument &) { bad_mode = true; }
  need(bad_mode, "unsupported BlendEffect mode was not rejected");
  bool bad_clone = false;
  try { cm::clone_stamp_blend_effect(good, good, {Expr(.1f), Expr(.1f)}, false,
                                     Expr(.1f), Expr(.1f), static_cast<cm::CloneMode>(5)); }
  catch (const std::invalid_argument &) { bad_clone = true; }
  need(bad_clone, "CloneStampBlendEffect invented a sixth mode");
  cm::check_valid(true);
  bool rejected = false;
  try { cm::check_valid(false); } catch (const std::domain_error &) { rejected = true; }
  need(rejected, "host validity helper must reject false");
  std::cout << "API PASS attempts=" << attempts << "\n";
}

int main(int argc, char **argv) {
  if (argc < 2 || argc > 3) {
    std::cerr << "usage: blend_effect_contract cpu|cuda|opencl [export-directory]\n";
    return 2;
  }
  std::string backend = argv[1], directory = argc == 3 ? argv[2] : "";
  if (backend != "cpu" && backend != "cuda" && backend != "opencl") return 2;
  Target target = get_host_target().with_feature(Target::StrictFloat);
  if (backend == "cuda") target = target.with_feature(Target::CUDA).with_feature(Target::CUDACapability86);
  if (backend == "opencl") target = target.with_feature(Target::OpenCL).with_feature(Target::CLDoubles);
  if (!directory.empty()) std::filesystem::create_directories(directory);
  int failures = 0;
  auto group = [&](const std::string &name, auto fn) {
    try { fn(); }
    catch (const Halide::Error &e) { ++failures; std::cerr << name << " Halide::Error " << e.what() << "\n"; }
    catch (const std::exception &e) { ++failures; std::cerr << name << " std::exception " << e.what() << "\n"; }
  };
  group("SCHEMA", [&] { write_schema(directory); });
  group("API", [&] { api_types(); });
  const cm::BlendMode modes[] = {cm::BlendMode::Normal, cm::BlendMode::SoftLight,
    cm::BlendMode::Multiply, cm::BlendMode::Screen, cm::BlendMode::Darken,
    cm::BlendMode::Lighten, cm::BlendMode::Overlay, cm::BlendMode::Dodge};
  for (cm::BlendMode mode : modes)
    for (int type : {1, 2, 3, 4, 5, 7, 8, 9, 10})
      for (bool reverse : {false, true})
        for (int length : {N, 7, 8, 9})
          group("BLEND", [&] { run_blend(mode, type, reverse, length, target, directory); });
  for (cm::BlendMode mode : modes)
    for (int type : {0, 6, 11})
      for (bool reverse : {false, true})
        for (int length : {N, 7, 8, 9})
          group("BLEND DEFAULT", [&] { run_blend(mode, type, reverse, length, target, directory); });
  const cm::CloneMode clones[] = {cm::CloneMode::Normal, cm::CloneMode::Multiply,
    cm::CloneMode::Screen, cm::CloneMode::Darken, cm::CloneMode::Lighten};
  for (cm::CloneMode mode : clones)
    for (bool reverse : {false, true})
      for (int length : {N, 7, 8, 9})
        group("CLONE", [&] { run_clone(mode, reverse, length, target, directory); });
  for (int length : {N, 7, 8, 9})
    group("SYMMETRIC", [&] { run_sym(length, target, directory); });
  group("COORD PROBES", [&] { run_probes(target, directory); });
  std::cout << "backend=" << backend << " failed_groups=" << failures << "\n";
  return failures ? 1 : 0;
}
