#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../generator/graph/skin_postprocess.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace sp = pixelmaster::graph::skin_postprocess;
using F3 = std::array<float, 3>;
using F4 = std::array<float, 4>;
// Test-only flat layout; it is not an engine interface.
enum Slot { Src = 0, FaceMask = 4, Blur = 8, White = 12, BlurOrig = 16,
  BlurSoft = 20, SoftFloat = 24, RetuneMask = 28, FpMask = 32, SkinMask = 36,
  FillDegree = 40, DiffAVG, DiffSD, PointDiff, SoftDegree, SoftAlpha,
  DistFactor, DistThreshold, Degree, DarkMin, DarkMax, WhiteDiff, LutProfile,
  Slots };
using Row = std::array<float, Slots>;
constexpr double Bound = 5e-5;
static uint32_t bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
static float from_bits(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }
static float unit(float x) { return std::clamp(x, 0.f, 1.f); }
static F3 rgb(const Row &r, int base) { return {r[base], r[base + 1], r[base + 2]}; }
static float mix1(float a, float b, float t) { return a * (1.f - t) + b * t; }
static F3 mix3(F3 a, const F3 &b, float t) {
  for (int c = 0; c < 3; ++c) a[c] = mix1(a[c], b[c], t);
  return a;
}

// Independent scalar transcription of the supplied fragment math.
static float lut_reference(const Row &r, int map, float x, float y, int c) {
  if (r[LutProfile] != 0.f) {
    const int ix = std::clamp(int(std::floor(x * 2.f)), 0, 1);
    const int iy = std::clamp(int(std::floor(y * 2.f)), 0, 1);
    return .07f + .09f * float(map) + .14f * float(ix) + .21f * float(iy) + .11f * float(c);
  }
  return map == 0 ? ((.11f + .17f * x) + .23f * y) + .13f * float(c)
                  : ((.21f + .31f * x) + .07f * y) + .09f * float(c);
}

static F3 ref_retune(const Row &r, int bc, bool face) {
  float m = r[RetuneMask];
  if (face)
    m = std::clamp(r[FpMask + 3] * .39f + r[FpMask + 1] * .39f +
                   r[FpMask + 2] * .39f + r[FaceMask + 1] * .39f + m, 0.f, 1.f);
  if (!(m > .001f)) return rgb(r, Src);
  const float mx = std::max(std::max(r[0], r[1]), r[2]);
  const float mn = std::min(std::min(r[0], r[1]), r[2]);
  const float w = unit(1.f - (mx + mn) * .5f);
  F3 dst = rgb(r, Src);
  if (bc & 1) for (int c = 0; c < 3; ++c) dst[c] = lut_reference(r, 0, dst[c], .5f, 0);
  if (bc & 2) for (int c = 0; c < 3; ++c) dst[c] = lut_reference(r, 1, dst[c], .5f, 0);
  return mix3(rgb(r, Src), mix3(rgb(r, Src), dst, w), m);
}

static F3 ref_fill(const Row &r) {
  const F3 src = rgb(r, Src), white = rgb(r, White);
  const float intensity = unit(r[FillDegree]);
  const F3 gains{r[DiffAVG], r[DiffSD], r[PointDiff]};
  F3 value;
  for (int c = 0; c < 3; ++c)
    value[c] = unit(src[c] + (white[c] - src[c]) * (gains[c] * intensity));
  return value;
}

static F3 ref_soft(const Row &r) {
  const F3 orig = rgb(r, Src), soft = rgb(r, SoftFloat);
  const F3 bo = rgb(r, BlurOrig), bs = rgb(r, BlurSoft);
  const float slider = unit(r[SoftDegree]);
  const float s = slider * slider;
  const float t = unit((slider - .8f) / .2f);
  F3 out;
  for (int c = 0; c < 3; ++c) {
    const float detail = (orig[c] - bo[c]) * r[SoftAlpha];
    const float lowfreq = mix1(bo[c], bs[c], s);
    const float relight = detail + lowfreq;
    out[c] = unit(mix1(relight, soft[c], t));
  }
  return out;
}

struct HV { float h, v; };
static HV hsv_hv(float r, float g, float b) {
  const float kx = 0.f, ky = -1.f / 3.f, kz = 2.f / 3.f, kw = -1.f;
  const float t1 = g < b ? 0.f : 1.f;
  const float px = mix1(b, g, t1), py = mix1(g, b, t1);
  const float pz = mix1(kw, kx, t1), pw = mix1(kz, ky, t1);
  const float t2 = r < px ? 0.f : 1.f;
  const float qx = mix1(px, r, t2), qy = py;
  const float qz = mix1(pw, pz, t2), qw = mix1(r, px, t2);
  const float d = qx - std::min(qw, qy);
  const float e = 1.0e-10f;
  return {std::abs(qz + (qw - qy) / (6.f * d + e)), qx};
}
static float skin_value_ref(float r, float g, float b) {
  const HV hv = hsv_hv(r, g, b);
  const float h = hv.h, v = hv.v;
  if ((0.18f <= h && h <= 0.89f) || v <= 0.2f) return 0.f;
  float sv = 1.f;
  if (0.16f < h && h < 0.18f) sv = std::min(sv, (0.18f - h) * 50.f);
  else if (0.89f < h && h < 0.91f) sv = std::min(sv, 1.f - (0.91f - h) * 50.f);
  else if (0.2f < v && h < 0.3f) sv = std::min(sv, 1.f - (0.3f - v) * 10.f);
  return sv;
}

static F3 ref_spotless(const Row &r, bool skin_tex) {
  const F3 src = rgb(r, Src), blur = rgb(r, Blur);
  const float fm = r[FaceMask];
  F3 res = src;
  if (fm > 0.f) {
    const float sv = skin_tex ? r[SkinMask] : skin_value_ref(src[0], src[1], src[2]);
    const float factor = std::min(1.f, std::max(0.f, fm * sv * r[Degree]));
    if (factor > 0.f) {
      F3 up, down;
      for (int c = 0; c < 3; ++c) {
        up[c] = std::max(blur[c] - src[c], 0.f);
        down[c] = std::max(src[c] - blur[c], 0.f);
      }
      const float dist = std::sqrt(up[0] * up[0] + up[1] * up[1] + up[2] * up[2]) *
                         r[DistFactor];
      if (dist > r[DistThreshold]) {
        F3 diff;
        for (int c = 0; c < 3; ++c)
          diff[c] = std::min(std::max(blur[c] - src[c], r[DarkMin]), r[DarkMax]);
        for (int c = 0; c < 3; ++c) diff[c] = std::min(src[c] + diff[c], 1.f);
        res = mix3(src, diff, factor);
      } else {
        const float inv = std::sqrt(down[0] * down[0] + down[1] * down[1] +
                                    down[2] * down[2]) * r[DistFactor];
        if (inv > r[DistThreshold]) {
          F3 ref;
          for (int c = 0; c < 3; ++c) ref[c] = blur[c] + (src[c] - blur[c]) * r[WhiteDiff];
          res = mix3(src, ref, factor);
        }
      }
    }
  }
  return res;
}

// api 0..7 retune variants (face<<2 | brightness | contrast<<1), 8 fill,
// 9 softlight, 10 spotless normal, 11 spotless with skin mask.
static F3 reference(int api, const Row &r) {
  if (api < 8) return ref_retune(r, api & 3, (api >> 2) != 0);
  if (api == 8) return ref_fill(r);
  if (api == 9) return ref_soft(r);
  return ref_spotless(r, api == 11);
}

using ERow = std::array<Halide::Expr, Slots>;
static sp::RGBA quad(const ERow &v, int b) { return {v[b], v[b + 1], v[b + 2], v[b + 3]}; }
static sp::FillLight fill_params(const ERow &v) {
  sp::FillLight p;
  p.blendDegree = v[FillDegree]; p.diffAVG = v[DiffAVG];
  p.diffSD = v[DiffSD]; p.pointDiff = v[PointDiff];
  return p;
}
static sp::SoftLight soft_params(const ERow &v) {
  sp::SoftLight p;
  p.blendDegree = v[SoftDegree]; p.softlight_alpha = v[SoftAlpha];
  return p;
}
static sp::Spotless spotless_params(const ERow &v) {
  sp::Spotless p;
  p.dist_factor = v[DistFactor]; p.dist_threshold = v[DistThreshold];
  p.degree = v[Degree]; p.dark_diff_min_threshold = v[DarkMin];
  p.dark_diff_max_threshold = v[DarkMax]; p.white_diff_factor = v[WhiteDiff];
  return p;
}
// Same analytic/2x2-NEAREST fixture in Halide form; coordinates stay unmodified.
static Halide::Expr lut_fixture(Halide::Expr profile, int map, Halide::Expr x,
                                Halide::Expr y, int c) {
  using namespace Halide;
  const Expr ix = clamp(floor(x * 2.f), 0.f, 1.f), iy = clamp(floor(y * 2.f), 0.f, 1.f);
  const Expr nearest = .07f + .09f * float(map) + .14f * ix + .21f * iy + .11f * float(c);
  const Expr continuous = map == 0
    ? ((.11f + .17f * x) + .23f * y) + .13f * float(c)
    : ((.21f + .31f * x) + .07f * y) + .09f * float(c);
  return strict_float(select(profile != 0.f, nearest, continuous));
}
template<class B, class C>
static sp::RGBA retune(int variant, const ERow &v, B b, C c) {
  const auto src = quad(v, Src), mask = quad(v, RetuneMask);
  const auto fp = quad(v, FpMask), face = quad(v, FaceMask);
  if (variant == 0) return sp::skin_retune_brightness<false, false, false>(src, mask, fp, face, b, c);
  if (variant == 1) return sp::skin_retune_brightness<true, false, false>(src, mask, fp, face, b, c);
  if (variant == 2) return sp::skin_retune_brightness<false, true, false>(src, mask, fp, face, b, c);
  if (variant == 3) return sp::skin_retune_brightness<true, true, false>(src, mask, fp, face, b, c);
  if (variant == 4) return sp::skin_retune_brightness<false, false, true>(src, mask, fp, face, b, c);
  if (variant == 5) return sp::skin_retune_brightness<true, false, true>(src, mask, fp, face, b, c);
  if (variant == 6) return sp::skin_retune_brightness<false, true, true>(src, mask, fp, face, b, c);
  return sp::skin_retune_brightness<true, true, true>(src, mask, fp, face, b, c);
}
template<class B, class C>
static sp::RGBA invoke(int api, const ERow &v, B b, C c) {
  if (api < 8) return retune(api, v, b, c);
  if (api == 8) return sp::ai_fill_light(quad(v, Src), quad(v, White), fill_params(v));
  if (api == 9) return sp::ai_soft_light(quad(v, Src), quad(v, SoftFloat),
                                         quad(v, BlurOrig), quad(v, BlurSoft), soft_params(v));
  if (api == 10) return sp::spotless_process_normal(quad(v, Src), quad(v, Blur),
                                                    quad(v, FaceMask), spotless_params(v));
  return sp::spotless_process_with_skin_mask(quad(v, Src), quad(v, Blur),
      quad(v, FaceMask), quad(v, SkinMask), spotless_params(v));
}
static ERow expressions(const Row &r) {
  ERow v;
  for (int j = 0; j < Slots; ++j) v[j] = r[j];
  return v;
}

static Row base_row() {
  Row r{};
  for (int b = 0; b <= SkinMask; b += 4) { r[b] = .37f; r[b + 1] = .61f; r[b + 2] = .19f; r[b + 3] = .73f; }
  r[FillDegree] = 1.f; r[DiffAVG] = .4f; r[DiffSD] = -.2f; r[PointDiff] = .6f;
  r[SoftDegree] = .9f; r[SoftAlpha] = .35f;
  r[DistFactor] = 2.f; r[DistThreshold] = .5f; r[Degree] = .8f;
  r[DarkMin] = .1f; r[DarkMax] = .6f; r[WhiteDiff] = .5f;
  return r;
}

static std::vector<Row> fixtures() {
  std::vector<Row> rows;
  uint32_t state = 0x1075c1u;
  auto random = [&]() { state = 1664525u * state + 1013904223u; return float(state >> 8) / 16777215.f; };
  const uint32_t alpha_bits[]{0u, 0x80000000u, 1u, 0x3f800000u, 0xc0e00000u,
    0x7fc12345u, 0xffc54321u, 0x7f800000u};
  for (int i = 0; i < 4096; ++i) {
    Row r = base_row();
    for (int j = 0; j <= SkinMask + 3; ++j) r[j] = random();
    r[Src + 3] = from_bits(alpha_bits[i % 8]);
    r[FillDegree] = -.2f + random() * 1.4f;
    r[DiffAVG] = -1.f + random() * 3.f; r[DiffSD] = -1.f + random() * 3.f;
    r[PointDiff] = -1.f + random() * 3.f;
    r[SoftDegree] = -.2f + random() * 1.4f; r[SoftAlpha] = -.2f + random() * 1.4f;
    r[DistFactor] = random() * 4.f; r[DistThreshold] = -.2f + random() * 1.4f;
    r[Degree] = -.2f + random() * 1.4f;
    r[DarkMin] = -.2f + random() * .7f; r[DarkMax] = -.2f + random() * 1.7f;
    r[WhiteDiff] = random() * 2.f; r[LutProfile] = float(i % 2);
    r[FpMask + 3] = random(); r[FaceMask + 1] = random();
    rows.push_back(r);
  }
  // Retune maskAlpha strict cutoff .001, plus negative/zero/unit/extrapolating masks.
  for (float m : {-1.f, -0.f, 0.f, std::nextafter(0.f, 1.f), 0.0009999f,
                  std::nextafter(.001f, 0.f), .001f, std::nextafter(.001f, 1.f),
                  1.f, 1.5f, 5.f}) {
    for (int profile : {0, 1}) {
      Row r = base_row(); r[RetuneMask] = m; r[LutProfile] = float(profile);
      r[FpMask] = 0.f; r[FpMask + 1] = 0.f; r[FpMask + 2] = 0.f; r[FpMask + 3] = 0.f;
      r[FaceMask + 1] = 0.f; rows.push_back(r);
    }
  }
  // w clamp boundaries: black (w=1), white (w=0), mid gray, and channel ties.
  for (float v : {0.f, .25f, .5f, 1.f}) {
    Row r = base_row(); r[0] = r[1] = r[2] = v; rows.push_back(r);
  }
  for (int tie = 0; tie < 3; ++tie) {
    Row r = base_row(); r[0] = .5f; r[1] = .5f; r[2] = .2f;
    if (tie == 1) r[2] = .5f;
    if (tie == 2) { r[0] = 1.f; r[1] = .5f; r[2] = .5f; }
    rows.push_back(r);
  }
  // Face-parsing mask sum clamps: below/at/above .001 after weighting and above 1.
  for (float f : {0.f, std::nextafter(0.f, 1.f), .01f, .25f, 1.f}) {
    Row r = base_row(); r[RetuneMask] = f; r[FpMask] = f; r[FpMask + 1] = f;
    r[FpMask + 2] = f; r[FpMask + 3] = f; r[FaceMask + 1] = f; rows.push_back(r);
  }
  Row over = base_row();
  over[FpMask] = .8f; over[FpMask + 1] = .8f; over[FpMask + 2] = .8f;
  over[FpMask + 3] = .8f; over[FaceMask + 1] = .8f; over[RetuneMask] = .9f;
  rows.push_back(over);
  // Fill intensity clamp boundaries.
  for (float d : {-1.f, -0.f, 0.f, std::nextafter(0.f, 1.f), .5f,
                  std::nextafter(1.f, 0.f), 1.f, std::nextafter(1.f, 2.f), 2.f}) {
    Row r = base_row(); r[FillDegree] = d; rows.push_back(r);
  }
  // Softlight slider/t cutoffs: t=0 at .8, t=1 at 1, s=slider^2.
  for (float d : {-1.f, 0.f, std::nextafter(.8f, 0.f), .8f, std::nextafter(.8f, 1.f),
                  .9f, 1.f, std::nextafter(1.f, 2.f), 2.f}) {
    Row r = base_row(); r[SoftDegree] = d; rows.push_back(r);
  }
  // Spotless face_mask strict cutoff and factor cutoff (skin mask tex = 1).
  for (float fm : {-1.f, -0.f, 0.f, std::nextafter(0.f, 1.f), .5f, 1.f}) {
    Row r = base_row(); r[FaceMask] = fm; r[SkinMask] = 1.f; r[Degree] = 1.f;
    rows.push_back(r);
  }
  for (float d : {-1.f, 0.f, std::nextafter(0.f, 1.f), .5f, 1.f, 2.f}) {
    Row r = base_row(); r[FaceMask] = 1.f; r[SkinMask] = 1.f; r[Degree] = d;
    rows.push_back(r);
  }
  // Spotless distance cutoff: blur-src = .25 on one channel, factor 2 -> dist = .5.
  for (float thr : {std::nextafter(.5f, 0.f), .5f, std::nextafter(.5f, 1.f)}) {
    for (int updown : {0, 1}) {
      Row r = base_row();
      r[Src] = 1.f; r[Src + 1] = 0.f; r[Src + 2] = 0.f; r[Src + 3] = 1.f;
      r[Blur] = updown ? .75f : 1.25f; r[Blur + 1] = 0.f; r[Blur + 2] = 0.f;
      r[FaceMask] = 1.f; r[Degree] = 1.f; r[DistFactor] = 2.f; r[DistThreshold] = thr;
      r[DarkMin] = 0.f; r[DarkMax] = 1.f; r[WhiteDiff] = .5f; r[SkinMask] = 1.f;
      rows.push_back(r);
    }
    for (int updown : {0, 1}) {
      Row r = base_row();
      r[FaceMask] = 1.f; r[Degree] = 1.f; r[DistFactor] = 2.f; r[DistThreshold] = thr;
      r[SkinMask] = 1.f; r[Blur] = r[Src] + (updown ? -.25f : .25f);
      rows.push_back(r);
    }
  }
  // Dark clamp with inverted bounds, unbounded white reference, zero white factor.
  for (float lo : {.8f, 1.5f}) for (float hi : {.2f, .6f}) {
    Row r = base_row(); r[FaceMask] = 1.f; r[SkinMask] = 1.f; r[Degree] = 1.f;
    r[DarkMin] = lo; r[DarkMax] = hi; r[DistThreshold] = 0.f; r[DistFactor] = 2.f;
    r[Blur] = r[Src] + .25f; rows.push_back(r);
  }
  for (float wd : {0.f, 1.f, 2.f}) {
    Row r = base_row(); r[FaceMask] = 1.f; r[SkinMask] = 1.f; r[Degree] = 1.f;
    r[WhiteDiff] = wd; r[DistThreshold] = 0.f; r[DistFactor] = 2.f;
    r[Blur] = r[Src] - .25f; rows.push_back(r);
  }
  // Skin-value band witnesses: pure hues around the .16/.18/.89/.91/.3 and .2 cutoffs.
  for (float r0 : {0.f, .2f, .6f, 1.f}) for (float g0 : {0.f, .1f, .5f, 1.f})
    for (float b0 : {0.f, .1f, .5f, 1.f}) for (int on : {0, 1}) {
      Row r = base_row(); r[0] = r0; r[1] = g0; r[2] = b0;
      r[FaceMask] = 1.f; r[Degree] = float(on); r[SkinMask] = .5f;
      r[Blur] = r0 + .25f; r[Blur + 1] = g0; r[Blur + 2] = b0;
      rows.push_back(r);
    }
  // Alpha payload rows (signed zero, subnormal, unit, negative, payload NaNs, inf).
  for (uint32_t ab : alpha_bits) {
    for (int face : {0, 1}) {
      Row r = base_row(); r[Src + 3] = from_bits(ab); r[FaceMask] = float(face);
      r[SkinMask] = 1.f; rows.push_back(r);
    }
  }
  return rows;
}

static int type_checks(int &attempts) {
  using namespace Halide;
  const ERow good = expressions(base_row());
  const Expr bad[]{Expr(), Expr(1), Expr(false), cast<uint8_t>(1), cast<double>(1.f),
                   Internal::Broadcast::make(Expr(1.f), 2)};
  int rejected = 0;
  auto reject = [&](auto fn) { ++attempts; try { fn(); } catch (const std::invalid_argument &) { ++rejected; } };
  auto cb = [](Expr x, Expr y, int c) { return lut_fixture(0.f, 0, x, y, c); };
  const std::array<std::vector<int>, 5> used{{
    {Src, RetuneMask, FpMask, FaceMask},
    {Src, White, FillDegree, DiffAVG, DiffSD, PointDiff},
    {Src, SoftFloat, BlurOrig, BlurSoft, SoftDegree, SoftAlpha},
    {Src, Blur, FaceMask, DistFactor, DistThreshold, Degree, DarkMin, DarkMax, WhiteDiff},
    {Src, Blur, FaceMask, SkinMask, DistFactor, DistThreshold, Degree, DarkMin, DarkMax, WhiteDiff}}};
  const int apis[]{3, 8, 9, 10, 11};  // fully enabled retune variant plus one per other API
  for (int g = 0; g < 5; ++g) for (int field : used[g]) {
    const int width = field <= SkinMask ? 4 : 1;
    for (int c = 0; c < width; ++c) {
      const int index = field + c;
      for (const Expr &wrong : bad) {
        if (wrong.defined() && wrong.type() == good[index].type()) continue;
        auto v = good; v[index] = wrong;
        reject([&] { (void)invoke(apis[g], v, cb, cb); });
      }
    }
  }
  // Every sampled callback result must be scalar F32, for each of the 8 switches
  // (Expr(false) is Int32 in Halide, so a Bool-looking result is rejected too).
  for (int variant = 0; variant < 8; ++variant) for (const Expr &wrong : bad) {
    auto broken = [&](Expr x, Expr y, int c) { return c == 0 ? wrong : cb(x, y, c); };
    if (variant & 1) reject([&] { (void)retune(variant, good, broken, cb); });
    if (variant & 2) reject([&] { (void)retune(variant, good, cb, broken); });
  }
  return rejected;
}

struct Group {
  const char *name;
  size_t comparisons = 0, failures = 0, alpha_checks = 0, alpha_failures = 0;
  size_t copy_checks = 0, copy_failures = 0;
  double worst = 0;
};

static int contract(const Halide::Target &target, const std::string &backend) {
  using namespace Halide;
  assert(target.has_feature(Target::StrictFloat));
  int attempts = 0;
  const int rejected = type_checks(attempts);
  const auto rows = fixtures();
  const int count = int(rows.size());
  Buffer<float> data(count, Slots);
  for (int i = 0; i < count; ++i) for (int j = 0; j < Slots; ++j) data(i, j) = rows[i][j];
  Var x;
  ERow v;
  for (int j = 0; j < Slots; ++j) v[j] = data(x, j);
  auto brightness = [&](Expr a, Expr b, int c) { return lut_fixture(v[LutProfile], 0, a, b, c); };
  auto contrast = [&](Expr a, Expr b, int c) { return lut_fixture(v[LutProfile], 1, a, b, c); };
  std::vector<Expr> values;
  for (int api = 0; api < 12; ++api) {
    const auto result = invoke(api, v, brightness, contrast);
    values.insert(values.end(), result.begin(), result.end());
  }
  Func output("skin_postprocess_contract");
  output(x) = Tuple(values);
  if (target.has_gpu_feature()) {
    Var xo, xi;
    output.gpu_tile(x, xo, xi, 64, TailStrategy::GuardWithIf);
  } else {
    output.vectorize(x, 8, TailStrategy::GuardWithIf);
  }
  output.compile_jit(target);
  Realization result = output.realize({count}, target);
  std::vector<Buffer<float>> out;
  for (int c = 0; c < 48; ++c) { out.push_back(result[c]); out.back().copy_to_host(); }

  std::array<Group, 5> groups{{
    {"skin_retune_brightness"}, {"ai_fill_light"}, {"ai_soft_light"},
    {"spotless_process_normal"}, {"spotless_process_with_skin_mask"}}};
  auto group_of = [](int api) { return api < 8 ? 0 : api - 7; };
  size_t retune_copy_rows = 0, retune_face_rows = 0, retune_brightness_rows = 0;
  size_t retune_contrast_rows = 0, retune_extrapolate_rows = 0;
  size_t retune_w_zero = 0, retune_w_one = 0, retune_lut_chained = 0;
  size_t fill_clamp_low = 0, fill_clamp_high = 0;
  size_t soft_t_zero = 0, soft_t_one = 0;
  size_t spotless_dark_rows = 0, spotless_white_rows = 0, spotless_neither_rows = 0;
  size_t spotless_factor_zero_rows = 0, spotless_copy_rows = 0, spotless_skin_tex_rows = 0;
  std::array<size_t, 4> skin_bands{};
  size_t skin_zero_rows = 0, skin_one_rows = 0;
  for (int i = 0; i < count; ++i) {
    const auto &r = rows[i];
    const float mx = std::max(std::max(r[0], r[1]), r[2]);
    const float mn = std::min(std::min(r[0], r[1]), r[2]);
    const float w = unit(1.f - (mx + mn) * .5f);
    retune_w_zero += w == 0.f; retune_w_one += w == 1.f;
    const HV hv = hsv_hv(r[0], r[1], r[2]);
    const float sv = skin_value_ref(r[0], r[1], r[2]);
    if (!((0.18f <= hv.h && hv.h <= 0.89f) || hv.v <= 0.2f)) {
      if (0.16f < hv.h && hv.h < 0.18f) ++skin_bands[0];
      else if (0.89f < hv.h && hv.h < 0.91f) ++skin_bands[1];
      else if (0.2f < hv.v && hv.h < 0.3f) ++skin_bands[2];
      else ++skin_bands[3];
    }
    skin_zero_rows += sv == 0.f; skin_one_rows += sv == 1.f;
    if (r[FaceMask] > 0.f) {
      const float f = std::min(1.f, std::max(0.f, r[FaceMask] * sv * r[Degree]));
      if (!(f > 0.f)) ++spotless_factor_zero_rows;
      else {
        F3 up, down;
        for (int c = 0; c < 3; ++c) {
          up[c] = std::max(r[Blur + c] - r[c], 0.f);
          down[c] = std::max(r[c] - r[Blur + c], 0.f);
        }
        const float dist = std::sqrt(up[0] * up[0] + up[1] * up[1] + up[2] * up[2]) * r[DistFactor];
        const float inv = std::sqrt(down[0] * down[0] + down[1] * down[1] + down[2] * down[2]) * r[DistFactor];
        if (dist > r[DistThreshold]) ++spotless_dark_rows;
        else if (inv > r[DistThreshold]) ++spotless_white_rows;
        else ++spotless_neither_rows;
      }
    } else {
      ++spotless_copy_rows;
    }
    spotless_skin_tex_rows += r[SkinMask] > 0.f;
    if (r[FillDegree] < 0.f) ++fill_clamp_low;
    if (r[FillDegree] > 1.f) ++fill_clamp_high;
    soft_t_zero += r[SoftDegree] <= .8f;
    soft_t_one += r[SoftDegree] >= 1.f;

    for (int api = 0; api < 12; ++api) {
      const int g = group_of(api);
      auto &G = groups[g];
      const F3 expected = reference(api, r);
      for (int c = 0; c < 3; ++c) {
        const float actual = out[api * 4 + c](i);
        const double error = std::abs(double(actual) - double(expected[c]));
        const bool ok = std::isfinite(actual) && std::isfinite(expected[c]) && error <= Bound;
        if (!ok && G.failures < 8)
          std::cerr << G.name << " api=" << api << " row=" << i << " c=" << c
                    << " actual=" << std::setprecision(9) << actual
                    << " expected=" << expected[c] << " error=" << error << '\n';
        G.failures += !ok; ++G.comparisons; G.worst = std::max(G.worst, error);
      }
      const uint32_t actual_alpha = bits(out[api * 4 + 3](i));
      const bool copied = api < 8 || api >= 10;
      const float want_alpha = api == 8 || api == 9 ? 1.f : r[Src + 3];
      if (copied) {
        const bool ok = actual_alpha == bits(r[Src + 3]);
        G.alpha_failures += !ok; ++G.alpha_checks;
      } else {
        const bool ok = actual_alpha == bits(want_alpha);
        G.alpha_failures += !ok; ++G.alpha_checks;
      }
      if (api < 8) {
        const float m = (api & 4) != 0
          ? [&] {
              float mm = r[FpMask + 3] * .39f + r[FpMask + 1] * .39f +
                         r[FpMask + 2] * .39f + r[FaceMask + 1] * .39f + r[RetuneMask];
              return std::clamp(mm, 0.f, 1.f);
            }()
          : r[RetuneMask];
        if (!(m > .001f)) {
          for (int c = 0; c < 3; ++c)
            G.copy_failures += bits(out[api * 4 + c](i)) != bits(r[Src + c]);
          G.copy_checks += 3; ++retune_copy_rows;
        } else {
          retune_face_rows += (api & 4) != 0;
          retune_extrapolate_rows += m > 1.f;
          if (api == 1) ++retune_brightness_rows;
          if (api == 2) ++retune_contrast_rows;
        }
      } else if (api >= 10) {
        if (!(r[FaceMask] > 0.f)) {
          for (int c = 0; c < 3; ++c)
            G.copy_failures += bits(out[api * 4 + c](i)) != bits(r[Src + c]);
          G.copy_checks += 3;
        }
      }
    }
    // Brightness feeds the contrast lookup: enabled-both differs from contrast-only.
    if (r[RetuneMask] > .001f) {
      const F3 both = ref_retune(r, 3, false), contr = ref_retune(r, 2, false);
      for (int c = 0; c < 3; ++c) retune_lut_chained += std::abs(both[c] - contr[c]) > 1e-4f;
    }
  }
  size_t failures = 0;
  for (const auto &G : groups) failures += G.failures + G.alpha_failures + G.copy_failures;
  const bool type_ok = attempts > 100 && rejected == attempts;
  failures += !type_ok;
  const bool witnesses_ok = retune_copy_rows > 0 && retune_face_rows > 0 &&
    retune_brightness_rows > 0 && retune_contrast_rows > 0 && retune_extrapolate_rows > 0 &&
    retune_w_zero > 0 && retune_w_one > 0 && retune_lut_chained > 0 &&
    fill_clamp_low > 0 && fill_clamp_high > 0 && soft_t_zero > 0 && soft_t_one > 0 &&
    spotless_dark_rows > 0 && spotless_white_rows > 0 && spotless_neither_rows > 0 &&
    spotless_factor_zero_rows > 0 && spotless_copy_rows > 0 && spotless_skin_tex_rows > 0 &&
    skin_zero_rows > 0 && skin_one_rows > 0;
  for (auto n : skin_bands) if (!n) failures += 1;
  if (!witnesses_ok) failures += 1;
  std::cout << std::setprecision(17) << "{\"backend\":\"" << backend
    << "\",\"fixtures\":" << count << ",\"random_fixtures\":4096"
    << ",\"functions\":5,\"graph_outputs\":12"
    << ",\"rgb_comparisons\":" << (groups[0].comparisons + groups[1].comparisons +
        groups[2].comparisons + groups[3].comparisons + groups[4].comparisons)
    << ",\"rgb_bound\":" << Bound << ",\"type_rejection_attempts\":" << attempts
    << ",\"type_rejections\":" << rejected
    << ",\"groups\":[";
  for (size_t i = 0; i < groups.size(); ++i) {
    const auto &G = groups[i];
    if (i) std::cout << ',';
    std::cout << "{\"name\":\"" << G.name << "\",\"rgb_comparisons\":" << G.comparisons
      << ",\"max_abs_rgb_error\":" << G.worst << ",\"rgb_failures\":" << G.failures
      << ",\"alpha_checks\":" << G.alpha_checks << ",\"alpha_failures\":" << G.alpha_failures
      << ",\"copy_checks\":" << G.copy_checks << ",\"copy_failures\":" << G.copy_failures << '}';
  }
  std::cout << "],\"witnesses\":{\"retune_copy_rows\":" << retune_copy_rows
    << ",\"retune_face_rows\":" << retune_face_rows
    << ",\"retune_brightness_rows\":" << retune_brightness_rows
    << ",\"retune_contrast_rows\":" << retune_contrast_rows
    << ",\"retune_extrapolate_rows\":" << retune_extrapolate_rows
    << ",\"retune_w_zero\":" << retune_w_zero << ",\"retune_w_one\":" << retune_w_one
    << ",\"retune_lut_chained\":" << retune_lut_chained
    << ",\"fill_clamp_low\":" << fill_clamp_low << ",\"fill_clamp_high\":" << fill_clamp_high
    << ",\"soft_t_zero\":" << soft_t_zero << ",\"soft_t_one\":" << soft_t_one
    << ",\"spotless_dark_rows\":" << spotless_dark_rows
    << ",\"spotless_white_rows\":" << spotless_white_rows
    << ",\"spotless_neither_rows\":" << spotless_neither_rows
    << ",\"spotless_factor_zero_rows\":" << spotless_factor_zero_rows
    << ",\"spotless_copy_rows\":" << spotless_copy_rows
    << ",\"spotless_skin_tex_rows\":" << spotless_skin_tex_rows
    << ",\"skin_band_16_18\":" << skin_bands[0] << ",\"skin_band_89_91\":" << skin_bands[1]
    << ",\"skin_band_low_hue\":" << skin_bands[2] << ",\"skin_plain\":" << skin_bands[3]
    << ",\"skin_zero_rows\":" << skin_zero_rows << ",\"skin_one_rows\":" << skin_one_rows
    << "},\"type_check_ok\":" << (type_ok ? "true" : "false")
    << ",\"witnesses_ok\":" << (witnesses_ok ? "true" : "false")
    << ",\"failures\":" << failures << "}\n";
  return failures ? 1 : 0;
}

int main(int argc, char **argv) {
  std::string backend = argc == 2 ? argv[1] : "cpu";
  try {
    if (argc > 2 || (backend != "cpu" && backend != "cuda" && backend != "opencl"))
      throw std::invalid_argument("usage: pm_skin_postprocess_contract [cpu|cuda|opencl]");
    auto target = Halide::get_host_target().with_feature(Halide::Target::StrictFloat);
    if (backend == "cuda") {
      target.set_feature(Halide::Target::CUDA);
      target.set_feature(Halide::Target::CUDACapability86);
    }
    if (backend == "opencl") target.set_feature(Halide::Target::OpenCL);
    return contract(target, backend);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    std::cout << "{\"backend\":\""
      << (backend == "cpu" || backend == "cuda" || backend == "opencl" ? backend : "invalid")
      << "\",\"failures\":1,\"exception\":true}\n";
    return 1;
  }
}
