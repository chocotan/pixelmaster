#include "../generator/graph/lut_curves.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace lc = pixelmaster::graph::lut_curves;
using Halide::Buffer;
using lc::Mask;
using F3 = std::array<float, 3>;
using F4 = std::array<float, 4>;

constexpr double Bound = 5e-5;
constexpr int Random = 4096;
constexpr int Boundary = 32;
constexpr int Count = Boundary + Random;
constexpr float TexScale = 8.f; // texels 0..8; u=k/8 maps to exact k

enum class Curve { Gray, RGB };
enum class Profile { Normal, WithMask, WithTwoMask };
struct Variant {
  Curve curve;
  Profile profile;
  Mask mask = Mask::Default;
  Mask extra = Mask::Default;
};

static bool bits(float a, float b) { return std::memcmp(&a, &b, sizeof a) == 0; }
static float clamp01(float x) { return std::clamp(x, 0.f, 1.f); }
static void check(bool ok, const char *why) {
  if (!ok) throw std::runtime_error(why);
}

// Staged source inputs and texture objects. The four LUT textures hold
// different per-channel response so a gray/luminance or swapped-curve port
// cannot match. Mask textures hold raw texels; the fragment helper, not the
// texture, performs macro selection.
struct Fixtures {
  Buffer<float> src{Count, 4};
  Buffer<float> alpha{Count};
  Buffer<float> mask_u{Count}, mask_v{Count}, extra_u{Count}, extra_v{Count};
  Buffer<float> gray{9, 1, 4}, r_lut{9, 1, 4}, g_lut{9, 1, 4}, b_lut{9, 1, 4};
  Buffer<float> mask_tex{9, 2, 4}, extra_tex{9, 2, 4};
  Fixtures() { fill(); }
  void fill();
};

static void set_channels(Buffer<float> &tex, int row,
                         const std::array<std::array<float, 9>, 4> &v) {
  for (int c = 0; c < 4; ++c)
    for (int i = 0; i < 9; ++i) tex(i, row, c) = v[c][i];
}

void Fixtures::fill() {
  const float g[9]{0.f, .125f, .25f, .375f, .5f, .625f, .75f, .875f, 1.f};
  const float sq[9]{0.f, .015625f, .0625f, .140625f, .25f, .390625f,
                    .5625f, .765625f, 1.f};
  const float inv[9]{1.f, .875f, .75f, .625f, .5f, .375f, .25f, .125f, 0.f};
  const float rev[9]{1.f, .875f, .75f, .625f, .5f, .375f, .25f, .125f, 0.f};
  for (int i = 0; i < 9; ++i) {
    gray(i, 0, 0) = g[i];
    gray(i, 0, 1) = sq[i];   // per-channel, not a grayscale luminance
    gray(i, 0, 2) = inv[i];
    gray(i, 0, 3) = rev[i];  // unused by the three curve channels
    r_lut(i, 0, 0) = g[i];
    r_lut(i, 0, 1) = .5f;
    r_lut(i, 0, 2) = .25f;
    r_lut(i, 0, 3) = .125f;
    g_lut(i, 0, 0) = .5f;
    g_lut(i, 0, 1) = sq[i];
    g_lut(i, 0, 2) = .25f;
    g_lut(i, 0, 3) = .125f;
    b_lut(i, 0, 0) = .5f;
    b_lut(i, 0, 1) = .25f;
    b_lut(i, 0, 2) = inv[i];
    b_lut(i, 0, 3) = .125f;
  }

  const float na = std::nextafter(.5f, 0.f), ob = std::nextafter(1.f, 2.f);
  set_channels(mask_tex, 0, {{
      {{0.f, .75f, -.5f, 2.f, .5f, na, .1f, 0.f, 1.f / 16.f}},
      {{0.f, .5f, .25f, .5f, .5f, 1.f / 3.f, .2f, 1.f, 1.f / 8.f}},
      {{0.f, .25f, 0.f, .25f, .5f, 1.f / 7.f, .3f, 0.f, 1.f / 4.f}},
      {{0.f, 1.f, .75f, .5f, .5f, ob, .4f, 1.f, .5f}},
  }});
  set_channels(mask_tex, 1, {{
      {{.5f, .25f, 1.5f, 0.f, ob, .125f, .4f, 1.f, .5f}},
      {{0.f, .75f, -.25f, 2.f, .5f, .375f, .3f, 0.f, .25f}},
      {{.5f, .5f, .5f, .5f, .5f, .625f, .2f, 1.f, .125f}},
      {{0.f, 1.f, .25f, -1.f, 2.f, .875f, .1f, 0.f, .0625f}},
  }});
  set_channels(extra_tex, 0, {{
      {{0.f, .25f, .5f, 1.5f, .5f, 1.f / 3.f, .3f, 1.f, .0625f}},
      {{0.f, .5f, -.5f, .5f, .5f, 1.f / 7.f, .2f, 0.f, .125f}},
      {{0.f, .75f, .25f, .25f, .5f, na, .1f, 1.f, .25f}},
      {{0.f, 1.f, 1.f, .5f, .5f, ob, .4f, 0.f, .5f}},
  }});
  set_channels(extra_tex, 1, {{
      {{.5f, .75f, 2.f, 0.f, na, 1.f / 16.f, .4f, 1.f, .5f}},
      {{0.f, .25f, -.5f, 1.5f, .5f, 1.f / 8.f, .3f, 0.f, .25f}},
      {{.5f, .5f, .5f, .5f, .5f, 1.f / 4.f, .2f, 1.f, .125f}},
      {{0.f, 1.f, 1.5f, -.25f, 2.f, .5f, .1f, 0.f, .0625f}},
  }});

  const float alphas[8]{-1.f, -0.f, 0.f, 1e-7f, .25f, .5f, 1.f, 2.f};
  const float grid[8]{0.f, 1e-7f, .25f, std::nextafter(.5f, 0.f), .5f,
                      std::nextafter(.5f, 1.f), .75f, 1.f};
  std::mt19937 rng(0x108c0de);
  auto unit = [&]() { return float(rng() >> 8) / 16777216.f; };

  for (int x = 0; x < Count; ++x) {
    for (int c = 0; c < 3; ++c) src(x, c) = grid[(x + 3 * c) % 8];
    src(x, 3) = alphas[(x / 8) % 8];
    alpha(x) = alphas[x % 8];
    mask_u(x) = grid[x % 8];
    mask_v(x) = (x & 1) ? .75f : .25f;
    extra_u(x) = grid[(x + 5) % 8];
    extra_v(x) = (x & 2) ? .75f : .25f;
    if (x >= Boundary) {
      for (int c = 0; c < 3; ++c) src(x, c) = unit();
      src(x, 3) = alphas[int(unit() * 8.f) & 7];
      alpha(x) = alphas[int(unit() * 8.f) & 7];
      mask_u(x) = unit();
      mask_v(x) = unit() * .5f + .25f;
      extra_u(x) = unit();
      extra_v(x) = unit() * .5f + .25f;
    }
  }
  // Rows 0..7: both masks sample an all-zero texel (u=0 at v=1 is not zero, so
  // force v=0). These are the exact no-effect source-copy rows.
  for (int x = 0; x < 8; ++x) {
    mask_u(x) = 0.f;
    mask_v(x) = .25f;
    extra_u(x) = 0.f;
    extra_v(x) = .25f;
  }
  // Rows 4..7 carry out-of-range source values that a no-effect copy must keep.
  src(4, 0) = -.5f;
  src(5, 0) = 1.5f;
  src(6, 0) = std::nextafter(1.f, 2.f);
  src(7, 1) = -.25f;
  src(7, 2) = 2.f;
  // Rows 8..15: multi-channel sums and single-channel values beyond [0,1].
  for (int x = 8; x < 16; ++x) {
    mask_u(x) = float(1 + (x & 3));
    extra_u(x) = float(1 + ((x + 1) & 3));
  }
  // Rows 16..23: mask ties and the v=0.5 tie.
  for (int x = 16; x < 24; ++x) {
    mask_u(x) = float(4 + (x & 3));
    mask_v(x) = x == 20 ? .5f : .75f;
    extra_u(x) = float(4 + ((x + 2) & 3));
    extra_v(x) = x == 21 ? .5f : .25f;
  }
  // Rows 24..31: out-of-range alpha and negative/oversized masks.
  for (int x = 24; x < 32; ++x) {
    alpha(x) = (x & 1) ? -1.f : 2.f;
    mask_u(x) = float(2 + (x & 1));
    extra_u(x) = float(2 + ((x + 1) & 1));
  }
  src(24, 0) = -0.5f;
  src(25, 0) = 1.5f;
  src(26, 1) = -.25f;
  src(27, 2) = 2.f;
  src(28, 0) = 1e-8f;
  src(28, 1) = 0.f;
  src(28, 2) = 5e-9f;
}

// Graph-side texture object: one texture2D load returning an RGBA texel. The
// UVs are the caller's original coordinates; nearest index is test addressing.
static lc::SampleTexture texture(const Buffer<float> &tex, bool two_rows) {
  return [&tex, two_rows](Halide::Expr u, Halide::Expr v) -> lc::RGBA {
    Halide::Expr iu =
        Halide::cast<int32_t>(Halide::clamp(u, 0.f, 1.f) * TexScale);
    Halide::Expr iv = two_rows ? Halide::select(v < .5f, 0, 1) : Halide::Expr(0);
    return {tex(iu, iv, 0), tex(iu, iv, 1), tex(iu, iv, 2), tex(iu, iv, 3)};
  };
}

static lc::Samplers samplers(const Fixtures &fx, bool gray) {
  lc::Samplers s;
  if (gray) {
    s.lut = texture(fx.gray, false);
  } else {
    s.r_lut = texture(fx.r_lut, false);
    s.g_lut = texture(fx.g_lut, false);
    s.b_lut = texture(fx.b_lut, false);
  }
  s.mask = texture(fx.mask_tex, true);
  s.extra_mask = texture(fx.extra_tex, true);
  return s;
}

// Independent scalar F32 transcription of the six fragment bodies. It uses no
// header code and reads the same staged textures, so sampled values are the
// actual texels rather than CPU-recomputed callback expectations.
namespace oracle {

struct Out {
  F4 rgba;
  float weight;
  bool no_effect;
};

static int idx(float u) { return int(clamp01(u) * TexScale); }
static int row(float v) { return v < .5f ? 0 : 1; }

static F4 texel(const Buffer<float> &tex, bool two_rows, float u, float v) {
  const int i = idx(u), j = two_rows ? row(v) : 0;
  return {tex(i, j, 0), tex(i, j, 1), tex(i, j, 2), tex(i, j, 3)};
}

static float mask(F4 v, Mask channels) {
  switch (channels) {
    case Mask::Default:
    case Mask::R: return v[0];
    case Mask::G: return v[1];
    case Mask::B: return v[2];
    case Mask::A: return v[3];
    case Mask::RG: return clamp01(v[0] + v[1]);
    case Mask::RB: return clamp01(v[0] + v[2]);
    case Mask::RA: return clamp01(v[0] + v[3]);
    case Mask::GB: return clamp01(v[1] + v[2]);
    case Mask::GA: return clamp01(v[1] + v[3]);
    case Mask::BA: return clamp01(v[2] + v[3]);
    case Mask::RGB: return clamp01(v[0] + v[1] + v[2]);
    case Mask::RGA: return clamp01(v[0] + v[1] + v[3]);
    case Mask::RBA: return clamp01(v[0] + v[2] + v[3]);
    case Mask::GBA: return clamp01(v[1] + v[2] + v[3]);
    case Mask::RGBA: return clamp01(v[0] + v[1] + v[2] + v[3]);
  }
  throw std::runtime_error("invalid oracle mask");
}

static F3 curves(Curve curve, F4 src, const Fixtures &fx) {
  F3 ref;
  if (curve == Curve::Gray) {
    for (int c = 0; c < 3; ++c) ref[c] = fx.gray(idx(src[c]), 0, c);
  } else {
    ref[0] = fx.r_lut(idx(src[0]), 0, 0);
    ref[1] = fx.g_lut(idx(src[1]), 0, 1);
    ref[2] = fx.b_lut(idx(src[2]), 0, 2);
  }
  return ref;
}

static Out apply(Curve curve, Profile profile, Mask mask_flag, Mask extra_flag,
                 F4 src, float alpha, const Fixtures &fx,
                 float mu, float mv, float eu, float ev) {
  const F3 ref = curves(curve, src, fx);
  float weight = 1.f;
  if (profile != Profile::Normal) {
    const float w = mask(texel(fx.mask_tex, true, mu, mv), mask_flag);
    weight = w;
    if (profile == Profile::WithTwoMask) {
      const float e = mask(texel(fx.extra_tex, true, eu, ev), extra_flag);
      weight = weight * e;
    }
  }
  F4 res;
  for (int c = 0; c < 3; ++c)
    res[c] = clamp01(src[c] + (ref[c] - src[c]) * alpha);
  F4 out = src;
  for (int c = 0; c < 3; ++c)
    out[c] = src[c] * (1.f - weight) + res[c] * weight;
  return {out, weight, weight == 0.f};
}

} // namespace oracle

struct Counts {
  uint64_t comparisons = 0, rgb_checks = 0, alpha_bit_checks = 0,
           copy_bit_checks = 0, failures = 0;
  double max_rgb = 0;
  void compare(float got, float want, int channel, bool copy_rgb) {
    ++comparisons;
    const double error = std::abs(double(got) - double(want));
    const bool finite = std::isfinite(got) && std::isfinite(want);
    bool fail = !finite || error > Bound;
    if (channel == 3) {
      ++alpha_bit_checks;
      fail = fail || !bits(got, want);
    } else {
      ++rgb_checks;
      if (finite) max_rgb = std::max(max_rgb, error);
      if (copy_rgb) {
        ++copy_bit_checks;
        fail = fail || !bits(got, want);
      }
    }
    if (fail) {
      ++failures;
      if (failures <= 8)
        std::cerr << "mismatch channel=" << channel << " got=" << got
                  << " want=" << want << "\n";
    }
  }
};

static void run_variants(const Fixtures &fx, const std::vector<Variant> &variants,
                         const Halide::Target &target, bool gpu, Counts &counts) {
  using namespace Halide;
  Var x, y;
  const lc::RGBA src{fx.src(x, 0), fx.src(x, 1), fx.src(x, 2), fx.src(x, 3)};
  const Expr alpha = fx.alpha(x);
  const Expr mu = fx.mask_u(x), mv = fx.mask_v(x);
  const Expr eu = fx.extra_u(x), ev = fx.extra_v(x);
  const lc::Samplers gray = samplers(fx, true);
  const lc::Samplers rgb = samplers(fx, false);
  lc::RGBA value = src;
  for (int k = int(variants.size()) - 1; k >= 0; --k) {
    const Variant &v = variants[k];
    lc::RGBA out;
    if (v.curve == Curve::Gray) {
      if (v.profile == Profile::Normal) {
        out = lc::apply_gray(src, gray, alpha);
      } else if (v.profile == Profile::WithMask) {
        out = lc::apply_gray_with_mask(src, gray, alpha, v.mask, mu, mv);
      } else {
        out = lc::apply_gray_with_two_mask(src, gray, alpha, v.mask, mu, mv,
                                           v.extra, eu, ev);
      }
    } else {
      if (v.profile == Profile::Normal) {
        out = lc::apply_rgb_curves(src, rgb, alpha);
      } else if (v.profile == Profile::WithMask) {
        out = lc::apply_rgb_curves_with_mask(src, rgb, alpha, v.mask, mu, mv);
      } else {
        out = lc::apply_rgb_curves_with_two_mask(src, rgb, alpha, v.mask, mu, mv,
                                                 v.extra, eu, ev);
      }
    }
    for (int c = 0; c < 4; ++c) value[c] = select(y == k, out[c], value[c]);
  }
  Func f;
  f(x, y) = Tuple(value[0], value[1], value[2], value[3]);
  f.bound(x, 0, Count).bound(y, 0, int(variants.size()));
  if (!gpu) {
    f.vectorize(x, 8, TailStrategy::GuardWithIf);
  } else {
    Var bx, by, tx, ty;
    f.gpu_tile(x, y, bx, by, tx, ty, 32, 4, TailStrategy::GuardWithIf);
  }
  Realization result = f.realize({Count, int(variants.size())}, target);
  std::array<Buffer<float>, 4> out{result[0], result[1], result[2], result[3]};
  for (Buffer<float> &b : out) b.copy_to_host();
  for (size_t k = 0; k < variants.size(); ++k) {
    const Variant &v = variants[k];
    for (int i = 0; i < Count; ++i) {
      const F4 s{fx.src(i, 0), fx.src(i, 1), fx.src(i, 2), fx.src(i, 3)};
      const float a = fx.alpha(i);
      const oracle::Out want =
          oracle::apply(v.curve, v.profile, v.mask, v.extra, s, a, fx,
                        fx.mask_u(i), fx.mask_v(i), fx.extra_u(i), fx.extra_v(i));
      // Only the all-zero mask rows assert a no-effect source copy, against the
      // actual source buffer, not a CPU-recomputed callback value.
      const bool copy = want.no_effect && i < 8;
      for (int c = 0; c < 3; ++c) {
        counts.compare(out[c](i, int(k)), copy ? s[c] : want.rgba[c], c, copy);
      }
      // Alpha is the original fragment's strict copy of src_color.a.
      counts.compare(out[3](i, int(k)), s[3], 3, false);
    }
  }
}

struct Group {
  std::string name;
  std::vector<Variant> variants;
  Counts counts;
  std::string error;
  bool ran = false;
};

static void run_group(const Fixtures &fx, Group &group,
                      const Halide::Target &target, bool gpu) {
  try {
    for (size_t start = 0; start < group.variants.size(); start += 16) {
      std::vector<Variant> chunk(
          group.variants.begin() + start,
          group.variants.begin() +
              std::min(start + 16, group.variants.size()));
      run_variants(fx, chunk, target, gpu, group.counts);
    }
    group.ran = true;
  } catch (const std::exception &e) {
    group.error = e.what();
  }
}

static std::vector<Group> build_groups() {
  std::vector<Group> groups;
  for (Curve curve : {Curve::Gray, Curve::RGB}) {
    const bool gray = curve == Curve::Gray;
    const std::string family = gray ? "gray" : "rgb";
    // Complete six source profiles: no mask, primary mask, primary * extra.
    groups.push_back({family, {{curve, Profile::Normal}}, {}, "", false});
    Group with_mask{family + "_mask", {}, {}, "", false};
    for (int m = 0; m < 16; ++m)
      with_mask.variants.push_back(
          {curve, Profile::WithMask, Mask(m), Mask::Default});
    groups.push_back(std::move(with_mask));
    Group two_mask{family + "_two_mask", {}, {}, "", false};
    for (int m = 0; m < 16; ++m) {
      two_mask.variants.push_back(
          {curve, Profile::WithTwoMask, Mask(m), Mask::Default});
      two_mask.variants.push_back(
          {curve, Profile::WithTwoMask, Mask::Default, Mask(m)});
      two_mask.variants.push_back(
          {curve, Profile::WithTwoMask, Mask(m), Mask(m)});
    }
    groups.push_back(std::move(two_mask));
  }
  return groups;
}

// The header's public entry points must reject non-F32 scalars, empty
// samplers, invalid mask flags and non-F32 callback results.
static int rejections() {
  using namespace Halide;
  int count = 0;
  const lc::RGBA src{.25f, .5f, .75f, 1.f};
  const lc::Samplers none;
  // Legal vector/bool IR must be constructed as valid IR and then rejected by
  // the scalar-F32 guard; cast<float>(Ramp4) would throw before the API runs.
  const Expr invalid[]{
      Expr(), Expr(1), Expr(true), cast<uint8_t>(1), cast<double>(1.f),
      cast(Float(32, 4), Internal::Ramp::make(Expr(0.f), Expr(1.f), 4))};
  auto rejected = [&count](const std::function<void()> &fn) {
    bool threw = false;
    try {
      fn();
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    check(threw, "invalid input accepted"); ++count;
  };
  for (const Expr &bad : invalid) {
    lc::RGBA s = src;
    s[0] = bad;
    rejected([&] { (void)lc::apply_gray(s, none, .5f); });
    rejected([&] { (void)lc::apply_gray(src, none, bad); });
    rejected([&] { (void)lc::apply_rgb_curves(src, none, bad); });
    rejected([&] { (void)lc::apply_gray_with_mask(src, none, .5f, Mask::R,
                                                  bad, .5f); });
    rejected([&] { (void)lc::apply_rgb_curves_with_mask(
                       src, none, .5f, Mask::R, .5f, bad); });
    rejected([&] { (void)lc::apply_gray_with_two_mask(
                       src, none, .5f, Mask::R, .5f, .5f, Mask::R, bad, .5f); });
    rejected([&] { (void)lc::apply_rgb_curves_with_two_mask(
                       src, none, .5f, Mask::R, .5f, .5f, Mask::R, .5f, bad); });
    rejected([&] { lc::RGBA s = src; s[3] = bad; (void)lc::apply_gray(s, none, .5f); });
  }
  rejected([&] { (void)lc::apply_gray(src, none, .5f); });
  rejected([&] { (void)lc::apply_rgb_curves(src, none, .5f); });
  rejected([&] { (void)lc::apply_gray_with_mask(src, none, .5f, Mask::R, .5f, .5f); });
  rejected([&] { (void)lc::apply_rgb_curves_with_mask(src, none, .5f, Mask::RGBA, .5f, .5f); });
  for (int value : {-1, 16, 100}) {
    rejected([&] { (void)lc::apply_gray_with_mask(src, none, .5f, Mask(value), .5f, .5f); });
    rejected([&] { (void)lc::apply_gray_with_two_mask(
                       src, none, .5f, Mask::R, .5f, .5f, Mask(value), .5f, .5f); });
  }
  lc::Samplers bool_lut;
  bool_lut.lut = [](Expr u, Expr v) {
    return lc::RGBA{select(u < v, 1, 0), Expr(0.f), Expr(0.f), Expr(0.f)};
  };
  rejected([&] { (void)lc::apply_gray(src, bool_lut, .5f); });
  return count;
}

static std::vector<std::string> coverage_issues(const std::vector<Group> &groups) {
  bool seen[6]{}; // gray/rgb x normal/with-mask/two-mask
  bool primary[16]{}, extra[16]{};
  uint64_t copy = 0, alpha_extreme = 0, two_mask = 0;
  for (const Group &g : groups) {
    for (const Variant &v : g.variants) {
      const int curve = v.curve == Curve::Gray ? 0 : 3;
      const int profile = int(v.profile);
      seen[curve + profile] = true;
      primary[int(v.mask) & 15] = true;
      if (v.profile == Profile::WithTwoMask) {
        extra[int(v.extra) & 15] = true;
        ++two_mask;
      }
    }
    copy += g.counts.copy_bit_checks;
    alpha_extreme += g.counts.alpha_bit_checks;
  }
  std::vector<std::string> issues;
  for (int i = 0; i < 6; ++i)
    if (!seen[i]) issues.push_back("missing source profile " + std::to_string(i));
  for (int i = 0; i < 16; ++i) {
    if (!primary[i]) issues.push_back("missing primary mask macro " + std::to_string(i));
    if (!extra[i]) issues.push_back("missing extra mask macro " + std::to_string(i));
  }
  if (!copy) issues.push_back("missing no-effect source copy");
  if (!alpha_extreme) issues.push_back("missing alpha bit checks");
  if (!two_mask) issues.push_back("missing two-mask profile");
  return issues;
}

int main(int argc, char **argv) {
  std::string backend;
  bool bad = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--backend" && i + 1 < argc) {
      backend = argv[++i];
    } else {
      bad = true;
    }
  }
  if (bad || (backend != "cpu" && backend != "cuda" && backend != "opencl")) {
    std::cerr << "usage: lut_curves_contract --backend cpu|cuda|opencl\n";
    std::cout << "{\"pass\":false,\"usage_error\":true,\"failures\":1}\n";
    return 2;
  }
  try {
    Halide::Target target =
        Halide::get_host_target().with_feature(Halide::Target::StrictFloat);
    if (backend == "cuda") {
      target.set_feature(Halide::Target::CUDA);
      target.set_feature(Halide::Target::CUDACapability86);
    }
    if (backend == "opencl") target.set_feature(Halide::Target::OpenCL);
    check(target.has_feature(Halide::Target::StrictFloat),
          "StrictFloat required");
    const bool gpu = backend != "cpu";
    const int rejected = rejections();
    const Fixtures fx;
    std::vector<Group> groups = build_groups();
    uint64_t failures = 0, comparisons = 0, rgb = 0, alpha_bits = 0, copy_bits = 0;
    double max_rgb = 0;
    for (Group &group : groups) {
      run_group(fx, group, target, gpu);
      failures += group.counts.failures + (group.ran ? 0 : 1);
      comparisons += group.counts.comparisons;
      rgb += group.counts.rgb_checks;
      alpha_bits += group.counts.alpha_bit_checks;
      copy_bits += group.counts.copy_bit_checks;
      max_rgb = std::max(max_rgb, group.counts.max_rgb);
      std::cout << std::setprecision(17) << "{\"group\":\"" << group.name
                << "\",\"variants\":" << group.variants.size()
                << ",\"samples\":" << Count
                << ",\"comparisons\":" << group.counts.comparisons
                << ",\"failures\":" << group.counts.failures
                << ",\"ran\":" << (group.ran ? "true" : "false");
      if (!group.ran)
        std::cout << ",\"error\":\"" << group.error << "\"";
      std::cout << "}\n";
      std::cout.flush();
    }
    for (const std::string &issue : coverage_issues(groups)) {
      std::cerr << "coverage: " << issue << "\n";
      ++failures;
    }
    std::cout << std::setprecision(17) << "{\"backend\":\"" << backend
              << "\",\"target\":\"" << target.to_string()
              << "\",\"source_profiles\":6,\"random_samples\":" << Random
              << ",\"boundary_samples\":" << Boundary << ",\"samples\":" << Count
              << ",\"groups\":" << groups.size() << ",\"comparisons\":"
              << comparisons << ",\"rgb_comparisons\":" << rgb
              << ",\"copied_alpha_bit_checks\":" << alpha_bits
              << ",\"no_effect_copy_bit_checks\":" << copy_bits
              << ",\"rejections\":" << rejected << ",\"max_rgb_abs_error\":"
              << max_rgb << ",\"absolute_bound\":" << Bound
              << ",\"failures\":" << failures
              << ",\"pass\":" << (failures == 0 ? "true" : "false") << "}\n";
    return failures == 0 ? 0 : 1;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    std::cout << "{\"pass\":false,\"execution_error\":true,\"failures\":1}\n";
    return 1;
  }
}
