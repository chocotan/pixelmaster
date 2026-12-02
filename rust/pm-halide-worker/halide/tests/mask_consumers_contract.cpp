#include "../generator/graph/mask_consumers.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace m = pixelmaster::graph::mask_consumers;
using Halide::Buffer;
using F2 = std::array<float, 2>;
using F4 = std::array<float, 4>;
constexpr int N = 4225, W = 17, H = 13, Fields = 24;
constexpr double Tolerance = 5e-5;
// Echo columns. Copy channels are compared bit-for-bit against actual
// same-backend samples of the same input texture, never against CPU colors.
enum { ColRGBA = 0, ColDiscard = 4, ColUV = 5, ColFields = 7, ColTex = ColFields + Fields,
       ColMask = ColTex + 4, ColSample = ColMask + 4, ColMaskSample = ColSample + 4,
       ColSrcSample = ColMaskSample + 4, ColCount = ColSrcSample + 4 };

static void check(bool v, const char *msg) { if (!v) throw std::runtime_error(msg); }
static bool bits(float a, float b) { return std::memcmp(&a, &b, sizeof a) == 0; }

// Independent scalar transcription: volatile stores force each source F32 step.
namespace oracle {
static float add(float a, float b) { volatile float r = a + b; return r; }
static float sub(float a, float b) { volatile float r = a - b; return r; }
static float mul(float a, float b) { volatile float r = a * b; return r; }
static float div(float a, float b) { volatile float r = a / b; return r; }
static float clamp01(float x) { return std::clamp(x, 0.f, 1.f); }
static float root(float x) { volatile float r = std::sqrt(x); return r; }
static float gaussian(float x, float sigma) {
  volatile float xx = x * x, twice_sigma = 2.0f * sigma, den = twice_sigma * sigma, q = -xx / den;
  return float(std::exp(double(q)));
}
static F4 sample(const Buffer<float> &t, F2 uv, bool linear) {
  F4 r{};
  if (!linear) {
    int x = int(std::clamp(std::floor(mul(uv[0], float(W))), 0.f, float(W - 1)));
    int y = int(std::clamp(std::floor(mul(uv[1], float(H))), 0.f, float(H - 1)));
    for (int c = 0; c < 4; ++c) r[c] = t(x, y, c);
  } else {
    float px = sub(mul(uv[0], float(W)), .5f), py = sub(mul(uv[1], float(H)), .5f);
    float ix = std::floor(px), iy = std::floor(py), fx = sub(px, ix), fy = sub(py, iy);
    int x0 = int(std::clamp(ix, 0.f, float(W - 1))), x1 = int(std::clamp(add(ix, 1.f), 0.f, float(W - 1)));
    int y0 = int(std::clamp(iy, 0.f, float(H - 1))), y1 = int(std::clamp(add(iy, 1.f), 0.f, float(H - 1)));
    for (int c = 0; c < 4; ++c) {
      float a = add(mul(t(x0, y0, c), sub(1.f, fx)), mul(t(x1, y0, c), fx));
      float b = add(mul(t(x0, y1, c), sub(1.f, fx)), mul(t(x1, y1, c), fx));
      r[c] = add(mul(a, sub(1.f, fy)), mul(b, fy));
    }
  }
  return r;
}
static F4 copy_with_mask(const Buffer<float> &tex, const Buffer<float> &mask, F2 uv, F2 muv,
                         bool reverse, bool linear) {
  F4 c = sample(tex, uv, linear);
  float v = sample(mask, muv, linear)[0];
  if (reverse) v = sub(1.f, v);
  float a = mul(c[3], v);
  if (a < 0.000001f) return {0.f, 0.f, 0.f, 0.f};
  return {c[0], c[1], c[2], a};
}
static F4 blur(const Buffer<float> &t, F2 uv, float radius, float width, float height,
               bool horizontal, bool linear) {
  volatile float sigma = radius;
  volatile float stepf = sigma / 100.0f;
  stepf = stepf > 1.0f ? stepf : 1.0f;
  volatile float tx = 1.0f / width, ty = 1.0f / height;
  volatile float ksum = 0.5f;
  for (volatile float i = stepf; i <= sigma; i = i + stepf) ksum = ksum + gaussian(i, sigma);
  ksum = ksum * 2.0f;
  F2 step = horizontal ? F2{float(stepf * tx), 0.f} : F2{0.f, float(stepf * ty)};
  F4 c = sample(t, uv, linear);
  volatile float dx = 0.f, dy = 0.f;
  for (volatile float j = stepf; j <= sigma; j = j + stepf) {
    dx = dx + step[0];
    dy = dy + step[1];
    float w = gaussian(j, sigma);
    F4 a = sample(t, {add(uv[0], dx), add(uv[1], dy)}, linear);
    F4 b = sample(t, {sub(uv[0], dx), sub(uv[1], dy)}, linear);
    for (int k = 0; k < 4; ++k) c[k] = add(c[k], mul(add(a[k], b[k]), w));
  }
  for (int k = 0; k < 4; ++k) c[k] = div(c[k], ksum);
  return c;
}
static F4 min_alpha(const Buffer<float> &t, F2 uv, float min_alpha, bool only_has_value,
                    bool linear, bool &discard) {
  F4 ori = sample(t, uv, linear);
  discard = only_has_value && ori[0] < 0.001f;
  F4 r{};
  for (int c = 0; c < 3; ++c) r[c] = add(mul(sub(1.f, min_alpha), ori[c]), min_alpha);
  r[3] = 1.f;
  return r;
}
static F4 expand(const Buffer<float> &mask, F2 center, const F2 (&off)[8], bool first,
                 bool use_min, bool linear) {
  F4 c0 = sample(mask, center, linear);
  float initial = use_min ? std::min(c0[0], 0.f) : std::max(c0[0], 0.f);
  float cm = initial;
  F4 res{};
  F4 tap[8];
  for (int k = 0; k < 8; ++k) tap[k] = sample(mask, off[k], linear);
  auto limit = [&](float a, float b) { return use_min ? std::min(a, b) : std::max(a, b); };
  if (first) {
    res[3] = cm;
    cm = limit(tap[3][0], cm); cm = limit(tap[4][0], cm); res[2] = cm;
    cm = limit(tap[2][0], cm); cm = limit(tap[5][0], cm);
    cm = limit(tap[1][0], cm); cm = limit(tap[6][0], cm); res[1] = cm;
    cm = limit(tap[0][0], cm); cm = limit(tap[7][0], cm); res[0] = cm;
  } else {
    const int order[8] = {3, 4, 2, 5, 1, 6, 0, 7};
    const int ch[8] = {3, 2, 1, 1, 1, 1, 2, 3};
    for (int k = 0; k < 8; ++k) cm = limit(tap[order[k]][ch[order[k]]], cm);
    res = {cm, cm, cm, cm};
  }
  if (initial > 0.9999999f) res = {initial, initial, initial, initial};
  return res;
}
static F4 opacity(const Buffer<float> &t, F2 uv, float value, bool linear) {
  F4 c = sample(t, uv, linear);
  for (int k = 0; k < 4; ++k) c[k] = mul(c[k], value);
  return c;
}
static F4 threshold(const Buffer<float> &t, F2 uv, float value, bool linear) {
  bool on = sample(t, uv, linear)[0] >= value;
  float v = on ? 1.f : 0.f;
  return {v, v, v, v};
}
static F4 human(const Buffer<float> &tex, const Buffer<float> &mask, F2 uv, bool linear) {
  F4 c = sample(tex, uv, linear);
  float v = sample(mask, uv, linear)[0];
  return {c[0], c[1], c[2], mul(c[3], v)};
}
static F4 iris(const Buffer<float> &t, F2 src, F2 uv, bool linear) {
  F4 c = sample(t, src, linear);
  float d = root(add(mul(uv[0], uv[0]), mul(uv[1], uv[1])));
  if (d > 1.f) return c;
  float s = clamp01(div(sub(d, 1.f), sub(0.8f, 1.f)));
  float a = mul(mul(s, s), sub(3.f, mul(2.f, s)));
  float k = mul(a, 0.53f);
  const float mc[4] = {1.f, 0.f, 0.f, 1.f};
  F4 r{};
  for (int ch = 0; ch < 4; ++ch) r[ch] = add(mul(c[ch], sub(1.f, k)), mul(mc[ch], k));
  return r;
}
} // namespace oracle

struct Variant { int a = 0, b = 0; bool lin = false; };
// Radius choices: 0 and <= sigma/100 cover the empty and stepf==1 loops; 101
// is the smallest radius whose source stepf exceeds 1.0.
static const float Radii[] = {0.f, .5f, 1.f, 3.25f, 101.f};

struct Fixtures {
  Buffer<float> input{N, Fields}, tex{W, H, 4}, mask{W, H, 4};
  static constexpr float edge[16] = {-2.f, -1.f, -0.f, 0.f, 0.001f, 0.001f, 0.001f,
                                     .5f, 1.f, 1.f, 2.f, 1e-6f, 1e-6f, 1e-6f,
                                     0.9999999f, 0.9999999f};
  Fixtures() {
    std::mt19937 random(0x110b10f);
    auto unit = [&]() { return float(random() >> 8) / 16777216.f; };
    for (int c = 0; c < 4; ++c)
      for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
          tex(x, y, c) = (unit() * 2.f - .5f) * (c == 3 ? .5f : 1.f);
          mask(x, y, c) = unit() * 2.f - .5f;
          if (c == 0) mask(x, y, c) = unit(); // body masks are 0..1
        }
    // Exact cutoff texels plus one ULP on each side, sampled by index below.
    const float red[9] = {0.9999999f, std::nextafter(0.9999999f, 1.f),
      std::nextafter(0.9999999f, 0.f), 0.001f, std::nextafter(0.001f, 0.f),
      std::nextafter(0.001f, 1.f), 0.f, 1.f, .5f};
    const float alpha[9] = {1e-6f, std::nextafter(1e-6f, 0.f),
      std::nextafter(1e-6f, 1.f), 0.9999999f, std::nextafter(0.9999999f, 1.f),
      0.001f, std::nextafter(0.001f, 0.f), 0.f, 1.f};
    for (int x = 0; x < 9; ++x) {
      tex(x, 0, 0) = red[x];
      tex(x, 0, 3) = alpha[x];
      mask(x, 0, 0) = 1.f; // product with alpha lands exactly on the constants
    }
    for (int i = 0; i < N; ++i) {
      for (int k = 0; k < Fields; ++k)
        input(i, k) = k < 8 ? unit() * 1.5f - .25f : unit() * .7f - .35f;
      if (i < 128)
        for (int k = 0; k < Fields; ++k) input(i, k) = edge[(i * 5 + k * 3) % 16];
      input(i, 6) = unit() * 1.5f - .25f;
      input(i, 7) = unit() * 1.5f - .25f;
    }
    // Rows 0..15: exact cutoff texels in row 0 (alpha and red boundaries).
    for (int i = 0; i < 16; ++i) {
      int x = i % 9;
      input(i, 0) = float(x + .5f) / float(W);
      input(i, 1) = .5f / float(H);
      input(i, 2) = input(i, 0);
      input(i, 3) = input(i, 1);
    }
    // Rows 32..58: threshold equal to the sampled red, then +/-1 ULP.
    for (int i = 32; i < 59; ++i) {
      int x = (i - 32) % 9, mode = ((i - 32) / 9) % 3;
      input(i, 0) = float(x + .5f) / float(W);
      input(i, 1) = .5f / float(H);
      input(i, 2) = input(i, 0);
      input(i, 3) = input(i, 1);
      float v = tex(x, 0, 0);
      input(i, 5) = mode == 0 ? v : (mode == 1 ? std::nextafter(v, 1.f) : std::nextafter(v, 0.f));
    }
    // Rows 64..95: iris radius boundaries around d == 1 and d == 0.8.
    const F2 discs[10] = {{1.f, 0.f}, {std::nextafter(1.f, 0.f), 0.f},
      {1.f, std::nextafter(0.f, 1.f)}, {.8f, 0.f}, {std::nextafter(.8f, 0.f), 0.f},
      {std::nextafter(.8f, 1.f), 0.f}, {0.f, 0.f}, {.6f, .8f}, {.28f, .96f}, {-1.f, 0.f}};
    for (int i = 64; i < 96; ++i) {
      input(i, 0) = discs[(i - 64) % 10][0];
      input(i, 1) = discs[(i - 64) % 10][1];
    }
    // Rows 96..127: asymmetric extreme tap offsets, one axis at a time.
    const float taps[8] = {0.f, 1.f / float(W), 1.f / float(H), 2.f, -2.f, -1.f / float(W), 0.f, 3.f};
    for (int i = 96; i < 128; ++i)
      for (int k = 0; k < 8; ++k) {
        input(i, 8 + 2 * k) = taps[(k + i) % 8];
        input(i, 9 + 2 * k) = taps[(k + i + 3) % 8];
      }
  }
};

static m::Sampler sampler(const Buffer<float> &t, bool linear) {
  return [&t, linear](Halide::Expr x, Halide::Expr y) -> m::RGBA {
    using namespace Halide;
    m::detail::Stage s;
    if (!linear) {
      Expr ix = cast<int32_t>(clamp(floor(s.mul(x, float(W))), 0.f, float(W - 1)));
      Expr iy = cast<int32_t>(clamp(floor(s.mul(y, float(H))), 0.f, float(H - 1)));
      return s.finish({t(ix, iy, 0), t(ix, iy, 1), t(ix, iy, 2), t(ix, iy, 3)});
    }
    Expr px = s.sub(s.mul(x, float(W)), .5f), py = s.sub(s.mul(y, float(H)), .5f);
    Expr ix = s.let(floor(px)), iy = s.let(floor(py)), fx = s.sub(px, ix), fy = s.sub(py, iy);
    Expr x0 = cast<int32_t>(clamp(ix, 0.f, float(W - 1)));
    Expr x1 = cast<int32_t>(clamp(s.add(ix, 1.f), 0.f, float(W - 1)));
    Expr y0 = cast<int32_t>(clamp(iy, 0.f, float(H - 1)));
    Expr y1 = cast<int32_t>(clamp(s.add(iy, 1.f), 0.f, float(H - 1)));
    m::RGBA r;
    for (int c = 0; c < 4; ++c) {
      Expr a = s.add(s.mul(t(x0, y0, c), s.sub(1.f, fx)), s.mul(t(x1, y0, c), fx));
      Expr b = s.add(s.mul(t(x0, y1, c), s.sub(1.f, fx)), s.mul(t(x1, y1, c), fx));
      r[c] = s.add(s.mul(a, s.sub(1.f, fy)), s.mul(b, fy));
    }
    return s.finish(r);
  };
}

static std::vector<Variant> variants(int group) {
  std::vector<Variant> r;
  switch (group) {
    case 0: for (int rev = 0; rev < 2; ++rev) for (bool lin : {false, true}) r.push_back({rev, 0, lin}); break;
    case 1:
      for (int i = 0; i < 4; ++i) { r.push_back({i, 0, false}); r.push_back({i, 1, true}); }
      r.push_back({4, 0, false}); // radius 101: source stepf exceeds 1.0
      break;
    case 2: for (int only = 0; only < 2; ++only) for (bool lin : {false, true}) r.push_back({0, only, lin}); break;
    case 3: for (int first = 0; first < 2; ++first) for (int lim = 0; lim < 2; ++lim) r.push_back({first, lim, false}); break;
    case 4: case 5: for (bool lin : {false, true}) r.push_back({0, 0, lin}); break;
    default: for (bool lin : {false, true}) r.push_back({0, 0, lin}); break;
  }
  return r;
}

struct Expected { F4 c; bool discard; };
static Expected expected(int group, const Fixtures &f, int i, Variant v) {
  using namespace oracle;
  const F2 uv{f.input(i, 0), f.input(i, 1)}, muv{f.input(i, 2), f.input(i, 3)};
  const F2 src{f.input(i, 6), f.input(i, 7)};
  F2 off[8];
  for (int k = 0; k < 8; ++k) off[k] = {f.input(i, 8 + 2 * k), f.input(i, 9 + 2 * k)};
  bool discard = false;
  F4 c{};
  switch (group) {
    case 0: c = copy_with_mask(f.tex, f.mask, uv, muv, v.a == 1, v.lin); break;
    case 1: c = blur(f.tex, uv, Radii[v.a], float(W), float(H), v.b == 1, v.lin); break;
    case 2: c = min_alpha(f.tex, uv, f.input(i, 4), v.b == 1, v.lin, discard); break;
    case 3: c = expand(f.mask, uv, off, v.a == 1, v.b == 1, v.lin); break;
    case 4: c = opacity(f.tex, uv, f.input(i, 4), v.lin); break;
    case 5: c = threshold(f.tex, uv, f.input(i, 5), v.lin); break;
    case 6: c = human(f.tex, f.mask, uv, v.lin); break;
    default: c = iris(f.tex, src, uv, v.lin); break;
  }
  return {c, discard};
}

static void near(float a, float b, const char *why) {
  if (!std::isfinite(a) || !std::isfinite(b) || std::abs(double(a) - double(b)) > Tolerance) {
    std::cerr << why << " actual=" << a << " expected=" << b << '\n';
    throw std::runtime_error(why);
  }
}

static void run_variant(int group, const Fixtures &f, Variant v, const Halide::Target &target) {
  using namespace Halide;
  Var x("x"), y("y"), c("c");
  m::UVExpr uv{f.input(x, 0), f.input(x, 1)}, muv{f.input(x, 2), f.input(x, 3)};
  m::UVExpr src_uv{f.input(x, 6), f.input(x, 7)};
  std::array<m::UVExpr, 8> off;
  for (int k = 0; k < 8; ++k) off[k] = {f.input(x, 8 + 2 * k), f.input(x, 9 + 2 * k)};
  auto tex = sampler(f.tex, v.lin), mask = sampler(f.mask, v.lin);
  m::RGBA rgba{Expr(0.f), Expr(0.f), Expr(0.f), Expr(0.f)};
  Expr discard = Halide::cast<bool>(false);
  switch (group) {
    case 0: rgba = m::copy_with_mask(tex, mask, uv, muv, v.a == 1); break;
    case 1: rgba = m::layer_mask_blur(tex, uv, m::blur_plan(Radii[v.a], float(W), float(H), v.b == 1)); break;
    case 2: {
      m::MinAlphaResult r = m::mask_min_alpha(tex, uv, f.input(x, 4), v.b == 1);
      rgba = r.rgba; discard = r.discard; break;
    }
    case 3: {
      auto limit = v.b == 1 ? m::Limit([](Expr a, Expr b) { return Halide::min(a, b); })
                            : m::Limit([](Expr a, Expr b) { return Halide::max(a, b); });
      rgba = m::expand_shrink9(mask, uv, off, v.a == 1, limit); break;
    }
    case 4: rgba = m::mask_opacity(tex, uv, f.input(x, 4)); break;
    case 5: rgba = m::mask_threshold(tex, uv, f.input(x, 5)); break;
    case 6: rgba = m::human_mask_restore(tex, mask, uv); break;
    default: rgba = m::iris_red_mask(tex, src_uv, uv); break;
  }
  m::RGBA tex_at = tex(uv[0], uv[1]), mask_at = mask(uv[0], uv[1]), src_at = tex(src_uv[0], src_uv[1]);
  std::vector<Expr> values(rgba.begin(), rgba.end());
  values.push_back(select(discard, Expr(1.f), Expr(0.f)));
  values.push_back(uv[0]); values.push_back(uv[1]);
  for (int k = 0; k < Fields; ++k) values.push_back(f.input(x, k));
  for (int k = 0; k < 4; ++k) values.push_back(f.tex(x % W, (x / W) % H, k));
  for (int k = 0; k < 4; ++k) values.push_back(f.mask(x % W, (x / W) % H, k));
  for (int k = 0; k < 4; ++k) values.push_back(tex_at[k]);
  for (int k = 0; k < 4; ++k) values.push_back(mask_at[k]);
  for (int k = 0; k < 4; ++k) values.push_back(src_at[k]);
  check(int(values.size()) == int(ColCount), "column layout");
  Func out;
  out(x, y, c) = mux(c, values);
  out.bound(c, 0, int(values.size()));
  if (target.has_gpu_feature()) {
    Var tx("tx"), ty("ty");
    out.gpu_tile(x, y, tx, ty, 16, 4, TailStrategy::GuardWithIf);
  } else {
    out.vectorize(x, 8, TailStrategy::GuardWithIf);
  }
  Buffer<float> actual(N, 1, int(values.size()));
  out.realize(actual, target);
  actual.copy_to_host();
  int below = 0, above = 0, early = 0, late = 0, on = 0, off_count = 0, outside = 0, inside = 0;
  int copy_checked = 0, discarded = 0;
  for (int i = 0; i < N; ++i) {
    Expected e = expected(group, f, i, v);
    bool got_discard = actual(i, 0, ColDiscard) != 0.f;
    check(got_discard == e.discard, "discard flag");
    if (got_discard) ++discarded;
    if (!e.discard) for (int k = 0; k < 4; ++k) near(actual(i, 0, ColRGBA + k), e.c[k], "RGBA");
    // Every supplied scalar and both texture inputs echo by bits, from the
    // backend that actually ran.
    for (int k = 0; k < Fields; ++k) check(bits(actual(i, 0, ColFields + k), f.input(i, k)), "scalar input echo bits");
    for (int k = 0; k < 4; ++k) {
      check(bits(actual(i, 0, ColTex + k), f.tex(i % W, (i / W) % H, k)), "RGBA texture input bits");
      check(bits(actual(i, 0, ColMask + k), f.mask(i % W, (i / W) % H, k)), "mask texture input bits");
    }
    // Same-backend input sampler echoes (never a CPU-computed expectation).
    F4 ts = oracle::sample(f.tex, {f.input(i, 0), f.input(i, 1)}, v.lin);
    F4 ms = oracle::sample(f.mask, {f.input(i, 0), f.input(i, 1)}, v.lin);
    F4 ss = oracle::sample(f.tex, {f.input(i, 6), f.input(i, 7)}, v.lin);
    for (int k = 0; k < 4; ++k) {
      near(actual(i, 0, ColSample + k), ts[k], "sampled color input");
      near(actual(i, 0, ColMaskSample + k), ms[k], "sampled mask input");
      near(actual(i, 0, ColSrcSample + k), ss[k], "sampled source input");
    }
    if (group == 0) {
      float alpha = oracle::sample(f.tex, {f.input(i, 0), f.input(i, 1)}, v.lin)[3];
      float mv = oracle::sample(f.mask, {f.input(i, 2), f.input(i, 3)}, v.lin)[0];
      if (v.a == 1) mv = 1.f - mv;
      float product = alpha * mv;
      if (product < 0.000001f) {
        for (int k = 0; k < 4; ++k) check(bits(actual(i, 0, ColRGBA + k), 0.f), "cutoff must zero every channel");
        ++below;
      } else {
        for (int k = 0; k < 3; ++k) check(bits(actual(i, 0, ColRGBA + k), actual(i, 0, ColSample + k)), "copied rgb bits");
        ++above; ++copy_checked;
      }
    }
    if (group == 2) {
      check(bits(actual(i, 0, ColRGBA + 3), 1.f), "minAlpha output alpha must be exactly 1.0f");
    }
    if (group == 3) {
      float raw_center = actual(i, 0, ColMaskSample);
      float center = v.b == 1 ? std::min(raw_center, 0.f) : std::max(raw_center, 0.f);
      if (center > 0.9999999f) {
        for (int k = 0; k < 4; ++k) check(bits(actual(i, 0, ColRGBA + k), center), "early-out must copy initial LIMIT bits");
        ++early;
      } else {
        if (v.a == 1) check(bits(actual(i, 0, ColRGBA + 3), center), "FIRST res.a must copy initial LIMIT bits");
        ++late;
      }
    }
    if (group == 4 && f.input(i, 4) == 1.f) {
      for (int k = 0; k < 4; ++k) check(bits(actual(i, 0, ColRGBA + k), actual(i, 0, ColSample + k)), "opacity 1 must copy bits");
      ++copy_checked;
    }
    if (group == 5) {
      float gray = oracle::sample(f.tex, {f.input(i, 0), f.input(i, 1)}, v.lin)[0];
      float want = gray >= f.input(i, 5) ? 1.f : 0.f;
      for (int k = 0; k < 4; ++k) check(bits(actual(i, 0, ColRGBA + k), want), "threshold must be exactly 0.0f or 1.0f");
      want == 1.f ? ++on : ++off_count;
    }
    if (group == 6) {
      for (int k = 0; k < 3; ++k) check(bits(actual(i, 0, ColRGBA + k), actual(i, 0, ColSample + k)), "restored rgb bits");
      ++copy_checked;
    }
    if (group == 7) {
      float d = std::sqrt(f.input(i, 0) * f.input(i, 0) + f.input(i, 1) * f.input(i, 1));
      if (d > 1.f) {
        for (int k = 0; k < 4; ++k) check(bits(actual(i, 0, ColRGBA + k), actual(i, 0, ColSrcSample + k)), "outside radius must copy source bits");
        ++outside;
      } else ++inside;
    }
  }
  if (group == 0) check(below > 0 && above > 0, "fixture must cross the alpha cutoff");
  if (group == 2 && v.b == 1) check(discarded > 0, "fixture must trigger the discard branch");
  if (group == 3) check(late > 0 && (v.b == 1 ? early == 0 : early > 0), "operator-specific expand early-out coverage");
  if (group == 5) check(on > 0 && off_count > 0, "fixture must cross the threshold");
  if (group == 7) check(outside > 0 && inside > 0, "fixture must cross the radius");
  if (group == 0 || group == 4 || group == 6) check(copy_checked > 0, "missing bit-copy checks");
}

static void api_checks() {
  using namespace Halide;
  m::UVExpr uv{Expr(.25f), Expr(.75f)};
  m::Sampler good = [](Expr, Expr) { return m::RGBA{Expr(0.f), Expr(1.f), Expr(2.f), Expr(3.f)}; };
  auto reject = [](auto fn) {
    bool caught = false;
    try { fn(); } catch (const std::invalid_argument &) { caught = true; }
    check(caught, "invalid API accepted");
  };
  // Legal vector IR is constructed first; rejection happens inside the API.
  Expr vector = cast(Float(32, 4), Internal::Ramp::make(Expr(0), Expr(1), 4));
  const std::vector<Expr> bad{Expr(), Expr(1), cast<double>(1.f), cast<bool>(Expr(1)), vector};
  for (const Expr &b : bad) {
    reject([&] { m::copy_with_mask(good, good, {b, uv[1]}, uv, false); });
    reject([&] { m::copy_with_mask(good, good, uv, {uv[0], b}, false); });
    reject([&] { m::layer_mask_blur(good, {uv[0], b}, m::blur_plan(1.f, 17.f, 13.f, true)); });
    reject([&] { m::mask_min_alpha(good, uv, b, false); });
    std::array<m::UVExpr, 8> off{};
    for (auto &o : off) o = uv;
    off[5] = {b, uv[1]};
    reject([&] {
      m::expand_shrink9(good, uv, off, true,
                        [](Expr a, Expr c) { return Halide::max(a, c); });
    });
    reject([&] { m::mask_opacity(good, uv, b); });
    reject([&] { m::mask_threshold(good, uv, b); });
    reject([&] { m::human_mask_restore(good, good, {b, uv[1]}); });
    reject([&] { m::iris_red_mask(good, {b, uv[1]}, uv); });
    reject([&] { m::iris_red_mask(good, uv, {uv[0], b}); });
    m::Sampler wrong = [b](Expr, Expr) { return m::RGBA{Expr(0.f), Expr(0.f), Expr(0.f), b}; };
    reject([&] { m::human_mask_restore(good, wrong, uv); });
    reject([&] { m::copy_with_mask(wrong, good, uv, uv, false); });
  }
  // A caller-supplied LIMIT must itself stay F32.
  reject([&] {
    m::expand_shrink9(good, uv, std::array<m::UVExpr, 8>{uv, uv, uv, uv, uv, uv, uv, uv}, false,
                      [](Expr, Expr) { return Expr(1); });
  });
  reject([&] { m::copy_with_mask({}, good, uv, uv, false); });
  reject([&] {
    std::array<m::UVExpr, 8> off{};
    for (auto &o : off) o = uv;
    m::expand_shrink9(good, uv, off, false, m::Limit());
  });
  reject([&] { m::blur_plan(1.f, 0.f, 13.f, true); });
  reject([&] { m::blur_plan(1.f, 17.f, -1.f, false); });
  check(m::blur_plan(0.f, 17.f, 13.f, true).weight.empty(), "radius 0 must have no taps");
  check(m::blur_plan(101.f, 17.f, 13.f, true).weight.size() == 99, "radius 101 source F32 accumulation tap count");
  m::MinAlphaResult r = m::mask_min_alpha(good, uv, Expr(.5f), true);
  check(r.discard.type() == Halide::Bool(), "discard must be Boolean");
}

int main(int argc, char **argv) {
  std::string backend = "cpu";
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--backend" && i + 1 < argc) backend = argv[++i];
    else { std::cerr << "usage: contract --backend cpu|cuda|opencl\n"; return 2; }
  }
  if (backend != "cpu" && backend != "cuda" && backend != "opencl") return 2;
  Halide::Target target = Halide::get_host_target().with_feature(Halide::Target::StrictFloat);
  if (backend == "cuda") target.set_feature(Halide::Target::CUDA);
  if (backend == "opencl") { target.set_feature(Halide::Target::OpenCL); target.set_feature(Halide::Target::CLDoubles); }
  bool passed = true;
  try { api_checks(); std::cout << "API PASS\n"; }
  catch (const std::exception &e) { passed = false; std::cerr << "API FAIL " << e.what() << '\n'; }
  Fixtures fixture;
  const char *names[]{"LayerCopyWithMask", "LayerMaskBlur", "LayerMaskMinAlpha", "MaskExpandShink9",
                      "MaskOpacity", "MaskThreshold", "HumanMaskRestore", "IrisRedMask"};
  for (int group = 0; group < 8; ++group) {
    int failed = 0, tested = 0;
    for (Variant v : variants(group)) {
      try { run_variant(group, fixture, v, target); }
      catch (const Halide::Error &e) { ++failed; std::cerr << names[group] << " variant=" << tested << " HALIDE FAIL " << e.what() << '\n'; }
      catch (const std::exception &e) { ++failed; std::cerr << names[group] << " variant=" << tested << " FAIL " << e.what() << '\n'; }
      ++tested;
    }
    std::cout << names[group] << ' ' << (failed ? "FAIL" : "PASS") << " variants=" << tested
              << " failed=" << failed << " rows=" << N << '\n';
    passed &= failed == 0;
  }
  return passed ? 0 : 1;
}
