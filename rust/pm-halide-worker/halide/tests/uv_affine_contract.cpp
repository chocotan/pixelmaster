// Compile-only contract for uv_affine.h. Source: the four plaintext fragments in
// ../source. Every expectation below comes from an independent scalar F32
// transcription plus the actual fixture buffers that are fed to the same backend,
// never from the header helpers and never from a CPU-computed affine result when a
// GPU step may have used an FMA.
#include "../generator/graph/uv_affine.h"
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ua = pixelmaster::graph::uv_affine;
using Halide::Expr;
using F = std::array<float, 4>;
using F2 = std::array<float, 2>;
constexpr float Tolerance = 5e-5f;
constexpr int W = 128;
constexpr int Channels = 7; // RGBA, valid, keep, sampler-coordinate oracle
constexpr int kUV = 0, kROI = 2, kImage = 4, kTL = 6, kDefault = 8, kClear = 12,
              kMat3 = 16, kMat4 = 25, kSource = 41, kSample = 45, kFields = 49;

struct Fixture {
  F2 uv{0.f, 0.f}, roi{0.f, 0.f}, image{0.f, 0.f}, tl{0.f, 0.f};
  F def{}, clear{}, src{}, sample{};
  std::array<float, 9> m3{};
  std::array<float, 16> m4{};
};

bool finite(const F2 &v) { return std::isfinite(v[0]) && std::isfinite(v[1]); }
bool finite(const F &v) {
  for (float x : v) if (!std::isfinite(x)) return false;
  return true;
}
template <std::size_t N> bool finite(const std::array<float, N> &v) {
  for (float x : v) if (!std::isfinite(x)) return false;
  return true;
}

// Independent scalar F32 transcription, in source operand order, with plain
// float operations (the build passes -ffp-contract=off, so no FMA).
namespace oracle {
inline float clamp01(float x) { return std::min(1.f, std::max(0.f, x)); }
inline float step_ge(float edge, float x) { return x >= edge ? 1.f : 0.f; }
// t = clamp((x-edge0)/(edge1-edge0),0,1); t*t*(3-2*t), as the GLSL spec states.
inline float smooth(float e0, float e1, float x) {
  float t = (x - e0) / (e1 - e0);
  t = clamp01(t);
  return t * t * (3.f - 2.f * t);
}
struct Affine {
  F2 uv{0.f, 0.f};
  bool inside = false;
  bool finite = true;
};
// frame 0 = Direct (mat3*vec3(uv,1)); frame 1 = RoiImage (WARP_TO_ROI).
inline Affine affine(int frame, const std::array<float, 9> &m, const F2 &uv,
                     const F2 &roi, const F2 &image, const F2 &tl) {
  Affine out;
  F2 p = uv;
  if (frame == 1)
    for (int i = 0; i < 2; ++i) {
      p[i] = (uv[i] * roi[i] + tl[i]) / image[i];
      if (!std::isfinite(p[i])) out.finite = false;
    }
  float v[3] = {p[0], p[1], 1.f}, o[3];
  for (int r = 0; r < 3; ++r) {
    o[r] = m[r * 3] * v[0] + m[r * 3 + 1] * v[1] + m[r * 3 + 2];
    if (!std::isfinite(o[r])) out.finite = false;
  }
  for (int i = 0; i < 2; ++i) {
    out.uv[i] = o[i] / o[2];
    if (!std::isfinite(out.uv[i])) out.finite = false;
  }
  out.inside = out.uv[0] >= 0.f && out.uv[0] <= 1.f && out.uv[1] >= 0.f && out.uv[1] <= 1.f;
  return out;
}
struct Perspective {
  F2 tap{0.f, 0.f};  // exact coordinate the shader samples
  F2 norm{0.f, 0.f}; // unclamped normalized coords
  float alpha = 0.f;
  bool keep = true;
  bool finite = true;
};
// mode 0 = Color (feathered mix), mode 1 = UVMAP_MODE.
inline Perspective perspective(int mode, const std::array<float, 16> &m, const F2 &frag,
                              const F2 &size) {
  Perspective out;
  float frame[2] = {frag[0] * size[0], frag[1] * size[1]};
  float wp[4];
  for (int r = 0; r < 4; ++r) {
    wp[r] = m[r * 4] * frame[0] + m[r * 4 + 1] * frame[1] + m[r * 4 + 3];
    if (!std::isfinite(wp[r])) out.finite = false;
  }
  out.keep = !(std::fabs(wp[3]) < 1e-6f);
  float coords[2] = {wp[0] / wp[3], wp[1] / wp[3]};
  out.norm = {coords[0] / size[0], coords[1] / size[1]};
  if (!std::isfinite(coords[0]) || !std::isfinite(coords[1]) ||
      !std::isfinite(out.norm[0]) || !std::isfinite(out.norm[1]))
    out.finite = false;
  if (mode == 1) {
    out.tap = {clamp01(out.norm[0]), clamp01(out.norm[1])};
    float ax = step_ge(0.f, out.norm[0]) * step_ge(out.norm[0], 1.f);
    float ay = step_ge(0.f, out.norm[1]) * step_ge(out.norm[1], 1.f);
    out.alpha = ax * ay;
    return out;
  }
  const float fx = 1.25f / size[0], fy = 1.25f / size[1];
  if (!std::isfinite(fx) || !std::isfinite(fy)) out.finite = false;
  const float ax = smooth(-fx, 0.f, out.norm[0]) * smooth(1.f + fx, 1.f, out.norm[0]);
  const float ay = smooth(-fy, 0.f, out.norm[1]) * smooth(1.f + fy, 1.f, out.norm[1]);
  if (!std::isfinite(ax) || !std::isfinite(ay) || !std::isfinite(ax * ay)) out.finite = false;
  out.alpha = ax * ay;
  out.tap = out.norm;
  return out;
}
} // namespace oracle

std::vector<Fixture> fixtures() {
  std::vector<Fixture> out;
  std::mt19937 rng(109);
  std::uniform_real_distribution<float> unit(0.f, 1.f), sym(-1.f, 1.f);
  Fixture base;
  base.uv = {0.25f, 0.75f};
  base.roi = {8.f, 6.f};
  base.image = {16.f, 12.f};
  base.tl = {2.f, 3.f};
  base.def = {0.1f, 0.2f, 0.3f, 0.f};
  base.clear = {0.05f, 0.15f, 0.25f, 1.f};
  base.src = {0.4f, 0.5f, 0.6f, 0.7f};
  base.sample = {0.9f, 0.8f, 0.7f, 0.6f};
  base.m3 = {1.f, 0.f, 0.125f, 0.f, 1.f, -0.25f, 0.f, 0.f, 1.f};
  base.m4 = {1.f, 0.f, 0.f, 0.5f, 0.f, 1.f, 0.f, 0.25f,
             0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f};
  for (int i = 0; i < 4096; ++i) {
    Fixture f = base;
    for (int k = 0; k < 2; ++k) {
      f.uv[k] = unit(rng);
      f.image[k] = 2.f + unit(rng) * 62.f;
      f.roi[k] = sym(rng) * 32.f;
      f.tl[k] = sym(rng) * 8.f;
    }
    for (int k = 0; k < 4; ++k) {
      f.def[k] = sym(rng);
      f.clear[k] = sym(rng);
      f.src[k] = unit(rng);
      f.sample[k] = unit(rng);
    }
    // Asymmetric, invertible scale/skew with a z row kept away from zero.
    f.m3 = {1.f + 0.3f * sym(rng), 0.3f * sym(rng), 0.4f * sym(rng),
            0.3f * sym(rng), 1.f + 0.3f * sym(rng), 0.4f * sym(rng),
            0.4f * sym(rng), 0.4f * sym(rng), 0.f};
    f.m3[8] = 0.5f + std::fabs(f.m3[6]) + std::fabs(f.m3[7]) + unit(rng);
    f.m4.fill(0.f);
    f.m4[0] = 1.f + 0.25f * sym(rng);
    f.m4[1] = 0.25f * sym(rng);
    f.m4[4] = 0.25f * sym(rng);
    f.m4[5] = 1.f + 0.25f * sym(rng);
    f.m4[3] = 0.25f * f.image[0] * sym(rng);
    f.m4[7] = 0.25f * f.image[1] * sym(rng);
    f.m4[10] = 1.f;
    f.m4[12] = 1e-4f * sym(rng);
    f.m4[13] = 1e-4f * sym(rng);
    f.m4[15] = 0.5f + unit(rng);
    out.push_back(f);
  }
  // Unit-square endpoints and F32 neighbours; identity matrices reproduce uv.
  const float edges[] = {-2.f, -1.f, -0.f, 0.f, std::nextafter(0.f, 1.f), 0.5f,
                         std::nextafter(1.f, 0.f), 1.f, std::nextafter(1.f, 2.f), 2.f};
  for (float e0 : edges)
    for (float e1 : edges) {
      Fixture f = base;
      f.uv = {e0, e1};
      f.m3 = {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};
      f.m4 = {1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f,
              0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f};
      out.push_back(f);
    }
  // Translation in the last F32 ulp neighbour crosses the closed boundary.
  for (float d : {-1e-7f, -0.f, 0.f, 1e-7f})
    for (float u : {-0.f, 0.f, 0.5f, 1.f}) {
      Fixture f = base;
      f.uv = {u, u};
      f.m3 = {1.f, 0.f, d, 0.f, 1.f, d, 0.f, 0.f, 1.f};
      out.push_back(f);
    }
  // Homogeneous divisor boundaries of the discard test.
  for (float w : {0.f, -0.f, 1e-6f, std::nextafter(1e-6f, 0.f),
                  std::nextafter(1e-6f, 1.f), -1e-6f,
                  -std::nextafter(1e-6f, 0.f), 1e-7f, -1e-7f, 1.f, 2.f}) {
    Fixture f = base;
    f.uv = {0.5f, 0.5f};
    f.m4 = {1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f,
            0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, w};
    out.push_back(f);
  }
  // 1.25-pixel feather edges for a 4x4 extent (feather = 0.3125).
  for (float u : {-0.3125f, 0.f, 0.3125f, 0.6875f, 1.f, 1.3125f})
    for (float d : {-1e-7f, 0.f, 1e-7f}) {
      Fixture f = base;
      f.image = {4.f, 4.f};
      f.uv = {u + d, u + d};
      f.m3 = {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};
      f.m4 = {1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f,
              0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f};
      out.push_back(f);
    }
  // Full channel alpha: src/sample/default/clear alpha at both endpoints, so the
  // supplied-pixel alpha and the warped alpha are distinguishable.
  for (float a : {0.f, -0.f, 0.5f, 1.f})
    for (float b : {0.f, -0.f, 0.5f, 1.f}) {
      Fixture f = base;
      f.src = {a, 0.25f, 0.75f, a};
      f.sample = {b, 0.5f, 0.5f, b};
      f.def = {b, 0.5f, 0.5f, b};
      f.clear = {a, 0.5f, 0.5f, b};
      out.push_back(f);
    }
  while (out.size() % W) out.push_back(base);
  return out;
}

uint32_t bits(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return u;
}
void equal(float got, float expected, const std::string &where) {
  if (!std::isfinite(got) || !std::isfinite(expected) || std::abs(got - expected) > Tolerance)
    throw std::runtime_error(where + " got=" + std::to_string(got) +
                             " expected=" + std::to_string(expected));
}
// Callback coordinates are Let variables; put the independent oracle flag in that scope.
Halide::Expr coordinate_scope(Halide::Expr scope, Halide::Expr flag) {
  if (const auto *let = scope.as<Halide::Internal::Let>())
    return Halide::Internal::Let::make(let->name, let->value, coordinate_scope(let->body, flag));
  return flag;
}

struct Harness {
  const std::vector<Fixture> &cases;
  Halide::Buffer<float> data;
  Halide::Buffer<float> expected_uv;
  Halide::Target target;
  bool cpu;
  int rows;
  Halide::Var x{"x"}, y{"y"}, c{"c"}, xo{"xo"}, yo{"yo"}, xi{"xi"}, yi{"yi"};
  float worst = 0.f;
  size_t checks = 0, validity_checks = 0, coordinate_checks = 0, copy_checks = 0;
  size_t host_rejections = 0, unused_field_checks = 0, excluded = 0;

  static int rows_for(size_t n) { return int((n + W - 1) / W); }
  Harness(const std::vector<Fixture> &fixtures, Halide::Target t, bool cpu_)
      : cases(fixtures), data(kFields, W, rows_for(fixtures.size())),
        expected_uv(2, W, rows_for(fixtures.size())), target(t), cpu(cpu_),
        rows(rows_for(fixtures.size())) {}

  struct Tap {
    int count = 0;
    Expr valid = Halide::cast<bool>(true);
  };
  ua::RGBA pixel(int offset) {
    return {data(offset + 0, x, y), data(offset + 1, x, y), data(offset + 2, x, y),
            data(offset + 3, x, y)};
  }
  ua::UV pixel2(int offset) { return {data(offset + 0, x, y), data(offset + 1, x, y)}; }
  ua::Mat3 mat3() {
    ua::Mat3 m;
    for (int k = 0; k < 9; ++k) m[k] = data(kMat3 + k, x, y);
    return m;
  }
  ua::Mat4 mat4() {
    ua::Mat4 m;
    for (int k = 0; k < 16; ++k) m[k] = data(kMat4 + k, x, y);
    return m;
  }
  // The supplied texture tap: actual same-backend input bits at the supplied pixel,
  // plus an independent check of the exact coordinate the source samples.
  ua::Sampler make_sampler(Tap &tap) {
    return [this, &tap](Expr u, Expr v) -> ua::RGBA {
      using namespace Halide;
      Expr right = abs(u - expected_uv(2 * tap.count, x, y)) <= Tolerance &&
                   abs(v - expected_uv(2 * tap.count + 1, x, y)) <= Tolerance;
      tap.valid = tap.valid && right;
      ++tap.count;
      return {data(kSample + 0, x, y), data(kSample + 1, x, y), data(kSample + 2, x, y),
              data(kSample + 3, x, y)};
    };
  }
  std::vector<Expr> channels(const ua::Result &r, Tap &tap) {
    std::vector<Expr> values(r.color.begin(), r.color.end());
    values.push_back(Halide::cast<float>(r.valid));
    values.push_back(Halide::cast<float>(r.keep));
    values.push_back(Halide::cast<float>(coordinate_scope(r.valid, tap.valid)));
    return values;
  }
  void schedule(Halide::Func &f) {
    using namespace Halide;
    f.bound(c, 0, Channels);
    if (cpu) f.parallel(y).vectorize(x, 8, TailStrategy::GuardWithIf);
    else f.gpu_tile(x, y, xo, yo, xi, yi, 16, 8, TailStrategy::GuardWithIf);
  }
  Halide::Func build(const std::vector<Expr> &values) {
    Halide::Func f;
    f(x, y, c) = Halide::mux(c, values);
    schedule(f);
    return f;
  }
  Halide::Buffer<float> realize(Halide::Func &f) {
    Halide::Buffer<float> got = f.realize({W, rows, Channels}, target);
    got.copy_to_host();
    return got;
  }
  // Negative probes: one perturbed pixel must be host-rejectable through valid; an
  // unused supplied field must not change the flag.
  void probe(Halide::Func &f, int field, float bad, size_t expected, const char *what) {
    const float saved = data(field, 0, 0);
    data(field, 0, 0) = bad;
    data.set_host_dirty();
    Halide::Buffer<float> got = f.realize({16, 8, Channels}, target);
    got.copy_to_host();
    size_t rejected = 0;
    for (int yy = 0; yy < 8; ++yy)
      for (int xx = 0; xx < 16; ++xx)
        if (got(xx, yy, 4) != 1.f) ++rejected;
    data(field, 0, 0) = saved;
    data.set_host_dirty();
    if (rejected != expected)
      throw std::runtime_error(std::string(what) + " field " + std::to_string(field) +
                               " flagged " + std::to_string(rejected) +
                               " of 128 pixels, expected " + std::to_string(expected));
    if (expected) ++host_rejections;
    else ++unused_field_checks;
  }
  void probe_nonfinite(Halide::Func &f, int base, int count, size_t expected,
                       const char *what) {
    for (int k = 0; k < count; ++k)
      for (float bad : {std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity()})
        probe(f, base + k, bad, expected, what);
  }
};

void run_warp(Harness &h) {
  for (size_t i = 0; i < h.cases.size(); ++i) {
    const Fixture &f = h.cases[i];
    const int xx = int(i) % W, yy = int(i) / W;
    h.expected_uv(0, xx, yy) = f.uv[0];
    h.expected_uv(1, xx, yy) = f.uv[1];
  }
  Harness::Tap tap;
  ua::Result r = ua::warp_texcoord(h.pixel2(kUV), h.make_sampler(tap));
  if (tap.count != 1) throw std::runtime_error("Warp must build exactly one tap");
  Halide::Func f = h.build(h.channels(r, tap));
  Halide::Buffer<float> got = h.realize(f);
  for (size_t i = 0; i < h.cases.size(); ++i) {
    const Fixture &fx = h.cases[i];
    const int xx = int(i) % W, yy = int(i) / W;
    ++h.validity_checks;
    ++h.coordinate_checks;
    if (!finite(fx.uv) || !finite(fx.sample)) {
      ++h.excluded;
      if (got(xx, yy, 4) != 0.f) throw std::runtime_error("Warp nonfinite input not rejected");
      continue;
    }
    if (got(xx, yy, 4) != 1.f) throw std::runtime_error("Warp rejected an in-domain fixture");
    if (got(xx, yy, 6) != 1.f) throw std::runtime_error("Warp tap coordinate differs from the supplied coordinate");
    if (got(xx, yy, 5) != 1.f) throw std::runtime_error("Warp never discards");
    for (int ch = 0; ch < 4; ++ch) {
      const float expected = h.data(kSample + ch, xx, yy);
      equal(got(xx, yy, ch), expected,
            "Warp case " + std::to_string(i) + " channel " + std::to_string(ch));
      // Actual source copy: output bits against the actual same-backend input sample.
      if (bits(got(xx, yy, ch)) != bits(expected))
        throw std::runtime_error("Warp supplied tap is not copied bit-exactly");
      ++h.copy_checks;
    }
  }
  h.probe_nonfinite(f, kUV, 2, 1, "Warp coordinate");
  h.probe_nonfinite(f, kSample, 4, 1, "Warp tap");
  // N8 tail: the guarded vector tail / GPU guard tile at a 13x5 origin region.
  Halide::Buffer<float> tail = f.realize({13, 5, Channels}, h.target);
  tail.copy_to_host();
  for (int yy = 0; yy < 5; ++yy)
    for (int xx = 0; xx < 13; ++xx)
      for (int ch = 0; ch < 4; ++ch)
        equal(tail(xx, yy, ch), h.data(kSample + ch, xx, yy), "Warp N8 tail copy");
}

void run_affine(Harness &h, ua::AffineFrame frame) {
  const int mode = frame == ua::AffineFrame::RoiImage ? 1 : 0;
  for (size_t i = 0; i < h.cases.size(); ++i) {
    const Fixture &f = h.cases[i];
    const int xx = int(i) % W, yy = int(i) / W;
    const oracle::Affine o = oracle::affine(mode, f.m3, f.uv, f.roi, f.image, f.tl);
    h.expected_uv(0, xx, yy) = o.uv[0];
    h.expected_uv(1, xx, yy) = o.uv[1];
  }
  Harness::Tap tap;
  ua::Result r = ua::warp_affine(frame, h.mat3(), h.pixel2(kUV), h.pixel2(kROI),
                                 h.pixel2(kImage), h.pixel2(kTL), h.pixel(kDefault),
                                 h.make_sampler(tap));
  if (tap.count != 1) throw std::runtime_error("WarpAffine must build exactly one tap");
  Halide::Func f = h.build(h.channels(r, tap));
  Halide::Buffer<float> got = h.realize(f);
  const std::string label = mode ? "WarpAffineRoiImage " : "WarpAffineDirect ";
  for (size_t i = 0; i < h.cases.size(); ++i) {
    const Fixture &fx = h.cases[i];
    const int xx = int(i) % W, yy = int(i) / W;
    const oracle::Affine o = oracle::affine(mode, fx.m3, fx.uv, fx.roi, fx.image, fx.tl);
    bool domain = finite(fx.uv) && finite(fx.m3) && finite(fx.def) && finite(fx.sample) &&
                  o.finite;
    if (mode)
      domain = domain && finite(fx.roi) && finite(fx.image) && finite(fx.tl) &&
               fx.image[0] > 0.f && fx.image[1] > 0.f;
    ++h.validity_checks;
    ++h.coordinate_checks;
    if (!domain) {
      ++h.excluded;
      if (got(xx, yy, 4) != 0.f) throw std::runtime_error(label + "nonfinite input not rejected");
      continue;
    }
    if (got(xx, yy, 4) != 1.f) throw std::runtime_error(label + "rejected an in-domain fixture");
    if (got(xx, yy, 6) != 1.f) throw std::runtime_error(label + "tap coordinate differs from the independent oracle");
    if (got(xx, yy, 5) != 1.f) throw std::runtime_error(label + "never discards");
    const int base = o.inside ? kSample : kDefault;
    for (int ch = 0; ch < 4; ++ch) {
      const float expected = h.data(base + ch, xx, yy);
      equal(got(xx, yy, ch), expected,
            label + "case " + std::to_string(i) + " channel " + std::to_string(ch));
      ++h.copy_checks;
      if (bits(got(xx, yy, ch)) != bits(expected))
        throw std::runtime_error(label + "supplied in/out-of-range pixel is not copied bit-exactly");
    }
  }
  h.probe_nonfinite(f, kUV, 2, 1, "WarpAffine coordinate");
  h.probe_nonfinite(f, kDefault, 4, 1, "WarpAffine default color");
  h.probe_nonfinite(f, kMat3, 9, 1, "WarpAffine matrix");
  h.probe_nonfinite(f, kSample, 4, 1, "WarpAffine tap");
  if (mode) {
    h.probe_nonfinite(f, kROI, 2, 1, "WarpAffine roi size");
    h.probe_nonfinite(f, kImage, 2, 1, "WarpAffine image size");
    h.probe_nonfinite(f, kTL, 2, 1, "WarpAffine tl point");
    for (int k = 0; k < 2; ++k)
      for (float bad : {0.f, -1.f})
        h.probe(f, kImage + k, bad, 1, "WarpAffine nonpositive image size");
  } else {
    h.probe_nonfinite(f, kROI, 2, 0, "WarpAffine unused roi size");
  }
}

void run_incremental(Harness &h) {
  for (size_t i = 0; i < h.cases.size(); ++i) {
    const Fixture &f = h.cases[i];
    const int xx = int(i) % W, yy = int(i) / W;
    const oracle::Affine o = oracle::affine(0, f.m3, f.uv, f.roi, f.image, f.tl);
    h.expected_uv(0, xx, yy) = o.uv[0];
    h.expected_uv(1, xx, yy) = o.uv[1];
  }
  Harness::Tap tap;
  ua::Result r = ua::warp_affine_incremental(h.pixel(kSource), h.mat3(), h.pixel2(kUV),
                                             h.pixel(kDefault), h.make_sampler(tap));
  if (tap.count != 1) throw std::runtime_error("WarpAffineIncremental must build exactly one tap");
  Halide::Func f = h.build(h.channels(r, tap));
  Halide::Buffer<float> got = h.realize(f);
  for (size_t i = 0; i < h.cases.size(); ++i) {
    const Fixture &fx = h.cases[i];
    const int xx = int(i) % W, yy = int(i) / W;
    const oracle::Affine o = oracle::affine(0, fx.m3, fx.uv, fx.roi, fx.image, fx.tl);
    const bool domain =
        finite(fx.src) && finite(fx.m3) && finite(fx.uv) && finite(fx.def) && finite(fx.sample) &&
        o.finite;
    ++h.validity_checks;
    ++h.coordinate_checks;
    if (!domain) {
      ++h.excluded;
      if (got(xx, yy, 4) != 0.f) throw std::runtime_error("WarpAffineIncremental nonfinite input not rejected");
      continue;
    }
    if (got(xx, yy, 4) != 1.f) throw std::runtime_error("WarpAffineIncremental rejected an in-domain fixture");
    if (got(xx, yy, 6) != 1.f) throw std::runtime_error("WarpAffineIncremental tap coordinate differs from the independent oracle");
    if (got(xx, yy, 5) != 1.f) throw std::runtime_error("WarpAffineIncremental never discards");
    for (int ch = 0; ch < 4; ++ch) {
      const float src = h.data(kSource + ch, xx, yy);
      const float ref = h.data((o.inside ? kSample : kDefault) + ch, xx, yy);
      const float expected = std::max(src, ref);
      equal(got(xx, yy, ch), expected,
            "WarpAffineIncremental case " + std::to_string(i) + " channel " +
                std::to_string(ch));
      // max() selects one actual same-backend input; it never computes a new pixel.
      const uint32_t actual = bits(got(xx, yy, ch));
      if (actual != bits(src) && actual != bits(ref))
        throw std::runtime_error("WarpAffineIncremental output is not one of the supplied pixels");
      ++h.copy_checks;
    }
  }
  h.probe_nonfinite(f, kSource, 4, 1, "WarpAffineIncremental source pixel");
  h.probe_nonfinite(f, kMat3, 9, 1, "WarpAffineIncremental matrix");
  h.probe_nonfinite(f, kUV, 2, 1, "WarpAffineIncremental coordinate");
  h.probe_nonfinite(f, kDefault, 4, 1, "WarpAffineIncremental default color");
  h.probe_nonfinite(f, kSample, 4, 1, "WarpAffineIncremental tap");
}

void run_perspective(Harness &h, ua::PerspectiveOutput output) {
  const int mode = output == ua::PerspectiveOutput::UVMap ? 1 : 0;
  for (size_t i = 0; i < h.cases.size(); ++i) {
    const Fixture &f = h.cases[i];
    const int xx = int(i) % W, yy = int(i) / W;
    const oracle::Perspective o = oracle::perspective(mode, f.m4, f.uv, f.image);
    h.expected_uv(0, xx, yy) = o.tap[0];
    h.expected_uv(1, xx, yy) = o.tap[1];
  }
  Harness::Tap tap;
  ua::Result r = ua::perspective_transform(output, h.mat4(), h.pixel2(kUV), h.pixel2(kImage),
                                           h.pixel(kClear), h.make_sampler(tap));
  if (tap.count != 1) throw std::runtime_error("PerspectiveTransform must build exactly one tap");
  Halide::Func f = h.build(h.channels(r, tap));
  Halide::Buffer<float> got = h.realize(f);
  const std::string label = mode ? "PerspectiveUVMap " : "PerspectiveColor ";
  for (size_t i = 0; i < h.cases.size(); ++i) {
    const Fixture &fx = h.cases[i];
    const int xx = int(i) % W, yy = int(i) / W;
    const oracle::Perspective o = oracle::perspective(mode, fx.m4, fx.uv, fx.image);
    ++h.validity_checks;
    ++h.coordinate_checks;
    // The discard test precedes the divide and is checked for every pixel.
    if (got(xx, yy, 5) != (o.keep ? 1.f : 0.f))
      throw std::runtime_error(label + "discard flag differs from |w| < 1e-6 for case " +
                               std::to_string(i));
    const bool domain = finite(fx.uv) && finite(fx.image) && finite(fx.clear) &&
                        finite(fx.m4) && finite(fx.sample) && fx.image[0] > 0.f &&
                        fx.image[1] > 0.f && o.finite;
    if (!domain) {
      ++h.excluded;
      if (got(xx, yy, 4) != 0.f) throw std::runtime_error(label + "nonfinite input not rejected");
      continue;
    }
    if (got(xx, yy, 4) != 1.f) throw std::runtime_error(label + "rejected an in-domain fixture");
    if (got(xx, yy, 6) != 1.f) throw std::runtime_error(label + "tap coordinate differs from the independent oracle");
    if (mode) {
      std::array<float, 4> added;
      for (int ch = 0; ch < 4; ++ch) {
        const float target = ch == 0 || ch == 3 ? 1.f : 0.f;
        volatile float co = (h.data(kClear + ch, xx, yy) * (1.f - o.alpha) + target * o.alpha) * 0.f;
        volatile float value = h.data(kSample + ch, xx, yy) + co;
        added[ch] = value;
      }
      for (int ch = 0; ch < 2; ++ch) {
        const float expected = added[ch] * o.alpha +
                               (o.norm[ch] - fx.uv[ch]);
        equal(got(xx, yy, ch), expected,
              label + "case " + std::to_string(i) + " channel " + std::to_string(ch));
      }
      for (int ch = 2; ch < 4; ++ch) {
        const float expected = added[ch];
        equal(got(xx, yy, ch), expected,
              label + "case " + std::to_string(i) + " channel " + std::to_string(ch));
        // Original sample + co fixes the sign of exact zero before BA is returned.
        if (bits(got(xx, yy, ch)) != bits(expected))
          throw std::runtime_error(label + "sampled BA plus co rounding bits differ");
        ++h.copy_checks;
      }
    } else {
      for (int ch = 0; ch < 4; ++ch) {
        const float expected = h.data(kClear + ch, xx, yy) * (1.f - o.alpha) +
                               h.data(kSample + ch, xx, yy) * o.alpha;
        equal(got(xx, yy, ch), expected,
              label + "case " + std::to_string(i) + " channel " + std::to_string(ch));
      }
    }
  }
  h.probe_nonfinite(f, kUV, 2, 1, "PerspectiveTransform coordinate");
  h.probe_nonfinite(f, kClear, 4, 1, "PerspectiveTransform clear color");
  h.probe_nonfinite(f, kMat4, 16, 1, "PerspectiveTransform matrix");
  h.probe_nonfinite(f, kSample, 4, 1, "PerspectiveTransform tap");
  for (int k = 0; k < 2; ++k)
    for (float bad : {0.f, -1.f})
      h.probe(f, kImage + k, bad, 1, "PerspectiveTransform nonpositive texture size");
  h.probe_nonfinite(f, kDefault, 4, 0, "PerspectiveTransform unused default color");
}

void type_contract() {
  using namespace Halide;
  const ua::RGBA zero{0.f, 0.f, 0.f, 0.f};
  const ua::UV uv{0.f, 0.f};
  ua::Mat3 m3;
  ua::Mat4 m4;
  for (Expr &e : m3) e = Expr(0.f);
  for (Expr &e : m4) e = Expr(0.f);
  const ua::Sampler ok = [](Expr u, Expr v) -> ua::RGBA { return {u, v, 0.f, 0.f}; };
  auto reject = [](const char *what, auto action) {
    bool bad = false;
    try {
      action();
    } catch (const std::invalid_argument &) {
      bad = true;
    }
    if (!bad) throw std::runtime_error(std::string("invalid input accepted: ") + what);
  };
  // A real scalar Float32 operands set is required: these are valid Halide
  // Float32x4 values, not a broadcast cast<float> of a Ramp.
  const Expr vector4 =
      cast(Float(32, 4), Internal::Ramp::make(Expr(0.f), Expr(1.f), 4));
  for (int bad : {2, 3, 100})
    reject("affine frame enum", [&] {
      ua::warp_affine(static_cast<ua::AffineFrame>(bad), m3, uv, uv, uv, uv, zero, ok);
    });
  for (int bad : {-1, 2, 100})
    reject("perspective output enum", [&] {
      ua::perspective_transform(static_cast<ua::PerspectiveOutput>(bad), m4, uv, uv, zero, ok);
    });
  reject("missing sampler", [&] { ua::warp_texcoord(uv, {}); });
  reject("missing sampler", [&] { ua::warp_affine(ua::AffineFrame::Direct, m3, uv, uv, uv, uv, zero, {}); });
  reject("missing sampler", [&] { ua::warp_affine_incremental(zero, m3, uv, zero, {}); });
  reject("missing sampler", [&] { ua::perspective_transform(ua::PerspectiveOutput::Color, m4, uv, uv, zero, {}); });
  // Every supplied operand group with a wrong scalar type, and a real valid
  // Float32x4 value (a Ramp cast to Float(32,4)), must be rejected per group.
  for (int group = 0; group < 4; ++group) {
    const int lanes = group == 1 ? 9 : group == 2 ? 16 : 4;
    for (int k = 0; k < lanes; ++k)
      for (int wide = 0; wide <= 1; ++wide) {
        const Expr bad = wide ? vector4 : cast<double>(Expr(0.f));
        ua::UV q{0.f, 0.f};
        ua::Mat3 n3 = m3;
        ua::Mat4 n4 = m4;
        ua::RGBA f = zero;
        if (group == 0) q[k % 2] = bad;
        if (group == 1) n3[k] = bad;
        if (group == 2) n4[k] = bad;
        if (group == 3) f[k] = bad;
        if (group == 0) {
          reject("Warp coordinate", [&] { ua::warp_texcoord(q, ok); });
          reject("WarpAffine coordinate", [&] {
            ua::warp_affine(ua::AffineFrame::Direct, m3, q, uv, uv, uv, zero, ok);
          });
          reject("WarpAffineRoiImage coordinate", [&] {
            ua::warp_affine(ua::AffineFrame::RoiImage, m3, q, uv, uv, uv, zero, ok);
          });
          reject("WarpAffineIncremental coordinate", [&] {
            ua::warp_affine_incremental(zero, m3, q, zero, ok);
          });
          reject("PerspectiveTransform coordinate", [&] {
            ua::perspective_transform(ua::PerspectiveOutput::Color, m4, q, uv, zero, ok);
          });
        } else if (group == 1) {
          reject("WarpAffine matrix", [&] {
            ua::warp_affine(ua::AffineFrame::Direct, n3, uv, uv, uv, uv, zero, ok);
          });
          reject("WarpAffineIncremental matrix", [&] {
            ua::warp_affine_incremental(zero, n3, uv, zero, ok);
          });
        } else if (group == 2) {
          reject("PerspectiveTransform matrix", [&] {
            ua::perspective_transform(ua::PerspectiveOutput::UVMap, n4, uv, uv, zero, ok);
          });
        } else {
          reject("WarpAffine default color", [&] {
            ua::warp_affine(ua::AffineFrame::Direct, m3, uv, uv, uv, uv, f, ok);
          });
          reject("WarpAffineIncremental source", [&] {
            ua::warp_affine_incremental(f, m3, uv, zero, ok);
          });
          reject("PerspectiveTransform clear color", [&] {
            ua::perspective_transform(ua::PerspectiveOutput::Color, m4, uv, uv, f, ok);
          });
        }
      }
  }
  // Every sampled callback channel, wrong scalar type and a real Float32x4.
  for (int c = 0; c < 4; ++c)
    for (int wide = 0; wide <= 1; ++wide) {
      const Expr bad = wide ? vector4 : cast<double>(Expr(0.f));
      const ua::Sampler sampled = [&](Expr u, Expr v) -> ua::RGBA {
        ua::RGBA s{u, v, 0.f, 0.f};
        s[c] = bad;
        return s;
      };
      reject("Warp sampled channel", [&] { ua::warp_texcoord(uv, sampled); });
      reject("WarpAffine sampled channel", [&] {
        ua::warp_affine(ua::AffineFrame::Direct, m3, uv, uv, uv, uv, zero, sampled);
      });
      reject("WarpAffineIncremental sampled channel", [&] {
        ua::warp_affine_incremental(zero, m3, uv, zero, sampled);
      });
      reject("PerspectiveTransform sampled channel", [&] {
        ua::perspective_transform(ua::PerspectiveOutput::Color, m4, uv, uv, zero, sampled);
      });
    }
}

int main(int argc, char **argv) {
  std::vector<std::string> failures;
  std::string backend;
  try {
    if (argc != 3 || std::string(argv[1]) != "--backend")
      throw std::invalid_argument("usage: uv_affine_contract --backend cpu|cuda|opencl");
    backend = argv[2];
    if (backend != "cpu" && backend != "cuda" && backend != "opencl")
      throw std::invalid_argument("unknown backend");
    if (std::fesetround(FE_TONEAREST) != 0) throw std::runtime_error("cannot select RNE");
    Halide::Target target = Halide::get_host_target();
    target.set_feature(Halide::Target::StrictFloat);
    if (backend == "cuda") target.set_feature(Halide::Target::CUDA);
    if (backend == "opencl") {
      target.set_feature(Halide::Target::OpenCL);
      target.set_feature(Halide::Target::CLDoubles);
    }
    // eye_whiten::detail::f32 picks its narrowing barrier from the current target.
    if (setenv("HL_TARGET", target.to_string().c_str(), 1) != 0)
      throw std::runtime_error("cannot set HL_TARGET");
    try {
      type_contract();
    } catch (const std::exception &e) {
      failures.push_back(std::string("TypeContract: ") + e.what());
    }
    std::vector<Fixture> cases = fixtures();
    Harness h(cases, target, backend == "cpu");
    for (size_t i = 0; i < cases.size(); ++i) {
      const Fixture &f = cases[i];
      const int xx = int(i) % W, yy = int(i) / W;
      for (int k = 0; k < 2; ++k) {
        h.data(kUV + k, xx, yy) = f.uv[k];
        h.data(kROI + k, xx, yy) = f.roi[k];
        h.data(kImage + k, xx, yy) = f.image[k];
        h.data(kTL + k, xx, yy) = f.tl[k];
      }
      for (int k = 0; k < 4; ++k) {
        h.data(kDefault + k, xx, yy) = f.def[k];
        h.data(kClear + k, xx, yy) = f.clear[k];
        h.data(kSource + k, xx, yy) = f.src[k];
        h.data(kSample + k, xx, yy) = f.sample[k];
      }
      for (int k = 0; k < 9; ++k) h.data(kMat3 + k, xx, yy) = f.m3[k];
      for (int k = 0; k < 16; ++k) h.data(kMat4 + k, xx, yy) = f.m4[k];
    }
    h.data.set_host_dirty();
    std::vector<std::pair<std::string, std::function<void()>>> groups = {
        {"Warp", [&] { run_warp(h); }},
        {"WarpAffineDirect", [&] { run_affine(h, ua::AffineFrame::Direct); }},
        {"WarpAffineRoiImage", [&] { run_affine(h, ua::AffineFrame::RoiImage); }},
        {"WarpAffineIncremental", [&] { run_incremental(h); }},
        {"PerspectiveColor", [&] { run_perspective(h, ua::PerspectiveOutput::Color); }},
        {"PerspectiveUVMap", [&] { run_perspective(h, ua::PerspectiveOutput::UVMap); }},
    };
    for (auto &group : groups) {
      try {
        group.second();
      } catch (const std::exception &e) {
        failures.push_back(group.first + ": " + e.what());
      }
    }
    if (!failures.empty()) {
      for (const std::string &failure : failures) std::cerr << "FAIL " << failure << "\n";
      std::cerr << "FAILED groups=" << failures.size() << "\n";
      return 1;
    }
    std::cout << "PASS backend=" << backend << " source_mains=4 variants=6 fixtures="
              << cases.size() << " fields=" << kFields << " checks=" << h.checks
              << " validity_checks=" << h.validity_checks
              << " coordinate_checks=" << h.coordinate_checks
              << " copy_bit_checks=" << h.copy_checks
              << " host_rejections=" << h.host_rejections
              << " unused_field_checks=" << h.unused_field_checks
              << " excluded_pixels=" << h.excluded << " tolerance=" << Tolerance
              << " tail_probe=13x5 gpu_tile=" << (backend != "cpu") << "\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "ERROR " << e.what() << "\n";
    return 1;
  }
}
