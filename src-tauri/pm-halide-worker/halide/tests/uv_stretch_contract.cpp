// Independent F32 oracle and compile-only contract for uv_stretch.h.
// Runtime numeric/GPU QA is deliberately left to the parent's whole-batch gate.
#include "../generator/graph/uv_stretch.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace us = pixelmaster::graph::uv_stretch;
using namespace Halide;
using F2 = std::array<float, 2>;
using F4 = std::array<float, 4>;

constexpr int fields = 20;
constexpr float tolerance = 5e-5f;

// Shared field layout.  GlobalStretch uses 0..19; AIBody uses 0..14.
constexpr int G_SRC = 12, G_MASK = 16;
constexpr int A_LUT = 7, A_SRC = 11;

enum {
  G_PLAIN = 0,
  G_CATMULL = 1,
  G_UVMAP = 2,
  G_UVMAP_BA = 3,
  G_CATMULL_UVMAP = 4,
  G_CATMULL_UVMAP_BA = 5,
  A_PLAIN_U8 = 6,
  A_CATMULL_U8 = 7,
  A_UVMAP_U8 = 8,
  A_PLAIN_F = 9,
  A_CATMULL_F = 10,
  A_UVMAP_F = 11,
  A_CATMULL_UVMAP_U8 = 12,
  A_CATMULL_UVMAP_F = 13
};

static bool is_global(int p) { return p <= 5; }
static bool is_uvmap(int p) {
  return p == G_UVMAP || p == G_UVMAP_BA || p == G_CATMULL_UVMAP ||
         p == G_CATMULL_UVMAP_BA || p == A_UVMAP_U8 || p == A_UVMAP_F ||
         p == A_CATMULL_UVMAP_U8 || p == A_CATMULL_UVMAP_F;
}
static bool is_ba(int p) { return p == G_UVMAP_BA || p == G_CATMULL_UVMAP_BA; }
static bool is_catmull(int p) {
  return p == G_CATMULL || p == G_CATMULL_UVMAP || p == G_CATMULL_UVMAP_BA ||
         p == A_CATMULL_U8 || p == A_CATMULL_F || p == A_CATMULL_UVMAP_U8 ||
         p == A_CATMULL_UVMAP_F;
}
static bool is_float_lut(int p) {
  return p == A_PLAIN_F || p == A_CATMULL_F || p == A_UVMAP_F ||
         p == A_CATMULL_UVMAP_F;
}

// Same independently rounded F32 operations as the header, with no header math.
static float addf(float a, float b) { volatile float r = a + b; return r; }
static float subf(float a, float b) { volatile float r = a - b; return r; }
static float mulf(float a, float b) { volatile float r = a * b; return r; }
static float divf(float a, float b) { volatile float r = a / b; return r; }
static uint32_t bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

struct Call {
  F2 uv;
  F4 color;
  int role;
};
struct ExportCall {
  us::UV uv;
  us::RGBA color;
  int role;
};

static int base_for_role(int role) {
  switch (role) {
  case 0: return G_SRC;
  case 1: return G_MASK;
  case 2: return A_LUT;
  default: return A_SRC;
  }
}

static F4 sample_cpu(F2 p, int role, const std::array<float, fields> &v,
                     std::vector<Call> &calls) {
  F4 a;
  int base = base_for_role(role);
  for (int c = 0; c < 4; ++c) {
    float x = mulf(p[0], 0.03125f * float(c + 1));
    float y = mulf(p[1], -0.015625f * float(c + 2));
    float nonlinear = mulf(mulf(p[0], p[1]), 0.0078125f * float(c + 1));
    a[c] = addf(addf(v[base + c], float(role) * 0.0625f),
                addf(addf(x, y), nonlinear));
  }
  calls.push_back({p, a, role});
  return a;
}

static float get_factor_cpu(float x) {
  return mulf(subf(mulf(x, x), 1.f), x);
}

static float get_offset_cpu(float input_val, const std::array<float, fields> &v) {
  float res_min = v[2], res_max = v[3], org_min = v[4], org_max = v[5];
  float factor = v[6], org_scale = v[7], more_ref = v[8], org_ratio = v[9];
  float len_inv = divf(subf(res_max, res_min), subf(org_max, org_min));
  float start_inv = divf(res_min, org_min);
  float end_inv = divf(subf(1.f, res_max), subf(1.f, org_max));
  float more = subf(subf(end_inv, len_inv),
                    mulf(org_scale, subf(len_inv, start_inv)));
  float less = subf(subf(len_inv, start_inv), mulf(org_ratio, more));
  float ref_more = divf(more, more_ref);
  float ref_less = divf(mulf(mulf(factor, 0.5f), less), org_max);
  float res_val;
  if (input_val < org_min) {
    float ratio = divf(input_val, org_min);
    float f = get_factor_cpu(ratio);
    res_val = addf(mulf(ratio, res_min),
                   mulf(divf(mulf(org_min, org_min), factor),
                        mulf(f, ref_less)));
  } else if (input_val > org_max) {
    float pad = subf(1.f, org_max);
    float ratio = divf(subf(input_val, org_max), pad);
    float inv = subf(1.f, ratio);
    float inv_factor = get_factor_cpu(inv);
    res_val = addf(addf(mulf(inv, res_max), ratio),
                   mulf(divf(mulf(pad, pad), factor),
                        mulf(inv_factor, ref_more)));
  } else {
    float length = subf(org_max, org_min);
    float ratio = divf(subf(input_val, org_min), length);
    float inv = subf(1.f, ratio);
    float f = get_factor_cpu(ratio);
    float inv_factor = get_factor_cpu(inv);
    res_val = addf(addf(mulf(inv, res_min), mulf(ratio, res_max)),
                   mulf(divf(mulf(length, length), factor),
                        addf(mulf(inv_factor, ref_less),
                             mulf(f, ref_more))));
  }
  res_val = std::min(std::max(res_val, 0.f), 1.f);
  return subf(res_val, input_val);
}

static F4 catmull_global_cpu(F2 p, const std::array<float, fields> &v,
                             std::vector<Call> &calls) {
  std::array<F2, 3> pos, weight;
  for (int a = 0; a < 2; ++a) {
    float size = v[10 + a];
    float sample_pos = mulf(p[a], size);
    float pos1 = addf(std::floor(subf(sample_pos, 0.5f)), 0.5f);
    float f = subf(sample_pos, pos1);
    float w0 = mulf(f, addf(-0.5f, mulf(f, subf(1.f, mulf(0.5f, f)))));
    float w1 = addf(1.f, mulf(mulf(f, f), addf(-2.5f, mulf(1.5f, f))));
    float w2 = mulf(f, addf(0.5f, mulf(f, subf(2.f, mulf(1.5f, f)))));
    float w3 = mulf(mulf(f, f), addf(-0.5f, mulf(0.5f, f)));
    float w12 = addf(w1, w2);
    float offset = divf(w2, w12);
    pos[0][a] = divf(subf(pos1, 1.f), size);
    pos[1][a] = divf(addf(pos1, offset), size);
    pos[2][a] = divf(addf(pos1, 2.f), size);
    weight[0][a] = w0;
    weight[1][a] = w12;
    weight[2][a] = w3;
  }
  F4 out = {0.f, 0.f, 0.f, 0.f};
  for (int y = 0; y < 3; ++y)
    for (int x = 0; x < 3; ++x) {
      F4 c = sample_cpu({pos[x][0], pos[y][1]}, 0, v, calls);
      for (int k = 0; k < 4; ++k)
        out[k] = addf(out[k], mulf(mulf(c[k], weight[x][0]), weight[y][1]));
    }
  return out;
}

static F4 oracle_global(int profile, const std::array<float, fields> &v,
                        std::vector<Call> &calls) {
  F2 uv = {v[0], v[1]};
  F4 mask = sample_cpu(uv, 1, v, calls);
  float mask_weight = mask[0];
  float rx = uv[0];
  if (mask_weight != 0.f)
    rx = addf(uv[0], mulf(get_offset_cpu(uv[0], v), mask_weight));
  F2 rc = {rx, uv[1]};
  if (is_uvmap(profile)) {
    F4 warped = sample_cpu(rc, 0, v, calls);
    F4 cur = sample_cpu(uv, 0, v, calls);
    if (is_ba(profile)) {
      warped[2] = addf(warped[2], subf(rc[0], uv[0]));
      warped[3] = addf(warped[3], subf(rc[1], uv[1]));
      warped[0] = cur[0];
      warped[1] = cur[1];
    } else {
      warped[0] = addf(warped[0], subf(rc[0], uv[0]));
      warped[1] = addf(warped[1], subf(rc[1], uv[1]));
      warped[2] = cur[2];
      warped[3] = cur[3];
    }
    return warped;
  }
  if (is_catmull(profile)) return catmull_global_cpu(rc, v, calls);
  return sample_cpu(rc, 0, v, calls);
}

static F4 oracle_body(int profile, const std::array<float, fields> &v,
                      std::vector<Call> &calls) {
  F2 uv = {v[0], v[1]};
  F4 lut = sample_cpu(uv, 2, v, calls);
  float x, y;
  if (is_float_lut(profile)) {
    x = divf(lut[0], v[3]);
    y = divf(lut[1], v[4]);
  } else {
    float r = mulf(lut[0], 255.f);
    float g = mulf(lut[1], 255.f);
    float b = mulf(lut[2], 255.f);
    float a = mulf(lut[3], 255.f);
    x = divf(divf(subf(addf(mulf(r, 256.f), g), 32768.f), v[2]), v[3]);
    y = divf(divf(subf(addf(mulf(b, 256.f), a), 32768.f), v[2]), v[4]);
  }
  F2 sp = {addf(uv[0], x), addf(uv[1], y)};
  if (is_uvmap(profile)) {
    F4 out = sample_cpu(sp, 3, v, calls);
    out[0] = addf(out[0], x);
    out[1] = addf(out[1], y);
    // Test-only unwarped probe, exported from the same backend.
    sample_cpu(uv, 3, v, calls);
    return out;
  }
  if (is_catmull(profile)) {
    // AIBody Catmull uses the AIBody source role and AIBody texture fields.
    std::array<F2, 3> pos, weight;
    for (int a = 0; a < 2; ++a) {
      float size = v[5 + a];
      float sample_pos = mulf(sp[a], size);
      float pos1 = addf(std::floor(subf(sample_pos, 0.5f)), 0.5f);
      float f = subf(sample_pos, pos1);
      float w0 = mulf(f, addf(-0.5f, mulf(f, subf(1.f, mulf(0.5f, f)))));
      float w1 = addf(1.f, mulf(mulf(f, f), addf(-2.5f, mulf(1.5f, f))));
      float w2 = mulf(f, addf(0.5f, mulf(f, subf(2.f, mulf(1.5f, f)))));
      float w3 = mulf(mulf(f, f), addf(-0.5f, mulf(0.5f, f)));
      float w12 = addf(w1, w2);
      float offset = divf(w2, w12);
      pos[0][a] = divf(subf(pos1, 1.f), size);
      pos[1][a] = divf(addf(pos1, offset), size);
      pos[2][a] = divf(addf(pos1, 2.f), size);
      weight[0][a] = w0;
      weight[1][a] = w12;
      weight[2][a] = w3;
    }
    F4 out = {0.f, 0.f, 0.f, 0.f};
    for (int yy = 0; yy < 3; ++yy)
      for (int xx = 0; xx < 3; ++xx) {
        F4 c = sample_cpu({pos[xx][0], pos[yy][1]}, 3, v, calls);
        for (int k = 0; k < 4; ++k)
          out[k] =
              addf(out[k], mulf(mulf(c[k], weight[xx][0]), weight[yy][1]));
      }
    return out;
  }
  return sample_cpu(sp, 3, v, calls);
}

static F4 oracle(int profile, const std::array<float, fields> &v,
                 std::vector<Call> &calls) {
  return is_global(profile) ? oracle_global(profile, v, calls)
                            : oracle_body(profile, v, calls);
}

static std::array<float, fields> row(const Buffer<float> &b, int i) {
  std::array<float, fields> v;
  for (int k = 0; k < fields; ++k) v[k] = b(i, k);
  return v;
}

static Expr f32(Expr x) {
  return pixelmaster::graph::uv_rounding::f32(x);
}
static Expr wide(Expr x) { return cast<double>(x); }

static int check_profile(int profile, int n, const Target &target) {
  Buffer<float> input(n, fields);
  std::mt19937 rng(1090u + profile);
  std::uniform_real_distribution<float> unit(-1.f, 1.f);
  const float edges[] = {
      -0.25f,
      std::nextafter(-0.25f, -2.f),
      std::nextafter(-0.25f, 0.f),
      0.75f,
      std::nextafter(0.75f, -1.f),
      std::nextafter(0.75f, 1.f),
      -1.f,
      0.f,
      1.f,
      2.f,
      -0.f,
  };
  for (int i = 0; i < n; ++i) {
    for (int k = 0; k < fields; ++k) input(i, k) = unit(rng);
    if (is_global(profile)) {
      float a = std::abs(input(i, 0));
      float b = std::abs(input(i, 1));
      input(i, 2) = addf(0.1f, mulf(b, 0.1f));
      input(i, 3) = addf(0.7f, mulf(a, 0.2f));
      input(i, 4) = subf(-0.1f, mulf(b, 0.2f));
      input(i, 5) = addf(0.3f, mulf(a, 0.4f));
      input(i, 6) = addf(0.2f, mulf(a, 0.5f));
      input(i, 7) = input(i, 0);
      input(i, 8) = addf(0.3f, mulf(b, 0.5f));
      input(i, 9) = input(i, 1);
      input(i, 10) = 17.f + float(i % 7);
      input(i, 11) = 29.f + float(i % 11);
      if (i < 33) {
        input(i, 4) = -0.25f;
        input(i, 5) = 0.75f;
        input(i, 2) = 0.2f;
        input(i, 3) = 0.8f;
        input(i, 6) = 0.5f;
        input(i, 8) = 0.5f;
        input(i, 9) = 0.3f;
        input(i, 7) = 0.4f;
        input(i, 0) = edges[i % 11];
        input(i, 1) = edges[(i + 3) % 11];
      }
      if (i == 0) {
        for (int k = 0; k < fields; ++k) input(i, k) = -0.f;
        input(i, 2) = 0.2f;
        input(i, 3) = 0.8f;
        input(i, 4) = -0.25f;
        input(i, 5) = 0.75f;
        input(i, 6) = 0.5f;
        input(i, 7) = 0.4f;
        input(i, 8) = 0.5f;
        input(i, 9) = 0.3f;
        input(i, 10) = 17.f;
        input(i, 11) = 29.f;
      }
      if (i == 1) {
        // At uv=(0,0), mask role base + 0.0625 cancels exactly to zero.
        input(i, 0) = 0.f;
        input(i, 1) = 0.f;
        input(i, 16) = -0.0625f;
      }
      if (i == 2) {
        // Asymmetric parameters and UV excursion outside [0,1].
        input(i, 0) = -1.5f;
        input(i, 1) = 2.f;
        input(i, 2) = 0.1f;
        input(i, 3) = 0.9f;
        input(i, 4) = -0.3f;
        input(i, 5) = 0.6f;
        input(i, 6) = 0.25f;
        input(i, 7) = 0.8f;
        input(i, 8) = 0.7f;
        input(i, 9) = -0.4f;
      }
    } else {
      input(i, 2) = addf(0.5f, std::abs(input(i, 2)));
      input(i, 3) = 257.f + float(i % 7);
      input(i, 4) = 389.f + float(i % 11);
      input(i, 5) = 17.f + float(i % 5);
      input(i, 6) = 29.f + float(i % 9);
      // Byte-LUT offsets are signed around 0.5; keep them near the midpoint so
      // decoded shifts stay moderate while remaining asymmetric.
      for (int c = 0; c < 4; ++c)
        input(i, 7 + c) = addf(0.5f, mulf(0.05f, input(i, 7 + c)));
      if (i < 33) {
        input(i, 2) = 1.5f;
        input(i, 3) = 257.f;
        input(i, 4) = 389.f;
        input(i, 5) = 17.f + float(i % 7);
        input(i, 6) = 29.f + float(i % 11);
        input(i, 0) = edges[i % 11];
        input(i, 1) = edges[(i + 3) % 11];
      }
      if (i == 0) {
        for (int k = 0; k < fields; ++k) input(i, k) = -0.f;
        input(i, 2) = 1.5f;
        input(i, 3) = 257.f;
        input(i, 4) = 389.f;
        input(i, 5) = 17.f;
        input(i, 6) = 29.f;
        for (int c = 0; c < 4; ++c) input(i, 7 + c) = 0.5f;
      }
      if (i == 3) {
        // Force nonzero warped UV so warped alpha differs from unwarped alpha.
        input(i, 0) = 0.f;
        input(i, 1) = 0.f;
        input(i, 2) = 1.5f;
        input(i, 3) = 257.f;
        input(i, 4) = 389.f;
        input(i, 5) = 17.f;
        input(i, 6) = 29.f;
        input(i, 7) = 0.375f;
        input(i, 8) = 0.475f;
        input(i, 9) = 0.375f;
        input(i, 10) = 0.475f;
        input(i, 11) = 0.3f;
        input(i, 12) = -0.2f;
        input(i, 13) = 0.7f;
        input(i, 14) = -0.4f;
      }
    }
  }

  Var x("x");
  std::array<Expr, fields> v;
  for (int k = 0; k < fields; ++k) v[k] = input(x, k);

  std::vector<ExportCall> export_calls;
  auto make_sampler = [&](int role) -> us::Sampler {
    return [&, role](const us::UV &p) {
      us::RGBA out;
      int base = base_for_role(role);
      for (int c = 0; c < 4; ++c) {
        Expr a = f32(wide(p[0]) * wide(Expr(0.03125f * float(c + 1))));
        Expr b = f32(wide(p[1]) * wide(Expr(-0.015625f * float(c + 2))));
        Expr basev =
            f32(wide(v[base + c]) + wide(Expr(float(role) * 0.0625f)));
        Expr nonlinear =
            f32(wide(f32(wide(p[0]) * wide(p[1]))) *
                wide(Expr(0.0078125f * float(c + 1))));
        Expr xy = f32(wide(a) + wide(b));
        out[c] = f32(wide(basev) + wide(f32(wide(xy) + wide(nonlinear))));
      }
      export_calls.push_back({p, out, role});
      return out;
    };
  };

  us::Sampler src = make_sampler(is_global(profile) ? 0 : 3);
  us::Sampler mask = make_sampler(1);
  us::Sampler lut = make_sampler(2);
  us::UV uv = {v[0], v[1]};
  us::Result result;
  if (is_global(profile)) {
    result = us::global_stretch(uv, src, mask, v[2], v[3], v[4], v[5], v[6],
                                v[7], v[8], v[9], is_uvmap(profile),
                                is_ba(profile), is_catmull(profile),
                                {v[10], v[11]});
  } else {
    result = us::aibody_reshape(
        uv, src, lut, v[2], v[3], v[4], is_uvmap(profile),
        is_catmull(profile), is_float_lut(profile), {v[5], v[6]});
    if (is_uvmap(profile)) {
      // Same-backend unwarped probe; not part of the output arithmetic.
      src(uv);
    }
  }

  // Reuse the result's lexical Let environment for independently exported
  // callback inputs.  Never substitute CPU-computed callback values.
  auto close = [&](Expr e) {
    std::vector<std::pair<std::string, Expr>> lets;
    Expr body = result.rgba[0];
    while (auto l = body.as<Internal::Let>()) {
      lets.emplace_back(l->name, l->value);
      body = l->body;
    }
    for (auto i = lets.rbegin(); i != lets.rend(); ++i)
      e = Internal::Let::make(i->first, i->second, e);
    return e;
  };

  std::vector<Expr> outputs(result.rgba.begin(), result.rgba.end());
  outputs.push_back(cast<float>(result.valid));
  for (auto e : v) outputs.push_back(e);
  for (const auto &c : export_calls) {
    for (auto e : c.uv) outputs.push_back(close(e));
    for (auto e : c.color) outputs.push_back(close(e));
  }

  Func out;
  out(x) = Tuple(outputs);
  if (target.has_gpu_feature()) {
    Var block, thread;
    out.gpu_tile(x, block, thread, 32, TailStrategy::GuardWithIf);
  } else {
    out.vectorize(x, 8, TailStrategy::GuardWithIf);
  }
  Realization got = out.realize({n}, target);
  for (size_t k = 0; k < outputs.size(); ++k) got[k].copy_to_host();

  int errors = 0;
  auto near = [&](float actual, float expected, int i, int c) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual - expected) > tolerance) {
      if (errors < 8)
        std::cerr << "profile=" << profile << " n=" << n << " row=" << i
                  << " channel=" << c << " actual=" << actual
                  << " expected=" << expected << "\n";
      ++errors;
    }
  };
  const int start = 5 + fields;
  for (int i = 0; i < n; ++i) {
    std::vector<Call> expected_calls;
    auto values = row(input, i);
    auto expected = oracle(profile, values, expected_calls);
    us::check_valid(Buffer<float>(got[4])(i) == 1.f);
    for (int c = 0; c < 4; ++c)
      near(Buffer<float>(got[c])(i), expected[c], i, c);
    for (int k = 0; k < fields; ++k) {
      float a = Buffer<float>(got[5 + k])(i);
      near(a, values[k], i, 5 + k);
      if (bits(a) != bits(values[k])) ++errors;
    }
    if (export_calls.size() != expected_calls.size())
      throw std::runtime_error("oracle callback count");
    for (size_t k = 0; k < export_calls.size(); ++k) {
      for (int a = 0; a < 2; ++a)
        near(Buffer<float>(got[start + int(k) * 6 + a])(i),
             expected_calls[k].uv[a], i, start + int(k) * 6 + a);
      for (int c = 0; c < 4; ++c)
        near(Buffer<float>(got[start + int(k) * 6 + 2 + c])(i),
             expected_calls[k].color[c], i, start + int(k) * 6 + 2 + c);
    }
    if (is_global(profile) && is_uvmap(profile)) {
      // calls: 0 mask, 1 warped source, 2 current source.
      const int cur = 2;
      if (is_ba(profile)) {
        for (int c = 0; c < 2; ++c)
          if (bits(Buffer<float>(got[c])(i)) !=
              bits(Buffer<float>(got[start + cur * 6 + 2 + c])(i)))
            ++errors;
      } else {
        for (int c = 2; c < 4; ++c)
          if (bits(Buffer<float>(got[c])(i)) !=
              bits(Buffer<float>(got[start + cur * 6 + 2 + c])(i)))
            ++errors;
      }
    }
    if (!is_global(profile) && is_uvmap(profile)) {
      // calls: 0 lut, 1 warped source, 2 unwarped probe.
      const int warped = 1, current = 2;
      for (int c = 2; c < 4; ++c)
        if (bits(Buffer<float>(got[c])(i)) !=
            bits(Buffer<float>(got[start + warped * 6 + 2 + c])(i)))
          ++errors;
      if (i == 3) {
        // Warped alpha must not be restored from the unwarped probe.
        if (bits(Buffer<float>(got[start + warped * 6 + 2 + 2])(i)) ==
                bits(Buffer<float>(got[start + current * 6 + 2 + 2])(i)) ||
            bits(Buffer<float>(got[start + warped * 6 + 2 + 3])(i)) ==
                bits(Buffer<float>(got[start + current * 6 + 2 + 3])(i)))
          ++errors;
      }
    }
  }
  return errors;
}

static int negative_checks() {
  int errors = 0;
  us::UV uv = {0.f, 0.f};
  us::Sampler good = [](const us::UV &) {
    return us::RGBA{0.f, 1.f, 2.f, 3.f};
  };
  Expr vector = cast(Float(32, 4), Internal::Ramp::make(0, 1, 4));
  std::vector<Expr> bad = {Expr(), Expr(1), cast<double>(1.f),
                           cast<bool>(true), vector};
  auto rejects = [&](auto f) {
    try {
      f();
      ++errors;
    } catch (const std::invalid_argument &) {
    }
  };
  for (auto b : bad) {
    rejects([&] {
      us::global_stretch(uv, good, good, b, 0.8f, -0.25f, 0.75f, 0.5f, 0.4f,
                         0.5f, 0.3f);
    });
    rejects([&] {
      us::global_stretch(uv, good, good, 0.2f, b, -0.25f, 0.75f, 0.5f, 0.4f,
                         0.5f, 0.3f);
    });
    rejects([&] {
      us::global_stretch(uv, good, good, 0.2f, 0.8f, b, 0.75f, 0.5f, 0.4f,
                         0.5f, 0.3f);
    });
    rejects([&] {
      us::global_stretch(uv, good, good, 0.2f, 0.8f, -0.25f, b, 0.5f, 0.4f,
                         0.5f, 0.3f);
    });
    rejects([&] {
      us::global_stretch(uv, good, good, 0.2f, 0.8f, -0.25f, 0.75f, b, 0.4f,
                         0.5f, 0.3f);
    });
    rejects([&] {
      us::global_stretch(uv, good, good, 0.2f, 0.8f, -0.25f, 0.75f, 0.5f, b,
                         0.5f, 0.3f);
    });
    rejects([&] {
      us::global_stretch(uv, good, good, 0.2f, 0.8f, -0.25f, 0.75f, 0.5f, 0.4f,
                         b, 0.3f);
    });
    rejects([&] {
      us::global_stretch(uv, good, good, 0.2f, 0.8f, -0.25f, 0.75f, 0.5f, 0.4f,
                         0.5f, b);
    });
    rejects([&] { us::aibody_reshape(uv, good, good, b, 17.f, 29.f); });
    rejects([&] { us::aibody_reshape(uv, good, good, 1.5f, b, 29.f); });
    rejects([&] { us::aibody_reshape(uv, good, good, 1.5f, 17.f, b); });
    rejects([&] {
      us::global_stretch(uv, good, good, 0.2f, 0.8f, -0.25f, 0.75f, 0.5f, 0.4f,
                         0.5f, 0.3f, false, false, true, {b, 1.f});
    });
    rejects([&] {
      us::global_stretch(uv, good, good, 0.2f, 0.8f, -0.25f, 0.75f, 0.5f, 0.4f,
                         0.5f, 0.3f, false, false, true, {1.f, b});
    });
    rejects([&] {
      us::aibody_reshape(uv, good, good, 1.5f, 17.f, 29.f, false, true, false,
                         {b, 1.f});
    });
    rejects([&] {
      us::aibody_reshape(uv, good, good, 1.5f, 17.f, 29.f, false, true, false,
                         {1.f, b});
    });
    for (int c = 0; c < 4; ++c) {
      us::Sampler wrong = [=](const us::UV &) {
        us::RGBA r = {0.f, 1.f, 2.f, 3.f};
        r[c] = b;
        return r;
      };
      rejects([&] {
        us::global_stretch(uv, wrong, good, 0.2f, 0.8f, -0.25f, 0.75f, 0.5f,
                           0.4f, 0.5f, 0.3f);
      });
      rejects([&] {
        us::global_stretch(uv, good, wrong, 0.2f, 0.8f, -0.25f, 0.75f, 0.5f,
                           0.4f, 0.5f, 0.3f);
      });
      rejects([&] {
        us::aibody_reshape(uv, wrong, good, 1.5f, 17.f, 29.f);
      });
      rejects([&] {
        us::aibody_reshape(uv, good, wrong, 1.5f, 17.f, 29.f);
      });
    }
  }
  rejects([&] {
    us::global_stretch(uv, us::Sampler{}, good, 0.2f, 0.8f, -0.25f, 0.75f,
                       0.5f, 0.4f, 0.5f, 0.3f);
  });
  rejects([&] {
    us::global_stretch(uv, good, us::Sampler{}, 0.2f, 0.8f, -0.25f, 0.75f,
                       0.5f, 0.4f, 0.5f, 0.3f);
  });
  rejects([&] { us::aibody_reshape(uv, us::Sampler{}, good, 1.5f, 17.f, 29.f); });
  rejects([&] { us::aibody_reshape(uv, good, us::Sampler{}, 1.5f, 17.f, 29.f); });
  return errors;
}

static int validity_checks(const Target &target) {
  int errors = 0;
  Buffer<float> data(8);
  data(0) = std::numeric_limits<float>::quiet_NaN();
  data(1) = std::numeric_limits<float>::infinity();
  data(2) = -std::numeric_limits<float>::infinity();
  data(3) = 0.f;
  data(4) = -1.f;
  data(5) = 1.f;
  data(6) = std::numeric_limits<float>::max();
  data(7) = -0.f;
  Var x;
  Expr a = data(x);
  us::Sampler good = [](const us::UV &) {
    return us::RGBA{0.25f, 0.5f, 0.75f, 1.f};
  };
  us::Sampler varying = [&](const us::UV &) {
    return us::RGBA{a, a, a, a};
  };

  std::vector<us::Result> rs;
  std::vector<std::array<int, 8>> ex;
  auto push = [&](us::Result r, std::array<int, 8> e) {
    rs.push_back(r);
    ex.push_back(e);
  };
  const std::array<int, 8> prefix = {0, 0, 0, -1, -1, -1, -1, -1};
  const std::array<int, 8> all0 = {0, 0, 0, 0, 0, 0, 0, 0};
  const std::array<int, 8> all1 = {1, 1, 1, 1, 1, 1, 1, 1};
  const std::array<int, 8> tex = {0, 0, 0, 0, 0, 1, 1, 0};

  // GlobalStretch: every supplied scalar and both callback return values.
  push(us::global_stretch({0.f, 0.f}, good, good, a, 0.8f, -0.25f, 0.75f,
                          0.5f, 0.4f, 0.5f, 0.3f),
       prefix);
  push(us::global_stretch({0.f, 0.f}, good, good, 0.2f, a, -0.25f, 0.75f, 0.5f,
                          0.4f, 0.5f, 0.3f),
       prefix);
  push(us::global_stretch({0.f, 0.f}, good, good, 0.2f, 0.8f, a, 0.75f, 0.5f,
                          0.4f, 0.5f, 0.3f),
       prefix);
  push(us::global_stretch({0.f, 0.f}, good, good, 0.2f, 0.8f, -0.25f, a, 0.5f,
                          0.4f, 0.5f, 0.3f),
       prefix);
  push(us::global_stretch({0.f, 0.f}, good, good, 0.2f, 0.8f, -0.25f, 0.75f, a,
                          0.4f, 0.5f, 0.3f),
       prefix);
  push(us::global_stretch({0.f, 0.f}, good, good, 0.2f, 0.8f, -0.25f, 0.75f,
                          0.5f, a, 0.5f, 0.3f),
       prefix);
  push(us::global_stretch({0.f, 0.f}, good, good, 0.2f, 0.8f, -0.25f, 0.75f,
                          0.5f, 0.4f, a, 0.3f),
       prefix);
  push(us::global_stretch({0.f, 0.f}, good, good, 0.2f, 0.8f, -0.25f, 0.75f,
                          0.5f, 0.4f, 0.5f, a),
       prefix);
  push(us::global_stretch({0.f, 0.f}, varying, good, 0.2f, 0.8f, -0.25f, 0.75f,
                          0.5f, 0.4f, 0.5f, 0.3f),
       prefix);
  push(us::global_stretch({0.f, 0.f}, good, varying, 0.2f, 0.8f, -0.25f, 0.75f,
                          0.5f, 0.4f, 0.5f, 0.3f),
       prefix);
  push(us::global_stretch({0.f, 0.f}, good, good, 0.2f, 0.8f, -0.25f, 0.75f,
                          0.5f, 0.4f, 0.5f, 0.3f, false, false, true, {a, 1.f}),
       tex);
  push(us::global_stretch({0.f, 0.f}, good, good, 0.2f, 0.8f, -0.25f, 0.75f,
                          0.5f, 0.4f, 0.5f, 0.3f, false, false, true, {1.f, a}),
       tex);
  for (int c = 0; c < 4; ++c) {
    us::Sampler one_bad = [&, c](const us::UV &) {
      us::RGBA r = {0.25f, 0.5f, 0.75f, 1.f};
      r[c] = a;
      return r;
    };
    push(us::global_stretch({0.f, 0.f}, one_bad, good, 0.2f, 0.8f, -0.25f,
                            0.75f, 0.5f, 0.4f, 0.5f, 0.3f),
         prefix);
    push(us::global_stretch({0.f, 0.f}, good, one_bad, 0.2f, 0.8f, -0.25f,
                            0.75f, 0.5f, 0.4f, 0.5f, 0.3f),
         prefix);
  }
  // Nonzero denominator requirements.
  push(us::global_stretch({0.f, 0.f}, good, good, 0.2f, 0.8f, 0.f, 0.75f, 0.5f,
                          0.4f, 0.5f, 0.3f),
       all0);
  push(us::global_stretch({0.f, 0.f}, good, good, 0.2f, 0.8f, -0.25f, 1.f, 0.5f,
                          0.4f, 0.5f, 0.3f),
       all0);
  push(us::global_stretch({0.f, 0.f}, good, good, 0.2f, 0.8f, -0.25f, 0.75f, 0.f,
                          0.4f, 0.5f, 0.3f),
       all0);
  push(us::global_stretch({0.f, 0.f}, good, good, 0.2f, 0.8f, -0.25f, 0.75f,
                          0.5f, 0.4f, 0.f, 0.3f),
       all0);
  push(us::global_stretch({0.f, 0.f}, good, good, 0.2f, 0.8f, 0.5f, 0.5f, 0.5f,
                          0.4f, 0.5f, 0.3f),
       all0);
  push(us::global_stretch({0.f, 0.f}, good, good, 0.2f, 0.8f, -0.25f, 0.75f,
                          0.5f, 0.4f, 0.5f, 0.3f),
       all1);

  // AIBody: every supplied scalar, both callback return values, LUT modes.
  push(us::aibody_reshape({0.f, 0.f}, good, good, a, 17.f, 29.f), prefix);
  push(us::aibody_reshape({0.f, 0.f}, good, good, 1.5f, a, 29.f), prefix);
  push(us::aibody_reshape({0.f, 0.f}, good, good, 1.5f, 17.f, a), prefix);
  push(us::aibody_reshape({0.f, 0.f}, varying, good, 1.5f, 17.f, 29.f),
       prefix);
  push(us::aibody_reshape({0.f, 0.f}, good, varying, 1.5f, 17.f, 29.f),
       prefix);
  // Float-LUT mode keeps the shift small so FLT_MAX texture-size rows remain
  // finite while still exercising the positive-dimension precondition.
  push(us::aibody_reshape({0.f, 0.f}, good, good, 1.5f, 17.f, 29.f, false,
                          true, true, {a, 1.f}),
       tex);
  push(us::aibody_reshape({0.f, 0.f}, good, good, 1.5f, 17.f, 29.f, false,
                          true, true, {1.f, a}),
       tex);
  for (int c = 0; c < 4; ++c) {
    us::Sampler one_bad = [&, c](const us::UV &) {
      us::RGBA r = {0.25f, 0.5f, 0.75f, 1.f};
      r[c] = a;
      return r;
    };
    push(us::aibody_reshape({0.f, 0.f}, one_bad, good, 1.5f, 17.f, 29.f),
         prefix);
    push(us::aibody_reshape({0.f, 0.f}, good, one_bad, 1.5f, 17.f, 29.f),
         prefix);
  }
  // u_ratio is absent under ENABLE_FLOAT_TEXTURE, so it is not evaluated.
  push(us::aibody_reshape({0.f, 0.f}, good, good, a, 17.f, 29.f, false, false,
                          true),
       all1);
  push(us::aibody_reshape({0.f, 0.f}, good, good, Expr(), 17.f, 29.f, false,
                          false, true),
       all1);
  // Nonzero denominator requirements.
  push(us::aibody_reshape({0.f, 0.f}, good, good, 0.f, 17.f, 29.f), all0);
  push(us::aibody_reshape({0.f, 0.f}, good, good, 1.5f, 0.f, 29.f), all0);
  push(us::aibody_reshape({0.f, 0.f}, good, good, 1.5f, 17.f, 0.f), all0);
  push(us::aibody_reshape({0.f, 0.f}, good, good, 1.5f, 17.f, 29.f, false,
                          true, false, {0.f, 17.f}),
       all0);
  push(us::aibody_reshape({0.f, 0.f}, good, good, 1.5f, 17.f, 29.f), all1);
  push(us::aibody_reshape({0.f, 0.f}, good, good, 1.5f, 17.f, 29.f, false,
                          false, true),
       all1);

  // Source-selected paths: the unused lower branch may overflow; mask zero skips all offsets.
  push(us::global_stretch({.5f, .5f}, good, good, 0.f, .75f,
                          std::ldexp(1.f, -100), .75f, 1.f, 0.f, 1.f, 0.f), all1);
  us::Sampler zero_mask = [](const us::UV &) { return us::RGBA{0.f, 0.f, 0.f, 0.f}; };
  push(us::global_stretch({.5f, .5f}, good, zero_mask, 0.f, .75f,
                          0.f, 1.f, 0.f, 0.f, 0.f, 0.f), all1);

  std::vector<Expr> outs;
  for (auto &r : rs) outs.push_back(cast<int32_t>(r.valid));
  Func f;
  f(x) = Tuple(outs);
  if (target.has_gpu_feature()) {
    Var block, thread;
    f.gpu_tile(x, block, thread, 32, TailStrategy::GuardWithIf);
  } else {
    f.vectorize(x, 8, TailStrategy::GuardWithIf);
  }
  Realization got = f.realize({8}, target);
  for (size_t k = 0; k < rs.size(); ++k) {
    got[k].copy_to_host();
    for (int i = 0; i < 8; ++i) {
      int e = ex[k][i];
      if (e >= 0) {
        int actual = Buffer<int32_t>(got[k])(i) != 0;
        if (actual != e) ++errors;
      }
    }
  }
  return errors;
}

int main(int argc, char **argv) {
  if (argc != 3 || std::string(argv[1]) != "--backend" ||
      (std::string(argv[2]) != "cpu" && std::string(argv[2]) != "cuda" &&
       std::string(argv[2]) != "opencl")) {
    std::cerr << "usage: uv_stretch_contract --backend cpu|cuda|opencl\n";
    return 2;
  }
  std::string backend = argv[2];
  Target target = get_host_target();
  target.set_feature(Target::StrictFloat);
  if (backend == "cuda") {
    target.set_feature(Target::CUDA);
    target.set_feature(Target::CUDACapability86);
  }
  if (backend == "opencl") {
    target.set_feature(Target::OpenCL);
    target.set_feature(Target::CLDoubles);
  }
  int errors = 0;
  // Collect every failure from both source groups; never stop at the first.
  const int gs_profiles[] = {G_PLAIN, G_CATMULL, G_UVMAP, G_UVMAP_BA,
                             G_CATMULL_UVMAP, G_CATMULL_UVMAP_BA};
  const int ab_profiles[] = {A_PLAIN_U8, A_CATMULL_U8, A_UVMAP_U8,
                             A_PLAIN_F, A_CATMULL_F, A_UVMAP_F,
                             A_CATMULL_UVMAP_U8, A_CATMULL_UVMAP_F};
  for (int g = 0; g < 2; ++g) {
    const int *list = g == 0 ? gs_profiles : ab_profiles;
    const int count = g == 0 ? 6 : 8;
    for (int j = 0; j < count; ++j)
      for (int n : {8, 4129}) {
        try {
          errors += check_profile(list[j], n, target);
        } catch (const std::exception &e) {
          std::cerr << "group=" << g << " profile=" << list[j] << " n=" << n
                    << " " << e.what() << "\n";
          ++errors;
        }
      }
  }
  try {
    errors += negative_checks();
  } catch (const std::exception &e) {
    std::cerr << "negative checks: " << e.what() << "\n";
    ++errors;
  }
  try {
    errors += validity_checks(target);
  } catch (const std::exception &e) {
    std::cerr << "validity checks: " << e.what() << "\n";
    ++errors;
  }
  std::cout << "uv_stretch backend=" << backend << " errors=" << errors
            << " tolerance=" << tolerance
            << " random_rows_per_profile=4096 boundary_rows=33\n";
  return errors ? 1 : 0;
}
