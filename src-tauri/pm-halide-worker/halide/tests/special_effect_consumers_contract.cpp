#include "../generator/graph/special_effect_consumers.h"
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
namespace se = pixelmaster::graph::special_effect_consumers;
constexpr int N = 4129, B = 33;
constexpr float TOL = 5e-5f;
static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static void need(bool b, const std::string &s) { if (!b) throw std::runtime_error(s); }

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
  float clampf(float x, float lo, float hi) { float ux = use(x); return ux < lo ? lo : (ux > hi ? hi : ux); }
  float floorf_op(float x) { volatile float r = std::floor(use(x)); return use(r); }
  float mix(float a, float b, float t) { return add(mul(a, sub(1.f, t)), mul(b, t)); }
  float mod2(float x) { float hf = floorf_op(mul(x, 0.5f)); return sub(x, mul(2.f, hf)); }
  float fract(float x) { return sub(x, floorf_op(x)); }
};

enum : int { U = 0, V = 1, P0 = 2, P1 = 3, P2 = 4, P3 = 5, W = 6 };
using Row = std::array<float, W>;
struct Out { std::array<float, 4> rgba{}; bool valid = true; std::array<bool, 4> exact{}; };

static std::array<float, 4> sample_tex(F32 &f, float u, float v) {
  float cu = f.clampf(u, -2.f, 2.f), cv = f.clampf(v, -2.f, 2.f);
  return {
    f.add(f.mul(cu, 0.35f), 0.5f),
    f.add(f.mul(cv, 0.4f), 0.45f),
    f.add(f.mul(f.sub(cu, cv), 0.25f), 0.5f),
    f.add(f.mul(f.add(cu, cv), 0.125f), 0.5f)
  };
}

static std::array<float, 4> sample_mask(F32 &f, float u, float v) {
  float cu = f.clampf(u, -2.f, 2.f), cv = f.clampf(v, -2.f, 2.f);
  return {f.mul(cu, 0.3f), f.mul(cv, 0.2f), 0.1f, 0.2f};
}

static Out oracle_row_shift(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float shift = f.use(r[P0]), height = f.use(r[P1]), fade = f.use(r[P2]);
  float row = f.floorf_op(f.mul(v, height));
  float is_odd = f.mod2(row);
  auto mc = sample_mask(f, u, v);
  float mask_sum = f.add(f.add(f.add(mc[0], mc[1]), mc[2]), mc[3]);
  float mask_val = f.clampf(mask_sum, 0.f, 1.f);
  float factor = f.mix(1.f, fade, mask_val);
  float offset = f.mul(f.mix(-shift, shift, is_odd), factor);
  float ux = f.clampf(f.add(u, offset), 0.f, 1.f);
  Out o;
  o.rgba = sample_tex(f, ux, v);
  o.valid = f.valid;
  return o;
}

static Out oracle_glitch_block_displace(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float degree = f.use(r[P0]), strength = f.use(r[P1]);
  auto base = sample_tex(f, u, v);
  float base_alpha = base[3];
  float sm_r = f.mul(f.clampf(u, -2.f, 2.f), 0.3f);
  float mask_alpha = f.mul(sm_r, degree);
  Out o;
  if (f.valid && mask_alpha > 0.001f) {
    float disp = f.mul(mask_alpha, strength);
    float muv[2] = {f.add(u, f.mul(0.5f, disp)), f.add(v, f.mul(-0.4f, disp))};
    float fuv[2]{};
    for (int k = 0; k < 2; ++k) {
      float m = f.mod2(muv[k]);
      float stp = (m < 1.f) ? 0.f : 1.f;
      float mir = f.mix(m, f.sub(2.f, m), stp);
      fuv[k] = f.fract(mir);
    }
    auto src2 = sample_tex(f, fuv[0], fuv[1]);
    float oma = f.sub(1.f, src2[3]);
    for (int k = 0; k < 3; ++k) o.rgba[k] = f.add(src2[k], f.mul(base[k], oma));
    o.rgba[3] = base_alpha;
    o.exact = {false, false, false, true};
  } else {
    o.rgba = base;
    o.rgba[3] = base_alpha;
    o.exact = {true, true, true, true};
  }
  o.valid = f.valid;
  return o;
}

static Out oracle_pixelated(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]), bs = f.use(r[P0]);
  float bu = f.div(f.add(f.floorf_op(f.mul(u, bs)), 0.5f), bs);
  float bv = f.div(f.add(f.floorf_op(f.mul(v, bs)), 0.5f), bs);
  Out o;
  o.rgba = sample_tex(f, bu, bv);
  o.valid = f.valid;
  return o;
}

static Out oracle_move_and_blur(const Row &r, int num_samples) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float ba = f.use(r[P0]), mvx = f.use(r[P1]), mvy = f.use(r[P2]), alpha = f.use(r[P3]);
  float total_w = 0.f;
  std::array<float, 4> acc{0.f, 0.f, 0.f, 0.f};
  float nf = float(num_samples);
  float bx = f.mul(mvx, ba), by = f.mul(mvy, ba);
  for (int i = 0; i < num_samples; ++i) {
    float sw = f.div(1.f, nf);
    float ratio = f.div(float(i), nf);
    float sx = f.mul(f.mul(ratio, mvx), 0.01f);
    float sy = f.mul(f.mul(ratio, mvy), 0.01f);
    auto c1 = sample_tex(f, f.add(u, f.add(bx, sx)), f.add(v, f.add(by, sy)));
    for (int k = 0; k < 4; ++k) acc[k] = f.add(acc[k], f.mul(c1[k], sw));
    auto c2 = sample_tex(f, f.add(u, f.sub(bx, sx)), f.add(v, f.sub(by, sy)));
    for (int k = 0; k < 4; ++k) acc[k] = f.add(acc[k], f.mul(c2[k], sw));
    total_w = f.add(total_w, f.mul(4.f, sw));
  }
  float gray = f.add(f.add(f.mul(acc[0], 0.2989f), f.mul(acc[1], 0.5870f)), f.mul(acc[2], 0.1140f));
  float gnorm = f.div(gray, total_w);
  Out o;
  for (int k = 0; k < 3; ++k) o.rgba[k] = f.mix(acc[k], gnorm, alpha);
  o.rgba[3] = f.mix(acc[3], 1.f, alpha);
  o.valid = f.valid;
  return o;
}

static std::vector<Row> rows() {
  std::mt19937 g(12802);
  std::uniform_real_distribution<float> uv(-0.2f, 1.2f), p01(0.f, 1.f), ps(-0.3f, 0.3f);
  std::vector<Row> a(N);
  for (int n = 0; n < N; ++n) {
    Row &r = a[n];
    r = {0.31f, 0.67f, 0.5f, 16.f, 0.4f, 0.5f};
    if (n >= B) {
      r[U] = uv(g); r[V] = uv(g);
      r[P0] = (n % 7 == 0) ? 0.0f : (0.1f + p01(g) * 10.f);
      r[P1] = (n % 5 == 0) ? 1.5f : (8.f + p01(g) * 16.f);
      r[P2] = ps(g);
      r[P3] = p01(g);
    } else {
      switch (n) {
        case 0: r = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f}; break; // blocksize==0 invalid in Pixelated
        case 1: r = {0.5f, 0.5f, 0.0f, 1.0f, 0.5f, 0.5f}; break;
        case 2: r = {0.5f, 0.5f, 1.0f, 1.5f, -0.2f, 1.0f}; break;
        case 3: r = {std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.5f, 8.f, 0.5f, 0.5f}; break;
        case 4: r = {0.5f, std::numeric_limits<float>::infinity(), 0.5f, 8.f, 0.5f, 0.5f}; break;
        case 5: r = {1e38f, 0.5f, 0.5f, 8.f, 0.5f, 0.5f}; break;
        case 6: r = {0.2f, 0.3f, 1e38f, 1e38f, 0.5f, 0.5f}; break;
        case 7: r = {-0.7f, 1.8f, 1.0f, 2.0f, -0.1f, 0.25f}; break;
        case 8: r = {0.0f, 0.1f, 0.001f, 8.f, 0.0f, 0.0f}; break;
        case 9: r = {0.9f, 0.8f, 0.8f, -1.5f, 0.2f, 0.8f}; break;
        default:
          r[U] = std::nextafter(0.5f, 1.f);
          r[V] = std::nextafter(0.5f, 0.f);
          r[P0] = (n % 2 == 0) ? 0.5f : 5.3f;
          r[P1] = float(8 + (n % 9));
          r[P2] = (n % 3 == 0) ? 0.0f : 0.75f;
          r[P3] = 0.5f;
          break;
      }
    }
  }
  return a;
}

static void check_api_rejections() {
  bool threw = false;
  try { se::check_valid(false); } catch (const std::domain_error &) { threw = true; }
  need(threw, "check_valid(false) must throw");
  se::check_valid(true);
  auto dummy = [](Expr u, Expr v) -> se::RGBA { return {u, v, u, v}; };
  threw = false;
  try { se::row_shift(se::Sampler{}, dummy, {Expr(0.f), Expr(0.f)}, Expr(0.1f), Expr(8.f), Expr(0.5f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing sampler must throw");
  threw = false;
  try { se::glitch_block_displace(dummy, se::Sampler{}, {Expr(0.f), Expr(0.f)}, Expr(0.5f), Expr(0.5f)); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing soft_mask sampler must throw");
  threw = false;
  try { se::move_and_blur(dummy, {Expr(0.f), Expr(0.f)}, Expr(0.5f), {Expr(0.1f), Expr(0.1f)}, Expr(0.5f), 0); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "move_and_blur num_samples=0 must throw");
  threw = false;
  try { se::move_and_blur(dummy, {Expr(0.f), Expr(0.f)}, Expr(0.5f), {Expr(0.1f), Expr(0.1f)}, Expr(0.5f), 17); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "move_and_blur num_samples=17 must throw");
  threw = false;
  try {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    se::pixelated(dummy, {vec, Expr(0.f)}, Expr(8.f));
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
  auto r_add = [](Expr a, Expr b) { return pixelmaster::graph::uv_rounding::f32(pixelmaster::graph::uv_rounding::wide(a) + pixelmaster::graph::uv_rounding::wide(b)); };
  auto r_sub = [](Expr a, Expr b) { return pixelmaster::graph::uv_rounding::f32(pixelmaster::graph::uv_rounding::wide(a) - pixelmaster::graph::uv_rounding::wide(b)); };
  auto r_mul = [](Expr a, Expr b) { return pixelmaster::graph::uv_rounding::f32(pixelmaster::graph::uv_rounding::wide(a) * pixelmaster::graph::uv_rounding::wide(b)); };
  auto tex = [&](Expr u, Expr v) -> se::RGBA {
    Expr cu = clamp(u, -2.f, 2.f), cv = clamp(v, -2.f, 2.f);
    return {r_add(r_mul(cu, 0.35f), 0.5f),
            r_add(r_mul(cv, 0.4f), 0.45f),
            r_add(r_mul(r_sub(cu, cv), 0.25f), 0.5f),
            r_add(r_mul(r_add(cu, cv), 0.125f), 0.5f)};
  };
  auto tex_mask = [&](Expr u, Expr v) -> se::RGBA {
    Expr cu = clamp(u, -2.f, 2.f), cv = clamp(v, -2.f, 2.f);
    return {r_mul(cu, 0.3f), r_mul(cv, 0.2f), Expr(0.1f), Expr(0.2f)};
  };
  auto tex_soft = [&](Expr u, Expr /*v*/) -> se::RGBA {
    Expr cu = clamp(u, -2.f, 2.f);
    return {r_mul(cu, 0.3f), poison_nan, poison_nan, poison_nan};
  };

  se::Result res;
  if (which == 0) res = se::row_shift(tex, tex_mask, {rd(U), rd(V)}, rd(P0), rd(P1), rd(P2));
  else if (which == 1) res = se::glitch_block_displace(tex, tex_soft, {rd(U), rd(V)}, rd(P0), rd(P1));
  else if (which == 2) res = se::pixelated(tex, {rd(U), rd(V)}, rd(P0));
  else if (which == 3) res = se::move_and_blur(tex, {rd(U), rd(V)}, rd(P0), {rd(P1), rd(P2)}, rd(P3), 1);
  else if (which == 4) res = se::move_and_blur(tex, {rd(U), rd(V)}, rd(P0), {rd(P1), rd(P2)}, rd(P3), 4);
  else res = se::move_and_blur(tex, {rd(U), rd(V)}, rd(P0), {rd(P1), rd(P2)}, rd(P3), 16);

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  Func out("special_effect_runtime");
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

  static const char *names[6] = {"row_shift", "glitch_block_displace", "pixelated", "move_and_blur_1", "move_and_blur_4", "move_and_blur_16"};
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = (which == 0) ? oracle_row_shift(input[n])
          : (which == 1) ? oracle_glitch_block_displace(input[n])
          : (which == 2) ? oracle_pixelated(input[n])
          : (which == 3) ? oracle_move_and_blur(input[n], 1)
          : (which == 4) ? oracle_move_and_blur(input[n], 4)
                         : oracle_move_and_blur(input[n], 16);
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
    for (int w = 0; w < 6; ++w) run(w, t, bk, dir);
  } catch (const Halide::Error &e) {
    std::cerr << "Halide " << e.what() << "\n";
    return 1;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  return 0;
}
