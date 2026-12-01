#include "../generator/graph/realgrain_noise_consumers.h"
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
namespace rg = pixelmaster::graph::realgrain_noise_consumers;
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
  float mod1024(float x) { return sub(x, mul(1024.f, floorf_op(div(x, 1024.f)))); }
};

enum : int { U = 0, V = 1, WH0 = 2, WH1 = 3, WH2 = 4, WH3 = 5, S0 = 6, S1 = 7, S2 = 8, T0 = 9, T1 = 10, T2 = 11, W = 12 };
using Row = std::array<float, W>;
struct Out { std::array<float, 4> rgba{}; bool valid = true; std::array<bool, 4> exact{}; };

static std::array<float, 4> sample_src(F32 &f, float u, float v) {
  float cu = f.clampf(u, -2.f, 2.f), cv = f.clampf(v, -2.f, 2.f);
  return {
    f.add(f.mul(cu, 0.3f), 0.4f),
    f.add(f.mul(cv, 0.35f), 0.35f),
    f.add(f.mul(f.add(cu, cv), 0.15f), 0.3f),
    f.add(f.mul(cu, 0.25f), 0.5f)
  };
}
static std::array<float, 4> sample_noise(F32 &f, float u, float v) {
  float cu = f.clampf(u, -2.f, 2.f), cv = f.clampf(v, -2.f, 2.f);
  return {
    f.add(f.mul(cu, 0.2f), 0.5f),
    f.add(f.mul(cv, 0.2f), 0.5f),
    f.add(f.mul(f.sub(cu, cv), 0.1f), 0.5f),
    f.add(f.mul(f.add(cu, cv), 0.15f), 0.5f)
  };
}
static std::array<float, 3> sample_hsm(F32 &f, float h) {
  float ch = f.clampf(h, -2.f, 2.f);
  return {f.add(f.mul(ch, 0.4f), 0.6f), f.add(f.mul(ch, 0.3f), 0.7f), f.sub(1.f, f.mul(ch, 0.2f))};
}

static std::array<float, 4> catmull_oracle(F32 &f, float u, float v, float sx, float sy, bool read_alpha) {
  float uv[2] = {u, v}, sz[2] = {sx, sy};
  float pos[2][3]{}, weight[2][3]{};
  for (int k = 0; k < 2; ++k) {
    float sp = f.mul(uv[k], sz[k]);
    float tp1 = f.add(f.floorf_op(f.sub(sp, 0.5f)), 0.5f);
    float fr = f.sub(sp, tp1);
    float w0 = f.mul(fr, f.add(-0.5f, f.mul(fr, f.sub(1.f, f.mul(0.5f, fr)))));
    float w1 = f.add(1.f, f.mul(f.mul(fr, fr), f.add(-2.5f, f.mul(1.5f, fr))));
    float w2 = f.mul(fr, f.add(0.5f, f.mul(fr, f.sub(2.f, f.mul(1.5f, fr)))));
    float w3 = f.mul(f.mul(fr, fr), f.add(-0.5f, f.mul(0.5f, fr)));
    float w12 = f.add(w1, w2);
    float off12 = f.div(w2, w12);
    pos[k][0] = f.div(f.sub(tp1, 1.f), sz[k]);
    pos[k][1] = f.div(f.add(tp1, off12), sz[k]);
    pos[k][2] = f.div(f.add(tp1, 2.f), sz[k]);
    weight[k][0] = w0; weight[k][1] = w12; weight[k][2] = w3;
  }
  std::array<float, 4> res{0.f, 0.f, 0.f, 0.f};
  int ch = read_alpha ? 4 : 3;
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 3; ++x) {
      auto t = sample_noise(f, pos[0][x], pos[1][y]);
      for (int c = 0; c < ch; ++c)
        res[c] = f.add(res[c], f.mul(f.mul(t[c], weight[0][x]), weight[1][y]));
    }
  }
  return res;
}

static Out oracle_noise_copy(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float w0 = f.use(r[WH0]), w1 = f.use(r[WH1]), w2 = f.use(r[WH2]), w3 = f.use(r[WH3]);
  float nx = f.div(f.mod1024(f.add(f.mul(u, w0), w2)), 1024.f);
  float ny = f.div(f.mod1024(f.add(f.mul(v, w1), w3)), 1024.f);
  Out o;
  o.rgba = catmull_oracle(f, nx, ny, 1024.f, 1024.f, true);
  o.valid = f.valid;
  return o;
}

static Out oracle_noise_apply(const Row &r, bool blend_mode) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float w0 = f.use(r[WH0]), w1 = f.use(r[WH1]);
  auto rgba = sample_src(f, u, v);
  float R = rgba[0], G = rgba[1], B = rgba[2];
  float Y = f.add(f.add(f.mul(0.257f, R), f.mul(0.504f, G)), f.mul(0.098f, B));
  float V = f.sub(f.sub(f.mul(0.439f, R), f.mul(0.368f, G)), f.mul(0.071f, B));
  float Uv = f.add(f.sub(f.mul(-0.148f, R), f.mul(0.291f, G)), f.mul(0.439f, B));

  std::array<float, 4> rn;
  if (blend_mode) {
    float w2 = f.use(r[WH2]), w3 = f.use(r[WH3]);
    float nx = f.div(f.mod1024(f.add(f.mul(u, w0), w2)), 1024.f);
    float ny = f.div(f.mod1024(f.add(f.mul(v, w1), w3)), 1024.f);
    rn = catmull_oracle(f, nx, ny, 1024.f, 1024.f, false);
  } else {
    rn = catmull_oracle(f, u, v, w0, w1, false);
  }
  float hi = f.div(Y, f.div(219.f, 255.f));
  auto hw = sample_hsm(f, hi);
  float ns[3]{};
  float str[3] = {f.use(r[S0]), f.use(r[S1]), f.use(r[S2])};
  float thr[3] = {f.use(r[T0]), f.use(r[T1]), f.use(r[T2])};
  for (int k = 0; k < 3; ++k) {
    float n = f.mul(f.mul(f.sub(rn[k], 0.5f), 2.f), thr[k]);
    ns[k] = f.mul(f.mul(n, str[k]), hw[k]);
  }
  float oY = f.clampf(f.add(Y, ns[0]), 0.f, f.div(219.06f, 255.f));
  float oV = f.clampf(f.add(V, ns[1]), f.div(-111.96f, 255.f), f.div(111.96f, 255.f));
  float oU = f.clampf(f.add(Uv, ns[2]), f.div(-111.92f, 255.f), f.div(111.92f, 255.f));
  Out o;
  o.rgba[0] = f.clampf(f.add(f.mul(1.164f, oY), f.mul(1.596f, oV)), 0.f, 1.f);
  o.rgba[1] = f.clampf(f.sub(f.sub(f.mul(1.164f, oY), f.mul(0.813f, oV)), f.mul(0.391f, oU)), 0.f, 1.f);
  o.rgba[2] = f.clampf(f.add(f.mul(1.164f, oY), f.mul(2.018f, oU)), 0.f, 1.f);
  o.rgba[3] = rgba[3];
  o.exact[3] = true;
  o.valid = f.valid;
  return o;
}

static std::vector<Row> rows() {
  std::mt19937 g(13101);
  std::uniform_real_distribution<float> uv(-0.1f, 1.1f), sz(4.f, 64.f), st(0.f, 1.5f);
  std::vector<Row> a(N);
  for (int n = 0; n < N; ++n) {
    Row &r = a[n];
    r = {0.31f, 0.67f, 16.f, 16.f, 3.f, 5.f, 0.8f, 0.6f, 0.4f, 0.5f, 0.4f, 0.3f};
    if (n >= B) {
      r[U] = uv(g); r[V] = uv(g);
      r[WH0] = (n % 17 == 0) ? 1024.f : sz(g);
      r[WH1] = (n % 19 == 0) ? 1024.f : sz(g);
      r[WH2] = sz(g) * 10.f; r[WH3] = sz(g) * 10.f;
      r[S0] = st(g); r[S1] = st(g); r[S2] = st(g);
      r[T0] = st(g); r[T1] = st(g); r[T2] = st(g);
    } else {
      switch (n) {
        case 0: r = {0.f, 0.f, 8.f, 8.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}; break;
        case 1: r = {0.5f, 0.5f, 0.f, 8.f, 0.f, 0.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f}; break; // WH0==0 invalid in NoiseMerge
        case 2: r = {0.5f, 0.5f, 8.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f}; break; // WH1==0 invalid in NoiseMerge
        case 3: r = {std::numeric_limits<float>::quiet_NaN(), 0.5f, 16.f, 16.f, 0.f, 0.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f}; break;
        case 4: r = {0.5f, std::numeric_limits<float>::infinity(), 16.f, 16.f, 0.f, 0.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f}; break;
        case 5: r = {1e38f, 0.5f, 16.f, 16.f, 0.f, 0.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f}; break;
        case 6: r = {0.25f, 0.75f, 1024.f, 1024.f, 512.f, 512.f, 2.f, 2.f, 2.f, 1.f, 1.f, 1.f}; break;
        default:
          r[U] = std::nextafter(0.25f, 1.f);
          r[V] = std::nextafter(0.75f, 0.f);
          r[WH0] = 32.f; r[WH1] = 32.f;
          break;
      }
    }
  }
  return a;
}

static void check_api_rejections() {
  bool threw = false;
  try { rg::check_valid(false); } catch (const std::domain_error &) { threw = true; }
  need(threw, "check_valid(false) must throw");
  rg::check_valid(true);
  auto dummy = [](Expr u, Expr v) -> rg::RGBA { return {u, v, u, v}; };
  rg::RGBA z4{Expr(0.f), Expr(0.f), Expr(0.f), Expr(0.f)};
  threw = false;
  try { rg::noise_copy(rg::Sampler{}, {Expr(0.f), Expr(0.f)}, z4); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing sampler must throw");
  threw = false;
  try { rg::noise_blend(dummy, rg::Sampler{}, dummy, {Expr(0.f), Expr(0.f)}, z4, z4, z4); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing noise sampler must throw");
  threw = false;
  try { rg::noise_merge(dummy, dummy, rg::Sampler{}, {Expr(0.f), Expr(0.f)}, z4, z4, z4); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing hsm sampler must throw");
  threw = false;
  try {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    rg::noise_copy(dummy, {vec, Expr(0.f)}, z4);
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
  auto tex_src = [&](Expr u, Expr v) -> rg::RGBA {
    Expr cu = clamp(u, -2.f, 2.f), cv = clamp(v, -2.f, 2.f);
    return {cu * 0.3f + 0.4f, cv * 0.35f + 0.35f, (cu + cv) * 0.15f + 0.3f, cu * 0.25f + 0.5f};
  };
  auto tex_noise = [&](Expr u, Expr v) -> rg::RGBA {
    Expr cu = clamp(u, -2.f, 2.f), cv = clamp(v, -2.f, 2.f);
    return {cu * 0.2f + 0.5f, cv * 0.2f + 0.5f, (cu - cv) * 0.1f + 0.5f, (cu + cv) * 0.15f + 0.5f};
  };
  auto tex_noise_noalpha = [&](Expr u, Expr v) -> rg::RGBA {
    Expr cu = clamp(u, -2.f, 2.f), cv = clamp(v, -2.f, 2.f);
    return {cu * 0.2f + 0.5f, cv * 0.2f + 0.5f, (cu - cv) * 0.1f + 0.5f, poison_nan};
  };
  auto tex_hsm = [&](Expr h, Expr /*v*/) -> rg::RGBA {
    Expr ch = clamp(h, -2.f, 2.f);
    return {ch * 0.4f + 0.6f, ch * 0.3f + 0.7f, 1.f - ch * 0.2f, poison_nan};
  };

  rg::RGBA wh{rd(WH0), rd(WH1), rd(WH2), rd(WH3)};
  rg::RGBA wh_no_ba{rd(WH0), rd(WH1), poison_nan, poison_nan};
  rg::RGBA str{rd(S0), rd(S1), rd(S2), poison_nan};
  rg::RGBA thr{rd(T0), rd(T1), rd(T2), poison_nan};

  rg::Result res;
  if (which == 0) res = rg::noise_copy(tex_noise, {rd(U), rd(V)}, wh);
  else if (which == 1) res = rg::noise_blend(tex_src, tex_noise_noalpha, tex_hsm, {rd(U), rd(V)}, wh, str, thr);
  else res = rg::noise_merge(tex_src, tex_noise_noalpha, tex_hsm, {rd(U), rd(V)}, wh_no_ba, str, thr);

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  Func out("realgrain_noise_runtime");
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

  static const char *names[3] = {"noise_copy", "noise_blend", "noise_merge"};
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = (which == 0) ? oracle_noise_copy(input[n])
          : (which == 1) ? oracle_noise_apply(input[n], true)
                         : oracle_noise_apply(input[n], false);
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
    for (int w = 0; w < 3; ++w) run(w, t, bk, dir);
  } catch (const Halide::Error &e) {
    std::cerr << "Halide " << e.what() << "\n";
    return 1;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  return 0;
}
