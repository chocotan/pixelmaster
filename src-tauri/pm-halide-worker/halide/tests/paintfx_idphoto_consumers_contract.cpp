#include "../generator/graph/paintfx_idphoto_consumers.h"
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
namespace pi = pixelmaster::graph::paintfx_idphoto_consumers;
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
};

enum : int { U = 0, V = 1, U1 = 2, V1 = 3, U2 = 4, V2 = 5, C0 = 6, C1 = 7, C2 = 8, C3 = 9, FLAG = 10, TX = 11, TY = 12, W = 13 };
using Row = std::array<float, W>;
struct Out { std::array<float, 4> rgba{}; bool valid = true; std::array<bool, 4> exact{}; };

static std::array<float, 4> sample_src(F32 &f, float u, float v) {
  return {f.use(u), f.use(v), f.mul(f.add(u, v), 0.5f), f.add(f.mul(u, 0.25f), 0.5f)};
}
static float luma709(F32 &f, float u, float v) {
  float c0 = f.use(u), c1 = f.use(v), c2 = f.mul(f.add(u, v), 0.5f);
  return f.add(f.add(f.mul(c0, 0.2126f), f.mul(c1, 0.7152f)), f.mul(c2, 0.0722f));
}

static Out oracle_idphoto_line(const Row &r) {
  int mode = int(r[FLAG]);
  if (mode == 0) return {{0.f, 0.f, 0.f, 1.f}, true, {true, true, true, true}};
  F32 f;
  float u = f.use(r[U1]), v = f.use(r[V1]);
  float cw = 64.f, ch = 64.f, sl = 10.3f, sr = 12.7f, st = 8.3f, sb = 14.7f;
  float cpx = f.mul(u, cw), cpy = f.mul(v, ch);
  float re = f.sub(cw, sr), be = f.sub(ch, sb);
  if (!f.valid) return {{}, false, {}};
  bool in_sp = (cpx < sl) || (cpx >= re) || (cpy >= be) || (cpy < st);
  if (in_sp) {
    float gl = 4.3f, gr = 58.3f, gt = 4.3f, gb = 58.3f;
    bool in_gd = (cpx >= gl && cpx <= gr && cpy >= gt && cpy <= gb);
    if (in_gd) {
      float sc0 = f.use(r[C0]), sc1 = f.use(r[C1]), sc2 = f.use(r[C2]);
      return {{sc0, sc1, sc2, 1.f}, f.valid, {true, true, true, true}};
    }
    return {{1.f, 1.f, 1.f, 1.f}, f.valid, {true, true, true, true}};
  }
  auto c = sample_src(f, u, v);
  return {c, f.valid, {true, true, true, true}};
}

static Out oracle_brush_stamp(const Row &r) {
  F32 f;
  float u0 = f.use(r[U]), v0 = f.use(r[V]);
  float stamp_a = f.add(f.mul(u0, 0.25f), 0.5f);
  (void)v0;
  float u1 = f.use(r[U1]), v1 = f.use(r[V1]);
  auto src = sample_src(f, u1, v1);
  float c0 = f.use(r[C0]), c1 = f.use(r[C1]), c2 = f.use(r[C2]), c3 = f.use(r[C3]);
  Out o;
  o.rgba[0] = f.mul(src[0], c0);
  o.rgba[1] = f.mul(src[1], c1);
  o.rgba[2] = f.mul(src[2], c2);
  float a = f.mul(f.mul(stamp_a, c3), src[3]);
  if (int(r[FLAG]) == 1) {
    float u2 = f.use(r[U2]), v2 = f.use(r[V2]);
    (void)v2;
    float fm_r = f.mul(u2, 0.5f);
    a = f.mul(a, fm_r);
  }
  o.rgba[3] = a;
  o.valid = f.valid;
  return o;
}

static Out oracle_structure_tensor(const Row &r) {
  F32 f;
  float u = f.use(r[U]), v = f.use(r[V]);
  float tx = f.use(r[TX]), ty = f.use(r[TY]);
  float ntx = f.use(-tx), nty = f.use(-ty);
  auto tap = [&](float dx, float dy) { return luma709(f, f.add(u, dx), f.add(v, dy)); };
  float tl = tap(ntx, nty), tc = tap(0.f, nty), tr = tap(tx, nty);
  float ml = tap(ntx, 0.f), mr = tap(tx, 0.f);
  float bl = tap(ntx, ty), bc = tap(0.f, ty), br = tap(tx, ty);
  float ix = f.mul(f.sub(f.sub(f.sub(f.add(f.add(tr, f.mul(2.f, mr)), br), tl), f.mul(2.f, ml)), bl), 0.25f);
  float iy = f.mul(f.sub(f.sub(f.sub(f.add(f.add(bl, f.mul(2.f, bc)), br), tl), f.mul(2.f, tc)), tr), 0.25f);
  float E = f.mul(ix, ix), G = f.mul(iy, iy), F = f.mul(ix, iy);
  float Fenc = f.add(f.mul(F, 0.5f), 0.5f);
  return {{E, Fenc, G, 1.f}, f.valid, {false, false, false, true}};
}

static Out oracle_solid_color(const Row &r) {
  F32 f;
  return {{f.use(r[C0]), f.use(r[C1]), f.use(r[C2]), f.use(r[C3])}, f.valid, {true, true, true, true}};
}

static Out oracle_point_or_label(const Row &r) {
  F32 f;
  return {{f.use(r[C0]), f.use(r[C1]), f.use(r[C2]), 1.f}, f.valid, {true, true, true, true}};
}

static std::vector<Row> rows() {
  std::mt19937 g(12702);
  std::uniform_real_distribution<float> uv(-0.15f, 1.15f), col(0.f, 1.f), ts(0.01f, 0.25f);
  std::vector<Row> a(N);
  for (int n = 0; n < N; ++n) {
    Row &r = a[n];
    r = {0.3f, 0.5f, 0.4f, 0.6f, 0.2f, 0.7f, 0.5f, 0.6f, 0.7f, 0.8f, float(n % 2), 0.125f, 0.125f};
    if (n >= B) {
      r[U] = uv(g); r[V] = uv(g); r[U1] = uv(g); r[V1] = uv(g); r[U2] = uv(g); r[V2] = uv(g);
      r[C0] = col(g); r[C1] = col(g); r[C2] = col(g); r[C3] = col(g);
      r[FLAG] = float(n % 2); r[TX] = ts(g); r[TY] = ts(g);
    } else {
      switch (n) {
        case 0: r = {0.5f, 0.5f, 0.02f, 0.02f, 0.5f, 0.5f, 0.2f, 0.3f, 0.4f, 0.5f, 0.f, 0.125f, 0.125f}; break; // mode 0
        case 1: r = {0.5f, 0.5f, 0.02f, 0.02f, 0.5f, 0.5f, 0.2f, 0.3f, 0.4f, 0.5f, 1.f, 0.125f, 0.125f}; break; // spacing outside grid -> white
        case 2: r = {0.5f, 0.5f, 0.10f, 0.50f, 0.5f, 0.5f, 0.2f, 0.3f, 0.4f, 0.5f, 1.f, 0.125f, 0.125f}; break; // spacing inside grid -> spacingColor
        case 3: r = {0.5f, 0.5f, 0.50f, 0.50f, 0.5f, 0.5f, 0.2f, 0.3f, 0.4f, 0.5f, 1.f, 0.125f, 0.125f}; break; // non-spacing -> texture
        case 4: r = {0.5f, 0.5f, 0.50f, 0.50f, std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.2f, 0.3f, 0.4f, 0.5f, 0.f, 0.125f, 0.125f}; break; // unused frag_uv NaN
        case 5: r = {0.5f, 0.5f, 0.50f, 0.50f, std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.2f, 0.3f, 0.4f, 0.5f, 1.f, 0.125f, 0.125f}; break; // used frag_uv NaN
        case 6: r = {0.5f, 0.5f, std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.5f, 0.5f, 0.2f, 0.3f, 0.4f, 0.5f, 0.f, 0.125f, 0.125f}; break; // mode 0 ignores uv_src NaN
        case 7: r = {std::numeric_limits<float>::infinity(), 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.2f, 0.3f, 0.4f, 0.5f, 1.f, 0.125f, 0.125f}; break;
        case 8: r = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, std::numeric_limits<float>::quiet_NaN(), 0.3f, 0.4f, 0.5f, 1.f, 0.125f, 0.125f}; break;
        default:
          r[U1] = 0.03f * float(n);
          r[V1] = 0.03f * float((n * 3) % 33);
          r[FLAG] = float(n % 2);
          break;
      }
    }
  }
  return a;
}

static void check_api_rejections() {
  bool threw = false;
  try { pi::check_valid(false); } catch (const std::domain_error &) { threw = true; }
  need(threw, "check_valid(false) must throw");
  pi::check_valid(true);
  auto dummy = [](Expr u, Expr v) -> pi::RGBA { return {u, v, u, v}; };
  threw = false;
  try {
    pi::id_photo_typesetting_line(pi::Sampler{}, {Expr(0.f), Expr(0.f)}, Expr(1),
                                  Expr(64.f), Expr(64.f), Expr(4.f), Expr(4.f), Expr(4.f), Expr(4.f),
                                  {Expr(0.5f), Expr(0.5f), Expr(0.5f)}, Expr(2.f), Expr(60.f), Expr(2.f), Expr(60.f));
  } catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing sampler in id_photo_typesetting_line must throw");
  threw = false;
  try {
    pi::brush_stamp(dummy, dummy, pi::Sampler{}, {Expr(0.f), Expr(0.f)}, {Expr(0.f), Expr(0.f)},
                    {Expr(0.f), Expr(0.f)}, {Expr(1.f), Expr(1.f), Expr(1.f), Expr(1.f)}, Expr(0));
  } catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing face_mask in brush_stamp must throw");
  threw = false;
  try { pi::structure_tensor(pi::Sampler{}, {Expr(0.f), Expr(0.f)}, {Expr(0.125f), Expr(0.125f)}); }
  catch (const std::invalid_argument &) { threw = true; }
  need(threw, "missing sampler in structure_tensor must throw");
  threw = false;
  try {
    Expr vec = Halide::cast(Halide::Float(32, 4), Halide::Internal::Ramp::make(0, 1, 4));
    pi::solid_color({vec, Expr(0.f), Expr(0.f), Expr(1.f)});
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
  auto tex_full = [&](Expr u, Expr v) -> pi::RGBA { return {u, v, (u + v) * 0.5f, u * 0.25f + 0.5f}; };
  auto tex_rgb = [&](Expr u, Expr v) -> pi::RGBA { return {u, v, (u + v) * 0.5f, poison_nan}; };
  auto tex_a_only = [&](Expr u, Expr /*v*/) -> pi::RGBA { return {poison_nan, poison_nan, poison_nan, u * 0.25f + 0.5f}; };
  auto tex_r_only = [&](Expr u, Expr /*v*/) -> pi::RGBA { return {u * 0.5f, poison_nan, poison_nan, poison_nan}; };

  pi::Result res;
  if (which == 0) {
    res = pi::id_photo_typesetting_line(tex_full, {rd(U1), rd(V1)}, cast<int32_t>(rd(FLAG)),
                                        Expr(64.f), Expr(64.f), Expr(10.3f), Expr(12.7f), Expr(8.3f), Expr(14.7f),
                                        {rd(C0), rd(C1), rd(C2)}, Expr(4.3f), Expr(58.3f), Expr(4.3f), Expr(58.3f));
  } else if (which == 1) {
    res = pi::brush_stamp(tex_a_only, tex_full, tex_r_only,
                          {rd(U), rd(V)}, {rd(U1), rd(V1)}, {rd(U2), rd(V2)},
                          {rd(C0), rd(C1), rd(C2), rd(C3)}, cast<int32_t>(rd(FLAG)));
  } else if (which == 2) {
    res = pi::structure_tensor(tex_rgb, {rd(U), rd(V)}, {rd(TX), rd(TY)});
  } else if (which == 3) {
    res = pi::solid_color({rd(C0), rd(C1), rd(C2), rd(C3)});
  } else if (which == 4) {
    res = pi::point_color({rd(C0), rd(C1), rd(C2)});
  } else {
    res = pi::multi_label({rd(C0), rd(C1), rd(C2)});
  }

  std::vector<Expr> vals(res.rgba.begin(), res.rgba.end());
  vals.push_back(cast<float>(res.valid));
  Func out("paintfx_idphoto_runtime");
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

  static const char *names[6] = {"id_photo_typesetting_line", "brush_stamp", "structure_tensor", "solid_color", "point_color", "multi_label"};
  int failures = 0;
  double maxerr = 0.0;
  for (int n = 0; n < N; ++n) {
    Out e = (which == 0) ? oracle_idphoto_line(input[n])
          : (which == 1) ? oracle_brush_stamp(input[n])
          : (which == 2) ? oracle_structure_tensor(input[n])
          : (which == 3) ? oracle_solid_color(input[n])
                         : oracle_point_or_label(input[n]);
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
