#include "../generator/graph/sharpness_raw.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include <xmmintrin.h>

namespace raw = pixelmaster::graph::sharpness_raw;
using Halide::Buffer;
constexpr int RandomCount = 4096, BoundaryCount = 32, Count = RandomCount + BoundaryCount;
constexpr double Bound = 5e-5;
using Row = std::array<float, 18>;
static void require(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
static uint32_t bits(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }

// Independent host SSE F32 operations and F64 scalar oracle; never call the graph.
static float add(float a, float b) { return _mm_cvtss_f32(_mm_add_ss(_mm_set_ss(a), _mm_set_ss(b))); }
static float sub(float a, float b) { return _mm_cvtss_f32(_mm_sub_ss(_mm_set_ss(a), _mm_set_ss(b))); }
static float mul(float a, float b) { return _mm_cvtss_f32(_mm_mul_ss(_mm_set_ss(a), _mm_set_ss(b))); }
static float divv(float a, float b) { return _mm_cvtss_f32(_mm_div_ss(_mm_set_ss(a), _mm_set_ss(b))); }
static double add(double a, double b) { return a + b; }
static double sub(double a, double b) { return a - b; }
static double mul(double a, double b) { return a * b; }
static double divv(double a, double b) { return a / b; }
template<class T> static std::array<T, 12> reference(const Row &r) {
  auto v = [&](int i) { return T(r[i]); };
  std::array<T, 12> o{};
  o[0] = add(add(mul(v(0), T(4899.0 / 16384.0)), mul(v(1), T(9617.0 / 16384.0))),
             mul(v(2), T(1868.0 / 16384.0)));
  o[3] = o[7] = T(1);
  o[4] = add(mul(v(13), v(16)), mul(add(v(14), v(15)), v(17)));
  const T d1 = sub(v(4), v(5)), d2 = sub(v(4), v(6));
  const T sign = d1 > 0 ? T(1) : d1 < 0 ? T(-1) : T(0);
  const T boost = mul(divv(mul(sign, std::min(std::abs(d1), v(9))), v(9)), v(10));
  const T mixed = mul(add(add(mul(d1, v(7)), mul(d2, v(8))), boost), T(.25));
  const T detail = mul(std::clamp(mixed, -v(11), v(11)), v(12));
  const T applied = sub(std::clamp(add(v(4), detail), T(0), T(1)), v(4));
  for (int c = 0; c < 3; ++c) o[8 + c] = std::clamp(add(v(c), applied), T(0), T(1));
  o[11] = v(3);
  for (T x : {d1, d2, boost, mixed, detail, applied})
    require(std::isfinite(x), "oracle nonfinite intermediate");
  return o;
}

static int type_rejects() {
  using namespace Halide;
  const Expr bads[]{Expr(), cast<uint8_t>(1), Expr(1), cast<double>(1.f),
                    Internal::Broadcast::make(Expr(1.f), 2)};
  int rejected = 0;
  for (const auto &bad : bads) for (int api = 0; api < 3; ++api) {
    const int nargs = api == 0 ? 4 : api == 1 ? 5 : 13;
    for (int slot = 0; slot < nargs; ++slot) {
      std::array<Expr, 13> a; a.fill(Expr(.5f)); a[slot] = bad;
      bool threw = false;
      try {
        if (api == 0) (void)raw::luma_sampled({a[0], a[1], a[2], a[3]});
        else if (api == 1) (void)raw::gauss_sampled(a[0], a[1], a[2], a[3], a[4]);
        else (void)raw::compose_sampled({a[0], a[1], a[2], a[3]}, a[4], a[5], a[6],
                                       a[7], a[8], a[9], a[10], a[11], a[12]);
      } catch (const std::invalid_argument &) { threw = true; }
      require(threw, "invalid argument accepted"); rejected += threw;
    }
  }
  require(rejected == 110, "type rejection coverage"); return rejected;
}

static std::array<Row, Count> fixtures() {
  std::array<Row, Count> rows;
  std::mt19937 rng(0x95b);
  auto random = [&]() { return float(rng() >> 8) / 16777216.f; };
  for (Row &r : rows) {
    for (float &x : r) x = random();
    r[7] = random() * 8.f - 4.f; r[8] = random() * 8.f - 4.f;
    r[9] = .01f + random(); r[10] = random() * 4.f - 2.f;
    r[11] = random(); r[12] = random() * 4.f;
    // Explicit finite algebra extension: gauss need not preserve a constant/range.
    for (int c = 13; c < 18; ++c) r[c] = random() * 4.f - 2.f;
  }
  for (int i = 0; i < BoundaryCount; ++i) {
    Row &r = rows[i];
    r = {.25f,.5f,.75f, i % 2 ? .375f : -0.f, .5f,.25f,.75f,
         1.f,1.f,.25f,.5f,.5f,1.f, .5f,.5f,.5f,.5f,.25f};
    if (i < 5) {
      for (int c = 0; c < 3; ++c) r[c] = i == 1 || i == c + 2 ? 1.f : 0.f;
    }
    if (i == 5) { r[13] = r[14] = r[15] = 1.f; r[16] = 2.f; r[17] = 3.f; }
    if (i == 6) { r[14] = -.75f; r[15] = 1.25f; r[16] = -2.f; r[17] = 3.f; }
    if (i == 7) { r[4] = 0.f; r[5] = -0.f; }
    if (i == 8) { r[4] = -0.f; r[5] = 0.f; }
    if (i == 9) { r[4] = 1.f; r[5] = 0.f; r[6] = 1.f; }
    if (i == 10 || i == 11) {
      r[0] = .1f; r[1] = .5f; r[2] = .9f;
      r[4] = i == 10 ? .95f : .05f; r[5] = i == 10 ? 0.f : 1.f;
      r[7] = 4.f; r[8] = 0.f; r[9] = 1.f; r[10] = 0.f; r[11] = 1.f; r[12] = 4.f;
    }
    if (i == 12) { r[4] = 0.f; r[5] = 1.f; r[6] = 0.f; }
    if (i >= 13 && i < 19) r[11] = 0.f;
    if (i >= 19 && i < 25) r[12] = 0.f;
    if (i >= 25) { r[4] = .5f; r[5] = .5f + (i % 2 ? -.25f : .25f); }
  }
  return rows;
}

static void contract(const Halide::Target &target, const std::string &backend) {
  using namespace Halide;
  const int rejected = type_rejects();
  require(target.has_feature(Target::StrictFloat), "StrictFloat required");
  const auto rows = fixtures();
  Buffer<float> input(Count, 18);
  for (int i = 0; i < Count; ++i) {
    require(rows[i][9] > 0.f && rows[i][11] >= 0.f, "invalid compose domain");
    for (int j = 0; j < 18; ++j) {
      require(std::isfinite(rows[i][j]), "nonfinite fixture"); input(i,j) = rows[i][j];
    }
  }
  Var x;
  raw::RGBA src{input(x,0), input(x,1), input(x,2), input(x,3)};
  auto l = raw::luma_sampled(src);
  auto g = raw::gauss_sampled(input(x,13), input(x,14), input(x,15), input(x,16), input(x,17));
  auto c = raw::compose_sampled(src, input(x,4), input(x,5), input(x,6), input(x,7),
                               input(x,8), input(x,9), input(x,10), input(x,11), input(x,12));
  auto reversed = raw::gauss_sampled(input(x,13), input(x,15), input(x,14), input(x,16), input(x,17));
  std::vector<Expr> values;
  for (const auto &rgba : {l,g,c,reversed}) for (const Expr &v : rgba) {
    require(v.defined() && v.type() == Float(32), "output not scalar F32"); values.push_back(v);
  }
  Func output; output(x) = Tuple(values); output.bound(x, 0, Count);
  if (backend == "cpu") output.vectorize(x, 8, TailStrategy::GuardWithIf);
  else { Var block, thread; output.gpu_tile(x, block, thread, 128, TailStrategy::GuardWithIf); }
  Realization result = output.realize({Count}, target);
  std::vector<Buffer<float>> out;
  for (int j = 0; j < 16; ++j) { out.emplace_back(result[j]); out.back().copy_to_host(); }
  size_t failures = 0, checks = 0, alpha_checks = 0, zero_endpoints = 0, witnesses = 0;
  double max_float = 0, max_double = 0;
  auto check = [&](bool ok, int i, int j, const char *what) {
    ++checks; if (!ok && ++failures <= 12) std::cerr << what << " i=" << i << " channel=" << j << '\n';
  };
  for (int i = 0; i < Count; ++i) {
    const auto f = reference<float>(rows[i]); const auto d = reference<double>(rows[i]);
    for (int j = 0; j < 12; ++j) {
      const float got = out[j](i);
      const double ef = std::abs(double(got) - f[j]), ed = std::abs(double(got) - d[j]);
      check(std::isfinite(got) && std::isfinite(f[j]) && std::isfinite(d[j]) && ef <= Bound && ed <= Bound,
            i,j,"oracle mismatch");
      max_float = std::max(max_float, ef); max_double = std::max(max_double, ed);
      if (j == 3 || j == 7 || j == 11) {
        check(bits(got) == bits(j == 11 ? rows[i][3] : 1.f), i,j,"alpha bits"); ++alpha_checks;
      }
    }
    for (int j = 0; j < 4; ++j)
      check(bits(out[4+j](i)) == bits(out[12+j](i)), i,j,"reversed gauss");
    if (rows[i][11] == 0.f || rows[i][12] == 0.f) for (int j = 0; j < 3; ++j) {
      check(out[8+j](i) == rows[i][j],i,j,"zero threshold/strength"); ++zero_endpoints;
    }
  }
  const float expected_luma[]{0.f,1.f,4899.f/16384.f,9617.f/16384.f,1868.f/16384.f};
  for (int i = 0; i < 5; ++i) { check(bits(out[0](i)) == bits(expected_luma[i]),i,0,"luma basis"); ++witnesses; }
  check(out[4](0) == .5f && out[4](5) == 8.f,5,0,"constant/nonunit gauss"); ++witnesses;
  for (int i : {10,11}) for (int j = 0; j < 3; ++j) {
    const float expected = rows[i][j] + (i == 10 ? .05f : -.05f);
    check(std::abs(out[8+j](i) - expected) <= 1e-6f,i,j,"brightness before RGB witness"); ++witnesses;
  }
  require(zero_endpoints == 36 && alpha_checks == 3 * Count && witnesses == 12, "coverage counts");
  std::cout << std::setprecision(17) << "{\"backend\":\"" << backend << "\",\"target\":\"" << target.to_string()
            << "\",\"random_cases\":" << RandomCount << ",\"boundary_cases\":" << BoundaryCount
            << ",\"checks\":" << checks << ",\"alpha_bit_checks\":" << alpha_checks
            << ",\"type_rejects\":" << rejected << ",\"zero_endpoint_checks\":" << zero_endpoints
            << ",\"witnesses\":" << witnesses << ",\"float_bound\":" << Bound
            << ",\"max_sse_float_error\":" << max_float << ",\"max_double_error\":" << max_double
            << ",\"failures\":" << failures << ",\"pass\":" << (failures == 0 ? "true" : "false") << "}\n";
  require(failures == 0, "sharpness raw contract failed");
}
int main(int argc, char **argv) {
  try {
    const std::string backend = argc == 2 ? argv[1] : "cpu";
    if (argc > 2 || (backend != "cpu" && backend != "cuda" && backend != "opencl"))
      throw std::invalid_argument("usage: pm_sharpness_raw_contract [cpu|cuda|opencl]");
    auto target = Halide::get_host_target().with_feature(Halide::Target::StrictFloat);
    if (backend == "cuda") { target.set_feature(Halide::Target::CUDA); target.set_feature(Halide::Target::CUDACapability86); }
    else if (backend == "opencl") target.set_feature(Halide::Target::OpenCL);
    contract(target, backend); return 0;
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
