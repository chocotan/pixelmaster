#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../generator/graph/eye_whiten.h"
#include "../generator/graph/bright_eye.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <iostream>
#include <limits>
#include <vector>
#include <string>

namespace ew = pixelmaster::graph::eye_whiten;
using Halide::Buffer;
constexpr int W = 512, H = 513;
constexpr float K = 1.0f / 255.0f;
using Color = std::array<uint8_t, 3>;
using Color4 = std::array<uint8_t, 4>;

static uint32_t bits(float v) { uint32_t b; std::memcpy(&b, &v, sizeof b); return b; }
static float from_bits(uint32_t b) { float v; std::memcpy(&v, &b, sizeof v); return v; }
// Independent opcode-shaped SSE oracle: no Halide helper or original PE code.
static float add(float a, float b) { return _mm_cvtss_f32(_mm_add_ss(_mm_set_ss(a), _mm_set_ss(b))); }
static float sub(float a, float b) { return _mm_cvtss_f32(_mm_sub_ss(_mm_set_ss(a), _mm_set_ss(b))); }
static float mul(float a, float b) { return _mm_cvtss_f32(_mm_mul_ss(_mm_set_ss(a), _mm_set_ss(b))); }
static float blend(int o, int t, int a) {
  return _mm_cvtss_f32(_mm_mul_ss(_mm_cvtsi32_ss(_mm_setzero_ps(), t * a + o * (255 - a)), _mm_set_ss(K)));
}
static std::array<float, 2> deltas(int o, int t1, int t2, int m1, int m2, int g) {
  float v1 = blend(o, t1, std::min(m1, g));
  int i = _mm_cvttss_si32(_mm_set_ss(v1));
  assert(i >= 0 && i <= 255);
  return {sub(v1, float(o)), sub(blend(i, t2, std::min(m2, g)), float(i))};
}
static uint8_t byte(float v) {
  assert(std::isfinite(v) && v >= -2147483648.0f && v < 2147483648.0f);
  return uint8_t(std::clamp(_mm_cvtss_si32(_mm_set_ss(v)), 0, 255));
}
static uint8_t combine(int o, float a, float b) { return byte(add(add(float(o), a), b)); }
static Color4 composite(Color4 o, Color w, std::array<float, 3> r, float a) {
  auto out = o;
  for (int c = 0; c < 3; ++c) out[c] = byte(add(mul(add(float(w[c]), r[c]), a), mul(float(o[c]), sub(1.f, a))));
  return out;
}

// Byte planes: O[4], T1[3], T2[3], already-warped W[3], M1/M2/G.
// Float planes: independently supplied D1[3], D2[3], R[3], opacity.
static void fixtures(Buffer<uint8_t> &u, Buffer<float> &f) {
  const float opacities[]{0.f, 1.f, .5f, .125f, -.5f, 1.5f, .3f, -.125f};
  const float edges[]{-1000.f, -.5000000596046448f, -.5f, -.4999999701976776f,
      0.f, .4999999701976776f, .5f, .5000000596046448f, 1.5f,
      254.49998474121094f, 254.5f, 254.50001525878906f, 255.f, 255.5f, 1000.f};
  for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
    int n = y * W + x, m1 = (n >> 10) & 255, m2 = (n >> 2) & 255;
    int gates[]{0, m1, m2, 255};
    u(x,y,13) = m1; u(x,y,14) = m2; u(x,y,15) = gates[n & 3];
    u(x,y,3) = uint8_t(n * 17 + 77);
    for (int c = 0; c < 3; ++c) {
      int o = c == 1 ? 0 : c == 2 ? 255 : (m1 * 73 + m2 * 19) & 255;
      u(x,y,c) = uint8_t(o);
      u(x,y,4+c) = uint8_t(255 - o);
      u(x,y,7+c) = uint8_t(m1 + m2 + c * 67);
      u(x,y,10+c) = uint8_t(n * 31 + c * 53);
      f(x,y,c) = edges[(n + c * 7) % 15];
      f(x,y,3+c) = float(((n * 23 + c * 41) % 2049) - 1024) / 8.f;
      // Non-dyadic signed float32 values also expose contraction/reassociation.
      f(x,y,6+c) = float(((n * 43 + c * 101) % 8193) - 4096) * .0137f;
    }
    f(x,y,9) = opacities[(n >> 3) & 7];
  }
  u(0,0,0) = 100; u(0,0,4) = 200; u(0,0,7) = 50;
  u(0,0,13) = u(0,0,14) = 128; u(0,0,15) = 255;
  f(0,0,0) = .5f; f(0,0,3) = 0.f;
  u(1,0,0) = 100; u(1,0,15) = 0;
  u(2,0,0) = 0; u(2,0,4) = 1; u(2,0,7) = 255;
  u(2,0,13) = u(2,0,14) = 128; u(2,0,15) = 255;
  u(3,0,0) = 101; f(3,0,0) = .5f; f(3,0,3) = 0.f;
  u(4,0,0) = 0; f(4,0,0) = -1000.f; f(4,0,3) = 0.f;
  u(5,0,0) = 255; f(5,0,0) = 1000.f; f(5,0,3) = 0.f;
  u(6,0,0) = 101; f(6,0,0) = 16777216.f; f(6,0,3) = -16777216.f;
  for (int k = 0; k < 15; ++k) {
    u(7+k,0,0) = 0; f(7+k,0,0) = edges[k]; f(7+k,0,3) = 0.f;
  }
  for (int k = 0; k < 8; ++k) {
    for (int c = 0; c < 4; ++c) u(32+k,0,c) = Color4{10,100,250,77}[c];
    for (int c = 0; c < 3; ++c) {
      u(32+k,0,10+c) = Color{100,200,0}[c];
      f(32+k,0,6+c) = std::array<float,3>{20,-10,300}[c];
    }
    f(32+k,0,9) = opacities[k];
  }
  // A supplied gain makes the previously accepted delta error observable as a byte.
  u(50,0,0) = u(50,0,10) = 0;
  f(50,0,6) = deltas(100,200,50,0,0,0)[0];
  f(50,0,9) = 70000.f;
  assert(byte(mul(f(50,0,6), 70000.f)) == 1);
  const float contracted = std::fma(25500.f, K, -100.f);
  assert(bits(contracted) != bits(f(50,0,6)) && byte(mul(contracted, 70000.f)) == 0);
  std::cout << "contraction witness: staged_delta=" << std::hexfloat << f(50,0,6)
            << "; fused_delta=" << contracted << std::defaultfloat
            << "; supplied_gain=70000; staged_byte=1; fused_byte=0\n";
  // Composite FMA lands on 5.5 instead of the separately rounded value below it.
  u(51,0,0) = 1; u(51,0,10) = 0;
  f(51,0,6) = 0x1.fffffep3f; f(51,0,9) = .3f;
  const float background = mul(1.f, sub(1.f, .3f));
  assert(byte(add(mul(f(51,0,6), .3f), background)) == 5);
  assert(byte(std::fma(f(51,0,6), .3f, background)) == 6);
  std::cout << "composite contraction witness: O=1; W=0; R=0x1.fffffep3; opacity=0.3f; staged_byte=5; fused_byte=6\n";
  // Signed int32 conversion-domain boundaries, without testing undefined inputs.
  for (int k = 0; k < 2; ++k) {
    u(48+k,0,0) = 0;
    f(48+k,0,0) = k ? 2147483520.f : -2147483648.f;
    f(48+k,0,3) = 0.f;
  }
}

static void invalid_types() {
  ew::Color u{Halide::cast<uint8_t>(0), Halide::cast<uint8_t>(1), Halide::cast<uint8_t>(255)};
  ew::Color f{0.f, 1.f, -1.f};
  ew::Color4 u4{u[0], u[1], u[2], u[0]};
  int rejected = 0;
  auto reject = [&](auto make) {
    try { make(); } catch (const std::invalid_argument &) { ++rejected; return; }
    throw std::runtime_error("invalid EyeWhiten operand type accepted");
  };
  for (int input = 0; input < 6; ++input) reject([&] {
    auto o = u, t1 = u, t2 = u;
    Halide::Expr m1 = u[0], m2 = u[1], g = u[2];
    if (input == 0) o[0] = 0.f;
    if (input == 1) t1[1] = Halide::cast<uint16_t>(1);
    if (input == 2) t2[2] = Halide::cast<int8_t>(1);
    if (input == 3) m1 = 0.f;
    if (input == 4) m2 = 1;
    if (input == 5) g = 1.f;
    (void)ew::masked_deltas(o, t1, t2, m1, m2, g);
  });
  reject([&] { (void)ew::combine_nearest_even(f, f, f); });
  reject([&] { (void)ew::combine_nearest_even(u, u, f); });
  reject([&] { (void)ew::combine_nearest_even(u, f, u); });
  reject([&] { auto bad = u4; bad[3] = 1.f; (void)ew::composite_nearest_even(bad,u,f,1.f); });
  reject([&] { (void)ew::composite_nearest_even(u4,f,f,1.f); });
  reject([&] { (void)ew::composite_nearest_even(u4,u,u,1.f); });
  reject([&] { (void)ew::composite_nearest_even(u4,u,f,u[0]); });
  assert(rejected == 13); // Preserve the original negative corpus.
  reject([&] { (void)ew::residual_nearest_even(f,u,f); });
  reject([&] { (void)ew::residual_nearest_even(u,f,f); });
  reject([&] { (void)ew::residual_nearest_even(u,u,u); });
  reject([&] { (void)ew::coverage(u[0]); });
  reject([&] { (void)ew::coverage(Halide::cast<double>(1.f)); });
  reject([&] { (void)ew::coverage(Halide::Internal::Broadcast::make(1.f,4)); });
  reject([&] { (void)ew::coverage(Halide::Expr{}); });
  reject([&] { (void)ew::change_map(f[0],u[0]); });
  reject([&] { (void)ew::change_map(u[0],Halide::cast<uint16_t>(1)); });
  reject([&] { (void)ew::merge_changes(f[0],u[0]); });
  reject([&] { (void)ew::merge_changes(u[0],Halide::cast<int8_t>(1)); });
  assert(rejected == 24);
  std::cout << "typed operand checks: original=13; supplied arithmetic=11; total=24\n";
  reject([&] { (void)ew::prepare_field_nearest_even(u); });
  reject([&] { auto bad=f; bad[1]=Halide::cast<double>(1.f); (void)ew::prepare_field_nearest_even(bad); });
  reject([&] { auto bad=f; bad[2]=Halide::Expr{}; (void)ew::prepare_field_nearest_even(bad); });
  reject([&] { auto bad=f; bad[0]=Halide::Internal::Broadcast::make(1.f,4); (void)ew::prepare_field_nearest_even(bad); });
  assert(rejected == 28);
  std::cout << "field typed operand checks: new=4; combined_total=28\n";
  reject([&] { (void)ew::final_gray_maps(f[0],u[0]); });
  reject([&] { (void)ew::final_gray_maps(u[0],Halide::cast<uint16_t>(1)); });
  assert(rejected == 30);
  std::cout << "final gray typed operand checks: new=2; combined_total=30\n";
  const std::array<Halide::Expr,4> invalid_gain{u[0], Halide::cast<double>(1.f),
      Halide::Expr{}, Halide::Internal::Broadcast::make(1.f,4)};
  for (const auto &bad : invalid_gain) {
    reject([&] { (void)ew::evaluate_degree_baseline_nearest_even(f,bad); });
    reject([&] { auto raw=f; raw[1]=bad; (void)ew::evaluate_degree_baseline_nearest_even(raw,1.f); });
  }
  assert(rejected == 38);
  std::cout << "gain typed operand checks: new=8; previous=30; combined_total=38\n";
}

// Independent source branches: F64 promotion is exact for the actual F32 gain domain.
static float degree_baseline(float delta, float gain) {
  const double alpha=_mm_cvtsd_f64(_mm_cvtss_sd(_mm_setzero_pd(),_mm_set_ss(gain)));
  if (alpha == 1.0) return add(delta,0.f);
  if (alpha == -1.0) return sub(0.f,delta);
  // Only alpha==1 could meet conversion's strict epsilon-copy test in this domain.
  assert(!(std::abs(alpha-1.0) < 0x1p-52));
  const float narrowed=_mm_cvtss_f32(_mm_cvtsd_ss(_mm_setzero_ps(),_mm_set_sd(alpha)));
  return add(mul(delta,narrowed),0.f);
}

static void evaluated_degree(const Halide::Target &target, bool gpu) {
  const std::array<uint32_t,16> gains{0,0x80000000,0x3f800000,0xbf800000,
      0x3f7fffff,0x3f800001,0xbf7fffff,0xbf800001,0x3f000000,0xbf000000,
      1,0x80000001,0x00800000,0x80800000,0x7f7fffff,0xff7fffff};
  const std::array<uint32_t,22> edges{0,0x80000000,1,0x80000001,2,0x80000002,
      0x007fffff,0x807fffff,0x00800000,0x80800000,0x3f7fffff,0xbf7fffff,
      0x3f800000,0xbf800000,0x3f800001,0xbf800001,0x3f000000,0xbf000000,
      0x7f7fffff,0xff7fffff,0x71800000,0xf1800000};
  struct Witness { uint32_t delta, gain, expected; };
  const std::array<Witness,10> witnesses{{
      {0x80000000,0x3f800000,0}, {0x80000000,0xbf800000,0},
      {0,0xbf800000,0}, {0x80000000,0,0}, {0,0x80000000,0},
      {0x80000001,0x3f000000,0}, {1,0xbf000000,0},
      {1,0x3f800000,1}, {1,0xbf800000,0x80000001},
      {0x80000001,0x3f800000,0x80000001}}};
  Buffer<uint8_t> u(W,H,16); Buffer<float> old(W,H,10), input(W,H,7);
  fixtures(u,old);
  Halide::Var x,y;
  ew::Color first,second;
  for (int c=0; c<3; ++c) { first[c]=input(x,y,c); second[c]=input(x,y,3+c); }
  const auto a=ew::evaluate_degree_baseline_nearest_even(first,input(x,y,6));
  const auto b=ew::evaluate_degree_baseline_nearest_even(second,input(x,y,6));
  Halide::Func out("eye_whiten_degree_baseline");
  out(x,y)=Halide::Tuple(a[0],a[1],a[2],b[0],b[1],b[2]);
  if (gpu) {
    Halide::Var bx,by,tx,ty;
    out.gpu_tile(x,y,bx,by,tx,ty,16,8,Halide::TailStrategy::GuardWithIf);
  }
  size_t checks=0, zeros=0, subnormals=0, optimized_fma_differences=0;
  for (size_t batch=0; batch<gains.size(); ++batch) {
    for (int yy=0; yy<H; ++yy) for (int xx=0; xx<W; ++xx) {
      const int n=yy*W+xx;
      input(xx,yy,6)=from_bits(gains[batch]);
      for (int c=0; c<3; ++c) {
        const auto raw=deltas(u(xx,yy,c),u(xx,yy,4+c),u(xx,yy,7+c),
            u(xx,yy,13),u(xx,yy,14),u(xx,yy,15));
        for (int k=0; k<2; ++k) {
          float delta=n<int(edges.size()) ? from_bits(edges[(n+c*7+k*3)%edges.size()]) : raw[k];
          // Keep every arithmetic stage finite, including the large-finite-gain fixtures.
          if (!std::isfinite(mul(delta,input(xx,yy,6)))) delta=std::copysign(.5f,delta);
          input(xx,yy,k*3+c)=delta;
        }
      }
    }
    for (size_t i=0; i<witnesses.size(); ++i) {
      input(int(i),1,6)=from_bits(witnesses[i].gain);
      for (int c=0; c<6; ++c) input(int(i),1,c)=from_bits(witnesses[i].delta);
    }
    input.set_host_dirty();
    auto actual=out.realize({W,H},target);
    for (size_t c=0; c<actual.size(); ++c) actual[c].copy_to_host();
    for (int c=0; c<6; ++c) {
      Buffer<float> values=actual[c];
      for (int yy=0; yy<H; ++yy) for (int xx=0; xx<W; ++xx) {
        const float delta=input(xx,yy,c), gain=input(xx,yy,6);
        const float want=degree_baseline(delta,gain), got=values(xx,yy);
        assert(std::isfinite(delta) && std::isfinite(gain) && std::isfinite(mul(delta,gain)));
        if (bits(got)!=bits(want)) {
          std::cerr << "gain bit mismatch batch=" << batch << " lane=" << c
                    << " delta_bits=" << bits(delta) << " gain_bits=" << bits(gain)
                    << " got=" << bits(got) << " want=" << bits(want) << '\n';
          throw std::runtime_error("EyeWhiten baseline gain F32 SSE contract failed");
        }
        zeros+=got==0.f; subnormals+=std::fpclassify(got)==FP_SUBNORMAL;
        if (gain!=1.f && gain!=-1.f)
          optimized_fma_differences+=bits(want)!=bits(std::fma(delta,gain,0.f));
        ++checks;
      }
      for (size_t i=0; i<witnesses.size(); ++i) assert(bits(values(int(i),1))==witnesses[i].expected);
    }
  }
  assert(checks==size_t(W)*H*6*gains.size() && zeros>0 && subnormals>0 && optimized_fma_differences>0);
  // A copy/direct multiply and the source optimized FMA must fail these baseline witnesses.
  assert(bits(from_bits(0x80000000))!=bits(degree_baseline(from_bits(0x80000000),1.f)));
  assert(bits(mul(-0.f,1.f))==0x80000000 && bits(degree_baseline(-0.f,1.f))==0);
  assert(bits(std::fma(from_bits(0x80000001),.5f,0.f))==0x80000000);
  assert(bits(degree_baseline(from_bits(0x80000001),.5f))==0);
  std::cout << "evaluated degree baseline: F32_bit_checks=" << checks
            << "; bit_differences=0; hardcoded_witnesses=10; zeros=" << zeros
            << "; subnormals=" << subnormals << "; optimized_FMA_expected_differences="
            << optimized_fma_differences << "; optimized_negative_underflow_bits=2147483648; "
               "baseline_negative_underflow_bits=0; original_runtime_branch_observed=false\n";
}

static void contract(const Halide::Target &target, bool gpu) {
  Buffer<uint8_t> u(W,H,16); Buffer<float> f(W,H,10);
  fixtures(u, f);
  Halide::Var x, y;
  ew::Color o, t1, t2, w, d1, d2, r;
  ew::Color4 o4;
  for (int c = 0; c < 3; ++c) {
    o[c] = u(x,y,c); t1[c] = u(x,y,4+c); t2[c] = u(x,y,7+c); w[c] = u(x,y,10+c);
    d1[c] = f(x,y,c); d2[c] = f(x,y,3+c); r[c] = f(x,y,6+c);
  }
  for (int c = 0; c < 4; ++c) o4[c] = u(x,y,c);
  const auto d = ew::masked_deltas(o,t1,t2,u(x,y,13),u(x,y,14),u(x,y,15));
  const auto combined = ew::combine_nearest_even(o,d1,d2);
  const auto composited = ew::composite_nearest_even(o4,w,r,f(x,y,9));
  Halide::Func delta_output("eye_whiten_deltas"), byte_output("eye_whiten_bytes");
  delta_output(x,y) = Halide::Tuple(d[0][0],d[0][1],d[0][2],d[1][0],d[1][1],d[1][2]);
  byte_output(x,y) = Halide::Tuple(combined[0],combined[1],combined[2],
      composited[0],composited[1],composited[2],composited[3]);
  if (gpu) for (auto *out : {&delta_output, &byte_output}) {
    Halide::Var bx,by,tx,ty;
    out->gpu_tile(x,y,bx,by,tx,ty,16,8,Halide::TailStrategy::GuardWithIf);
  }
  Halide::Pipeline graph({delta_output,byte_output});
  auto actual = graph.realize({W,H}, target);
  for (size_t i = 0; i < actual.size(); ++i) actual[i].copy_to_host();
  std::array<Buffer<float>,6> fd;
  std::array<Buffer<uint8_t>,7> ub;
  for (int k = 0; k < 6; ++k) fd[k] = actual[k];
  for (int k = 0; k < 7; ++k) ub[k] = actual[6+k];
  size_t float_checks = 0, byte_checks = 0, truncation_witnesses = 0, min_gate_witnesses = 0;
  size_t float_bit_differences = 0;
  double maximum_delta_error = 0;
  for (int yy = 0; yy < H; ++yy) for (int xx = 0; xx < W; ++xx) {
    Color4 original; Color warped; std::array<float,3> residual;
    for (int c = 0; c < 4; ++c) original[c] = u(xx,yy,c);
    for (int c = 0; c < 3; ++c) { warped[c] = u(xx,yy,10+c); residual[c] = f(xx,yy,6+c); }
    auto want_composite = composite(original, warped, residual, f(xx,yy,9));
    for (int c = 0; c < 3; ++c) {
      int oo = original[c], tt1 = u(xx,yy,4+c), tt2 = u(xx,yy,7+c);
      int m1 = u(xx,yy,13), m2 = u(xx,yy,14), g = u(xx,yy,15);
      auto expected = deltas(oo,tt1,tt2,m1,m2,g);
      for (int k = 0; k < 2; ++k) {
        float got = fd[k*3+c](xx,yy);
        const bool exact = bits(got) == bits(expected[k]);
        const double error = std::abs(double(got) - expected[k]);
        if (!exact || !std::isfinite(got)) {
          std::cerr << "delta bit mismatch x=" << xx << " y=" << yy << " lane=" << c
                    << " delta=" << k << " got_bits=" << bits(got) << " want_bits=" << bits(expected[k]) << '\n';
          throw std::runtime_error("EyeWhiten F32 SSE contract failed");
        }
        float_bit_differences += !exact;
        maximum_delta_error = std::max(maximum_delta_error,error);
        ++float_checks;
      }
      uint8_t want = combine(oo,f(xx,yy,c),f(xx,yy,3+c));
      if (ub[c](xx,yy) != want || ub[3+c](xx,yy) != want_composite[c]) {
        std::cerr << "byte mismatch x=" << xx << " y=" << yy << " lane=" << c
                  << " combine=" << int(ub[c](xx,yy)) << '/' << int(want)
                  << " composite=" << int(ub[3+c](xx,yy)) << '/' << int(want_composite[c]) << '\n';
        throw std::runtime_error("EyeWhiten U8 SSE contract failed");
      }
      byte_checks += 2;
      float v1 = blend(oo,tt1,std::min(m1,g));
      float alpha = float(std::min(m2,g));
      float reused = sub(mul(add(mul(float(tt2),alpha),mul(v1,255.f-alpha)),K),v1);
      truncation_witnesses += bits(reused) != bits(expected[1]);
      min_gate_witnesses += bits(sub(blend(oo,tt1,m1*g/255),float(oo))) != bits(expected[0]);
    }
    assert(ub[6](xx,yy) == original[3]); ++byte_checks;
  }
  assert(fd[0](0,0) == 50.1960906982421875f && fd[3](0,0) == -50.196075439453125f);
  assert(fd[0](1,0) == 0.00000762939453125f);
  assert(fd[0](2,0) == .501960813999176f && fd[3](2,0) == 128.0f);
  assert(deltas(100,200,50,128,128,255)[0] == 50.1960906982421875f);
  assert(deltas(100,200,50,0,0,0)[0] == 0.00000762939453125f);
  assert(fd[0](1,0) > 0.f);
  assert(ub[3](50,0) == 1 && ub[3](51,0) == 5);
  assert(ub[0](0,0) == 100 && ub[0](3,0) == 102);
  assert(ub[0](4,0) == 0 && ub[0](5,0) == 255 && ub[0](6,0) == 100);
  const uint8_t clipped[]{0,0,0,0,0,0,0,1,2,254,254,255,255,255,255};
  for (int k = 0; k < 15; ++k) assert(ub[0](7+k,0) == clipped[k]);
  assert(ub[0](48,0) == 0 && ub[0](49,0) == 255);
  const std::array<Color4,6> hard_composite{{{10,100,250,77}, {120,190,255,77},
      {65,145,255,77}, {24,111,255,77}, {0,55,225,77}, {175,235,255,77}}};
  for (int k = 0; k < 6; ++k) for (int c = 0; c < 4; ++c)
    assert(ub[3+c](32+k,0) == hard_composite[k][c]);
  assert(truncation_witnesses > 1000 && min_gate_witnesses > 1000);
  std::cout << W*H << " independent supplied-operand pixels (" << 256*256*4
            << " structured seeds plus sentinels); " << float_checks << " F32 checks (bit_differences="
            << float_bit_differences << ", max_abs_error=" << maximum_delta_error << ") and "
            << byte_checks << " exact U8 checks; truncation_witnesses=" << truncation_witnesses
            << "; min_gate_witnesses=" << min_gate_witnesses << "; invalid_types=13\n";
}

static void supplied_arithmetic(const Halide::Target &target, bool gpu) {
  constexpr int side = 256, batches = 16;
  const std::array<uint32_t,batches> fields{0x00000000,0x80000000,0x3e000000,0x3f000000,
      0x3f800000,0xbf800000,0x3f7fbe77,0x3eaaaaab,0xbeaaaaab,0x40000000,0xc0000000,
      0x00800000,0x80800000,0x71800000,0xf1800000,0x3f800001};
  const std::array<uint32_t,batches> channels{0x00000000,0x80000000,0x3f000000,0x3f800000,
      0x3f7fbe76,0x3f7fbe77,0x3f7fbe78,0xbf800000,0x40000000,0x7f7fffff,0xff7fffff,
      0x00800000,0x80800000,0x3eaaaaab,0x3f7fffff,0x3f800001};
  const float threshold = from_bits(0x3f7fbe77);
  assert(bits(0x1.ff7ceep-1f) == 0x3f7fbe77);
  assert(bits(std::nextafter(threshold,1.f)) == 0x3f7fbe78);
  Buffer<uint8_t> u(side,side,10);
  Buffer<float> f(side,side,4);
  for (int b = 0; b < side; ++b) for (int a = 0; a < side; ++a) {
    for (int c = 0; c < 3; ++c) {
      u(a,b,c) = uint8_t(a + c*37);
      u(a,b,3+c) = uint8_t(b + c*71);
    }
    // Fresh four-byte crop is deliberately different from residual's original crop.
    for (int c = 0; c < 4; ++c) u(a,b,6+c) = uint8_t(a*17 + b*31 + c*53);
  }
  Halide::Var x,y;
  ew::Color crop, warped, field;
  ew::Color4 original4;
  for (int c = 0; c < 3; ++c) { crop[c]=u(x,y,c); warped[c]=u(x,y,3+c); field[c]=f(x,y,c); }
  for (int c = 0; c < 4; ++c) original4[c]=u(x,y,6+c);
  const auto residual = ew::residual_nearest_even(crop,warped,field);
  const auto gate = ew::coverage(f(x,y,3));
  // Gating uses bounded independent residuals; the residual corpus also includes large finite fields.
  const auto gated = ew::composite_nearest_even(original4,warped,ew::Color{.25f,-.5f,1.f},gate);
  Halide::Func floats("eye_whiten_supplied_floats"), bytes("eye_whiten_supplied_bytes");
  floats(x,y) = Halide::Tuple(residual[0],residual[1],residual[2],gate);
  bytes(x,y) = Halide::Tuple(ew::change_map(u(x,y,0),u(x,y,3)),
      ew::merge_changes(u(x,y,0),u(x,y,3)),gated[0],gated[1],gated[2],gated[3]);
  if (gpu) for (auto *out : {&floats,&bytes}) {
    Halide::Var bx,by,tx,ty;
    out->gpu_tile(x,y,bx,by,tx,ty,16,8,Halide::TailStrategy::GuardWithIf);
  }
  Halide::Pipeline graph({floats,bytes});
  size_t residual_checks=0, coverage_checks=0, change_checks=0, merge_checks=0, gated_checks=0;
  for (int batch = 0; batch < batches; ++batch) {
    for (int b = 0; b < side; ++b) for (int a = 0; a < side; ++a) {
      for (int c = 0; c < 3; ++c) f(a,b,c)=from_bits(fields[(batch+c*5)%batches]);
      f(a,b,3)=from_bits(channels[batch]);
    }
    f.set_host_dirty();
    auto actual = graph.realize({side,side},target);
    for (size_t i = 0; i < actual.size(); ++i) actual[i].copy_to_host();
    std::array<Buffer<float>,4> fd;
    std::array<Buffer<uint8_t>,6> ub;
    for (int k=0; k<4; ++k) fd[k]=actual[k];
    for (int k=0; k<6; ++k) ub[k]=actual[4+k];
    for (int b = 0; b < side; ++b) for (int a = 0; a < side; ++a) {
      for (int c = 0; c < 3; ++c) {
        float want=mul(sub(float(u(a,b,c)),float(u(a,b,3+c))),f(a,b,c));
        if (bits(fd[c](a,b)) != bits(want)) {
          std::cerr << "residual bit mismatch batch=" << batch << " a=" << a << " b=" << b
                    << " lane=" << c << " got=" << bits(fd[c](a,b)) << " want=" << bits(want) << '\n';
          throw std::runtime_error("EyeWhiten residual F32 SSE contract failed");
        }
        ++residual_checks;
      }
      const __m128 mask=_mm_cmplt_ss(_mm_set_ss(threshold),_mm_set_ss(f(a,b,3)));
      const float want_gate=_mm_cvtss_f32(_mm_and_ps(mask,_mm_set_ss(1.f)));
      assert(bits(fd[3](a,b)) == bits(want_gate)); ++coverage_checks;
      // Scalar and source-shaped packed-byte references both cover every pair.
      const auto av=_mm_set1_epi8(static_cast<char>(a)), bv=_mm_set1_epi8(static_cast<char>(b));
      const int diff=_mm_cvtsi128_si32(_mm_or_si128(_mm_subs_epu8(av,bv),_mm_subs_epu8(bv,av))) & 255;
      const int maximum=_mm_cvtsi128_si32(_mm_max_epu8(av,bv)) & 255;
      assert(ub[0](a,b) == std::abs(a-b) && ub[0](a,b) == diff); ++change_checks;
      assert(ub[1](a,b) == std::max(a,b) && ub[1](a,b) == maximum); ++merge_checks;
      Color4 original; Color w;
      for (int c=0; c<4; ++c) original[c]=u(a,b,6+c);
      for (int c=0; c<3; ++c) w[c]=u(a,b,3+c);
      const auto expected=composite(original,w,{.25f,-.5f,1.f},want_gate);
      for (int c=0; c<4; ++c) { assert(ub[2+c](a,b) == expected[c]); ++gated_checks; }
    }
    // Independent scalar sentinels, including signed zeros and strict threshold neighbors.
    assert(bits(fd[0](37,200)) == bits(mul(-163.f,from_bits(fields[batch]))));
    if (batch == 0) assert(bits(fd[0](37,200)) == 0x80000000);
    if (batch == 1) assert(bits(fd[0](37,200)) == 0);
    if (batch == 2) assert(fd[0](37,200) == -20.375f);
    if (batch == 4) assert(fd[0](255,0) == 255.f && fd[0](0,255) == -255.f);
    assert(bits(fd[3](0,0)) == (batch==3 || batch==6 || batch==8 || batch==9 || batch==14 || batch==15 ? 0x3f800000u : 0u));
  }
  assert(residual_checks==3145728 && coverage_checks==1048576);
  assert(change_checks==1048576 && merge_checks==1048576 && gated_checks==4194304);
  std::cout << "supplied arithmetic: pixels=1048576; residual_F32_bit_checks=" << residual_checks
            << "; coverage_F32_bit_checks=" << coverage_checks << "; change_U8_checks=" << change_checks
            << "; merge_U8_checks=" << merge_checks << "; gated_composite_U8_checks=" << gated_checks
            << "; bit_differences=0; byte_differences=0; finite_inputs_only=true; batches=16\n";
}

// Inspect the public expression itself so argument checks cover the API's actual stages.
struct ExpArgument : Halide::Internal::IRGraphVisitor {
  Halide::Expr argument;
  int calls=0;
  void visit(const Halide::Internal::Call *op) override {
    if (op->name == "exp_f64") { argument=op->args.at(0); ++calls; }
    Halide::Internal::IRGraphVisitor::visit(op);
  }
};

static void prepared_field(const Halide::Target &target, bool gpu) {
  Buffer<uint8_t> u(W,H,16); Buffer<float> old(W,H,10), input(W,H,3);
  fixtures(u,old);
  Halide::Var x,y;
  ew::Color supplied;
  for (int c=0; c<3; ++c) supplied[c]=input(x,y,c);
  const auto field=ew::prepare_field_nearest_even(supplied);
  std::vector<Halide::Expr> outputs;
  for (int c=0; c<3; ++c) {
    ExpArgument visitor;
    field[c].accept(&visitor);
    if (visitor.calls != 1 || visitor.argument.type() != Halide::Float(64)) {
      std::cerr << "unexpected field exp expression: " << field[c] << '\n';
      throw std::runtime_error("field contract cannot locate F64 exp operand");
    }
    outputs.push_back(Halide::cast<float>(visitor.argument));
    outputs.push_back(field[c]);
  }
  Halide::Func out("eye_whiten_prepared_field");
  out(x,y)=Halide::Tuple(outputs);
  if (gpu) {
    Halide::Var bx,by,tx,ty;
    out.gpu_tile(x,y,bx,by,tx,ty,16,8,Halide::TailStrategy::GuardWithIf);
  }
  const std::array<float,8> fixture_multipliers{0.f,.125f,1.f,1.25f,-.75f,2.f,16.f,256.f};
  std::vector<float> edges{0.f,-0.f,255.f,-255.f,from_bits(0x5f7fffff),-from_bits(0x5f7fffff)};
  for (int e=-149; e<=63; ++e) {
    const float p=std::ldexp(1.f,e);
    for (float v : {std::nextafter(p,0.f),p,std::nextafter(p,std::numeric_limits<float>::infinity())}) {
      edges.push_back(v); edges.push_back(-v);
    }
  }
  size_t checks=0, stage_differences=0, expf_differences=0, double_differences=0;
  size_t host_reference_differences=0, zeros=0, ones=0, subnormals=0;
  uint32_t max_expf_ulp=0, max_double_ulp=0, max_host_ulp=0;
  uint32_t random=0x725ac391;
  for (int batch=0; batch<9; ++batch) {
    for (int yy=0; yy<H; ++yy) for (int xx=0; xx<W; ++xx) for (int c=0; c<3; ++c) {
      if (batch<8) {
        auto d=deltas(u(xx,yy,c),u(xx,yy,4+c),u(xx,yy,7+c),u(xx,yy,13),u(xx,yy,14),u(xx,yy,15));
        // These are supplied fixtures, not an assertion about original degree evaluation/ranges.
        input(xx,yy,c)=mul(d[0],fixture_multipliers[batch]);
      } else {
        random^=random<<13; random^=random>>17; random^=random<<5;
        input(xx,yy,c)=from_bits((random & 0x80000000u) | ((random & 0x7fffffffu) % 0x5f800000u));
      }
    }
    // Distinct lanes exercise symmetric storage without assigning RGB semantics.
    if (batch==8) for (size_t i=0; i<edges.size(); ++i)
      input(int(i/3)%W,int(i/3)/W,int(i%3))=edges[i];
    input.set_host_dirty();
    auto actual=out.realize({W,H},target);
    for (size_t k=0; k<actual.size(); ++k) actual[k].copy_to_host();
    for (int c=0; c<3; ++c) {
      Buffer<float> args=actual[c*2], values=actual[c*2+1];
      for (int yy=0; yy<H; ++yy) for (int xx=0; xx<W; ++xx) {
        const float delta=input(xx,yy,c), square=mul(delta,delta);
        const float argument=mul(mul(square,1.f/256.f),-1.f);
        assert(std::isfinite(delta) && std::isfinite(square) && std::isfinite(argument));
        const float got=values(xx,yy), host_expf=std::expf(argument);
        const float host_double=static_cast<float>(std::exp(static_cast<double>(argument)));
        if (bits(args(xx,yy)) != bits(argument)) {
          std::cerr << "field argument mismatch batch=" << batch << " lane=" << c
                    << " delta_bits=" << bits(delta) << " got=" << bits(args(xx,yy))
                    << " want=" << bits(argument) << '\n';
          throw std::runtime_error("EyeWhiten field pre-exp SSE bit contract failed");
        }
        stage_differences+=bits(args(xx,yy)) != bits(argument);
        assert(std::isfinite(got) && got>=0.f && got<=1.f && !std::signbit(got));
        const auto ulp=[](float a,float b) { return bits(a)>bits(b) ? bits(a)-bits(b) : bits(b)-bits(a); };
        const uint32_t ef=ulp(got,host_expf), ed=ulp(got,host_double), eh=ulp(host_expf,host_double);
        if (ef>1 || ed>1) {
          std::cerr << "field exp accuracy mismatch batch=" << batch << " lane=" << c
                    << " argument_bits=" << bits(argument) << " got=" << bits(got)
                    << " expf=" << bits(host_expf) << " double=" << bits(host_double) << '\n';
          throw std::runtime_error("EyeWhiten field exp library accuracy exceeded 1 ULP");
        }
        max_expf_ulp=std::max(max_expf_ulp,ef); max_double_ulp=std::max(max_double_ulp,ed);
        max_host_ulp=std::max(max_host_ulp,eh);
        expf_differences+=ef!=0; double_differences+=ed!=0; host_reference_differences+=eh!=0;
        zeros+=got==0.f; ones+=got==1.f; subnormals+=std::fpclassify(got)==FP_SUBNORMAL;
        if (delta==0.f) assert(bits(got)==0x3f800000);
        if (std::abs(delta)==255.f) assert(bits(got)==0);
        ++checks;
      }
    }
  }
  assert(checks==size_t(W)*H*3*9 && zeros>0 && ones>0 && subnormals>0);
  std::cout << "prepared field: pixels=" << W*H*9 << "; lanes=" << checks
            << "; argument_F32_bit_checks=" << checks << "; argument_bit_differences=" << stage_differences
            << "; expf_max_ULP=" << max_expf_ulp << "; expf_bit_differences=" << expf_differences
            << "; double_max_ULP=" << max_double_ulp << "; double_bit_differences=" << double_differences
            << "; host_reference_max_ULP=" << max_host_ulp << "; host_reference_bit_differences=" << host_reference_differences
            << "; zeros=" << zeros << "; ones=" << ones << "; subnormals=" << subnormals
            << "; finite_stages_only=true; original_CRT_parity=false\n";
}

static void final_gray_maps(const Halide::Target &target, bool gpu) {
  Halide::Var x,y;
  const auto maps=ew::final_gray_maps(Halide::cast<uint8_t>(x),Halide::cast<uint8_t>(y));
  Halide::Func out("eye_whiten_final_gray_maps");
  out(x,y)=Halide::Tuple(maps[0],maps[1]);
  if (gpu) {
    Halide::Var bx,by,tx,ty;
    out.gpu_tile(x,y,bx,by,tx,ty,16,8,Halide::TailStrategy::GuardWithIf);
  }
  auto actual=out.realize({256,256},target);
  actual[0].copy_to_host(); actual[1].copy_to_host();
  Buffer<uint8_t> support=actual[0], value=actual[1];
  for (int g=0; g<256; ++g) for (int s=0; s<256; ++s) {
    const auto one=_mm_set1_epi8(1), all=_mm_set1_epi8(-1);
    const auto sv=_mm_set1_epi8(static_cast<char>(s)), gv=_mm_set1_epi8(static_cast<char>(g));
    const auto sm=_mm_xor_si128(_mm_cmpeq_epi8(_mm_min_epu8(sv,one),sv),all);
    const auto gm=_mm_xor_si128(_mm_cmpeq_epi8(_mm_min_epu8(gv,one),gv),all);
    assert(support(s,g)==(s>1 ? 255 : 0));
    assert(value(s,g)==(g>1 ? g : 0));
    assert(support(s,g)==(_mm_cvtsi128_si32(sm)&255));
    assert(value(s,g)==(_mm_cvtsi128_si32(_mm_and_si128(gm,gv))&255));
  }
  assert(support(2,2)==255 && value(2,2)==2);
  assert(support(0,128)==0 && value(0,128)==128);
  assert(support(128,1)==255 && value(128,1)==0);
  std::cout << "final gray maps: independent_gray_pairs=65536; U8_checks=131072; "
               "byte_differences=0; original_grayscale_conversion_included=false\n";
}

static void stored_gray_composition(const Halide::Target &target, bool gpu) {
  constexpr int width=65536, height=256;
  Halide::Var x,y;
  // x encodes stored channels 0/2 and y channel 1; no frame color semantics assumed.
  const auto c0=Halide::cast<uint8_t>(x & 255), c1=Halide::cast<uint8_t>(y);
  const auto c2=Halide::cast<uint8_t>(x >> 8);
  const auto gray=pixelmaster::graph::bright_eye::grayscale_u8(c2,c1,c0);
  const auto maps=ew::final_gray_maps(gray,gray);
  Halide::Func out("eye_whiten_stored_gray_composition");
  out(x,y)=Halide::Tuple(gray,maps[0],maps[1]);
  if (gpu) {
    Halide::Var bx,by,tx,ty;
    out.gpu_tile(x,y,bx,by,tx,ty,16,8,Halide::TailStrategy::GuardWithIf);
  }
  auto actual=out.realize({width,height},target);
  for (size_t k=0; k<actual.size(); ++k) actual[k].copy_to_host();
  Buffer<uint8_t> converted=actual[0], support=actual[1], value=actual[2];
  size_t checks=0;
  for (int channel1=0; channel1<height; ++channel1) for (int xx=0; xx<width; ++xx) {
    const int channel0=xx & 255, channel2=xx >> 8;
    const int want=(3735*channel0 + 19235*channel1 + 9798*channel2 + 16384) >> 15;
    // PMADDWD/PADDD/PSRAD mirror the retained byte kernel's fixed-point dot product.
    const auto products=_mm_madd_epi16(_mm_setr_epi16(channel0,channel1,channel2,1,0,0,0,0),
                                     _mm_setr_epi16(3735,19235,9798,16384,0,0,0,0));
    const int dot=_mm_cvtsi128_si32(_mm_srai_epi32(
        _mm_add_epi32(products,_mm_shuffle_epi32(products,_MM_SHUFFLE(1,1,1,1))),15));
    if (dot!=want || converted(xx,channel1)!=want ||
        support(xx,channel1)!=(want>1 ? 255 : 0) || value(xx,channel1)!=(want>1 ? want : 0)) {
      std::cerr << "stored gray mismatch channel0=" << channel0 << " channel1=" << channel1
                << " channel2=" << channel2 << " integer=" << want << " SSE=" << dot
                << " gray=" << int(converted(xx,channel1)) << " support=" << int(support(xx,channel1))
                << " value=" << int(value(xx,channel1)) << '\n';
      throw std::runtime_error("EyeWhiten house grayscale composition contract failed");
    }
    checks+=3;
  }
  const auto sentinel=[&](int channel0,int channel1,int channel2,int gray,int mask,int change) {
    const int xx=channel0+(channel2<<8);
    assert(converted(xx,channel1)==gray && support(xx,channel1)==mask && value(xx,channel1)==change);
  };
  sentinel(255,0,0,29,255,29); sentinel(0,255,0,150,255,150);
  sentinel(0,0,255,76,255,76); sentinel(255,255,255,255,255,255);
  sentinel(0,0,0,0,0,0); sentinel(1,1,1,1,0,0); sentinel(2,2,2,2,255,2);
  sentinel(13,0,0,1,0,0); sentinel(14,0,0,2,255,2);
  sentinel(0,2,0,1,0,0); sentinel(0,3,0,2,255,2);
  sentinel(0,0,5,1,0,0); sentinel(0,0,6,2,255,2);
  assert(checks==50331648);
  std::cout << "stored gray composition: stored_channel_triples=16777216; U8_checks=" << checks
            << "; gray_U8_checks=16777216; support_U8_checks=16777216; change_U8_checks=16777216; "
               "byte_differences=0; integer_and_SSE_references=true; house_grayscale_reused=true; "
               "swap=0; supplied_byte_depth=0; frame_color_semantics_assumed=false\n";
}

int main(int argc, char **argv) {
  const int saved_round = std::fegetround();
  const unsigned saved_mxcsr = _mm_getcsr();
  struct Restore {
    int mode; unsigned mxcsr;
    ~Restore() { std::fesetround(mode); _mm_setcsr(mxcsr); }
  } restore{saved_round,saved_mxcsr};
  try {
    assert(std::fesetround(FE_TONEAREST) == 0);
    // Explicit test environment; the original host's FTZ/DAZ state is unknown.
    _mm_setcsr((_mm_getcsr() & ~(_MM_ROUND_MASK | (1u<<15) | (1u<<6))) | _MM_ROUND_NEAREST);
    assert(std::fegetround() == FE_TONEAREST && (_mm_getcsr() & (_MM_ROUND_MASK | (1u<<15) | (1u<<6))) == _MM_ROUND_NEAREST);
    assert(bits(K) == 0x3b808081);
    const std::string backend = argc == 2 ? argv[1] : "cpu";
    if (argc > 2 || (backend != "cpu" && backend != "cuda" && backend != "opencl"))
      throw std::invalid_argument("usage: pm_eye_whiten_contract [cpu|cuda|opencl]");
    invalid_types();
    auto target = Halide::get_host_target().with_feature(Halide::Target::StrictFloat);
    if (backend == "cuda") {
      target.set_feature(Halide::Target::CUDA);
      target.set_feature(Halide::Target::CUDACapability86);
    } else if (backend == "opencl") {
      target.set_feature(Halide::Target::OpenCL);
      target.set_feature(Halide::Target::CLDoubles);
    }
    std::cout << "target=" << target.to_string() << "; FE_TONEAREST/MXCSR nearest-even asserted\n";
    evaluated_degree(target,backend != "cpu");
    contract(target,backend != "cpu");
    supplied_arithmetic(target,backend != "cpu");
    prepared_field(target,backend != "cpu");
    final_gray_maps(target,backend != "cpu");
    stored_gray_composition(target,backend != "cpu");
    assert(std::fegetround() == FE_TONEAREST && (_mm_getcsr() & _MM_ROUND_MASK) == _MM_ROUND_NEAREST);
    std::cout << backend << " EYE_WHITEN_COMPONENT_CONTRACT_PASS; production_ready=false\n";
    return 0;
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
