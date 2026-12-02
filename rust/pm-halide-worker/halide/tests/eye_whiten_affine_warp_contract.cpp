#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../generator/graph/eye_whiten_affine.h"
#include "../generator/graph/eye_whiten_warp.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace ea = pixelmaster::graph::eye_whiten_affine;
namespace ew = pixelmaster::graph::eye_whiten;
using namespace Halide;
using Matrix = std::array<double, 6>;

static uint32_t bits(float value) {
  uint32_t result;
  std::memcpy(&result, &value, sizeof(result));
  return result;
}
static float from_bits(uint32_t value) {
  float result;
  std::memcpy(&result, &value, sizeof(result));
  return result;
}
static double dmul(double a, double b) { return _mm_cvtsd_f64(_mm_mul_sd(_mm_set_sd(a), _mm_set_sd(b))); }
static double dadd(double a, double b) { return _mm_cvtsd_f64(_mm_add_sd(_mm_set_sd(a), _mm_set_sd(b))); }
static double dsub(double a, double b) { return _mm_cvtsd_f64(_mm_sub_sd(_mm_set_sd(a), _mm_set_sd(b))); }
static double ddiv(double a, double b) { return _mm_cvtsd_f64(_mm_div_sd(_mm_set_sd(a), _mm_set_sd(b))); }
static float fmul(float a, float b) { return _mm_cvtss_f32(_mm_mul_ss(_mm_set_ss(a), _mm_set_ss(b))); }
static float fadd(float a, float b) { return _mm_cvtss_f32(_mm_add_ss(_mm_set_ss(a), _mm_set_ss(b))); }

// Independent opcode-shaped oracle; no production geometry or sampling helpers.
static Matrix reference_inverse(const Matrix &m) {
  const double determinant = dsub(dmul(m[0], m[4]), dmul(m[1], m[3]));
  const double reciprocal = determinant != 0.0 ? ddiv(1.0, determinant) : 0.0;
  Matrix r{dmul(m[4], reciprocal), dmul(m[1], -reciprocal), 0.0,
           dmul(m[3], -reciprocal), dmul(m[0], reciprocal), 0.0};
  r[2] = dsub(dmul(-r[0], m[2]), dmul(r[1], m[5]));
  r[5] = dsub(dmul(-r[3], m[2]), dmul(r[4], m[5]));
  return r;
}
static std::array<int32_t, 2> reference_axis(const Matrix &m, int position, bool column) {
  std::array<int32_t, 2> result{};
  for (int k = 0; k < 2; ++k) {
    const double v = column ? dmul(m[k*3], double(position))
                            : dadd(dmul(m[k*3+1], double(position)), m[k*3+2]);
    result[k] = _mm_cvtsd_si32(_mm_set_sd(dmul(v, 1024.0)));
  }
  return result;
}
static std::array<int, 3> reference_coordinates(const std::array<int32_t, 2> &column,
                                               const std::array<int32_t, 2> &row) {
  const auto a = _mm_set_epi32(0, 0, column[1], column[0]);
  const auto b = _mm_set_epi32(0, 0, row[1], row[0]);
  const auto sum = _mm_add_epi32(_mm_add_epi32(a, b), _mm_set1_epi32(16));
  const auto integer = _mm_packs_epi32(_mm_srai_epi32(sum, 10), _mm_setzero_si128());
  const auto phase = _mm_and_si128(_mm_srli_epi32(sum, 5), _mm_set1_epi32(31));
  return {int(int16_t(_mm_extract_epi16(integer, 0))), int(int16_t(_mm_extract_epi16(integer, 1))),
          (_mm_cvtsi128_si32(phase) & 31) | ((_mm_cvtsi128_si32(_mm_srli_si128(phase, 4)) & 31) << 5)};
}
static std::array<float, 4> reference_weights(int phase) {
  const float x = fmul(float(phase & 31), 1.f/32.f);
  const float y = fmul(float(phase >> 5), 1.f/32.f);
  return {fmul(fadd(1.f, -y), fadd(1.f, -x)), fmul(fadd(1.f, -y), x),
          fmul(y, fadd(1.f, -x)), fmul(y, x)};
}
static int reference_byte(const std::array<int, 4> &pixels, int phase) {
  const auto weights = reference_weights(phase);
  std::array<int, 4> integers{};
  int sum = 0;
  for (int k = 0; k < 4; ++k) {
    integers[k] = std::clamp(_mm_cvtss_si32(_mm_set_ss(fmul(weights[k], 32768.f))), -32768, 32767);
    sum += integers[k];
  }
  if (sum != 32768) {
    assert(phase == 0 && sum == 32767);
    ++integers[3];
  }
  int value = 16384;
  for (int k = 0; k < 4; ++k) value += pixels[k] * integers[k];
  return std::clamp(value >> 15, 0, 255);
}
static float reference_float(const std::array<float, 4> &pixels, int phase) {
  const auto weights = reference_weights(phase);
  std::array<float, 4> product{};
  for (int k = 0; k < 4; ++k) product[k] = fmul(pixels[k], weights[k]);
  return fadd(product[3], fadd(product[2], fadd(product[0], product[1])));
}
static float reference_coverage(float value) {
  return _mm_comigt_ss(_mm_set_ss(value), _mm_set_ss(from_bits(0x3f7fbe77))) ? 1.f : 0.f;
}
static void oracle_self_checks() {
  assert(bits(from_bits(0x3f7fbe77)) == 0x3f7fbe77);
  assert(reference_byte({10, 20, 30, 40}, 528) == 25);
  assert(bits(reference_float({0.f, 1.f, 2.f, 3.f}, 528)) == bits(1.5f));
  assert(reference_coordinates({0, 0}, {-16, 16}) == (std::array<int, 3>{0, 0, 32}));
  const auto singular = reference_inverse({1, 2, 3, 2, 4, 5});
  assert(reference_axis(singular, 7, true) == (std::array<int32_t, 2>{0, 0}));
  assert(reference_coverage(1023.f/1024.f) == 1.f);
  assert(reference_coverage(1022.f/1024.f) == 0.f);
}
static std::vector<Matrix> matrices(int width, int height) {
  std::vector<Matrix> result{
      {1,0,0,0,1,0}, {1,0,2,0,1,-3}, {2,0,0,0,2,0}, {.5,0,0,0,.5,0},
      {0,-1,double(width-1),1,0,0}, {1,.25,-.5,-.125,1,.75}, {1,2,3,2,4,5},
      {1,0,1./64,0,1,-1./64}, {1,0,-1./64,0,1,1./64},
      {1,0,1./2048,0,1,-1./2048}, {1,0,3./2048,0,1,-3./2048},
      {1,0,5./2048,0,1,-5./2048},
      {1,0,1./32,0,1,1./32}, {1,0,-1./32,0,1,-1./32},
      {1,0,double(1-width),0,1,double(1-height)},
      {1,0,double(1-width)-1./32,0,1,double(1-height)-1./32},
      {1,0,double(width),0,1,double(height)}, {-1,0,double(width-1),0,-1,double(height-1)},
      {double(1.037f),double(-.219f),double(.613f),double(.173f),double(.947f),double(-.317f)},
      {double(.721f),double(.433f),double(-1.119f),double(-.311f),double(1.273f),double(.837f)}};
  std::mt19937 random(0x5632a19);
  for (int k = 0; k < 12; ++k) {
    auto fraction = [&] { return double(int(random()%20001)-10000)/10003.0; };
    result.push_back({1.2+fraction()*.3, fraction()*.4, fraction()*width,
                      fraction()*.4, .9+fraction()*.25, fraction()*height});
  }
  assert(result.size() == 32);
  return result;
}
struct Counts {
  size_t matrices = 0, axes = 0, coordinates = 0, bytes = 0, floats = 0, coverage = 0;
  size_t accepted = 0, rejected = 0, fractional_border = 0, full_border = 0;
  std::array<bool, 1024> phases{};
};
static void require(bool condition, const char *what, int profile, size_t matrix, int x, int y, int c = -1) {
  if (!condition) {
    std::cerr << what << " profile=" << profile << " matrix=" << matrix << " xy=" << x << ',' << y << " c=" << c << '\n';
    throw std::runtime_error("affine/sampling composition differs from independent oracle");
  }
}
static void contract(const Target &target, const std::string &backend, int profile,
                     int width, int height, int out_width, int out_height, Counts &count) {
  Buffer<uint8_t> bytes(width, height, 3);
  Buffer<float> field(width, height, 4);
  for (int c = 0; c < 4; ++c) for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
    const int n = x*73+y*173+c*239;
    if (c < 3) bytes(x,y,c) = uint8_t(n+31);
    field(x,y,c) = c == 3 ? 1.f : fmul(float((n*139+7)%65537)/65536.f, .9997f);
    assert(std::isfinite(field(x,y,c)) && field(x,y,c) >= 0.f && field(x,y,c) <= 1.f);
  }
  bytes.set_host_dirty(); field.set_host_dirty();
  ImageParam columns(Int(32), 2), rows(Int(32), 2);
  Var x, y, c;
  Func source_byte, source_field, out("eye_whiten_affine_warp_composition");
  source_byte(x,y,c) = bytes(x,y,c);
  source_field(x,y,c) = field(x,y,c);
  const auto map = ea::coordinates(columns(x,0), columns(x,1), rows(y,0), rows(y,1));
  std::vector<Expr> values;
  for (int k = 0; k < 3; ++k)
    values.push_back(ew::linear_zero_border(source_byte, map[0], map[1], map[2], Expr(k), width, height, 3));
  for (int k = 0; k < 4; ++k)
    values.push_back(ew::linear_zero_border(source_field, map[0], map[1], map[2], Expr(k), width, height, 4));
  values.push_back(ew::coverage(values[6]));
  values.insert(values.end(), map.begin(), map.end());
  out(x,y) = Tuple(values);
  if (backend != "cpu") {
    Var bx, by, tx, ty;
    out.gpu_tile(x,y,bx,by,tx,ty,16,8,TailStrategy::GuardWithIf);
  }
  Pipeline pipeline(out);
  if (profile == 3) {
    const char *emit = std::getenv("EYE_AFFINE_WARP_EMIT");
    if (emit) pipeline.compile_to({{backend == "cpu" ? OutputFileType::llvm_assembly : OutputFileType::device_code, emit}},
                                 pipeline.infer_arguments(), "eye_affine_warp", target);
  }
  const auto fixtures = matrices(width, height);
  for (size_t index = 0; index < fixtures.size(); ++index) {
    const auto inverse = reference_inverse(fixtures[index]);
    std::vector<std::array<int32_t, 2>> expected_columns(out_width), expected_rows(out_height);
    const auto axes = ea::prepare_nearest_even(fixtures[index], out_width, out_height);
    for (int xx = 0; xx < out_width; ++xx) {
      expected_columns[xx] = reference_axis(inverse, xx, true);
      for (int k = 0; k < 2; ++k) {
        require(axes[0](xx,k) == expected_columns[xx][k], "axis column", profile, index, xx, 0, k);
        ++count.axes;
      }
    }
    for (int yy = 0; yy < out_height; ++yy) {
      expected_rows[yy] = reference_axis(inverse, yy, false);
      for (int k = 0; k < 2; ++k) {
        require(axes[1](yy,k) == expected_rows[yy][k], "axis row", profile, index, 0, yy, k);
        ++count.axes;
      }
    }
    columns.set(axes[0]); rows.set(axes[1]);
    auto result = pipeline.realize({out_width, out_height}, target);
    for (size_t k = 0; k < result.size(); ++k) result[k].copy_to_host();
    std::array<Buffer<uint8_t>, 3> got_byte{result[0], result[1], result[2]};
    std::array<Buffer<float>, 4> got_field{result[3], result[4], result[5], result[6]};
    Buffer<float> got_coverage = result[7];
    Buffer<int16_t> got_x = result[8], got_y = result[9];
    Buffer<uint16_t> got_phase = result[10];
    for (int yy = 0; yy < out_height; ++yy) for (int xx = 0; xx < out_width; ++xx) {
      const auto expected = reference_coordinates(expected_columns[xx], expected_rows[yy]);
      require(got_x(xx,yy) == expected[0] && got_y(xx,yy) == expected[1] && got_phase(xx,yy) == expected[2],
              "coordinates", profile, index, xx, yy);
      count.coordinates += 3; count.phases[expected[2]] = true;
      float coverage = 0.f;
      for (int cc = 0; cc < 4; ++cc) {
        std::array<int, 4> byte_pixels{};
        std::array<float, 4> field_pixels{};
        for (int k = 0; k < 4; ++k) {
          const int sx = expected[0]+(k&1), sy = expected[1]+(k>>1);
          if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
            if (cc < 3) byte_pixels[k] = bytes(sx,sy,cc);
            field_pixels[k] = field(sx,sy,cc);
          }
        }
        if (cc < 3) {
          require(got_byte[cc](xx,yy) == reference_byte(byte_pixels, expected[2]), "U8", profile, index, xx, yy, cc);
          ++count.bytes;
        }
        const float want = reference_float(field_pixels, expected[2]);
        require(bits(got_field[cc](xx,yy)) == bits(want), "F32 bits", profile, index, xx, yy, cc);
        ++count.floats;
        if (cc == 3) coverage = want;
      }
      const float gate = reference_coverage(coverage);
      require(bits(got_coverage(xx,yy)) == bits(gate), "coverage bits", profile, index, xx, yy);
      ++count.coverage;
      if (gate == 1.f) ++count.accepted; else ++count.rejected;
      if (coverage > 0.f && coverage < 1.f) { assert(coverage <= 31.f/32.f); ++count.fractional_border; }
      if (coverage == 0.f) ++count.full_border;
      if (index == 0) {
        const float identity_gate = xx < width && yy < height ? 1.f : 0.f;
        require(gate == identity_gate, "identity border", profile, index, xx, yy);
      }
    }
    ++count.matrices;
  }
  std::cout << "profile=" << profile << " source=" << width << 'x' << height << " byte_C3 field_C4_constant1"
            << " output=" << out_width << 'x' << out_height << " forward_matrices=32 PASS\n";
}
static void coverage_gate_witnesses(const Target &target, const std::string &backend) {
  // These threshold neighbors cannot arise at a rectangular constant-one source border.
  Buffer<float> input(7);
  input(0) = 1023.f/1024.f; input(1) = 1022.f/1024.f;
  input(2) = from_bits(0x3f7fbe76); input(3) = from_bits(0x3f7fbe77); input(4) = from_bits(0x3f7fbe78);
  input(5) = 0.f; input(6) = 1.f;
  Var x; Func out;
  out(x) = ew::coverage(input(x));
  if (backend != "cpu") { Var b, t; out.gpu_tile(x,b,t,32,TailStrategy::GuardWithIf); }
  Buffer<float> result = out.realize({7}, target); result.copy_to_host();
  for (int k = 0; k < 7; ++k) assert(bits(result(k)) == bits(reference_coverage(input(k))));
  assert(result(0) == 1.f && result(1) == 0.f && result(3) == 0.f);
  std::cout << "coverage_gate_only_witnesses=7 threshold_bits=0x3f7fbe77 1023/1024=pass 1022/1024=fail PASS\n";
}
int main(int argc, char **argv) {
  const int saved_round = std::fegetround(); const unsigned saved_csr = _mm_getcsr();
  struct Restore { int round; unsigned csr; ~Restore() { std::fesetround(round); _mm_setcsr(csr); } } restore{saved_round, saved_csr};
  try {
    const std::string backend = argc == 2 ? argv[1] : "cpu";
    if (argc > 2 || (backend != "cpu" && backend != "cuda" && backend != "opencl"))
      throw std::invalid_argument("usage: eye_whiten_affine_warp_contract [cpu|cuda|opencl]");
    assert(std::fesetround(FE_TONEAREST) == 0);
    _mm_setcsr((_mm_getcsr() & ~(_MM_ROUND_MASK | (1u<<15) | (1u<<6))) | _MM_ROUND_NEAREST);
    auto target = get_host_target().with_feature(Target::StrictFloat);
    if (backend == "cuda") { target.set_feature(Target::CUDA); target.set_feature(Target::CUDACapability86); }
    if (backend == "opencl") { target.set_feature(Target::OpenCL); target.set_feature(Target::CLDoubles); }
    std::cout << "target=" << target.to_string() << "; FE_TONEAREST; FTZ/DAZ disabled\n";
    oracle_self_checks();
    Counts count;
    const std::array<std::array<int, 4>, 5> profiles{{{1,1,7,5}, {1,5,9,7}, {7,1,11,5}, {7,5,13,9}, {5,9,11,13}}};
    for (size_t k = 0; k < profiles.size(); ++k) {
      const auto &p = profiles[k];
      contract(target, backend, int(k), p[0], p[1], p[2], p[3], count);
    }
    coverage_gate_witnesses(target, backend);
    assert(count.accepted && count.rejected && count.fractional_border && count.full_border);
    assert(std::fegetround() == FE_TONEAREST &&
           (_mm_getcsr() & (_MM_ROUND_MASK | (1u<<15) | (1u<<6))) == _MM_ROUND_NEAREST);
    std::cout << "metrics matrices=" << count.matrices << " axis_int32=" << count.axes << " packed_coordinates=" << count.coordinates
              << " U8_exact=" << count.bytes << " F32_bit_exact=" << count.floats << " coverage_bit_exact=" << count.coverage
              << " accepted=" << count.accepted << " rejected=" << count.rejected << " fractional_border=" << count.fractional_border
              << " zero_border=" << count.full_border << " phases_seen=" << std::count(count.phases.begin(), count.phases.end(), true) << '\n';
    std::cout << backend << " EYE_WHITEN_AFFINE_WARP_CONTRACT_PASS; differences=0; original_executed=false;"
              << " source_positions_certified=false; production_ready=false\n";
  } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
