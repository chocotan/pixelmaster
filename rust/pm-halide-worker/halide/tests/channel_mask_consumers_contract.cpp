#include "../generator/graph/channel_mask_consumers.h"
#include <algorithm>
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
namespace cm = pixelmaster::graph::channel_mask_consumers;
using Color = std::array<float, 4>;
constexpr int N = 4129, BOUNDARIES = 33;
constexpr float TOL = 5e-5f;
static const float INF = std::numeric_limits<float>::infinity();
static const float NaNval = std::numeric_limits<float>::quiet_NaN();
static const uint32_t ZERO = 0x00000000u, ONE = 0x3f800000u;

static void need(bool b, const std::string &s) { if (!b) throw std::runtime_error(s); }
static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float frombits(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static void near(float a, float b, const std::string &label) {
  if (std::isnan(b)) { need(std::isnan(a), label + " expected NaN"); return; }
  if (std::isinf(b)) { need(bits(a) == bits(b), label + " expected signed Inf"); return; }
  need(std::isfinite(a) && std::fabs(a - b) <= TOL,
       label + " actual=" + std::to_string(a) + " expected=" + std::to_string(b));
}

struct F32 { // Independent volatile F32 shader arithmetic.
  bool valid = true;
  float use(float v) { valid = valid && std::isfinite(v); return v; }
  float add(float a, float b) { volatile float r = a + b; return use(r); }
  float sub(float a, float b) { volatile float r = a - b; return use(r); }
  float mul(float a, float b) { volatile float r = a * b; return use(r); }
  float clamp(float a, float lo, float hi) { return use(std::min(std::max(a, lo), hi)); }
};
struct Oracle { Color rgba; bool valid; };

using SmartRow = std::array<float, 10>; // uv2, src4, mask4
using CheckRow = std::array<float, 11>; // uv2, cur4, last4, uMax
using WaterRow = std::array<float, 13>; // waterUV2, maskUV2, water4, skin4, control
struct RouteRow { std::array<uint32_t, 4> src, dst; };
constexpr int SRC = 2, MSK = 6, CUR = 2, LAST = 6, UMAX = 10;
constexpr int WUV = 0, MUV = 2, WATER = 4, SKIN = 8, CONTROL = 12;
// Export-schema format 2 per-row "used" flags (see write_schema).
enum : uint32_t { USE_UV = 1u, USE_SOURCE = 2u, USE_MASK = 4u, USE_CURRENT = 8u,
                  USE_LAST = 16u, USE_UMAX = 32u, USE_WATER = 64u, USE_SKIN = 128u,
                  USE_CONTROL = 256u, USE_WRITES = 512u };

static std::vector<SmartRow> smart_rows() {
  std::mt19937 gen(119); std::uniform_real_distribution<float> unit(0.f, 1.f);
  std::vector<SmartRow> all(N);
  for (int n = 0; n < N; ++n) {
    SmartRow &r = all[n];
    r = SmartRow{0.f, 0.f, .25f, .5f, .75f, 1.f, .5f, .25f, .75f, 1.f};
    if (n >= BOUNDARIES) {
      r[0] = unit(gen) * 4.f - 2.f; r[1] = unit(gen) * 4.f - 2.f;
      for (int k = SRC; k < SRC + 4; ++k) r[k] = unit(gen) * 1.5f - .25f;
      for (int k = MSK; k < MSK + 4; ++k) r[k] = unit(gen) * 1.5f - .25f;
      if (n % 23 == 0) r[4] = INF;
      if (n % 29 == 0) r[8] = INF;
      if (n % 31 == 0) r[9] = INF;
      continue;
    }
    switch (n) {
      case 0: r = SmartRow{0,0,0,0,0,0,0,0,0,0}; break;
      case 1: r = SmartRow{0,0,1,0,0,0,1,0,0,0}; break;
      case 2: r = SmartRow{0,0,-0.f,0,0,0,-0.f,0,0,0}; break;
      case 3: r[2] = INF; r[3] = r[4] = r[5] = INF; r[7] = r[8] = r[9] = INF; break;
      case 4: r[6] = INF; r[3] = r[4] = r[5] = INF; r[8] = r[9] = INF; break;
      case 5: r[2] = INF; r[6] = .5f; break;
      case 6: r[2] = .5f; r[6] = INF; break;
      case 7: r[2] = INF; r[6] = INF; break;
      case 8: r[0] = INF; break;
      case 9: r[1] = -INF; break;
      case 10: r[2] = NaNval; r[6] = NaNval; break;
      case 11: r[2] = 1e38f; r[6] = 1e38f; break;
      case 12: r[2] = -1e38f; r[6] = 1e38f; break;
      case 13: r[2] = INF; r[6] = 1.f; break;
      case 14: r[2] = 1.f; r[6] = INF; break;
      case 15: r[2] = -INF; r[6] = INF; break;
      case 16: r[2] = 0.f; r[6] = -0.f; break;
      case 17: r[2] = 1.5f; r[6] = 2.f; break;
      case 18: r[2] = -2.f; r[6] = .5f; break;
      case 19: r[2] = INF; r[6] = .5f; r[4] = INF; break;
      case 20: r[6] = INF; r[8] = INF; r[9] = INF; break;
      case 21: r[2] = -0.f; r[6] = 0.f; break;
      case 22: r[2] = 1e-45f; r[6] = 1e-45f; break;
      case 23: r[0] = 2.f; r[1] = -2.f; break;
      case 24: r[2] = .9999999f; r[6] = .0000001f; break;
      case 25: r[2] = 3.f; r[6] = 3.f; break;
      case 26: r[2] = -3.f; r[6] = 3.f; break;
      case 27: r[3] = INF; r[4] = -INF; r[5] = NaNval; r[7] = NaNval; break;
      case 28: r[2] = 1e-38f; r[6] = 1e-38f; break;
      case 29: r[2] = -1e-38f; r[6] = 1e-38f; break;
      case 30: r[2] = 1e20f; r[6] = 1e20f; break;
      case 31: r[2] = -1e20f; r[6] = -1e20f; break;
      case 32: r[2] = 1.f; r[6] = 1.f; r[4] = INF; r[8] = -INF; break;
    }
  }
  return all;
}

static std::vector<CheckRow> check_rows() {
  std::mt19937 gen(219); std::uniform_real_distribution<float> unit(0.f, 1.f);
  std::vector<CheckRow> all(N);
  for (int n = 0; n < N; ++n) {
    CheckRow &r = all[n];
    r = CheckRow{0.f, 0.f, .25f, .5f, .75f, 1.f, .5f, .25f, .75f, 1.f, .5f};
    if (n >= BOUNDARIES) {
      r[0] = unit(gen) * 4.f - 2.f; r[1] = unit(gen) * 4.f - 2.f;
      for (int k = CUR; k < UMAX; ++k) r[k] = unit(gen) * 2.f - .5f;
      r[UMAX] = unit(gen) * 2.f;
      if (n % 23 == 0) r[4] = INF;
      if (n % 29 == 0) r[8] = INF;
      continue;
    }
    switch (n) {
      case 0: r[UMAX] = 0.f; break;
      case 1: r[UMAX] = -0.f; break;
      case 2: r[UMAX] = 1.f; break;
      case 3: r[UMAX] = -1.f; break;
      case 4: r[UMAX] = INF; break;
      case 5: r[UMAX] = -INF; break;
      case 6: r[UMAX] = NaNval; break;
      case 7: r[CUR] = INF; break;
      case 8: r[CUR] = -INF; break;
      case 9: r[LAST] = INF; break;
      case 10: r[LAST] = -INF; break;
      case 11: r[CUR] = NaNval; r[LAST] = NaNval; break;
      case 12: r[LAST] = -1.f; r[UMAX] = .5f; break;
      case 13: r[CUR] = 1e38f; r[LAST] = 1e38f; r[UMAX] = 1e38f; break;
      case 14: r[CUR] = 2.f; r[LAST] = -2.f; r[UMAX] = .25f; break;
      case 15: r[CUR] = -2.f; r[LAST] = 2.f; r[UMAX] = .25f; break;
      case 16: r[CUR] = 0.f; r[LAST] = 0.f; r[UMAX] = 0.f; break;
      case 17: r[CUR] = -0.f; r[LAST] = -0.f; r[UMAX] = -0.f; break;
      case 18: r[CUR] = 1.f; r[4] = INF; r[3] = NaNval; r[5] = -INF; break;
      case 19: r[LAST] = 1.f; r[8] = INF; r[7] = NaNval; r[9] = -INF; break;
      case 20: r[0] = INF; break;
      case 21: r[1] = -INF; break;
      case 22: r[UMAX] = std::nextafter(0.f, -1.f); break;
      case 23: r[UMAX] = std::nextafter(0.f, 1.f); break;
      case 24: r[CUR] = INF; r[4] = INF; r[LAST] = 1.f; r[UMAX] = 0.f; break;
      case 25: r[CUR] = 1.f; r[LAST] = -INF; r[UMAX] = 0.f; break;
      case 26: r[CUR] = 1.f; r[LAST] = 1.f; r[UMAX] = 0.f; break;
      case 27: r[CUR] = .5f; r[LAST] = .5f; r[UMAX] = 2.f; break;
      case 28: r[CUR] = .5f; r[LAST] = .5f; r[UMAX] = .5f; break;
      case 29: r[CUR] = 1e-45f; r[LAST] = 0.f; r[UMAX] = 1e-45f; break;
      case 30: r[CUR] = 3.f; r[LAST] = 3.f; r[UMAX] = 1.f; break;
      case 31: r[CUR] = -3.f; r[LAST] = 3.f; r[UMAX] = 1.f; break;
      case 32: r[CUR] = 1.f; r[LAST] = 1.f; r[UMAX] = 1.f; r[4] = INF; r[8] = INF; break;
    }
  }
  return all;
}

static std::vector<WaterRow> water_rows() {
  std::mt19937 gen(319); std::uniform_real_distribution<float> unit(0.f, 1.f);
  std::vector<WaterRow> all(N);
  for (int n = 0; n < N; ++n) {
    WaterRow &r = all[n];
    r = WaterRow{0.f, 0.f, 1.f, 1.f, .25f, .5f, .75f, 1.f, .5f, .25f, .75f, 1.f, 1.f};
    if (n >= BOUNDARIES) {
      r[WUV] = unit(gen) * 4.f - 2.f; r[WUV + 1] = unit(gen) * 4.f - 2.f;
      r[MUV] = unit(gen) * 4.f - 2.f; r[MUV + 1] = unit(gen) * 4.f - 2.f;
      for (int k = WATER; k < WATER + 4; ++k) r[k] = unit(gen) * 4.f - 1.f;
      for (int k = SKIN; k < SKIN + 4; ++k) r[k] = unit(gen) * 2.f - .5f;
      r[CONTROL] = unit(gen) * 2.5f - .5f;
      if (n % 23 == 0) r[SKIN + 2] = INF;
      if (n % 29 == 0) r[SKIN + 3] = -INF;
      continue;
    }
    switch (n) {
      case 0: r[CONTROL] = 0.f; break;
      case 1: r[CONTROL] = 1.f; break;
      case 2: r[CONTROL] = 2.f; break;
      case 3: r[CONTROL] = -1.f; break;
      case 4: r[CONTROL] = -0.f; break;
      case 5: r[WATER + 3] = INF; r[CONTROL] = 0.f; break;
      case 6: r[WATER + 3] = INF; r[CONTROL] = 1.f; break;
      case 7: r[WATER + 3] = NaNval; break;
      case 8: r[WATER] = INF; break;
      case 9: r[WATER + 1] = -INF; break;
      case 10: r[WATER + 2] = NaNval; break;
      case 11: r[SKIN] = 1.f; r[WATER + 3] = 1.f; r[CONTROL] = 5.f; break;
      case 12: r[SKIN] = 0.f; r[WATER + 3] = 0.f; break;
      case 13: r[SKIN] = -1.f; r[WATER + 3] = .5f; break;
      case 14: r[SKIN] = 2.f; r[WATER + 3] = .5f; break;
      case 15: r[SKIN] = INF; break;
      case 16: r[SKIN] = NaNval; break;
      case 17: r[SKIN + 1] = INF; r[SKIN + 2] = NaNval; r[SKIN + 3] = -INF; break;
      case 18: r[WATER + 3] = 1e38f; r[SKIN] = -1.f; r[CONTROL] = 1e38f; break;
      case 19: r[WATER + 1] = -0.f; r[WATER + 2] = 0.f; break;
      case 20: r[WUV] = -2.f; r[MUV] = 2.f; break;
      case 21: r[0] = INF; r[MUV] = 0.f; break;
      case 22: r[2] = -INF; r[WUV] = 0.f; break;
      case 23: r[CONTROL] = 1e38f; r[WATER + 3] = 1e38f; r[SKIN] = 0.f; break;
      case 24: r[CONTROL] = -1e38f; r[WATER + 3] = -0.f; break;
      case 25: r[WATER + 3] = -0.f; r[SKIN] = 2.f; r[CONTROL] = -1.f; break;
      case 26: r[SKIN] = std::nextafter(1.f, 0.f); break;
      case 27: r[SKIN] = std::nextafter(1.f, 2.f); break;
      case 28: r[WATER] = 1e20f; r[WATER + 1] = -1e20f; r[WATER + 2] = 1e-20f; break;
      case 29: r[WATER + 3] = 1e-45f; r[CONTROL] = 1e38f; break;
      case 30: r[SKIN] = 0.f; r[WATER + 3] = INF; r[CONTROL] = 0.f; break;
      case 31: r[SKIN + 1] = INF; r[SKIN + 3] = NaNval; r[WATER + 3] = .5f; break;
      case 32: r[WATER] = -0.f; r[WATER + 1] = 0.f; r[WATER + 2] = -0.f; r[WATER + 3] = 1.f; break;
    }
  }
  return all;
}

static std::vector<RouteRow> route_rows(int length) {
  const uint32_t p[8] = {0x00000000u, 0x80000000u, 0x3f800000u, 0x7f800000u,
                         0xff800000u, 0x7fc00001u, 0x3f000001u, 0x00000001u};
  std::vector<RouteRow> all(length);
  for (int n = 0; n < length; ++n)
    for (int k = 0; k < 4; ++k) {
      all[n].src[k] = p[(n + k) % 8];
      all[n].dst[k] = p[(n * 3 + k + 2) % 8];
    }
  all[0].src = {0x7fc00001u, 0x7f800001u, 0x80000000u, 0x00000001u};
  all[0].dst = {0x3f800000u, 0x7fc00002u, 0xff800001u, 0x00000000u};
  return all;
}

static std::vector<SmartRow> smart_probe_rows() {
  const float big = std::numeric_limits<float>::max();
  std::vector<SmartRow> all(8);
  for (auto &r : all) r = SmartRow{0.f, 0.f, .25f, .5f, .75f, 1.f, .5f, .25f, .75f, 1.f};
  all[0][SRC] = big; all[0][MSK] = big;      // kind1 + overflow, kind0 finite
  all[1][SRC] = big; all[1][MSK] = -big;     // kind2 difference overflow
  all[2][SRC] = INF; all[2][MSK] = .5f;      // unused source Inf
  all[3][SRC] = .5f; all[3][MSK] = INF;      // selected mask Inf
  all[4][SRC] = NaNval; all[4][MSK] = .5f;   // ignored numeric RGBA
  all[5][SRC] = .5f; all[5][MSK] = NaNval;
  all[6][SRC] = -0.f; all[6][MSK] = 0.f;
  all[7][SRC] = 1.f; all[7][MSK] = 1.f;
  return all;
}

static std::vector<CheckRow> check_probe_rows() {
  std::vector<CheckRow> all(8);
  for (auto &r : all) r = CheckRow{0.f, 0.f, .25f, .5f, .75f, 1.f, .5f, .25f, .75f, 1.f, .5f};
  all[0][UMAX] = .5f; // explicit witness: clamp(.25, 0, max(.5, .5)) = .25
  all[1][UMAX] = 0.f;
  all[2][UMAX] = 1e38f;
  all[3][UMAX] = std::nextafter(0.f, 1.f);
  all[4][CUR] = 1.f; all[4][LAST] = -1.f; all[4][UMAX] = 0.f;
  all[5][CUR] = -1.f; all[5][LAST] = 2.f; all[5][UMAX] = .25f;
  all[6][CUR] = INF; all[6][UMAX] = .5f;     // selected Inf invalidates
  all[7][LAST] = -INF; all[7][UMAX] = .5f;   // finite upper through uMax
  return all;
}

static std::array<uint32_t, 4> route_bits(bool two, unsigned sm, unsigned dm,
                                          const std::array<uint32_t, 4> &s,
                                          const std::array<uint32_t, 4> &d) {
  auto out = d;
  if (two) {
    if (sm & 1u) {
      if (dm & 1u) { out[0] = s[0]; out[1] = s[1]; }
      if (dm & 4u) { out[2] = s[0]; out[3] = s[1]; }
    } else if (sm & 4u) {
      if (dm & 1u) { out[0] = s[2]; out[1] = s[3]; }
      if (dm & 4u) { out[2] = s[2]; out[3] = s[3]; }
    }
  } else {
    uint32_t v = (sm & 1u) ? s[0] : (sm & 2u) ? s[1] : (sm & 4u) ? s[2] : (sm & 8u) ? s[3] : 0u;
    if (dm & 1u) out[0] = v;
    if (dm & 2u) out[1] = v;
    if (dm & 4u) out[2] = v;
    if (dm & 8u) out[3] = v;
  }
  return out;
}

static Color route_literal(bool two, unsigned sm, unsigned dm, const Color &s, const Color &d) {
  Color out = d;
  if (two) {
    if (sm & 1u) {
      if (dm & 1u) { out[0] = s[0]; out[1] = s[1]; }
      if (dm & 4u) { out[2] = s[0]; out[3] = s[1]; }
    } else if (sm & 4u) {
      if (dm & 1u) { out[0] = s[2]; out[1] = s[3]; }
      if (dm & 4u) { out[2] = s[2]; out[3] = s[3]; }
    }
  } else {
    float v = (sm & 1u) ? s[0] : (sm & 2u) ? s[1] : (sm & 4u) ? s[2] : (sm & 8u) ? s[3] : 0.f;
    if (dm & 1u) out[0] = v;
    if (dm & 2u) out[1] = v;
    if (dm & 4u) out[2] = v;
    if (dm & 8u) out[3] = v;
  }
  return out;
}

static Oracle smart_oracle(int kind, const SmartRow &r) {
  F32 f; f.use(r[0]); f.use(r[1]);
  if (kind == 0) { f.use(r[MSK]); return {{f.clamp(r[MSK], 0.f, 1.f), 0.f, 0.f, 1.f}, f.valid}; }
  if (kind == 1 || kind == 2) {
    f.use(r[SRC]); f.use(r[MSK]);
    float v = kind == 1 ? f.add(r[SRC], r[MSK]) : f.sub(r[SRC], r[MSK]);
    return {{f.clamp(v, 0.f, 1.f), 0.f, 0.f, 1.f}, f.valid};
  }
  return {{0.f, 0.f, 0.f, 1.f}, f.valid};
}

static Oracle check_oracle(const CheckRow &r) {
  F32 f; f.use(r[0]); f.use(r[1]);
  float umax = f.use(r[UMAX]);
  bool domain = std::isfinite(r[UMAX]) && r[UMAX] >= 0.f;
  float cur = f.use(r[CUR]), last = f.use(r[LAST]);
  return {{f.clamp(cur, 0.f, std::max(last, umax)), 0.f, 0.f, 1.f}, f.valid && domain};
}

static Oracle water_oracle(const WaterRow &r) {
  F32 f; f.use(r[WUV]); f.use(r[WUV + 1]); f.use(r[MUV]); f.use(r[MUV + 1]);
  for (int k = WATER; k < WATER + 4; ++k) f.use(r[k]);
  float skin_r = f.use(r[SKIN]), control = f.use(r[CONTROL]);
  float first = f.mul(r[WATER + 3], f.sub(1.f, skin_r));
  return {{r[WATER], r[WATER + 1], r[WATER + 2], f.mul(first, control)}, f.valid};
}

static void schedule(Func &f, Var x, const Target &target) {
  if (target.has_gpu_feature()) { Var xo, xi; f.gpu_tile(x, xo, xi, 64, TailStrategy::GuardWithIf); }
  else f.vectorize(x, 8, TailStrategy::GuardWithIf);
}

static void dump(const std::string &dir, const std::string &tag, const Buffer<float> &a,
                 int length, int cols) {
  if (dir.empty()) return;
  std::string path = dir + "/" + tag + ".u32";
  std::ofstream binary(path, std::ios::binary);
  need(bool(binary), "cannot export backend data");
  for (int k = 0; k < cols; ++k) for (int n = 0; n < length; ++n) {
    uint32_t b = bits(a(n, k)); binary.write(reinterpret_cast<const char *>(&b), 4);
  }
  binary.close();
  need(!binary.fail(), "cannot close backend export");
  need(std::filesystem::file_size(path) == std::size_t(length) * std::size_t(cols) * 4u,
       tag + " actual export byte length");
}

// Format 2: the actual buffer is column-major raw bits; the oracle is a row-major
// fixed-width record of independently derived expectations for every row.
template <size_t W>
static void write_oracle(const std::string &dir, const std::string &tag,
                         const std::vector<std::array<uint32_t, W>> &rows) {
  if (dir.empty()) return;
  std::string path = dir + "/" + tag + ".oracle.u32";
  std::ofstream binary(path, std::ios::binary);
  need(bool(binary), "cannot export oracle data");
  for (const auto &row : rows)
    binary.write(reinterpret_cast<const char *>(row.data()), std::streamsize(4 * W));
  binary.close();
  need(!binary.fail(), tag + " oracle export close");
  need(std::filesystem::file_size(path) == rows.size() * 4u * W,
       tag + " oracle export byte length");
}

static void write_schema(const std::string &dir) {
  if (dir.empty()) return;
  const std::string text = "{\n"
    "  \"format\": 2,\n"
    "  \"byte_order\": \"little-endian U32\",\n"
    "  \"actual\": \"<tag>.u32: column-major; rows are RGBA4, valid, then the group's raw input columns\",\n"
    "  \"oracle\": \"<tag>.oracle.u32: row-major independent volatile-F32 expectations for every row, invalid rows included\",\n"
    "  \"records\": {\n"
    "    \"smart\": [\"R\",\"G\",\"B\",\"A\",\"valid\",\"used\",\"kind\"],\n"
    "    \"check\": [\"R\",\"G\",\"B\",\"A\",\"valid\",\"used\",\"selector\"],\n"
    "    \"water\": [\"R\",\"G\",\"B\",\"A\",\"valid\",\"used\",\"selector\"],\n"
    "    \"route\": [\"srcR\",\"srcG\",\"srcB\",\"srcA\",\"dstR\",\"dstG\",\"dstB\",\"dstA\","
    "\"expectedR\",\"expectedG\",\"expectedB\",\"expectedA\",\"valid\",\"used\",\"selector\"]\n"
    "  },\n"
    "  \"used_bits\": {\"uv\":1,\"source\":2,\"mask\":4,\"current\":8,\"last\":16,\"umax\":32,"
    "\"water\":64,\"skin\":128,\"control\":256,\"writes\":512},\n"
    "  \"route_row_order\": \"two, sm 0..15, dm 0..15, route_rows(8) index\",\n"
    "  \"route_selector\": \"sm | dm<<8 | two<<16\"\n"
    "}\n";
  std::string path = dir + "/export-schema.json";
  std::ofstream json(path, std::ios::binary);
  need(bool(json), "cannot export schema");
  json.write(text.data(), std::streamsize(text.size()));
  json.close();
  need(!json.fail(), "schema export close");
  need(std::filesystem::file_size(path) == text.size(), "schema export byte length");
}

static void run_smart(int kind, int length, const Target &target, const std::string &dir,
                      const std::vector<SmartRow> &input = smart_rows(),
                      const std::string &label = "") {
  const int rows = int(input.size());
  need(length > 0 && length <= rows, "smart row count");
  Buffer<float> data(10, rows);
  for (int n = 0; n < rows; ++n) for (int k = 0; k < 10; ++k) data(k, n) = input[n][k];
  ImageParam in(Float(32), 2); in.set(data);
  Var x("x"), c("c");
  auto rd = [&](int k) -> Expr { return in(k, x); };
  auto source = [&](Expr, Expr) -> cm::RGBA { return {rd(SRC), rd(SRC + 1), rd(SRC + 2), rd(SRC + 3)}; };
  auto mask = [&](Expr, Expr) -> cm::RGBA { return {rd(MSK), rd(MSK + 1), rd(MSK + 2), rd(MSK + 3)}; };
  cm::Result result = cm::smart_select(source, mask, {rd(0), rd(1)}, kind);
  std::vector<Expr> values(result.rgba.begin(), result.rgba.end());
  values.push_back(cast<float>(result.valid));
  for (int k = 0; k < 10; ++k) values.push_back(rd(k));
  Func out("smart"); out(x, c) = mux(c, values); schedule(out, x, target);
  Buffer<float> actual(length, int(values.size())); out.realize(actual, target); actual.copy_to_host();
  std::string tag = (label.empty() ? "smart" : label) + "_k" + std::to_string(kind) +
                    "_N" + std::to_string(length);
  dump(dir, tag, actual, length, int(values.size()));
  uint32_t used = USE_UV;
  if (kind == 0) used |= USE_MASK;
  if (kind == 1 || kind == 2) used |= USE_SOURCE | USE_MASK;
  std::vector<std::array<uint32_t, 7>> oracle_rows;
  int valid_count = 0;
  for (int n = 0; n < length; ++n) {
    for (int k = 0; k < 10; ++k) need(bits(actual(n, 5 + k)) == bits(input[n][k]), tag + " input bits");
    Oracle e = smart_oracle(kind, input[n]);
    need(bits(actual(n, 4)) == (e.valid ? ONE : ZERO), tag + " valid row " + std::to_string(n));
    need(bits(actual(n, 1)) == ZERO && bits(actual(n, 2)) == ZERO && bits(actual(n, 3)) == ONE,
         tag + " constant GBA row " + std::to_string(n));
    if (e.valid) { near(actual(n, 0), e.rgba[0], tag + " R row " + std::to_string(n)); ++valid_count; }
    oracle_rows.push_back({bits(e.rgba[0]), bits(e.rgba[1]), bits(e.rgba[2]), bits(e.rgba[3]),
                           e.valid ? ONE : ZERO, used, uint32_t(kind)});
  }
  write_oracle(dir, tag, oracle_rows);
  need(valid_count > 0, tag + " no valid rows");
  std::cout << tag << " PASS valid=" << valid_count << "\n";
}

static void run_check(int length, const Target &target, const std::string &dir,
                      const std::vector<CheckRow> &input = check_rows(),
                      const std::string &label = "") {
  const int rows = int(input.size());
  need(length > 0 && length <= rows, "check row count");
  Buffer<float> data(11, rows);
  for (int n = 0; n < rows; ++n) for (int k = 0; k < 11; ++k) data(k, n) = input[n][k];
  ImageParam in(Float(32), 2); in.set(data);
  Var x("x"), c("c");
  auto rd = [&](int k) -> Expr { return in(k, x); };
  auto cur = [&](Expr, Expr) -> cm::RGBA { return {rd(CUR), rd(CUR + 1), rd(CUR + 2), rd(CUR + 3)}; };
  auto last = [&](Expr, Expr) -> cm::RGBA { return {rd(LAST), rd(LAST + 1), rd(LAST + 2), rd(LAST + 3)}; };
  cm::Result result = cm::check_max_channel(cur, last, {rd(0), rd(1)}, rd(UMAX));
  std::vector<Expr> values(result.rgba.begin(), result.rgba.end());
  values.push_back(cast<float>(result.valid));
  for (int k = 0; k < 11; ++k) values.push_back(rd(k));
  Func out("check"); out(x, c) = mux(c, values); schedule(out, x, target);
  Buffer<float> actual(length, int(values.size())); out.realize(actual, target); actual.copy_to_host();
  std::string tag = (label.empty() ? "check" : label) + "_N" + std::to_string(length);
  dump(dir, tag, actual, length, int(values.size()));
  std::vector<std::array<uint32_t, 7>> oracle_rows;
  int valid_count = 0;
  for (int n = 0; n < length; ++n) {
    for (int k = 0; k < 11; ++k) need(bits(actual(n, 5 + k)) == bits(input[n][k]), tag + " input bits");
    Oracle e = check_oracle(input[n]);
    need(bits(actual(n, 4)) == (e.valid ? ONE : ZERO), tag + " valid row " + std::to_string(n));
    need(bits(actual(n, 1)) == ZERO && bits(actual(n, 2)) == ZERO && bits(actual(n, 3)) == ONE,
         tag + " constant GBA row " + std::to_string(n));
    if (e.valid) { near(actual(n, 0), e.rgba[0], tag + " R row " + std::to_string(n)); ++valid_count; }
    oracle_rows.push_back({bits(e.rgba[0]), bits(e.rgba[1]), bits(e.rgba[2]), bits(e.rgba[3]),
                           e.valid ? ONE : ZERO, USE_UV | USE_CURRENT | USE_LAST | USE_UMAX, 0u});
  }
  if (label == "checkprobe") // explicit finite witness, literal expectation not an artifact
    need(bits(actual(0, 0)) == bits(.25f), tag + " witness R must be literal .25");
  write_oracle(dir, tag, oracle_rows);
  need(valid_count > 0, tag + " no valid rows");
  std::cout << tag << " PASS valid=" << valid_count << "\n";
}

static void run_water(int length, const Target &target, const std::string &dir) {
  auto input = water_rows();
  Buffer<float> data(13, N);
  for (int n = 0; n < N; ++n) for (int k = 0; k < 13; ++k) data(k, n) = input[n][k];
  ImageParam in(Float(32), 2); in.set(data);
  Var x("x"), c("c");
  auto rd = [&](int k) -> Expr { return in(k, x); };
  auto water = [&](Expr, Expr) -> cm::RGBA { return {rd(WATER), rd(WATER + 1), rd(WATER + 2), rd(WATER + 3)}; };
  auto skin = [&](Expr, Expr) -> cm::RGBA { return {rd(SKIN), rd(SKIN + 1), rd(SKIN + 2), rd(SKIN + 3)}; };
  cm::Result result = cm::water_mask(water, skin, {rd(WUV), rd(WUV + 1)},
                                     {rd(MUV), rd(MUV + 1)}, rd(CONTROL));
  std::vector<Expr> values(result.rgba.begin(), result.rgba.end());
  values.push_back(cast<float>(result.valid));
  for (int k = 0; k < 13; ++k) values.push_back(rd(k));
  Func out("water"); out(x, c) = mux(c, values); schedule(out, x, target);
  Buffer<float> actual(length, int(values.size())); out.realize(actual, target); actual.copy_to_host();
  std::string tag = "water_N" + std::to_string(length);
  dump(dir, tag, actual, length, int(values.size()));
  std::vector<std::array<uint32_t, 7>> oracle_rows;
  int valid_count = 0;
  for (int n = 0; n < length; ++n) {
    for (int k = 0; k < 13; ++k) need(bits(actual(n, 5 + k)) == bits(input[n][k]), tag + " input bits");
    Oracle e = water_oracle(input[n]);
    need(bits(actual(n, 4)) == (e.valid ? ONE : ZERO), tag + " valid row " + std::to_string(n));
    bool rgb_finite = std::isfinite(input[n][WATER]) && std::isfinite(input[n][WATER + 1]) &&
                      std::isfinite(input[n][WATER + 2]);
    if (rgb_finite) for (int k = 0; k < 3; ++k)
      need(bits(actual(n, k)) == bits(input[n][WATER + k]), tag + " water RGB copy row " + std::to_string(n));
    if (e.valid) { near(actual(n, 3), e.rgba[3], tag + " alpha row " + std::to_string(n)); ++valid_count; }
    oracle_rows.push_back({bits(e.rgba[0]), bits(e.rgba[1]), bits(e.rgba[2]), bits(e.rgba[3]),
                           e.valid ? ONE : ZERO, USE_UV | USE_WATER | USE_SKIN | USE_CONTROL, 0u});
  }
  write_oracle(dir, tag, oracle_rows);
  need(valid_count > 0, tag + " no valid rows");
  std::cout << tag << " PASS valid=" << valid_count << "\n";
}

static void run_route(const std::string &dir) {
  auto input = route_rows(8);
  const int rows = 2 * 16 * 16 * int(input.size());
  Buffer<float> actual(rows, 4); // actual(n, k): literal routed output bits
  std::vector<std::array<uint32_t, 15>> oracle_rows;
  oracle_rows.reserve(rows);
  int checks = 0, n = 0;
  for (bool two : {false, true})
    for (unsigned sm = 0; sm < 16; ++sm) // every source bitset, old six preserved
      for (unsigned dm = 0; dm < 16; ++dm)
        for (const auto &r : input) {
          auto expected = route_bits(two, sm, dm, r.src, r.dst);
          Color s{frombits(r.src[0]), frombits(r.src[1]), frombits(r.src[2]), frombits(r.src[3])};
          Color d{frombits(r.dst[0]), frombits(r.dst[1]), frombits(r.dst[2]), frombits(r.dst[3])};
          Color literal = route_literal(two, sm, dm, s, d);
          for (int k = 0; k < 4; ++k) {
            need(bits(literal[k]) == expected[k], "route literal bits"); ++checks;
            actual(n, k) = literal[k];
          }
          unsigned selected = two ? ((sm & 1u) ? 0u : (sm & 4u) ? 2u : 4u)
                                  : ((sm & 1u) ? 0u : (sm & 2u) ? 1u : (sm & 4u) ? 2u
                                     : (sm & 8u) ? 3u : 4u);
          oracle_rows.push_back({r.src[0], r.src[1], r.src[2], r.src[3],
                                 r.dst[0], r.dst[1], r.dst[2], r.dst[3],
                                 expected[0], expected[1], expected[2], expected[3], ONE,
                                 USE_WRITES | (selected < 4u ? (1u << selected) : 0u),
                                 uint32_t(sm) | (uint32_t(dm) << 8) | (two ? 1u << 16 : 0u)});
          ++n;
        }
  need(n == rows, "route row count");
  dump(dir, "route", actual, rows, 4);
  write_oracle(dir, "route", oracle_rows);
  std::cout << "ROUTE PASS bit_checks=" << checks << " rows=" << rows << "\n";
}

static void api_types() {
  auto good = [](Expr, Expr) -> cm::RGBA { return {Expr(.5f), Expr(.6f), Expr(.7f), Expr(.8f)}; };
  std::vector<Expr> bad{Expr(), Expr(1), cast<bool>(true), Expr(1.0), Internal::Broadcast::make(Expr(1.f), 4)};
  int attempts = 0;
  for (auto b : bad) for (int where = 0; where < 12; ++where) {
    bool threw = false; ++attempts;
    try {
      cm::Sampler source = good, mask = good, last = good, water = good, skin = good;
      cm::UV uv{Expr(.1f), Expr(.2f)}, muv{Expr(.3f), Expr(.4f)};
      Expr control = Expr(.5f), umax = Expr(.5f);
      if (where == 0) uv[0] = b;
      if (where == 1) uv[1] = b;
      if (where == 2) source = [b](Expr, Expr) -> cm::RGBA { return {b, Expr(0), Expr(0), Expr(1)}; };
      if (where == 3) mask = [b](Expr, Expr) -> cm::RGBA { return {b, Expr(0), Expr(0), Expr(1)}; };
      if (where == 4) last = [b](Expr, Expr) -> cm::RGBA { return {b, Expr(0), Expr(0), Expr(1)}; };
      if (where == 5) umax = b;
      if (where == 6) muv[0] = b;
      if (where == 7) water = [b](Expr, Expr) -> cm::RGBA { return {b, Expr(0), Expr(0), Expr(1)}; };
      if (where == 8) skin = [b](Expr, Expr) -> cm::RGBA { return {b, Expr(0), Expr(0), Expr(1)}; };
      if (where == 9) control = b;
      if (where == 10) source = [b](Expr, Expr) -> cm::RGBA { return {Expr(0), b, Expr(0), Expr(1)}; };
      if (where == 11) water = [b](Expr, Expr) -> cm::RGBA { return {Expr(0), Expr(0), b, Expr(1)}; };
      cm::smart_select(source, mask, uv, 1);
      cm::check_max_channel(source, last, uv, umax);
      cm::water_mask(water, skin, uv, muv, control);
    } catch (const std::invalid_argument &) { threw = true; }
    need(threw, "strict API accepted an illegal type/vector expression");
  }
  bool missing = false;
  try { cm::smart_select({}, good, {Expr(0.f), Expr(0.f)}, 0); }
  catch (const std::invalid_argument &) { missing = true; }
  need(missing, "missing sampler accepted");
  cm::check_valid(true);
  bool rejected = false;
  try { cm::check_valid(false); } catch (const std::domain_error &) { rejected = true; }
  need(rejected, "host validity helper must reject false");
  std::cout << "API PASS attempts=" << attempts << "\n";
}

int main(int argc, char **argv) {
  if (argc < 2 || argc > 3) {
    std::cerr << "usage: channel_mask_contract cpu|cuda|opencl [export-directory]\n"; return 2;
  }
  std::string backend = argv[1], directory = argc == 3 ? argv[2] : "";
  if (backend != "cpu" && backend != "cuda" && backend != "opencl") return 2;
  Target target = get_host_target().with_feature(Target::StrictFloat);
  if (backend == "cuda") target = target.with_feature(Target::CUDA).with_feature(Target::CUDACapability86);
  if (backend == "opencl") target = target.with_feature(Target::OpenCL).with_feature(Target::CLDoubles);
  if (!directory.empty()) std::filesystem::create_directories(directory);
  int failures = 0;
  auto group = [&](const std::string &name, auto fn) {
    try { fn(); }
    catch (const Halide::Error &e) { ++failures; std::cerr << name << " Halide::Error " << e.what() << "\n"; }
    catch (const std::exception &e) { ++failures; std::cerr << name << " std::exception " << e.what() << "\n"; }
  };
  group("SCHEMA", [&] { write_schema(directory); });
  group("API", [&] { api_types(); });
  for (int kind : {-1, 0, 1, 2, 3}) for (int length : {N, 7, 8, 9})
    group("SMART k" + std::to_string(kind), [&] { run_smart(kind, length, target, directory); });
  for (int kind : {-1, 0, 1, 2, 3})
    group("SMART PROBE k" + std::to_string(kind), [&] {
      run_smart(kind, 8, target, directory, smart_probe_rows(), "smartprobe");
    });
  for (int length : {N, 7, 8, 9}) group("CHECK", [&] { run_check(length, target, directory); });
  group("CHECK PROBE", [&] { run_check(8, target, directory, check_probe_rows(), "checkprobe"); });
  for (int length : {N, 7, 8, 9}) group("WATER", [&] { run_water(length, target, directory); });
  group("ROUTE", [&] { run_route(directory); });
  std::cout << "backend=" << backend << " failed_groups=" << failures << "\n";
  return failures ? 1 : 0;
}
