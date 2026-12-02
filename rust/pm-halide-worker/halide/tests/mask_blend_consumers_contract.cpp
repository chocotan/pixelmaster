#include "../generator/graph/mask_blend_consumers.h"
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
#include <stdexcept>
#include <string>
#include <vector>

using namespace Halide;
namespace mb = pixelmaster::graph::mask_blend_consumers;
using Color = std::array<float, 4>;
constexpr int N = 4129, BOUNDARIES = 33;
constexpr float TOL = 5e-5f;
static const float INF = std::numeric_limits<float>::infinity();
static const uint32_t ZERO = 0x00000000u, ONE = 0x3f800000u;

static void need(bool b, const std::string &s) { if (!b) throw std::runtime_error(s); }
static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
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
  float div(float a, float b) {
    valid = valid && b != 0.f; // source divides by original alpha unguarded
    volatile float r = b != 0.f ? a / b : 0.f;
    return use(r);
  }
  float mix(float x, float y, float a) { return add(mul(x, sub(1.f, a)), mul(y, a)); }
};
struct Oracle { Color rgba; bool valid; };

enum : int { NORMAL, MULTIPLY, SCREEN, DARKEN, LIGHTEN, TSL, CSL, SKYBG, BG, DEFAULT, MODES };
static const char *mode_name(int m) {
  static const char *n[MODES] = {"normal", "multiply", "screen", "darken", "lighten",
                                 "texturesoftlight", "colorsoftlight", "skybgreplace",
                                 "bgreplace", "default"};
  return n[m];
}

// Row layout: supplied UVs, original/effect/mask/ori RGBA, blend degree,
// reverse flag and the ColorSoftLight base. 26 input columns.
constexpr int UV = 0, EUV = 2, ORIG = 4, EFF = 8, MSK = 12, ORI = 16, DEG = 20, REV = 21,
              SLB = 22, COLS = 26;
using Row = std::array<float, COLS>;

// Export-schema "used" flags: which provided inputs and copies a mode consumes.
enum : uint32_t { USE_UV = 1u, USE_EFFECT_UV = 2u, USE_ORIG = 4u, USE_EFFECT = 8u,
                  USE_MASK = 16u, USE_ORI = 32u, USE_DEGREE = 64u, USE_SLB = 128u,
                  USE_ORIG_ALPHA = 256u, USE_ORI_ALPHA = 512u, USE_DEFAULT = 1024u };
static uint32_t used_bits(int mode) {
  uint32_t u = USE_UV | USE_EFFECT_UV | USE_ORIG | USE_EFFECT | USE_MASK;
  if (mode == BG) u |= USE_ORI | USE_ORI_ALPHA;
  if (mode != TSL && mode != CSL) u |= USE_DEGREE;
  if (mode == CSL) u |= USE_SLB;
  if (mode <= LIGHTEN) u |= USE_ORIG_ALPHA;
  if (mode == DEFAULT) u |= USE_DEFAULT;
  return u;
}

static Row base_row() {
  Row r{};
  r = Row{0.f};
  r[UV] = .25f; r[UV + 1] = .75f; r[EUV] = .5f; r[EUV + 1] = .125f;
  r[ORIG] = .25f; r[ORIG + 1] = .5f; r[ORIG + 2] = .75f; r[ORIG + 3] = 1.f;
  r[EFF] = .5f; r[EFF + 1] = .25f; r[EFF + 2] = .75f; r[EFF + 3] = 1.f;
  r[MSK] = .5f; r[MSK + 1] = .25f; r[MSK + 2] = .75f; r[MSK + 3] = 1.f;
  r[ORI] = .75f; r[ORI + 1] = .5f; r[ORI + 2] = .25f; r[ORI + 3] = 1.f;
  r[DEG] = 1.f; r[REV] = 0.f;
  r[SLB] = .5f; r[SLB + 1] = .25f; r[SLB + 2] = .75f; r[SLB + 3] = 1.f;
  return r;
}

static void set4(Row &r, int at, Color v) { for (int k = 0; k < 4; ++k) r[at + k] = v[k]; }

static std::vector<Row> boundary_rows() {
  std::vector<Row> all(BOUNDARIES, base_row());
  all[0] = base_row();
  for (auto &v : all[1]) v = 0.f;                        // zero scene, alpha 0
  for (auto &v : all[2]) v = 1.f;                        // ones, mask/alpha 1
  all[3][MSK] = 0.f;                                     // mask == 0 never reads effect alpha
  all[3][EFF + 3] = std::numeric_limits<float>::quiet_NaN();
  all[4][MSK] = 1.f; all[4][EFF + 3] = 0.f;              // mask == 1, effect alpha == 0
  all[5][MSK] = 1.f; all[5][EFF + 3] = 1.f;              // mask == 1, effect alpha != 0
  all[6][MSK] = .5f; all[6][EFF + 3] = 0.f;              // middle mask, effect alpha == 0
  all[7][MSK] = -0.f;                                    // signed zero mask
  all[8][MSK] = std::nextafter(1.f, 0.f);                // SkyBg strict < 1 side
  all[9][MSK] = std::nextafter(1.f, 2.f);                // SkyBg else side
  all[10][MSK] = 2.f;                                    // mask above 1
  all[11][MSK] = -1.f; all[11][REV] = 2.f;               // negative mask, reverse == 1 only
  all[12][DEG] = 0.f;
  all[13][DEG] = 2.f;
  all[14][DEG] = -1.f;
  all[15][DEG] = std::nextafter(0.f, -1.f);
  all[16][REV] = 1.f; all[16][MSK] = 0.f;                // reversed: mask becomes 1
  all[17][REV] = 1.f; all[17][MSK] = 1.f;                // reversed: mask becomes 0
  all[18][REV] = 1.f; all[18][MSK] = .25f;
  all[19][REV] = 1.f; all[19][MSK] = std::nextafter(1.f, 0.f);
  set4(all[20], ORIG, {1024.f, 64.f, 8.f, 1.f});         // HDR with exact binary values
  set4(all[20], EFF, {65536.f, 32.f, 4.f, 1.f});
  set4(all[20], ORI, {4096.f, 16.f, 2.f, 1.f});
  set4(all[20], SLB, {8.f, 4.f, 2.f, 1.f});
  all[20][MSK] = .5f; all[20][DEG] = .5f;
  set4(all[21], ORIG, {65536.f, 1024.f, 64.f, 1.f});     // HDR reversed operand order
  set4(all[21], EFF, {1024.f, 64.f, 8.f, 1.f});
  all[22][ORIG + 3] = -1.f;                              // negative nonzero original alpha
  all[23][ORIG + 3] = .125f;
  all[24][ORIG + 3] = 1e-20f;                            // tiny nonzero alpha is still valid
  all[25][ORIG + 3] = 0.f;                               // softlight division domain violation
  all[26][EFF] = std::numeric_limits<float>::quiet_NaN(); // effect RGB poison, alpha finite
  all[26][EFF + 1] = INF;
  all[27][MSK + 1] = std::numeric_limits<float>::quiet_NaN(); // mask GBA are never read
  all[27][MSK + 2] = INF;
  all[28][ORI] = std::numeric_limits<float>::quiet_NaN(); // ori RGB poison, alpha finite
  all[28][ORI + 1] = INF;
  all[29][UV] = -3.f; all[29][UV + 1] = 7.f;             // outside UV: no bounds guard
  all[29][EUV] = 8.f; all[29][EUV + 1] = -9.f;
  all[30][UV + 1] = std::numeric_limits<float>::quiet_NaN();
  all[31][EUV] = INF;
  set4(all[32], ORIG, {0.f, 0.f, 0.f, 1.f});             // strict < 1 witness, factor .5
  set4(all[32], EFF, {1.f, 1.f, 1.f, 1.f});
  all[32][MSK] = 1.f; all[32][DEG] = .5f;
  return all;
}

static std::vector<Row> rows_for(int mode) {
  std::vector<Row> all = boundary_rows();
  all.resize(N, base_row());
  std::mt19937 gen(1200u + unsigned(mode));
  std::uniform_real_distribution<float> unit(0.f, 1.f);
  for (int n = BOUNDARIES; n < N; ++n) {
    Row &r = all[n];
    r = base_row();
    r[UV] = unit(gen) * 4.f - 2.f; r[UV + 1] = unit(gen) * 4.f - 2.f;
    r[EUV] = unit(gen) * 4.f - 2.f; r[EUV + 1] = unit(gen) * 4.f - 2.f;
    for (int k = 0; k < 3; ++k) {
      r[ORIG + k] = unit(gen) * 2.f - .5f;
      r[EFF + k] = unit(gen) * 2.f - .5f;
      r[ORI + k] = unit(gen) * 2.f - .5f;
      r[SLB + k] = unit(gen) * 2.f - .5f;
    }
    r[ORIG + 3] = unit(gen) + .5f;   // keeps the softlight quotient moderate
    r[EFF + 3] = unit(gen) * 1.5f - .25f;
    r[ORI + 3] = unit(gen) + .5f;
    r[SLB + 3] = unit(gen) * 2.f - .5f;
    r[MSK] = unit(gen) * 1.5f;       // straddles the SkyBg strict 1 comparison
    r[MSK + 1] = unit(gen); r[MSK + 2] = unit(gen); r[MSK + 3] = unit(gen);
    r[DEG] = unit(gen) * 2.f - .5f;
    r[REV] = (n % 3 == 0) ? 1.f : 0.f;
    if (n % 23 == 0) r[ORIG + 1] = INF;
    if (n % 29 == 0) r[EFF + 1] = INF;
    if (n % 31 == 0) r[MSK] = INF;
    if (n % 37 == 0) r[DEG] = -INF;
    if (n % 41 == 0) r[SLB + 1] = INF;
  }
  return all;
}

// Independent scalar oracle mirroring the source branch structure, not the
// candidate expression tree. Branch conditions use the same exact compares.
static Oracle oracle(int mode, const Row &r) {
  F32 f;
  f.use(r[UV]); f.use(r[UV + 1]); f.use(r[EUV]); f.use(r[EUV + 1]);
  float raw = f.use(r[MSK]);
  float m = (r[REV] == 1.f) ? f.sub(1.f, raw) : raw;
  Color out{0.f, 0.f, 0.f, 1.f};
  if (mode == NORMAL || mode == MULTIPLY || mode == SCREEN || mode == DARKEN || mode == LIGHTEN) {
    float deg = f.use(r[DEG]);
    float a = f.mul(m, deg);
    float oc[4], ec[3];
    for (int k = 0; k < 4; ++k) oc[k] = f.use(r[ORIG + k]);
    for (int k = 0; k < 3; ++k) ec[k] = f.use(r[EFF + k]);
    for (int k = 0; k < 3; ++k) {
      float base = ec[k];
      if (mode == MULTIPLY) base = f.mul(oc[k], ec[k]);
      if (mode == SCREEN) base = f.sub(1.f, f.mul(f.sub(1.f, ec[k]), f.sub(1.f, oc[k])));
      if (mode == DARKEN) base = f.use(std::min(oc[k], ec[k]));
      if (mode == LIGHTEN) base = f.use(std::max(oc[k], ec[k]));
      out[k] = f.mix(oc[k], base, a);
    }
    out[3] = oc[3];
  } else if (mode == TSL || mode == CSL) {
    float oc[4], ov[4];
    for (int k = 0; k < 4; ++k) oc[k] = f.use(r[ORIG + k]);
    if (mode == TSL) {
      float ec[4], deg = f.use(r[DEG]);
      for (int k = 0; k < 4; ++k) ec[k] = f.use(r[EFF + k]);
      for (int k = 0; k < 4; ++k) ov[k] = f.mul(f.mul(ec[k], m), deg);
    } else {
      float sb[4];
      for (int k = 0; k < 4; ++k) sb[k] = f.use(r[SLB + k]);
      for (int k = 0; k < 4; ++k) ov[k] = f.mul(m, sb[k]);
    }
    float q[4];
    for (int k = 0; k < 4; ++k) q[k] = f.div(oc[k], oc[3]);
    for (int k = 0; k < 4; ++k) {
      float inner = f.add(f.mul(ov[3], q[k]), f.mul(f.mul(2.f, ov[k]), f.sub(1.f, q[k])));
      float first = f.mul(oc[k], inner);
      float second = f.mul(ov[k], f.sub(1.f, oc[3]));
      float third = f.mul(oc[k], f.sub(1.f, ov[3]));
      out[k] = f.add(f.add(first, second), third);
    }
  } else if (mode == SKYBG) {
    float oc[3], ec[3];
    for (int k = 0; k < 3; ++k) { oc[k] = f.use(r[ORIG + k]); ec[k] = f.use(r[EFF + k]); }
    if (m < 1.f) {
      for (int k = 0; k < 3; ++k) out[k] = f.add(f.mul(oc[k], f.sub(1.f, m)), f.mul(m, ec[k]));
    } else {
      float deg = f.use(r[DEG]), a = f.mul(m, deg);
      for (int k = 0; k < 3; ++k) out[k] = f.mix(oc[k], ec[k], a);
    }
    out[3] = 1.f;
  } else if (mode == BG) {
    float deg = f.use(r[DEG]);
    float orb[3];
    for (int k = 0; k < 3; ++k) orb[k] = f.use(r[ORI + k]);
    auto copy_all = [&]() {
      for (int k = 0; k < 3; ++k) out[k] = orb[k];
      out[3] = f.use(r[ORI + 3]);
    };
    auto copy_rgb_a1 = [&]() {
      for (int k = 0; k < 3; ++k) out[k] = orb[k];
      out[3] = 1.f;
    };
    auto blended = [&](float factor) {
      float ec[3];
      for (int k = 0; k < 3; ++k) ec[k] = f.use(r[EFF + k]);
      for (int k = 0; k < 3; ++k) out[k] = f.mix(orb[k], ec[k], factor);
      out[3] = 1.f;
    };
    if (m == 0.f) copy_rgb_a1();
    else {
      float ea = f.use(r[EFF + 3]); // read only outside the exact mask == 0 branch
      if (m == 1.f) { if (ea == 0.f) copy_all(); else blended(f.mul(deg, ea)); }
      else { if (ea != 0.f) blended(f.mul(f.mul(m, deg), ea)); else copy_all(); }
    }
  } else {
    float deg = f.use(r[DEG]), a = f.mul(m, deg), oc[3];
    for (int k = 0; k < 3; ++k) oc[k] = f.use(r[ORIG + k]);
    for (int k = 0; k < 3; ++k) out[k] = f.mix(oc[k], k == 0 ? 1.f : 0.f, a);
    out[3] = 1.f;
  }
  return {out, f.valid};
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
    "  \"actual\": \"maskblend_<mode>_N<length>.u32: column-major; R,G,B,A,valid,used,mode,"
    "sampler_count, the 26 raw input columns, then the 8 used sampler coordinates\",\n"
    "  \"oracle\": \"maskblend_<mode>_N<length>.oracle.u32: row-major independent volatile-F32 "
    "expectations for every row: R,G,B,A,valid,used,mode,sampler_count, original(x,y), "
    "effect(x,y), mask(x,y), ori(x,y)\",\n"
    "  \"inputs\": [\"uv0\",\"uv1\",\"effect_uv0\",\"effect_uv1\",\"origR\",\"origG\",\"origB\","
    "\"origA\",\"effR\",\"effG\",\"effB\",\"effA\",\"maskR\",\"maskG\",\"maskB\",\"maskA\","
    "\"oriR\",\"oriG\",\"oriB\",\"oriA\",\"blendDegree\",\"reverse\",\"slbR\",\"slbG\",\"slbB\","
    "\"slbA\"],\n"
    "  \"used_bits\": {\"uv\":1,\"effect_uv\":2,\"original\":4,\"effect\":8,\"mask\":16,"
    "\"ori\":32,\"degree\":64,\"softlight_base\":128,\"original_alpha\":256,"
    "\"ori_alpha\":512,\"default_fallback\":1024},\n"
    "  \"coordinate_order\": \"original, effect, mask, ori; ori is literal zero when not sampled\",\n"
    "  \"modes\": [\"normal\",\"multiply\",\"screen\",\"darken\",\"lighten\",\"texturesoftlight\","
    "\"colorsoftlight\",\"skybgreplace\",\"bgreplace\",\"default\"]\n"
    "}\n";
  std::string path = dir + "/export-schema.json";
  std::ofstream json(path, std::ios::binary);
  need(bool(json), "cannot export schema");
  json.write(text.data(), std::streamsize(text.size()));
  json.close();
  need(!json.fail(), "schema export close");
  need(std::filesystem::file_size(path) == text.size(), "schema export byte length");
}

static void witness(int mode, int length, const Buffer<float> &actual) {
  if (length <= 32) return;
  if (mode == SKYBG) { // mask == 1 is the else branch, factor 1 * .5
    need(bits(actual(32, 0)) == bits(.5f) && bits(actual(32, 1)) == bits(.5f) &&
         bits(actual(32, 2)) == bits(.5f) && bits(actual(32, 3)) == ONE,
         "skybg strict < 1 witness");
  }
  if (mode == DEFAULT) { // literal (1,0,0) with mask 1 and degree .5
    need(bits(actual(32, 0)) == bits(.5f) && bits(actual(32, 1)) == ZERO &&
         bits(actual(32, 2)) == ZERO && bits(actual(32, 3)) == ONE,
         "default fallback witness");
  }
  if (mode == BG) { // mask == 1, effect alpha == 1 -> mix factor .5 * 1
    need(bits(actual(32, 3)) == ONE, "bgreplace mixed alpha witness");
  }
}

static void run_mb(int mode, int length, const Target &target, const std::string &dir) {
  const std::vector<Row> input = rows_for(mode);
  const int rows = int(input.size());
  need(length > 0 && length <= rows, "row count");
  Buffer<float> data(COLS, rows);
  Buffer<int32_t> flags(rows);
  for (int n = 0; n < rows; ++n) {
    for (int k = 0; k < COLS; ++k) data(k, n) = input[n][k];
    flags(n) = int(input[n][REV]);
  }
  ImageParam in(Float(32), 2); in.set(data);
  ImageParam rev(Int(32), 1); rev.set(flags);
  Var x("x"), c("c");
  auto rd = [&](int k) -> Expr { return in(k, x); };
  std::vector<Expr> got; // coordinates actually handed to each sampler
  auto tex = [&got, &rd](int base) {
    return [&got, &rd, base](Expr fx, Expr fy) -> mb::RGBA {
      got.push_back(fx); got.push_back(fy);
      return {rd(base), rd(base + 1), rd(base + 2), rd(base + 3)};
    };
  };
  Expr u0 = rd(UV), u1 = rd(UV + 1), e0 = rd(EUV), e1 = rd(EUV + 1);
  const uint32_t used = used_bits(mode);
  const bool has_ori = mode == BG;
  mb::Result result = mb::mask_blend(
      tex(ORIG), tex(EFF), tex(MSK), tex(ORI), {u0, u1}, {e0, e1},
      {rd(SLB), rd(SLB + 1), rd(SLB + 2), rd(SLB + 3)}, rd(DEG), rev(x), mb::Mode(mode));
  const int count = result.used_count;
  need(count == (has_ori ? 4 : 3), "sampler count");
  need(got.size() == std::size_t(2 * count), "sampler call count");
  need(got[0].same_as(u0) && got[1].same_as(u1), "original sampler coordinate");
  need(got[2].same_as(e0) && got[3].same_as(e1), "effect sampler coordinate");
  need(got[4].same_as(u0) && got[5].same_as(u1), "mask sampler coordinate");
  if (has_ori) need(got[6].same_as(u0) && got[7].same_as(u1), "ori sampler coordinate");
  const std::array<Expr, 8> want_u{u0, u1, e0, e1, u0, u1,
                                   has_ori ? u0 : Expr(0.f), has_ori ? u1 : Expr(0.f)};
  for (int j = 0; j < 2 * count; ++j)
    need(result.used_uv[j / 2][j % 2].same_as(want_u[j]), "result used coordinate");
  // Unused ori slots are literal zero and are covered by the exported value check.
  std::vector<Expr> values(result.rgba.begin(), result.rgba.end());
  values.push_back(cast<float>(result.valid));
  values.push_back(Expr(float(used)));
  values.push_back(Expr(float(mode)));
  values.push_back(Expr(float(count)));
  for (int k = 0; k < COLS; ++k) values.push_back(rd(k));
  for (int j = 0; j < 8; ++j) values.push_back(result.used_uv[j / 2][j % 2]);
  Func out("maskblend"); out(x, c) = mux(c, values); schedule(out, x, target);
  Buffer<float> actual(length, int(values.size()));
  out.realize(actual, target); actual.copy_to_host();
  const int cols = int(values.size());
  need(cols == 42, "export column count");
  const std::string tag = std::string("maskblend_") + mode_name(mode) + "_N" + std::to_string(length);
  dump(dir, tag, actual, length, cols);
  std::vector<std::array<uint32_t, 16>> oracle_rows;
  int valid_count = 0;
  for (int n = 0; n < length; ++n) {
    for (int k = 0; k < COLS; ++k)
      need(bits(actual(n, 8 + k)) == bits(input[n][k]), tag + " input bits row " + std::to_string(n));
    const Oracle e = oracle(mode, input[n]);
    need(bits(actual(n, 4)) == (e.valid ? ONE : ZERO), tag + " valid row " + std::to_string(n));
    need(bits(actual(n, 5)) == bits(float(used)), tag + " used row " + std::to_string(n));
    need(bits(actual(n, 6)) == bits(float(mode)), tag + " mode row " + std::to_string(n));
    need(bits(actual(n, 7)) == bits(float(count)), tag + " count row " + std::to_string(n));
    const float expect_u[8] = {input[n][UV], input[n][UV + 1], input[n][EUV], input[n][EUV + 1],
                               input[n][UV], input[n][UV + 1],
                               has_ori ? input[n][UV] : 0.f, has_ori ? input[n][UV + 1] : 0.f};
    for (int j = 0; j < 8; ++j)
      need(bits(actual(n, 34 + j)) == bits(expect_u[j]),
           tag + " used coordinate bits row " + std::to_string(n));
    if (mode <= LIGHTEN)
      need(bits(actual(n, 3)) == bits(input[n][ORIG + 3]), tag + " copied original alpha");
    if (mode == SKYBG || mode == DEFAULT) need(bits(actual(n, 3)) == ONE, tag + " literal alpha 1");
    if (mode == BG) { // exact source compares decide which alpha/ori copy applies
      float raw = input[n][MSK];
      float m = input[n][REV] == 1.f ? 1.f - raw : raw;
      if (m == 0.f) {
        for (int k = 0; k < 3; ++k)
          need(bits(actual(n, k)) == bits(input[n][ORI + k]), tag + " copied ori RGB at mask zero");
        need(bits(actual(n, 3)) == ONE, tag + " mask zero literal alpha 1");
      } else if (input[n][EFF + 3] == 0.f) {
        for (int k = 0; k < 4; ++k)
          need(bits(actual(n, k)) == bits(input[n][ORI + k]), tag + " copied ori RGBA");
      } else need(bits(actual(n, 3)) == ONE, tag + " bgreplace mixed alpha 1");
    }
    if (e.valid) {
      for (int k = 0; k < 4; ++k) near(actual(n, k), e.rgba[k],
                                       tag + " RGBA" + std::to_string(k) + " row " + std::to_string(n));
      ++valid_count;
    }
    std::array<uint32_t, 16> rec{bits(e.rgba[0]), bits(e.rgba[1]), bits(e.rgba[2]), bits(e.rgba[3]),
                                 e.valid ? ONE : ZERO, used, uint32_t(mode), uint32_t(count),
                                 bits(expect_u[0]), bits(expect_u[1]), bits(expect_u[2]),
                                 bits(expect_u[3]), bits(expect_u[4]), bits(expect_u[5]),
                                 bits(expect_u[6]), bits(expect_u[7])};
    oracle_rows.push_back(rec);
  }
  witness(mode, length, actual);
  write_oracle(dir, tag, oracle_rows);
  need(valid_count > 0, tag + " no valid rows");
  std::cout << tag << " PASS valid=" << valid_count << "\n";
}

static void api_types() {
  auto good = [](Expr, Expr) -> mb::RGBA { return {Expr(.5f), Expr(.6f), Expr(.7f), Expr(.8f)}; };
  std::vector<Expr> bad{Expr(), Expr(1), cast<bool>(true), Expr(1.0),
                        Internal::Broadcast::make(Expr(1.f), 4)};
  Expr deg = Expr(.5f), rev = cast<int32_t>(1);
  mb::UV uv{Expr(.1f), Expr(.2f)}, euv{Expr(.3f), Expr(.4f)};
  mb::RGBA slb{Expr(.5f), Expr(.25f), Expr(.75f), Expr(1.f)};
  int attempts = 0;
  for (auto b : bad) for (int where = 0; where < 8; ++where) {
    bool threw = false; ++attempts;
    try {
      mb::Sampler o = good, e = good, m = good, r = good;
      mb::UV a = uv, f = euv;
      mb::RGBA base = slb;
      Expr degree = deg;
      if (where == 0) a[0] = b;
      if (where == 1) f[1] = b;
      if (where == 2) base[2] = b;
      if (where == 3) degree = b;
      if (where == 4) o = [b](Expr, Expr) -> mb::RGBA { return {b, Expr(0), Expr(0), Expr(1)}; };
      if (where == 5) e = [b](Expr, Expr) -> mb::RGBA { return {Expr(0), b, Expr(0), Expr(1)}; };
      if (where == 6) m = [b](Expr, Expr) -> mb::RGBA { return {Expr(0), Expr(0), b, Expr(1)}; };
      if (where == 7) r = [b](Expr, Expr) -> mb::RGBA { return {Expr(0), Expr(0), Expr(0), b}; };
      mb::mask_blend(o, e, m, r, a, f, base, degree, rev, mb::Mode::BgReplace);
      mb::mask_blend(o, e, m, r, a, f, base, degree, rev, mb::Mode::Normal);
      mb::mask_blend(o, e, m, r, a, f, base, degree, rev, mb::Mode::TextureSoftLight);
    } catch (const std::invalid_argument &) { threw = true; }
    need(threw, "strict API accepted an illegal type/vector expression");
  }
  for (auto b : std::vector<Expr>{Expr(), Expr(.5f), Expr(1.0), cast<bool>(true),
                                  Internal::Broadcast::make(Expr(1), 4)}) {
    bool threw = false; ++attempts;
    try { mb::mask_blend(good, good, good, good, uv, euv, slb, deg, b, mb::Mode::Normal); }
    catch (const std::invalid_argument &) { threw = true; }
    need(threw, "reverse flag must be scalar Int32");
  }
  for (int where = 0; where < 4; ++where) {
    bool threw = false; ++attempts;
    try {
      mb::Sampler o = good, e = good, m = good, r = good;
      if (where == 0) o = {};
      if (where == 1) e = {};
      if (where == 2) m = {};
      if (where == 3) r = {};
      mb::mask_blend(o, e, m, r, uv, euv, slb, deg, rev,
                     where == 3 ? mb::Mode::BgReplace : mb::Mode::Normal);
    } catch (const std::invalid_argument &) { threw = true; }
    need(threw, "missing sampler accepted");
  }
  { // ori is only required by the BgReplace macro
    bool ok = false;
    try { mb::mask_blend(good, good, good, {}, uv, euv, slb, deg, rev, mb::Mode::Normal); ok = true; }
    catch (const std::invalid_argument &) {}
    need(ok, "ori must be optional outside BgReplace");
  }
  {
    bool threw = false; ++attempts;
    try { mb::mask_blend(good, good, good, good, uv, euv, slb, deg, rev, mb::Mode(42)); }
    catch (const std::invalid_argument &) { threw = true; }
    need(threw, "invalid mode accepted");
  }
  mb::check_valid(true);
  bool rejected = false;
  try { mb::check_valid(false); } catch (const std::domain_error &) { rejected = true; }
  need(rejected, "host validity helper must reject false");
  std::cout << "API PASS attempts=" << attempts << "\n";
}

int main(int argc, char **argv) {
  if (argc < 2 || argc > 3) {
    std::cerr << "usage: mask_blend_contract cpu|cuda|opencl [export-directory]\n"; return 2;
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
  for (int mode = 0; mode < MODES; ++mode)
    for (int length : {N, 7, 8, 9})
      group(std::string("MB ") + mode_name(mode), [&] { run_mb(mode, length, target, directory); });
  std::cout << "backend=" << backend << " failed_groups=" << failures << "\n";
  return failures ? 1 : 0;
}
