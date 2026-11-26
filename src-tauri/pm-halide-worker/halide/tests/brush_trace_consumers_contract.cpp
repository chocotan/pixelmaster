#include "../generator/graph/brush_trace_consumers.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>
using namespace Halide;
namespace bt = pixelmaster::graph::brush_trace;
using Pair = std::array<float, 2>;
using Color = std::array<float, 4>;
constexpr int Fields = 44;
constexpr int F_ANCHOR = 42;
constexpr float ABS = 5e-5f;
using Row = std::array<float, Fields>;
enum { ID_ALPHA = 0, ID_ORIG = 1, ID_LIMIT = 2, ID_PORTRAIT = 3,
       ID_SHADOW = 4, ID_TEMP = 5, ID_LAST = 6 };

// Independent host arithmetic: never calls the candidate helpers.
struct F32 {
  bool valid = true;
  float ck(float x) { valid = valid && std::isfinite(x); return x; }
  float add(float a, float b) { volatile float x = a + b; return ck(x); }
  float sub(float a, float b) { volatile float x = a - b; return ck(x); }
  float mul(float a, float b) { volatile float x = a * b; return ck(x); }
  float clamp(float x, float lo, float hi) {
    if (!std::isfinite(x) || !std::isfinite(lo) || !std::isfinite(hi) || !(hi >= lo)) {
      valid = false;
      return 0.f; // Undefined source domain: recorded placeholder, never compared.
    }
    return ck(std::clamp(x, lo, hi));
  }
  float mix(float a, float b, float t) {
    return add(mul(a, sub(1.f, t)), mul(b, t));
  }
};
static void need(bool b, const std::string &s) {
  if (!b) throw std::runtime_error(s);
}
static uint32_t bits(float x) {
  uint32_t b; std::memcpy(&b, &x, 4); return b;
}
static void near(float a, float b, const std::string &s) {
  need(std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= ABS,
       s + " absolute F32 error");
}
struct Group {
  int fn;    // 0 MaskTrace, 1 MaskTrace4ShadowRetain, 2 MaskTraceBlend
  int mode;  // BlendMode when fn==2
  int limit; // 0 None, 1 Alpha, 2 Red
  int revA, revL, show;
  std::string name() const {
    static const char *f[3] = {"masktrace", "shadowretain", "traceblend"};
    std::string n = f[fn];
    if (fn == 2) n += "_m" + std::to_string(mode);
    return n + "_l" + std::to_string(limit) + "_a" + std::to_string(revA) +
           "_r" + std::to_string(revL) + "_y" + std::to_string(show);
  }
};
struct Sample { Color rgba; std::array<bool, 4> valid; };
static bool all_valid(const Sample &s) {
  return s.valid[0] && s.valid[1] && s.valid[2] && s.valid[3];
}
static int base_of(int id) {
  switch (id) {
  case ID_ALPHA: return 12;
  case ID_ORIG: return 16;
  case ID_LIMIT: return 20;
  case ID_PORTRAIT: return 24;
  case ID_SHADOW: return 28;
  case ID_TEMP: return 32;
  default: return 36;
  }
}
// Deterministic supplied texture: exact provided RGBA at the declared anchor,
// otherwise an affine channel function of the provided UV. Safe for any F32.
static Sample host_sample(int id, Pair uv, const Row &r) {
  Sample out;
  for (int c = 0; c < 4; ++c) {
    F32 s;
    float base = r[base_of(id) + c];
    bool center = uv[0] == r[F_ANCHOR] && uv[1] == r[F_ANCHOR + 1];
    float v;
    if (center) {
      v = s.ck(base);
    } else {
      v = s.add(base, s.add(
          s.mul(float(c + 1) * .03125f, s.sub(uv[0], r[F_ANCHOR])),
          s.mul(float(c + 2) * .015625f, s.sub(uv[1], r[F_ANCHOR + 1]))));
    }
    out.rgba[c] = v;
    out.valid[c] = s.valid;
  }
  return out;
}
struct Trace { int id; Pair uv; Sample sample; unsigned used; bool active; };
struct Expected { Color rgba; bool valid; bool active; std::vector<Trace> traces; };

static Expected oracle_mask(const Row &r, const Group &g) {
  F32 root;
  Pair uv{root.ck(r[0]), root.ck(r[1])};
  std::vector<Trace> traces;
  Sample sa = host_sample(ID_ALPHA, uv, r);
  traces.push_back({ID_ALPHA, uv, sa, 1u, true});
  F32 m; m.valid = sa.valid[0]; float mask = sa.rgba[0];
  if (static_cast<int32_t>(r[8]) == 1) mask = m.sub(1.f, mask);
  Sample sl{};
  if (g.limit != 0) {
    sl = host_sample(ID_LIMIT, uv, r);
    int ch = g.limit == 1 ? 3 : 0;
    traces.push_back({ID_LIMIT, uv, sl, 1u << ch, true});
    F32 lm; lm.valid = sl.valid[ch]; float lv = sl.rgba[ch];
    if (static_cast<int32_t>(r[10]) == 1) lv = lm.sub(1.f, lv);
    mask = m.sub(mask, lv);
    m.valid = m.valid && lm.valid;
    mask = m.clamp(mask, 0.f, 1.f);
  }
  F32 tc; float ta = tc.ck(r[7]);
  mask = m.mul(mask, ta);
  m.valid = m.valid && tc.valid;
  Sample sb = host_sample(ID_ORIG, uv, r);
  traces.push_back({ID_ORIG, uv, sb, 15u, true});
  F32 b; b.valid = all_valid(sb);
  Color bg = sb.rgba;
  if (static_cast<int32_t>(r[9]) == 1) {
    float y = b.add(b.add(b.mul(.299f, bg[0]), b.mul(.587f, bg[1])),
                    b.mul(.114f, bg[2]));
    bg[0] = bg[1] = bg[2] = y;
  }
  Color out;
  for (int k = 0; k < 3; ++k) {
    float pre = b.mul(bg[k], bg[3]);
    out[k] = b.mix(pre, tc.ck(r[4 + k]), mask);
  }
  out[3] = b.ck(std::max(bg[3], mask));
  return {out, root.valid && m.valid && b.valid && tc.valid, true, traces};
}

static Expected oracle_shadow(const Row &r, const Group &g) {
  F32 root;
  Pair uv{root.ck(r[0]), root.ck(r[1])};
  std::vector<Trace> traces;
  Sample sa = host_sample(ID_ALPHA, uv, r);
  Sample sp = host_sample(ID_PORTRAIT, uv, r);
  Sample sh = host_sample(ID_SHADOW, uv, r);
  traces.push_back({ID_ALPHA, uv, sa, 1u, true});
  traces.push_back({ID_PORTRAIT, uv, sp, 1u, true});
  traces.push_back({ID_SHADOW, uv, sh, 1u, true});
  F32 x;
  x.valid = sa.valid[0] && sp.valid[0] && sh.valid[0];
  float a = sa.rgba[0], p = sp.rgba[0], sv = sh.rgba[0];
  float sw = x.clamp(x.mul(sv, 1.3f), 0.f, .8f);
  float mask = x.sub(1.f, x.mul(x.mul(x.sub(1.f, a), sw), x.sub(1.f, p)));
  if (static_cast<int32_t>(r[8]) == 1) mask = x.sub(1.f, mask);
  Sample sb = host_sample(ID_ORIG, uv, r);
  traces.push_back({ID_ORIG, uv, sb, 15u, true});
  F32 b; b.valid = all_valid(sb);
  F32 tc; float ta = tc.ck(r[7]);
  float w = x.mul(mask, ta);
  Color out;
  for (int k = 0; k < 3; ++k) out[k] = b.mix(sb.rgba[k], tc.ck(r[4 + k]), w);
  out[3] = sb.rgba[3];
  return {out, root.valid && x.valid && b.valid && tc.valid, true, traces};
}

static Expected oracle_blend(const Row &r, const Group &g) {
  F32 root;
  Pair su{root.ck(r[0]), root.ck(r[1])};
  Pair ou{root.ck(r[2]), root.ck(r[3])};
  std::vector<Trace> traces;
  Sample st = host_sample(ID_TEMP, su, r);
  Sample sl = host_sample(ID_LAST, su, r);
  bool simple = g.mode == 1 || g.mode == 2;
  bool used = g.mode != 0;
  traces.push_back({ID_TEMP, su, st, used ? 1u : 0u, used});
  traces.push_back({ID_LAST, su, sl, used ? 1u : 0u, used});
  F32 s; s.valid = root.valid;
  float result = 0.f;
  if (used) {
    float temp = s.ck(st.rgba[0]);
    s.valid = s.valid && st.valid[0];
    float last = s.ck(sl.rgba[0]);
    s.valid = s.valid && sl.valid[0];
    if (simple && g.limit != 0) {
      Sample lm = host_sample(ID_LIMIT, su, r);
      int ch = g.limit == 1 ? 3 : 0;
      traces.push_back({ID_LIMIT, su, lm, 1u << ch, true});
      F32 lf; lf.valid = lm.valid[ch]; float lv = lm.rgba[ch];
      if (static_cast<int32_t>(r[10]) == 1) lv = lf.sub(1.f, lv);
      temp = s.mul(temp, lv);
      s.valid = s.valid && lf.valid;
    }
    if (g.mode == 7) {
      bool positive = temp > 0.f;
      if (positive) {
        F32 p = s;
        float um = p.ck(r[40]);
        if (last >= um) {
          F32 up = p;
          float inner = up.sub(last, um);
          float scaled = up.mul(temp, inner);
          result = up.ck(std::max(um, up.sub(last, scaled)));
          s.valid = up.valid;
        } else {
          F32 dn = p;
          float inner = dn.sub(um, last);
          float scaled = dn.mul(temp, inner);
          result = dn.ck(std::min(um, dn.add(last, scaled)));
          s.valid = dn.valid;
        }
      } else {
        result = last;
      }
    } else {
      float um = s.ck(r[40]);
      switch (g.mode) {
      case 1: { // SimpleAdd
        float sum = s.add(last, temp);
        float lo = s.ck(std::min(1.f, sum));
        float hi = s.ck(std::max(last, um));
        result = s.clamp(lo, 0.f, hi);
        break;
      }
      case 2: { // SimpleSub
        float z = s.ck(std::max(0.f, s.sub(last, temp)));
        result = s.add(z, s.mul(um, 1e-6f));
        break;
      }
      case 3: { // Add
        float sum = s.add(last, temp);
        float m = s.ck(std::min(1.f, sum));
        float t = s.clamp(s.sub(m, last), 0.f, um);
        result = s.clamp(s.add(last, t), last, 1.f);
        break;
      }
      case 4: { // Sub
        float z = s.ck(std::max(0.f, s.sub(last, temp)));
        float t = s.clamp(s.sub(last, z), 0.f, um);
        result = s.clamp(s.sub(last, t), 0.f, last);
        break;
      }
      case 5: { // LocalAdd
        float x = s.mul(temp, s.sub(1.f, last));
        float hi = s.ck(std::max(last, um));
        result = s.clamp(s.add(last, x), 0.f, hi);
        break;
      }
      case 6: { // LocalSub
        float z = s.ck(std::max(0.f, s.sub(last, temp)));
        float lo = s.ck(std::min(last, s.sub(1.f, um)));
        result = s.clamp(z, lo, 1.f);
        break;
      }
      default:
        break;
      }
    }
  }
  float force = s.mul(ou[0], 1e-6f);
  float alpha = s.add(1.f, force);
  Color out{result, 0.f, 0.f, alpha};
  return {out, s.valid, used, traces};
}
static Expected oracle(const Row &r, const Group &g) {
  if (g.fn == 0) return oracle_mask(r, g);
  if (g.fn == 1) return oracle_shadow(r, g);
  return oracle_blend(r, g);
}

static std::vector<Row> rows(const Group &g, int count) {
  std::mt19937 rng(119);
  std::uniform_real_distribution<float> u(0.f, 1.f);
  std::vector<Row> out(count);
  for (int n = 0; n < count; ++n) {
    Row &r = out[n];
    r[0] = -.125f + 1.25f * u(rng);
    r[1] = 1.25f * u(rng);
    r[2] = -.125f + 1.25f * u(rng);
    r[3] = 1.25f * u(rng);
    for (int c = 0; c < 4; ++c) r[4 + c] = -.15f + 1.4f * u(rng);
    r[8] = g.revA; r[9] = g.show; r[10] = g.revL;
    for (int c = 0; c < 4; ++c) r[12 + c] = u(rng);
    for (int c = 0; c < 4; ++c) r[16 + c] = -.1f + 1.5f * u(rng);
    for (int c = 0; c < 4; ++c) r[20 + c] = u(rng);
    for (int c = 0; c < 4; ++c) r[24 + c] = u(rng);
    for (int c = 0; c < 4; ++c) r[28 + c] = u(rng);
    for (int c = 0; c < 4; ++c) r[32 + c] = u(rng);
    for (int c = 0; c < 4; ++c) r[36 + c] = u(rng);
    r[40] = .1f + 1.2f * u(rng);
    r[41] = float(n);
    r[42] = .25f; r[43] = .75f;
    int b = count <= 9 ? n : (n >= 4096 ? n - 4096 : -1);
    if (b < 0) continue;
    const float inf = std::numeric_limits<float>::infinity();
    const float huge = std::numeric_limits<float>::max();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    switch (b) {
    case 0: r[12] = 0.f; break;
    case 1: r[12] = 1.f; break;
    case 2: r[12] = std::nextafter(0.f, 1.f); break;
    case 3: r[12] = std::nextafter(1.f, 0.f); break;
    case 4: r[12] = -.5f; break;
    case 5: r[12] = 1.5f; break;
    case 6: r[12] = huge; r[16] = -huge; break;
    case 7: r[16] = huge; r[17] = -huge; r[18] = 0.f; r[19] = 0.f; break;
    case 8: r[20] = 0.f; r[23] = 1.f; break;
    case 9: r[20] = std::nextafter(0.f, 1.f); r[23] = std::nextafter(1.f, 0.f); break;
    case 10: r[40] = 0.f; break;
    case 11: r[40] = std::nextafter(0.f, 1.f); break;
    case 12: r[32] = 0.f; break;
    case 13: r[36] = 0.f; break;
    case 14: r[32] = -0.f; break;
    case 15: r[36] = -0.f; break;
    case 16: r[32] = -.5f; break;
    case 17: r[36] = 1.5f; break;
    case 18: r[32] = huge; break;
    case 19: r[36] = huge; break;
    case 20: r[0] = .25f; r[1] = .75f; break;
    case 21: r[0] = 0.f; r[1] = 0.f; break;
    case 22: r[0] = std::nextafter(.25f, 1.f); r[1] = std::nextafter(.75f, 0.f); break;
    case 23: r[7] = 0.f; break;
    case 24: r[7] = 1.f; break;
    case 25: r[7] = inf; break;
    case 26: r[19] = inf; break;
    case 27: r[12] = inf; break;
    case 28: r[28] = inf; break;
    case 29: r[24] = inf; break;
    case 30: r[20] = inf; r[23] = inf; break;
    case 31: r[40] = inf; break;
    case 32: r[32] = inf; r[36] = inf; break;
    case 33: r[0] = .25f; r[1] = .75f; r[32] = -0.f; r[36] = -0.f; break;
    case 34: r[12] = nan; break;
    case 35: r[36] = -huge; r[40] = 0.f; break;
    default: break;
    }
  }
  return out;
}
static Row base_row(int stamp) {
  Row r{};
  r[0] = .25f; r[1] = .75f; r[2] = .5f; r[3] = .25f;
  r[4] = .2f; r[5] = .3f; r[6] = .4f; r[7] = .8f;
  r[8] = 0; r[9] = 0; r[10] = 0;
  for (int c = 0; c < 4; ++c) r[12 + c] = .5f;
  r[16] = .3f; r[17] = .4f; r[18] = .5f; r[19] = .6f;
  for (int c = 0; c < 4; ++c) r[20 + c] = .25f;
  for (int c = 0; c < 4; ++c) r[24 + c] = .75f;
  for (int c = 0; c < 4; ++c) r[28 + c] = .5f;
  for (int c = 0; c < 4; ++c) r[32 + c] = .5f;
  for (int c = 0; c < 4; ++c) r[36 + c] = .5f;
  r[40] = .5f; r[41] = float(stamp); r[42] = .25f; r[43] = .75f;
  return r;
}
// Fixes the trace alpha witness: mask .75 > bg.a .25, so alpha is computed
// max(bg.a, mask), never a source alpha copy.
static std::vector<Row> mask_alpha_pack() {
  std::vector<Row> out;
  for (int i = 0; i < 4; ++i) {
    Row r = base_row(120 + i);
    r[12] = .75f; r[7] = 1.f; r[16] = .1f; r[17] = .2f; r[18] = .3f; r[19] = .25f;
    r[9] = i & 1; out.push_back(r);
  }
  return out;
}
// LrLocalAdd with temp <= 0 and last = -0 must copy last, retaining its sign.
static std::vector<Row> lr_zero_pack() {
  const float t[4] = {0.f, -0.f, std::nextafter(0.f, -1.f), -.5f};
  std::vector<Row> out;
  for (int i = 0; i < 4; ++i) {
    Row r = base_row(130 + i);
    r[32] = t[i]; r[36] = -0.f; r[2] = .5f; r[3] = .25f;
    out.push_back(r);
  }
  return out;
}
// Separate pack: original cases 33..35 retain their generator values; the
// existing N=4129 data and cases 0..32 are unchanged.
static std::vector<Row> edge_pack(const Group &g) {
  auto original = rows(g, 4132);
  std::vector<Row> out{original[4129], original[4130], original[4131]};
  for (int i = 3; i < 8; ++i) {
    Row r = base_row(140 + i);
    r[8] = g.revA; r[9] = g.show; r[10] = g.revL;
    if (i == 3) r[2] = .5f; // 1+(.5*1e-6) rounds to 1.0000005, not 1.
    if (i == 4) {
      r[0] = 0x1p30f; r[1] = -0x1p30f;
      for (int id = 0; id < 7; ++id) r[base_of(id)] = 1.f;
    }
    if (i == 5) { r[32] = 0.f; r[36] = -.5f; r[40] = -.5f; }
    if (i == 6) { r[36] = 1.5f; r[40] = .5f; }
    if (i == 7) { r[36] = 1.5f; r[40] = -.5f; }
    out.push_back(r);
  }
  return out;
}
static Target target(const std::string &name) {
  Target t = get_host_target();
  t.set_feature(Target::StrictFloat);
  if (name == "cuda") {
    t.set_feature(Target::CUDA);
    t.set_feature(Target::CUDACapability86);
  } else if (name == "opencl") {
    t.set_feature(Target::OpenCL);
    t.set_feature(Target::CLDoubles);
  } else {
    need(name == "cpu", "expected cpu|cuda|opencl");
  }
  return t;
}
static void schedule(Func &f, Var n, const Target &t) {
  if (t.has_gpu_feature()) {
    Var block, lane;
    f.gpu_tile(n, block, lane, 8, TailStrategy::GuardWithIf);
  } else {
    f.vectorize(n, 8, TailStrategy::GuardWithIf);
  }
}
struct ExprSample { bt::RGBA rgba; std::array<Expr, 4> valid; };
static ExprSample expression_sample(int id, Expr x, Expr y, const ImageParam &p, Var n) {
  ExprSample out;
  Expr center = x == p(n, F_ANCHOR) && y == p(n, F_ANCHOR + 1);
  for (int c = 0; c < 4; ++c) {
    Expr base = p(n, base_of(id) + c);
    bt::Stage channel;
    Expr dx = channel.mul(float(c + 1) * .03125f,
                          channel.sub(x, p(n, F_ANCHOR)));
    Expr dy = channel.mul(float(c + 2) * .015625f,
                          channel.sub(y, p(n, F_ANCHOR + 1)));
    Expr calc = channel.add(base, channel.add(dx, dy));
    out.rgba[c] = select(center, base, channel.seal(calc));
    out.valid[c] = select(center, !is_nan(base) && !is_inf(base),
                          channel.seal(channel.valid));
  }
  return out;
}
struct ExprTrace { int id; bt::UVExpr uv; ExprSample sample; unsigned used; };
static void dump(const std::filesystem::path &path, const std::vector<float> &data,
                 const std::vector<std::string> &labels, int count, bool actual) {
  const uint16_t endian = 1;
  need(*reinterpret_cast<const unsigned char *>(&endian) == 1, "native little endian export");
  need(data.size() == size_t(count) * labels.size(), "export tuple shape");
  std::ofstream binary(path, std::ios::binary);
  binary.write(reinterpret_cast<const char *>(data.data()), data.size() * sizeof(float));
  binary.close();
  need(bool(binary) && std::filesystem::file_size(path) == data.size() * sizeof(float), "complete binary export");
  auto schema_path = path; schema_path.replace_extension(".SCHEMA.json");
  std::ofstream schema(schema_path);
  schema << "{\n  \"scalar\": \"Float32\", \"byte_order\": \"native_little_endian\",\n"
         << "  \"layout\": \"row_x_field\", \"rows\": " << count
         << ", \"fields_per_row\": " << labels.size()
         << ",\n  \"origin\": \"" << (actual ? "actual_backend_tuple" : "independent_host_oracle")
         << "\",\n  \"invalid_rows\": \"retained; oracle undefined clamp values use zero placeholders; valid=false excludes numeric equivalence\",\n"
         << "  \"field_labels\": [";
  for (size_t i = 0; i < labels.size(); ++i) schema << (i ? ", " : "") << '"' << labels[i] << '"';
  schema << "]\n}\n";
  schema.close();
  need(bool(schema) && std::filesystem::file_size(schema_path) > 0, "complete schema export");
}
// Every invocation is built inline in run() so expressions keep the caller's
// exact Stage variables.
static void run(const Group &g, int count, const Target &t,
                const std::filesystem::path &dir,
                const std::vector<Row> *override_rows = nullptr,
                const std::string &tag = "") {
  auto rr = override_rows ? *override_rows : rows(g, count);
  need(int(rr.size()) == count, "override row count");
  Buffer<float> input(count, Fields);
  for (int n = 0; n < count; ++n)
    for (int c = 0; c < Fields; ++c) input(n, c) = rr[n][c];
  ImageParam p(Float(32), 2);
  p.set(input);
  Var n;
  bt::Stage scope;
  std::vector<ExprTrace> traces;
  std::array<bt::Sampler, 7> samplers;
  for (int id = 0; id < 7; ++id) {
    samplers[id] = [&, id](Expr x, Expr y) {
      ExprSample v = expression_sample(id, x, y, p, n);
      unsigned used = 1u;
      if (id == ID_ORIG) used = 15u;
      if (id == ID_LIMIT) used = 1u << (g.limit == 1 ? 3 : 0);
      if (g.fn == 2 && g.mode == 0) used = 0u;
      traces.push_back({id, {x, y}, v, used});
      return v.rgba;
    };
  }
  bt::RGBA tc{p(n, 4), p(n, 5), p(n, 6), p(n, 7)};
  bt::Result result;
  if (g.fn == 0) {
    result = bt::mask_trace(samplers[0], samplers[1], samplers[2],
                            {p(n, 0), p(n, 1)}, tc, cast<int32_t>(p(n, 8)), cast<int32_t>(p(n, 9)),
                            static_cast<bt::Limit>(g.limit), cast<int32_t>(p(n, 10)), &scope);
  } else if (g.fn == 1) {
    result = bt::mask_trace_shadow(samplers[0], samplers[3], samplers[4],
                                   samplers[1], {p(n, 0), p(n, 1)}, tc, cast<int32_t>(p(n, 8)),
                                   &scope);
  } else {
    result = bt::mask_trace_blend(samplers[5], samplers[6], samplers[2],
                                  {p(n, 0), p(n, 1)}, {p(n, 2), p(n, 3)},
                                  p(n, 40), static_cast<bt::BlendMode>(g.mode),
                                  static_cast<bt::Limit>(g.limit), cast<int32_t>(p(n, 10)),
                                  &scope);
  }
  // Callback arithmetic belongs only to the channels consumed by this root.
  for (const auto &tr : traces)
    for (int c = 0; c < 4; ++c)
      if (tr.used & (1u << c))
        result.valid = result.valid && scope.seal(tr.sample.valid[c]);
  std::vector<Expr> values;
  std::vector<std::string> labels;
  for (int c = 0; c < Fields; ++c) {
    values.push_back(p(n, c));
    labels.push_back("input" + std::to_string(c));
  }
  for (auto v : result.rgba) values.push_back(v);
  values.push_back(cast<float>(result.valid));
  for (const char *label : {"r", "g", "b", "a", "valid"}) labels.push_back(label);
  for (size_t i = 0; i < traces.size(); ++i) {
    const auto &tr = traces[i];
    for (auto v : tr.uv) values.push_back(scope.seal(v));
    for (auto v : tr.sample.rgba) values.push_back(scope.seal(v));
    for (auto v : tr.sample.valid) values.push_back(cast<float>(scope.seal(v)));
    for (const char *label : {"u", "v", "r", "g", "b", "a", "valid_r", "valid_g", "valid_b", "valid_a"})
      labels.push_back("tap" + std::to_string(i) + "_id" + std::to_string(tr.id) + "_" + label);
  }
  for (auto v : result.sample_uv) values.push_back(v);
  labels.push_back("result_u"); labels.push_back("result_v");
  Func f;
  f(n) = Tuple(values);
  schedule(f, n, t);
  Realization out = f.realize({count}, t);
  for (size_t k = 0; k < values.size(); ++k) out[k].copy_to_host();
  auto at = [&](int row, int field) {
    Buffer<float> b = out[field];
    return b(row);
  };
  auto path = dir / (g.name() + (tag.empty() ? "" : "_" + tag) + "_N" +
                     std::to_string(count) + ".csv");
  std::ofstream csv(path);
  need(bool(csv), "open export");
  csv << std::setprecision(9) << "row";
  for (int c = 0; c < Fields; ++c) csv << ",input" << c;
  csv << ",r,g,b,a,valid,oracle_valid";
  std::vector<std::string> oracle_labels{"r", "g", "b", "a", "valid", "active"};
  for (size_t i = 0; i < traces.size(); ++i) {
    for (const char *label : {"u", "v", "r", "g", "b", "a", "valid_r", "valid_g", "valid_b", "valid_a"})
      csv << ",tap" << i << '_' << label;
    csv << ",tap" << i << "_used_host,tap" << i << "_active_host";
    for (const char *label : {"id", "u", "v", "r", "g", "b", "a", "valid_r", "valid_g", "valid_b", "valid_a", "used", "active"})
      oracle_labels.push_back("tap" + std::to_string(i) + "_" + label);
  }
  csv << ",result_u,result_v\n";
  std::vector<float> actual_data, oracle_data;
  actual_data.reserve(size_t(count) * values.size());
  oracle_data.reserve(size_t(count) * oracle_labels.size());
  std::vector<Expected> expected_rows;
  expected_rows.reserve(count);
  for (int row = 0; row < count; ++row) {
    expected_rows.push_back(oracle(rr[row], g));
    const Expected &e = expected_rows.back();
    for (size_t c = 0; c < values.size(); ++c) actual_data.push_back(at(row, int(c)));
    for (float v : e.rgba) oracle_data.push_back(v);
    oracle_data.push_back(float(e.valid)); oracle_data.push_back(float(e.active));
    for (const auto &tr : e.traces) {
      oracle_data.push_back(float(tr.id));
      for (float v : tr.uv) oracle_data.push_back(v);
      for (float v : tr.sample.rgba) oracle_data.push_back(v);
      for (bool v : tr.sample.valid) oracle_data.push_back(float(v));
      oracle_data.push_back(float(tr.used)); oracle_data.push_back(float(tr.active));
    }
  }
  // Persist the entire result before assertions so failed rows remain reviewable.
  auto binary_path = path; binary_path.replace_extension(".f32");
  dump(binary_path, actual_data, labels, count, true);
  binary_path.replace_extension(".oracle.f32");
  dump(binary_path, oracle_data, oracle_labels, count, false);
  int invalid = 0, bypassed = 0;
  for (int row = 0; row < count; ++row) {
    const Expected &e = expected_rows[row];
    bool actual = at(row, Fields + 4) != 0.f;
    need(actual == e.valid, "selected validity row " + std::to_string(row));
    bool rejected = false;
    try {
      bt::check_valid(actual);
    } catch (const std::domain_error &) {
      rejected = true;
    }
    need(rejected == !e.valid, "host validity throw/no-effect distinction");
    for (int c = 0; c < Fields; ++c)
      need(bits(at(row, c)) == bits(rr[row][c]), "backend independent input bits");
    need(traces.size() == e.traces.size(), "static trace count");
    if (g.fn == 1) {
      int original_tap = -1;
      for (size_t i = 0; i < traces.size(); ++i)
        if (traces[i].id == ID_ORIG) {
          need(original_tap == -1, "unique original BG tap");
          original_tap = int(i);
        }
      need(original_tap == int(traces.size()) - 1 && original_tap >= 0,
           "last shadow tap is original BG");
      need(bits(at(row, Fields + 3)) == bits(at(row, Fields + 10 + 10 * original_tap)),
           "shadow alpha is the exact sampled original alpha copy");
    }
    if (g.fn == 2) {
      need(bits(at(row, Fields + 1)) == bits(0.f), "blend G exact zero");
      need(bits(at(row, Fields + 2)) == bits(0.f), "blend B exact zero");
      if (g.mode == 0)
        for (int k = 0; k < 3; ++k)
          need(bits(at(row, Fields + k)) == bits(0.f), "blend default exact zero");
    }
    if (e.valid) {
      for (int c = 0; c < 4; ++c)
        near(at(row, Fields + c), e.rgba[c], "RGBA row " + std::to_string(row));
      if (g.fn == 2 && rr[row][2] == .5f) {
        need(bits(e.rgba[3]) == bits(1.0000005f) && bits(e.rgba[3]) != bits(1.f),
             "independent rounded alpha witness");
        need(bits(at(row, Fields + 3)) == bits(e.rgba[3]), "blend alpha witness bits");
      }
      if (g.fn == 2 && g.mode == 7 && rr[row][32] <= 0.f &&
          rr[row][0] == rr[row][F_ANCHOR] && rr[row][1] == rr[row][F_ANCHOR + 1])
        need(bits(at(row, Fields)) == bits(e.rgba[0]),
             "LrLocalAdd temp<=0 source last copy including signed zero");
    } else {
      ++invalid;
    }
    for (size_t i = 0; i < traces.size(); ++i) {
      const auto &tr = e.traces[i];
      need(traces[i].id == tr.id && traces[i].used == tr.used, "trace source order and selected channels");
      for (int c = 0; c < 4; ++c)
        need((at(row, Fields + 11 + 10 * i + c) != 0.f) == tr.sample.valid[c],
             "independent callback channel validity");
      if (!tr.active) continue;
      for (int c = 0; c < 2; ++c)
        if (std::isfinite(tr.uv[c]))
          near(at(row, Fields + 5 + 10 * i + c), tr.uv[c], "selected sampler UV");
      for (int c = 0; c < 4; ++c)
        if ((tr.used & (1u << c)) && tr.sample.valid[c])
          near(at(row, Fields + 7 + 10 * i + c), tr.sample.rgba[c], "selected sampler value");
      if (tag == "edges33_35" && row == 4 && (tr.used & 1u)) {
        need(bits(tr.sample.rgba[0]) == bits(1.f), "independent callback cancellation witness");
        need(bits(at(row, Fields + 7 + 10 * i)) == bits(1.f), "actual callback cancellation witness");
      }
    }
    csv << row;
    for (int c = 0; c < Fields + 5; ++c) csv << ',' << at(row, c);
    csv << ',' << int(e.valid);
    for (size_t i = 0; i < traces.size(); ++i) {
      for (int c = 0; c < 10; ++c) csv << ',' << at(row, Fields + 5 + 10 * i + c);
      csv << ',' << e.traces[i].used << ',' << int(e.traces[i].active);
    }
    csv << ',' << at(row, int(values.size()) - 2) << ',' << at(row, int(values.size()) - 1) << '\n';
  }
  csv.close();
  need(bool(csv) && std::filesystem::file_size(path) > 0, "complete CSV export");
  if (g.fn == 2 && g.mode == 0) ++bypassed;
  std::cout << g.name() << " N=" << count << " PASS invalid=" << invalid
            << " default=" << bypassed << '\n';
}

static void negative_types() {
  std::array<bt::Sampler, 7> good;
  for (auto &s : good)
    s = [](Expr x, Expr y) { return bt::RGBA{x, y, Expr(.3f), Expr(.4f)}; };
  const bt::UVExpr uv{Expr(.2f), Expr(.6f)};
  const bt::RGBA tc{Expr(.2f), Expr(.3f), Expr(.4f), Expr(.8f)};
  auto reject = [&](auto fn) {
    bool rejected = false;
    try {
      fn();
    } catch (const Halide::Error &) {
      rejected = true;
    } catch (const std::exception &) {
      rejected = true;
    }
    need(rejected, "negative F32/API probe accepted");
  };
  auto accept = [&](auto fn) {
    try {
      fn();
    } catch (const std::exception &) {
      throw std::runtime_error("legal I32/callback probe rejected");
    }
  };
  Expr vec = Internal::Cast::make(Float(32, 4),
                                  Internal::Ramp::make(Expr(0), Expr(1), 4));
  std::array<Expr, 6> bad{Expr(), Expr(1), Expr(1.0), cast<bool>(true), vec,
                          Internal::Cast::make(Float(64, 4),
                              Internal::Ramp::make(Expr(0), Expr(1), 4))};
  for (const Expr &b : bad) {
    for (int c = 0; c < 4; ++c) {
      auto t = tc; t[c] = b;
      reject([&] { bt::mask_trace(good[0], good[1], good[2], uv, t, Expr(1), Expr(0), bt::Limit::None, Expr(0)); });
      auto t2 = tc; t2[c] = b;
      reject([&] { bt::mask_trace_shadow(good[0], good[3], good[4], good[1], uv, t2, Expr(1)); });
    }
    for (int j = 0; j < 2; ++j) {
      auto u = uv; u[j] = b;
      reject([&] { bt::mask_trace(good[0], good[1], good[2], u, tc, Expr(1), Expr(0), bt::Limit::None, Expr(0)); });
      reject([&] { bt::mask_trace_blend(good[5], good[6], good[2], u, uv, Expr(.5f), bt::BlendMode::Default, bt::Limit::None, Expr(0)); });
      reject([&] { bt::mask_trace_blend(good[5], good[6], good[2], uv, u, Expr(.5f), bt::BlendMode::Default, bt::Limit::None, Expr(0)); });
    }
    if (!b.defined() || b.type() != Int(32)) {
      reject([&] { bt::mask_trace(good[0], good[1], good[2], uv, tc, b, Expr(0), bt::Limit::None, Expr(0)); });
      reject([&] { bt::mask_trace(good[0], good[1], good[2], uv, tc, Expr(1), b, bt::Limit::None, Expr(0)); });
      reject([&] { bt::mask_trace_shadow(good[0], good[3], good[4], good[1], uv, tc, b); });
    } else {
      accept([&] { bt::mask_trace(good[0], good[1], good[2], uv, tc, b, Expr(0), bt::Limit::None, Expr(0)); });
      accept([&] { bt::mask_trace(good[0], good[1], good[2], uv, tc, Expr(1), b, bt::Limit::None, Expr(0)); });
      accept([&] { bt::mask_trace_shadow(good[0], good[3], good[4], good[1], uv, tc, b); });
    }
    reject([&] { bt::mask_trace_blend(good[5], good[6], good[2], uv, uv, b, bt::BlendMode::Default, bt::Limit::None, Expr(0)); });
    for (int id : {0, 1, 3, 4}) {
      auto ss = good;
      for (int c = 0; c < 4; ++c) {
        ss[id] = [&, c](Expr x, Expr y) {
          bt::RGBA a{x, y, Expr(.3f), Expr(.4f)};
          a[c] = b;
          return a;
        };
        reject([&] { bt::mask_trace_shadow(ss[0], ss[3], ss[4], ss[1], uv, tc, Expr(1)); });
      }
    }
    for (int id : {0, 1, 2, 5, 6}) {
      auto ss = good;
      for (int c = 0; c < 4; ++c) {
        ss[id] = [&, c](Expr x, Expr y) {
          bt::RGBA a{x, y, Expr(.3f), Expr(.4f)};
          a[c] = b;
          return a;
        };
        if (id == 2)
          reject([&] { bt::mask_trace(ss[0], ss[1], ss[2], uv, tc, Expr(1), Expr(0), bt::Limit::Alpha, Expr(1)); });
        if (id <= 1)
          reject([&] { bt::mask_trace(ss[0], ss[1], ss[2], uv, tc, Expr(1), Expr(0), bt::Limit::Alpha, Expr(1)); });
        if (id >= 5)
          reject([&] { bt::mask_trace_blend(ss[5], ss[6], ss[2], uv, uv, Expr(.5f), bt::BlendMode::SimpleAdd, bt::Limit::Alpha, Expr(1)); });
      }
    }
  }
  for (int id : {0, 1}) {
    auto ss = good; ss[id] = {};
    reject([&] { bt::mask_trace(ss[0], ss[1], ss[2], uv, tc, Expr(1), Expr(0), bt::Limit::None, Expr(0)); });
  }
  { auto ss = good; ss[2] = {}; reject([&] { bt::mask_trace(ss[0], ss[1], ss[2], uv, tc, Expr(1), Expr(0), bt::Limit::Alpha, Expr(1)); }); }
  for (int id : {0, 1, 3, 4}) {
    auto ss = good; ss[id] = {};
    reject([&] { bt::mask_trace_shadow(ss[0], ss[3], ss[4], ss[1], uv, tc, Expr(1)); });
  }
  for (int id : {5, 6, 2}) {
    auto ss = good; ss[id] = {};
    reject([&] { bt::mask_trace_blend(ss[5], ss[6], ss[2], uv, uv, Expr(.5f), bt::BlendMode::SimpleAdd, bt::Limit::Alpha, Expr(1)); });
  }
  { auto ss = good; ss[2] = {}; accept([&] { bt::mask_trace_blend(ss[5], ss[6], ss[2], uv, uv, Expr(.5f), bt::BlendMode::Add, bt::Limit::Alpha, Expr(1)); }); }
  reject([&] { bt::mask_trace(good[0], good[1], good[2], uv, tc, Expr(1), Expr(0), static_cast<bt::Limit>(9), Expr(0)); });
  reject([&] { bt::mask_trace(good[0], good[1], good[2], uv, tc, Expr(1), Expr(0), bt::Limit::Alpha, Expr(1.f)); });
  reject([&] { bt::mask_trace_shadow(good[0], good[3], good[4], good[1], uv, tc, Expr(1.f)); });
  reject([&] { bt::mask_trace_blend(good[5], good[6], good[2], uv, uv, Expr(.5f), static_cast<bt::BlendMode>(99), bt::Limit::None, Expr(0)); });
  reject([&] { bt::mask_trace_blend(good[5], good[6], good[2], uv, uv, Expr(.5f), bt::BlendMode::SimpleSub, static_cast<bt::Limit>(9), Expr(0)); });
  accept([&] { bt::mask_trace_blend(good[5], good[6], good[2], uv, uv, Expr(.5f), bt::BlendMode::Default, bt::Limit::None, Expr(1.f)); });
  reject([&] { bt::mask_trace_blend(good[5], good[6], good[2], uv, uv, Expr(.5f), bt::BlendMode::SimpleAdd, bt::Limit::Alpha, Expr(1.f)); });
  reject([&] { bt::mask_trace_blend(good[5], good[6], good[2], uv, uv, Expr(.5f), bt::BlendMode::SimpleSub, bt::Limit::Red, Expr(1.f)); });
  // Source `== 1` uniforms: any other scalar I32 value and an Int cast are legal.
  for (Expr v : {Expr(-1), Expr(0), Expr(2), cast<int32_t>(Expr(1.f))}) {
    accept([&] { bt::mask_trace(good[0], good[1], good[2], uv, tc, v, v, bt::Limit::None, v); });
    accept([&] { bt::mask_trace_shadow(good[0], good[3], good[4], good[1], uv, tc, v); });
    accept([&] { bt::mask_trace_blend(good[5], good[6], good[2], uv, uv, Expr(.5f), bt::BlendMode::Default, bt::Limit::None, v); });
  }
  bt::check_valid(true);
  reject([&] { bt::check_valid(false); });
}

int main(int argc, char **argv) {
  if (argc != 3) {
    std::cerr << "usage: trace_contract cpu|cuda|opencl export-directory\n";
    return 2;
  }
  int failed = 0;
  try {
    Target t = target(argv[1]);
    std::filesystem::path dir = argv[2];
    std::filesystem::create_directories(dir);
    std::vector<Group> groups;
    // All 16 reverse-int combinations for MaskTrace; the fourth bit selects
    // the limit texture channel, so Alpha is exercised first.
    for (int a = 0; a < 2; ++a)
      for (int l = 0; l < 2; ++l)
        for (int y = 0; y < 2; ++y)
          for (int ch = 0; ch < 2; ++ch)
            groups.push_back({0, 0, ch ? 2 : 1, a, l, y});
    // Limit enum none/alpha/red and non-1 integer arms.
    for (int lim = 0; lim < 3; ++lim) groups.push_back({0, 0, lim, 1, 1, 1});
    groups.push_back({0, 0, 1, 2, 2, 2});
    groups.push_back({0, 0, 1, -1, -1, -1});
    for (int a : {0, 1, 2, -1}) groups.push_back({1, 0, 0, a, 0, 0});
    // All seven blend modes plus Default, each with all three limit enums and
    // both reverse-limit integer arms. Limit is ignored outside Simple modes.
    for (int m = 0; m < 8; ++m)
      for (int lim = 0; lim < 3; ++lim)
        for (int rev = 0; rev < 2; ++rev)
          groups.push_back({2, m, lim, 0, rev, 0});
    for (const auto &g : groups) {
      try {
        negative_types();
      } catch (const Halide::Error &e) {
        std::cerr << "negative Halide: " << e.what() << '\n'; ++failed;
      } catch (const std::exception &e) {
        std::cerr << "negative: " << e.what() << '\n'; ++failed;
      }
      try {
        run(g, 8, t, dir);
      } catch (const Halide::Error &e) {
        std::cerr << g.name() << " N=8 Halide: " << e.what() << '\n'; ++failed;
      } catch (const std::exception &e) {
        std::cerr << g.name() << " N=8: " << e.what() << '\n'; ++failed;
      }
    }
    // Main 4096+33 profiles and smaller/tail shapes for each function.
    for (int count : {7, 8, 9, 4129}) {
      for (Group g : {Group{0, 0, 1, 1, 1, 1}, Group{1, 0, 0, 1, 0, 0}}) {
        try {
          run(g, count, t, dir);
        } catch (const Halide::Error &e) {
          std::cerr << g.name() << " N=" << count << " Halide: " << e.what() << '\n'; ++failed;
        } catch (const std::exception &e) {
          std::cerr << g.name() << " N=" << count << ": " << e.what() << '\n'; ++failed;
        }
      }
      for (int m = 0; m < 8; ++m) {
        Group g{2, m, m >= 1 && m <= 2 ? 1 : 0, 0, 1, 0};
        try {
          run(g, count, t, dir);
        } catch (const Halide::Error &e) {
          std::cerr << g.name() << " N=" << count << " Halide: " << e.what() << '\n'; ++failed;
        } catch (const std::exception &e) {
          std::cerr << g.name() << " N=" << count << ": " << e.what() << '\n'; ++failed;
        }
      }
    }
    // Every mode/limit sees -1 and 2 (both exact source false arms), as well
    // as 0/1; no existing numeric group or random row is repurposed.
    std::vector<Group> edge_groups{Group{0, 0, 1, 0, 0, 0}, Group{1, 0, 0, 0, 0, 0}};
    for (int m = 0; m < 8; ++m)
      for (int lim = 0; lim < 3; ++lim)
        for (int rev : {-1, 0, 1, 2}) edge_groups.push_back({2, m, lim, 0, rev, 0});
    for (const auto &g : edge_groups) {
      auto pack = edge_pack(g);
      try { run(g, 8, t, dir, &pack, "edges33_35"); }
      catch (const Halide::Error &e) { std::cerr << g.name() << " edges Halide: " << e.what() << '\n'; ++failed; }
      catch (const std::exception &e) { std::cerr << g.name() << " edges: " << e.what() << '\n'; ++failed; }
    }
    {
      Group g{0, 0, 1, 0, 0, 0};
      auto pack = mask_alpha_pack();
      try { run(g, int(pack.size()), t, dir, &pack, "alphawitness"); }
      catch (const Halide::Error &e) { std::cerr << "alphawitness Halide: " << e.what() << '\n'; ++failed; }
      catch (const std::exception &e) { std::cerr << "alphawitness: " << e.what() << '\n'; ++failed; }
    }
    {
      Group g{2, 7, 0, 0, 0, 0};
      auto pack = lr_zero_pack();
      try { run(g, int(pack.size()), t, dir, &pack, "lrzero"); }
      catch (const Halide::Error &e) { std::cerr << "lrzero Halide: " << e.what() << '\n'; ++failed; }
      catch (const std::exception &e) { std::cerr << "lrzero: " << e.what() << '\n'; ++failed; }
    }
  } catch (const Halide::Error &e) {
    std::cerr << e.what() << '\n'; ++failed;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n'; ++failed;
  }
  return failed ? 1 : 0;
}
