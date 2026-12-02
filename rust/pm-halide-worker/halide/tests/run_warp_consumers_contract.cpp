#include "../generator/graph/run_warp_consumers.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace rw = pixelmaster::graph::run_warp_consumers;
namespace ur = pixelmaster::graph::uv_remap;
using Halide::Expr;
using V2 = std::array<float, 2>;
using C4 = std::array<float, 4>;

// Row layout. Freeze GBA, previous BA and density GBA are never consumed; the
// *_INF switches poison them and must not affect validity.
enum F {
  UVX = 0, UVY = 1, MESHX = 2, MESHY = 3, LASTX = 4, LASTY = 5, RADIUS = 6, RADIUS2 = 7,
  PRESSURE = 8, DIRECTION = 9, DIFFX = 10, DIFFY = 11, DENSITY = 12, SLIDER = 13,
  SDX = 14, SDY = 15, AVGX = 16, AVGY = 17, MAG = 18, FREEZE_GBA_INF = 19, FREEZE_R_INF = 20,
  PREV_BA_INF = 21, DENSITY_R_INF = 22
};
constexpr int fields = 23;
constexpr float tolerance = 5e-5f;

struct Row { std::array<float, fields> f{}; };
struct Group { rw::Mode mode; int n; std::string id; };
struct Tap { int kind; V2 uv; C4 rgba; };
struct Expected { C4 rgba{}; V2 offset{}; bool discard = false, valid = true; std::vector<Tap> taps; };

void require(bool b, const std::string &s) { if (!b) throw std::runtime_error(s); }
uint32_t bits(float x) { uint32_t b; std::memcpy(&b, &x, 4); return b; }
void close(float a, float b, const std::string &where) {
  require(std::isfinite(a) && std::isfinite(b) && std::abs(double(a) - double(b)) <= tolerance,
          where + " absolute error > 5e-5: " + std::to_string(a) + " vs " + std::to_string(b));
}
std::string mode_name(rw::Mode m) {
  switch (m) {
    case rw::Mode::Forward: return "Forward";
    case rw::Mode::PushLeft: return "PushLeft";
    case rw::Mode::Reconstruct: return "Reconstruct";
    case rw::Mode::Smooth: return "Smooth";
    case rw::Mode::Twirl: return "Twirl";
    case rw::Mode::TwirlSlider: return "TwirlSlider";
    case rw::Mode::Pucker: return "Pucker";
    case rw::Mode::Bloat: return "Bloat";
    default: return "BloatSlider";
  }
}
bool early_mode(rw::Mode m) { return m == rw::Mode::Reconstruct || m == rw::Mode::Smooth; }
int trace_count(rw::Mode m) { return early_mode(m) ? 3 : 4; }

// Independent scalar oracle: every source arithmetic operation stores a volatile F32.
struct Oracle {
  bool valid = true;
  float use(float x) { valid = valid && std::isfinite(x); return x; }
  float add(float a, float b) { volatile float x = a + b; return use(x); }
  float sub(float a, float b) { volatile float x = a - b; return use(x); }
  float mul(float a, float b) { volatile float x = a * b; return use(x); }
  float div(float a, float b) { valid = valid && b != 0.f; volatile float x = a / b; return use(x); }
  float power(float a, float b) { valid = valid && a >= 0.f && !(a == 0.f && b <= 0.f); volatile float x = std::pow(a, b); return use(x); }
  float root(float a) { volatile float x = std::sqrt(a); return use(x); }
  float cosine(float a) { volatile float x = std::cos(a); return use(x); }
  float sine(float a) { volatile float x = std::sin(a); return use(x); }
  C4 fixture(int kind, V2 uv, const Row &r) {
    const float inf = std::numeric_limits<float>::infinity();
    if (kind == 0)
      return {add(add(.013f, mul(uv[0], .031f)), mul(uv[1], -.019f)),
              add(add(-.027f, mul(uv[0], -.023f)), mul(uv[1], .041f)),
              r.f[PREV_BA_INF] ? inf : add(add(.37f, mul(uv[0], .17f)), mul(uv[1], -.11f)),
              r.f[PREV_BA_INF] ? inf : add(add(.63f, mul(uv[0], -.09f)), mul(uv[1], .21f))};
    if (kind == 1) return {add(add(.17f, mul(uv[0], .31f)), mul(uv[1], .07f)), inf, -.7f, .8f};
    return {r.f[FREEZE_R_INF] ? inf : sub(add(.13f, mul(uv[0], .23f)), mul(uv[1], .17f)),
            r.f[FREEZE_GBA_INF] ? inf : .61f,
            r.f[FREEZE_GBA_INF] ? inf : -.31f,
            r.f[FREEZE_GBA_INF] ? inf : .89f};
  }
  C4 sample(int kind, V2 uv, const Row &r, int used, Expected &out) {
    use(uv[0]); use(uv[1]);
    Oracle fixture_math;
    C4 c = fixture_math.fixture(kind, uv, r);
    for (int j = 0; j < used; ++j) use(c[j]);
    out.taps.push_back({kind, uv, c});
    return c;
  }
  Expected run(const Row &r, const Group &g) {
    Expected out;
    const auto &f = r.f;
    V2 uv{use(f[UVX]), use(f[UVY])}, mesh{use(f[MESHX]), use(f[MESHY])}, last{use(f[LASTX]), use(f[LASTY])};
    float radius = use(f[RADIUS]);
    float dx = sub(mul(uv[0], mesh[0]), last[0]), dy = sub(mul(uv[1], mesh[1]), last[1]);
    float dl = root(add(mul(dx, dx), mul(dy, dy)));
    if (dl > radius) { // strict: discard, no output, nothing sampled
      out.discard = true; out.valid = valid; out.rgba = {0.f, 0.f, 0.f, 0.f}; out.offset = {0.f, 0.f};
      return out;
    }
    float radius2 = use(f[RADIUS2]);
    float d2 = div(mul(dl, dl), radius2);
    float density = sample(1, {d2, .5f}, r, 1, out)[0];
    float freeze = sample(2, uv, r, 1, out)[0];
    float mask = mul(freeze, use(f[DIRECTION]));
    float mag = use(f[MAG]);
    C4 prev = sample(0, uv, r, 2, out);
    V2 src{add(div(prev[0], mag), uv[0]), add(div(prev[1], mag), uv[1])};
    float pressure = use(f[PRESSURE]);
    const bool early = early_mode(g.mode);
    V2 dst;
    if (g.mode == rw::Mode::PushLeft || g.mode == rw::Mode::Forward) {
      V2 diff{use(f[DIFFX]), use(f[DIFFY])};
      float scale = mul(mul(density, pressure), mask);
      if (g.mode == rw::Mode::PushLeft)
        dst = {sub(uv[0], div(mul(diff[1], scale), mesh[1])),
               sub(uv[1], div(mul(mul(-1.f, diff[0]), scale), mesh[0]))};
      else
        dst = {sub(uv[0], div(mul(diff[0], scale), mesh[0])),
               sub(uv[1], div(mul(diff[1], scale), mesh[1]))};
    } else if (early) {
      float density3 = mul(density, add(1.f, mul(d2, d2)));
      float scale = mul(mul(density3, pressure), mask);
      if (g.mode == rw::Mode::Reconstruct)
        dst = {sub(src[0], mul(sub(src[0], uv[0]), scale)), sub(src[1], mul(sub(src[1], uv[1]), scale))};
      else {
        V2 sd{use(f[SDX]), use(f[SDY])}, avg{use(f[AVGX]), use(f[AVGY])};
        for (int k = 0; k < 2; ++k) {
          float factor = sub(power(1.5f, sd[k]), .9f);
          float diff = mul(sub(sub(src[k], uv[k]), avg[k]), scale);
          dst[k] = sub(src[k], mul(diff, factor));
        }
      }
    } else if (g.mode == rw::Mode::Twirl || g.mode == rw::Mode::TwirlSlider) {
      float density5 = mul(mul(density, sub(1.f, power(d2, 5.f))), add(1.f, mul(d2, d2)));
      float scale = mul(mul(density5, pressure), mask);
      if (g.mode == rw::Mode::Twirl) {
        float x = sub(mul(uv[0], mesh[0]), last[0]), y = sub(mul(uv[1], mesh[1]), last[1]);
        dst = {sub(uv[0], mul(div(-y, mesh[0]), scale)), sub(uv[1], mul(div(x, mesh[1]), scale))};
      } else {
        V2 center{div(last[0], mesh[0]), div(last[1], mesh[1])};
        float radian = mul(mul(.01745329252f, scale), use(f[SLIDER]));
        float x = sub(uv[0], center[0]), y = sub(uv[1], center[1]);
        float c = cosine(radian), s = sine(radian);
        dst = {add(add(center[0], mul(x, c)), mul(y, s)), add(sub(center[1], mul(x, s)), mul(y, c))};
      }
    } else if (g.mode == rw::Mode::Pucker) {
      float value = use(f[DENSITY]);
      float x = sub(uv[0], div(last[0], mesh[0])), y = sub(uv[1], div(last[1], mesh[1]));
      float inv = sub(1.f, div(dl, radius)); // dl == 0 is a selected singularity, no epsilon
      float scale = mul(mul(density, pressure), mask);
      float rate = sub(sub(1.f, power(inv, add(mul(sub(1.f, value), 30.f), 3.25f))),
                       mul(power(power(4.f, -inv), 2.f), sub(1.f, value)));
      V2 step;
      for (int k = 0; k < 2; ++k) {
        float d = k ? y : x;
        float maximum = mul(mul(sub(div(mul(radius, d), dl), d), mesh[k]), rate);
        step[k] = sub(div(maximum, mesh[k]), sub(src[k], uv[k]));
      }
      float dlr = sub(1.f, inv);
      if (dlr > .3391f) dlr = sub(add(mul(36.f, power(sub(add(dlr, .0694f), .4f), 2.f)), .25f), .0434f);
      else dlr = mul(.446f, power(dlr, .7f));
      dlr = mul(add(dlr, .1f), 2.f);
      dlr = sub(add(mul(value, dlr), 1.f), value);
      dst = {add(uv[0], mul(mul(step[0], scale), dlr)), add(uv[1], mul(mul(step[1], scale), dlr))};
    } else {
      float value = use(f[DENSITY]);
      float x = sub(mul(uv[0], mesh[0]), last[0]), y = sub(mul(uv[1], mesh[1]), last[1]);
      float scale = mul(mul(density, pressure), mask);
      float dlr = div(dl, radius);
      float rate = sub(1.f, power(dlr, add(mul(power(value, 2.f), 12.f), 2.5f)));
      V2 step{sub(mul(div(-x, mesh[0]), rate), sub(src[0], uv[0])),
              sub(mul(div(-y, mesh[1]), rate), sub(src[1], uv[1]))};
      float slider = g.mode == rw::Mode::BloatSlider ? use(f[SLIDER]) : 1.f;
      for (int k = 0; k < 2; ++k) {
        float delta = mul(step[k], scale);
        if (g.mode == rw::Mode::BloatSlider) delta = mul(delta, slider);
        dst[k] = add(uv[k], delta);
      }
    }
    V2 result = dst;
    if (!early) {
      V2 clamped{std::clamp(dst[0], 0.f, 1.f), std::clamp(dst[1], 0.f, 1.f)};
      C4 feedback = sample(0, clamped, r, 2, out);
      result = {add(clamped[0], div(feedback[0], mag)), add(clamped[1], div(feedback[1], mag))};
      for (int k = 0; k < 2; ++k)
        if (dst[k] >= 1.f) result[k] = sub(src[k], sub(uv[k], dst[k]));
        else if (dst[k] <= 0.f) result[k] = sub(src[k], sub(uv[k], dst[k]));
    }
    out.rgba = {sub(mul(result[0], mag), mul(uv[0], mag)),
                sub(mul(result[1], mag), mul(uv[1], mag)), 0.f, 1.f};
    out.offset = {sub(result[0], uv[0]), sub(result[1], uv[1])};
    out.valid = valid;
    return out;
  }
};

ur::RGBA fixture(int kind, Expr x, Expr y, Expr unused_gba_inf, Expr selected_inf, Expr previous_ba_inf) {
  ur::detail::Stage s;
  Expr inf(std::numeric_limits<float>::infinity());
  ur::RGBA c;
  if (kind == 0)
    c = {s.add(s.add(.013f, s.mul(x, .031f)), s.mul(y, -.019f)),
         s.add(s.add(-.027f, s.mul(x, -.023f)), s.mul(y, .041f)),
         Halide::select(previous_ba_inf != 0.f, inf, s.add(s.add(.37f, s.mul(x, .17f)), s.mul(y, -.11f))),
         Halide::select(previous_ba_inf != 0.f, inf, s.add(s.add(.63f, s.mul(x, -.09f)), s.mul(y, .21f)))};
  else if (kind == 1)
    c = {s.add(s.add(.17f, s.mul(x, .31f)), s.mul(y, .07f)), inf, Expr(-.7f), Expr(.8f)};
  else
    c = {Halide::select(selected_inf != 0.f, inf, s.sub(s.add(.13f, s.mul(x, .23f)), s.mul(y, .17f))),
         Halide::select(unused_gba_inf != 0.f, inf, Expr(.61f)),
         Halide::select(unused_gba_inf != 0.f, inf, Expr(-.31f)),
         Halide::select(unused_gba_inf != 0.f, inf, Expr(.89f))};
  for (auto &v : c) v = s.seal(v);
  return c;
}

std::vector<Row> rows(int n) {
  std::mt19937 rng(0x1209007);
  std::uniform_real_distribution<float> uv(.03f, .97f), signed_value(-1.f, 1.f), unit(.15f, .9f), sd(.05f, 1.1f);
  const float inf = std::numeric_limits<float>::infinity();
  const float mags[5] = {1.f, .5f, -1.75f, 2.75f, -.25f};
  std::vector<Row> out(n);
  for (int i = 0; i < n; ++i) {
    auto &f = out[i].f;
    f = {uv(rng), uv(rng), 13.f, 9.f, 6.5f, 4.5f, 7.f, 37.f, .3f * signed_value(rng),
         i % 2 ? -1.f : 1.f, 2.3f * signed_value(rng), 1.7f * signed_value(rng), unit(rng),
         73.f * signed_value(rng), sd(rng), -sd(rng), .4f * signed_value(rng),
         -.3f * signed_value(rng), mags[i % 5], 0.f, 0.f, 0.f, 0.f};
    if (i >= 33) continue;
    f[UVX] = .625f; f[UVY] = .5f; f[PRESSURE] = .23f; f[DIFFX] = 1.7f; f[DIFFY] = -.9f;
    f[DENSITY] = .61f; f[SLIDER] = -47.f; f[SDX] = .31f; f[SDY] = -.22f;
    f[AVGX] = .11f; f[AVGY] = -.13f; f[MAG] = 1.f; f[DIRECTION] = 1.f;
    switch (i) {
      case 0: f[UVX] = f[UVY] = .5f; break; // dl == 0 at the circle center.
      case 1: f[MESHX] = f[MESHY] = 1.f; f[LASTX] = f[LASTY] = .5f; f[RADIUS] = .25f; f[RADIUS2] = .73f; f[UVX] = .75f; break; // dl == radius stays inside; radius2 independent.
      case 2: f[MESHX] = f[MESHY] = 1.f; f[LASTX] = f[LASTY] = .5f; f[RADIUS] = std::nextafter(.25f, 0.f); f[RADIUS2] = .73f; f[UVX] = .75f; break; // nextafter below radius: discard.
      case 3: f[MESHX] = f[MESHY] = 1.f; f[LASTX] = f[LASTY] = .5f; f[RADIUS] = std::nextafter(.25f, 1.f); f[RADIUS2] = .73f; f[UVX] = .75f; break; // nextafter above: inside.
      case 4: f[RADIUS] = .01f; f[RADIUS2] = 0.f; f[PRESSURE] = f[DIRECTION] = f[DIFFX] = f[DIFFY] = inf;
        f[DENSITY] = f[SLIDER] = f[SDX] = f[SDY] = f[AVGX] = f[AVGY] = inf; f[MAG] = 0.f;
        f[FREEZE_GBA_INF] = f[FREEZE_R_INF] = f[DENSITY_R_INF] = f[PREV_BA_INF] = 1.f; break; // outside: all inside poison ignored.
      case 5: f[DIRECTION] = -1.f; break;
      case 6: f[DIFFX] = -2.9f; f[DIFFY] = 3.7f; f[SLIDER] = -83.f; break;
      case 7: f[PREV_BA_INF] = 1.f; break; // previous BA is never consumed.
      case 8: f[RADIUS2] = 0.f; break;
      case 9: f[FREEZE_GBA_INF] = 1.f; break; // freeze GBA poison ignored.
      case 10: f[FREEZE_R_INF] = 1.f; break;
      case 11: f[SLIDER] = inf; break;
      case 12: f[DENSITY] = inf; break;
      case 13: f[DIFFX] = f[DIFFY] = inf; break;
      case 14: f[DENSITY_R_INF] = 1.f; break;
      case 15: f[MESHX] = 0.f; break;
      case 16: f[UVX] = 0.f; f[UVY] = 1.f; f[PRESSURE] = 45.f; f[DIFFX] = -37.f; f[DIFFY] = 31.f; f[SLIDER] = 191.f; f[RADIUS] = 20.f; break;
      case 17: f[UVX] = 1.f; f[UVY] = 0.f; f[PRESSURE] = 45.f; f[DIFFX] = 37.f; f[DIFFY] = -31.f; f[SLIDER] = -191.f; f[RADIUS] = 20.f; break;
      case 18: f[PRESSURE] = -45.f; f[DIFFX] = -37.f; f[DIFFY] = 31.f; f[SLIDER] = 191.f; f[RADIUS] = 20.f; break;
      case 19: f[RADIUS2] = -37.f; break; // negative d2rate: Twirl pow domain.
      case 20: f[PRESSURE] = 0.f; f[DIRECTION] = -1.f; f[SLIDER] = 0.f; f[PREV_BA_INF] = 1.f; break;
      case 21: f[RADIUS] = 0.f; f[UVX] = f[UVY] = .5f; break; // dl == radius == 0 is inside.
      case 22: f[RADIUS] = -.1f; f[RADIUS2] = 0.f; f[MAG] = 0.f; break; // negative radius: always discard.
      case 23: f[MAG] = 0.f; break;
      case 24: f[UVX] = inf; break;
      case 25: f[RADIUS] = inf; break;
      case 26: f[RADIUS2] = inf; break;
      case 27: f[DIRECTION] = inf; break;
      case 28: f[MESHX] = f[MESHY] = 1.f; f[LASTX] = f[LASTY] = 0.f; f[RADIUS] = 1.f; f[UVX] = .3391f; f[UVY] = 0.f; break;
      case 29: f[MESHX] = f[MESHY] = 1.f; f[LASTX] = f[LASTY] = 0.f; f[RADIUS] = 1.f; f[UVX] = .3391001f; f[UVY] = 0.f; break;
      case 30: f[DENSITY] = -.3f; break; // GLSL pow on a negative base is undefined.
      case 31: f[UVX] = std::nextafter(.625f, 1.f); f[DIFFX] = f[DIFFY] = 0.f; f[PRESSURE] = 0.f; break;
      default: f[MAG] = -2.5f; f[PRESSURE] = 0.f; f[DIRECTION] = -1.f; f[SLIDER] = 0.f; break;
    }
  }
  return out;
}

struct ArithmeticIR : Halide::Internal::IRGraphVisitor {
  using IRGraphVisitor::visit;
  void visit(const Halide::Internal::Call *op) override {
    require(op->name != "require" && op->name.find("requirement_failed") == std::string::npos,
            "device requirement in arithmetic IR");
    if (op->name == "llvm.nvvm.d2f.rn" || op->name == "convert_float_rte")
      require(op->args.size() == 1 && op->args[0].type() == Halide::Float(64),
              "d2f intrinsic received non-F64 argument");
    IRGraphVisitor::visit(op);
  }
};
void schedule(Halide::Func &f, Halide::Var x, const Halide::Target &target) {
  if (target.has_gpu_feature()) {
    Halide::Var block, lane;
    f.gpu_tile(x, block, lane, 8, Halide::TailStrategy::GuardWithIf);
  } else f.vectorize(x, 8, Halide::TailStrategy::GuardWithIf);
}
void dump(const std::filesystem::path &path, const std::vector<float> &v) {
  std::ofstream stream(path, std::ios::binary);
  require(bool(stream), "create artifact");
  stream.write(reinterpret_cast<const char *>(v.data()), std::streamsize(v.size() * sizeof(float)));
  require(bool(stream), "write artifact");
}

void run_group(const Group &g, const Halide::Target &target, const std::filesystem::path &dir) {
  auto data = rows(g.n);
  Halide::Buffer<float> input(g.n, fields);
  for (int i = 0; i < g.n; ++i) for (int j = 0; j < fields; ++j) input(i, j) = data[i].f[j];
  Halide::Var x("row"), c("lane");
  auto f = [&](int j) -> Expr { return input(x, j); };
  rw::Parameters p;
  p.mesh_size = {f(MESHX), f(MESHY)};
  p.point_last = {f(LASTX), f(LASTY)};
  p.point_diff = {f(DIFFX), f(DIFFY)};
  p.diff_sd = {f(SDX), f(SDY)};
  p.diff_avg = {f(AVGX), f(AVGY)};
  p.radius = f(RADIUS); p.radius2 = f(RADIUS2); p.pressure = f(PRESSURE);
  p.warp_direction = f(DIRECTION); p.density_value = f(DENSITY); p.slider_value = f(SLIDER);
  p.mag_factor = f(MAG);
  struct Trace { int kind; std::array<Expr, 6> values; };
  std::vector<Trace> trace;
  auto callback = [&](int kind) -> ur::Sampler {
    return [&, kind](Expr u, Expr v) {
      auto a = fixture(kind, u, v, f(FREEZE_GBA_INF), f(FREEZE_R_INF), f(PREV_BA_INF));
      trace.push_back({kind, {u, v, a[0], a[1], a[2], a[3]}});
      return a;
    };
  };
  auto result = rw::run_warp(callback(0), callback(1), callback(2), {f(UVX), f(UVY)}, p, g.mode);
  std::vector<Expr> lanes;
  for (int j = 0; j < fields; ++j) lanes.push_back(f(j));
  lanes.insert(lanes.end(), result.rgba.begin(), result.rgba.end());
  lanes.insert(lanes.end(), result.offset_uv.begin(), result.offset_uv.end());
  lanes.push_back(Halide::cast<float>(result.valid));
  lanes.push_back(Halide::cast<float>(result.discard));
  const int rgba_base = fields, offset_base = fields + 4, valid_lane = fields + 6,
            discard_lane = fields + 7, trace_base = fields + 8;
  for (auto &t : trace) lanes.insert(lanes.end(), t.values.begin(), t.values.end());
  ArithmeticIR inspect;
  for (const Expr &v : lanes) v.accept(&inspect);
  require(trace.size() == size_t(trace_count(g.mode)), "constructed callback count");
  Halide::Func output;
  output(x, c) = Halide::mux(c, lanes);
  output.bound(c, 0, int(lanes.size()));
  schedule(output, x, target);
  Halide::Buffer<float> actual = output.realize({g.n, int(lanes.size())}, target);
  actual.copy_to_host();

  std::vector<float> exported(g.n * lanes.size()), oracle_valid(g.n), oracle_discard(g.n),
      raw(g.n * fields), active_counts(g.n * 3);
  std::vector<std::string> errors;
  int valid = 0, invalid = 0, discarded = 0, bit_checks = 0;
  for (int i = 0; i < g.n; ++i) {
    for (size_t j = 0; j < lanes.size(); ++j) exported[i * lanes.size() + j] = actual(i, int(j));
    for (int j = 0; j < fields; ++j) raw[i * fields + j] = input(i, j);
    Oracle oracle;
    Expected expected = oracle.run(data[i], g);
    oracle_valid[i] = expected.valid ? 1.f : 0.f;
    oracle_discard[i] = expected.discard ? 1.f : 0.f;
    for (const Tap &t : expected.taps) ++active_counts[i * 3 + t.kind];
    try {
      require(actual(i, valid_lane) == (expected.valid ? 1.f : 0.f), "valid differs at row " + std::to_string(i));
      require(actual(i, discard_lane) == (expected.discard ? 1.f : 0.f), "discard differs at row " + std::to_string(i));
      if (!expected.valid) {
        ++invalid;
        bool rejected = false;
        try { rw::check_valid(actual(i, valid_lane) != 0.f); } catch (const std::invalid_argument &) { rejected = true; }
        require(rejected, "host accepted invalid readback");
        continue;
      }
      ++valid;
      rw::check_valid(actual(i, valid_lane) != 0.f);
      for (int j = 0; j < fields; ++j) require(bits(actual(i, j)) == bits(data[i].f[j]), "exported input bits");
      if (expected.discard) {
        ++discarded;
        require(expected.taps.empty(), "discard row sampled outside math");
        for (int j = 0; j < 4; ++j) { require(bits(actual(i, rgba_base + j)) == bits(0.f), "discard RGBA is not zero"); ++bit_checks; }
        for (int j = 0; j < 2; ++j) { require(bits(actual(i, offset_base + j)) == bits(0.f), "discard offset is not zero"); ++bit_checks; }
        continue;
      }
      for (int j = 0; j < 4; ++j) close(actual(i, rgba_base + j), expected.rgba[j], "rgba row " + std::to_string(i));
      for (int j = 0; j < 2; ++j) close(actual(i, offset_base + j), expected.offset[j], "offset row " + std::to_string(i));
      require(bits(actual(i, rgba_base + 2)) == bits(0.f), "B is not positive zero");
      require(bits(actual(i, rgba_base + 3)) == bits(1.f), "A is not one");
      bit_checks += 2;
      for (size_t t = 0; t < expected.taps.size(); ++t) {
        const Tap &tap = expected.taps[t];
        require(trace[t].kind == tap.kind, "callback order differs");
        for (int j = 0; j < 2; ++j)
          close(actual(i, trace_base + 6 * int(t) + j), tap.uv[j], "callback coordinate");
        for (int j = 0; j < 4; ++j) {
          float a = actual(i, trace_base + 6 * int(t) + 2 + j), b = tap.rgba[j];
          if (std::isfinite(b)) close(a, b, "callback RGBA");
          else require(bits(a) == bits(b), "unused callback channel bits");
        }
      }
    } catch (const Halide::Error &e) {
      errors.push_back("row " + std::to_string(i) + " Halide: " + e.what());
    } catch (const std::exception &e) {
      errors.push_back("row " + std::to_string(i) + ": " + e.what());
    }
  }
  dump(dir / (g.id + ".actual.f32"), exported);
  dump(dir / (g.id + ".input.f32"), raw);
  dump(dir / (g.id + ".oracle-valid.f32"), oracle_valid);
  dump(dir / (g.id + ".oracle-discard.f32"), oracle_discard);
  dump(dir / (g.id + ".oracle-active-callback-counts.f32"), active_counts);
  std::ofstream metadata(dir / (g.id + ".json"));
  metadata << "{\"mode\":\"" << mode_name(g.mode) << "\",\"rows\":" << g.n << ",\"lanes\":" << lanes.size()
           << ",\"valid\":" << valid << ",\"invalid\":" << invalid << ",\"discarded\":" << discarded
           << ",\"constant_bit_checks\":" << bit_checks << ",\"errors\":" << errors.size()
           << ",\"layout\":\"input[23],RGBA[4],offsetUV[2],valid[1],discard[1],callback(coords[2],RGBA[4])*count;"
              "callbacks=previous(UV),density,freeze[,previous(clamped)];oracle-active-counts=previous,density,freeze\"}\n";
  for (const auto &e : errors) std::cerr << g.id << " " << e << '\n';
  require(errors.empty(), "group row failures: " + std::to_string(errors.size()));
}

void type_guards() {
  auto good = [](Expr, Expr) -> ur::RGBA { return {Expr(.1f), Expr(.2f), Expr(.3f), Expr(.4f)}; };
  auto rejects = [](auto fn) {
    bool rejected = false;
    try { fn(); } catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "missing host ABI guard");
  };
  Expr ramp = Halide::Internal::Cast::make(Halide::Float(32, 4),
      Halide::Internal::Ramp::make(Expr(0), Expr(1), 4));
  for (Expr bad : {Expr(1), Halide::cast<double>(1.f), ramp}) {
    for (int field = 0; field < 19; ++field) {
      rw::Parameters p;
      ur::UVExpr uv{Expr(.3f), Expr(.4f)};
      if (field < 2) uv[field] = bad;
      else if (field < 4) p.mesh_size[field - 2] = bad;
      else if (field < 6) p.point_last[field - 4] = bad;
      else if (field < 8) p.point_diff[field - 6] = bad;
      else if (field == 8) p.radius = bad;
      else if (field == 9) p.radius2 = bad;
      else if (field == 10) p.pressure = bad;
      else if (field == 11) p.warp_direction = bad;
      else if (field == 12) p.density_value = bad;
      else if (field == 13) p.slider_value = bad;
      else if (field == 14) p.mag_factor = bad;
      else if (field < 17) p.diff_sd[field - 15] = bad;
      else p.diff_avg[field - 17] = bad;
      rejects([&] { rw::run_warp(good, good, good, uv, p, rw::Mode::Smooth); });
    }
    for (int kind = 0; kind < 3; ++kind) for (int channel = 0; channel < 4; ++channel) {
      auto callback = [&](Expr, Expr) -> ur::RGBA {
        ur::RGBA c{Expr(.1f), Expr(.2f), Expr(.3f), Expr(.4f)};
        c[channel] = bad;
        return c;
      };
      rejects([&] {
        rw::run_warp(kind == 0 ? ur::Sampler(callback) : good,
                     kind == 1 ? ur::Sampler(callback) : good,
                     kind == 2 ? ur::Sampler(callback) : good,
                     {Expr(.3f), Expr(.4f)}, {}, rw::Mode::Forward);
      });
    }
  }
  rejects([&] { rw::run_warp(good, good, good, {Expr(.3f), Expr(.4f)}, {}, static_cast<rw::Mode>(99)); });
  for (int kind = 0; kind < 3; ++kind)
    rejects([&] {
      rw::run_warp(kind == 0 ? ur::Sampler{} : good, kind == 1 ? ur::Sampler{} : good,
                   kind == 2 ? ur::Sampler{} : good, {Expr(.3f), Expr(.4f)}, {}, rw::Mode::Forward);
    });
  rejects([&] { rw::check_valid(false); });
  ArithmeticIR inspect;
  bool rejected = false;
  try {
    Halide::Internal::Call::make(Halide::Float(32), "llvm.nvvm.d2f.rn", {Expr(1.f)},
                                 Halide::Internal::Call::Extern).accept(&inspect);
  } catch (const std::exception &) { rejected = true; }
  require(rejected, "negative IR check did not reject F32 d2f");
  rejected = false;
  try {
    Halide::Internal::Call::make(Halide::Float(32), "require", {Expr(1.f)},
                                 Halide::Internal::Call::Extern).accept(&inspect);
  } catch (const std::exception &) { rejected = true; }
  require(rejected, "negative IR check did not reject device require");
}

int main(int argc, char **argv) {
  if (argc != 3) { std::cerr << "usage: run_warp_contract cpu|cuda|opencl ARTIFACT_DIRECTORY\n"; return 2; }
  std::string backend = argv[1];
  std::filesystem::path dir = argv[2];
  std::filesystem::create_directories(dir);
  Halide::Target target = Halide::get_host_target().with_feature(Halide::Target::StrictFloat);
  if (backend == "cuda") {
    target.set_feature(Halide::Target::CUDA);
    target.set_feature(Halide::Target::CUDACapability86);
  } else if (backend == "opencl") {
    target.set_feature(Halide::Target::OpenCL);
    target.set_feature(Halide::Target::CLDoubles);
  } else if (backend != "cpu") { std::cerr << "invalid backend\n"; return 2; }
  int failures = 0, groups = 0;
  auto collect = [&](const std::string &id, auto fn) {
    ++groups;
    try { fn(); std::cout << id << " PASS\n"; }
    catch (const Halide::Error &e) { ++failures; std::cerr << id << " HALIDE_ERROR " << e.what() << '\n'; }
    catch (const std::exception &e) { ++failures; std::cerr << id << " FAIL " << e.what() << '\n'; }
  };
  collect("host-types-and-negative-IR", type_guards);
  for (int mode = 0; mode < 9; ++mode)
    for (int n : {7, 8, 9, 4129}) {
      Group g{static_cast<rw::Mode>(mode), n,
              mode_name(static_cast<rw::Mode>(mode)) + "-N" + std::to_string(n)};
      collect(g.id, [&] { run_group(g, target, dir); });
    }
  std::ofstream summary(dir / "summary.json");
  summary << "{\"backend\":\"" << backend << "\",\"groups\":" << groups << ",\"failures\":" << failures
          << ",\"absolute_tolerance\":0.00005,\"relative_tolerance\":0,\"row_counts\":[7,8,9,4129],"
             "\"transcendentals\":\"native-F32-unmodified; future precision frontier\"}\n";
  return failures ? 1 : 0;
}
