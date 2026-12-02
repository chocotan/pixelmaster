#include "../generator/graph/bright_eye_controls.h"
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <random>
#include <string>

namespace be = pixelmaster::graph::bright_eye_controls;
namespace {
uint64_t control_lanes = 0, parent_lanes = 0, parent_overflows = 0, rejections = 0;
void require(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
uint32_t bits(float x) { uint32_t b; std::memcpy(&b, &x, 4); return b; }
float from_bits(uint32_t b) { float x; std::memcpy(&x, &b, 4); return x; }
struct FloatingState {
  fenv_t environment{};
  unsigned csr = _mm_getcsr();
  FloatingState() {
    require(std::fegetenv(&environment) == 0, "save fenv");
    require(std::fesetround(FE_TONEAREST) == 0, "set RNE");
    _mm_setcsr(_mm_getcsr() & ~(_MM_ROUND_MASK | (1u << 15) | (1u << 6)));
  }
  ~FloatingState() { std::fesetenv(&environment); _mm_setcsr(csr); }
};
template<class F> void rejects(F f) {
  bool rejected = false;
  try { f(); } catch (const std::invalid_argument &) { rejected = true; }
  require(rejected, "unsupported domain was accepted"); ++rejections;
}
// Newly compiled SSE source oracle, never original machine-code execution.
float source_remap(float value) {
  if (!(value >= 0.0f && value <= 1.0f)) return value;
  float width = 1.0f, span = 1.0f;
  const float zero = 0.0f;
  asm volatile("subss %[z], %[v]\n\tsubss %[z], %[w]\n\tdivss %[w], %[v]\n\t"
               "subss %[z], %[s]\n\tmulss %[v], %[s]\n\taddss %[z], %[s]"
               : [v] "+&x"(value), [w] "+&x"(width), [s] "+&x"(span) : [z] "x"(zero));
  return span;
}
float source_multiply(float a, float b) {
  asm volatile("mulss %1, %0" : "+x"(a) : "x"(b)); return a;
}
constexpr uint32_t default_bits[]{0x3f800000,0x3f4ccccc,0x3f800000,0x3f4ccccc,
                                  0x3f800000,0x3f4ccccc,0x3f4ccccc,0x3f4ccccc};
using FlagMap = std::map<int, float>;
void controls(const be::OptionalDegrees &face, const be::OptionalDegrees &global) {
  FlagMap g;
  std::map<int, FlagMap> people{{-3, {{8034, 999.0f}}}, {17, {}}};
  for (size_t i = 0; i < 8; ++i) {
    if (face[i]) people[17].emplace(8034 + i, *face[i]);
    if (global[i]) g.emplace(8034 + i, *global[i]);
  }
  const auto actual = be::build_selected_degrees_nearest_even(face, global);
  be::Degrees expected{}; // initial vector is overwritten by every selected record.
  for (size_t i = 0; i < 8; ++i) {
    const int flag = 8034 + i;
    auto p = people.at(17).find(flag), q = g.find(flag);
    const float value = p != people.at(17).end() ? p->second :
                        q != g.end() ? q->second : from_bits(default_bits[i]);
    expected[i] = source_remap(value);
    // Exercise one of the original all-one demographic branches; zero can be skipped.
    if (expected[i] != 0.0f) expected[i] = source_multiply(expected[i], 1.0f);
    require(bits(actual[i]) == bits(expected[i]), "map precedence/remap bits differ"); ++control_lanes;
  }
}
std::optional<be::ParentAlphas> parent_reference(const be::Degrees &degrees, be::FactorMetadata m,
    be::ParentAlphas shelter, bool extra, bool force) {
  // Actual parser map keys; unrelated key 0 is absent from selected fresh side maps.
  const std::array<std::map<int,float>,2> factors{{{{1,1.0f},{3,from_bits(0x3f333333)}},
                                                 {{2,1.0f},{3,from_bits(0x3f333333)}}}};
  const std::map<int,float> supplied{{1,m.left_backlight},{2,m.right_backlight},{3,m.blur}};
  be::ParentAlphas result{degrees[0], degrees[4]};
  for (size_t eye = 0; eye < 2; ++eye) {
    for (const auto &[key, factor] : factors[eye]) {
      const float metadata = supplied.at(key);
      if (metadata >= 1.0f) continue;
      const float product = source_multiply(factor, metadata);
      if (!std::isfinite(product)) return std::nullopt;
      result[eye] = source_multiply(result[eye], product);
      if (!std::isfinite(result[eye])) return std::nullopt;
    }
    if (extra && !force) continue;
    result[eye] = source_multiply(result[eye], shelter[eye]);
    if (!std::isfinite(result[eye])) return std::nullopt;
  }
  return result;
}
void parents(const be::Degrees &degrees, be::FactorMetadata m, be::ParentAlphas shelter, bool extra, bool force) {
  const auto expected = parent_reference(degrees, m, shelter, extra, force);
  if (!expected) {
    rejects([&] { be::selected_parent_alphas_nearest_even(degrees,m,shelter,extra,force); });
    ++parent_overflows; return;
  }
  const auto actual = be::selected_parent_alphas_nearest_even(degrees,m,shelter,extra,force);
  for (size_t i = 0; i < 2; ++i) {
    require(bits(actual[i]) == bits((*expected)[i]), "parent staged SSE bits differ"); ++parent_lanes;
  }
}
void run() {
  const be::OptionalDegrees absent{};
  const auto defaults = be::build_selected_degrees_nearest_even(absent,absent);
  for (size_t i = 0; i < 8; ++i) require(bits(defaults[i]) == default_bits[i], "selected default bits");
  require(bits(0.8f) != default_bits[1], "default witness");
  const std::array<uint32_t,20> edges{0,0x80000000,1,0x80000001,2,0x80000002,0x007fffff,
      0x807fffff,0x00800000,0x80800000,0x3f7fffff,0x3f800000,0x3f800001,0x3f4ccccc,
      0x3f4ccccd,0x40000000,0xbf800000,0x7f7fffff,0xff7fffff,0x3eaaaaab};
  for (size_t lane = 0; lane < 8; ++lane) for (uint32_t b : edges) {
    be::OptionalDegrees f{},g{};
    f[lane] = from_bits(b); g[lane] = 0.625f; controls(f,g);
    f[lane].reset(); g[lane] = from_bits(b); controls(f,g);
  }
  be::OptionalDegrees zeros{}, globals{};
  for (size_t i=0;i<8;++i) { zeros[i] = -0.0f; globals[i] = 0.9f; }
  const auto zero_result = be::build_selected_degrees_nearest_even(zeros,globals);
  for (float x : zero_result) require(bits(x) == 0, "explicit -0 must select then remap to +0");
  for (unsigned fmask=0; fmask<256; ++fmask) for (unsigned gmask=0; gmask<256; ++gmask) {
    be::OptionalDegrees f{},g{};
    for (size_t i=0;i<8;++i) {
      if (fmask & (1u<<i)) f[i]=from_bits(edges[(fmask+i)%edges.size()]);
      if (gmask & (1u<<i)) g[i]=from_bits(edges[(gmask+3*i+1)%edges.size()]);
    }
    controls(f,g);
  }
  std::mt19937 random(0x80348041);
  auto finite_random = [&] {
    uint32_t b=random(); if ((b & 0x7f800000)==0x7f800000) b ^= 0x00800000;
    return from_bits(b);
  };
  for (int n=0;n<10000;++n) {
    be::OptionalDegrees f{},g{};
    for (size_t i=0;i<8;++i) {
      const unsigned mask=random(); const float a=finite_random(),b=finite_random();
      if (mask&1) f[i]=a;
      if (mask&2) g[i]=b;
    }
    controls(f,g);
  }
  const std::array<float,11> metadata{0.0f,-0.0f,from_bits(1),from_bits(0x80000001),0.5f,
      from_bits(0x3f7fffff),1.0f,from_bits(0x3f800001),2.0f,-0.5f,-2.0f};
  for (float left : metadata) for (float right : metadata) for (float blur : metadata)
    for (unsigned flags=0;flags<4;++flags) for (size_t i : {size_t(0),size_t(1),size_t(2),size_t(17),size_t(18)}) {
      auto d=defaults; d[0]=from_bits(edges[i]); d[4]=from_bits(edges[(i+1)%edges.size()]);
      parents(d,{left,right,blur},{-0.5f,0.25f},flags&1,flags&2);
    }
  for (int n=0;n<10000;++n) {
    auto d=defaults; d[0]=finite_random(); d[4]=finite_random();
    const unsigned flags=random();
    const be::FactorMetadata m{metadata[random()%metadata.size()],metadata[random()%metadata.size()],
                               metadata[random()%metadata.size()]};
    const be::ParentAlphas shelter{finite_random(),finite_random()};
    parents(d,m,shelter,flags&1,flags&2);
  }
  const auto bypass=be::selected_parent_alphas_nearest_even(defaults,{1,1,1},{0.25f,0.5f},true,false);
  require(bits(bypass[0])==0x3f800000 && bits(bypass[1])==0x3f800000, "blur=1 must skip factor .7; no Silk opacity");
  auto changed=defaults; changed[1]=-7; changed[2]=9; changed[3]=0; changed[5]=2; changed[6]=-3; changed[7]=17;
  const auto children=be::selected_parent_alphas_nearest_even(changed,{0.5f,0.25f,0.5f},{1,1},true,false);
  const auto original=be::selected_parent_alphas_nearest_even(defaults,{0.5f,0.25f,0.5f},{1,1},true,false);
  require(children==original && children[0]==2*children[1], "child independence / separate eye backlights");
  changed[0]=0;
  const auto left_changed=be::selected_parent_alphas_nearest_even(changed,{0.5f,0.25f,0.5f},{1,1},true,false);
  require(left_changed[0]==0 && bits(left_changed[1])==bits(original[1]), "per-eye independence");
  parents(defaults,{-from_bits(0x7f7fffff),1,1},{1,1},true,false);
  auto huge=defaults; huge[0]=from_bits(0x7f7fffff);
  parents(huge,{-2,1,1},{1,1},true,false); // overflow in degree product.
  parents(defaults,{1,1,1},{from_bits(0x7f7fffff),1},false,false);
  parents(huge,{1,1,1},{2,1},false,false); // overflow in shelter product.
  const float nan=std::numeric_limits<float>::quiet_NaN(), inf=std::numeric_limits<float>::infinity();
  for (float bad : {nan,inf,-inf}) {
    auto f=absent; f[3]=bad;
    rejects([&]{be::build_selected_degrees_nearest_even(f,absent);});
    rejects([&]{be::build_selected_degrees_nearest_even(absent,f);});
    rejects([&]{be::selected_parent_alphas_nearest_even(defaults,{bad,1,1},{1,1},true,false);});
    rejects([&]{be::selected_parent_alphas_nearest_even(defaults,{1,bad,1},{1,1},true,false);});
    rejects([&]{be::selected_parent_alphas_nearest_even(defaults,{1,1,bad},{1,1},true,false);});
    auto d=defaults; d[4]=bad;
    rejects([&]{be::selected_parent_alphas_nearest_even(d,{1,1,1},{1,1},true,false);});
    rejects([&]{be::selected_parent_alphas_nearest_even(defaults,{1,1,1},{bad,1},false,false);});
    const auto unused=be::selected_parent_alphas_nearest_even(defaults,{1,1,1},{bad,bad},true,false);
    require(unused==bypass, "bypassed shelter must remain unused");
  }
  const unsigned csr=_mm_getcsr();
  for (int mode : {FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}) {
    require(std::fesetround(mode)==0,"set incompatible fenv");
    rejects([&]{be::build_selected_degrees_nearest_even(absent,absent);});
    rejects([&]{be::selected_parent_alphas_nearest_even(defaults,{1,1,1},{1,1},true,false);});
    std::fesetround(FE_TONEAREST); _mm_setcsr(csr);
  }
  for (unsigned mode : {unsigned(_MM_ROUND_DOWN),unsigned(_MM_ROUND_UP),unsigned(_MM_ROUND_TOWARD_ZERO),
                         1u<<15,1u<<6,(1u<<15)|(1u<<6)}) {
    _mm_setcsr(csr|mode);
    rejects([&]{be::build_selected_degrees_nearest_even(absent,absent);});
    rejects([&]{be::selected_parent_alphas_nearest_even(defaults,{1,1,1},{1,1},true,false);});
    _mm_setcsr(csr);
  }
  require(parent_overflows>0,"overflow coverage");
}
} // namespace
int main() {
  const int rounding=std::fegetround(); const unsigned csr=_mm_getcsr();
  try {
    { FloatingState state; run(); }
    require(std::fegetround()==rounding && _mm_getcsr()==csr,"floating state restoration");
    std::cout << "{\"status\":\"PASS\",\"oracle\":\"newly_compiled_source_SSE_only\",\"control_lanes\":"
              << control_lanes << ",\"parent_lanes\":" << parent_lanes << ",\"parent_overflow_rejections\":"
              << parent_overflows << ",\"total_rejections\":" << rejections << ",\"floating_state_restored\":true}\n";
    return 0;
  } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
