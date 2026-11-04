#pragma once

#include "Halide.h"

#include <array>
#include <stdexcept>

namespace pixelmaster::graph::silkworm {

using Halide::Expr;
using RGB = std::array<Expr, 3>;
using RGBA = std::array<Expr, 4>;

// Names describe GLSL defines, not the unverified native host ChannelType enum.
enum class ShaderChannels {
  DefaultR, R, G, B, A, RG, RB, RA, GB, GA, BA, RGB, RGA, RBA, GBA, RGBA
};

struct Uniforms {
  Expr alpha, normal_factor;
  RGB gamma_factor;
};

inline Expr weight(const RGBA &sampled_mask, ShaderChannels channels) {
  unsigned bits;
  switch (channels) {
  case ShaderChannels::DefaultR:
  case ShaderChannels::R: bits = 1; break;
  case ShaderChannels::G: bits = 2; break;
  case ShaderChannels::B: bits = 4; break;
  case ShaderChannels::A: bits = 8; break;
  case ShaderChannels::RG: bits = 3; break;
  case ShaderChannels::RB: bits = 5; break;
  case ShaderChannels::RA: bits = 9; break;
  case ShaderChannels::GB: bits = 6; break;
  case ShaderChannels::GA: bits = 10; break;
  case ShaderChannels::BA: bits = 12; break;
  case ShaderChannels::RGB: bits = 7; break;
  case ShaderChannels::RGA: bits = 11; break;
  case ShaderChannels::RBA: bits = 13; break;
  case ShaderChannels::GBA: bits = 14; break;
  case ShaderChannels::RGBA: bits = 15; break;
  default: throw std::invalid_argument("invalid SilkWorm shader channel selection");
  }
  Expr sum;
  for (unsigned c = 0; c < 4; ++c) {
    if (bits & (1u << c)) {
      sum = sum.defined() ? sum + sampled_mask[c] : sampled_mask[c];
    }
  }
  return (bits & (bits - 1)) ? Halide::clamp(sum, 0.0f, 1.0f) : sum;
}

// Caller supplies original samples/weights and valid GLSL pow inputs. No UV,
// mask construction, color conversion, uniform clamp or native binding is inferred.
inline RGBA enhance(const RGBA &src, Expr normal_mask_weight,
                    Expr gamma_mask_weight, const Uniforms &u) {
  Expr nw = normal_mask_weight * u.alpha;
  Expr gw = gamma_mask_weight * u.alpha;
  RGBA result = src;
  for (int c = 0; c < 3; ++c) {
    Expr normal = src[c] * (1.0f - nw) + src[c] * u.normal_factor * nw;
    Expr before_gamma = Halide::select(nw > 0.01f, normal, src[c]);
    // Original gamma reads src, while its mix starts from the normal result.
    Expr gamma = before_gamma * (1.0f - gw) + Halide::pow(src[c], u.gamma_factor[c]) * gw;
    result[c] = Halide::select(gw > 0.01f, gamma, before_gamma);
  }
  return result;
}

inline RGBA apply(const RGBA &src, const RGBA &sampled_mask, const Uniforms &u,
                  ShaderChannels normal = ShaderChannels::DefaultR,
                  ShaderChannels gamma = ShaderChannels::DefaultR) {
  return enhance(src, weight(sampled_mask, normal), weight(sampled_mask, gamma), u);
}

} // namespace pixelmaster::graph::silkworm
