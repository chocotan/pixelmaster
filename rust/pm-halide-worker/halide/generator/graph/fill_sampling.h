#pragma once
#include "mask_consumers.h"
#include "uv_remap.h"

// Provided-input consumers for LiquifyWarp.frag and MaskEmergence.frag.
// No producer, pose, model, NN, template or geometry is implemented: input UV,
// scalar uniforms and both textures are supplied by the caller.
namespace pixelmaster::graph::fill_sampling {
using uv_remap::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;

// Call on a host-exported validity value; no kernel-side require/error handler.
inline void check_valid(bool valid) {
  if (!valid) throw std::domain_error("fill sampling: selected F32/domain invalid");
}

// Source #if switches. catmull_rom means DEF_CATMULL_ROM, so tex_size is
// u_Width/u_Height; warp_filed keeps the plaintext's FILED spelling.
struct Flags {
  bool warp_filed = false;
  bool pin_edges = false;
  bool only_fill_edges = false;
  bool catmull_rom = false;
};

// white is the source's non-rendered branch (exact 1,1,1,1). It is returned so
// the caller/contract can classify bits without recomputing the gate.
struct Result { RGBA rgba; UVExpr sample_uv; Expr valid; Expr white; };

namespace detail {
using Stage = uv_remap::detail::Stage;
inline void sampler_present(const Sampler &s) {
  if (!s) throw std::invalid_argument("fill sampling: missing sampler");
}
} // namespace detail

// LiquifyWarp.frag main, in source order:
//   texCoord = uv; if USE_WARP_FILED_TEX
//     texCoord += texture2D(s_texWarpFiled, uv).xy / u_magFactor;
//   DEF_PIN_EDGES wins over ONLY_FILL_EDGES and always renders texCoord;
//   ONLY_FILL_EDGES renders the ORIGINAL uv when texCoord is strictly inside;
//   otherwise the strict-inside test renders texCoord. Outside is white.
// The field is sampled once at uv (never decoded, never .5-scaled) and only
// .xy enters the arithmetic, so Inf/NaN in .zw cannot poison validity.
// u_magFactor is a declared F32 scalar even when the macro is off: its type is
// always checked, its numeric value is used only by the field branch.
// Catmull taps are built only through uv_remap::detail::image: Direct copies
// all four callback channels, Catmull uses the shared nine-tap helper. Size
// and tap validity bind only on the rendered arm; the field arithmetic binds
// before the gate and therefore also on white rows.
// No clamp, fallback size, radius or strength is invented.
inline Result liquify_warp(const Sampler &source, const Sampler &warp_filed,
                           UVExpr uv, Expr mag_factor, UVExpr tex_size,
                           Flags flags) {
  uv_remap::detail::types(uv);
  uv_remap::detail::f32_type(mag_factor);
  uv_remap::detail::types(tex_size);
  detail::sampler_present(source);
  if (flags.warp_filed) detail::sampler_present(warp_filed);
  detail::Stage s;
  uv = s.inputs(uv);
  UVExpr texCoord = uv;
  if (flags.warp_filed) {
    RGBA f = warp_filed(uv[0], uv[1]);
    uv_remap::detail::types(f);
    const Expr mag = s.let(mag_factor);
    texCoord = {s.add(uv[0], s.div(f[0], mag)),
                s.add(uv[1], s.div(f[1], mag))};
  }
  Expr inside = flags.pin_edges
      ? Halide::cast<bool>(true)
      : (texCoord[0] > 0.f && texCoord[0] < 1.f &&
         texCoord[1] > 0.f && texCoord[1] < 1.f);
  const UVExpr at = flags.pin_edges
      ? texCoord
      : (flags.only_fill_edges ? uv : texCoord);
  const Expr before_render = s.valid;
  uv_remap::Sampling sampling;
  sampling.filter = flags.catmull_rom ? uv_remap::Filter::CatmullRom
                                      : uv_remap::Filter::Direct;
  sampling.size = tex_size;
  uv_remap::detail::validate(sampling);
  RGBA c = uv_remap::detail::image(s, source, at, sampling);
  // Only the rendered arm keeps the callback/size domain of RenderTexture.
  s.valid = before_render &&
            Halide::select(inside, s.valid, Halide::cast<bool>(true));
  RGBA out;
  for (int k = 0; k < 4; ++k)
    out[k] = s.let(Halide::select(inside, c[k], Expr(1.f)));
  Expr white = Halide::cast<bool>(!inside);
  for (auto &v : out) v = s.seal(v);
  UVExpr sample_uv{s.seal(at[0]), s.seal(at[1])};
  return {out, sample_uv, s.seal(s.valid), s.seal(white)};
}

// MaskEmergence.frag is LayerMaskBlur.frag plus one source block:
//   if (sigma < 1.0) { gl_FragColor = texture2D(s_texture, v_texcoord); return; }
// The two bodies are line-for-line identical otherwise. radius < 1 therefore
// copies the original sample (all four channels, any finite value, including
// negative and denormal); radius >= 1 reuses the qualified batch-110 host plan
// and kernel: mask_consumers::blur_plan + layer_mask_blur. radius == 1 and the
// next F32 above 1 take the blur path. texelSize is computed before the early
// return in source but unused there, exactly as the batch-110 host plan does.
// radius, width and height are uniform-supplied host constants: finite radius
// and finite strictly positive dimensions are required here, not in device IR.
// Blur validity covers the used host plan, F32 tap coordinates and final RGBA.
// Positive finite weights/normalizer and the unclamped shared kernel ensure
// nonfinite used samples or weighted arithmetic cannot recover a finite result.
// Host uniform profile failures throw; dynamic failures export valid=false.
// The early copy ignores unused blur intermediates. type > 0 is horizontal.
struct MaskResult { RGBA rgba; Expr valid; };

inline MaskResult mask_emergence(const Sampler &tex, UVExpr uv, float radius,
                                 float width, float height, int type) {
  uv_remap::detail::types(uv);
  if (!std::isfinite(radius) || !std::isfinite(width) ||
      !std::isfinite(height) || !(width > 0.f) || !(height > 0.f))
    throw std::invalid_argument(
        "mask_emergence requires a finite radius and positive finite sizes");
  detail::sampler_present(tex);
  detail::Stage s;
  const UVExpr at = s.inputs(uv);
  RGBA c;
  Expr valid;
  if (radius < 1.f) {
    c = s.sample(tex, at);
    valid = s.valid;
  } else {
    volatile float texel_x = 1.f / width, texel_y = 1.f / height;
    volatile float twice_sigma = 2.f * radius;
    volatile float gaussian_den = twice_sigma * radius;
    if (!std::isfinite(texel_x) || !std::isfinite(texel_y) ||
        !std::isfinite(twice_sigma) || !std::isfinite(gaussian_den) ||
        gaussian_den == 0.f)
      throw std::invalid_argument("mask_emergence nonfinite used blur uniform arithmetic");
    const mask_consumers::BlurPlan plan =
        mask_consumers::blur_plan(radius, width, height, type > 0);
    if (!std::isfinite(plan.kernel_sum) || !(plan.kernel_sum > 0.f))
      throw std::invalid_argument("mask_emergence invalid blur normalizer");
    for (float step : plan.step)
      if (!std::isfinite(step))
        throw std::invalid_argument("mask_emergence nonfinite blur step");
    for (size_t k = 0; k < plan.displacement.size(); ++k) {
      if (!std::isfinite(plan.weight[k]) || !(plan.weight[k] > 0.f))
        throw std::invalid_argument("mask_emergence invalid blur weight");
      for (int axis = 0; axis < 2; ++axis) {
        const float d = plan.displacement[k][axis];
        if (!std::isfinite(d))
          throw std::invalid_argument("mask_emergence nonfinite blur displacement");
        // Same F32 coordinate arithmetic as the immutable kernel, flags only.
        (void)s.add(at[axis], d);
        (void)s.sub(at[axis], d);
      }
    }
    c = mask_consumers::layer_mask_blur(tex, at, plan);
    // Keep the sealed public prefix outside the new final-value checks so
    // packed tap exports share its bindings without escaping kernel scope.
    std::vector<std::pair<std::string, Expr>> prefix;
    Expr body = c[0];
    while (const auto *l = body.as<Halide::Internal::Let>()) {
      prefix.emplace_back(l->name, l->value);
      body = l->body;
    }
    for (auto &v : c)
      for (const auto &binding : prefix) {
        const auto *l = v.as<Halide::Internal::Let>();
        if (!l || l->name != binding.first || !l->value.same_as(binding.second))
          throw std::logic_error("mask_emergence inconsistent shared kernel prefix");
        v = l->body;
      }
    detail::Stage final;
    c = final.inputs(c);
    auto seal_kernel = [&](Expr v) {
      v = final.seal(v);
      for (auto i = prefix.rbegin(); i != prefix.rend(); ++i)
        v = Halide::Internal::Let::make(i->first, i->second, v);
      return v;
    };
    for (auto &v : c) v = seal_kernel(v);
    valid = seal_kernel(s.valid && final.valid);
  }
  for (auto &v : c) v = s.seal(v);
  return {c, s.seal(valid)};
}
} // namespace pixelmaster::graph::fill_sampling
