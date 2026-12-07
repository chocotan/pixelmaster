#pragma once

#include "common.h"
#include "pixcake_lut_data.h"

#include <array>
#include <cstdint>

namespace pixelmaster::graph::composition {

inline constexpr uint32_t kGrainSeed = 0x68bc21ebu;
inline constexpr uint32_t kManualRepairTag=0x4d414e55u;

template<typename MetadataReader>
inline Halide::Expr manual_repair_at(const Halide::Func &lookup,const MetadataReader &metadata,
    Halide::Expr x,Halide::Expr y,Halide::Expr w,Halide::Expr h){
    using namespace Halide;
    Expr ix=clamp(cast<int>(floor(x+0.5f)),0,max(w-1,0));
    Expr iy=clamp(cast<int>(floor(y+0.5f)),0,max(h-1,0));
    Expr encoded=cast<int>(lookup(ix,iy));
    return encoded>0&&metadata(6,clamp(encoded-1,0,15))==Expr(kManualRepairTag);
}
inline constexpr int kBwEnabled=1610, kBwMixBase=1611, kColorGradingBase=1619;
inline constexpr int kColorGradingEnabled=1631, kGradingBlending=1632, kGradingBalance=1633;
inline constexpr int GRAIN_ROUGHNESS=1719;
inline constexpr float kLightcraftBandHues[8]={0.5101099610f,0.9210542440f,1.916153312f,
    2.487289429f,-2.883094788f,-1.678377032f,-1.155968547f,-0.2840927839f};

inline Halide::Expr grain_hash(Halide::Expr pixel_x, Halide::Expr pixel_y) {
  using namespace Halide;

  Expr hash = cast<uint32_t>(pixel_x) * Expr(uint32_t{0x9e3779b1u}) ^
              cast<uint32_t>(pixel_y) * Expr(uint32_t{0x85ebca77u}) ^
              Expr(kGrainSeed);
  hash = (hash ^ (hash >> 16)) * Expr(uint32_t{0x7feb352du});
  hash = (hash ^ (hash >> 15)) * Expr(uint32_t{0x846ca68bu});
  hash = hash ^ (hash >> 16);
  return cast<float>(hash & 0x00ffffffu) / 16777215.0f;
}

inline Halide::Expr grain_value_noise(Halide::Expr global_x,
                                      Halide::Expr global_y,
                                      Halide::Expr grain_size) {
  using namespace Halide;

  Expr pixel_x = floor(global_x);
  Expr pixel_y = floor(global_y);
  Expr size = clamp(grain_size, 0.2f, 4.0f);
  Expr cell = 0.65f + size * 0.75f;
  Expr coarse_x = pixel_x / cell;
  Expr coarse_y = pixel_y / cell;
  Expr cell_x = floor(coarse_x);
  Expr cell_y = floor(coarse_y);
  Expr fraction_x = smooth_unit(coarse_x - cell_x);
  Expr fraction_y = smooth_unit(coarse_y - cell_y);
  Expr top = lerp(grain_hash(cell_x, cell_y), grain_hash(cell_x + 1.0f, cell_y),
                  fraction_x);
  Expr bottom = lerp(grain_hash(cell_x, cell_y + 1.0f),
                     grain_hash(cell_x + 1.0f, cell_y + 1.0f), fraction_x);
  return lerp(top, bottom, fraction_y);
}

template <typename ParameterReader>
inline Halide::Expr vignette_gain(Halide::Expr global_x, Halide::Expr global_y,
                                  Halide::Expr canvas_width,
                                  Halide::Expr canvas_height,
                                  const ParameterReader &parameter) {
  using namespace Halide;

  Expr amount =
      clamp(parameter(pixelmaster::graph::kVignette) / 100.0f, -1.0f, 1.0f);
  Expr safe_width = max(cast<float>(canvas_width), 1.0f);
  Expr safe_height = max(cast<float>(canvas_height), 1.0f);
  Expr normalized_x = (global_x / safe_width - 0.5f) * 2.0f;
  Expr normalized_y = (global_y / safe_height - 0.5f) * 2.0f;
  Expr radius_squared =
      normalized_x * normalized_x * 1.44f + normalized_y * normalized_y;
  Expr midpoint =
      0.15f +
      clamp(parameter(pixelmaster::graph::kVignetteMid) / 100.0f, 0.0f, 1.0f) *
          0.65f;
  Expr start_squared = midpoint * midpoint;
  constexpr float end_squared = 1.45f * 1.45f;
  Expr edge_weight = smooth_unit((radius_squared - start_squared) /
                                 max(end_squared - start_squared, 1e-6f));
  Expr active_gain = 1.0f + amount * edge_weight * 0.70f;
  return select(abs(amount) > 1e-6f, active_gain, 1.0f);
}

template <typename ParameterReader>
inline Halide::Expr grain_offset(Halide::Expr global_x, Halide::Expr global_y,
                                 Halide::Expr vignetted_luma,
                                 const ParameterReader &parameter) {
  using namespace Halide;

  Expr amount =
      clamp(parameter(pixelmaster::graph::kGrainAmount) / 100.0f, 0.0f, 1.0f);
  Expr size = clamp(parameter(pixelmaster::graph::kGrainSize), 0.2f, 4.0f);
  Expr roughness = clamp(parameter(GRAIN_ROUGHNESS), 0.0f, 1.0f);
  Expr coarse = grain_value_noise(global_x, global_y, size) - 0.5f;
  Expr fine = grain_hash(floor(global_x) + 17.0f, floor(global_y) + 31.0f) - 0.5f;
  Expr noise = lerp(coarse, coarse * 0.60f + fine * 0.65f, roughness) * (0.85f + roughness * 0.30f);
  Expr l = clamp(vignetted_luma, 0.0f, 1.0f);
  Expr luma_env = 0.25f + 2.1f * l * (1.0f - l) - 0.35f * l;
  Expr active_offset = noise * amount * 0.42f * max(luma_env, 0.08f);
  return select(amount > 1e-6f, active_offset, 0.0f);
}

inline Halide::Expr srgb_to_linear(Halide::Expr value) {
  using namespace Halide;
  value = clamp(pixelmaster::graph::finite_or_zero(value), 0.0f, 1.0f);
  return select(value <= 0.04045f, value / 12.92f,
                pow((value + 0.055f) / 1.055f, 2.4f));
}

template <typename MetadataReader>
inline Halide::Expr
sample_inpaint_patch(const Halide::Func &bounded_atlas,
                     const Halide::Func &bounded_lookup,
                     const MetadataReader &metadata, Halide::Expr lookup_width,
                     Halide::Expr lookup_height, Halide::Expr full_x,
                     Halide::Expr full_y, Halide::Expr source_full_width,
                     Halide::Expr source_full_height, Halide::Expr channel) {
  using namespace Halide;

  Expr source_position_x = full_x + 0.5f;
  Expr source_position_y = full_y + 0.5f;
  Expr within_source = source_position_x >= 0.0f && source_position_y >= 0.0f &&
                       source_position_x < cast<float>(source_full_width) &&
                       source_position_y < cast<float>(source_full_height);
  Expr lookup_x =
      clamp(cast<int>(floor(full_x + 0.5f)), 0, max(source_full_width - 1, 0));
  Expr lookup_y =
      clamp(cast<int>(floor(full_y + 0.5f)), 0, max(source_full_height - 1, 0));
  Expr lookup_matches_source =
      lookup_width == source_full_width && lookup_height == source_full_height;
  Expr encoded_index = select(within_source && lookup_matches_source,
                              cast<int>(bounded_lookup(lookup_x, lookup_y)), 0);
  Expr patch = clamp(encoded_index - 1, 0, 15);
  Expr source_x = metadata(0, patch);
  Expr source_y = metadata(1, patch);
  Expr width = metadata(2, patch);
  Expr height = metadata(3, patch);
  Expr atlas_x = metadata(4, patch);
  Expr atlas_y = metadata(5, patch);
  Expr valid = encoded_index > 0 && width > 0 && height > 0 &&
               source_position_x >= cast<float>(source_x) &&
               source_position_y >= cast<float>(source_y) &&
               source_position_x < cast<float>(source_x + width) &&
               source_position_y < cast<float>(source_y + height);
  Expr safe_width = max(width, cast<uint32_t>(1));
  Expr safe_height = max(height, cast<uint32_t>(1));
  Expr atlas_last_x = atlas_x + safe_width - cast<uint32_t>(1);
  Expr atlas_last_y = atlas_y + safe_height - cast<uint32_t>(1);
  Expr sample_x = cast<float>(atlas_x) + full_x - cast<float>(source_x);
  Expr sample_y = cast<float>(atlas_y) + full_y - cast<float>(source_y);
  sample_x = clamp(sample_x, cast<float>(atlas_x), cast<float>(atlas_last_x));
  sample_y = clamp(sample_y, cast<float>(atlas_y), cast<float>(atlas_last_y));
  Expr x0 = cast<int>(floor(sample_x));
  Expr y0 = cast<int>(floor(sample_y));
  Expr x1 = min(x0 + 1, cast<int>(atlas_last_x));
  Expr y1 = min(y0 + 1, cast<int>(atlas_last_y));
  Expr tx = sample_x - floor(sample_x);
  Expr ty = sample_y - floor(sample_y);
  Expr atlas_channel = min(channel, 3);
  Expr top = lerp(cast<float>(bounded_atlas(x0, y0, atlas_channel)),
                  cast<float>(bounded_atlas(x1, y0, atlas_channel)), tx);
  Expr bottom = lerp(cast<float>(bounded_atlas(x0, y1, atlas_channel)),
                     cast<float>(bounded_atlas(x1, y1, atlas_channel)), tx);
  Expr normalized =
      clamp(pixelmaster::graph::finite_or_zero(lerp(top, bottom, ty) / 255.0f),
            0.0f, 1.0f);
  Expr value = select(channel == 3, normalized, srgb_to_linear(normalized));
  return select(valid, value, 0.0f);
}

// Adapted from LightCraft color/perceptual.rs and pipeline/colorops.rs (MIT),
// commit b70ae1741e8236757377ca85eecaafb8788a82ab.
// Copyright (c) 2026 ArtCraft Team and the LightCraft contributors.
// See docs/third-party/lightcraft-LICENSE-MIT.txt. Matrices compose the upstream
// Rec.2020 working space with PixelMaster's linear sRGB boundary.
inline std::array<Halide::Expr, 3> lightcraft_lab(Halide::Expr r,
                                                Halide::Expr g,
                                                Halide::Expr b) {
  using namespace Halide;
  auto cbrt_signed = [](Expr v) {
    return select(v < 0.0f, -1.0f, 1.0f) * pow(abs(v), 1.0f / 3.0f);
  };
  Expr l = cbrt_signed(0.4121764600f*r + 0.5362739563f*g + 0.05144037306f*b);
  Expr m = cbrt_signed(0.2119092047f*r + 0.6807178855f*g + 0.1073998436f*b);
  Expr s = cbrt_signed(0.08834481239f*r + 0.2818539739f*g + 0.6302809119f*b);
  return {0.2104542553f*l + 0.7936177850f*m - 0.004072046839f*s,
          1.977998495f*l - 2.428592205f*m + 0.4505937099f*s,
          0.02590403706f*l + 0.7827717662f*m - 0.8086757660f*s};
}

inline std::array<Halide::Expr, 3> lightcraft_rgb(Halide::Expr l,
                                                Halide::Expr a,
                                                Halide::Expr b) {
  using namespace Halide;
  auto cube = [](Expr v) { return v*v*v; };
  Expr x = cube(l + 0.3963377774f*a + 0.2158037573f*b);
  Expr y = cube(l - 0.1055613458f*a - 0.06385417283f*b);
  Expr z = cube(l - 0.08948418498f*a - 1.291485548f*b);
  return {4.077186584f*x - 3.307622433f*y + 0.2308591902f*z,
          -1.268576503f*x + 2.609687090f*y - 0.3411557376f*z,
          -0.004196542781f*x - 0.7033996582f*y + 1.706796050f*z};
}

inline Halide::Expr lightcraft_wrap(Halide::Expr angle) {
  using namespace Halide;
  constexpr float pi = 3.14159265358979323846f;
  return angle - floor((angle + pi) / (2.0f*pi)) * (2.0f*pi);
}

template <typename ParameterReader>
inline std::array<Halide::Expr,3> lightcraft_grade_lab(Halide::Expr l,Halide::Expr a,Halide::Expr b,const ParameterReader &parameter){
    using namespace Halide;
    Expr m=0.5f-clamp(parameter(kGradingBalance),-1.0f,1.0f)*0.25f;
    Expr width=0.15f+clamp(parameter(kGradingBlending),0.0f,1.0f)*0.5f;
    Expr ws=1.0f-smooth_unit((l-(m-width))/(width*1.25f));
    Expr wh=smooth_unit((l-(m-width*0.25f))/(width*1.25f));
    std::array<Expr,4> weights={ws,max(1.0f-ws-wh,0.0f),wh,1.0f};
    Expr out_l=l,out_a=a,out_b=b;
    for(int i=0;i<4;++i){out_a+=parameter(kColorGradingBase+i*3)*weights[i];
        out_b+=parameter(kColorGradingBase+i*3+1)*weights[i];out_l+=parameter(kColorGradingBase+i*3+2)*weights[i];}
    Expr active=parameter(kColorGradingEnabled)>0.5f;
    return {select(active,out_l,l),select(active,out_a,a),select(active,out_b,b)};
}

template <typename ParameterReader>
inline Halide::Expr lightcraft_bw_lightness(Halide::Expr l,Halide::Expr chroma,Halide::Expr hue,const ParameterReader &parameter){
    using namespace Halide;constexpr float pi=3.14159265358979323846f;
    Expr mix=0.0f;
    // Reverse selects preserve upstream's first matching band without recursively
    // duplicating the entire prior predicate in each next predicate.
    for(int i=7;i>=0;--i){int next=(i+1)%8;
        Expr span=lightcraft_wrap(Expr(kLightcraftBandHues[next]-kLightcraftBandHues[i]));span=select(span<0.0f,span+2.0f*pi,span);
        Expr distance=lightcraft_wrap(hue-kLightcraftBandHues[i]);distance=select(distance<0.0f,distance+2.0f*pi,distance);
        Expr selected=distance<=span;
        Expr blend=0.5f-0.5f*cos(clamp(distance/span,0.0f,1.0f)*pi);
        mix=select(selected,lerp(parameter(kBwMixBase+i),parameter(kBwMixBase+next),blend),mix);
    }
    return max(l+mix*min(chroma/0.2f,1.0f)*0.25f,0.0f);
}

template <typename ParameterReader>
inline std::array<Halide::Expr, 3> lightcraft_mixer_lch(
    Halide::Expr l, Halide::Expr a, Halide::Expr b,
    const ParameterReader &parameter) {
  using namespace Halide;
  constexpr float pi = 3.14159265358979323846f;
  constexpr float hues[8] = {0.5101099610f, 0.9210542440f, 1.916153312f,
      2.487289429f, -2.883094788f, -1.678377032f, -1.155968547f, -0.2840927839f};
  Expr chroma = sqrt(a*a + b*b);
  Expr hue = atan2(b, a);
  Expr dh = 0.0f, ds = 0.0f, dl = 0.0f;
  for (int i = 7; i >= 0; --i) {
    const int next = (i+1)%8;
    Expr span = lightcraft_wrap(Expr(hues[next] - hues[i]));
    span = select(span < 0.0f, span + 2.0f*pi, span);
    Expr distance = lightcraft_wrap(hue - hues[i]);
    distance = select(distance < 0.0f, distance + 2.0f*pi, distance);
    Expr selected = distance <= span;
    Expr blend = 0.5f - 0.5f*cos(clamp(distance/span, 0.0f, 1.0f)*pi);
    auto band = [&](int control) {
      return lerp(clamp(parameter(kHslBase+i*3+control), -100.0f, 100.0f),
                  clamp(parameter(kHslBase+next*3+control), -100.0f, 100.0f), blend);
    };
    dh = select(selected, band(0)/100.0f*0.5f, dh);
    ds = select(selected, band(1)/100.0f, ds);
    dl = select(selected, band(2)/100.0f*0.18f, dl);
  }
  Expr chroma_weight = min(chroma/0.12f, 1.0f);
  hue += dh*chroma_weight;
  chroma *= max(1.0f + ds, 0.0f);
  l += dl*chroma_weight*sqrt(max(l, 0.05f));
  return {l,chroma,hue};
}

template <typename ParameterReader>
inline std::array<Halide::Expr,3> lightcraft_point_lch(Halide::Expr l,Halide::Expr c,Halide::Expr h,
    Halide::Expr index,const ParameterReader &parameter){
    using namespace Halide;
    Expr base=1635+index*10;
    Expr sample_l=parameter(base),sample_c=parameter(base+1),sample_h=parameter(base+2);
    Expr wh=max(parameter(base+7),1e-6f),wc=max(parameter(base+8),1e-6f),wl=max(parameter(base+9),1e-6f);
    auto fade=[](Expr a,Expr b,Expr v){return 1.0f-smooth_unit((v-a)/max(b-a,1e-6f));};
    Expr hue_weight=select(sample_c<0.02f,1.0f,
        fade(wh*0.5f,wh,abs(lightcraft_wrap(h-sample_h)))*smooth_unit((c-0.005f)/0.02f));
    Expr weight=hue_weight*fade(wc*0.5f,wc,abs(c-sample_c))*fade(wl*0.5f,wl,abs(l-sample_l));
    Expr variance=parameter(base+6);
    Expr out_h=h+weight*(variance*lightcraft_wrap(h-sample_h)+parameter(base+3));
    Expr out_c=max((c+weight*variance*(c-sample_c))*(1.0f+weight*parameter(base+4)),0.0f);
    Expr out_l=l+weight*(variance*(l-sample_l)+parameter(base+5));
    return {out_l,out_c,out_h};
}

template <typename ParameterReader>
inline std::array<Halide::Expr,3> lightcraft_finish_lch(Halide::Expr l,Halide::Expr chroma,Halide::Expr hue,
    const ParameterReader &parameter, bool apply_vib_sat = true){
  using namespace Halide;
  if (apply_vib_sat) {
    Expr vibrance = clamp(parameter(kVibrance)/100.0f, -1.0f, 1.0f);
    Expr low = 1.0f - clamp(chroma/0.22f, 0.0f, 1.0f);
    Expr skin_distance = lightcraft_wrap(hue - 0.7826611996f)/0.35f;
    Expr skin = select(vibrance > 0.0f,
                       1.0f - 0.6f*exp(-skin_distance*skin_distance), 1.0f);
    chroma *= max(1.0f + vibrance*low*low*skin*1.2f, 0.0f);
    chroma *= max(1.0f + clamp(parameter(kSaturation)/100.0f, -1.0f, 1.0f), 0.0f);
  }
  // Retain PixelMaster's RAW default look as a chroma multiplier.
  chroma *= select(parameter(kSourceRawDefaults) > 0.5f, 0.88f, 1.0f);
  Expr bw=parameter(kBwEnabled)>0.5f;
  l=select(bw,lightcraft_bw_lightness(l,chroma,hue,parameter),l);
  chroma=select(bw,0.0f,chroma);
  return lightcraft_grade_lab(l,chroma*cos(hue),chroma*sin(hue),parameter);
}

template <typename ParameterReader>
inline std::array<Halide::Expr,3> lightcraft_color_lab(Halide::Expr l,Halide::Expr a,Halide::Expr b,
    const ParameterReader &parameter){
    auto mixed=lightcraft_mixer_lch(l,a,b,parameter);
    return lightcraft_finish_lch(mixed[0],mixed[1],mixed[2],parameter);
}

inline Halide::Expr pack_rgba8(Halide::Expr red, Halide::Expr green,
                               Halide::Expr blue, Halide::Expr alpha) {
  using namespace Halide;

  Expr red8 = cast<uint32_t>(red * 255.0f + 0.5f);
  Expr green8 = cast<uint32_t>(green * 255.0f + 0.5f);
  Expr blue8 = cast<uint32_t>(blue * 255.0f + 0.5f);
  Expr alpha8 = cast<uint32_t>(clamp(alpha, 0.0f, 1.0f) * 255.0f + 0.5f);
  return red8 | (green8 << 8) | (blue8 << 16) | (alpha8 << 24);
}

// PixCake PostCropVignetting.frag geometry + ACR curve + 3 vignette styles
// (0=Highlight Priority, 1=Color Priority, 2=Paint Overlay). Operates in display-linear light.
template<typename ParameterReader>
inline Halide::Expr lightcraft_vignette(Halide::Expr r,Halide::Expr g,Halide::Expr b,Halide::Expr c,
    Halide::Expr x,Halide::Expr y,Halide::Expr w,Halide::Expr h,const ParameterReader &p){
    using namespace Halide;
    Expr amount=clamp(p(kVignette)/100.0f,-1.0f,1.0f);
    Expr mN=clamp(p(kVignetteMid)/100.0f,0.0f,1.0f);
    Expr fN=clamp(p(1716),0.0f,1.0f);
    Expr rN=clamp(p(1717),-1.0f,1.0f);
    Expr hl=clamp(p(1718),0.0f,1.0f);
    Expr style=p(1715);

    Expr w_f=max(cast<float>(w),1.0f),h_f=max(cast<float>(h),1.0f);
    Expr nuv_x=clamp(x/w_f,0.0f,1.0f)*2.0f-1.0f;
    Expr nuv_y=clamp(y/h_f,0.0f,1.0f)*2.0f-1.0f;
    Expr is_landscape=w_f>=h_f;
    Expr aspect=max(w_f/h_f,h_f/w_f);
    Expr k=pow(aspect,-2.0f*rN);
    Expr Cx=select(is_landscape,1.0f/(1.0f+k),k/(1.0f+k));
    Expr Cy=select(is_landscape,k/(1.0f+k),1.0f/(1.0f+k));
    Expr d2_pos=nuv_x*nuv_x*Cx+nuv_y*nuv_y*Cy;
    Expr v12_r=0.5f+0.45f*rN;
    Expr inset_long=max(0.0f,0.5f-v12_r*aspect);
    Expr inset_short=-0.45f*rN;
    Expr inset_x=select(is_landscape,inset_short,inset_long);
    Expr inset_y=select(is_landscape,inset_long,inset_short);
    Expr fx=max(0.0f,abs(nuv_x)*0.5f-inset_x)/max(0.5f-inset_x,1e-6f);
    Expr fy=max(0.0f,abs(nuv_y)*0.5f-inset_y)/max(0.5f-inset_y,1e-6f);
    Expr d2_neg=0.5f*(fx*fx+fy*fy);
    Expr d2=clamp(select(rN>=0.0f,d2_pos,d2_neg),0.0f,1.0f);

    constexpr float kC=0.25989318568658965f;
    constexpr float kE=0.7071067811865476f;
    Expr v15=(mN*0.25f+0.75f)*(2.0f*mN-1.0f)*kC+kE;
    Expr v15_sq=v15*v15;
    Expr tau=(1.0f-v15_sq)/max(v15_sq,1e-9f);
    Expr v12_f=1.5f*fN/(0.5f*fN+1.0f);
    Expr alpha=(1.0f-v12_f)/8.0f+v12_f;
    Expr v14=1.0f/(alpha*alpha);
    Expr d2w=tau*d2/max((tau-1.0f)*d2+1.0f,1e-9f);
    Expr t=2.0f*d2w-1.0f;
    Expr raw=select(t<=-0.9999f,0.0f,
                    t<=0.0f,pow(max(1.0f+t,1e-9f),v14)*0.5f,
                    t<1.0f,1.0f-pow(max(1.0f-t,1e-9f),v14)*0.5f,
                    1.0f);
    Expr lut_pos=1.0f-0.62f*srgb_to_linear(max(amount,0.0f))*srgb_to_linear(raw);
    Expr lut_neg=1.0f-(1.0f-srgb_to_linear(max(1.0f-raw,0.0f)))*(1.0f-srgb_to_linear(max(amount+1.0f,0.0f)));
    Expr lut=select(amount>=0.0f,lut_pos,lut_neg);

    // Exact PixCake PostCropVignetting.frag (lines 987-1002):
    // linear sRGB -> ProPhoto -> per-channel acr3_inv -> vignette -> acr3_fwd -> linear sRGB.
    Expr cr = clamp(r, 0.0f, 1.0f);
    Expr cg = clamp(g, 0.0f, 1.0f);
    Expr cb = clamp(b, 0.0f, 1.0f);
    Expr pp_r = clamp(cr * 0.529360f + cg * 0.330103f + cb * 0.140661f, 0.0f, 1.0f);
    Expr pp_g = clamp(cr * 0.098388f + cg * 0.873463f + cb * 0.028098f, 0.0f, 1.0f);
    Expr pp_b = clamp(cr * 0.016851f + cg * 0.117711f + cb * 0.865681f, 0.0f, 1.0f);
    Expr sc_r = pixelmaster::graph::pixcake_lut::inv_contrast(pp_r);
    Expr sc_g = pixelmaster::graph::pixcake_lut::inv_contrast(pp_g);
    Expr sc_b = pixelmaster::graph::pixcake_lut::inv_contrast(pp_b);
    Expr max_sc = max(sc_r, max(sc_g, sc_b));
    Expr t_hl = clamp((max_sc - 0.18f) / 0.82f, 0.0f, 1.0f);
    Expr neg_gain = lut + hl * t_hl * (1.0f - lut);
    Expr out_sc_r = clamp(select(amount < 0.0f, sc_r * neg_gain, 1.0f - (1.0f - sc_r) * lut), 0.0f, 1.0f);
    Expr out_sc_g = clamp(select(amount < 0.0f, sc_g * neg_gain, 1.0f - (1.0f - sc_g) * lut), 0.0f, 1.0f);
    Expr out_sc_b = clamp(select(amount < 0.0f, sc_b * neg_gain, 1.0f - (1.0f - sc_b) * lut), 0.0f, 1.0f);
    Expr out_pp_r = pixelmaster::graph::pixcake_lut::contrast(out_sc_r);
    Expr out_pp_g = pixelmaster::graph::pixcake_lut::contrast(out_sc_g);
    Expr out_pp_b = pixelmaster::graph::pixcake_lut::contrast(out_sc_b);
    Expr lin_r = max(out_pp_r * 2.034030f - out_pp_g * 0.727352f - out_pp_b * 0.306893f, 0.0f);
    Expr lin_g = max(-out_pp_r * 0.228844f + out_pp_g * 1.231730f - out_pp_b * 0.002795f, 0.0f);
    Expr lin_b = max(-out_pp_r * 0.008475f - out_pp_g * 0.153327f + out_pp_b * 1.161514f, 0.0f);
    Expr priority_lin = select(c == 0, lin_r, c == 1, lin_g, lin_b);

    Expr value = select(c == 0, r, c == 1, g, b);
    Expr srgb_val = pixelmaster::graph::linear_to_srgb(max(value, 0.0f));
    Expr paint_srgb = select(amount < 0.0f, srgb_val * lut, srgb_val + (1.0f - srgb_val) * (1.0f - lut));
    Expr paint_lin = srgb_to_linear(clamp(paint_srgb, 0.0f, 1.0f));
    Expr out_val = select(style > 1.5f, paint_lin, priority_lin);
    return select(abs(amount) > 1e-4f, out_val, value);
}

inline Halide::Expr lightcraft_grain_noise(Halide::Expr x,Halide::Expr y,Halide::Expr seed){
    using namespace Halide;
    Expr ix=cast<int32_t>(floor(x)),iy=cast<int32_t>(floor(y));
    auto hash=[&](Expr a,Expr b){
        Expr v=cast<uint32_t>(a)*Expr(uint32_t{0x8da6b343u})^cast<uint32_t>(b)*Expr(uint32_t{0xd8163841u})^
            cast<uint32_t>(seed)*Expr(uint32_t{0xcb1ab31fu});
        v=v^(v>>13);v=v*Expr(uint32_t{0x5bd1e995u});v=v^(v>>15);
        return cast<float>(v&0xffffu)/32768.0f-1.0f;
    };
    Expr fx=smooth_unit(x-floor(x)),fy=smooth_unit(y-floor(y));
    return lerp(lerp(hash(ix,iy),hash(ix+1,iy),fx),lerp(hash(ix,iy+1),hash(ix+1,iy+1),fx),fy);
}
template<typename ParameterReader>
inline Halide::Expr lightcraft_grain_offset(Halide::Expr x,Halide::Expr y,Halide::Expr long_edge,Halide::Expr pixel_scale,Halide::Expr lum,const ParameterReader &p){
    using namespace Halide;
    Expr size=clamp(p(kGrainSize)*25.0f/100.0f,0.0f,1.0f);
    Expr cell=max((0.0006f+size*0.0024f)*cast<float>(long_edge),0.6f/max(pixel_scale,1e-6f));
    Expr gx=x/cell,gy=y/cell,rough=clamp(p(1719),0.0f,1.0f);
    Expr grain=lightcraft_grain_noise(gx,gy,0)*(1.0f-rough*0.5f)+lightcraft_grain_noise(gx*2.3f,gy*2.3f,0x55)*rough*0.7f;
    lum=clamp(lum,0.0f,1.0f);
    return grain*clamp(p(kGrainAmount)/100.0f,0.0f,1.0f)*0.13f*(0.35f+2.6f*lum*(1.0f-lum));
}

// LightCraft finish.rs::curve_luts, b70ae174 (MIT), Copyright (c) 2026
// ArtCraft Team and the LightCraft contributors. Shared by product AOT and
// contract tests so endpoint/monotonic checks exercise the production graph.
template<typename ParameterReader>
// PixCake ParamCurve linear-light Schlick-biased dual-Hermite parametric spline.
inline Halide::Func parametric_curve(
    const ParameterReader &p,
    std::vector<Halide::Func> *intermediates = nullptr) {
    using namespace Halide;
    Var i{"parametric_index"}, k{"parametric_scalar_idx"};
    struct SlopePair { Expr first; Expr second; };
    auto quad = [](Expr t) { return 0.5f * t * t + 1.5f * t + 1.0f; };
    auto dark_slopes = [&](Expr v) {
        Expr vc = clamp(v, -100.0f, 100.0f);
        Expr a = select(vc >= 0.0f, quad(vc / 100.0f),
                        vc >= -50.0f, quad(vc * 1.8f / 100.0f),
                        quad(((vc + 50.0f) * 0.2f - 90.0f) / 100.0f));
        Expr b = select(vc < -50.0f, quad((2.0f * vc + 100.0f) / 100.0f), 1.0f);
        return SlopePair{a, b};
    };
    auto light_slopes = [&](Expr v) {
        Expr vc = clamp(v, -100.0f, 100.0f);
        Expr a = select(vc <= 0.0f, quad(-vc / 100.0f),
                        vc <= 50.0f, quad(-vc * 1.8f / 100.0f),
                        quad(((50.0f - vc) * 0.2f - 90.0f) / 100.0f));
        Expr b = select(vc > 50.0f, quad((100.0f - 2.0f * vc) / 100.0f), 1.0f);
        return SlopePair{a, b};
    };
    auto hermite = [&](Expr tb, Expr m0b, Expr m1b) {
        return tb * (tb * tb + (1.0f - tb) * (m0b + (3.0f - m0b - m1b) * tb));
    };

    // Materialize scalar spline parameters in a tiny root Func so bounds
    // inference never expands parameter sanitization through the 1024-entry LUT.
    Func cfg{"parametric_cfg"};
    Expr sh = p(1720), dk = p(1721), lt = p(1722), hi = p(1723);
    Expr active_flag = select(sh != 0.0f || dk != 0.0f || lt != 0.0f || hi != 0.0f, 1.0f, 0.0f);
    Expr s0 = max(srgb_to_linear(clamp(p(1724), 0.01f, 0.96f)), 1e-4f);
    Expr s1 = clamp(srgb_to_linear(clamp(p(1725), 0.02f, 0.98f)), s0 + 1e-4f, 1.0f - 2e-4f);
    Expr s2 = clamp(srgb_to_linear(clamp(p(1726), 0.03f, 0.99f)), s1 + 1e-4f, 1.0f - 1e-4f);
    Expr r0 = clamp(s0 / s1, 1e-4f, 1.0f - 1e-4f);
    Expr r2 = clamp((s2 - s1) / (1.0f - s1), 1e-4f, 1.0f - 1e-4f);
    SlopePair ms = dark_slopes(sh);
    SlopePair md = dark_slopes(dk);
    SlopePair ml = light_slopes(lt);
    SlopePair mh = light_slopes(hi);
    Expr table[13] = {
        active_flag,
        s1,
        (1.0f - r0) / r0,
        (1.0f - s1) / s1,
        (1.0f - r2) / r2,
        ms.first, ms.second,
        md.first, md.second,
        ml.first, ml.second,
        mh.first, mh.second,
    };
    Expr cfg_expr = table[12];
    for (int idx = 11; idx >= 0; --idx) {
        cfg_expr = select(k == idx, table[idx], cfg_expr);
    }
    cfg(k) = cfg_expr;

    Expr x_srgb = cast<float>(i) / 1023.0f;
    Expr x = srgb_to_linear(x_srgb);
    Expr cs1 = cfg(1), ck0 = cfg(2), ck1 = cfg(3), ck2 = cfg(4);
    Expr u_lo = clamp(x / cs1, 0.0f, 1.0f);
    Expr ub_lo = (ck0 * u_lo) / max(ck0 * u_lo + (1.0f - u_lo), 1e-6f);
    Expr u_hi = clamp((x - cs1) / (1.0f - cs1), 0.0f, 1.0f);
    Expr ub_hi = (ck2 * u_hi) / max(ck2 * u_hi + (1.0f - u_hi), 1e-6f);

    Func stage1{"parametric_stage1"};
    Expr y_lo1 = hermite(ub_lo, cfg(5), 1.0f);
    Expr y_hi1 = hermite(ub_hi, 1.0f, cfg(11));
    stage1(i) = Tuple(y_lo1, y_hi1);

    Func stage2{"parametric_stage2"};
    Expr y_lo = hermite(stage1(i)[0], cfg(6), 1.0f);
    Expr y_hi = hermite(stage1(i)[1], 1.0f, cfg(12));
    Expr lower = (y_lo / max(ck0 * (1.0f - y_lo) + y_lo, 1e-6f)) * cs1;
    Expr upper = cs1 + (y_hi / max(ck2 * (1.0f - y_hi) + y_hi, 1e-6f)) * (1.0f - cs1);
    Expr y = clamp(select(x < cs1, lower, upper), 0.0f, 1.0f);
    Expr yb = (ck1 * y) / max(ck1 * y + (1.0f - y), 1e-6f);
    Expr z1 = hermite(yb, cfg(7), cfg(9));
    stage2(i) = z1;
    if (intermediates != nullptr) {
        intermediates->push_back(cfg);
        intermediates->push_back(stage1);
        intermediates->push_back(stage2);
    }

    Expr z = hermite(stage2(i), cfg(8), cfg(10));
    Expr zu = clamp(z / max(ck1 * (1.0f - z) + z, 1e-6f), 0.0f, 1.0f);
    Expr srgb_out = select(i <= 0, 0.0f, i >= 1023, 1.0f,
                           clamp(pixelmaster::graph::linear_to_srgb(zu), 0.0f, 1.0f));

    Func monotone{"parametric_monotone"};
    monotone(i) = select(cfg(0) > 0.5f, srgb_out, x_srgb);
    RDom scan(1, 1023, "parametric_scan");
    monotone(scan) = max(monotone(scan - 1), monotone(scan));
    return monotone;
}

} // namespace pixelmaster::graph::composition
