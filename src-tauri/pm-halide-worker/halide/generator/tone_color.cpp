#include "../schedule/export.h"
#include "../schedule/preview.h"
#include "graph/common.h"
#include "graph/composition.h"
#include "graph/detail.h"
#include "graph/portrait.h"

using namespace Halide;
using namespace pixelmaster::graph;

namespace {

class RenderToneColor : public Generator<RenderToneColor> {
public:
  GeneratorParam<bool> export_schedule{"export_schedule", false};
  Input<Buffer<float, 3>> source{"source"};
  Input<Buffer<float, 3>> detail_guide{"detail_guide"};
  Input<Buffer<uint8_t, 3>> face_mask{"face_mask"};
  Input<Buffer<uint8_t, 3>> inpaint_atlas{"inpaint_atlas"};
  Input<Buffer<uint8_t, 2>> inpaint_lookup{"inpaint_lookup"};
  Input<Buffer<uint32_t, 2>> inpaint_metadata{"inpaint_metadata"};
  Input<Buffer<float, 3>> warp{"warp"};
  Input<Buffer<float, 3>> local_controls{"local_controls"};
  Input<Buffer<uint8_t, 3>> local_masks{"local_masks"};
  Input<Buffer<uint8_t, 3>> custom_masks{"custom_masks"};
  Input<Buffer<float, 1>> local_curve{"local_curve"};
  Input<Buffer<float, 1>> local_hsl{"local_hsl"};
  Input<int32_t> local_adjustment_count{"local_adjustment_count"};
  Input<Buffer<float, 1>> curves{"curves"};
  Input<int32_t> curve_samples{"curve_samples"};
  Input<Buffer<float, 1>> color_editor{"color_editor"};
  Input<int32_t> color_selection_count{"color_selection_count"};
  Input<Buffer<float, 1>> params{"params"};
  Input<int32_t> source_full_width{"source_full_width"};
  Input<int32_t> source_full_height{"source_full_height"};
  Input<int32_t> canvas_width{"canvas_width"};
  Input<int32_t> canvas_height{"canvas_height"};
  Input<int32_t> tile_origin_x{"tile_origin_x"};
  Input<int32_t> tile_origin_y{"tile_origin_y"};
  Output<Buffer<uint32_t, 2>> frame{"frame"};

  void generate() {
    Var x{"x"}, y{"y"}, c{"c"};
    Func bounded_source = BoundaryConditions::repeat_edge(source);
    Func bounded_guide = BoundaryConditions::repeat_edge(detail_guide);
    Func bounded_face_mask = BoundaryConditions::repeat_edge(face_mask);
    Func bounded_inpaint_atlas =
        BoundaryConditions::constant_exterior(inpaint_atlas, cast<uint8_t>(0));
    Func bounded_inpaint_lookup =
        BoundaryConditions::constant_exterior(inpaint_lookup, cast<uint8_t>(0));
    Func bounded_warp = BoundaryConditions::repeat_edge(warp);
    Func bounded_controls = BoundaryConditions::repeat_edge(local_controls);
    Func bounded_local_masks = BoundaryConditions::repeat_edge(local_masks);
    Func bounded_custom_masks = BoundaryConditions::repeat_edge(custom_masks);
    auto p = [&](Expr index) { return finite_or_zero(params(index)); };

    Expr global_x = cast<float>(tile_origin_x + x) + 0.5f;
    Expr global_y = cast<float>(tile_origin_y + y) + 0.5f;
    Expr base_x =
        global_x * cast<float>(source_full_width) / cast<float>(canvas_width) -
        0.5f;
    Expr base_y = global_y * cast<float>(source_full_height) /
                      cast<float>(canvas_height) -
                  0.5f;
    Expr warp_x = (base_x + 0.5f) * cast<float>(warp.dim(0).extent()) /
                      cast<float>(source_full_width) -
                  0.5f;
    Expr warp_y = (base_y + 0.5f) * cast<float>(warp.dim(1).extent()) /
                      cast<float>(source_full_height) -
                  0.5f;
    Expr warp_x0 = cast<int>(floor(warp_x));
    Expr warp_y0 = cast<int>(floor(warp_y));
    Expr warp_tx = warp_x - floor(warp_x);
    Expr warp_ty = warp_y - floor(warp_y);
    auto warp_sample = [&](int channel) {
      Expr top = lerp(bounded_warp(warp_x0, warp_y0, channel),
                      bounded_warp(warp_x0 + 1, warp_y0, channel), warp_tx);
      Expr bottom =
          lerp(bounded_warp(warp_x0, warp_y0 + 1, channel),
               bounded_warp(warp_x0 + 1, warp_y0 + 1, channel), warp_tx);
      return finite_or_zero(lerp(top, bottom, warp_ty));
    };

    Expr full_x = base_x + warp_sample(0);
    Expr full_y = base_y + warp_sample(1);
    Expr sample_x = (full_x + 0.5f) * cast<float>(source.dim(0).extent()) /
                        cast<float>(source_full_width) -
                    0.5f;
    Expr sample_y = (full_y + 0.5f) * cast<float>(source.dim(1).extent()) /
                        cast<float>(source_full_height) -
                    0.5f;
    Expr sample_x0 = cast<int>(floor(sample_x));
    Expr sample_y0 = cast<int>(floor(sample_y));
    Expr sample_tx = sample_x - floor(sample_x);
    Expr sample_ty = sample_y - floor(sample_y);
    auto source_sample = [&](Expr channel) {
      Expr top =
          lerp(bounded_source(sample_x0, sample_y0, channel),
               bounded_source(sample_x0 + 1, sample_y0, channel), sample_tx);
      Expr bottom = lerp(bounded_source(sample_x0, sample_y0 + 1, channel),
                         bounded_source(sample_x0 + 1, sample_y0 + 1, channel),
                         sample_tx);
      return finite_or_zero(lerp(top, bottom, sample_ty));
    };

    // Every stage below is explicitly scheduled inside the output tile. These
    // are lowering boundaries, not extra GPU kernels.
    Func source_sampled{"u6_source_sampled"};
    source_sampled(x, y, c) = source_sample(c);
    Func inpaint_patch{"u6_inpaint_patch"};
    inpaint_patch(x, y, c) = composition::sample_inpaint_patch(
        bounded_inpaint_atlas, bounded_inpaint_lookup, inpaint_metadata,
        inpaint_lookup.dim(0).extent(), inpaint_lookup.dim(1).extent(), full_x,
        full_y, source_full_width, source_full_height, c);
    Func repair_coverage{"u6_repair_coverage"};
    repair_coverage(x, y) =
        composition::sample_inpaint_patch(
            bounded_inpaint_atlas, bounded_inpaint_lookup, inpaint_metadata,
            inpaint_lookup.dim(0).extent(), inpaint_lookup.dim(1).extent(), full_x,
            full_y, source_full_width, source_full_height, 3) *
        clamp(p(kBlemish) / 100.0f, 0.0f, 1.0f);
    Func retouch_coverage{"u6_retouch_coverage"};
    retouch_coverage(x, y) =
        composition::sample_inpaint_patch(
            bounded_inpaint_atlas, bounded_inpaint_lookup, inpaint_metadata,
            inpaint_lookup.dim(0).extent(), inpaint_lookup.dim(1).extent(), full_x,
            full_y, source_full_width, source_full_height, 3) *
        clamp(p(kBlemish) / 100.0f, 0.0f, 1.0f);
    Func sampled{"u6_sampled"};
    sampled(x, y, c) =
        select(c == 3, source_sampled(x, y, c), retouch_coverage(x, y) > 0.0f,
               lerp(source_sampled(x, y, c), inpaint_patch(x, y, c),
                    retouch_coverage(x, y)),
               source_sampled(x, y, c));

    Func sampled_luma{"u6_sampled_luma"};
    sampled_luma(x, y) = detail::luma(sampled, x, y);
    Func fine_luma{"u6_detail_fine_luma"};
    fine_luma(x, y) = detail::cross_blur_luma(sampled_luma, x, y, 1);
    Func chroma_reference{"u6_chroma_reference"};
    chroma_reference(x, y, c) = detail::cardinal_average(sampled, x, y, c);
    Func chroma_reference_luma{"u6_chroma_reference_luma"};
    chroma_reference_luma(x, y) =
        detail::cardinal_average_luma(sampled_luma, x, y);
    Func denoised{"u6_denoised"};
    denoised(x, y, c) = detail::denoised_channel(
        sampled, sampled_luma, fine_luma, chroma_reference,
        chroma_reference_luma, x, y, c, p(kNoiseReduction), p(kColorNoise));

    Expr control_x =
        (full_x + 0.5f) * cast<float>(local_controls.dim(0).extent()) /
            cast<float>(source_full_width) -
        0.5f;
    Expr control_y =
        (full_y + 0.5f) * cast<float>(local_controls.dim(1).extent()) /
            cast<float>(source_full_height) -
        0.5f;
    Expr control_x_nearest = cast<int>(floor(control_x + 0.5f));
    Expr control_y_nearest = cast<int>(floor(control_y + 0.5f));
    auto control_sample = [&](Expr channel) {
      return finite_or_zero(
          bounded_controls(control_x_nearest, control_y_nearest, channel));
    };
    Func local_control_field{"u6_local_control_field"};
    local_control_field(x, y, c) = control_sample(c);
    auto local_value = [&](int control) {
      return local_control_field(x, y, control);
    };

    Expr face_mask_x = (full_x + 0.5f) *
                           cast<float>(face_mask.dim(0).extent()) /
                           cast<float>(source_full_width) -
                       0.5f;
    Expr face_mask_y = (full_y + 0.5f) *
                           cast<float>(face_mask.dim(1).extent()) /
                           cast<float>(source_full_height) -
                       0.5f;
    Expr face_mask_x0 = cast<int>(floor(face_mask_x));
    Expr face_mask_y0 = cast<int>(floor(face_mask_y));
    Expr face_mask_tx = face_mask_x - floor(face_mask_x);
    Expr face_mask_ty = face_mask_y - floor(face_mask_y);
    auto face_mask_sample = [&](int channel) {
      Expr top = lerp(
          cast<float>(bounded_face_mask(face_mask_x0, face_mask_y0, channel)),
          cast<float>(
              bounded_face_mask(face_mask_x0 + 1, face_mask_y0, channel)),
          face_mask_tx);
      Expr bottom =
          lerp(cast<float>(
                   bounded_face_mask(face_mask_x0, face_mask_y0 + 1, channel)),
               cast<float>(bounded_face_mask(face_mask_x0 + 1, face_mask_y0 + 1,
                                             channel)),
               face_mask_tx);
      return clamp(finite_or_zero(lerp(top, bottom, face_mask_ty)) / 255.0f,
                   0.0f, 1.0f);
    };
    Func feature_protection{"u6_feature_protection"};
    feature_protection(x, y) = face_mask_sample(1);
    Func skin_coverage{"u6_skin_coverage"};
    skin_coverage(x, y) = face_mask_sample(0) *
                          (1.0f - portrait::expanded_protection(
                                      feature_protection, x, y));

    Expr guide_x = (full_x + 0.5f) * cast<float>(detail_guide.dim(0).extent()) /
                       cast<float>(source_full_width) -
                   0.5f;
    Expr guide_y = (full_y + 0.5f) * cast<float>(detail_guide.dim(1).extent()) /
                       cast<float>(source_full_height) -
                   0.5f;
    auto guide_sample = [&](int offset_x, int offset_y, int channel) {
      Expr position_x = guide_x + offset_x;
      Expr position_y = guide_y + offset_y;
      Expr x0 = cast<int>(floor(position_x));
      Expr y0 = cast<int>(floor(position_y));
      Expr tx = position_x - floor(position_x);
      Expr ty = position_y - floor(position_y);
      Expr top = lerp(bounded_guide(x0, y0, channel),
                      bounded_guide(x0 + 1, y0, channel), tx);
      Expr bottom = lerp(bounded_guide(x0, y0 + 1, channel),
                         bounded_guide(x0 + 1, y0 + 1, channel), tx);
      return finite_or_zero(lerp(top, bottom, ty));
    };
    Expr full_luma = detail::luma(denoised, x, y);
    Expr guide_luma = guide_sample(0, 0, 1);
    Expr guide_base_luma =
        (guide_luma * 4.0f + guide_sample(-3, 0, 1) + guide_sample(3, 0, 1) +
         guide_sample(0, -3, 1) + guide_sample(0, 3, 1) +
         guide_sample(-6, 0, 1) + guide_sample(6, 0, 1) +
         guide_sample(0, -6, 1) + guide_sample(0, 6, 1)) /
        12.0f;
    Expr guide_dark = guide_sample(0, 0, 0);
    Expr guide_difference = guide_luma - full_luma;
    Expr range_weight =
        1.0f / (1.0f + guide_difference * guide_difference / (0.06f * 0.06f));
    Expr minimum_rgb =
        min(denoised(x, y, 0), min(denoised(x, y, 1), denoised(x, y, 2)));
    Expr dark_ratio =
        clamp(lerp(clamp(minimum_rgb, 0.0f, 1.0f), guide_dark, range_weight),
              0.0f, 1.0f);
    Expr effective_dehaze =
        clamp(p(kDehaze) + local_value(9), -100.0f, 100.0f);
    Func recovered_luma{"u13_dehazed_luma"};
    recovered_luma(x, y) = detail::dehazed_luma(
        full_luma, minimum_rgb, dark_ratio, effective_dehaze, p(kToneMedianEv));
    Expr dehaze_ratio = select(full_luma > 1.0f / 65536.0f,
                               recovered_luma(x, y) / full_luma, 0.0f);
    Func dehazed{"u6_dehazed"};
    dehazed(x, y, c) =
        select(abs(effective_dehaze) <= 0.00001f, denoised(x, y, c),
               full_luma > 1.0f / 65536.0f,
               max(finite_or_zero(denoised(x, y, c) * dehaze_ratio), 0.0f),
               recovered_luma(x, y));
    Expr dehazed_luma = recovered_luma(x, y);

    Func blemish_reference{"u6_blemish_reference"};
    blemish_reference(x, y, c) =
        portrait::neighborhood_average(sampled, x, y, c);
    Func blemish_difference{"u6_blemish_difference"};
    blemish_difference(x, y) = max(
        portrait::isolated_difference(sampled, x, y, 0),
        max(portrait::isolated_difference(sampled, x, y, 1),
            portrait::isolated_difference(sampled, x, y, 2)));
    Func neighborhood_difference{"u6_skin_neighborhood_difference"};
    neighborhood_difference(x, y) = max(
        abs(sampled(x, y, 0) - blemish_reference(x, y, 0)),
        max(abs(sampled(x, y, 1) - blemish_reference(x, y, 1)),
            abs(sampled(x, y, 2) - blemish_reference(x, y, 2))));
    Func blemish_interior{"u6_blemish_interior"};
    blemish_interior(x, y) = portrait::interior_coverage(skin_coverage, x, y);
    Func portrait_adjusted{"u6_portrait_adjusted"};
    portrait_adjusted(x, y, c) = portrait::adjusted_channel(
        dehazed(x, y, c), sampled(x, y, c), blemish_reference(x, y, c),
        sampled_luma(x, y), guide_base_luma, neighborhood_difference(x, y),
        blemish_interior(x, y), blemish_difference(x, y), 0.0f,
        p(kSkinSmooth), p(kSkinGlow));

    Expr exposure_gain = pow(2.0f, clamp(p(kExposure), -5.0f, 5.0f));
    Expr exposed_red = max(portrait_adjusted(x, y, 0), 0.0f) * exposure_gain;
    Expr exposed_green = max(portrait_adjusted(x, y, 1), 0.0f) * exposure_gain;
    Expr exposed_blue = max(portrait_adjusted(x, y, 2), 0.0f) * exposure_gain;
    Func white_balanced{"u8_white_balanced"};
    white_balanced(x, y, c) =
        white_balance_channel(exposed_red, exposed_green, exposed_blue, c,
                              p(kKelvin), p(kTemperature), p(kTint));
    Expr calibration_enabled = p(kCalibrationMatrixEnabled) > 0.5f;
    Expr calibrated_value =
        white_balanced(x, y, 0) * p(kCalibrationMatrixBase + c * 3) +
        white_balanced(x, y, 1) * p(kCalibrationMatrixBase + c * 3 + 1) +
        white_balanced(x, y, 2) * p(kCalibrationMatrixBase + c * 3 + 2);
    Func calibrated{"u5_calibrated"};
    calibrated(x, y, c) =
        max(finite_or_zero(select(calibration_enabled, calibrated_value,
                                  white_balanced(x, y, c))),
            0.0f);

    auto tone_channel = [&](Func color, Expr channel, Expr contrast,
                            Expr highlights, Expr shadows, Expr whites,
                            Expr blacks, Expr brightness) {
      Expr luma = color(x, y, 0) * 0.2126f + color(x, y, 1) * 0.7152f +
                  color(x, y, 2) * 0.0722f;
      Expr brightness_luma = brightness_mapped_luma(luma, brightness);
      Expr contrast_luma = contrast_mapped_luma(brightness_luma, contrast);
      Expr correction_ev = tone_zone_correction_ev(
          guide_luma, p(kToneLowEv), p(kToneMedianEv), p(kToneHighEv),
          highlights, shadows, whites, blacks);
      Expr mapped_luma = contrast_luma * pow(2.0f, correction_ev);
      Expr ratio = select(luma > 1.0f / 65536.0f, mapped_luma / luma, 0.0f);
      return max(select(luma > 1.0f / 65536.0f, color(x, y, channel) * ratio,
                        mapped_luma),
                 0.0f);
    };

    Func global_tone{"u5_global_tone"};
    global_tone(x, y, c) =
        tone_channel(calibrated, c, p(kContrast), p(kHighlights), p(kShadows),
                     p(kWhites), p(kBlacks), p(kBrightness));

    Expr local_exposure_gain =
        pow(2.0f, clamp(local_value(0), -10.0f, 10.0f));
    Func local_exposed{"u5_local_exposed"};
    local_exposed(x, y, c) = global_tone(x, y, c) * local_exposure_gain;
    Func local_tone{"u5_local_tone"};
    local_tone(x, y, c) = tone_channel(
        local_exposed, c, local_value(1), local_value(3), local_value(4),
        local_value(5), local_value(6), local_value(2));
    Expr local_luma = local_tone(x, y, 0) * 0.2126f +
                      local_tone(x, y, 1) * 0.7152f +
                      local_tone(x, y, 2) * 0.0722f;
    Expr local_chroma =
        max(local_tone(x, y, 0),
            max(local_tone(x, y, 1), local_tone(x, y, 2))) -
        min(local_tone(x, y, 0), min(local_tone(x, y, 1), local_tone(x, y, 2)));
    Expr local_factor =
        max(0.0f, 1.0f +
                      clamp(local_value(11) / 100.0f, -1.0f, 1.0f) +
                      clamp(local_value(10) / 100.0f, -1.0f, 1.0f) *
                          (1.0f - local_chroma));
    Expr local_adjusted =
        local_luma + (local_tone(x, y, c) - local_luma) * local_factor;
    Func blended_tone{"u8_blended_tone"};
    blended_tone(x, y, c) = local_adjusted;
    Func blended_luma{"u8_blended_luma"};
    blended_luma(x, y) = detail::luma(blended_tone, x, y);

    // Preserve the legacy clamped global+local response, then calibrate only
    // the global layer to 3x texture and 4x clarity. Equal-and-opposite local
    // values remove the legacy global term, not the added global response;
    // local-only behavior and mask coverage remain unchanged at global zero.
    constexpr float kGlobalTextureResponseBoost = 2.0f;
    constexpr float kGlobalClarityResponseBoost = 3.0f;
    Expr texture_response =
        slider_response(clamp(p(kTexture) + local_value(7), -100.0f, 100.0f));
    texture_response +=
        slider_response(p(kTexture)) * kGlobalTextureResponseBoost;
    Expr clarity_response =
        slider_response(clamp(p(kClarity) + local_value(8), -100.0f, 100.0f));
    clarity_response +=
        slider_response(p(kClarity)) * kGlobalClarityResponseBoost;
    Expr noise_detail_guard =
        1.0f - clamp(p(kNoiseReduction) / 100.0f, 0.0f, 1.0f) * 0.70f;
    Expr structure_ev =
        detail::structure_correction_ev(
            sampled_luma(x, y), fine_luma(x, y), guide_luma, guide_base_luma,
            blended_luma(x, y), texture_response, clarity_response, p(kSharpen),
            p(kSharpenRadius), p(kSharpenDetail)) *
        noise_detail_guard * (1.0f - repair_coverage(x, y));
    Func detailed_tone{"u8_detailed_tone"};
    detailed_tone(x, y, c) =
        max(blended_tone(x, y, c) * pow(2.0f, structure_ev), 0.0f);
    Expr detailed_luma = detail::luma(detailed_tone, x, y);
    Expr effective_exposure_gain = exposure_gain;
    Expr display_luma =
        exposure_highlight_luma(detailed_luma, effective_exposure_gain);
    Expr display_ratio = select(detailed_luma > 1.0f / 65536.0f,
                                display_luma / detailed_luma, 0.0f);
    Expr display_linear = select(detailed_luma > 1.0f / 65536.0f,
                                 detailed_tone(x, y, c) * display_ratio,
                                 display_luma);
    Expr raw_defaults_enabled = p(kSourceRawDefaults) > 0.5f;
    Expr raw_display_luma = raw_default_mapped_luma(display_luma, p(kRawDefaultGain));
    Expr raw_display_ratio = select(display_luma > 1.0f / 65536.0f,
                                    raw_display_luma / display_luma, 0.0f);
    display_linear = select(
        raw_defaults_enabled,
        select(display_luma > 1.0f / 65536.0f,
               display_linear * raw_display_ratio, raw_display_luma),
        display_linear);
    Func display_rgb{"u5_display_rgb"};
    display_rgb(x, y, c) =
        clamp(linear_to_srgb(display_linear), 0.0f, 1.0f);

    Expr local_mask_x = (full_x + 0.5f) * cast<float>(local_masks.dim(0).extent()) /
                            cast<float>(source_full_width) - 0.5f;
    Expr local_mask_y = (full_y + 0.5f) * cast<float>(local_masks.dim(1).extent()) /
                            cast<float>(source_full_height) - 0.5f;
    auto sample_u8 = [&](Func bounded, Expr fx, Expr fy, Expr channel) {
      Expr x0 = cast<int>(floor(fx));
      Expr y0 = cast<int>(floor(fy));
      Expr tx = fx - floor(fx);
      Expr ty = fy - floor(fy);
      Expr top = lerp(cast<float>(bounded(x0, y0, channel)),
                      cast<float>(bounded(x0 + 1, y0, channel)), tx);
      Expr bottom = lerp(cast<float>(bounded(x0, y0 + 1, channel)),
                         cast<float>(bounded(x0 + 1, y0 + 1, channel)), tx);
      return clamp(finite_or_zero(lerp(top, bottom, ty)) / 255.0f, 0.0f, 1.0f);
    };
    auto local_ai_sample = [&](Expr channel) {
      return sample_u8(bounded_local_masks, local_mask_x, local_mask_y, channel);
    };
    Expr custom_mask_x = (full_x + 0.5f) * cast<float>(custom_masks.dim(0).extent()) /
                             cast<float>(source_full_width) - 0.5f;
    Expr custom_mask_y = (full_y + 0.5f) * cast<float>(custom_masks.dim(1).extent()) /
                             cast<float>(source_full_height) - 0.5f;
    auto local_custom_sample = [&](Expr channel) {
      return sample_u8(bounded_custom_masks, custom_mask_x, custom_mask_y, channel);
    };
    auto local_curve_sample = [&](Expr value, Expr record, Expr channel) {
      Expr scaled = clamp(value, 0.0f, 1.0f) * 255.0f;
      Expr base = cast<int>(floor(scaled));
      Expr frac = scaled - floor(scaled);
      Expr lo = (record * 256 + clamp(base, 0, 255)) * 4 + channel;
      Expr hi = (record * 256 + clamp(base + 1, 0, 255)) * 4 + channel;
      return finite_or_zero(lerp(local_curve(lo), local_curve(hi), frac));
    };
    auto local_hsl_channel = [&](Expr red, Expr green, Expr blue, Expr record,
                                 Expr channel) {
      Expr maximum = max(red, max(green, blue));
      Expr minimum = min(red, min(green, blue));
      Expr chroma = maximum - minimum;
      Expr lightness = (maximum + minimum) * 0.5f;
      Expr saturation = select(chroma <= 1e-6f, 0.0f,
                              chroma / max(1.0f - abs(lightness * 2.0f - 1.0f), 1e-6f));
      Expr hue_numerator = select(chroma <= 1e-6f, 0.0f, maximum == red,
          (green - blue) / chroma, maximum == green,
          2.0f + (blue - red) / chroma, 4.0f + (red - green) / chroma);
      Expr hue = wrap_unit(hue_numerator / 6.0f);
      Expr hue_shift = 0.0f;
      Expr sat_gain = 1.0f;
      Expr light_delta = 0.0f;
      constexpr float centers[8] = {0.0f, 30.0f, 60.0f, 120.0f, 180.0f, 240.0f, 275.0f, 320.0f};
      constexpr float left_spans[8] = {40.0f, 30.0f, 30.0f, 60.0f, 60.0f, 60.0f, 35.0f, 45.0f};
      constexpr float right_spans[8] = {30.0f, 30.0f, 60.0f, 60.0f, 60.0f, 35.0f, 45.0f, 40.0f};
      for (int sector = 0; sector < 8; ++sector) {
        Expr center = centers[sector] / 360.0f;
        Expr signed_distance = hue - center;
        Expr distance = min(abs(signed_distance), 1.0f - abs(signed_distance));
        Expr span = select(signed_distance < 0.0f, left_spans[sector] / 360.0f,
                           right_spans[sector] / 360.0f);
        Expr weight = smooth_unit(1.0f - distance / span);
        Expr hsl_base = record * 24 + sector * 3;
        hue_shift += weight * clamp(local_hsl(hsl_base), -100.0f, 100.0f) * 0.35f / 360.0f;
        sat_gain += weight * clamp(local_hsl(hsl_base + 1), -100.0f, 100.0f) / 100.0f;
        light_delta += weight * clamp(local_hsl(hsl_base + 2), -100.0f, 100.0f) / 100.0f * 0.35f;
      }
      Expr gate = smooth_unit((saturation - 0.03f) / 0.12f);
      Expr adjusted_lightness = clamp(lightness + gate * light_delta *
                                      (1.0f - abs(lightness * 2.0f - 1.0f)), 0.0f, 1.0f);
      return clamp(hsl_to_rgb_channel(wrap_unit(hue + gate * hue_shift),
          clamp(saturation * max(1.0f + gate * (sat_gain - 1.0f), 0.0f), 0.0f, 1.0f),
          adjusted_lightness, channel), 0.0f, 1.0f);
    };

    RDom local_record_domain(
        0, clamp(local_adjustment_count, 0, kLocalAdjustmentMaxRecords),
        "local_record_domain");
    Expr dense = local_record_domain.x;
    Func local_weight{"u8_local_effect_weight"};
    Func local_sum_r{"u8_local_effect_sum_r"};
    Func local_sum_g{"u8_local_effect_sum_g"};
    Func local_sum_b{"u8_local_effect_sum_b"};
    local_weight(x, y) = 0.0f;
    local_sum_r(x, y) = 0.0f;
    local_sum_g(x, y) = 0.0f;
    local_sum_b(x, y) = 0.0f;
    Expr packed = cast<int>(round(p(kLocalAdjustmentBank + dense * kLocalAdjustmentRecordValues)));
    Expr mask = packed / 32;
    Expr raw_semantic = packed % 32;
    Expr semantic = clamp(raw_semantic, 0, kLocalAdjustmentSemantics - 1);
    Expr valid_ai = ((mask == 1) || (mask >= 3 && mask <= 6)) &&
                    raw_semantic >= 0 && raw_semantic < kLocalAdjustmentSemantics;
    Expr valid_background = mask == 2 && raw_semantic == 0;
    Expr valid_custom = mask >= 7 && mask <= 14 && raw_semantic == 0;
    Expr record = clamp(select(mask <= 6, (mask - 1) * kLocalAdjustmentSemantics + semantic,
                               kLocalAdjustmentAiRecords + mask - 7), 0,
                       kLocalAdjustmentMaxRecords - 1);
    Expr coverage = select(
        mask == 2, local_ai_sample(11), mask == 1,
        max(local_ai_sample(semantic),
            max(local_ai_sample(kLocalAdjustmentSemantics + semantic),
                max(local_ai_sample(2 * kLocalAdjustmentSemantics + semantic),
                    local_ai_sample(3 * kLocalAdjustmentSemantics + semantic)))),
        mask >= 3 && mask <= 6,
        local_ai_sample((mask - 3) * kLocalAdjustmentSemantics + semantic),
        mask >= 7 && mask <= 14, local_custom_sample(mask - 7), 0.0f);
    coverage = select(mask == 2 && raw_semantic != 0, 0.0f, clamp(coverage, 0.0f, 1.0f));
    Expr active = valid_ai || valid_background || valid_custom;
    coverage = select(active, coverage, 0.0f);
    Expr r0 = local_curve_sample(display_rgb(x, y, 0), record, 0);
    Expr g0 = local_curve_sample(display_rgb(x, y, 1), record, 0);
    Expr b0 = local_curve_sample(display_rgb(x, y, 2), record, 0);
    Expr r = local_curve_sample(r0, record, 1);
    Expr g = local_curve_sample(g0, record, 2);
    Expr b = local_curve_sample(b0, record, 3);
    local_weight(x, y) += coverage;
    local_sum_r(x, y) += coverage * (local_hsl_channel(r, g, b, record, 0) - display_rgb(x, y, 0));
    local_sum_g(x, y) += coverage * (local_hsl_channel(r, g, b, record, 1) - display_rgb(x, y, 1));
    local_sum_b(x, y) += coverage * (local_hsl_channel(r, g, b, record, 2) - display_rgb(x, y, 2));
    Expr local_denominator = max(1.0f, local_weight(x, y));
    Func local_display_rgb{"u8_local_display_rgb"};
    local_display_rgb(x, y, c) = select(c == 0,
        clamp(display_rgb(x, y, 0) + local_sum_r(x, y) / local_denominator, 0.0f, 1.0f),
        c == 1,
        clamp(display_rgb(x, y, 1) + local_sum_g(x, y) / local_denominator, 0.0f, 1.0f),
        clamp(display_rgb(x, y, 2) + local_sum_b(x, y) / local_denominator, 0.0f, 1.0f));


    // Tone-curve sidecar: 1D float LUT, sample-major channel-minor
    // (sample * 4 + channel), channel 0 = master (RGB), 1..3 = R/G/B.
    // Master is applied first, then the per-channel curve, matching the
    // legacy Lightroom-style stage order.
    auto curve_sample = [&](Expr value, Expr channel) {
      Expr scaled =
          clamp(value, 0.0f, 1.0f) * cast<float>(curve_samples - 1);
      Expr base = cast<int>(floor(scaled));
      Expr frac = scaled - floor(scaled);
      Expr lo = clamp(base, 0, curve_samples - 1) * 4 + channel;
      Expr hi = clamp(base + 1, 0, curve_samples - 1) * 4 + channel;
      return finite_or_zero(lerp(curves(lo), curves(hi), frac));
    };
    Func curved{"u5_curved"};
    curved(x, y, c) =
        select(p(kApplyCurve) > 0.5f,
               clamp(curve_sample(curve_sample(local_display_rgb(x, y, c), 0), c + 1),
                     0.0f, 1.0f),
               local_display_rgb(x, y, c));

    // The HSL selector (hue/saturation used for band weights) is computed
    // from a 3x3-gaussian-blurred copy. Preview renders alias full-res sensor
    // noise into per-pixel hue/saturation estimates, and a plain cross blur
    // cannot suppress Nyquist-rate noise; the gaussian cuts it ~3x before it
    // can flicker the band weights or the chroma gate. Reconstruction still
    // uses the pixel's own components below, so no sharpness is lost.
    Func curved_soft{"u5_curved_soft"};
    curved_soft(x, y, c) =
        (curved(x, y, c) * 4.0f +
         (curved(x - 1, y, c) + curved(x + 1, y, c) + curved(x, y - 1, c) +
          curved(x, y + 1, c)) *
             2.0f +
         curved(x - 1, y - 1, c) + curved(x + 1, y - 1, c) +
         curved(x - 1, y + 1, c) + curved(x + 1, y + 1, c)) /
        16.0f;
    Expr selector_max =
        max(curved_soft(x, y, 0),
            max(curved_soft(x, y, 1), curved_soft(x, y, 2)));
    Expr selector_min =
        min(curved_soft(x, y, 0),
            min(curved_soft(x, y, 1), curved_soft(x, y, 2)));
    Expr selector_chroma = selector_max - selector_min;
    Expr selector_saturation =
        select(selector_chroma <= 1e-6f, 0.0f,
               selector_chroma /
                   max(1.0f -
                           abs((selector_max + selector_min) - 1.0f),
                       1e-6f));
    Expr selector_hue_numerator = select(
        selector_chroma <= 1e-6f, 0.0f, selector_max == curved_soft(x, y, 0),
        (curved_soft(x, y, 1) - curved_soft(x, y, 2)) / selector_chroma,
        selector_max == curved_soft(x, y, 1),
        2.0f + (curved_soft(x, y, 2) - curved_soft(x, y, 0)) / selector_chroma,
        4.0f + (curved_soft(x, y, 0) - curved_soft(x, y, 1)) / selector_chroma);
    Expr selector_hue = wrap_unit(selector_hue_numerator / 6.0f);

    Expr curved_max =
        max(curved(x, y, 0), max(curved(x, y, 1), curved(x, y, 2)));
    Expr curved_min =
        min(curved(x, y, 0), min(curved(x, y, 1), curved(x, y, 2)));
    Expr curved_chroma = curved_max - curved_min;
    Expr curved_lightness = (curved_max + curved_min) * 0.5f;
    Expr curved_saturation = select(
        curved_chroma <= 1e-6f, 0.0f,
        curved_chroma / max(1.0f - abs(curved_lightness * 2.0f - 1.0f), 1e-6f));
    // Standard HSL hue must be the exact inverse of hsl_to_rgb_channel.
    // The previous opponent-plane atan2 angle agrees at primaries and sector
    // centers but shifts arbitrary colors even when every HSL control is zero.
    Expr hue_numerator = select(
        curved_chroma <= 1e-6f, 0.0f, curved_max == curved(x, y, 0),
        (curved(x, y, 1) - curved(x, y, 2)) / curved_chroma,
        curved_max == curved(x, y, 1),
        2.0f + (curved(x, y, 2) - curved(x, y, 0)) / curved_chroma,
        4.0f + (curved(x, y, 0) - curved(x, y, 1)) / curved_chroma);
    Expr curved_hue = wrap_unit(hue_numerator / 6.0f);
    Expr hsl_hue_shift = 0.0f;
    Expr hsl_saturation = 1.0f;
    Expr hsl_lightness = 0.0f;
    constexpr float hsl_sector_centers_degrees[8] = {
        0.0f, 30.0f, 60.0f, 120.0f, 180.0f, 240.0f, 275.0f, 320.0f};
    // Per-sector falloff: each sector's influence reaches zero exactly at
    // its adjacent sector CENTERS (asymmetric spans toward the left/right
    // neighbor). This yields a partition of unity - the summed weight is 1.0
    // at every hue - so no hue is unserved and neighbor bands hand off
    // continuously at each center. The fixed +/-45 degree radius used before
    // both under-served mid-gap hues (90/150/210/300 degrees fell to ~0.15
    // total) and let the red (0) sector cover brown hair (~20 degrees), since
    // red and orange centers are only 30 degrees apart. Darktable colorzones
    // bands tile the hue circle; these spans are independently derived from
    // the actual center spacing. Minimum absolute span 16 degrees guards the
    // tightest gaps.
    constexpr float hsl_sector_left_spans_degrees[8] = {
        40.0f, 30.0f, 30.0f, 60.0f, 60.0f, 60.0f, 35.0f, 45.0f};
    constexpr float hsl_sector_right_spans_degrees[8] = {
        30.0f, 30.0f, 60.0f, 60.0f, 60.0f, 35.0f, 45.0f, 40.0f};
    for (int sector = 0; sector < 8; ++sector) {
      Expr center = hsl_sector_centers_degrees[sector] / 360.0f;
      Expr left_span = hsl_sector_left_spans_degrees[sector] / 360.0f;
      Expr right_span = hsl_sector_right_spans_degrees[sector] / 360.0f;
      Expr distance = abs(selector_hue - center);
      distance = min(distance, 1.0f - distance);
      Expr signed_distance = select(selector_hue - center > 0.5f,
                                    distance - 1.0f,
                                    select(selector_hue - center < -0.5f,
                                           distance + 1.0f,
                                           selector_hue - center));
      Expr span = select(signed_distance < 0.0f, left_span, right_span);
      Expr weight = clamp(1.0f - distance / span, 0.0f, 1.0f);
      weight = weight * weight * (3.0f - 2.0f * weight);
      hsl_hue_shift += weight *
                       clamp(p(kHslBase + sector * 3), -100.0f, 100.0f) *
                       0.35f / 360.0f;
      hsl_saturation += weight *
                        clamp(p(kHslBase + sector * 3 + 1), -100.0f, 100.0f) /
                        100.0f;
      hsl_lightness += weight *
                       clamp(p(kHslBase + sector * 3 + 2), -100.0f, 100.0f) /
                       100.0f * 0.35f;
    }
    // Fade hue and lightness selection to neutral for low-chroma pixels.
    // Otherwise an undefined gray hue (represented as zero) makes the red
    // sector change neutral grays. Saturation needs no gate because S=0 is
    // already invariant under multiplication.
    // Wide transition: the gate multiplies the lightness delta, so any
    // residual selector noise in the knee becomes luminance noise directly.
    Expr hsl_chroma_gate = smooth_unit((selector_saturation - 0.03f) / 0.12f);
    hsl_hue_shift *= hsl_chroma_gate;
    hsl_lightness *= hsl_chroma_gate;
    Func hsl_controls{"u5_hsl_controls"};
    hsl_controls(x, y, c) = select(c == 0, hsl_hue_shift, c == 1,
                                   max(hsl_saturation, 0.0f), hsl_lightness);
    Expr adjusted_hsl_hue = wrap_unit(curved_hue + hsl_controls(x, y, 0));
    Expr adjusted_hsl_saturation =
        clamp(curved_saturation * hsl_controls(x, y, 1), 0.0f, 1.0f);
    // Lightness is applied as a multiplicative gain shared by all three
    // channels (an additive HSL-space shift makes each channel's sensitivity
    // depend on the pixel's noisy hue -> color sand). The gain itself must
    // also be noise-free: 1 + delta/L differentiates per-pixel luma noise
    // (skin texture turns to sand), so both the delta and the lightness come
    // from the blurred selector. At delta=0 the gain is exactly 1.
    Expr selector_lightness = (selector_max + selector_min) * 0.5f;
    Expr hsl_lightness_delta =
        hsl_controls(x, y, 2) *
        (1.0f - abs(selector_lightness * 2.0f - 1.0f));
    Func hsl_gain_field{"u5_hsl_gain_field"};
    hsl_gain_field(x, y) =
        clamp((selector_lightness + hsl_lightness_delta) /
                  max(selector_lightness, 1.0f / 65536.0f),
              0.0f, 4.0f);
    // Final insurance: smooth the gain field itself. Any selector noise that
    // survived (aliased preview pixels sit at Nyquist) must not become
    // per-pixel luminance noise. At zero delta the gain is exactly 1, so the
    // blur is lossless when no lightness adjustment is active.
    Func hsl_gain{"u5_hsl_gain"};
    hsl_gain(x, y) =
        (hsl_gain_field(x, y) * 4.0f +
         (hsl_gain_field(x - 1, y) + hsl_gain_field(x + 1, y) +
          hsl_gain_field(x, y - 1) + hsl_gain_field(x, y + 1)) *
             2.0f +
         hsl_gain_field(x - 1, y - 1) + hsl_gain_field(x + 1, y - 1) +
         hsl_gain_field(x - 1, y + 1) + hsl_gain_field(x + 1, y + 1)) /
        16.0f;
    Func hsl_rgb{"u5_hsl_rgb"};
    hsl_rgb(x, y, c) =
        clamp(hsl_to_rgb_channel(adjusted_hsl_hue, adjusted_hsl_saturation,
                                 curved_lightness, c) *
                  hsl_gain(x, y),
              0.0f, 1.0f);

    Func final_rgb{"u5_final_rgb"};
    final_rgb(x, y, c) =
        composition::finish_color_channel(hsl_rgb, x, y, c, p);

    Expr final_luma = final_rgb(x, y, 0) * 0.2126f +
                      final_rgb(x, y, 1) * 0.7152f +
                      final_rgb(x, y, 2) * 0.0722f;
    Func finish_controls{"u6_finish_controls"};
    Expr finish_gain = composition::vignette_gain(
        global_x, global_y, canvas_width, canvas_height, p);
    Expr finish_grain = composition::grain_offset(
        global_x, global_y, clamp(final_luma * finish_gain, 0.0f, 1.0f), p);
    finish_controls(x, y, c) =
        select(c == 0, finish_gain, c == 1, finish_grain, 0.0f);
    Func composed_rgb{"u6_composed_rgb"};
    composed_rgb(x, y, c) =
        clamp(finite_or_zero(final_rgb(x, y, c) * finish_controls(x, y, 0) +
                             finish_controls(x, y, 1)),
              0.0f, 1.0f);

    frame(x, y) =
        composition::pack_rgba8(composed_rgb(x, y, 0), composed_rgb(x, y, 1),
                                composed_rgb(x, y, 2), sampled(x, y, 3));

    source.dim(2).set_bounds(0, 4).set_stride(1);
    source.dim(0).set_stride(4);
    detail_guide.dim(2)
        .set_bounds(0, detail::kDetailGuideChannels)
        .set_stride(1);
    detail_guide.dim(0).set_stride(detail::kDetailGuideChannels);
    face_mask.dim(2).set_bounds(0, 4).set_stride(1);
    face_mask.dim(0).set_stride(4);
    inpaint_atlas.dim(2).set_bounds(0, 4).set_stride(1);
    inpaint_atlas.dim(0).set_stride(4);
    inpaint_metadata.dim(0).set_bounds(0, 8);
    inpaint_metadata.dim(1).set_bounds(0, 16);
    warp.dim(2).set_bounds(0, 2).set_stride(1);
    warp.dim(0).set_stride(2);
    local_controls.dim(2).set_bounds(0, 13).set_stride(1);
    local_controls.dim(0).set_stride(13);
    local_masks.dim(2).set_bounds(0, kLocalToneChannels).set_stride(1);
    local_masks.dim(0).set_stride(kLocalToneChannels);
    custom_masks.dim(2).set_bounds(0, 8).set_stride(1);
    custom_masks.dim(0).set_stride(8);
    local_curve.dim(0).set_bounds(0, kLocalAdjustmentMaxRecords * 256 * 4);
    local_hsl.dim(0).set_bounds(0, kLocalAdjustmentMaxRecords * 24);
    params.dim(0).set_bounds(0, kRenderParameterFloats);
    source.set_estimates({{0, 1024}, {0, 768}, {0, 4}});
    detail_guide.set_estimates({{0, 256}, {0, 192}, {0, 2}});
    face_mask.set_estimates({{0, 512}, {0, 512}, {0, 4}});
    inpaint_atlas.set_estimates({{0, 512}, {0, 512}, {0, 4}});
    inpaint_lookup.set_estimates({{0, 1024}, {0, 768}});
    inpaint_metadata.set_estimates({{0, 8}, {0, 16}});
    warp.set_estimates({{0, 512}, {0, 512}, {0, 2}});
    local_controls.set_estimates({{0, 512}, {0, 512}, {0, 13}});
    local_masks.set_estimates({{0, 512}, {0, 512}, {0, kLocalToneChannels}});
    custom_masks.set_estimates({{0, 512}, {0, 512}, {0, 8}});
    local_curve.set_estimates({{0, kLocalAdjustmentMaxRecords * 256 * 4}});
    local_hsl.set_estimates({{0, kLocalAdjustmentMaxRecords * 24}});
    local_adjustment_count.set_estimate(8);
    curves.set_estimates({{0, 1024}});
    color_editor.set_estimates({{0, 48}});
    params.set_estimates({{0, kRenderParameterFloats}});
    frame.set_estimates({{0, 1024}, {0, 768}});

    if (get_target().has_gpu_feature()) {
      Var xo{"xo"}, yo{"yo"}, xi{"xi"}, yi{"yi"};
      const bool opencl = get_target().has_feature(Target::OpenCL);
      int tile_width =
          export_schedule
              ? (opencl ? pixelmaster::schedule::kOpenClExportTileWidth
                        : pixelmaster::schedule::kExportTileWidth)
              : (opencl ? pixelmaster::schedule::kOpenClPreviewTileWidth
                        : pixelmaster::schedule::kPreviewTileWidth);
      int tile_height =
          export_schedule
              ? (opencl ? pixelmaster::schedule::kOpenClExportTileHeight
                        : pixelmaster::schedule::kExportTileHeight)
              : (opencl ? pixelmaster::schedule::kOpenClPreviewTileHeight
                        : pixelmaster::schedule::kPreviewTileHeight);
      frame.gpu_tile(x, y, xo, yo, xi, yi, tile_width, tile_height,
                     TailStrategy::GuardWithIf);
      sampled.compute_at(frame, xo)
          .store_in(MemoryType::GPUShared)
          .bound(c, 0, 4)
          .unroll(c)
          .gpu_threads(x, y);
      inpaint_patch.compute_at(sampled, x).bound(c, 0, 4).unroll(c);
      retouch_coverage.compute_at(sampled, x);
      repair_coverage.compute_at(frame, xi);
      white_balanced.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      calibrated.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      recovered_luma.compute_at(frame, xi);
      dehazed.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      feature_protection.compute_at(frame, xi);
      skin_coverage.compute_at(frame, xi);
      blemish_reference.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      blemish_difference.compute_at(frame, xi);
      neighborhood_difference.compute_at(frame, xi);
      blemish_interior.compute_at(frame, xi);
      portrait_adjusted.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      global_tone.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      local_control_field.compute_at(frame, xi).bound(c, 0, 13);
      local_exposed.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      local_tone.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      blended_tone.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      blended_luma.compute_at(frame, xi);
      detailed_tone.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      local_display_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      display_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      curved.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      curved_soft.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      hsl_gain_field.compute_at(frame, xi);
      hsl_gain.compute_at(frame, xi);
      hsl_controls.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      hsl_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      final_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      finish_controls.compute_at(frame, xi).bound(c, 0, 2).unroll(c);
      composed_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
    } else {
      frame.vectorize(x, 8, TailStrategy::GuardWithIf).parallel(y);
      sampled.compute_at(frame, y).bound(c, 0, 4).vectorize(x, 8).unroll(c);
      inpaint_patch.compute_at(sampled, x).bound(c, 0, 4).unroll(c);
      retouch_coverage.compute_at(sampled, x);
      repair_coverage.compute_at(frame, y).vectorize(x, 8);
      white_balanced.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(
          c);
      calibrated.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      recovered_luma.compute_at(frame, y).vectorize(x, 8);
      dehazed.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      feature_protection.compute_at(frame, y).vectorize(x, 8);
      skin_coverage.compute_at(frame, y).vectorize(x, 8);
      blemish_reference.compute_at(frame, y)
          .bound(c, 0, 3)
          .vectorize(x, 8)
          .unroll(c);
      blemish_difference.compute_at(frame, y).vectorize(x, 8);
      neighborhood_difference.compute_at(frame, y).vectorize(x, 8);
      blemish_interior.compute_at(frame, y).vectorize(x, 8);
      portrait_adjusted.compute_at(frame, y)
          .bound(c, 0, 3)
          .vectorize(x, 8)
          .unroll(c);
      global_tone.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      local_control_field.compute_at(frame, y)
          .bound(c, 0, 13)
          .vectorize(x, 8)
          .unroll(c);
      local_exposed.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(
          c);
      local_tone.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      blended_tone.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(
          c);
      blended_luma.compute_at(frame, y).vectorize(x, 8);
      detailed_tone.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(
          c);
      local_display_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      display_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      curved.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      curved_soft.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      hsl_gain_field.compute_at(frame, y).vectorize(x, 8);
      hsl_gain.compute_at(frame, y).vectorize(x, 8);
      hsl_controls.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(
          c);
      hsl_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      final_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      finish_controls.compute_at(frame, y)
          .bound(c, 0, 2)
          .vectorize(x, 8)
          .unroll(c);
      composed_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(
          c);
    }
  }
};

} // namespace

HALIDE_REGISTER_GENERATOR(RenderToneColor, pm_u5_render)
