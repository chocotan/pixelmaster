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
  Input<Buffer<float, 3>> local_masks{"local_masks"};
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
    Func bounded_masks = BoundaryConditions::repeat_edge(local_masks);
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
    repair_coverage(x, y) = composition::sample_inpaint_patch(
        bounded_inpaint_atlas, bounded_inpaint_lookup, inpaint_metadata,
        inpaint_lookup.dim(0).extent(), inpaint_lookup.dim(1).extent(), full_x,
        full_y, source_full_width, source_full_height, 3);
    Func sampled{"u6_sampled"};
    sampled(x, y, c) =
        select(c == 3, source_sampled(x, y, c), inpaint_patch(x, y, 3) > 0.0f,
               lerp(source_sampled(x, y, c), inpaint_patch(x, y, c),
                    inpaint_patch(x, y, 3)),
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

    Expr mask_x = (full_x + 0.5f) * cast<float>(local_masks.dim(0).extent()) /
                      cast<float>(source_full_width) -
                  0.5f;
    Expr mask_y = (full_y + 0.5f) * cast<float>(local_masks.dim(1).extent()) /
                      cast<float>(source_full_height) -
                  0.5f;
    Expr mask_x0 = cast<int>(floor(mask_x));
    Expr mask_y0 = cast<int>(floor(mask_y));
    Expr mask_tx = mask_x - floor(mask_x);
    Expr mask_ty = mask_y - floor(mask_y);
    Expr mask_semantic = clamp(cast<int>(round(p(kLocalSemantic))), 0, 4);
    Expr requested_person = clamp(cast<int>(round(p(kLocalMask))) - 3, 0, 3);
    auto bank_sample = [&](Expr channel) {
      Expr top = lerp(bounded_masks(mask_x0, mask_y0, channel),
                      bounded_masks(mask_x0 + 1, mask_y0, channel), mask_tx);
      Expr bottom =
          lerp(bounded_masks(mask_x0, mask_y0 + 1, channel),
               bounded_masks(mask_x0 + 1, mask_y0 + 1, channel), mask_tx);
      return clamp(finite_or_zero(lerp(top, bottom, mask_ty)), 0.0f, 1.0f);
    };
    Expr selected_person = bank_sample(requested_person * 5 + mask_semantic);
    Expr all_people = max(bank_sample(mask_semantic),
                          max(bank_sample(5 + mask_semantic),
                              max(bank_sample(10 + mask_semantic),
                                  bank_sample(15 + mask_semantic))));
    Expr whole_person_union =
        max(bank_sample(0),
            max(bank_sample(5), max(bank_sample(10), bank_sample(15))));
    Expr selector = clamp(cast<int>(round(p(kLocalMask))), 0, 6);
    Expr selected_coverage =
        select(selector == 1, all_people, selector == 2,
               1.0f - whole_person_union, selector >= 3, selected_person, 0.0f);
    Func local_coverage{"u6_local_coverage"};
    local_coverage(x, y) = clamp(selected_coverage, 0.0f, 1.0f);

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
    Func skin_coverage{"u6_skin_coverage"};
    skin_coverage(x, y) = face_mask_sample(0);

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
        (guide_luma * 4.0f + guide_sample(-1, 0, 1) + guide_sample(1, 0, 1) +
         guide_sample(0, -1, 1) + guide_sample(0, 1, 1)) /
        8.0f;
    Expr guide_dark = guide_sample(0, 0, 0);
    Expr guide_difference = guide_luma - full_luma;
    Expr range_weight =
        1.0f / (1.0f + guide_difference * guide_difference / (0.06f * 0.06f));
    Expr minimum_rgb =
        min(denoised(x, y, 0), min(denoised(x, y, 1), denoised(x, y, 2)));
    Expr dark_ratio =
        clamp(lerp(clamp(minimum_rgb, 0.0f, 1.0f), guide_dark, range_weight),
              0.0f, 1.0f);
    Expr effective_dehaze = clamp(
        p(kDehaze) + local_coverage(x, y) * p(kLocalDehaze), -100.0f, 100.0f);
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

    Func portrait_adjusted{"u6_portrait_adjusted"};
    portrait_adjusted(x, y, c) = portrait::adjusted_skin_channel(
        dehazed(x, y, c), dehazed_luma, fine_luma(x, y),
        chroma_reference(x, y, c), chroma_reference_luma(x, y), c,
        skin_coverage(x, y), p(kSkinSmooth), p(kBlemish), p(kKeepTexture),
        p(kDeoil), p(kSkinTexture), p(kSkinGlow), p(kSkinWhiten), p(kSkinRuddy),
        p(kFaceBright), p(kFaceSkinUniform));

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

    auto tone_channel = [&](Func color, Expr channel, int contrast_index,
                            int highlights_index, int shadows_index,
                            int whites_index, int blacks_index,
                            int brightness_index) {
      Expr luma = color(x, y, 0) * 0.2126f + color(x, y, 1) * 0.7152f +
                  color(x, y, 2) * 0.0722f;
      Expr brightness_luma = brightness_mapped_luma(luma, p(brightness_index));
      Expr contrast_luma =
          contrast_mapped_luma(brightness_luma, p(contrast_index));
      Expr correction_ev = tone_zone_correction_ev(
          guide_luma, p(kToneLowEv), p(kToneMedianEv), p(kToneHighEv),
          p(highlights_index), p(shadows_index), p(whites_index),
          p(blacks_index));
      Expr mapped_luma = contrast_luma * pow(2.0f, correction_ev);
      Expr ratio = select(luma > 1.0f / 65536.0f, mapped_luma / luma, 0.0f);
      return max(select(luma > 1.0f / 65536.0f, color(x, y, channel) * ratio,
                        mapped_luma),
                 0.0f);
    };

    Func global_tone{"u5_global_tone"};
    global_tone(x, y, c) =
        tone_channel(calibrated, c, kContrast, kHighlights, kShadows, kWhites,
                     kBlacks, kBrightness);

    Expr local_exposure_gain = pow(2.0f, clamp(p(kLocalExposure), -5.0f, 5.0f));
    Func local_exposed{"u5_local_exposed"};
    local_exposed(x, y, c) = global_tone(x, y, c) * local_exposure_gain;
    Func local_tone{"u5_local_tone"};
    local_tone(x, y, c) = tone_channel(
        local_exposed, c, kLocalContrast, kLocalHighlights, kLocalShadows,
        kLocalWhites, kLocalBlacks, kLocalBrightness);
    Expr local_luma = local_tone(x, y, 0) * 0.2126f +
                      local_tone(x, y, 1) * 0.7152f +
                      local_tone(x, y, 2) * 0.0722f;
    Expr local_chroma =
        max(local_tone(x, y, 0),
            max(local_tone(x, y, 1), local_tone(x, y, 2))) -
        min(local_tone(x, y, 0), min(local_tone(x, y, 1), local_tone(x, y, 2)));
    Expr local_factor =
        max(0.0f, 1.0f + clamp(p(kLocalSaturation) / 100.0f, -1.0f, 1.0f) +
                      clamp(p(kLocalVibrance) / 100.0f, -1.0f, 1.0f) *
                          (1.0f - local_chroma));
    Expr local_adjusted =
        local_luma + (local_tone(x, y, c) - local_luma) * local_factor;
    Expr local_mix = local_coverage(x, y);
    Func blended_tone{"u8_blended_tone"};
    blended_tone(x, y, c) =
        lerp(global_tone(x, y, c), local_adjusted, local_mix);
    Func blended_luma{"u8_blended_luma"};
    blended_luma(x, y) = detail::luma(blended_tone, x, y);

    // Preserve the legacy clamped global+local response, then calibrate only
    // the global layer to 3x texture and 4x clarity. Equal-and-opposite local
    // values remove the legacy global term, not the added global response;
    // local-only behavior and mask coverage remain unchanged at global zero.
    constexpr float kGlobalTextureResponseBoost = 2.0f;
    constexpr float kGlobalClarityResponseBoost = 3.0f;
    Expr texture_response = slider_response(
        clamp(p(kTexture) + local_mix * p(kLocalTexture), -100.0f, 100.0f));
    texture_response +=
        slider_response(p(kTexture)) * kGlobalTextureResponseBoost;
    Expr clarity_response = slider_response(
        clamp(p(kClarity) + local_mix * p(kLocalClarity), -100.0f, 100.0f));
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
    Expr effective_exposure_gain =
        exposure_gain * lerp(1.0f, local_exposure_gain, local_mix);
    Expr display_luma =
        exposure_highlight_luma(detailed_luma, effective_exposure_gain);
    Expr display_ratio = select(detailed_luma > 1.0f / 65536.0f,
                                display_luma / detailed_luma, 0.0f);
    Expr display_linear = select(detailed_luma > 1.0f / 65536.0f,
                                 detailed_tone(x, y, c) * display_ratio,
                                 display_luma);
    Expr raw_defaults_enabled = p(kSourceRawDefaults) > 0.5f;
    Expr raw_display_luma = raw_default_mapped_luma(display_luma);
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

    auto apply_levels = [&](Expr value, Expr base) {
      Expr input_black = clamp(p(base), 0.0f, 0.999f);
      Expr input_white = clamp(p(base + 1), input_black + 0.001f, 1.0f);
      Expr gamma = clamp(p(base + 2), 0.2f, 5.0f);
      Expr output_black = clamp(p(base + 3), 0.0f, 1.0f);
      Expr output_white = clamp(p(base + 4), output_black, 1.0f);
      Expr normalized = clamp(
          (value - input_black) / (input_white - input_black), 0.0f, 1.0f);
      return lerp(output_black, output_white, pow(normalized, 1.0f / gamma));
    };
    auto curve_sample = [&](Expr value, Expr channel) {
      Expr last = max(curve_samples - 1, 0);
      Expr scaled =
          clamp(value, 0.0f, 1.0f) * cast<float>(max(curve_samples - 1, 1));
      Expr lower = clamp(cast<int>(floor(scaled)), 0, last);
      Expr upper = clamp(lower + 1, 0, last);
      Expr sampled_curve =
          lerp(curves(lower * 4 + channel), curves(upper * 4 + channel),
               scaled - floor(scaled));
      return select(curve_samples >= 2 && p(kApplyCurve) > 0.5f,
                    clamp(finite_or_zero(sampled_curve), 0.0f, 1.0f), value);
    };
    Expr leveled = apply_levels(display_rgb(x, y, c), kLevelsInBlack);
    leveled = apply_levels(leveled, kRgbLevelsBase + c * 5);
    Expr master_curve = curve_sample(leveled, 0);
    Func curved{"u5_curved"};
    curved(x, y, c) = curve_sample(master_curve, c + 1);

    Expr curved_max =
        max(curved(x, y, 0), max(curved(x, y, 1), curved(x, y, 2)));
    Expr curved_min =
        min(curved(x, y, 0), min(curved(x, y, 1), curved(x, y, 2)));
    Expr curved_chroma = curved_max - curved_min;
    Expr curved_lightness = (curved_max + curved_min) * 0.5f;
    Expr curved_saturation = select(
        curved_chroma <= 1e-6f, 0.0f,
        curved_chroma / max(1.0f - abs(curved_lightness * 2.0f - 1.0f), 1e-6f));
    Expr curved_hue =
        atan2(1.7320508f * (curved(x, y, 1) - curved(x, y, 2)),
              2.0f * curved(x, y, 0) - curved(x, y, 1) - curved(x, y, 2)) /
        6.2831853f;
    curved_hue = select(curved_hue < 0.0f, curved_hue + 1.0f, curved_hue);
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
      Expr distance = abs(curved_hue - center);
      distance = min(distance, 1.0f - distance);
      Expr signed_distance = select(curved_hue - center > 0.5f,
                                    distance - 1.0f,
                                    select(curved_hue - center < -0.5f,
                                           distance + 1.0f,
                                           curved_hue - center));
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
                       100.0f * 0.25f;
    }
    // Darktable colorzones (smooth mode) fades hue rotation toward zero for
    // desaturated pixels; lightness still applies. Without this, dark brown
    // hair is hue-rotated by the red sector even though its chroma is low.
    Expr hsl_hue_gate = smooth_unit((curved_saturation - 0.04f) / 0.08f);
    hsl_hue_shift *= hsl_hue_gate;
    Func hsl_controls{"u5_hsl_controls"};
    hsl_controls(x, y, c) = select(c == 0, hsl_hue_shift, c == 1,
                                   max(hsl_saturation, 0.0f), hsl_lightness);
    Expr adjusted_hsl_hue = wrap_unit(curved_hue + hsl_controls(x, y, 0));
    Expr adjusted_hsl_saturation =
        clamp(curved_saturation * hsl_controls(x, y, 1), 0.0f, 1.0f);
    Expr adjusted_hsl_lightness = clamp(
        curved_lightness + hsl_controls(x, y, 2) *
                               (1.0f - abs(curved_lightness * 2.0f - 1.0f)),
        0.0f, 1.0f);
    Func hsl_rgb{"u5_hsl_rgb"};
    hsl_rgb(x, y, c) = hsl_to_rgb_channel(
        adjusted_hsl_hue, adjusted_hsl_saturation, adjusted_hsl_lightness, c);

    Expr editor_max =
        max(hsl_rgb(x, y, 0), max(hsl_rgb(x, y, 1), hsl_rgb(x, y, 2)));
    Expr editor_min =
        min(hsl_rgb(x, y, 0), min(hsl_rgb(x, y, 1), hsl_rgb(x, y, 2)));
    Expr editor_chroma = editor_max - editor_min;
    Expr editor_lightness = (editor_max + editor_min) * 0.5f;
    Expr editor_saturation = select(
        editor_chroma <= 1e-6f, 0.0f,
        editor_chroma / max(1.0f - abs(editor_lightness * 2.0f - 1.0f), 1e-6f));
    Expr editor_hue =
        atan2(1.7320508f * (hsl_rgb(x, y, 1) - hsl_rgb(x, y, 2)),
              2.0f * hsl_rgb(x, y, 0) - hsl_rgb(x, y, 1) - hsl_rgb(x, y, 2)) /
        6.2831853f;
    editor_hue = select(editor_hue < 0.0f, editor_hue + 1.0f, editor_hue);
    Expr selection_union = 0.0f;
    Expr selection_hue_shift = 0.0f;
    Expr selection_saturation = 0.0f;
    Expr selection_lightness = 0.0f;
    Expr uniform_weight = 0.0f;
    Expr uniform_hue_delta = 0.0f;
    Expr uniform_saturation = 0.0f;
    for (int selection = 0; selection < 4; ++selection) {
      auto selection_value = [&](int component) {
        Expr sidecar = finite_or_zero(color_editor(selection * 12 + component));
        return select(selection < color_selection_count, sidecar,
                      p(kColorEditorBase + selection * 12 + component));
      };
      Expr active = clamp(selection_value(0), 0.0f, 1.0f);
      Expr center_hue = selection_value(1) / 360.0f;
      center_hue = center_hue - floor(center_hue);
      Expr center_saturation = clamp(selection_value(2) / 100.0f, 0.0f, 1.0f);
      Expr center_lightness = clamp(selection_value(3) / 100.0f, 0.0f, 1.0f);
      Expr hue_distance = abs(editor_hue - center_hue);
      hue_distance = min(hue_distance, 1.0f - hue_distance);
      Expr hue_inner = clamp(selection_value(4), 0.0f, 180.0f) / 360.0f;
      Expr hue_outer =
          hue_inner + max(clamp(selection_value(5) / 100.0f, 0.0f, 1.0f) / 6.0f,
                          1.0f / 360.0f);
      Expr hue_weight =
          1.0f - smooth_unit((hue_distance - hue_inner) /
                             max(hue_outer - hue_inner, 1.0f / 360.0f));
      Expr light_distance = abs(editor_lightness - center_lightness);
      Expr light_inner = clamp(selection_value(6) / 100.0f, 0.0f, 1.0f);
      Expr light_outer =
          light_inner +
          max(clamp(selection_value(7) / 100.0f, 0.0f, 1.0f) * 0.25f, 0.005f);
      Expr light_weight =
          1.0f - smooth_unit((light_distance - light_inner) /
                             max(light_outer - light_inner, 0.005f));
      Expr saturation_distance = abs(editor_saturation - center_saturation);
      Expr saturated_weight =
          1.0f - smooth_unit((saturation_distance - 0.12f) / 0.23f);
      saturated_weight =
          select(center_saturation > 0.25f,
                 min(saturated_weight,
                     smooth_unit((editor_saturation - 0.04f) / 0.10f)),
                 saturated_weight);
      Expr gray_weight =
          1.0f - smooth_unit((center_saturation - 0.15f) / 0.10f);
      Expr saturation_weight =
          select(editor_saturation < 0.04f, gray_weight, saturated_weight);
      Expr weight = active * hue_weight * light_weight * saturation_weight;
      selection_union = max(selection_union, weight);
      selection_hue_shift +=
          weight * clamp(selection_value(8), -100.0f, 100.0f) * 0.35f / 360.0f;
      selection_saturation +=
          weight * clamp(selection_value(9), -100.0f, 100.0f) / 100.0f;
      selection_lightness +=
          weight * clamp(selection_value(10), -100.0f, 100.0f) / 100.0f * 0.25f;
      Expr this_uniform =
          weight * clamp(selection_value(11) / 100.0f, 0.0f, 1.0f);
      uniform_weight += this_uniform;
      Expr center_hue_delta = center_hue - editor_hue;
      center_hue_delta = center_hue_delta - floor(center_hue_delta + 0.5f);
      uniform_hue_delta += this_uniform * center_hue_delta;
      uniform_saturation += this_uniform * center_saturation;
    }
    Expr uniform_mix = clamp(uniform_weight, 0.0f, 1.0f);
    uniform_hue_delta = uniform_hue_delta / max(uniform_weight, 1e-6f);
    Expr uniform_target_saturation =
        uniform_saturation / max(uniform_weight, 1e-6f);
    Func editor_controls{"u5_editor_controls"};
    editor_controls(x, y, c) =
        select(c == 0, selection_union, c == 1,
               selection_hue_shift + uniform_hue_delta * uniform_mix, c == 2,
               selection_saturation, c == 3, selection_lightness,
               select(uniform_weight > 1e-6f, uniform_target_saturation,
                      editor_saturation));
    Expr adjusted_editor_hue = wrap_unit(editor_hue + editor_controls(x, y, 1));
    Expr shifted_editor_saturation =
        clamp(editor_saturation * max(1.0f + editor_controls(x, y, 2), 0.0f),
              0.0f, 1.0f);
    Expr adjusted_editor_saturation =
        lerp(shifted_editor_saturation, editor_controls(x, y, 4), uniform_mix);
    Expr adjusted_editor_lightness = clamp(
        editor_lightness + editor_controls(x, y, 3) *
                               (1.0f - abs(editor_lightness * 2.0f - 1.0f)),
        0.0f, 1.0f);
    Func editor_rgb{"u5_editor_rgb"};
    editor_rgb(x, y, c) =
        hsl_to_rgb_channel(adjusted_editor_hue, adjusted_editor_saturation,
                           adjusted_editor_lightness, c);

    Expr grading_luma =
        clamp(editor_rgb(x, y, 0) * 0.2126f + editor_rgb(x, y, 1) * 0.7152f +
                  editor_rgb(x, y, 2) * 0.0722f,
              0.0f, 1.0f);
    Expr balance = clamp(p(kGradingBase + 10) / 100.0f, -1.0f, 1.0f);
    Expr blend = clamp(p(kGradingBase + 9) / 100.0f, 0.0f, 1.0f);
    Expr grading_pivot = clamp(0.5f + balance * 0.25f, 0.2f, 0.8f);
    Expr edge_sigma = 0.18f + blend * 0.25f;
    Expr middle_sigma = 0.22f + blend * 0.30f;
    Expr shadow_weight =
        exp(-(grading_luma * grading_luma) / (2.0f * edge_sigma * edge_sigma));
    Expr highlight_distance = 1.0f - grading_luma;
    Expr highlight_weight = exp(-(highlight_distance * highlight_distance) /
                                (2.0f * edge_sigma * edge_sigma));
    Expr middle_distance = grading_luma - grading_pivot;
    Expr mid_weight = exp(-(middle_distance * middle_distance) /
                          (2.0f * middle_sigma * middle_sigma));
    Expr grading_tint = 0.0f;
    for (int wheel = 0; wheel < 3; ++wheel) {
      int base = kGradingBase + wheel * 3;
      Expr wheel_weight = wheel == 0
                              ? shadow_weight
                              : (wheel == 1 ? mid_weight : highlight_weight);
      Expr wheel_hue = p(base) / 360.0f;
      Expr wheel_sat =
          clamp(p(base + 1) / 100.0f, 0.0f, 1.0f) * wheel_weight * 0.44f;
      Expr wheel_color = hsl_to_rgb_channel(wheel_hue, 1.0f, 0.5f, c) - 0.5f;
      grading_tint += wheel_sat * wheel_color;
      grading_tint +=
          clamp(p(base + 2) / 100.0f, -1.0f, 1.0f) * wheel_weight * 0.15f;
    }
    Func graded_rgb{"u5_graded_rgb"};
    graded_rgb(x, y, c) = editor_rgb(x, y, c) + grading_tint;

    Func final_rgb{"u5_final_rgb"};
    final_rgb(x, y, c) = composition::finish_color_channel(
        graded_rgb, editor_controls, x, y, c, p);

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
    local_masks.dim(2).set_bounds(0, 20).set_stride(1);
    local_masks.dim(0).set_stride(20);
    params.dim(0).set_bounds(0, kRenderParameterFloats);
    source.set_estimates({{0, 1024}, {0, 768}, {0, 4}});
    detail_guide.set_estimates({{0, 256}, {0, 192}, {0, 2}});
    face_mask.set_estimates({{0, 512}, {0, 512}, {0, 4}});
    inpaint_atlas.set_estimates({{0, 512}, {0, 512}, {0, 4}});
    inpaint_lookup.set_estimates({{0, 1024}, {0, 768}});
    inpaint_metadata.set_estimates({{0, 8}, {0, 16}});
    warp.set_estimates({{0, 512}, {0, 512}, {0, 2}});
    local_masks.set_estimates({{0, 512}, {0, 512}, {0, 20}});
    curves.set_estimates({{0, 1024}});
    color_editor.set_estimates({{0, 48}});
    params.set_estimates({{0, kRenderParameterFloats}});
    frame.set_estimates({{0, 1024}, {0, 768}});

    if (get_target().has_gpu_feature()) {
      Var xo{"xo"}, yo{"yo"}, xi{"xi"}, yi{"yi"};
      int tile_width = export_schedule
                           ? pixelmaster::schedule::kExportTileWidth
                           : pixelmaster::schedule::kPreviewTileWidth;
      int tile_height = export_schedule
                            ? pixelmaster::schedule::kExportTileHeight
                            : pixelmaster::schedule::kPreviewTileHeight;
      frame.gpu_tile(x, y, xo, yo, xi, yi, tile_width, tile_height,
                     TailStrategy::GuardWithIf);
      sampled.compute_at(frame, xo)
          .store_in(MemoryType::GPUShared)
          .bound(c, 0, 4)
          .unroll(c)
          .gpu_threads(x, y);
      inpaint_patch.compute_at(sampled, x).bound(c, 0, 4).unroll(c);
      repair_coverage.compute_at(frame, xi);
      white_balanced.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      calibrated.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      recovered_luma.compute_at(frame, xi);
      dehazed.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      skin_coverage.compute_at(frame, xi);
      portrait_adjusted.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      global_tone.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      local_coverage.compute_at(frame, xi);
      local_exposed.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      local_tone.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      blended_tone.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      blended_luma.compute_at(frame, xi);
      detailed_tone.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      display_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      curved.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      hsl_controls.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      hsl_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      editor_controls.compute_at(frame, xi).bound(c, 0, 5).unroll(c);
      editor_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      graded_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      final_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      finish_controls.compute_at(frame, xi).bound(c, 0, 2).unroll(c);
      composed_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
    } else {
      frame.vectorize(x, 8, TailStrategy::GuardWithIf).parallel(y);
      sampled.compute_at(frame, y).bound(c, 0, 4).vectorize(x, 8).unroll(c);
      inpaint_patch.compute_at(sampled, x).bound(c, 0, 4).unroll(c);
      repair_coverage.compute_at(frame, y).vectorize(x, 8);
      white_balanced.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(
          c);
      calibrated.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      recovered_luma.compute_at(frame, y).vectorize(x, 8);
      dehazed.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      skin_coverage.compute_at(frame, y).vectorize(x, 8);
      portrait_adjusted.compute_at(frame, y)
          .bound(c, 0, 3)
          .vectorize(x, 8)
          .unroll(c);
      global_tone.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      local_coverage.compute_at(frame, y).vectorize(x, 8);
      local_exposed.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(
          c);
      local_tone.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      blended_tone.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(
          c);
      blended_luma.compute_at(frame, y).vectorize(x, 8);
      detailed_tone.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(
          c);
      display_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      curved.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      hsl_controls.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(
          c);
      hsl_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      editor_controls.compute_at(frame, y)
          .bound(c, 0, 5)
          .vectorize(x, 8)
          .unroll(c);
      editor_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      graded_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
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
