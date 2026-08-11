#include "HalideBuffer.h"
#include "pm_u3_ai_argmax.h"
#include "pm_u3_ai_prepare.h"
#include "pm_u3_lama_compose.h"
#include "pm_u3_lama_restore_compose.h"
#include "pm_u3_mask_resample.h"
#include "pm_u3_semantic_mask.h"
#include "pm_u3_skin_chroma_reference.h"
#include "pm_u3_skin_morphology.h"
#include "pm_u3_stroke_raster.h"
#include "pm_u4_byte_sidecar_cache.h"
#include "pm_u4_float_sidecar_cache.h"
#include "pm_u4_mask_cache.h"
#include "pm_u4_render_geometry.h"
#include "pm_u4_warp_build.h"
#include "pm_u5_render_export.h"
#include "pm_u5_render_preview.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>

using Halide::Runtime::Buffer;

namespace {

void require(bool condition, const char *message) {
  if (!condition) {
    std::fprintf(stderr, "generator contract failure: %s\n", message);
    std::exit(1);
  }
}

float hue_channel(float p, float q, float hue) {
  hue -= std::floor(hue);
  if (hue < 1.0f / 6.0f) {
    return p + (q - p) * 6.0f * hue;
  }
  if (hue < 0.5f) {
    return q;
  }
  if (hue < 2.0f / 3.0f) {
    return p + (q - p) * (2.0f / 3.0f - hue) * 6.0f;
  }
  return p;
}

float srgb_to_linear(float value) {
  return value <= 0.04045f ? value / 12.92f
                           : std::pow((value + 0.055f) / 1.055f, 2.4f);
}

std::array<float, 3> linear_source_for_hsl_center(float hue_degrees) {
  constexpr float saturation = 0.8f;
  constexpr float lightness = 0.5f;
  constexpr float q = lightness + saturation - lightness * saturation;
  constexpr float p = 2.0f * lightness - q;
  const float hue = hue_degrees / 360.0f;
  return {
      srgb_to_linear(hue_channel(p, q, hue + 1.0f / 3.0f)),
      srgb_to_linear(hue_channel(p, q, hue)),
      srgb_to_linear(hue_channel(p, q, hue - 1.0f / 3.0f)),
  };
}

} // namespace

int main() {
  Buffer<uint32_t> rgb(1, 1);
  rgb(0, 0) = 255u | (128u << 8);
  Buffer<float> prepared(2, 1, 3, 1);
  require(pm_u3_ai_prepare(rgb.raw_buffer(), 0, prepared.raw_buffer()) == 0,
          "SCRFD preparation executes");
  require(std::abs(prepared(0, 0, 0, 0) - (255.0f - 127.5f) / 128.0f) < 0.0001f,
          "SCRFD uses RGB centered normalization");
  require(prepared(1, 0, 0, 0) == 0.0f, "SCRFD normalized padding is zero");
  require(pm_u3_ai_prepare(rgb.raw_buffer(), 1, prepared.raw_buffer()) == 0,
          "landmark preparation executes");
  require(std::abs(prepared(0, 0, 1, 0) - (128.0f - 127.5f) / 128.0f) < 0.0001f,
          "landmark input uses centered normalization");
  require(pm_u3_ai_prepare(rgb.raw_buffer(), 2, prepared.raw_buffer()) == 0,
          "pose preparation executes");
  require(std::abs(prepared(0, 0, 1, 0) - 128.0f / 255.0f) < 0.0001f,
          "pose input uses RGB [0,1]");
  require(pm_u3_ai_prepare(rgb.raw_buffer(), 3, prepared.raw_buffer()) == 0,
          "face-parser preparation executes");
  require(std::abs(prepared(0, 0, 0, 0) - (1.0f - 0.485f) / 0.229f) < 0.0001f,
          "face parser uses ImageNet RGB normalization");
  require(pm_u3_ai_prepare(rgb.raw_buffer(), 4, prepared.raw_buffer()) == 0,
          "body-parser preparation executes");
  require(std::abs(prepared(0, 0, 0, 0) - (1.0f - 0.406f) / 0.225f) < 0.0001f,
          "body parser uses its declared channel normalization");
  Buffer<uint32_t> tall_rgb(1, 2);
  tall_rgb(0, 0) = 255u;
  tall_rgb(0, 1) = 255u << 16;
  Buffer<float> body_prepared(2, 2, 3, 1);
  require(pm_u3_ai_prepare(tall_rgb.raw_buffer(), 4,
                           body_prepared.raw_buffer()) == 0,
          "non-square body-parser preparation executes");
  require(std::abs(body_prepared(0, 0, 0, 0) - body_prepared(1, 0, 0, 0)) <
                  0.0001f &&
              std::abs(body_prepared(0, 1, 2, 0) - body_prepared(1, 1, 2, 0)) <
                  0.0001f,
          "body parser stretches the full non-square proxy without letterbox "
          "padding");
  require(pm_u3_ai_prepare(rgb.raw_buffer(), 5, prepared.raw_buffer()) == 0,
          "LaMa preparation executes");
  require(std::abs(prepared(0, 0, 0, 0) - 1.0f) < 0.0001f &&
              std::abs(prepared(0, 0, 1, 0) - 128.0f / 255.0f) < 0.0001f,
          "LaMa preparation is RGB NCHW in [0,1]");
  require(prepared(1, 0, 0, 0) == prepared(0, 0, 0, 0),
          "LaMa non-square padding repeats the edge");

  Buffer<float> logits(2, 1, 3, 1);
  logits(0, 0, 0, 0) = 5.0f;
  logits(0, 0, 1, 0) = 5.0f;
  logits(0, 0, 2, 0) = 4.0f;
  logits(1, 0, 0, 0) = -1.0f;
  logits(1, 0, 1, 0) = 2.0f;
  logits(1, 0, 2, 0) = 3.0f;
  Buffer<uint8_t> classes(2, 1);
  require(pm_u3_ai_argmax(logits.raw_buffer(), classes.raw_buffer()) == 0,
          "argmax executes");
  require(classes(0, 0) == 0, "argmax ties choose the lowest class index");
  require(classes(1, 0) == 2, "argmax chooses the maximum class");

  auto original = Buffer<uint8_t>::make_interleaved(8, 3, 3);
  auto prediction = Buffer<uint8_t>::make_interleaved(8, 3, 3);
  Buffer<uint8_t> empty_mask(8, 3);
  auto patch = Buffer<uint8_t>::make_interleaved(8, 3, 4);
  original.for_each_value([](uint8_t &value) { value = 17; });
  prediction.for_each_value([](uint8_t &value) { value = 240; });
  empty_mask.fill(0);
  require(pm_u3_lama_compose(original.raw_buffer(), prediction.raw_buffer(),
                             empty_mask.raw_buffer(), patch.raw_buffer()) == 0,
          "empty LaMa composition executes");
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 8; ++x) {
      require(patch(x, y, 0) == 17 && patch(x, y, 1) == 17 &&
                  patch(x, y, 2) == 17 && patch(x, y, 3) == 0,
              "empty and outside-mask pixels remain immutable");
    }
  }

  Buffer<float> strokes(4, 2);
  strokes(0, 0) = 3.5f;
  strokes(1, 0) = 1.5f;
  strokes(2, 0) = 2.0f;
  strokes(3, 0) = 1.0f;
  strokes(0, 1) = 3.5f;
  strokes(1, 1) = 1.5f;
  strokes(2, 1) = 0.75f;
  strokes(3, 1) = 0.0f;
  Buffer<uint8_t> stroke_mask(8, 3);
  require(pm_u3_stroke_raster(strokes.raw_buffer(), stroke_mask.raw_buffer()) ==
              0,
          "stroke raster executes");
  require(stroke_mask(3, 1) == 0 && stroke_mask(2, 1) == 255,
          "stroke raster preserves add/erase order");

  Buffer<uint8_t> tiny(1, 1);
  tiny(0, 0) = 255;
  Buffer<uint8_t> wide(17, 1);
  require(pm_u3_mask_resample(tiny.raw_buffer(), wide.raw_buffer()) == 0,
          "extreme non-square mask resample executes");
  for (int x = 0; x < 17; ++x)
    require(wide(x, 0) == 255, "thin mask survives resample");

  Buffer<uint8_t> face_classes(2, 1);
  face_classes(0, 0) = 11;
  face_classes(1, 0) = 0;
  Buffer<uint32_t> face_rgb(2, 1);
  face_rgb(0, 0) = 255u | (128u << 8) | (64u << 16);
  face_rgb(1, 0) = 0;
  Buffer<float> chroma_reference(2);
  require(pm_u3_skin_chroma_reference(face_classes.raw_buffer(),
                                      face_rgb.raw_buffer(),
                                      chroma_reference.raw_buffer()) == 0,
          "skin chroma reference executes");
  const float expected_cb =
      128.0f - 0.168736f * 255.0f - 0.331264f * 128.0f + 0.5f * 64.0f;
  const float expected_cr =
      128.0f + 0.5f * 255.0f - 0.418688f * 128.0f - 0.081312f * 64.0f;
  require(std::abs(chroma_reference(0) - expected_cb) < 0.001f &&
              std::abs(chroma_reference(1) - expected_cr) < 0.001f,
          "skin chroma reference averages class-11 face pixels");
  face_classes.fill(0);
  require(pm_u3_skin_chroma_reference(face_classes.raw_buffer(),
                                      face_rgb.raw_buffer(),
                                      chroma_reference.raw_buffer()) == 0,
          "skin chroma fallback executes");
  require(std::abs(chroma_reference(0) - 0.42f * 255.0f) < 0.001f &&
              std::abs(chroma_reference(1) - 0.60f * 255.0f) < 0.001f,
          "skin chroma fallback matches the retained normalized contract");

  Buffer<uint32_t> lama_source(9, 9);
  lama_source.fill(0);
  Buffer<float> lama_prediction(9, 9, 3, 1);
  for (int y = 0; y < 9; ++y) {
    for (int x = 0; x < 9; ++x) {
      lama_prediction(x, y, 0, 0) = -20.0f;
      lama_prediction(x, y, 1, 0) = 128.4f;
      lama_prediction(x, y, 2, 0) = 300.0f;
    }
  }
  Buffer<uint8_t> lama_mask(9, 9);
  lama_mask.fill(255);
  auto restored = Buffer<uint8_t>::make_interleaved(9, 9, 4);
  require(pm_u3_lama_restore_compose(
              lama_source.raw_buffer(), lama_prediction.raw_buffer(),
              lama_mask.raw_buffer(), restored.raw_buffer()) == 0,
          "LaMa byte-domain restore executes");
  require(restored(4, 4, 0) == 0 && restored(4, 4, 1) == 128 &&
              restored(4, 4, 2) == 255,
          "LaMa byte-domain restore clamps -20/128.4/300 without unit scaling");

  Buffer<float> anchors(4, 512);
  anchors.fill(0.0f);
  for (int index = 0; index < 3; ++index) {
    anchors(0, index) = 24.0f + index * 32.0f;
    anchors(1, index) = 32.0f + index * 16.0f;
    anchors(2, index) = anchors(0, index) + (index == 1 ? -10000.0f : 10000.0f);
    anchors(3, index) = anchors(1, index) + (index == 1 ? 10000.0f : -10000.0f);
  }
  auto warp = Buffer<float>::make_interleaved(16, 16, 2);
  require(pm_u4_warp_build(anchors.raw_buffer(), 2, 128, 128,
                           warp.raw_buffer()) == 0,
          "incomplete warp build executes");
  require(warp.copy_to_host() == 0, "incomplete warp readback executes");
  auto warp_value = [&](int x, int y, int c) {
    return warp.data()[(y * warp.width() + x) * 2 + c];
  };
  for (int y = 0; y < 16; ++y) {
    for (int x = 0; x < 16; ++x) {
      require(warp_value(x, y, 0) == 0.0f && warp_value(x, y, 1) == 0.0f,
              "fewer than three anchors produce identity warp");
    }
  }
  require(pm_u4_warp_build(anchors.raw_buffer(), 3, 128, 128,
                           warp.raw_buffer()) == 0,
          "extreme warp build executes");
  require(warp.copy_to_host() == 0, "extreme warp readback executes");
  for (int y = 1; y < 15; ++y) {
    for (int x = 1; x < 15; ++x) {
      const float dx = warp_value(x, y, 0);
      const float dy = warp_value(x, y, 1);
      require(std::isfinite(dx) && std::isfinite(dy) &&
                  std::hypot(dx, dy) <= 2.57f,
              "extreme warp remains finite and globally bounded");
      const float dxx =
          (warp_value(x + 1, y, 0) - warp_value(x - 1, y, 0)) / 16.0f;
      const float dxy =
          (warp_value(x, y + 1, 0) - warp_value(x, y - 1, 0)) / 16.0f;
      const float dyx =
          (warp_value(x + 1, y, 1) - warp_value(x - 1, y, 1)) / 16.0f;
      const float dyy =
          (warp_value(x, y + 1, 1) - warp_value(x, y - 1, 1)) / 16.0f;
      const float determinant = (1.0f + dxx) * (1.0f + dyy) - dxy * dyx;
      require(determinant >= 0.2f, "bounded warp does not fold over");
    }
  }

  Buffer<uint8_t> byte_input(5), byte_output(5);
  for (int index = 0; index < 5; ++index)
    byte_input(index) = static_cast<uint8_t>(index * 51);
  require(pm_u4_byte_sidecar_cache(byte_input.raw_buffer(),
                                   byte_output.raw_buffer()) == 0,
          "byte sidecar cache executes");
  require(byte_output.copy_to_host() == 0, "byte sidecar readback executes");
  for (int index = 0; index < 5; ++index) {
    require(byte_output.data()[index] == index * 51,
            "byte sidecar cache preserves payload");
  }
  Buffer<float> float_input(3), float_output(3);
  float_input(0) = 0.25f;
  float_input(1) = NAN;
  float_input(2) = -0.5f;
  require(pm_u4_float_sidecar_cache(float_input.raw_buffer(),
                                    float_output.raw_buffer()) == 0,
          "float sidecar cache executes");
  require(float_output.copy_to_host() == 0, "float sidecar readback executes");
  require(float_output.data()[0] == 0.25f && float_output.data()[1] == 0.0f &&
              float_output.data()[2] == -0.5f,
          "float sidecar cache sanitizes non-finite values");

  Buffer<uint8_t> subject(2, 1);
  subject(0, 0) = 0;
  subject(1, 0) = 255;
  auto local_tone = Buffer<float>::make_interleaved(17, 1, 2);
  require(pm_u4_mask_cache(subject.raw_buffer(), local_tone.raw_buffer()) == 0,
          "local-tone mask cache executes");
  require(local_tone.copy_to_host() == 0, "local-tone cache readback executes");
  auto local_value = [&](int x, int c) { return local_tone.data()[x * 2 + c]; };
  for (int x = 0; x < 17; ++x) {
    require(std::isfinite(local_value(x, 0)) &&
                std::abs(local_value(x, 0) + local_value(x, 1) - 1.0f) <
                    0.000001f,
            "subject and background caches stay complementary");
  }

  auto render_source = Buffer<float>::make_interleaved(4, 2, 4);
  for (int y = 0; y < 2; ++y) {
    for (int x = 0; x < 4; ++x) {
      render_source(x, y, 0) = x / 3.0f;
      render_source(x, y, 1) = y;
      render_source(x, y, 2) = 0.25f;
      render_source(x, y, 3) = 1.0f;
    }
  }
  auto identity_warp = Buffer<float>::make_interleaved(1, 1, 2);
  identity_warp(0, 0, 0) = 0.3f;
  identity_warp(0, 0, 1) = -0.2f;
  Buffer<uint32_t> whole(4, 2), left(2, 2), right(2, 2);
  require(pm_u4_render_geometry(render_source.raw_buffer(),
                                identity_warp.raw_buffer(), 4, 2, 4, 2, 0, 0,
                                whole.raw_buffer()) == 0,
          "whole global-coordinate render executes");
  require(pm_u4_render_geometry(render_source.raw_buffer(),
                                identity_warp.raw_buffer(), 4, 2, 4, 2, 0, 0,
                                left.raw_buffer()) == 0,
          "left export tile executes");
  require(pm_u4_render_geometry(render_source.raw_buffer(),
                                identity_warp.raw_buffer(), 4, 2, 4, 2, 2, 0,
                                right.raw_buffer()) == 0,
          "right export tile executes");
  require(whole.copy_to_host() == 0 && left.copy_to_host() == 0 &&
              right.copy_to_host() == 0,
          "global-coordinate frames read back");
  for (int y = 0; y < 2; ++y) {
    for (int x = 0; x < 2; ++x) {
      require(left.data()[y * 2 + x] == whole.data()[y * 4 + x] &&
                  right.data()[y * 2 + x] == whole.data()[y * 4 + x + 2],
              "preview and export tiles share global-coordinate sampling");
    }
  }

  auto tone_source = Buffer<float>::make_interleaved(8, 1, 4);
  for (int x = 0; x < 8; ++x) {
    const float value = static_cast<float>(x) / 7.0f;
    tone_source(x, 0, 0) = value;
    tone_source(x, 0, 1) = value;
    tone_source(x, 0, 2) = value;
    tone_source(x, 0, 3) = 1.0f;
  }
  auto tone_warp = Buffer<float>::make_interleaved(1, 1, 2);
  tone_warp.fill(0.0f);
  auto tone_masks = Buffer<float>::make_interleaved(8, 1, 2);
  for (int x = 0; x < 8; ++x) {
    tone_masks(x, 0, 0) = x < 4 ? 1.0f : 0.0f;
    tone_masks(x, 0, 1) = 1.0f - tone_masks(x, 0, 0);
  }
  Buffer<float> identity_curves(8);
  for (int sample = 0; sample < 2; ++sample) {
    for (int channel = 0; channel < 4; ++channel) {
      identity_curves(sample * 4 + channel) = static_cast<float>(sample);
    }
  }
  Buffer<float> no_editor(48);
  no_editor.fill(0.0f);
  Buffer<float> render_params(160);
  auto neutral_params = [&]() {
    render_params.fill(0.0f);
    render_params(10) = 1.0f;
    render_params(11) = 1.0f;
    render_params(13) = 1.0f;
    render_params(17) = 1.0f;
    render_params(28) = 220.0f;
    render_params(34) = 40.0f;
    render_params(37) = 50.0f;
    for (int channel = 0; channel < 3; ++channel) {
      const int base = 118 + channel * 5;
      render_params(base + 1) = 1.0f;
      render_params(base + 2) = 1.0f;
      render_params(base + 4) = 1.0f;
      render_params(133 + channel * 3 + channel) = 1.0f;
    }
    render_params.set_host_dirty();
  };
  Buffer<float> *active_curves = &identity_curves;
  int active_curve_samples = 2;
  Buffer<float> *active_editor = &no_editor;
  int active_editor_count = 0;
  auto run_tone = [&](Buffer<uint32_t> &output) {
    return pm_u5_render_preview(
        tone_source.raw_buffer(), tone_warp.raw_buffer(),
        tone_masks.raw_buffer(), active_curves->raw_buffer(),
        active_curve_samples, active_editor->raw_buffer(), active_editor_count,
        render_params.raw_buffer(), 8, 1, 8, 1, 0, 0, output.raw_buffer());
  };
  auto run_tone_export = [&](Buffer<uint32_t> &output) {
    return pm_u5_render_export(
        tone_source.raw_buffer(), tone_warp.raw_buffer(),
        tone_masks.raw_buffer(), active_curves->raw_buffer(),
        active_curve_samples, active_editor->raw_buffer(), active_editor_count,
        render_params.raw_buffer(), 8, 1, 8, 1, 0, 0, output.raw_buffer());
  };
  auto red = [](uint32_t pixel) { return static_cast<int>(pixel & 0xffu); };
  auto green = [](uint32_t pixel) {
    return static_cast<int>((pixel >> 8) & 0xffu);
  };
  auto blue = [](uint32_t pixel) {
    return static_cast<int>((pixel >> 16) & 0xffu);
  };
  auto alpha = [](uint32_t pixel) {
    return static_cast<int>((pixel >> 24) & 0xffu);
  };

  neutral_params();
  Buffer<uint32_t> neutral_tone(8, 1);
  require(run_tone(neutral_tone) == 0 && neutral_tone.copy_to_host() == 0,
          "neutral U5 tone/color render executes");
  for (int x = 0; x < 8; ++x) {
    require(red(neutral_tone(x, 0)) == green(neutral_tone(x, 0)) &&
                green(neutral_tone(x, 0)) == blue(neutral_tone(x, 0)) &&
                alpha(neutral_tone(x, 0)) == 255,
            "neutral U5 render preserves the neutral axis and alpha");
    if (x > 0) {
      require(red(neutral_tone(x, 0)) >= red(neutral_tone(x - 1, 0)),
              "neutral U5 ramp is monotone");
    }
  }

  Buffer<uint32_t> export_neutral_tone(8, 1);
  require(run_tone_export(export_neutral_tone) == 0 &&
              export_neutral_tone.copy_to_host() == 0,
          "export-scheduled U5 tone/color render executes");
  for (int x = 0; x < 8; ++x) {
    require(export_neutral_tone(x, 0) == neutral_tone(x, 0),
            "preview and export schedules realize the same U5 expression");
  }

  neutral_params();
  render_params(2) = -100.0f;
  render_params(3) = 100.0f;
  render_params(4) = -100.0f;
  render_params(5) = 100.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> extreme_zones(8, 1);
  require(run_tone(extreme_zones) == 0 && extreme_zones.copy_to_host() == 0,
          "extreme four-zone tone render executes");
  for (int x = 1; x < 8; ++x) {
    require(red(extreme_zones(x, 0)) >= red(extreme_zones(x - 1, 0)),
            "all extreme tone zones preserve ramp monotonicity");
  }

  constexpr float exposure_sweep[] = {0.0f, 0.25f, 0.5f, 1.0f, 2.0f};
  std::array<int, 8> previous_exposure{};
  int first_midtone = 0;
  int last_midtone = 0;
  for (int step = 0; step < 5; ++step) {
    neutral_params();
    render_params(0) = exposure_sweep[step];
    render_params.set_host_dirty();
    Buffer<uint32_t> exposure_frame(8, 1);
    require(run_tone(exposure_frame) == 0 && exposure_frame.copy_to_host() == 0,
            "global exposure sweep render executes");
    for (int x = 0; x < 8; ++x) {
      const int current = red(exposure_frame(x, 0));
      if (step > 0) {
        require(current >= previous_exposure[x],
                "global exposure is directionally monotone per pixel");
      }
      previous_exposure[x] = current;
    }
    if (step == 0) {
      first_midtone = red(exposure_frame(3, 0));
    }
    if (step == 4) {
      last_midtone = red(exposure_frame(3, 0));
    }
    if (step > 0) {
      require(red(exposure_frame(5, 0)) < red(exposure_frame(7, 0)),
              "exposure rolloff separates near-white from source white");
    }
  }
  require(last_midtone > first_midtone,
          "positive exposure increases midtone output");

  constexpr float local_source_values[8] = {0.55f, 0.75f, 0.90f, 1.0f,
                                            0.55f, 0.75f, 0.90f, 1.0f};
  for (int x = 0; x < 8; ++x) {
    for (int channel = 0; channel < 3; ++channel) {
      tone_source(x, 0, channel) = local_source_values[x];
    }
  }
  tone_source.set_host_dirty();
  std::array<int, 8> previous_local{};
  std::array<uint32_t, 8> local_baseline{};
  int first_local_highlight = 0;
  int last_local_highlight = 0;
  for (int step = 0; step < 5; ++step) {
    neutral_params();
    render_params(18) = 1.0f;
    render_params(19) = exposure_sweep[step];
    render_params.set_host_dirty();
    Buffer<uint32_t> local_frame(8, 1);
    require(run_tone(local_frame) == 0 && local_frame.copy_to_host() == 0,
            "local exposure sweep render executes");
    for (int x = 0; x < 8; ++x) {
      const int current = red(local_frame(x, 0));
      if (step == 0) {
        local_baseline[x] = local_frame(x, 0);
      } else if (x < 4) {
        require(current >= previous_local[x],
                "local exposure is directionally monotone per subject pixel");
      } else {
        require(local_frame(x, 0) == local_baseline[x],
                "local exposure leaves background pixels unchanged");
      }
      previous_local[x] = current;
    }
    if (step == 0) {
      first_local_highlight = red(local_frame(1, 0));
    }
    if (step == 4) {
      last_local_highlight = red(local_frame(1, 0));
    }
  }
  require(last_local_highlight > first_local_highlight,
          "positive local exposure increases selected highlight output");

  for (int x = 0; x < 8; ++x) {
    tone_source(x, 0, 0) = 0.75f;
    tone_source(x, 0, 1) = 0.25f;
    tone_source(x, 0, 2) = 0.10f;
  }
  tone_source.set_host_dirty();
  neutral_params();
  render_params(15) = -100.0f;
  render_params(16) = 100.0f;
  render_params(45) = 100.0f;
  render_params(30) = 100.0f;
  render_params(31) = 100.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> monochrome(8, 1);
  require(run_tone(monochrome) == 0 && monochrome.copy_to_host() == 0,
          "saturation minus one hundred render executes");
  require(red(monochrome(0, 0)) == green(monochrome(0, 0)) &&
              green(monochrome(0, 0)) == blue(monochrome(0, 0)),
          "saturation minus one hundred remains neutral under color controls");

  neutral_params();
  render_params(7) = 60.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> warmed(8, 1);
  require(run_tone(warmed) == 0 && warmed.copy_to_host() == 0,
          "directional white balance executes");
  require(red(warmed(0, 0)) > red(neutral_tone(7, 0)) ||
              blue(warmed(0, 0)) < blue(neutral_tone(7, 0)),
          "positive temperature moves red and blue in declared directions");

  neutral_params();
  Buffer<uint32_t> color_neutral(8, 1);
  require(run_tone(color_neutral) == 0 && color_neutral.copy_to_host() == 0,
          "colored neutral baseline executes");
  render_params(133) = 1.10f;
  render_params(134) = -0.05f;
  render_params(135) = -0.05f;
  render_params(142) = 1.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> calibrated_color(8, 1);
  require(run_tone(calibrated_color) == 0 &&
              calibrated_color.copy_to_host() == 0,
          "calibration render executes");
  require(red(calibrated_color(0, 0)) >= red(color_neutral(0, 0)),
          "positive red-primary saturation does not move red in the wrong "
          "direction");
  for (int x = 0; x < 8; ++x) {
    tone_source(x, 0, 0) = 0.5f;
    tone_source(x, 0, 1) = 0.5f;
    tone_source(x, 0, 2) = 0.5f;
  }
  tone_source.set_host_dirty();
  Buffer<uint32_t> calibrated_neutral_axis(8, 1);
  require(run_tone(calibrated_neutral_axis) == 0 &&
              calibrated_neutral_axis.copy_to_host() == 0,
          "calibration neutral-axis render executes");
  require(red(calibrated_neutral_axis(0, 0)) ==
                  green(calibrated_neutral_axis(0, 0)) &&
              green(calibrated_neutral_axis(0, 0)) ==
                  blue(calibrated_neutral_axis(0, 0)),
          "calibration matrix preserves the neutral axis");

  constexpr float hsl_sector_centers_degrees[8] = {
      0.0f, 30.0f, 60.0f, 120.0f, 180.0f, 240.0f, 275.0f, 320.0f};
  for (int x = 0; x < 8; ++x) {
    const auto color =
        linear_source_for_hsl_center(hsl_sector_centers_degrees[x]);
    tone_source(x, 0, 0) = color[0];
    tone_source(x, 0, 1) = color[1];
    tone_source(x, 0, 2) = color[2];
  }
  tone_source.set_host_dirty();
  neutral_params();
  Buffer<uint32_t> hsl_neutral(8, 1);
  require(run_tone(hsl_neutral) == 0 && hsl_neutral.copy_to_host() == 0,
          "HSL center baseline render executes");
  auto rgb_delta = [&](uint32_t lhs, uint32_t rhs) {
    return std::abs(red(lhs) - red(rhs)) + std::abs(green(lhs) - green(rhs)) +
           std::abs(blue(lhs) - blue(rhs));
  };
  for (int sector = 0; sector < 8; ++sector) {
    neutral_params();
    render_params(45 + sector * 3 + 1) = -100.0f;
    render_params.set_host_dirty();
    Buffer<uint32_t> hsl_adjusted(8, 1);
    require(run_tone(hsl_adjusted) == 0 && hsl_adjusted.copy_to_host() == 0,
            "declared HSL sector render executes");
    const int target_delta =
        rgb_delta(hsl_adjusted(sector, 0), hsl_neutral(sector, 0));
    require(target_delta > 0,
            "declared HSL sector changes its exact public center");
    for (int other = 0; other < 8; ++other) {
      if (other == sector) {
        continue;
      }
      require(target_delta >
                  rgb_delta(hsl_adjusted(other, 0), hsl_neutral(other, 0)),
              "declared HSL sector dominates every other public center");
    }
  }

  for (int x = 0; x < 8; ++x) {
    const bool selected = x < 4;
    tone_source(x, 0, 0) = selected ? 0.75f : 0.10f;
    tone_source(x, 0, 1) = 0.10f;
    tone_source(x, 0, 2) = selected ? 0.10f : 0.75f;
  }
  tone_source.set_host_dirty();
  neutral_params();
  render_params(69) = 1.0f;
  render_params(70) = 0.0f;
  render_params(71) = 65.0f;
  render_params(72) = 42.0f;
  render_params(73) = 45.0f;
  render_params(74) = 20.0f;
  render_params(75) = 35.0f;
  render_params(76) = 20.0f;
  render_params(117) = 1.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> selection_mask(8, 1);
  require(run_tone(selection_mask) == 0 && selection_mask.copy_to_host() == 0,
          "color-editor selection mask executes");
  require(red(selection_mask(0, 0)) > red(selection_mask(7, 0)) &&
              red(selection_mask(0, 0)) == green(selection_mask(0, 0)) &&
              green(selection_mask(0, 0)) == blue(selection_mask(0, 0)),
          "color-editor selection is bounded to the declared hue range");

  for (int x = 0; x < 8; ++x) {
    const float value = static_cast<float>(x) / 7.0f;
    tone_source(x, 0, 0) = value;
    tone_source(x, 0, 1) = value;
    tone_source(x, 0, 2) = value;
  }
  tone_source.set_host_dirty();
  Buffer<float> monotone_curves(16);
  const float curve_values[] = {0.0f, 0.10f, 0.80f, 1.0f};
  for (int sample = 0; sample < 4; ++sample) {
    for (int channel = 0; channel < 4; ++channel) {
      monotone_curves(sample * 4 + channel) = curve_values[sample];
    }
  }
  monotone_curves.set_host_dirty();
  active_curves = &monotone_curves;
  active_curve_samples = 4;
  neutral_params();
  Buffer<uint32_t> curved_ramp(8, 1);
  require(run_tone(curved_ramp) == 0 && curved_ramp.copy_to_host() == 0,
          "sampled monotone curve executes");
  for (int x = 1; x < 8; ++x) {
    require(red(curved_ramp(x, 0)) >= red(curved_ramp(x - 1, 0)),
            "sampled master and RGB curves preserve ramp monotonicity");
  }
  active_curves = &identity_curves;
  active_curve_samples = 2;

  neutral_params();
  Buffer<uint32_t> grading_neutral(8, 1);
  require(run_tone(grading_neutral) == 0 && grading_neutral.copy_to_host() == 0,
          "grading baseline executes");
  render_params(28) = 0.0f;
  render_params(29) = 100.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> grading_shadow(8, 1);
  require(run_tone(grading_shadow) == 0 && grading_shadow.copy_to_host() == 0,
          "shadow grading executes");
  const int low_delta =
      std::abs(red(grading_shadow(1, 0)) - red(grading_neutral(1, 0)));
  const int high_delta =
      std::abs(red(grading_shadow(7, 0)) - red(grading_neutral(7, 0)));
  require(low_delta >= high_delta,
          "shadow grading is confined more strongly to low lightness");

  neutral_params();
  render_params(28) = 0.0f;
  render_params(29) = 100.0f;
  render_params(31) = 120.0f;
  render_params(32) = 100.0f;
  render_params(34) = 240.0f;
  render_params(35) = 100.0f;
  render_params(37) = 0.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> grading_tight(8, 1);
  require(run_tone(grading_tight) == 0 && grading_tight.copy_to_host() == 0,
          "tight grading blend executes");
  render_params(37) = 100.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> grading_blended(8, 1);
  require(run_tone(grading_blended) == 0 && grading_blended.copy_to_host() == 0,
          "wide grading blend executes");
  bool grading_blend_changed = false;
  for (int x = 0; x < 8; ++x) {
    grading_blend_changed |= grading_tight(x, 0) != grading_blended(x, 0);
  }
  require(grading_blend_changed,
          "color-grading blend changes the declared wheel overlap");

  return 0;
}
