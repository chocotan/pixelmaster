#ifdef PM_HALIDE_SHARED_MEMORY_PROBE

#include "HalideBuffer.h"
#include "HalideRuntime.h"

#include <cstdint>
#include <cstdio>

using Halide::Runtime::Buffer;

namespace {

int32_t observed_shared_memory_bytes = -1;
int32_t observed_max_block_threads = 0;
int32_t observed_launch_count = 0;

} // namespace

extern "C" int32_t pm_probe_cuda_run(
    void *, void *, const char *, int32_t, int32_t, int32_t,
    int32_t threads_x, int32_t threads_y, int32_t threads_z,
    int32_t shared_memory_bytes, void *, void *, void *) {
  if (shared_memory_bytes > observed_shared_memory_bytes) {
    observed_shared_memory_bytes = shared_memory_bytes;
  }
  const int32_t threads = threads_x * threads_y * threads_z;
  if (threads > observed_max_block_threads) {
    observed_max_block_threads = threads;
  }
  ++observed_launch_count;
  return 0;
}

extern "C" int PM_SHARED_PROBE_FUNCTION(
    halide_buffer_t *, halide_buffer_t *, halide_buffer_t *, halide_buffer_t *,
    halide_buffer_t *, halide_buffer_t *, halide_buffer_t *, halide_buffer_t *,
    halide_buffer_t *, halide_buffer_t *, halide_buffer_t *, halide_buffer_t *,
    int32_t, halide_buffer_t *, int32_t, halide_buffer_t *, int32_t,
    halide_buffer_t *, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
#ifdef PM_SHARED_PROBE_PREPARED
    halide_buffer_t *,
#endif
    halide_buffer_t *);

int main() {
  constexpr int source_width = 68;
  constexpr int source_height = 68;
  auto source = Buffer<float>::make_interleaved(source_width, source_height, 4);
  auto detail_guide = Buffer<float>::make_interleaved(4, 4, 2);
  auto face_mask = Buffer<uint8_t>::make_interleaved(64, 64, 4);
  auto inpaint_atlas = Buffer<uint8_t>::make_interleaved(1, 1, 4);
  Buffer<uint8_t> inpaint_lookup(1, 1);
  Buffer<uint32_t> inpaint_metadata(8, 16);
  auto warp = Buffer<float>::make_interleaved(64, 64, 2);
  auto local_controls = Buffer<float>::make_interleaved(64, 64, 13);
  auto local_masks = Buffer<uint8_t>::make_interleaved(4, 4, 68);
  auto custom_masks = Buffer<uint8_t>::make_interleaved(4, 4, 8);
  Buffer<float> local_curve(110 * 256 * 4);
  Buffer<float> local_hsl(110 * 24);
  Buffer<float> curves(8);
  Buffer<float> color_editor(48);
  Buffer<float> params(1792);
  params.fill(0);
  params(154) = 100.0f;
  params(1742) = 80.0f;
#ifdef PM_SHARED_PROBE_PREPARE
  auto frame = Buffer<uint8_t>::make_interleaved(64, 64, 3);
#elif defined(PM_SHARED_PROBE_FLOAT)
  auto frame = Buffer<float>::make_interleaved(PM_SHARED_PROBE_TILE_WIDTH,
                                               PM_SHARED_PROBE_TILE_HEIGHT, 4);
#else
  Buffer<uint32_t> frame(PM_SHARED_PROBE_TILE_WIDTH, PM_SHARED_PROBE_TILE_HEIGHT);
#endif
#ifdef PM_SHARED_PROBE_PREPARED
  auto prepared = Buffer<uint8_t>::make_interleaved(64, 64, 3);
  prepared.fill(128);
#endif

  int result = PM_SHARED_PROBE_FUNCTION(
      source.raw_buffer(), detail_guide.raw_buffer(), face_mask.raw_buffer(),
      inpaint_atlas.raw_buffer(), inpaint_lookup.raw_buffer(),
      inpaint_metadata.raw_buffer(), warp.raw_buffer(),
      local_controls.raw_buffer(), local_masks.raw_buffer(),
      custom_masks.raw_buffer(), local_curve.raw_buffer(),
      local_hsl.raw_buffer(), 0, curves.raw_buffer(), 2,
      color_editor.raw_buffer(), 0, params.raw_buffer(), source_width,
      source_height, 64, 64, 0, 0,
#ifdef PM_SHARED_PROBE_PREPARED
      prepared.raw_buffer(),
#endif
      frame.raw_buffer());
  std::printf("shared_mem_bytes=%d\n", observed_shared_memory_bytes);
  std::printf("max_block_threads=%d\n", observed_max_block_threads);
  std::printf("launch_count=%d\n", observed_launch_count);
  return result == 0 && observed_launch_count > 0 &&
                 observed_shared_memory_bytes >= 0
             ? 0
             : 1;
}

#else

#include "HalideBuffer.h"
#include "pm_u3_ai_argmax.h"
#include "pm_u3_ai_prepare.h"
#include "pm_u3_ai_prepare_affine.h"
#include "pm_u3_lama_compose.h"
#include "pm_u3_lama_restore_compose.h"
#include "pm_remove_preview.h"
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
#include "pm_u5_render_hdr.h"
#include "pm_u5_render_preview.h"
#include "pm_u6_detail_guide.h"
#include "pm_u6_inpaint_lookup.h"
#include "pm_u8_source_rgb_statistics.h"
#include "pm_u8_tone_statistics.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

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

int quantize_srgb(float value) {
  return static_cast<int>(std::lround(value * 255.0f));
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
  require(prepared(0, 0, 1, 0) == 128.0f && prepared(0, 0, 0, 0) == 255.0f,
          "landmark graph normalizes internally and requires raw RGB input");
  Buffer<float> landmark_affine(6);
  landmark_affine.fill(0.0f);
  landmark_affine(0) = landmark_affine(4) = 1.0f;
  landmark_affine(2) = landmark_affine(5) = -0.5f;
  require(pm_u3_ai_prepare_affine(rgb.raw_buffer(), landmark_affine.raw_buffer(), 1,
                                  prepared.raw_buffer()) == 0,
          "landmark affine preparation executes");
  require(prepared(0, 0, 0, 0) == 255.0f && prepared(0, 0, 1, 0) == 128.0f &&
              prepared(1, 0, 0, 0) == 0.0f,
          "landmark affine retains raw RGB and uses black outside the source");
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
  lama_mask.fill(0);
  lama_mask(4,4)=255;
  lama_source(0,0)=41u | (77u<<8) | (99u<<16) | (255u<<24);
  lama_source(8,8)=57u;
  require(pm_u3_lama_restore_compose(lama_source.raw_buffer(),lama_prediction.raw_buffer(),
              lama_mask.raw_buffer(),restored.raw_buffer())==0,
          "LaMa cumulative coverage executes");
  require(restored(0,0,0)==41 && restored(0,0,1)==77 && restored(0,0,2)==99 && restored(0,0,3)==255,
          "LaMa retains accepted repair outside its new mask");
  require(restored(8,8,0)==57 && restored(8,8,3)==0,
          "LaMa does not cover untouched source pixels");
  require(restored(4,4,1)>0 && restored(4,4,1)<128 && restored(4,4,3)==255,
          "LaMa feather is encoded once with binary publication coverage");

  auto repair_source=Buffer<float>::make_interleaved(4,3,4); repair_source.fill(0.f);
  auto repair_atlas=Buffer<uint8_t>::make_interleaved(2,1,4);
  for(int x=0;x<2;++x) {
    repair_atlas(x,0,0)=20; repair_atlas(x,0,1)=80;
    repair_atlas(x,0,2)=150; repair_atlas(x,0,3)=255;
  }
  Buffer<uint32_t> repair_rects(8,16); repair_rects.fill(0);
  repair_rects(0,0)=1; repair_rects(1,0)=1; repair_rects(2,0)=2; repair_rects(3,0)=1;
  Buffer<uint8_t> repair_lookup(4,3); repair_lookup.fill(0);
  repair_lookup(1,1)=1; repair_lookup(2,1)=1;
  auto repair_preview=Buffer<uint8_t>::make_interleaved(2,2,4);
  require(pm_remove_preview(repair_source.raw_buffer(),repair_atlas.raw_buffer(),
              repair_rects.raw_buffer(),repair_lookup.raw_buffer(),1,1,repair_preview.raw_buffer())==0,
          "production repair ROI preview executes");
  require(repair_preview(0,0,0)==20 && repair_preview(0,0,1)==80 && repair_preview(0,0,2)==150
              && repair_preview(0,0,3)==255 && repair_preview(0,1,0)==0 && repair_preview(0,1,3)==0,
          "LaMa input reads prior repair RGB and coverage at the requested source origin");

  Buffer<float> anchors(4, 512);
  anchors.fill(0.0f);
  for (int index = 0; index < 3; ++index) {
    anchors(0, index) = (24.0f + index * 32.0f) / 128.0f;
    anchors(1, index) = (32.0f + index * 16.0f) / 128.0f;
    anchors(2, index) =
        anchors(0, index) + (index == 1 ? -10000.0f : 10000.0f) / 128.0f;
    anchors(3, index) =
        anchors(1, index) + (index == 1 ? 10000.0f : -10000.0f) / 128.0f;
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

  anchors.fill(0.0f);
  int local_count = 0;
  for (float xx : {0.35f, 0.45f}) {
    for (float yy : {0.4f, 0.45f, 0.5f}) {
      anchors(0, local_count) = xx;
      anchors(1, local_count) = yy;
      anchors(2, local_count) = xx + (xx < 0.4f ? -0.002f : 0.002f);
      anchors(3, local_count++) = yy;
    }
  }
  anchors.set_host_dirty();
  auto local_warp = Buffer<float>::make_interleaved(128, 128, 2);
  auto padded_warp = Buffer<float>::make_interleaved(128, 128, 2);
  require(pm_u4_warp_build(anchors.raw_buffer(), 64, 1024, 1024,
                           local_warp.raw_buffer()) == 0 && local_warp.copy_to_host() == 0,
          "small-face inverse field executes");
  require(local_warp(44, 56, 0) < -1.0f && local_warp(57, 56, 0) > 1.0f,
          "positive slim samples outward on each cheek rather than averaging both sides away");
  require(local_warp(95, 56, 0) == 0.0f && local_warp(0, 0, 0) == 0.0f,
          "small-face warp is exactly identity on distant background");
  require(pm_u4_warp_build(anchors.raw_buffer(), 512, 1024, 1024,
                           padded_warp.raw_buffer()) == 0 && padded_warp.copy_to_host() == 0,
          "unselected face slots execute");
  for (int yy = 0; yy < 128; ++yy) for (int xx = 0; xx < 128; ++xx)
    for (int cc = 0; cc < 2; ++cc)
      require(local_warp(xx, yy, cc) == padded_warp(xx, yy, cc),
              "empty or unselected face blocks do not change the chosen face");
  for (int index = 0; index < local_count; ++index)
    anchors(2, index) = 2.0f * anchors(0, index) - anchors(2, index);
  anchors.set_host_dirty();
  require(pm_u4_warp_build(anchors.raw_buffer(), 64, 1024, 1024,
                           padded_warp.raw_buffer()) == 0 && padded_warp.copy_to_host() == 0,
          "negative slim inverse field executes");
  require(padded_warp(44, 56, 0) > 1.0f && padded_warp(57, 56, 0) < -1.0f,
          "negative slim expands cheeks instead of reusing a stale positive field");

  anchors.fill(0.0f);
  int mls_pin_count = 0;
  for (float yy : {0.4f, 0.45f, 0.5f}) {
    // Move only the left cheek while pinning nose midline and right cheek.
    anchors(0, mls_pin_count) = 0.35f;
    anchors(1, mls_pin_count) = yy;
    anchors(2, mls_pin_count) = 0.348f;
    anchors(3, mls_pin_count++) = yy;
    for (float pin_x : {0.40f, 0.45f}) {
      anchors(0, mls_pin_count) = pin_x;
      anchors(1, mls_pin_count) = yy;
      anchors(2, mls_pin_count) = pin_x;
      anchors(3, mls_pin_count++) = yy;
    }
  }
  anchors.set_host_dirty();
  require(pm_u4_warp_build(anchors.raw_buffer(), mls_pin_count, 1024, 1024,
                           local_warp.raw_buffer()) == 0 &&
              local_warp.copy_to_host() == 0,
          "PixCake Rigid MLS asymmetric pinned field executes");
  require(local_warp(44, 56, 0) < -1.4f &&
              std::abs(local_warp(51, 56, 0)) < 0.25f &&
              std::abs(local_warp(57, 56, 0)) < 0.20f,
          "PixCake Rigid MLS moves active cheek while holding pinned nose and opposite cheek stationary");

  // Mode B (PixCake analytical EyeRefine + Local_Warp + protected organs).
  anchors.fill(0.0f);
  anchors(0, 0) = -10.0f;
  anchors(1, 0) = 2.0f;
  anchors(2, 0) = 1.0f;
  anchors(3, 0) = 0.0f;
  anchors(0, 1) = 0.35f;
  anchors(1, 1) = 0.50f;
  anchors(2, 1) = 0.08f;
  anchors(3, 1) = 0.07f;
  anchors(0, 3) = 0.50f;
  anchors(1, 3) = 0.65f;
  anchors(2, 3) = 0.08f;
  anchors(3, 3) = 0.05f;
  // Op 0: EyeRefine radial magnification at (0.35, 0.50).
  anchors(0, 4) = 1.0f;
  anchors(1, 4) = 0.35f;
  anchors(2, 4) = 0.50f;
  anchors(3, 4) = 0.0f;
  anchors(0, 5) = 0.06f;
  anchors(1, 5) = 0.06f;
  anchors(2, 5) = 0.16f;
  anchors(3, 5) = 0.0f;
  // Op 1: Cheek push at (0.28, 0.65) with eye + mouth protection.
  anchors(0, 6) = 2.0f;
  anchors(1, 6) = 0.28f;
  anchors(2, 6) = 0.65f;
  anchors(3, 6) = 5.0f;
  anchors(0, 7) = 0.26f;
  anchors(1, 7) = 0.20f;
  anchors(2, 7) = 0.02f;
  anchors(3, 7) = 0.0f;
  anchors.set_host_dirty();
  require(pm_u4_warp_build(anchors.raw_buffer(), 64, 1024, 1024,
                           local_warp.raw_buffer()) == 0 &&
              local_warp.copy_to_host() == 0,
          "Mode B PixCake analytical warp builds cleanly");
  require(local_warp(42, 64, 0) > 1.0f && local_warp(47, 64, 0) < -1.0f,
          "Mode B eye magnification pulls radially toward pupil center");
  require(local_warp(38, 83, 0) < -5.0f,
          "Mode B cheek push moves outer cheek contour");
  require(std::abs(local_warp(64, 83, 0)) < 1e-4f &&
              std::abs(local_warp(64, 83, 1)) < 1e-4f &&
              local_warp(0, 0, 0) == 0.0f && local_warp(127, 127, 1) == 0.0f,
          "Mode B keeps protected mouth and distant background strictly stationary");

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

  auto subject = Buffer<uint8_t>::make_interleaved(2, 1, 1);
  subject(0, 0) = 0;
  subject(1, 0) = 255;
  auto local_tone = Buffer<float>::make_interleaved(17, 1, 48);
  require(pm_u4_mask_cache(subject.raw_buffer(), local_tone.raw_buffer()) == 0,
          "local-tone mask cache executes");
  require(local_tone.copy_to_host() == 0, "local-tone cache readback executes");
  auto local_value = [&](int x, int c) {
    return local_tone.data()[x * 48 + c];
  };
  for (int x = 0; x < 17; ++x) {
    require(std::isfinite(local_value(x, 0)) &&
                std::abs(local_value(x, 0) - local_value(x, 2)) < 0.000001f &&
                local_value(x, 1) == 0.0f && local_value(x, 5) == 0.0f,
            "compatibility mask cache populates only slot-zero whole-person "
            "and all-skin");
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

  auto rgb_statistics_source = Buffer<float>::make_interleaved(4, 3, 4);
  rgb_statistics_source.fill(0.0f);
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 4; ++x) {
      rgb_statistics_source(x, y, 0) = 0.1f * static_cast<float>(x + 1);
      rgb_statistics_source(x, y, 1) = 0.1f * static_cast<float>(y + 1);
      rgb_statistics_source(x, y, 2) = 0.05f * static_cast<float>(x + y + 2);
      rgb_statistics_source(x, y, 3) = 1.0f;
    }
  }
  Buffer<float> rgb_statistics(4);
  require(pm_u8_source_rgb_statistics(rgb_statistics_source.raw_buffer(), 1, 0,
                                      2, 2, 0,
                                      rgb_statistics.raw_buffer()) == 0 &&
              rgb_statistics.copy_to_host() == 0,
          "source-linear RGB ROI statistics execute");
  require(std::abs(rgb_statistics(0) - 0.25f) < 0.00001f &&
              std::abs(rgb_statistics(1) - 0.15f) < 0.00001f &&
              std::abs(rgb_statistics(2) - 0.20f) < 0.00001f &&
              std::abs(rgb_statistics(3) - 4.0f) < 0.00001f,
          "source-linear RGB ROI statistics match the exact non-square mean");

  rgb_statistics_source(0, 0, 0) = 0.0f;
  rgb_statistics_source(0, 0, 1) = 0.0f;
  rgb_statistics_source(0, 0, 2) = 0.0f;
  rgb_statistics_source(3, 2, 0) = 2.0f;
  rgb_statistics_source(3, 2, 1) = 2.0f;
  rgb_statistics_source(3, 2, 2) = 2.0f;
  rgb_statistics_source.set_host_dirty();
  require(pm_u8_source_rgb_statistics(rgb_statistics_source.raw_buffer(), 0, 0,
                                      4, 3, 1,
                                      rgb_statistics.raw_buffer()) == 0 &&
              rgb_statistics.copy_to_host() == 0,
          "source-analysis RGB statistics execute with extremes excluded");
  require(std::abs(rgb_statistics(3) - 10.0f) < 0.00001f,
          "source-analysis RGB statistics exclude black and clipped samples");

  auto rgb_proxy = Buffer<float>::make_interleaved(2, 1, 3);
  rgb_proxy(0, 0, 0) = 0.1f;
  rgb_proxy(0, 0, 1) = 0.2f;
  rgb_proxy(0, 0, 2) = 0.3f;
  rgb_proxy(1, 0, 0) = 0.3f;
  rgb_proxy(1, 0, 1) = 0.4f;
  rgb_proxy(1, 0, 2) = 0.5f;
  rgb_proxy.set_host_dirty();
  require(pm_u8_source_rgb_statistics(rgb_proxy.raw_buffer(), 0, 0, 2, 1, 1,
                                      rgb_statistics.raw_buffer()) == 0 &&
              rgb_statistics.copy_to_host() == 0,
          "three-channel source-analysis proxy statistics execute");
  require(std::abs(rgb_statistics(0) - 0.2f) < 0.00001f &&
              std::abs(rgb_statistics(1) - 0.3f) < 0.00001f &&
              std::abs(rgb_statistics(2) - 0.4f) < 0.00001f &&
              std::abs(rgb_statistics(3) - 2.0f) < 0.00001f,
          "source-analysis proxy statistics accept RGB stride three");

  Buffer<float> tone_statistics_proxy =
      Buffer<float>::make_interleaved(100, 1, 3);
  for (int x = 0; x < 100; ++x) {
    const float value = x == 0   ? std::exp2(-16.0f)
                        : x < 50 ? std::exp2(-4.0f)
                        : x < 99 ? std::exp2(-1.0f)
                                 : std::exp2(4.0f);
    for (int channel = 0; channel < 3; ++channel)
      tone_statistics_proxy(x, 0, channel) = value;
  }
  tone_statistics_proxy.set_host_dirty();
  Buffer<float> tone_statistics(3);
  require(pm_u8_tone_statistics(tone_statistics_proxy.raw_buffer(),
                                tone_statistics.raw_buffer()) == 0 &&
              tone_statistics.copy_to_host() == 0,
          "tone percentile statistics execute");
  require(tone_statistics(0) >= -4.2f && tone_statistics(0) <= -3.8f &&
              tone_statistics(1) >= -4.2f && tone_statistics(1) <= -3.8f &&
              tone_statistics(2) >= -1.2f && tone_statistics(2) <= -0.8f,
          "tone percentiles reject isolated dark and bright outliers");
  require(tone_statistics(0) <= tone_statistics(1) &&
              tone_statistics(1) <= tone_statistics(2),
          "tone percentile anchors are ordered");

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
  auto tone_guide = Buffer<float>::make_interleaved(8, 1, 2);
  auto tone_face_mask = Buffer<uint8_t>::make_interleaved(8, 1, 4);
  tone_face_mask.fill(0);
  auto empty_inpaint_atlas = Buffer<uint8_t>::make_interleaved(1, 1, 4);
  empty_inpaint_atlas.fill(0);
  Buffer<uint8_t> empty_inpaint_lookup(1, 1);
  empty_inpaint_lookup.fill(0);
  Buffer<uint32_t> empty_inpaint_metadata(8, 16);
  empty_inpaint_metadata.fill(0);
  Buffer<uint8_t> *active_inpaint_atlas = &empty_inpaint_atlas;
  Buffer<uint8_t> *active_inpaint_lookup = &empty_inpaint_lookup;
  Buffer<uint32_t> *active_inpaint_metadata = &empty_inpaint_metadata;
  auto refresh_tone_guide = [&]() {
    tone_source.set_host_dirty();
    return pm_u6_detail_guide(tone_source.raw_buffer(),
                              tone_guide.raw_buffer());
  };
  require(refresh_tone_guide() == 0, "detail guide build executes");
  auto tone_masks = Buffer<float>::make_interleaved(8, 1, 68);
  tone_masks.fill(0.0f);
  auto tone_controls = Buffer<float>::make_interleaved(8, 1, 13);
  tone_controls.fill(0.0f);
  auto tone_local_masks = Buffer<uint8_t>::make_interleaved(8, 1, 68);
  tone_local_masks.fill(0);
  auto tone_custom_masks = Buffer<uint8_t>::make_interleaved(1, 1, 8);
  tone_custom_masks.fill(0);
  auto tone_local_curve = Buffer<float>(110 * 256 * 4);
  for (int record = 0; record < 110; ++record)
    for (int sample = 0; sample < 256; ++sample)
      for (int channel = 0; channel < 4; ++channel)
        tone_local_curve((record * 256 + sample) * 4 + channel) = sample / 255.0f;
  auto tone_local_hsl = Buffer<float>(110 * 24);
  tone_local_hsl.fill(0.0f);
  for (int x = 0; x < 8; ++x) {
    const float subject = x < 4 ? 1.0f : 0.0f;
    tone_masks(x, 0, 0) = subject;
    tone_masks(x, 0, 2) = subject;
  }
  tone_local_masks.set_host_dirty();
  tone_custom_masks.set_host_dirty();
  tone_local_curve.set_host_dirty();
  tone_local_hsl.set_host_dirty();
  Buffer<float> identity_curves(8);
  for (int sample = 0; sample < 2; ++sample) {
    for (int channel = 0; channel < 4; ++channel) {
      identity_curves(sample * 4 + channel) = static_cast<float>(sample);
    }
  }
  Buffer<float> no_editor(48);
  no_editor.fill(0.0f);
  Buffer<float> render_params(1792);
  auto neutral_params = [&]() {
    render_params.fill(0.0f);
    render_params(10) = 1.0f;
    render_params(11) = 1.0f;
    render_params(13) = 1.0f;
    render_params(17) = 1.0f;
    render_params(28) = 220.0f;
    render_params(34) = 40.0f;
    render_params(37) = 50.0f;
    render_params(148) = 1.0f;
    render_params(149) = 25.0f;
    render_params(156) = 50.0f;
    render_params(165) = 1.0f;
    render_params(167) = 50.0f;
    render_params(1719) = 0.5f;
    render_params(168) = -8.0f;
    render_params(169) = -2.5f;
    render_params(170) = 0.0f;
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
  auto prepare_local_records = [&]() {
    if (render_params(174) == 0.0f) {
      const float legacy[12] = {
          render_params(19), render_params(20), render_params(25),
          render_params(21), render_params(22), render_params(23),
          render_params(24), render_params(151), render_params(152),
          render_params(153), render_params(26), render_params(27)};
      bool active = false;
      for (float value : legacy)
        active = active || std::abs(value) > 0.000001f;
      const int mask = static_cast<int>(std::lround(render_params(18)));
      const int semantic = static_cast<int>(std::lround(render_params(171)));
      if (active && mask >= 1 && mask <= 6 && semantic >= 0 &&
          semantic < 17) {
        render_params(174) = 1.0f;
        render_params(175) = static_cast<float>(mask * 32 + semantic);
        for (int control = 0; control < 12; ++control)
          render_params(176 + control) = legacy[control];
      }
    }
    tone_controls.fill(0.0f);
    const int record_count = static_cast<int>(render_params(174));
    for (int x = 0; x < tone_controls.width(); ++x) {
      float values[12] = {};
      float weight = 0.0f;
      float whole_union = 0.0f;
      for (int person = 0; person < 4; ++person)
        whole_union = std::max(whole_union, tone_masks(x, 0, person * 17));
      for (int record = 0; record < record_count; ++record) {
        const int base = 175 + record * 13;
        const int packed = static_cast<int>(render_params(base));
        const int mask = packed / 32;
        const int semantic = packed % 32;
        float coverage = 0.0f;
        if (mask == 1) {
          for (int person = 0; person < 4; ++person)
            coverage = std::max(coverage,
                                tone_masks(x, 0, person * 17 + semantic));
        } else if (mask == 2 && semantic == 0) {
          coverage = 1.0f - whole_union;
        } else if (mask >= 3 && mask <= 6) {
          coverage = tone_masks(x, 0, (mask - 3) * 17 + semantic);
        }
        weight += coverage;
        for (int control = 0; control < 12; ++control)
          values[control] += render_params(base + 1 + control) * coverage;
      }
      const float denominator = std::max(weight, 1.0f);
      for (int control = 0; control < 12; ++control)
        tone_controls(x, 0, control) = values[control] / denominator;
      tone_controls(x, 0, 12) = std::min(weight, 1.0f);
    }
    tone_controls.set_host_dirty();
    render_params.set_host_dirty();
  };
  auto run_tone = [&](Buffer<uint32_t> &output) {
    prepare_local_records();
    return pm_u5_render_preview(
        tone_source.raw_buffer(), tone_guide.raw_buffer(),
        tone_face_mask.raw_buffer(), active_inpaint_atlas->raw_buffer(),
        active_inpaint_lookup->raw_buffer(),
        active_inpaint_metadata->raw_buffer(), tone_warp.raw_buffer(),
        tone_controls.raw_buffer(), tone_local_masks.raw_buffer(),
        tone_custom_masks.raw_buffer(), tone_local_curve.raw_buffer(),
        tone_local_hsl.raw_buffer(), static_cast<int32_t>(render_params(174)),
        active_curves->raw_buffer(),
        active_curve_samples, active_editor->raw_buffer(), active_editor_count,
        render_params.raw_buffer(), 8, 1, 8, 1, 0, 0, output.raw_buffer());
  };
  auto run_tone_export_region = [&](Buffer<uint32_t> &output,
                                    int32_t origin_x) {
    prepare_local_records();
    return pm_u5_render_export(
        tone_source.raw_buffer(), tone_guide.raw_buffer(),
        tone_face_mask.raw_buffer(), active_inpaint_atlas->raw_buffer(),
        active_inpaint_lookup->raw_buffer(),
        active_inpaint_metadata->raw_buffer(), tone_warp.raw_buffer(),
        tone_controls.raw_buffer(), tone_local_masks.raw_buffer(),
        tone_custom_masks.raw_buffer(), tone_local_curve.raw_buffer(),
        tone_local_hsl.raw_buffer(), static_cast<int32_t>(render_params(174)),
        active_curves->raw_buffer(),
        active_curve_samples, active_editor->raw_buffer(), active_editor_count,
        render_params.raw_buffer(), 8, 1, 8, 1, origin_x, 0, output.raw_buffer());
  };
  auto run_tone_export = [&](Buffer<uint32_t> &output) {
    return run_tone_export_region(output, 0);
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
  render_params(1733)=1.0f;render_params(1734)=3.0f;render_params(1741)=1.0f;
  prepare_local_records();
  auto hdr_output=Buffer<float>::make_interleaved(8,1,4);
  require(pm_u5_render_hdr(tone_source.raw_buffer(),tone_guide.raw_buffer(),tone_face_mask.raw_buffer(),
      active_inpaint_atlas->raw_buffer(),active_inpaint_lookup->raw_buffer(),active_inpaint_metadata->raw_buffer(),
      tone_warp.raw_buffer(),tone_controls.raw_buffer(),tone_local_masks.raw_buffer(),tone_custom_masks.raw_buffer(),
      tone_local_curve.raw_buffer(),tone_local_hsl.raw_buffer(),static_cast<int32_t>(render_params(174)),active_curves->raw_buffer(),
      active_curve_samples,active_editor->raw_buffer(),active_editor_count,render_params.raw_buffer(),8,1,8,1,0,0,hdr_output.raw_buffer())==0,
      "HDR AOT executes float output");
  require(hdr_output.copy_to_host()==0,"HDR float readback executes");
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

  auto set_local_record = [&](int record, int mask, int semantic, int control,
                              float value) {
    const int base = 175 + record * 13;
    render_params(base) = static_cast<float>(mask * 32 + semantic);
    render_params(base + 1 + control) = value;
  };

  // Crop transforms are output-pixel-center -> original-source coordinates.
  // Check actual preview/export pixels, including horizontal flip, with the
  // production generator rather than only metadata geometry.
  auto run_crop = [&](Buffer<uint32_t> &output, bool exporting) {
    prepare_local_records();
    auto renderer = exporting ? pm_u5_render_export : pm_u5_render_preview;
    return renderer(tone_source.raw_buffer(), tone_guide.raw_buffer(),
        tone_face_mask.raw_buffer(), active_inpaint_atlas->raw_buffer(),
        active_inpaint_lookup->raw_buffer(), active_inpaint_metadata->raw_buffer(),
        tone_warp.raw_buffer(), tone_controls.raw_buffer(), tone_local_masks.raw_buffer(),
        tone_custom_masks.raw_buffer(), tone_local_curve.raw_buffer(), tone_local_hsl.raw_buffer(),
        0, active_curves->raw_buffer(), active_curve_samples,
        active_editor->raw_buffer(), active_editor_count, render_params.raw_buffer(),
        8, 1, 4, 1, 0, 0, output.raw_buffer());
  };
  for (bool flipped : {false, true}) {
    neutral_params();
    render_params(1770) = 1.0f;
    render_params(1771) = flipped ? -4.0f : 4.0f;
    render_params(1773) = flipped ? 6.0f : 2.0f;
    render_params(1775) = 1.0f;
    render_params.set_host_dirty();
    Buffer<uint32_t> cropped_preview(4,1), cropped_export(4,1);
    require(run_crop(cropped_preview,false) == 0 && run_crop(cropped_export,true) == 0 &&
        cropped_preview.copy_to_host() == 0 && cropped_export.copy_to_host() == 0,
        "cropped preview and export execute");
    for (int x = 0; x < 4; ++x) {
      require(cropped_preview(x,0) == cropped_export(x,0), "crop preview/export pixels agree");
      require(cropped_preview(x,0) == neutral_tone(flipped ? 5-x : x+2,0),
          "crop and flip select the expected source pixels");
    }
  }

  neutral_params();
  render_params(174) = 1.0f;
  set_local_record(0, 1, 0, 4, 80.0f); // shadows
  render_params.set_host_dirty();
  Buffer<uint32_t> local_shadow(8, 1);
  require(run_tone(local_shadow) == 0 && local_shadow.copy_to_host() == 0,
          "banked local shadow render executes");
  int changed_subject_pixels = 0;
  for (int x = 0; x < 8; ++x) {
    if (x < 4) {
      changed_subject_pixels += local_shadow(x, 0) != neutral_tone(x, 0);
    } else {
      require(local_shadow(x, 0) == neutral_tone(x, 0),
              "local shadow leaves uncovered background byte-identical");
    }
  }
  require(changed_subject_pixels > 0,
          "local shadow changes covered subject pixels");

  for (int x = 0; x < 8; ++x)
    tone_masks(x, 0, 5) = x < 4 ? 1.0f : 0.0f;
  tone_masks.set_host_dirty();
  neutral_params();
  render_params(174) = 1.0f;
  set_local_record(0, 1, 0, 0, 1.0f);
  render_params.set_host_dirty();
  Buffer<uint32_t> one_exposure_mask(8, 1);
  require(run_tone(one_exposure_mask) == 0 &&
              one_exposure_mask.copy_to_host() == 0,
          "single exposure mask renders");
  neutral_params();
  render_params(174) = 2.0f;
  set_local_record(0, 1, 0, 0, 1.0f);
  set_local_record(1, 1, 5, 0, 1.0f);
  render_params.set_host_dirty();
  Buffer<uint32_t> overlapping_exposure_masks(8, 1);
  require(run_tone(overlapping_exposure_masks) == 0 &&
              overlapping_exposure_masks.copy_to_host() == 0,
          "overlapping exposure masks render");
  for (int x = 0; x < 8; ++x)
    require(overlapping_exposure_masks(x, 0) == one_exposure_mask(x, 0),
            "normalized overlap must not double an identical adjustment");

  neutral_params();
  auto inpaint_atlas = Buffer<uint8_t>::make_interleaved(8, 1, 4);
  inpaint_atlas.fill(0);
  auto set_patch_pixel = [&](int x, uint8_t red_value, uint8_t green_value,
                             uint8_t blue_value, uint8_t coverage) {
    inpaint_atlas(x, 0, 0) = red_value;
    inpaint_atlas(x, 0, 1) = green_value;
    inpaint_atlas(x, 0, 2) = blue_value;
    inpaint_atlas(x, 0, 3) = coverage;
  };
  set_patch_pixel(0, 255, 0, 0, 255);
  set_patch_pixel(1, 0, 255, 0, 0);
  set_patch_pixel(2, 0, 255, 0, 0);
  set_patch_pixel(3, 0, 0, 255, 255);
  Buffer<uint32_t> inpaint_metadata(8, 16);
  inpaint_metadata.fill(0);
  const std::array<uint32_t, 8> first_patch = {2, 0, 3, 1, 0, 0, 3, 1};
  const std::array<uint32_t, 8> later_patch = {3, 0, 1, 1, 3, 0, 1, 1};
  for (int word = 0; word < 8; ++word) {
    inpaint_metadata(word, 0) = first_patch[word];
    inpaint_metadata(word, 1) = later_patch[word];
  }
  inpaint_metadata(6, 0) = 0x4d414e55u;
  Buffer<uint8_t> inpaint_lookup(8, 1);
  require(pm_u6_inpaint_lookup(inpaint_metadata.raw_buffer(), 2,
                               inpaint_lookup.raw_buffer()) == 0,
          "inpaint source-relative lookup build executes");
  active_inpaint_atlas = &inpaint_atlas;
  active_inpaint_lookup = &inpaint_lookup;
  active_inpaint_metadata = &inpaint_metadata;
  Buffer<uint32_t> zero_strength_inpaint(8, 1);
  require(run_tone(zero_strength_inpaint) == 0 &&
              zero_strength_inpaint.copy_to_host() == 0,
          "zero retouch strength executes");
  for (int x = 0; x < 8; ++x) {
    if (x == 2) {
      require(zero_strength_inpaint(x, 0) != neutral_tone(x, 0),
              "manual inpaint bypasses automatic blemish strength");
    } else {
      require(zero_strength_inpaint(x, 0) == neutral_tone(x, 0),
              "automatic inpaint remains gated at zero blemish strength");
    }
  }
  render_params(155) = 100.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> inpainted_tone(8, 1);
  require(run_tone(inpainted_tone) == 0 && inpainted_tone.copy_to_host() == 0,
          "active inpaint composition executes");
  for (int x : {0, 1, 4, 5, 6, 7}) {
    require(inpainted_tone(x, 0) == neutral_tone(x, 0),
            "inpaint preserves ROI exterior and transparent pixels exactly");
  }
  require(inpainted_tone(2, 0) != neutral_tone(2, 0) &&
              red(inpainted_tone(2, 0)) > green(inpainted_tone(2, 0)),
          "opaque inpaint patch changes only its selected source pixel");
  require(blue(inpainted_tone(3, 0)) > red(inpainted_tone(3, 0)) &&
              blue(inpainted_tone(3, 0)) > green(inpainted_tone(3, 0)),
          "later overlapping inpaint patch wins deterministically");

  Buffer<uint32_t> inpaint_export_whole(8, 1), inpaint_export_left(4, 1),
      inpaint_export_right(4, 1);
  require(run_tone_export(inpaint_export_whole) == 0 &&
              run_tone_export_region(inpaint_export_left, 0) == 0 &&
              run_tone_export_region(inpaint_export_right, 4) == 0 &&
              inpaint_export_whole.copy_to_host() == 0 &&
              inpaint_export_left.copy_to_host() == 0 &&
              inpaint_export_right.copy_to_host() == 0,
          "whole and tiled inpaint exports execute");
  for (int x = 0; x < 4; ++x) {
    require(inpaint_export_left(x, 0) == inpaint_export_whole(x, 0) &&
                inpaint_export_right(x, 0) == inpaint_export_whole(x + 4, 0),
            "inpaint composition is byte-identical across export tiles");
  }

  tone_warp(0, 0, 0) = 1.0f;
  tone_warp.set_host_dirty();
  Buffer<uint32_t> warped_inpaint(8, 1);
  require(run_tone(warped_inpaint) == 0 && warped_inpaint.copy_to_host() == 0,
          "warped inpaint render executes");
  require(red(warped_inpaint(1, 0)) > green(warped_inpaint(1, 0)),
          "inpaint patch follows inverse-warp source coordinates");
  tone_warp(0, 0, 0) = 0.0f;
  tone_warp.set_host_dirty();
  active_inpaint_atlas = &empty_inpaint_atlas;
  active_inpaint_lookup = &empty_inpaint_lookup;
  active_inpaint_metadata = &empty_inpaint_metadata;

  Buffer<uint32_t> export_neutral_tone(8, 1);
  require(run_tone_export(export_neutral_tone) == 0 &&
              export_neutral_tone.copy_to_host() == 0,
          "export-scheduled U5 tone/color render executes");
  for (int x = 0; x < 8; ++x) {
    require(export_neutral_tone(x, 0) == neutral_tone(x, 0),
            "preview and export schedules realize the same U5 expression");
  }

  neutral_params();
  constexpr std::array<float, 8> zone_source_values = {
      0.004f, 0.015f, 0.033f, 0.080f, 0.177f, 0.379f, 0.800f, 1.000f};
  for (int x = 0; x < 8; ++x) {
    for (int channel = 0; channel < 3; ++channel)
      tone_source(x, 0, channel) = zone_source_values[x];
  }
  require(refresh_tone_guide() == 0, "tone-zone detail guide executes");
  Buffer<uint32_t> zone_neutral(8, 1);
  require(run_tone(zone_neutral) == 0 && zone_neutral.copy_to_host() == 0,
          "tone-zone neutral render executes");

  neutral_params();
  render_params(172) = 1.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> raw_default_tone(8, 1);
  require(run_tone(raw_default_tone) == 0 &&
              raw_default_tone.copy_to_host() == 0,
          "RAW default view transform executes");
  for (int x = 1; x < 8; ++x)
    require(red(raw_default_tone(x, 0)) >= red(raw_default_tone(x - 1, 0)),
            "RAW default view transform preserves ramp monotonicity");
  // darktable defaults for scene-referred RAW: exposure.c reload_defaults
  // applies +0.7 EV before sigmoid (middle grey lifts from 0.177 to ~0.305),
  // deep shadows keep a soft toe, and highlights roll off below display
  // white instead of clipping to it.
  require(std::abs(red(raw_default_tone(4, 0)) - 149) <= 3,
          "RAW default view transform lifts middle grey by +0.7 EV");
  require(red(raw_default_tone(0, 0)) <= red(zone_neutral(0, 0)),
          "RAW default view transform keeps deep shadows anchored");
  require(red(raw_default_tone(7, 0)) < red(zone_neutral(7, 0)),
          "RAW default view transform rolls off highlights below display white");
  neutral_params();
  render_params.set_host_dirty();

  // Tone-curve sidecar: a master LUT mapping input v to v/2 must darken the
  // ramp, and disabling apply_curve must bypass the LUT entirely.
  Buffer<float> half_master_curves(8);
  for (int sample = 0; sample < 2; ++sample) {
    half_master_curves(sample * 4 + 0) = sample * 0.5f; // master: out = in / 2
    for (int channel = 1; channel < 4; ++channel)
      half_master_curves(sample * 4 + channel) = static_cast<float>(sample);
  }
  half_master_curves.set_host_dirty();
  active_curves = &half_master_curves;
  Buffer<uint32_t> curved_tone(8, 1);
  require(run_tone(curved_tone) == 0 && curved_tone.copy_to_host() == 0,
          "tone-curve render executes");
  require(red(curved_tone(7, 0)) < red(zone_neutral(7, 0)) - 40 &&
              red(curved_tone(4, 0)) < red(zone_neutral(4, 0)) - 20,
          "master curve darkens midtones and white");
  neutral_params();
  render_params(17) = 0.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> bypassed_curve(8, 1);
  require(run_tone(bypassed_curve) == 0 && bypassed_curve.copy_to_host() == 0,
          "curve-bypass render executes");
  require(red(bypassed_curve(7, 0)) == red(zone_neutral(7, 0)) &&
              red(bypassed_curve(4, 0)) == red(zone_neutral(4, 0)),
          "apply_curve=0 bypasses the tone-curve LUT");
  active_curves = &identity_curves;
  neutral_params();
  render_params.set_host_dirty();

  struct ZoneControlCase {
    int parameter;
    int target;
    int adjacent;
    int distant;
    const char *message;
  };
  constexpr std::array<ZoneControlCase, 4> zone_controls = {{
      {5, 0, 2, 7, "blacks remain strongest in the deepest source zone"},
      {3, 2, 4, 7, "shadows remain strongest below the source median"},
      {2, 5, 4, 0, "highlights remain strongest above the source median"},
      {4, 6, 5, 0, "whites remain strongest in the brightest source zone"},
  }};
  for (const auto &control : zone_controls) {
    neutral_params();
    render_params(control.parameter) = 100.0f;
    render_params.set_host_dirty();
    Buffer<uint32_t> positive(8, 1);
    require(run_tone(positive) == 0 && positive.copy_to_host() == 0,
            "positive overlapping tone-zone render executes");
    const int target_gain =
        red(positive(control.target, 0)) - red(zone_neutral(control.target, 0));
    const int adjacent_gain = red(positive(control.adjacent, 0)) -
                              red(zone_neutral(control.adjacent, 0));
    const int distant_gain = std::abs(red(positive(control.distant, 0)) -
                                      red(zone_neutral(control.distant, 0)));
    require(target_gain > adjacent_gain && adjacent_gain > distant_gain &&
                adjacent_gain > 0,
            control.message);

    neutral_params();
    render_params(control.parameter) = -100.0f;
    render_params.set_host_dirty();
    Buffer<uint32_t> negative(8, 1);
    require(run_tone(negative) == 0 && negative.copy_to_host() == 0,
            "negative overlapping tone-zone render executes");
    require(red(negative(control.target, 0)) <
                    red(zone_neutral(control.target, 0)) &&
                red(negative(control.adjacent, 0)) <
                    red(zone_neutral(control.adjacent, 0)),
            "negative tone-zone controls darken target and adjacent regions");
  }

  // The normalized tone coordinate has different EV scales below and above
  // the scene median. A dense ramp must remain continuous when a control moves
  // its mapped position across that boundary.
  constexpr std::array<float, 8> median_offsets = {
      -0.080f, -0.040f, -0.010f, -0.001f, 0.001f, 0.010f, 0.040f, 0.080f};
  for (int x = 0; x < 8; ++x) {
    const float value = std::pow(2.0f, -2.5f + median_offsets[x]);
    for (int channel = 0; channel < 3; ++channel)
      tone_source(x, 0, channel) = value;
  }
  require(refresh_tone_guide() == 0,
          "median-straddling tone-zone detail guide executes");
  for (float adjustment : {-100.0f, 100.0f}) {
    neutral_params();
    render_params(3) = adjustment;
    render_params.set_host_dirty();
    Buffer<uint32_t> median_straddling(8, 1);
    require(run_tone(median_straddling) == 0 &&
                median_straddling.copy_to_host() == 0,
            "median-straddling tone-zone render executes");
    for (int x = 1; x < 8; ++x) {
      require(red(median_straddling(x, 0)) >= red(median_straddling(x - 1, 0)),
              "tone-zone EV correction is continuous across the scene median");
    }
  }

  for (float endpoint : {0.0f, 1.0f}) {
    for (int x = 0; x < 8; ++x) {
      for (int channel = 0; channel < 3; ++channel)
        tone_source(x, 0, channel) = endpoint;
    }
    require(refresh_tone_guide() == 0,
            "brightness endpoint detail guide executes");
    neutral_params();
    Buffer<uint32_t> endpoint_neutral(8, 1);
    require(run_tone(endpoint_neutral) == 0 &&
                endpoint_neutral.copy_to_host() == 0,
            "neutral brightness endpoint render executes");
    for (float adjustment : {-100.0f, 100.0f}) {
      neutral_params();
      render_params(14) = adjustment;
      render_params.set_host_dirty();
      Buffer<uint32_t> endpoint_adjusted(8, 1);
      require(run_tone(endpoint_adjusted) == 0 &&
                  endpoint_adjusted.copy_to_host() == 0,
              "adjusted brightness endpoint render executes");
      for (int x = 0; x < 8; ++x) {
        // darktable colorbalancergb global-luminance semantics: additive
        // offsets FADE the far endpoint instead of preserving it. Only the
        // clamped direction is invariant (black at -100, white at +100).
        const bool preserved = endpoint == 0.0f ? adjustment < 0.0f
                                                : adjustment > 0.0f;
        if (preserved) {
          require(endpoint_adjusted(x, 0) == endpoint_neutral(x, 0),
                  endpoint == 0.0f
                      ? "negative brightness clamps at source black"
                      : "positive brightness clamps at source white");
        } else if (endpoint == 0.0f) {
          require(red(endpoint_adjusted(x, 0)) > red(endpoint_neutral(x, 0)),
                  "positive brightness lifts source black (fade)");
        } else {
          require(red(endpoint_adjusted(x, 0)) < red(endpoint_neutral(x, 0)),
                  "negative brightness darkens source white");
        }
      }
    }
  }

  constexpr std::array<float, 8> brightness_source_values = {
      0.0f, 0.05f, 0.10f, 0.20f, 0.35f, 0.55f, 0.80f, 1.0f};
  for (int x = 0; x < 8; ++x) {
    for (int channel = 0; channel < 3; ++channel)
      tone_source(x, 0, channel) = brightness_source_values[x];
  }
  require(refresh_tone_guide() == 0, "brightness gamma detail guide executes");
  constexpr std::array<float, 7> brightness_steps = {
      -100.0f, -25.0f, -10.0f, 0.0f, 10.0f, 25.0f, 100.0f};
  std::array<std::array<int, 8>, brightness_steps.size()> brightness_outputs{};
  for (size_t step = 0; step < brightness_steps.size(); ++step) {
    neutral_params();
    render_params(14) = brightness_steps[step];
    render_params.set_host_dirty();
    Buffer<uint32_t> brightness_frame(8, 1);
    require(run_tone(brightness_frame) == 0 &&
                brightness_frame.copy_to_host() == 0,
            "brightness gamma sweep render executes");
    for (int x = 0; x < 8; ++x) {
      brightness_outputs[step][x] = red(brightness_frame(x, 0));
      if (x > 0) {
        require(brightness_outputs[step][x] >= brightness_outputs[step][x - 1],
                "brightness gamma preserves ramp monotonicity");
      }
      if (step > 0) {
        require(brightness_outputs[step][x] >= brightness_outputs[step - 1][x],
                "brightness slider is directionally monotone");
      }
    }
  }
  require(brightness_outputs[2][3] + 4 <= brightness_outputs[3][3] &&
              brightness_outputs[4][3] >= brightness_outputs[3][3] + 4,
          "tenth-scale brightness is visibly strong in midtones");
  require(brightness_outputs[1][3] + 10 <= brightness_outputs[3][3] &&
              brightness_outputs[5][3] >= brightness_outputs[3][3] + 10,
          "quarter-scale brightness changes are visibly strong in midtones");
  require(brightness_outputs[0][3] + 35 <= brightness_outputs[3][3] &&
              brightness_outputs[6][3] >= brightness_outputs[3][3] + 35,
          "full-scale brightness spans a useful additive range");

  for (int x = 0; x < 8; ++x) {
    for (int channel = 0; channel < 3; ++channel)
      tone_source(x, 0, channel) = zone_source_values[x];
  }
  require(refresh_tone_guide() == 0,
          "tone-zone guide restores after brightness sweep");

  for (int control : {2, 4}) {
    neutral_params();
    render_params(control) = 100.0f;
    render_params.set_host_dirty();
    Buffer<uint32_t> raised_highlight(8, 1);
    require(run_tone(raised_highlight) == 0 &&
                raised_highlight.copy_to_host() == 0,
            "positive highlight endpoint render executes");
    require(red(raised_highlight(7, 0)) >= red(zone_neutral(7, 0)),
            "positive highlights and whites never darken source white");
  }

  for (int x = 0; x < 8; ++x) {
    tone_source(x, 0, 0) = 0.36f;
    tone_source(x, 0, 1) = 0.18f;
    tone_source(x, 0, 2) = 0.09f;
  }
  require(refresh_tone_guide() == 0, "colored tone-ratio guide executes");
  neutral_params();
  Buffer<uint32_t> ratio_neutral(8, 1);
  require(run_tone(ratio_neutral) == 0 && ratio_neutral.copy_to_host() == 0,
          "colored tone-ratio baseline executes");
  render_params(14) = 70.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> ratio_adjusted(8, 1);
  require(run_tone(ratio_adjusted) == 0 && ratio_adjusted.copy_to_host() == 0,
          "colored tone-ratio adjustment executes");
  auto srgb8_to_linear = [](int value) {
    const float encoded = static_cast<float>(value) / 255.0f;
    return encoded <= 0.04045f ? encoded / 12.92f
                               : std::pow((encoded + 0.055f) / 1.055f, 2.4f);
  };
  const float neutral_rg = srgb8_to_linear(red(ratio_neutral(0, 0))) /
                           srgb8_to_linear(green(ratio_neutral(0, 0)));
  const float adjusted_rg = srgb8_to_linear(red(ratio_adjusted(0, 0))) /
                            srgb8_to_linear(green(ratio_adjusted(0, 0)));
  const float neutral_gb = srgb8_to_linear(green(ratio_neutral(0, 0))) /
                           srgb8_to_linear(blue(ratio_neutral(0, 0)));
  const float adjusted_gb = srgb8_to_linear(green(ratio_adjusted(0, 0))) /
                            srgb8_to_linear(blue(ratio_adjusted(0, 0)));
  require(std::abs(adjusted_rg - neutral_rg) < 0.08f &&
              std::abs(adjusted_gb - neutral_gb) < 0.08f,
          "tone adjustment preserves linear RGB channel ratios");

  for (int x = 0; x < 8; ++x) {
    const float value = static_cast<float>(x) / 7.0f;
    for (int channel = 0; channel < 3; ++channel)
      tone_source(x, 0, channel) = value;
  }
  require(refresh_tone_guide() == 0, "exposure ramp detail guide executes");

  constexpr std::array<float, 3> extreme_zone_steps = {-100.0f, 0.0f, 100.0f};
  for (float highlights : extreme_zone_steps) {
    for (float shadows : extreme_zone_steps) {
      for (float whites : extreme_zone_steps) {
        for (float blacks : extreme_zone_steps) {
          neutral_params();
          render_params(2) = highlights;
          render_params(3) = shadows;
          render_params(4) = whites;
          render_params(5) = blacks;
          render_params.set_host_dirty();
          Buffer<uint32_t> extreme_zones(8, 1);
          require(run_tone(extreme_zones) == 0 &&
                      extreme_zones.copy_to_host() == 0,
                  "extreme overlapping tone zones render");
          for (int x = 1; x < 8; ++x) {
            require(red(extreme_zones(x, 0)) >= red(extreme_zones(x - 1, 0)),
                    "all extreme tone-zone combinations preserve ramp "
                    "monotonicity");
          }
        }
      }
    }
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
    for (int channel = 0; channel < 3; ++channel)
      tone_source(x, 0, channel) = 0.20f;
  }
  require(refresh_tone_guide() == 0,
          "local brightness midtone detail guide executes");
  neutral_params();
  Buffer<uint32_t> local_brightness_baseline(8, 1);
  require(run_tone(local_brightness_baseline) == 0 &&
              local_brightness_baseline.copy_to_host() == 0,
          "local brightness baseline render executes");
  neutral_params();
  render_params(18) = 1.0f;
  render_params(25) = 10.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> local_brightness(8, 1);
  require(run_tone(local_brightness) == 0 &&
              local_brightness.copy_to_host() == 0,
          "local brightness gamma render executes");
  require(red(local_brightness(1, 0)) >=
              red(local_brightness_baseline(1, 0)) + 3,
          "tenth-scale local brightness visibly changes selected midtones");
  for (int x = 4; x < 8; ++x) {
    require(local_brightness(x, 0) == local_brightness_baseline(x, 0),
            "local brightness leaves background pixels unchanged");
  }

  for (int x = 0; x < 8; ++x) {
    for (int channel = 0; channel < 3; ++channel)
      tone_source(x, 0, channel) = zone_source_values[x];
  }
  require(refresh_tone_guide() == 0,
          "local tone-zone parity detail guide executes");
  tone_masks.fill(0.0f);
  for (int x = 0; x < 8; ++x) {
    tone_masks(x, 0, 0) = 1.0f;
    tone_masks(x, 0, 2) = 1.0f;
  }
  tone_masks.set_host_dirty();
  constexpr std::array<std::array<int, 2>, 6> local_tone_pairs = {{
      {1, 20},
      {2, 21},
      {3, 22},
      {4, 23},
      {5, 24},
      {14, 25},
  }};
  for (const auto &pair : local_tone_pairs) {
    for (float adjustment : {-100.0f, 100.0f}) {
      neutral_params();
      render_params(pair[0]) = adjustment;
      render_params.set_host_dirty();
      Buffer<uint32_t> global_zone(8, 1);
      require(run_tone(global_zone) == 0 && global_zone.copy_to_host() == 0,
              "global tone-zone parity render executes");

      neutral_params();
      render_params(18) = 1.0f;
      render_params(pair[1]) = adjustment;
      render_params.set_host_dirty();
      Buffer<uint32_t> local_zone(8, 1);
      require(run_tone(local_zone) == 0 && local_zone.copy_to_host() == 0,
              "local tone-zone parity render executes");
      for (int x = 0; x < 8; ++x) {
        require(
            local_zone(x, 0) == global_zone(x, 0),
            "full-coverage local tone controls share the global expression");
      }
    }
  }
  tone_masks.fill(0.0f);
  for (int x = 0; x < 4; ++x) {
    tone_masks(x, 0, 0) = 1.0f;
    tone_masks(x, 0, 2) = 1.0f;
  }
  tone_masks.set_host_dirty();

  for (int x = 0; x < 8; ++x) {
    for (int channel = 0; channel < 3; ++channel)
      tone_source(x, 0, channel) = 0.25f;
  }
  require(refresh_tone_guide() == 0, "local-mask warp detail guide executes");
  tone_warp(0, 0, 0) = 0.5f;
  tone_warp.set_host_dirty();
  neutral_params();
  Buffer<uint32_t> warped_mask_baseline(8, 1);
  require(run_tone(warped_mask_baseline) == 0 &&
              warped_mask_baseline.copy_to_host() == 0,
          "warped local-mask baseline executes");
  render_params(18) = 1.0f;
  render_params(19) = 1.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> warped_mask_adjusted(8, 1);
  require(run_tone(warped_mask_adjusted) == 0 &&
              warped_mask_adjusted.copy_to_host() == 0,
          "warped soft local-mask adjustment executes");
  require(
      red(warped_mask_adjusted(2, 0)) != red(warped_mask_adjusted(3, 0)) &&
          red(warped_mask_adjusted(3, 0)) == red(warped_mask_adjusted(4, 0)) &&
          red(warped_mask_adjusted(4, 0)) == red(warped_mask_baseline(4, 0)),
      "local mask follows inverse warp without bilinear edge feathering");
  tone_warp(0, 0, 0) = 0.0f;
  tone_warp.set_host_dirty();

  tone_masks.fill(0.0f);
  for (int x = 0; x < 3; ++x) {
    tone_masks(x, 0, 0) = 1.0f;
    tone_masks(x, 0, 2) = 1.0f;
  }
  for (int x = 3; x < 6; ++x) {
    tone_masks(x, 0, 17) = 1.0f;
    tone_masks(x, 0, 19) = 1.0f;
  }
  tone_masks(3, 0, 20) = 1.0f;
  tone_masks(1, 0, 5) = 1.0f;
  tone_masks(5, 0, 22) = 1.0f;
  tone_masks.set_host_dirty();
  neutral_params();
  Buffer<uint32_t> hierarchy_baseline(8, 1);
  require(run_tone(hierarchy_baseline) == 0 &&
              hierarchy_baseline.copy_to_host() == 0,
          "hierarchical local-mask baseline executes");

  render_params(18) = 4.0f;
  render_params(19) = 1.0f;
  render_params(171) = 3.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> person_two_clothes(8, 1);
  require(run_tone(person_two_clothes) == 0 &&
              person_two_clothes.copy_to_host() == 0,
          "person-two clothes selection executes");
  require(red(person_two_clothes(3, 0)) > red(hierarchy_baseline(3, 0)) &&
              person_two_clothes(2, 0) == hierarchy_baseline(2, 0) &&
              person_two_clothes(4, 0) == hierarchy_baseline(4, 0),
          "person and clothes selectors intersect one stable semantic slot");

  neutral_params();
  render_params(18) = 1.0f;
  render_params(19) = 1.0f;
  render_params(171) = 5.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> all_people_hair(8, 1);
  require(run_tone(all_people_hair) == 0 && all_people_hair.copy_to_host() == 0,
          "all-people hair selection executes");
  require(red(all_people_hair(1, 0)) > red(hierarchy_baseline(1, 0)) &&
              red(all_people_hair(5, 0)) > red(hierarchy_baseline(5, 0)) &&
              all_people_hair(0, 0) == hierarchy_baseline(0, 0),
          "all-people semantic selection unions matching instance channels");

  neutral_params();
  render_params(18) = 2.0f;
  render_params(19) = 1.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> hierarchy_background(8, 1);
  require(run_tone(hierarchy_background) == 0 &&
              hierarchy_background.copy_to_host() == 0,
          "hierarchical background selection executes");
  require(hierarchy_background(5, 0) == hierarchy_baseline(5, 0) &&
              red(hierarchy_background(6, 0)) > red(hierarchy_baseline(6, 0)),
          "background is the complement of the whole-person union");

  tone_masks.fill(0.0f);
  for (int x = 0; x < 8; ++x) {
    const float subject = x < 4 ? 1.0f : 0.0f;
    tone_masks(x, 0, 0) = subject;
    tone_masks(x, 0, 2) = subject;
  }
  tone_masks.set_host_dirty();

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

  struct WhiteBalanceGolden {
    float kelvin;
    float tint;
    std::array<int, 3> expected_srgb;
  };
  constexpr std::array<WhiteBalanceGolden, 7> white_balance_goldens = {{
      {2500.0f, 0.0f, {0, 117, 224}},
      {4000.0f, 0.0f, {93, 119, 157}},
      {6500.0f, 0.0f, {118, 118, 118}},
      {9000.0f, 0.0f, {125, 117, 103}},
      {12000.0f, 0.0f, {129, 116, 94}},
      {6500.0f, -100.0f, {75, 129, 102}},
      {6500.0f, 100.0f, {141, 108, 133}},
  }};
  for (int x = 0; x < 8; ++x) {
    for (int channel = 0; channel < 3; ++channel)
      tone_source(x, 0, channel) = 0.18f;
  }
  require(refresh_tone_guide() == 0,
          "white-balance golden detail guide executes");
  for (const auto &golden : white_balance_goldens) {
    neutral_params();
    render_params(6) = golden.kelvin;
    render_params(8) = golden.tint;
    render_params.set_host_dirty();
    Buffer<uint32_t> balanced(8, 1);
    require(run_tone(balanced) == 0 && balanced.copy_to_host() == 0,
            "CAT16 white-balance golden executes");
    const std::array<int, 3> actual = {
        red(balanced(0, 0)), green(balanced(0, 0)), blue(balanced(0, 0))};
    for (int channel = 0; channel < 3; ++channel)
      require(std::abs(actual[channel] - golden.expected_srgb[channel]) <= 2,
              "Kelvin/tint output matches the CAT16 sRGB golden");
  }

  neutral_params();
  render_params(7) = 60.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> warmed(8, 1);
  require(run_tone(warmed) == 0 && warmed.copy_to_host() == 0,
          "relative raster white balance executes");
  require(red(warmed(0, 0)) > green(warmed(0, 0)) &&
              blue(warmed(0, 0)) < green(warmed(0, 0)),
          "positive raster temperature follows the shared Bradford model");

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

  neutral_params();
  Buffer<uint32_t> hsl_gray_baseline(8, 1);
  require(run_tone(hsl_gray_baseline) == 0 &&
              hsl_gray_baseline.copy_to_host() == 0,
          "neutral-gray HSL baseline executes");
  neutral_params();
  render_params(47) = 100.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> hsl_gray_lightness(8, 1);
  require(run_tone(hsl_gray_lightness) == 0 &&
              hsl_gray_lightness.copy_to_host() == 0,
          "red HSL lightness on neutral gray executes");
  for (int x = 0; x < 8; ++x)
    require(hsl_gray_lightness(x, 0) == hsl_gray_baseline(x, 0),
            "HSL lightness ignores undefined hue on neutral gray");

  constexpr std::array<std::array<float, 3>, 8> hsl_roundtrip_colors = {{
      {0.82f, 0.41f, 0.19f}, {0.73f, 0.56f, 0.12f},
      {0.64f, 0.78f, 0.23f}, {0.16f, 0.71f, 0.43f},
      {0.11f, 0.62f, 0.79f}, {0.18f, 0.37f, 0.83f},
      {0.51f, 0.24f, 0.77f}, {0.78f, 0.19f, 0.52f},
  }};
  for (int x = 0; x < 8; ++x) {
    for (int channel = 0; channel < 3; ++channel)
      tone_source(x, 0, channel) =
          srgb_to_linear(hsl_roundtrip_colors[x][channel]);
  }
  tone_source.set_host_dirty();
  neutral_params();
  Buffer<uint32_t> hsl_roundtrip(8, 1);
  require(run_tone(hsl_roundtrip) == 0 && hsl_roundtrip.copy_to_host() == 0,
          "neutral HSL non-center roundtrip executes");
  for (int x = 0; x < 8; ++x) {
    const std::array<int, 3> actual = {
        red(hsl_roundtrip(x, 0)), green(hsl_roundtrip(x, 0)),
        blue(hsl_roundtrip(x, 0))};
    for (int channel = 0; channel < 3; ++channel)
      require(std::abs(actual[channel] -
                       quantize_srgb(hsl_roundtrip_colors[x][channel])) <= 1,
              "neutral HSL is identity for non-center colors");
  }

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

  auto channel_variance = [&](const Buffer<uint32_t> &frame,
                              auto channel_value) {
    double sum = 0.0;
    double square_sum = 0.0;
    for (int x = 0; x < 8; ++x) {
      const double value = channel_value(frame(x, 0));
      sum += value;
      square_sum += value * value;
    }
    const double mean = sum / 8.0;
    return square_sum / 8.0 - mean * mean;
  };

  for (int x = 0; x < 8; ++x) {
    const float value = x % 2 == 0 ? 0.45f : 0.55f;
    for (int channel = 0; channel < 3; ++channel)
      tone_source(x, 0, channel) = value;
  }
  require(refresh_tone_guide() == 0 && tone_guide.copy_to_host() == 0,
          "bounded parameter-independent detail guide executes");
  for (int x = 0; x < 8; ++x) {
    require(std::isfinite(tone_guide(x, 0, 0)) &&
                std::isfinite(tone_guide(x, 0, 1)) &&
                tone_guide(x, 0, 0) >= 0.0f && tone_guide(x, 0, 0) <= 1.0f &&
                tone_guide(x, 0, 1) >= 0.0f,
            "detail guide remains finite with a normalized dark channel");
  }
  neutral_params();
  Buffer<uint32_t> noisy_baseline(8, 1);
  require(run_tone(noisy_baseline) == 0 && noisy_baseline.copy_to_host() == 0,
          "detail-neutral noise baseline executes");

  neutral_params();
  render_params(143) = -100.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> texture_softened(8, 1);
  require(run_tone(texture_softened) == 0 &&
              texture_softened.copy_to_host() == 0,
          "negative global texture executes");
  neutral_params();
  render_params(143) = 100.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> texture_enhanced(8, 1);
  require(run_tone(texture_enhanced) == 0 &&
              texture_enhanced.copy_to_host() == 0,
          "positive global texture executes");
  const double neutral_texture_variance = channel_variance(noisy_baseline, red);
  require(channel_variance(texture_softened, red) <
                  neutral_texture_variance * 0.70 &&
              channel_variance(texture_enhanced, red) >
                  neutral_texture_variance * 1.35,
          "global texture has a visible bidirectional fine-detail response");

  neutral_params();
  render_params(18) = 1.0f;
  render_params(151) = 100.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> local_texture_only(8, 1);
  require(run_tone(local_texture_only) == 0 &&
              local_texture_only.copy_to_host() == 0,
          "local-only texture executes after global response calibration");
  bool selected_texture_changed = false;
  for (int x = 0; x < 8; ++x) {
    if (x < 4)
      selected_texture_changed |=
          local_texture_only(x, 0) != noisy_baseline(x, 0);
    else
      require(
          local_texture_only(x, 0) == noisy_baseline(x, 0),
          "global texture calibration leaves local-only background unchanged");
  }
  require(selected_texture_changed,
          "local-only texture still changes selected pixels");

  neutral_params();
  render_params(143) = 100.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> global_texture_only(8, 1);
  require(run_tone(global_texture_only) == 0 &&
              global_texture_only.copy_to_host() == 0,
          "global-only texture executes for composition contract");
  neutral_params();
  render_params(18) = 1.0f;
  render_params(143) = 100.0f;
  render_params(151) = -100.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> composed_texture(8, 1);
  require(run_tone(composed_texture) == 0 &&
              composed_texture.copy_to_host() == 0,
          "global and inverse local texture execute together");
  bool selected_texture_retains_global_boost = false;
  for (int x = 0; x < 8; ++x) {
    if (x < 4) {
      selected_texture_retains_global_boost |=
          composed_texture(x, 0) != global_texture_only(x, 0) &&
          composed_texture(x, 0) != noisy_baseline(x, 0);
    } else {
      require(composed_texture(x, 0) == global_texture_only(x, 0),
              "inverse local texture leaves the global background unchanged");
    }
  }
  require(selected_texture_retains_global_boost,
          "inverse local texture preserves the calibrated global layer");

  neutral_params();
  render_params(147) = 100.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> luminance_denoised(8, 1);
  require(run_tone(luminance_denoised) == 0 &&
              luminance_denoised.copy_to_host() == 0,
          "luminance denoise executes");
  require(channel_variance(luminance_denoised, red) <
              channel_variance(noisy_baseline, red),
          "luminance denoise reduces bounded neutral noise variance");

  for (int x = 0; x < 8; ++x) {
    const bool phase = x % 2 == 0;
    tone_source(x, 0, 0) = phase ? 0.62f : 0.38f;
    tone_source(x, 0, 1) = 0.50f;
    tone_source(x, 0, 2) = phase ? 0.38f : 0.62f;
  }
  require(refresh_tone_guide() == 0, "chroma-noise detail guide executes");
  neutral_params();
  Buffer<uint32_t> chroma_baseline(8, 1);
  require(run_tone(chroma_baseline) == 0 && chroma_baseline.copy_to_host() == 0,
          "chroma-noise baseline executes");
  render_params(150) = 100.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> chroma_denoised(8, 1);
  require(run_tone(chroma_denoised) == 0 && chroma_denoised.copy_to_host() == 0,
          "chroma denoise executes");
  auto red_minus_blue = [&](uint32_t pixel) {
    return red(pixel) - blue(pixel);
  };
  require(channel_variance(chroma_denoised, red_minus_blue) <
              channel_variance(chroma_baseline, red_minus_blue) * 0.35,
          "chroma denoise suppresses color variance");

  for (int x = 0; x < 8; ++x) {
    const float value = x < 4 ? 0.24f : 0.62f;
    for (int channel = 0; channel < 3; ++channel)
      tone_source(x, 0, channel) = value;
  }
  require(refresh_tone_guide() == 0, "edge detail guide executes");
  neutral_params();
  Buffer<uint32_t> edge_baseline(8, 1);
  require(run_tone(edge_baseline) == 0 && edge_baseline.copy_to_host() == 0,
          "edge baseline executes");

  neutral_params();
  render_params(144) = -100.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> clarity_softened(8, 1);
  require(run_tone(clarity_softened) == 0 &&
              clarity_softened.copy_to_host() == 0,
          "negative global clarity executes");
  neutral_params();
  render_params(144) = 100.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> clarity_enhanced(8, 1);
  require(run_tone(clarity_enhanced) == 0 &&
              clarity_enhanced.copy_to_host() == 0,
          "positive global clarity executes");
  const int neutral_edge_contrast =
      red(edge_baseline(4, 0)) - red(edge_baseline(3, 0));
  require(red(clarity_softened(4, 0)) - red(clarity_softened(3, 0)) <=
                  neutral_edge_contrast - 8 &&
              red(clarity_enhanced(4, 0)) - red(clarity_enhanced(3, 0)) >=
                  neutral_edge_contrast + 8,
          "global clarity has a visible bidirectional medium-detail response");

  neutral_params();
  render_params(18) = 1.0f;
  render_params(152) = 100.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> local_clarity_only(8, 1);
  require(run_tone(local_clarity_only) == 0 &&
              local_clarity_only.copy_to_host() == 0,
          "local-only clarity executes after global response calibration");
  bool selected_clarity_changed = false;
  for (int x = 0; x < 8; ++x) {
    if (x < 4)
      selected_clarity_changed |=
          local_clarity_only(x, 0) != edge_baseline(x, 0);
    else
      require(
          local_clarity_only(x, 0) == edge_baseline(x, 0),
          "global clarity calibration leaves local-only background unchanged");
  }
  require(selected_clarity_changed,
          "local-only clarity still changes selected pixels");

  neutral_params();
  render_params(144) = 100.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> global_clarity_only(8, 1);
  require(run_tone(global_clarity_only) == 0 &&
              global_clarity_only.copy_to_host() == 0,
          "global-only clarity executes for composition contract");
  neutral_params();
  render_params(18) = 1.0f;
  render_params(144) = 100.0f;
  render_params(152) = -100.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> composed_clarity(8, 1);
  require(run_tone(composed_clarity) == 0 &&
              composed_clarity.copy_to_host() == 0,
          "global and inverse local clarity execute together");
  bool selected_clarity_retains_global_boost = false;
  for (int x = 0; x < 8; ++x) {
    if (x < 4) {
      selected_clarity_retains_global_boost |=
          composed_clarity(x, 0) != global_clarity_only(x, 0) &&
          composed_clarity(x, 0) != edge_baseline(x, 0);
    } else {
      require(composed_clarity(x, 0) == global_clarity_only(x, 0),
              "inverse local clarity leaves the global background unchanged");
    }
  }
  require(selected_clarity_retains_global_boost,
          "inverse local clarity preserves the calibrated global layer");

  neutral_params();
  render_params(146) = 150.0f;
  render_params(148) = 1.0f;
  render_params(149) = 100.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> sharpened(8, 1);
  require(run_tone(sharpened) == 0 && sharpened.copy_to_host() == 0,
          "bounded luminance sharpen executes");
  require(red(sharpened(4, 0)) - red(sharpened(3, 0)) >
              red(edge_baseline(4, 0)) - red(edge_baseline(3, 0)),
          "sharpen increases edge contrast without channel splitting");
  for (int x = 0; x < 8; ++x)
    require(red(sharpened(x, 0)) == green(sharpened(x, 0)) &&
                green(sharpened(x, 0)) == blue(sharpened(x, 0)),
            "detail stages preserve the neutral axis");

  for (int x = 0; x < 8; ++x) {
    tone_source(x, 0, 0) = x < 4 ? 0.32f : 0.54f;
    tone_source(x, 0, 1) = x < 4 ? 0.38f : 0.60f;
    tone_source(x, 0, 2) = x < 4 ? 0.44f : 0.66f;
  }
  require(refresh_tone_guide() == 0, "dehaze detail guide executes");
  neutral_params();
  Buffer<uint32_t> haze_baseline(8, 1);
  require(run_tone(haze_baseline) == 0 && haze_baseline.copy_to_host() == 0,
          "haze baseline executes");
  render_params(145) = 60.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> dehazed_frame(8, 1), dehazed_export(8, 1);
  require(run_tone(dehazed_frame) == 0 && dehazed_frame.copy_to_host() == 0,
          "positive dehaze executes");
  require(run_tone_export(dehazed_export) == 0 &&
              dehazed_export.copy_to_host() == 0,
          "export detail/dehaze schedule executes");
  for (int x = 0; x < 8; ++x)
    require(dehazed_export(x, 0) == dehazed_frame(x, 0),
            "preview and export realize the same detail expression graph");
  require(red(dehazed_frame(7, 0)) - red(dehazed_frame(0, 0)) >
              red(haze_baseline(7, 0)) - red(haze_baseline(0, 0)),
          "positive dehaze increases low-contrast scene separation");
  for (int x = 0; x < 8; ++x) {
    const float baseline_r = srgb8_to_linear(red(haze_baseline(x, 0)));
    const float baseline_g = srgb8_to_linear(green(haze_baseline(x, 0)));
    const float baseline_b = srgb8_to_linear(blue(haze_baseline(x, 0)));
    const float adjusted_r = srgb8_to_linear(red(dehazed_frame(x, 0)));
    const float adjusted_g = srgb8_to_linear(green(dehazed_frame(x, 0)));
    const float adjusted_b = srgb8_to_linear(blue(dehazed_frame(x, 0)));
    const float baseline_sum = baseline_r + baseline_g + baseline_b;
    const float adjusted_sum = adjusted_r + adjusted_g + adjusted_b;
    require(
        baseline_sum > 0.0f && adjusted_sum > 0.0f &&
            std::abs(adjusted_r / adjusted_sum - baseline_r / baseline_sum) <
                0.012f &&
            std::abs(adjusted_g / adjusted_sum - baseline_g / baseline_sum) <
                0.012f &&
            std::abs(adjusted_b / adjusted_sum - baseline_b / baseline_sum) <
                0.012f,
        "dehaze preserves linear RGB chromaticity without saturation drift");
  }

  render_params(145) = -60.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> haze_added(8, 1);
  require(run_tone(haze_added) == 0 && haze_added.copy_to_host() == 0,
          "negative dehaze adds bounded haze");
  require(red(haze_added(7, 0)) - red(haze_added(0, 0)) <
              red(haze_baseline(7, 0)) - red(haze_baseline(0, 0)),
          "negative dehaze reduces low-contrast scene separation");
  for (int x = 0; x < 8; ++x) {
    const float baseline_r = srgb8_to_linear(red(haze_baseline(x, 0)));
    const float baseline_g = srgb8_to_linear(green(haze_baseline(x, 0)));
    const float baseline_b = srgb8_to_linear(blue(haze_baseline(x, 0)));
    const float adjusted_r = srgb8_to_linear(red(haze_added(x, 0)));
    const float adjusted_g = srgb8_to_linear(green(haze_added(x, 0)));
    const float adjusted_b = srgb8_to_linear(blue(haze_added(x, 0)));
    const float baseline_sum = baseline_r + baseline_g + baseline_b;
    const float adjusted_sum = adjusted_r + adjusted_g + adjusted_b;
    require(baseline_sum > 0.0f && adjusted_sum > 0.0f &&
                std::abs(adjusted_r / adjusted_sum -
                         baseline_r / baseline_sum) < 0.012f &&
                std::abs(adjusted_g / adjusted_sum -
                         baseline_g / baseline_sum) < 0.012f &&
                std::abs(adjusted_b / adjusted_sum -
                         baseline_b / baseline_sum) < 0.012f,
            "negative dehaze preserves linear RGB chromaticity");
  }

  render_params(145) = 0.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> haze_reset(8, 1);
  require(run_tone(haze_reset) == 0 && haze_reset.copy_to_host() == 0,
          "dehaze reset executes");
  for (int x = 0; x < 8; ++x)
    require(haze_reset(x, 0) == haze_baseline(x, 0),
            "zero dehaze remains byte-identical after signed adjustments");

  tone_masks.fill(0.0f);
  for (int x = 0; x < 8; ++x) {
    tone_masks(x, 0, 0) = 1.0f;
    tone_masks(x, 0, 2) = 1.0f;
  }
  tone_masks.set_host_dirty();
  neutral_params();
  render_params(18) = 1.0f;
  render_params(153) = 60.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> local_dehaze_parity(8, 1);
  require(run_tone(local_dehaze_parity) == 0 &&
              local_dehaze_parity.copy_to_host() == 0,
          "full-coverage local dehaze parity render executes");
  for (int x = 0; x < 8; ++x)
    require(local_dehaze_parity(x, 0) == dehazed_frame(x, 0),
            "full-coverage local dehaze shares the global expression");

  neutral_params();
  render_params(145) = 60.0f;
  render_params(18) = 1.0f;
  render_params(153) = -60.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> cancelled_dehaze(8, 1);
  require(run_tone(cancelled_dehaze) == 0 &&
              cancelled_dehaze.copy_to_host() == 0,
          "equal-and-opposite global/local dehaze executes");
  for (int x = 0; x < 8; ++x)
    require(cancelled_dehaze(x, 0) == haze_baseline(x, 0),
            "equal-and-opposite global/local dehaze is exact identity");
  tone_masks.fill(0.0f);
  for (int x = 0; x < 4; ++x) {
    tone_masks(x, 0, 0) = 1.0f;
    tone_masks(x, 0, 2) = 1.0f;
  }
  tone_masks.set_host_dirty();
  neutral_params();

  render_params(143) = 45.0f;
  render_params(144) = 35.0f;
  render_params(146) = 80.0f;
  render_params(147) = 30.0f;
  render_params(150) = 40.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> detail_whole(8, 1), detail_left(4, 1), detail_right(4, 1);
  require(run_tone_export(detail_whole) == 0 &&
              run_tone_export_region(detail_left, 0) == 0 &&
              run_tone_export_region(detail_right, 4) == 0 &&
              detail_whole.copy_to_host() == 0 &&
              detail_left.copy_to_host() == 0 &&
              detail_right.copy_to_host() == 0,
          "combined detail export tiles execute");
  for (int x = 0; x < 4; ++x) {
    require(detail_left(x, 0) == detail_whole(x, 0) &&
                detail_right(x, 0) == detail_whole(x + 4, 0),
            "combined detail graph is seamless across export tile origins");
  }

  neutral_params();
  Buffer<uint32_t> local_detail_baseline(8, 1);
  require(run_tone(local_detail_baseline) == 0 &&
              local_detail_baseline.copy_to_host() == 0,
          "local detail baseline executes");
  render_params(18) = 1.0f;
  render_params(153) = 55.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> local_dehazed(8, 1);
  require(run_tone(local_dehazed) == 0 && local_dehazed.copy_to_host() == 0,
          "local dehaze executes");
  bool selected_detail_changed = false;
  for (int x = 0; x < 8; ++x) {
    if (x < 4)
      selected_detail_changed |=
          local_dehazed(x, 0) != local_detail_baseline(x, 0);
    else
      require(local_dehazed(x, 0) == local_detail_baseline(x, 0),
              "local detail leaves unselected pixels unchanged");
  }
  require(selected_detail_changed,
          "local detail changes at least one selected pixel");

  for (int x = 0; x < 8; ++x) {
    const float texture = x % 2 == 0 ? -0.035f : 0.035f;
    tone_source(x, 0, 0) = 0.42f + texture;
    tone_source(x, 0, 1) = 0.30f + texture;
    tone_source(x, 0, 2) = 0.23f + texture;
    for (int channel = 0; channel < 4; ++channel)
      tone_face_mask(x, 0, channel) = 0;
    tone_face_mask(x, 0, 0) = 255;
  }
  tone_source.set_host_dirty();
  tone_face_mask.set_host_dirty();
  require(refresh_tone_guide() == 0, "portrait detail guide build executes");
  neutral_params();
  Buffer<uint32_t> portrait_baseline(8, 1);
  require(run_tone(portrait_baseline) == 0 &&
              portrait_baseline.copy_to_host() == 0,
          "neutral portrait baseline executes");
  tone_face_mask.fill(0);
  tone_face_mask.set_host_dirty();
  Buffer<uint32_t> portrait_neutral_without_mask(8, 1);
  require(run_tone(portrait_neutral_without_mask) == 0 &&
              portrait_neutral_without_mask.copy_to_host() == 0,
          "neutral portrait render without a mask executes");
  for (int x = 0; x < 8; ++x)
    require(portrait_neutral_without_mask(x, 0) == portrait_baseline(x, 0),
            "neutral portrait parameters are identity with a populated mask");
  for (int x = 0; x < 8; ++x)
    tone_face_mask(x, 0, 0) = 255;
  tone_face_mask.set_host_dirty();

  render_params(155) = 100.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> portrait_smoothed(8, 1);
  require(run_tone(portrait_smoothed) == 0 &&
              portrait_smoothed.copy_to_host() == 0,
          "mask-confined blemish correction executes");
  for (int x = 0; x < 8; ++x)
    require(portrait_smoothed(x, 0) == portrait_baseline(x, 0),
            "one-row texture is not misclassified as an isolated blemish");

  tone_face_mask.fill(0);
  tone_face_mask.set_host_dirty();
  Buffer<uint32_t> portrait_missing_mask(8, 1);
  require(run_tone(portrait_missing_mask) == 0 &&
              portrait_missing_mask.copy_to_host() == 0,
          "portrait controls with an empty mask execute");
  for (int x = 0; x < 8; ++x)
    require(portrait_missing_mask(x, 0) == portrait_baseline(x, 0),
            "missing portrait mask is a strict identity");

  for (int x = 0; x < 8; ++x)
    tone_face_mask(x, 0, 0) = 255;
  tone_face_mask.set_host_dirty();
  neutral_params();
  for (int slot = 154; slot <= 163; ++slot)
    render_params(slot) = 0.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> portrait_sanitized_zero_reference(8, 1);
  require(run_tone(portrait_sanitized_zero_reference) == 0 &&
              portrait_sanitized_zero_reference.copy_to_host() == 0,
          "sanitized-zero portrait reference executes");

  render_params(155) = std::numeric_limits<float>::infinity();
  render_params.set_host_dirty();
  Buffer<uint32_t> portrait_nonfinite(8, 1);
  require(run_tone(portrait_nonfinite) == 0 &&
              portrait_nonfinite.copy_to_host() == 0,
          "non-finite portrait controls execute");
  for (int x = 0; x < 8; ++x)
    require(portrait_nonfinite(x, 0) == portrait_sanitized_zero_reference(x, 0),
            "non-finite portrait controls equal their sanitized zero values");

  neutral_params();
  render_params(155) = 35.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> portrait_whole(8, 1);
  Buffer<uint32_t> portrait_left(4, 1);
  Buffer<uint32_t> portrait_right(4, 1);
  require(run_tone_export(portrait_whole) == 0 &&
              run_tone_export_region(portrait_left, 0) == 0 &&
              run_tone_export_region(portrait_right, 4) == 0 &&
              portrait_whole.copy_to_host() == 0 &&
              portrait_left.copy_to_host() == 0 &&
              portrait_right.copy_to_host() == 0,
          "combined portrait export tiles execute");
  for (int x = 0; x < 4; ++x) {
    require(portrait_left(x, 0) == portrait_whole(x, 0) &&
                portrait_right(x, 0) == portrait_whole(x + 4, 0),
            "blemish graph is seamless across export tile origins");
    require(portrait_whole(x, 0) == portrait_baseline(x, 0) &&
                portrait_whole(x + 4, 0) == portrait_baseline(x + 4, 0),
            "continuous one-row texture is preserved");
  }

  // Grain's 0.6 output-pixel floor makes tiny images size-invariant; use a
  // real enough extent to verify size/correlation as well as tile ownership.
  constexpr int finish_width = 512;
  constexpr int finish_height = 24;
  auto finish_source =
      Buffer<float>::make_interleaved(finish_width, finish_height, 4);
  for (int y = 0; y < finish_height; ++y) {
    for (int x = 0; x < finish_width; ++x) {
      for (int channel = 0; channel < 3; ++channel)
        finish_source(x, y, channel) = 0.18f;
      finish_source(x, y, 3) = 0.65f;
    }
  }
  auto finish_guide =
      Buffer<float>::make_interleaved(finish_width, finish_height, 2);
  require(pm_u6_detail_guide(finish_source.raw_buffer(),
                             finish_guide.raw_buffer()) == 0,
          "finish-stage detail guide executes");
  auto finish_face_mask = Buffer<uint8_t>::make_interleaved(1, 1, 4);
  finish_face_mask.fill(0);
  auto finish_warp = Buffer<float>::make_interleaved(1, 1, 2);
  finish_warp.fill(0.0f);
  auto finish_local_controls = Buffer<float>::make_interleaved(1, 1, 13);
  finish_local_controls.fill(0.0f);
  auto run_finish_export_region = [&](Buffer<uint32_t> &output,
                                      int32_t origin_x, int32_t origin_y) {
    return pm_u5_render_export(
        finish_source.raw_buffer(), finish_guide.raw_buffer(),
        finish_face_mask.raw_buffer(), empty_inpaint_atlas.raw_buffer(),
        empty_inpaint_lookup.raw_buffer(), empty_inpaint_metadata.raw_buffer(),
        finish_warp.raw_buffer(), finish_local_controls.raw_buffer(),
        tone_local_masks.raw_buffer(), tone_custom_masks.raw_buffer(),
        tone_local_curve.raw_buffer(), tone_local_hsl.raw_buffer(), 0,
        identity_curves.raw_buffer(), 2, no_editor.raw_buffer(), 0,
        render_params.raw_buffer(), finish_width, finish_height,
        finish_width, finish_height, origin_x, origin_y, output.raw_buffer());
  };
  auto run_finish_export = [&](Buffer<uint32_t> &output) {
    return run_finish_export_region(output, 0, 0);
  };
  auto red_mean = [&](const Buffer<uint32_t> &image) {
    double sum = 0.0;
    for (int y = 0; y < image.height(); ++y)
      for (int x = 0; x < image.width(); ++x)
        sum += red(image(x, y));
    return sum / static_cast<double>(image.width() * image.height());
  };
  auto neighbor_mad = [&](const Buffer<uint32_t> &image) {
    double sum = 0.0;
    int samples = 0;
    for (int y = 0; y < image.height(); ++y) {
      for (int x = 0; x < image.width(); ++x) {
        if (x > 0) {
          sum += std::abs(red(image(x, y)) - red(image(x - 1, y)));
          ++samples;
        }
        if (y > 0) {
          sum += std::abs(red(image(x, y)) - red(image(x, y - 1)));
          ++samples;
        }
      }
    }
    return sum / static_cast<double>(samples);
  };

  neutral_params();
  Buffer<uint32_t> finish_neutral(finish_width, finish_height);
  require(run_finish_export(finish_neutral) == 0 &&
              finish_neutral.copy_to_host() == 0,
          "neutral final composition executes");

  render_params(164) = 70.0f;
  render_params(165) = 1.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> fine_grain(finish_width, finish_height);
  Buffer<uint32_t> fine_grain_repeat(finish_width, finish_height);
  require(run_finish_export(fine_grain) == 0 &&
              run_finish_export(fine_grain_repeat) == 0 &&
              fine_grain.copy_to_host() == 0 &&
              fine_grain_repeat.copy_to_host() == 0,
          "fixed-seed fine grain executes twice");
  bool grain_changed = false;
  for (int y = 0; y < finish_height; ++y) {
    for (int x = 0; x < finish_width; ++x) {
      require(fine_grain(x, y) == fine_grain_repeat(x, y),
              "grain is deterministic for an exact global coordinate");
      require(red(fine_grain(x, y)) == green(fine_grain(x, y)) &&
                  green(fine_grain(x, y)) == blue(fine_grain(x, y)),
              "grain is achromatic");
      require(alpha(fine_grain(x, y)) == alpha(finish_neutral(x, y)),
              "grain preserves source alpha");
      grain_changed |= fine_grain(x, y) != finish_neutral(x, y);
    }
  }
  require(grain_changed, "active grain changes the neutral image");
  require(std::abs(red_mean(fine_grain) - red_mean(finish_neutral)) < 8.0,
          "fixed-seed grain remains approximately mean preserving");

  render_params(165) = 4.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> coarse_grain(finish_width, finish_height);
  require(run_finish_export(coarse_grain) == 0 &&
              coarse_grain.copy_to_host() == 0,
          "coarse correlated grain executes");
  require(neighbor_mad(coarse_grain) < neighbor_mad(fine_grain) * 0.72,
          "larger grain size increases spatial correlation");

  neutral_params();
  render_params(166) = -100.0f;
  render_params(167) = 50.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> dark_vignette(finish_width, finish_height);
  require(run_finish_export(dark_vignette) == 0 &&
              dark_vignette.copy_to_host() == 0,
          "negative vignette executes");
  require(red(dark_vignette(0, 0)) < red(finish_neutral(0, 0)),
          "negative vignette darkens corners");
  require(dark_vignette(finish_width / 2, finish_height / 2) ==
              finish_neutral(finish_width / 2, finish_height / 2),
          "vignette preserves the image center");

  render_params(166) = 100.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> light_vignette(finish_width, finish_height);
  require(run_finish_export(light_vignette) == 0 &&
              light_vignette.copy_to_host() == 0,
          "positive vignette executes");
  require(red(light_vignette(0, 0)) > red(finish_neutral(0, 0)),
          "positive vignette lightens corners");

  render_params(166) = -70.0f;
  render_params(167) = 0.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> low_midpoint(finish_width, finish_height);
  require(run_finish_export(low_midpoint) == 0 &&
              low_midpoint.copy_to_host() == 0,
          "low-midpoint vignette executes");
  render_params(167) = 100.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> high_midpoint(finish_width, finish_height);
  require(run_finish_export(high_midpoint) == 0 &&
              high_midpoint.copy_to_host() == 0,
          "high-midpoint vignette executes");
  require(red(low_midpoint(4, finish_height / 2)) <
              red(high_midpoint(4, finish_height / 2)),
          "vignette midpoint controls the protected center extent");

  render_params(164) = std::numeric_limits<float>::quiet_NaN();
  render_params(165) = std::numeric_limits<float>::infinity();
  render_params(166) = -std::numeric_limits<float>::infinity();
  render_params(167) = 1.0e20f;
  render_params.set_host_dirty();
  Buffer<uint32_t> nonfinite_finish(finish_width, finish_height);
  require(run_finish_export(nonfinite_finish) == 0 &&
              nonfinite_finish.copy_to_host() == 0,
          "non-finite final controls execute");
  for (int y = 0; y < finish_height; ++y)
    for (int x = 0; x < finish_width; ++x)
      require(nonfinite_finish(x, y) == finish_neutral(x, y),
              "non-finite final controls equal sanitized neutral values");

  neutral_params();
  render_params(164) = 60.0f;
  render_params(165) = 2.5f;
  render_params(166) = -40.0f;
  render_params(167) = 40.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> finish_whole(finish_width, finish_height);
  Buffer<uint32_t> finish_repeat(finish_width, finish_height);
  Buffer<uint32_t> finish_left(finish_width / 2, finish_height);
  Buffer<uint32_t> finish_right(finish_width / 2, finish_height);
  require(
      run_finish_export(finish_whole) == 0 &&
          run_finish_export(finish_repeat) == 0 &&
          run_finish_export_region(finish_left, 0, 0) == 0 &&
          run_finish_export_region(finish_right, finish_width / 2, 0) == 0 &&
          finish_whole.copy_to_host() == 0 &&
          finish_repeat.copy_to_host() == 0 &&
          finish_left.copy_to_host() == 0 && finish_right.copy_to_host() == 0,
      "combined grain and vignette whole/tiled exports execute");
  for (int y = 0; y < finish_height; ++y) {
    for (int x = 0; x < finish_width / 2; ++x) {
      require(finish_repeat(x, y) == finish_whole(x, y) &&
                  finish_repeat(x + finish_width / 2, y) ==
                      finish_whole(x + finish_width / 2, y),
              "combined final composition repeats exactly");
      require(finish_left(x, y) == finish_whole(x, y) &&
                  finish_right(x, y) == finish_whole(x + finish_width / 2, y),
              "grain and vignette are seamless across export tile origins");
    }
  }

  // Nonzero origin_y / quadrant ownership for global finish coordinates.
  Buffer<uint32_t> finish_top(finish_width, finish_height / 2);
  Buffer<uint32_t> finish_bottom(finish_width, finish_height / 2);
  Buffer<uint32_t> finish_q00(finish_width / 2, finish_height / 2);
  Buffer<uint32_t> finish_q10(finish_width / 2, finish_height / 2);
  Buffer<uint32_t> finish_q01(finish_width / 2, finish_height / 2);
  Buffer<uint32_t> finish_q11(finish_width / 2, finish_height / 2);
  require(
      run_finish_export_region(finish_top, 0, 0) == 0 &&
          run_finish_export_region(finish_bottom, 0, finish_height / 2) == 0 &&
          run_finish_export_region(finish_q00, 0, 0) == 0 &&
          run_finish_export_region(finish_q10, finish_width / 2, 0) == 0 &&
          run_finish_export_region(finish_q01, 0, finish_height / 2) == 0 &&
          run_finish_export_region(finish_q11, finish_width / 2,
                                   finish_height / 2) == 0 &&
          finish_top.copy_to_host() == 0 && finish_bottom.copy_to_host() == 0 &&
          finish_q00.copy_to_host() == 0 && finish_q10.copy_to_host() == 0 &&
          finish_q01.copy_to_host() == 0 && finish_q11.copy_to_host() == 0,
      "combined final composition vertical and quadrant tiles execute");
  for (int y = 0; y < finish_height / 2; ++y) {
    for (int x = 0; x < finish_width; ++x) {
      require(finish_top(x, y) == finish_whole(x, y) &&
                  finish_bottom(x, y) == finish_whole(x, y + finish_height / 2),
              "grain and vignette are seamless across nonzero origin_y tiles");
    }
    for (int x = 0; x < finish_width / 2; ++x) {
      require(
          finish_q00(x, y) == finish_whole(x, y) &&
              finish_q10(x, y) == finish_whole(x + finish_width / 2, y) &&
              finish_q01(x, y) == finish_whole(x, y + finish_height / 2) &&
              finish_q11(x, y) ==
                  finish_whole(x + finish_width / 2, y + finish_height / 2),
          "grain and vignette are seamless across four-quadrant export tiles");
    }
  }

  // Exact source-alpha byte ownership for grain and vignette.
  for (int y = 0; y < finish_height; ++y)
    for (int x = 0; x < finish_width; ++x)
      require(
          alpha(finish_whole(x, y)) == 166 && alpha(fine_grain(x, y)) == 166 &&
              alpha(dark_vignette(x, y)) == 166,
          "finish composition preserves the exact packed source alpha byte");

  // Elliptical vignette aspect: equal normalized radii respond consistently.
  const int center_x = finish_width / 2;
  const int center_y = finish_height / 2;
  require(red(dark_vignette(0, center_y)) <= red(dark_vignette(center_x, 0)) &&
              red(light_vignette(0, center_y)) >=
                  red(light_vignette(center_x, 0)),
          "horizontal elliptical vignette radius is stronger than vertical");

  // Asymmetric-color Rec.709 grain attenuation: green-dominant fields get less
  // grain.
  auto color_source =
      Buffer<float>::make_interleaved(finish_width, finish_height, 4);
  for (int y = 0; y < finish_height; ++y) {
    for (int x = 0; x < finish_width; ++x) {
      color_source(x, y, 0) = 0.05f;
      color_source(x, y, 1) = 0.45f;
      color_source(x, y, 2) = 0.05f;
      color_source(x, y, 3) = 0.65f;
    }
  }
  auto color_guide =
      Buffer<float>::make_interleaved(finish_width, finish_height, 2);
  require(pm_u6_detail_guide(color_source.raw_buffer(),
                             color_guide.raw_buffer()) == 0,
          "asymmetric-color detail guide executes");
  auto run_color_finish = [&](Buffer<uint32_t> &output) {
    return pm_u5_render_export(
        color_source.raw_buffer(), color_guide.raw_buffer(),
        finish_face_mask.raw_buffer(), empty_inpaint_atlas.raw_buffer(),
        empty_inpaint_lookup.raw_buffer(), empty_inpaint_metadata.raw_buffer(),
        finish_warp.raw_buffer(), finish_local_controls.raw_buffer(),
        tone_local_masks.raw_buffer(), tone_custom_masks.raw_buffer(),
        tone_local_curve.raw_buffer(), tone_local_hsl.raw_buffer(), 0,
        identity_curves.raw_buffer(), 2, no_editor.raw_buffer(), 0,
        render_params.raw_buffer(), finish_width, finish_height,
        finish_width, finish_height, 0, 0, output.raw_buffer());
  };
  neutral_params();
  Buffer<uint32_t> finish_color_neutral(finish_width, finish_height);
  require(run_color_finish(finish_color_neutral) == 0 &&
              finish_color_neutral.copy_to_host() == 0,
          "asymmetric-color neutral finish executes");
  // Match the gray fine-grain amount so only Rec.709 luma attenuation differs.
  render_params(164) = 70.0f;
  render_params(165) = 1.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> finish_color_grain(finish_width, finish_height);
  require(run_color_finish(finish_color_grain) == 0 &&
              finish_color_grain.copy_to_host() == 0,
          "asymmetric-color grain finish executes");
  double gray_delta = 0.0;
  double green_delta = 0.0;
  for (int y = 0; y < finish_height; ++y) {
    for (int x = 0; x < finish_width; ++x) {
      gray_delta += std::abs(red(fine_grain(x, y)) - red(finish_neutral(x, y)));
      green_delta += std::abs(green(finish_color_grain(x, y)) -
                              green(finish_color_neutral(x, y)));
    }
  }
  require(
      green_delta < gray_delta * 0.95,
      "Rec.709 grain attenuation reduces grain on higher-luma green fields");

  // Fixed-seed grain golden vectors at selected global coordinates.
  auto expected_noise = [](int global_x, int global_y) {
    uint32_t hash = static_cast<uint32_t>(global_x) * 0x9e3779b1u ^
                    static_cast<uint32_t>(global_y) * 0x85ebca77u ^ 0x68bc21ebu;
    hash = (hash ^ (hash >> 16)) * 0x7feb352du;
    hash = (hash ^ (hash >> 15)) * 0x846ca68bu;
    hash = hash ^ (hash >> 16);
    return static_cast<float>(hash & 0x00ffffffu) / 16777215.0f;
  };
  auto expected_grain_byte = [&](int global_x, int global_y, float base) {
    const float amount = 0.70f;
    const float noise = expected_noise(global_x, global_y) - 0.5f;
    const float offset = noise * amount * 0.35f *
                         (1.0f - std::min(std::max(base, 0.0f), 1.0f) * 0.60f);
    const float value = std::min(std::max(base + offset, 0.0f), 1.0f);
    return static_cast<int>(value * 255.0f + 0.5f);
  };
  // Re-render pure fine grain for golden comparison against the integer hash.
  neutral_params();
  render_params(164) = 70.0f;
  render_params(165) = 1.0f;
  render_params.set_host_dirty();
  Buffer<uint32_t> golden_grain(finish_width, finish_height);
  require(run_finish_export(golden_grain) == 0 &&
              golden_grain.copy_to_host() == 0,
          "golden grain render executes");
  // Neutral linear 0.18 becomes display sRGB before finish-stage grain.
  const float base_mid = 1.055f * std::pow(0.18f, 1.0f / 2.4f) - 0.055f;
  require(std::abs(red(finish_neutral(0, 0)) -
                   static_cast<int>(base_mid * 255.0f + 0.5f)) <= 1,
          "neutral finish midtone matches display-sRGB of linear 0.18");
  for (const auto &coord :
       {std::array<int, 2>{0, 0}, {1, 0}, {0, 1}, {7, 3}, {15, 11}}) {
    const int x = coord[0];
    const int y = coord[1];
    const int expected = expected_grain_byte(x, y, base_mid);
    require(std::abs(red(golden_grain(x, y)) - expected) <= 1,
            "fixed-seed grain matches the integer hash golden vector");
  }

  return 0;
}

#endif
