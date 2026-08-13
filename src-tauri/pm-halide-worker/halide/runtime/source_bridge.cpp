#include "HalideBuffer.h"
#include "pm_u3_source_analysis.h"
#include "pm_u3_source_build.h"
#include "pm_u3_source_mip.h"
#include "pm_u3_source_preview.h"
#include "pm_u3_source_preview_affine.h"
#include "pm_u4_byte_sidecar_cache.h"
#include "pm_u4_float_sidecar_cache.h"
#include "pm_u4_mask_cache.h"
#include "pm_u4_render_geometry.h"
#include "pm_u4_warp_build.h"
#include "pm_u5_render_export.h"
#include "pm_u5_render_preview.h"
#include "pm_u6_detail_guide.h"
#include "pm_u6_inpaint_lookup.h"
#include "pm_u8_source_rgb_statistics.h"
#include "pm_u8_tone_statistics.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <utility>
#include <vector>

using Halide::Runtime::Buffer;

namespace {

struct InpaintCache {
  Buffer<uint8_t> atlas;
  Buffer<uint32_t> patches;
  Buffer<uint8_t> lookup;
  int32_t patch_count = 0;
};

struct SourceCache {
  Buffer<float> linear;
  std::vector<Buffer<float>> mips;
  Buffer<float> detail_guide;
  Buffer<float> analysis;
  Buffer<float> tone_statistics;
  Buffer<float> warp;
  std::map<uint32_t, Buffer<float>> mask_sidecars;
  std::map<uint32_t, Buffer<uint8_t>> byte_sidecars;
  std::map<uint32_t, Buffer<float>> float_sidecars;
  std::unique_ptr<InpaintCache> inpaint;
};

void set_error(char *error, size_t capacity, const char *message) {
  if (error != nullptr && capacity != 0)
    std::snprintf(error, capacity, "%s", message);
}

int pipeline_error(int status, char *error, size_t capacity, const char *name) {
  if (status == 0)
    return 0;
  if (error != nullptr && capacity != 0) {
    std::snprintf(error, capacity, "%s returned Halide error %d", name, status);
  }
  return status;
}

constexpr size_t kInpaintHeaderBytes = 552;
constexpr size_t kInpaintDescriptorOffset = 40;
constexpr uint32_t kInpaintMaximumPatches = 16;
constexpr uint32_t kInpaintPatchWords = 8;
constexpr uint8_t kInpaintMagic[8] = {'P', 'M', 'I', 'P', 'U', '6', 0, 0};

uint32_t read_u32_le(const uint8_t *bytes, size_t offset) {
  return static_cast<uint32_t>(bytes[offset]) |
         (static_cast<uint32_t>(bytes[offset + 1]) << 8) |
         (static_cast<uint32_t>(bytes[offset + 2]) << 16) |
         (static_cast<uint32_t>(bytes[offset + 3]) << 24);
}

uint64_t read_u64_le(const uint8_t *bytes, size_t offset) {
  return static_cast<uint64_t>(read_u32_le(bytes, offset)) |
         (static_cast<uint64_t>(read_u32_le(bytes, offset + 4)) << 32);
}

bool rectangles_overlap(const uint32_t *left, const uint32_t *right) {
  return left[0] < right[0] + right[2] && right[0] < left[0] + left[2] &&
         left[1] < right[1] + right[3] && right[1] < left[1] + left[3];
}

bool valid_inpaint_rect(uint32_t x, uint32_t y, uint32_t width, uint32_t height,
                        uint32_t bound_width, uint32_t bound_height,
                        uint32_t maximum_edge) {
  return width != 0 && height != 0 && width <= maximum_edge &&
         height <= maximum_edge && x <= bound_width && y <= bound_height &&
         width <= bound_width - x && height <= bound_height - y;
}

} // namespace

extern "C" int pm_u3_source_cache_create(const uint8_t *rgba_f16,
                                         size_t byte_len, uint32_t width,
                                         uint32_t height, int32_t encoding,
                                         void **out_handle, char *error,
                                         size_t error_capacity) {
  if (rgba_f16 == nullptr || out_handle == nullptr || width == 0 ||
      height == 0 || (encoding != 0 && encoding != 1)) {
    set_error(error, error_capacity, "invalid U3 source-cache arguments");
    return 1;
  }
  const uint64_t expected =
      static_cast<uint64_t>(width) * height * 4 * sizeof(uint16_t);
  if (expected != byte_len || width > 16384 || height > 16384 ||
      static_cast<uint64_t>(width) * height > 100000000) {
    set_error(error, error_capacity,
              "U3 source mapping violates its extent or byte contract");
    return 2;
  }
  try {
    auto cache = std::make_unique<SourceCache>();
    auto source_bits = Buffer<uint16_t>::make_interleaved(
        static_cast<int>(width), static_cast<int>(height), 4);
    std::memcpy(source_bits.data(), rgba_f16, byte_len);
    source_bits.set_host_dirty();
    cache->linear = Buffer<float>::make_interleaved(
        static_cast<int>(width), static_cast<int>(height), 4);
    int status = pm_u3_source_build(source_bits.raw_buffer(), encoding,
                                    cache->linear.raw_buffer());
    if (status != 0)
      return pipeline_error(status, error, error_capacity, "source build");

    cache->mips.reserve(14);
    int mip_width = static_cast<int>(width);
    int mip_height = static_cast<int>(height);
    Buffer<float> *previous = &cache->linear;
    while ((mip_width > 1 || mip_height > 1) && cache->mips.size() < 14) {
      mip_width = std::max(1, (mip_width + 1) / 2);
      mip_height = std::max(1, (mip_height + 1) / 2);
      cache->mips.push_back(
          Buffer<float>::make_interleaved(mip_width, mip_height, 4));
      status = pm_u3_source_mip(previous->raw_buffer(),
                                cache->mips.back().raw_buffer());
      if (status != 0)
        return pipeline_error(status, error, error_capacity, "source mip");
      previous = &cache->mips.back();
    }
    Buffer<float> *guide_source = &cache->linear;
    if (guide_source->width() > 512 || guide_source->height() > 512) {
      for (auto &mip : cache->mips) {
        guide_source = &mip;
        if (mip.width() <= 512 && mip.height() <= 512)
          break;
      }
    }
    cache->detail_guide = Buffer<float>::make_interleaved(
        guide_source->width(), guide_source->height(), 2);
    status = pm_u6_detail_guide(guide_source->raw_buffer(),
                                cache->detail_guide.raw_buffer());
    if (status != 0)
      return pipeline_error(status, error, error_capacity, "detail guide");
    const int analysis_width = std::min<int>(64, width);
    const int analysis_height = std::min<int>(64, height);
    cache->analysis =
        Buffer<float>::make_interleaved(analysis_width, analysis_height, 3);
    status = pm_u3_source_analysis(cache->linear.raw_buffer(),
                                   cache->analysis.raw_buffer());
    if (status != 0)
      return pipeline_error(status, error, error_capacity, "source analysis");
    cache->tone_statistics = Buffer<float>(3);
    status = pm_u8_tone_statistics(cache->analysis.raw_buffer(),
                                   cache->tone_statistics.raw_buffer());
    if (status != 0)
      return pipeline_error(status, error, error_capacity, "tone statistics");
    status = cache->tone_statistics.copy_to_host();
    if (status != 0)
      return pipeline_error(status, error, error_capacity,
                            "tone statistics readback");
    cache->warp = Buffer<float>::make_interleaved(1, 1, 2);
    cache->warp.fill(0.0f);
    cache->warp.set_host_dirty();
    *out_handle = cache.release();
    return 0;
  } catch (const std::exception &exception) {
    set_error(error, error_capacity, exception.what());
    return 3;
  } catch (...) {
    set_error(error, error_capacity, "unknown U3 source-cache failure");
    return 3;
  }
}

extern "C" int pm_u3_source_cache_rebuild_analysis(void *opaque_handle,
                                                   char *error,
                                                   size_t error_capacity) {
  auto *cache = static_cast<SourceCache *>(opaque_handle);
  if (cache == nullptr) {
    set_error(error, error_capacity,
              "source-analysis rebuild has no active cache");
    return 6;
  }
  try {
    Buffer<float> replacement = Buffer<float>::make_interleaved(
        std::min(64, cache->linear.width()),
        std::min(64, cache->linear.height()), 3);
    int status = pm_u3_source_analysis(cache->linear.raw_buffer(),
                                       replacement.raw_buffer());
    if (status != 0)
      return pipeline_error(status, error, error_capacity, "source analysis");
    Buffer<float> replacement_statistics(3);
    status = pm_u8_tone_statistics(replacement.raw_buffer(),
                                   replacement_statistics.raw_buffer());
    if (status != 0)
      return pipeline_error(status, error, error_capacity, "tone statistics");
    status = replacement_statistics.copy_to_host();
    if (status != 0)
      return pipeline_error(status, error, error_capacity,
                            "tone statistics readback");
    cache->analysis = std::move(replacement);
    cache->tone_statistics = std::move(replacement_statistics);
    return 0;
  } catch (const std::exception &exception) {
    set_error(error, error_capacity, exception.what());
    return 7;
  }
}

extern "C" int pm_u8_source_cache_rgb_statistics(
    void *opaque_handle, int32_t origin_x, int32_t origin_y,
    int32_t region_width, int32_t region_height, int32_t use_analysis_proxy,
    float *rgb, size_t rgb_count, char *error, size_t error_capacity) {
  auto *cache = static_cast<SourceCache *>(opaque_handle);
  if (cache == nullptr || rgb == nullptr || rgb_count != 4 ||
      (use_analysis_proxy != 0 && use_analysis_proxy != 1) ||
      (use_analysis_proxy == 0 && (region_width <= 0 || region_height <= 0))) {
    set_error(error, error_capacity,
              "invalid U8 source RGB statistics arguments");
    return 8;
  }
  try {
    Buffer<float> *input =
        use_analysis_proxy == 1 ? &cache->analysis : &cache->linear;
    if (use_analysis_proxy == 1) {
      origin_x = 0;
      origin_y = 0;
      region_width = input->width();
      region_height = input->height();
    }
    if (origin_x < 0 || origin_y < 0 || origin_x > input->width() ||
        origin_y > input->height() ||
        region_width > input->width() - origin_x ||
        region_height > input->height() - origin_y ||
        (use_analysis_proxy == 0 &&
         (region_width > 32 || region_height > 32))) {
      set_error(error, error_capacity,
                "source RGB statistics region is outside its bounded input");
      return 8;
    }
    Buffer<float> result(4);
    int status = pm_u8_source_rgb_statistics(
        input->raw_buffer(), origin_x, origin_y, region_width, region_height,
        use_analysis_proxy, result.raw_buffer());
    if (status != 0)
      return pipeline_error(status, error, error_capacity,
                            "source RGB statistics");
    status = result.copy_to_host();
    if (status != 0)
      return pipeline_error(status, error, error_capacity,
                            "source RGB statistics readback");
    for (int channel = 0; channel < 4; ++channel)
      rgb[channel] = result(channel);
    return 0;
  } catch (const std::exception &exception) {
    set_error(error, error_capacity, exception.what());
    return 9;
  }
}

extern "C" int pm_u4_source_cache_load_byte_sidecar(
    void *opaque_handle, uint32_t slot, const uint8_t *bytes, size_t byte_len,
    uint32_t width, uint32_t height, uint32_t channels, char *error,
    size_t error_capacity) {
  auto *cache = static_cast<SourceCache *>(opaque_handle);
  const uint64_t pixels = static_cast<uint64_t>(width) * height;
  const uint64_t expected_u8 = pixels * channels;
  const bool shaped_mask = slot == 0 || slot == 2;
  const bool valid_layout = channels == 4 && shaped_mask &&
                            expected_u8 == byte_len && pixels <= 25165824ULL;
  if (cache == nullptr || bytes == nullptr || byte_len == 0 || width == 0 ||
      height == 0 || !valid_layout) {
    set_error(error, error_capacity, "invalid U4 byte sidecar arguments");
    return 16;
  }
  try {
    Buffer<uint8_t> input(const_cast<uint8_t *>(bytes),
                          static_cast<int>(byte_len));
    input.set_host_dirty();
    Buffer<uint8_t> replacement = Buffer<uint8_t>::make_interleaved(
        static_cast<int>(width), static_cast<int>(height),
        static_cast<int>(channels));
    Buffer<uint8_t> output(replacement.data(), static_cast<int>(byte_len));
    int status =
        pm_u4_byte_sidecar_cache(input.raw_buffer(), output.raw_buffer());
    if (status != 0)
      return pipeline_error(status, error, error_capacity,
                            "byte sidecar cache");
    status = output.copy_to_host();
    if (status != 0)
      return pipeline_error(status, error, error_capacity,
                            "byte sidecar cache readback");
    replacement.set_host_dirty();
    cache->byte_sidecars[slot] = std::move(replacement);
    return 0;
  } catch (const std::exception &exception) {
    set_error(error, error_capacity, exception.what());
    return 17;
  }
}

extern "C" int pm_u6_source_cache_load_inpaint(
    void *opaque_handle, const uint8_t *bytes, size_t byte_len, uint32_t width,
    uint32_t height, uint32_t channels, uint64_t source_revision, char *error,
    size_t error_capacity) {
  auto *cache = static_cast<SourceCache *>(opaque_handle);
  const uint64_t expected = static_cast<uint64_t>(width) * height * 4;
  if (cache == nullptr || bytes == nullptr || channels != 4 || width < 256 ||
      width > 2048 || height == 0 || height > 2048 || source_revision == 0 ||
      expected != byte_len || byte_len < kInpaintHeaderBytes ||
      std::memcmp(bytes, kInpaintMagic, sizeof(kInpaintMagic)) != 0 ||
      read_u32_le(bytes, 8) != 1 ||
      read_u32_le(bytes, 12) != kInpaintHeaderBytes) {
    set_error(error, error_capacity, "invalid U6 inpaint bundle header");
    return 22;
  }
  try {
    const uint32_t source_width = read_u32_le(bytes, 16);
    const uint32_t source_height = read_u32_le(bytes, 20);
    const uint32_t patch_count = read_u32_le(bytes, 24);
    const uint64_t bundle_source_revision = read_u64_le(bytes, 32);
    if (source_width != static_cast<uint32_t>(cache->linear.width()) ||
        source_height != static_cast<uint32_t>(cache->linear.height()) ||
        bundle_source_revision != source_revision ||
        patch_count > kInpaintMaximumPatches || read_u32_le(bytes, 28) != 0) {
      set_error(
          error, error_capacity,
          "U6 inpaint bundle belongs to another source extent or revision");
      return 22;
    }
    const uint32_t header_rows = static_cast<uint32_t>(
        (kInpaintHeaderBytes + static_cast<size_t>(width) * 4 - 1) /
        (static_cast<size_t>(width) * 4));
    auto replacement = std::make_unique<InpaintCache>();
    replacement->patches = Buffer<uint32_t>(8, 16);
    replacement->patches.fill(0);
    replacement->patch_count = static_cast<int32_t>(patch_count);
    uint32_t atlas_rectangles[kInpaintMaximumPatches][4] = {};
    for (uint32_t patch = 0; patch < kInpaintMaximumPatches; ++patch) {
      const size_t offset =
          kInpaintDescriptorOffset +
          static_cast<size_t>(patch) * kInpaintPatchWords * sizeof(uint32_t);
      uint32_t words[kInpaintPatchWords] = {};
      for (uint32_t word = 0; word < kInpaintPatchWords; ++word)
        words[word] = read_u32_le(bytes, offset + word * sizeof(uint32_t));
      if (patch >= patch_count) {
        if (std::any_of(std::begin(words), std::end(words),
                        [](uint32_t value) { return value != 0; })) {
          set_error(error, error_capacity,
                    "unused U6 inpaint descriptors must be zero");
          return 22;
        }
        continue;
      }
      if (!valid_inpaint_rect(words[0], words[1], words[2], words[3],
                              source_width, source_height, 1024) ||
          words[6] != words[2] || words[7] != words[3] ||
          words[5] < header_rows ||
          !valid_inpaint_rect(words[4], words[5], words[6], words[7], width,
                              height, 2048)) {
        set_error(error, error_capacity, "invalid U6 inpaint patch rectangle");
        return 22;
      }
      std::copy(words + 4, words + 8, atlas_rectangles[patch]);
      for (uint32_t prior = 0; prior < patch; ++prior) {
        if (rectangles_overlap(atlas_rectangles[prior],
                               atlas_rectangles[patch])) {
          set_error(error, error_capacity,
                    "U6 inpaint atlas rectangles overlap");
          return 22;
        }
      }
      for (uint32_t word = 0; word < kInpaintPatchWords; ++word)
        replacement->patches(static_cast<int>(word), static_cast<int>(patch)) =
            words[word];
    }
    replacement->patches.set_host_dirty();
    replacement->atlas = Buffer<uint8_t>::make_interleaved(
        static_cast<int>(width), static_cast<int>(height), 4);
    std::memcpy(replacement->atlas.data(), bytes, byte_len);
    replacement->atlas.set_host_dirty();
    if (patch_count == 0) {
      replacement->lookup = Buffer<uint8_t>(1, 1);
      replacement->lookup(0, 0) = 0;
      replacement->lookup.set_host_dirty();
    } else {
      replacement->lookup =
          Buffer<uint8_t>(cache->linear.width(), cache->linear.height());
      int status = pm_u6_inpaint_lookup(replacement->patches.raw_buffer(),
                                        replacement->patch_count,
                                        replacement->lookup.raw_buffer());
      if (status != 0)
        return pipeline_error(status, error, error_capacity,
                              "inpaint lookup cache");
    }
    cache->inpaint = std::move(replacement);
    return 0;
  } catch (const std::exception &exception) {
    set_error(error, error_capacity, exception.what());
    return 23;
  }
}

extern "C" int
pm_u4_source_cache_load_float_sidecar(void *opaque_handle, uint32_t slot,
                                      const float *values, size_t value_count,
                                      char *error, size_t error_capacity) {
  auto *cache = static_cast<SourceCache *>(opaque_handle);
  if (cache == nullptr || values == nullptr || value_count == 0 || slot >= 8) {
    set_error(error, error_capacity, "invalid U4 float sidecar arguments");
    return 18;
  }
  try {
    Buffer<float> input(const_cast<float *>(values),
                        static_cast<int>(value_count));
    input.set_host_dirty();
    Buffer<float> replacement(static_cast<int>(value_count));
    int status =
        pm_u4_float_sidecar_cache(input.raw_buffer(), replacement.raw_buffer());
    if (status != 0)
      return pipeline_error(status, error, error_capacity,
                            "float sidecar cache");
    cache->float_sidecars[slot] = std::move(replacement);
    return 0;
  } catch (const std::exception &exception) {
    set_error(error, error_capacity, exception.what());
    return 19;
  }
}

extern "C" int pm_u4_source_cache_load_geometry(void *opaque_handle,
                                                const float *anchors,
                                                size_t anchor_values,
                                                char *error,
                                                size_t error_capacity) {
  auto *cache = static_cast<SourceCache *>(opaque_handle);
  if (cache == nullptr || anchors == nullptr || anchor_values == 0 ||
      anchor_values % 4 != 0 || anchor_values / 4 > 512) {
    set_error(error, error_capacity, "invalid U4 geometry sidecar arguments");
    return 10;
  }
  try {
    const int anchor_count = static_cast<int>(anchor_values / 4);
    Buffer<float> anchor_buffer(4, 512);
    anchor_buffer.fill(0.0f);
    std::memcpy(anchor_buffer.data(), anchors, anchor_values * sizeof(float));
    anchor_buffer.set_host_dirty();
    const int field_width = std::max(1, (cache->linear.width() + 7) / 8);
    const int field_height = std::max(1, (cache->linear.height() + 7) / 8);
    Buffer<float> replacement =
        Buffer<float>::make_interleaved(field_width, field_height, 2);
    int status = pm_u4_warp_build(anchor_buffer.raw_buffer(), anchor_count,
                                  cache->linear.width(), cache->linear.height(),
                                  replacement.raw_buffer());
    if (status != 0)
      return pipeline_error(status, error, error_capacity, "warp build");
    cache->warp = std::move(replacement);
    return 0;
  } catch (const std::exception &exception) {
    set_error(error, error_capacity, exception.what());
    return 11;
  }
}

extern "C" int pm_u4_source_cache_load_local_tone(
    void *opaque_handle, uint32_t slot, const uint8_t *coverage,
    size_t byte_len, uint32_t width, uint32_t height, uint32_t channels,
    char *error, size_t error_capacity) {
  auto *cache = static_cast<SourceCache *>(opaque_handle);
  const uint64_t pixels = static_cast<uint64_t>(width) * height;
  if (cache == nullptr || coverage == nullptr || width == 0 || height == 0 ||
      slot >= 8 || (channels != 1 && channels != 20) || pixels > 25165824) {
    set_error(error, error_capacity, "invalid U4 local-tone sidecar arguments");
    return 12;
  }
  const uint64_t expected = pixels * channels;
  if (expected != byte_len) {
    set_error(error, error_capacity, "invalid U4 local-tone sidecar arguments");
    return 12;
  }
  try {
    auto input = Buffer<uint8_t>::make_interleaved(static_cast<int>(width),
                                                   static_cast<int>(height),
                                                   static_cast<int>(channels));
    std::memcpy(input.data(), coverage, byte_len);
    input.set_host_dirty();
    Buffer<float> replacement = Buffer<float>::make_interleaved(
        static_cast<int>(width), static_cast<int>(height), 20);
    int status = pm_u4_mask_cache(input.raw_buffer(), replacement.raw_buffer());
    if (status != 0)
      return pipeline_error(status, error, error_capacity, "mask cache");
    cache->mask_sidecars[slot] = std::move(replacement);
    return 0;
  } catch (const std::exception &exception) {
    set_error(error, error_capacity, exception.what());
    return 13;
  }
}

extern "C" int pm_u4_source_cache_render_region(
    void *opaque_handle, uint32_t width, uint32_t height, uint32_t origin_x,
    uint32_t origin_y, uint32_t canvas_width, uint32_t canvas_height,
    uint32_t halo, uint8_t *rgba8, size_t byte_len, char *error,
    size_t error_capacity) {
  auto *cache = static_cast<SourceCache *>(opaque_handle);
  const uint64_t expected = static_cast<uint64_t>(width) * height * 4;
  if (cache == nullptr || rgba8 == nullptr || width == 0 || height == 0 ||
      expected != byte_len || width > 4096 || height > 8192 ||
      static_cast<uint64_t>(width) * height > 25165824 || halo > 32 ||
      canvas_width == 0 || canvas_height == 0 ||
      static_cast<uint64_t>(origin_x) + width > canvas_width ||
      static_cast<uint64_t>(origin_y) + height > canvas_height) {
    set_error(error, error_capacity, "invalid U4 render-region arguments");
    return 14;
  }
  try {
    Buffer<float> *level = &cache->linear;
    for (auto &mip : cache->mips) {
      if (level->width() <= static_cast<int>(canvas_width) * 2 &&
          level->height() <= static_cast<int>(canvas_height) * 2) {
        break;
      }
      level = &mip;
    }
    Buffer<uint32_t> frame(static_cast<int>(width), static_cast<int>(height));
    int status = pm_u4_render_geometry(
        level->raw_buffer(), cache->warp.raw_buffer(), cache->linear.width(),
        cache->linear.height(), static_cast<int32_t>(canvas_width),
        static_cast<int32_t>(canvas_height), static_cast<int32_t>(origin_x),
        static_cast<int32_t>(origin_y), frame.raw_buffer());
    if (status != 0)
      return pipeline_error(status, error, error_capacity, "U4 render region");
    status = frame.copy_to_host();
    if (status != 0)
      return pipeline_error(status, error, error_capacity,
                            "U4 region readback");
    std::memcpy(rgba8, frame.data(), byte_len);
    return 0;
  } catch (const std::exception &exception) {
    set_error(error, error_capacity, exception.what());
    return 15;
  }
}

extern "C" int pm_u5_source_cache_render_region(
    void *opaque_handle, const float *parameters, size_t parameter_count,
    int32_t purpose, uint32_t width, uint32_t height, uint32_t origin_x,
    uint32_t origin_y, uint32_t canvas_width, uint32_t canvas_height,
    uint32_t halo, uint8_t *rgba8, size_t byte_len, char *error,
    size_t error_capacity) {
  auto *cache = static_cast<SourceCache *>(opaque_handle);
  const uint64_t expected = static_cast<uint64_t>(width) * height * 4;
  if (cache == nullptr || parameters == nullptr || parameter_count != 256 ||
      (purpose != 0 && purpose != 1) || rgba8 == nullptr || width == 0 ||
      height == 0 || expected != byte_len || width > 4096 || height > 8192 ||
      static_cast<uint64_t>(width) * height > 25165824 || halo > 32 ||
      canvas_width == 0 || canvas_height == 0 ||
      static_cast<uint64_t>(origin_x) + width > canvas_width ||
      static_cast<uint64_t>(origin_y) + height > canvas_height) {
    set_error(error, error_capacity, "invalid U5 render-region arguments");
    return 20;
  }
  try {
    Buffer<float> *level = &cache->linear;
    for (auto &mip : cache->mips) {
      if (level->width() <= static_cast<int>(canvas_width) * 2 &&
          level->height() <= static_cast<int>(canvas_height) * 2) {
        break;
      }
      level = &mip;
    }

    auto default_face_mask = Buffer<uint8_t>::make_interleaved(1, 1, 4);
    default_face_mask.fill(0);
    default_face_mask.set_host_dirty();
    Buffer<uint8_t> *face_mask = &default_face_mask;
    auto cached_face_mask = cache->byte_sidecars.find(0);
    if (cached_face_mask != cache->byte_sidecars.end())
      face_mask = &cached_face_mask->second;

    auto default_inpaint_atlas = Buffer<uint8_t>::make_interleaved(1, 1, 4);
    default_inpaint_atlas.fill(0);
    default_inpaint_atlas.set_host_dirty();
    Buffer<uint8_t> default_inpaint_lookup(1, 1);
    default_inpaint_lookup(0, 0) = 0;
    default_inpaint_lookup.set_host_dirty();
    Buffer<uint32_t> default_inpaint_metadata(8, 16);
    default_inpaint_metadata.fill(0);
    default_inpaint_metadata.set_host_dirty();
    Buffer<uint8_t> *inpaint_atlas = &default_inpaint_atlas;
    Buffer<uint8_t> *inpaint_lookup = &default_inpaint_lookup;
    Buffer<uint32_t> *inpaint_metadata = &default_inpaint_metadata;
    if (cache->inpaint != nullptr) {
      inpaint_atlas = &cache->inpaint->atlas;
      inpaint_lookup = &cache->inpaint->lookup;
      inpaint_metadata = &cache->inpaint->patches;
    }

    auto default_masks = Buffer<float>::make_interleaved(1, 1, 20);
    default_masks.fill(0.0f);
    default_masks.set_host_dirty();
    Buffer<float> *masks = &default_masks;
    auto subject = cache->mask_sidecars.find(1);
    auto local = cache->mask_sidecars.find(3);
    if (local != cache->mask_sidecars.end())
      masks = &local->second;
    else if (subject != cache->mask_sidecars.end())
      masks = &subject->second;

    Buffer<float> default_curves(8);
    for (int sample = 0; sample < 2; ++sample) {
      for (int channel = 0; channel < 4; ++channel) {
        default_curves(sample * 4 + channel) = static_cast<float>(sample);
      }
    }
    default_curves.set_host_dirty();
    Buffer<float> *curve_buffer = &default_curves;
    int curve_samples = 2;
    auto curve = cache->float_sidecars.find(3);
    if (curve != cache->float_sidecars.end()) {
      curve_buffer = &curve->second;
      curve_samples = curve_buffer->width() / 4;
    }

    Buffer<float> default_color_editor(48);
    default_color_editor.fill(0.0f);
    default_color_editor.set_host_dirty();
    Buffer<float> *color_buffer = &default_color_editor;
    int color_selection_count = 0;
    auto color = cache->float_sidecars.find(4);
    if (color != cache->float_sidecars.end()) {
      color_buffer = &color->second;
      color_selection_count = color_buffer->width() / 12;
    }

    Buffer<float> parameter_buffer(static_cast<int>(parameter_count));
    std::memcpy(parameter_buffer.data(), parameters,
                parameter_count * sizeof(float));
    parameter_buffer(168) = cache->tone_statistics(0);
    parameter_buffer(169) = cache->tone_statistics(1);
    parameter_buffer(170) = cache->tone_statistics(2);
    parameter_buffer.set_host_dirty();
    if (reinterpret_cast<uintptr_t>(rgba8) % alignof(uint32_t) != 0) {
      set_error(error, error_capacity,
                "U5 RGBA8 readback target is not uint32 aligned");
      return 20;
    }
    Buffer<uint32_t> frame(reinterpret_cast<uint32_t *>(rgba8),
                           static_cast<int>(width), static_cast<int>(height));
    int status =
        purpose == 0
            ? pm_u5_render_preview(
                  level->raw_buffer(), cache->detail_guide.raw_buffer(),
                  face_mask->raw_buffer(), inpaint_atlas->raw_buffer(),
                  inpaint_lookup->raw_buffer(), inpaint_metadata->raw_buffer(),
                  cache->warp.raw_buffer(), masks->raw_buffer(),
                  curve_buffer->raw_buffer(), curve_samples,
                  color_buffer->raw_buffer(), color_selection_count,
                  parameter_buffer.raw_buffer(), cache->linear.width(),
                  cache->linear.height(), static_cast<int32_t>(canvas_width),
                  static_cast<int32_t>(canvas_height),
                  static_cast<int32_t>(origin_x),
                  static_cast<int32_t>(origin_y), frame.raw_buffer())
            : pm_u5_render_export(
                  level->raw_buffer(), cache->detail_guide.raw_buffer(),
                  face_mask->raw_buffer(), inpaint_atlas->raw_buffer(),
                  inpaint_lookup->raw_buffer(), inpaint_metadata->raw_buffer(),
                  cache->warp.raw_buffer(), masks->raw_buffer(),
                  curve_buffer->raw_buffer(), curve_samples,
                  color_buffer->raw_buffer(), color_selection_count,
                  parameter_buffer.raw_buffer(), cache->linear.width(),
                  cache->linear.height(), static_cast<int32_t>(canvas_width),
                  static_cast<int32_t>(canvas_height),
                  static_cast<int32_t>(origin_x),
                  static_cast<int32_t>(origin_y), frame.raw_buffer());
    if (status != 0)
      return pipeline_error(status, error, error_capacity, "U5 render");
    status = frame.copy_to_host();
    if (status != 0)
      return pipeline_error(status, error, error_capacity, "U5 readback");
    return 0;
  } catch (const std::exception &exception) {
    set_error(error, error_capacity, exception.what());
    return 21;
  }
}

extern "C" int pm_u3_source_cache_render(void *opaque_handle, uint32_t width,
                                         uint32_t height, uint8_t *rgba8,
                                         size_t byte_len, char *error,
                                         size_t error_capacity) {
  auto *cache = static_cast<SourceCache *>(opaque_handle);
  const uint64_t expected = static_cast<uint64_t>(width) * height * 4;
  if (cache == nullptr || rgba8 == nullptr || width == 0 || height == 0 ||
      expected != byte_len || width > 4096 || height > 8192 ||
      static_cast<uint64_t>(width) * height > 25165824) {
    set_error(error, error_capacity, "invalid U3 source-preview arguments");
    return 4;
  }
  try {
    Buffer<float> *level = &cache->linear;
    for (auto &mip : cache->mips) {
      if (level->width() <= static_cast<int>(width) * 2 &&
          level->height() <= static_cast<int>(height) * 2) {
        break;
      }
      level = &mip;
    }
    Buffer<uint32_t> frame(static_cast<int>(width), static_cast<int>(height));
    int status = pm_u3_source_preview(level->raw_buffer(), frame.raw_buffer());
    if (status != 0)
      return pipeline_error(status, error, error_capacity, "source preview");
    status = frame.copy_to_host();
    if (status != 0) {
      return pipeline_error(status, error, error_capacity,
                            "source preview readback");
    }
    std::memcpy(rgba8, frame.data(), byte_len);
    return 0;
  } catch (const std::exception &exception) {
    set_error(error, error_capacity, exception.what());
    return 5;
  }
}

extern "C" int pm_u3_source_cache_render_affine(void *opaque_handle,
                                                uint32_t width, uint32_t height,
                                                const float *source_from_output,
                                                uint8_t *rgba8, size_t byte_len,
                                                char *error,
                                                size_t error_capacity) {
  auto *cache = static_cast<SourceCache *>(opaque_handle);
  const uint64_t expected = static_cast<uint64_t>(width) * height * 4;
  if (cache == nullptr || source_from_output == nullptr || rgba8 == nullptr ||
      width == 0 || height == 0 || expected != byte_len || width > 4096 ||
      height > 8192 || static_cast<uint64_t>(width) * height > 25165824) {
    set_error(error, error_capacity,
              "invalid U3 affine source-preview arguments");
    return 8;
  }
  try {
    Buffer<float> transform(const_cast<float *>(source_from_output), 6);
    transform.set_host_dirty();
    Buffer<uint32_t> frame(static_cast<int>(width), static_cast<int>(height));
    int status = pm_u3_source_preview_affine(
        cache->linear.raw_buffer(), transform.raw_buffer(), frame.raw_buffer());
    if (status != 0)
      return pipeline_error(status, error, error_capacity,
                            "affine source preview");
    status = frame.copy_to_host();
    if (status != 0) {
      return pipeline_error(status, error, error_capacity,
                            "affine source preview readback");
    }
    std::memcpy(rgba8, frame.data(), byte_len);
    return 0;
  } catch (const std::exception &exception) {
    set_error(error, error_capacity, exception.what());
    return 9;
  }
}

extern "C" void pm_u3_source_cache_destroy(void *opaque_handle) {
  delete static_cast<SourceCache *>(opaque_handle);
}
