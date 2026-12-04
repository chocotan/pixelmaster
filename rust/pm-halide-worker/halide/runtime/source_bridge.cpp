#include "HalideBuffer.h"
#include "pm_denoise_blend.h"
#include "pm_remove_patch.h"
#include "pm_remove_eye.h"
#include "pm_remove_scores.h"
#include "pm_remove_preview.h"
#include "pm_remove_dust.h"
#include "pm_remove_visualize.h"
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
#include "pm_u5_render_hdr.h"
#include "pm_u5_render_preview.h"
#include "pm_u5_render_pixcake_export.h"
#include "pm_u5_render_pixcake_hdr.h"
#include "pm_u5_render_pixcake_preview.h"
#include "pm_u5_prepare_portraiture.h"
#include "pm_u5_render_prepared_export.h"
#include "pm_u5_render_prepared_hdr.h"
#include "pm_u6_detail_guide.h"
#include "pm_u6_inpaint_lookup.h"
#include "pm_u8_source_rgb_statistics.h"
#include "pm_u8_tone_statistics.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>
#if defined(PM_HALIDE_BACKEND_CUDA)
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#endif

using Halide::Runtime::Buffer;

namespace {

#if defined(PM_HALIDE_BACKEND_CUDA)
// Dynamic CUDA pinned host memory helper: turns repeated preview GPU->CPU
// readbacks into DMA-accelerated transfers without requiring CUDA SDK headers.
struct CudaHostPinApi {
  using RegisterFn = int (*)(void *, size_t, unsigned int);
  using UnregisterFn = int (*)(void *);
  RegisterFn register_fn = nullptr;
  UnregisterFn unregister_fn = nullptr;

  static const CudaHostPinApi &get() {
    static CudaHostPinApi api;
    static std::once_flag once;
    std::call_once(once, [] {
#ifdef _WIN32
      HMODULE lib = LoadLibraryA("nvcuda.dll");
      if (!lib) return;
      api.register_fn = reinterpret_cast<RegisterFn>(
          GetProcAddress(lib, "cuMemHostRegister_v2"));
      if (!api.register_fn) {
        api.register_fn = reinterpret_cast<RegisterFn>(
            GetProcAddress(lib, "cuMemHostRegister"));
      }
      api.unregister_fn = reinterpret_cast<UnregisterFn>(
          GetProcAddress(lib, "cuMemHostUnregister"));
#else
      void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
      if (!lib) return;
      api.register_fn = reinterpret_cast<RegisterFn>(
          dlsym(lib, "cuMemHostRegister_v2"));
      if (!api.register_fn) {
        api.register_fn = reinterpret_cast<RegisterFn>(
            dlsym(lib, "cuMemHostRegister"));
      }
      api.unregister_fn = reinterpret_cast<UnregisterFn>(
          dlsym(lib, "cuMemHostUnregister"));
#endif
    });
    return api;
  }
};

class CudaHostPin {
 public:
  CudaHostPin() = default;
  CudaHostPin(const CudaHostPin &) = delete;
  CudaHostPin &operator=(const CudaHostPin &) = delete;
  ~CudaHostPin() { reset(); }

  void pin(void *ptr, size_t bytes) {
    if (ptr == pinned_ptr_ && bytes == pinned_bytes_) return;
    reset();
    if (ptr == nullptr || bytes == 0) return;
    constexpr unsigned int kCuMemHostRegisterPortable = 1;
    const auto &api = CudaHostPinApi::get();
    if (api.register_fn && api.unregister_fn &&
        api.register_fn(ptr, bytes, kCuMemHostRegisterPortable) == 0) {
      pinned_ptr_ = ptr;
      pinned_bytes_ = bytes;
    }
  }

  void reset() {
    if (pinned_ptr_ != nullptr) {
      const auto &api = CudaHostPinApi::get();
      if (api.unregister_fn) api.unregister_fn(pinned_ptr_);
      pinned_ptr_ = nullptr;
      pinned_bytes_ = 0;
    }
  }

 private:
  void *pinned_ptr_ = nullptr;
  size_t pinned_bytes_ = 0;
};
#else
class CudaHostPin {
 public:
  void pin(void *, size_t) {}
  void reset() {}
};
#endif

constexpr int kLocalAdjustmentSemantics = 17;
constexpr int kLocalAdjustmentRecords = 110;
constexpr int kLocalAdjustmentAiRecords = 102;
constexpr int kLocalToneChannels = 68;
constexpr int kRenderParameterFloats = 1792;

struct InpaintCache {
  Buffer<uint8_t> atlas;
  Buffer<uint32_t> patches;
  Buffer<uint8_t> lookup;
  int32_t patch_count = 0;
};

struct PreviewPreparedKey {
  uint32_t geometry[4] = {};
  uint64_t mutation_generation = 0;
  uint64_t local_mask_generation = 0;
  uint64_t custom_mask_generation = 0;
  uint64_t local_controls_generation = 0;
  std::vector<float> local_control_key;
  std::vector<float> upstream_params;

  bool operator==(const PreviewPreparedKey &other) const {
    return std::memcmp(geometry, other.geometry, sizeof(geometry)) == 0 &&
           mutation_generation == other.mutation_generation &&
           local_mask_generation == other.local_mask_generation &&
           custom_mask_generation == other.custom_mask_generation &&
           local_controls_generation == other.local_controls_generation &&
           local_control_key == other.local_control_key &&
           upstream_params == other.upstream_params;
  }
};

struct PreviewPreparedEntry {
  PreviewPreparedKey key;
  Buffer<uint8_t> prepared;
};

struct SourceCache {
  Buffer<float> linear;
  Buffer<float> cleaned,blended,blended_guide,blended_statistics;
  std::vector<Buffer<float>> blended_mips;
  float blended_amount=-1.0f;
  std::vector<Buffer<float>> mips;
  Buffer<float> detail_guide;
  Buffer<float> analysis;
  Buffer<float> tone_statistics;
  Buffer<float> warp;
  std::map<uint32_t, Buffer<float>> mask_sidecars;
  Buffer<uint8_t> local_masks;
  bool has_local_masks = false;
  Buffer<uint8_t> custom_masks;
  bool has_custom_masks = false;
  std::map<uint32_t, Buffer<uint8_t>> byte_sidecars;
  std::map<uint32_t, Buffer<float>> float_sidecars;
  Buffer<float> local_controls;
  std::vector<float> local_control_key;
  uint64_t local_mask_generation = 0;
  uint64_t custom_mask_generation = 0;
  uint64_t local_curve_generation = 0;
  uint64_t local_hsl_generation = 0;
  uint64_t local_controls_generation = UINT64_MAX;
  std::unique_ptr<InpaintCache> inpaint;
  Buffer<uint8_t> prepared_portraiture;
  std::vector<float> prepared_parameters;
  uint32_t prepared_geometry[4] = {};
  uint64_t mutation_generation = 0;
  uint64_t prepared_generation = 0;

  // Interactive preview GPU stage cache (LightCraft GpuStages style, LRU capacity 2)
  // keyed strictly on upstream geometry/denoise/dehaze/beauty inputs.
  std::vector<PreviewPreparedEntry> preview_prepared_entries;

  // Persistent default sidecar & scratch buffers (allocated and uploaded once per photo).
  bool defaults_ready = false;
  Buffer<uint8_t> default_face_mask;
  Buffer<uint8_t> default_inpaint_atlas;
  Buffer<uint8_t> default_inpaint_lookup;
  Buffer<uint32_t> default_inpaint_metadata;
  Buffer<float> default_masks;
  Buffer<uint8_t> default_local_masks;
  Buffer<uint8_t> default_custom_masks;
  Buffer<float> default_curves;
  Buffer<float> default_local_curve;
  Buffer<float> default_local_hsl;
  Buffer<float> default_color_editor;
  Buffer<float> tone_parameters;
  Buffer<uint8_t> default_prepared;
  Buffer<uint32_t> preview_output;
  // Declared after preview_output so CUDA host unpin runs before buffer free.
  CudaHostPin preview_output_pin;

  void ensure_defaults() {
    if (defaults_ready)
      return;
    default_face_mask = Buffer<uint8_t>::make_interleaved(1, 1, 4);
    default_face_mask.fill(0);
    default_face_mask.set_host_dirty();

    default_inpaint_atlas = Buffer<uint8_t>::make_interleaved(1, 1, 4);
    default_inpaint_atlas.fill(0);
    default_inpaint_atlas.set_host_dirty();

    default_inpaint_lookup = Buffer<uint8_t>(1, 1);
    default_inpaint_lookup(0, 0) = 0;
    default_inpaint_lookup.set_host_dirty();

    default_inpaint_metadata = Buffer<uint32_t>(8, 16);
    default_inpaint_metadata.fill(0);
    default_inpaint_metadata.set_host_dirty();

    default_masks = Buffer<float>::make_interleaved(1, 1, 20);
    default_masks.fill(0.0f);
    default_masks.set_host_dirty();

    default_local_masks = Buffer<uint8_t>::make_interleaved(1, 1, kLocalToneChannels);
    default_local_masks.fill(0);
    default_local_masks.set_host_dirty();

    default_custom_masks = Buffer<uint8_t>::make_interleaved(1, 1, 8);
    default_custom_masks.fill(0);
    default_custom_masks.set_host_dirty();

    default_curves = Buffer<float>(8);
    for (int sample = 0; sample < 2; ++sample)
      for (int channel = 0; channel < 4; ++channel)
        default_curves(sample * 4 + channel) = static_cast<float>(sample);
    default_curves.set_host_dirty();

    default_local_curve = Buffer<float>(kLocalAdjustmentRecords * 256 * 4);
    for (int record = 0; record < kLocalAdjustmentRecords; ++record)
      for (int sample = 0; sample < 256; ++sample)
        for (int channel = 0; channel < 4; ++channel)
          default_local_curve((record * 256 + sample) * 4 + channel) =
              static_cast<float>(sample) / 255.0f;
    default_local_curve.set_host_dirty();

    default_local_hsl = Buffer<float>(kLocalAdjustmentRecords * 24);
    default_local_hsl.fill(0.0f);
    default_local_hsl.set_host_dirty();

    default_color_editor = Buffer<float>(48);
    default_color_editor.fill(0.0f);
    default_color_editor.set_host_dirty();

    tone_parameters = Buffer<float>(kRenderParameterFloats);
    tone_parameters.fill(0.0f);
    tone_parameters.set_host_dirty();

    default_prepared = Buffer<uint8_t>::make_interleaved(1, 1, 3);
    default_prepared.fill(0);
    default_prepared.set_host_dirty();
    defaults_ready = true;
  }

  void clear_prepared() {
    prepared_portraiture = Buffer<uint8_t>();
    prepared_parameters.clear();
    preview_prepared_entries.clear();
  }
  void invalidate_prepared() {
    clear_prepared();
    ++mutation_generation;
  }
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

template <typename T>
int trim_device_buffer(Buffer<T> &buffer, char *error, size_t capacity) {
  if (buffer.raw_buffer()->device == 0)
    return 0;
  int status = buffer.copy_to_host();
  if (status != 0)
    return pipeline_error(status, error, capacity, "idle cache readback");
  status = buffer.device_free();
  if (status != 0)
    return pipeline_error(status, error, capacity, "idle cache device free");
  // Retained host bytes must upload again after the device allocation is gone.
  buffer.set_device_dirty(false);
  buffer.set_host_dirty();
  return 0;
}

Buffer<float> *prepare_local_controls(SourceCache *cache, Buffer<float> *masks,
                                      Buffer<uint8_t> *local_masks,
                                      Buffer<uint8_t> *custom_masks,
                                      Buffer<float> &parameters,
                                      int record_count, int target_width,
                                      int target_height) {
  const int key_values = 7 + record_count * 13;
  std::vector<float> key(static_cast<size_t>(key_values));
  key[0] = static_cast<float>(target_width);
  key[1] = static_cast<float>(target_height);
  key[2] = static_cast<float>(cache->local_mask_generation);
  key[3] = static_cast<float>(cache->custom_mask_generation);
  key[4] = static_cast<float>(cache->local_curve_generation);
  key[5] = static_cast<float>(cache->local_hsl_generation);
  key[6] = static_cast<float>(cache->local_controls_generation == UINT64_MAX ? 0 : 1);
  for (int i = 0; i < key_values - 7; ++i)
    key[static_cast<size_t>(i + 7)] = parameters(174 + i);
  if (cache->local_control_key == key)
    return &cache->local_controls;

  if (record_count == 0) {
    cache->local_controls = Buffer<float>::make_interleaved(1, 1, 13);
    cache->local_controls.fill(0.0f);
  } else {
    if (local_masks == nullptr && masks->copy_to_host() != 0)
      throw std::runtime_error("local mask readback failed");
    const int ai_source_width =
        local_masks != nullptr ? local_masks->width() : masks->width();
    const int ai_source_height =
        local_masks != nullptr ? local_masks->height() : masks->height();
    const int custom_source_width =
        custom_masks != nullptr ? custom_masks->width() : 1;
    const int custom_source_height =
        custom_masks != nullptr ? custom_masks->height() : 1;
    const int requested_width = std::clamp(
        target_width, 1, std::max(ai_source_width, custom_source_width));
    const int requested_height = std::clamp(
        target_height, 1, std::max(ai_source_height, custom_source_height));
    constexpr float kMaximumControlEdge = 2048.0f;
    const float control_scale = std::min(
        1.0f, kMaximumControlEdge /
                  static_cast<float>(std::max(requested_width, requested_height)));
    const int width = std::max(
        1, static_cast<int>(std::lround(requested_width * control_scale)));
    const int height = std::max(
        1, static_cast<int>(std::lround(requested_height * control_scale)));
    const int channels =
        local_masks != nullptr ? local_masks->channels() : masks->channels();
    const int stride = std::max(channels / 4, 1);
    cache->local_controls =
        Buffer<float>::make_interleaved(width, height, 13);
    for (int y = 0; y < height; ++y) {
      const float source_y = std::clamp(
          (static_cast<float>(y) + 0.5f) * ai_source_height / height - 0.5f,
          0.0f, static_cast<float>(ai_source_height - 1));
      const int source_y0 = static_cast<int>(std::floor(source_y));
      const int source_y1 = std::min(source_y0 + 1, ai_source_height - 1);
      const float ty = source_y - source_y0;
      for (int x = 0; x < width; ++x) {
        const float source_x = std::clamp(
            (static_cast<float>(x) + 0.5f) * ai_source_width / width - 0.5f,
            0.0f, static_cast<float>(ai_source_width - 1));
        const int source_x0 = static_cast<int>(std::floor(source_x));
        const int source_x1 = std::min(source_x0 + 1, ai_source_width - 1);
        const float tx = source_x - source_x0;
        float values[12] = {};
        float weight = 0.0f;
        auto sample = [&](int channel) {
          if (channel < 0 || channel >= channels)
            return 0.0f;
          auto value = [&](int sx, int sy) {
            return local_masks != nullptr
                       ? static_cast<float>((*local_masks)(sx, sy, channel)) /
                             255.0f
                       : std::clamp((*masks)(sx, sy, channel), 0.0f, 1.0f);
          };
          const float top = value(source_x0, source_y0) * (1.0f - tx) +
                            value(source_x1, source_y0) * tx;
          const float bottom = value(source_x0, source_y1) * (1.0f - tx) +
                               value(source_x1, source_y1) * tx;
          return top * (1.0f - ty) + bottom * ty;
        };
        auto custom_sample = [&](int channel) {
          if (custom_masks == nullptr || channel < 0 || channel >= custom_masks->channels())
            return 0.0f;
          const float cx = std::clamp((static_cast<float>(x) + 0.5f) * custom_masks->width() / width - 0.5f,
                                      0.0f, static_cast<float>(custom_masks->width() - 1));
          const float cy = std::clamp((static_cast<float>(y) + 0.5f) * custom_masks->height() / height - 0.5f,
                                      0.0f, static_cast<float>(custom_masks->height() - 1));
          const int x0 = static_cast<int>(std::floor(cx));
          const int y0 = static_cast<int>(std::floor(cy));
          const int x1 = std::min(x0 + 1, custom_masks->width() - 1);
          const int y1 = std::min(y0 + 1, custom_masks->height() - 1);
          const float tx = cx - x0;
          const float ty = cy - y0;
          auto value = [&](int sx, int sy) { return static_cast<float>((*custom_masks)(sx, sy, channel)) / 255.0f; };
          const float top = value(x0, y0) * (1.0f - tx) + value(x1, y0) * tx;
          const float bottom = value(x0, y1) * (1.0f - tx) + value(x1, y1) * tx;
          return top * (1.0f - ty) + bottom * ty;
        };
        float whole_union = 0.0f;
        for (int person = 0; person < 4; ++person)
          whole_union = std::max(whole_union, sample(person * stride));
        for (int record = 0; record < record_count; ++record) {
          const int base = 175 + record * 13;
          const int packed = static_cast<int>(std::lround(parameters(base)));
          const int mask = packed / 32;
          const int semantic = std::clamp(packed % 32, 0, kLocalAdjustmentSemantics - 1);
          float coverage = 0.0f;
          if (mask == 1) {
            for (int person = 0; person < 4; ++person)
              coverage = std::max(coverage,
                                  sample(person * stride + semantic));
          } else if (mask == 2 && semantic == 0) {
            coverage = local_masks != nullptr && channels >= kLocalToneChannels
                           ? sample(11)
                           : 1.0f - whole_union;
          } else if (mask >= 3 && mask <= 6) {
            coverage = sample((mask - 3) * stride + semantic);
          } else if (mask >= 7 && mask <= 14 && semantic == 0) {
            coverage = custom_sample(mask - 7);
          }
          coverage = std::clamp(coverage, 0.0f, 1.0f);
          weight += coverage;
          for (int control = 0; control < 12; ++control)
            values[control] += parameters(base + 1 + control) * coverage;
        }
        const float denominator = std::max(1.0f, weight);
        for (int control = 0; control < 12; ++control)
          cache->local_controls(x, y, control) = values[control] / denominator;
        cache->local_controls(x, y, 12) = std::min(weight, 1.0f);
      }
    }
  }
  cache->local_controls.set_host_dirty();
  cache->local_control_key = std::move(key);
  cache->local_controls_generation = cache->local_mask_generation;
  return &cache->local_controls;
}

constexpr size_t kInpaintHeaderBytes = 552;
constexpr size_t kInpaintDescriptorOffset = 40;
constexpr uint32_t kInpaintMaximumPatches = 16;
constexpr uint32_t kInpaintPatchWords = 8;
constexpr uint32_t kManualRepairPatchTag = 0x4d414e55u;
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

extern "C" int pm_u3_source_cache_trim_device(void *handle, char *error,
                                               size_t capacity) {
  auto *cache = static_cast<SourceCache *>(handle);
  if (cache == nullptr) {
    set_error(error, capacity, "idle cache reclamation requires a source cache");
    return 1;
  }
  try {
    cache->clear_prepared();
    // LightCraft b70ae174 crates/gpu/src/lib.rs::trim_pool(0) releases the shared
    // source; ctx.rs::Gpu::trim(0) releases unused buffers. Preserve CPU tensors.
    int status = halide_reuse_device_allocations(nullptr, false);
    if (status != 0)
      return pipeline_error(status, error, capacity, "idle allocation pool release");
    auto trim = [&](auto &buffer) {
      return trim_device_buffer(buffer, error, capacity);
    };
    for (auto *buffer : {&cache->linear, &cache->cleaned, &cache->blended,
                         &cache->blended_guide, &cache->blended_statistics,
                         &cache->detail_guide, &cache->analysis,
                         &cache->tone_statistics, &cache->warp,
                         &cache->local_controls}) {
      if ((status = trim(*buffer)) != 0)
        return status;
    }
    for (auto &buffer : cache->mips)
      if ((status = trim(buffer)) != 0)
        return status;
    for (auto &buffer : cache->blended_mips)
      if ((status = trim(buffer)) != 0)
        return status;
    for (auto &entry : cache->mask_sidecars)
      if ((status = trim(entry.second)) != 0)
        return status;
    for (auto &entry : cache->byte_sidecars)
      if ((status = trim(entry.second)) != 0)
        return status;
    for (auto &entry : cache->float_sidecars)
      if ((status = trim(entry.second)) != 0)
        return status;
    if ((status = trim(cache->local_masks)) != 0 ||
        (status = trim(cache->custom_masks)) != 0)
      return status;
    if (cache->inpaint) {
      if ((status = trim(cache->inpaint->atlas)) != 0 ||
          (status = trim(cache->inpaint->patches)) != 0 ||
          (status = trim(cache->inpaint->lookup)) != 0)
        return status;
    }
    cache->preview_output_pin.reset();
    cache->preview_output = Buffer<uint32_t>();
    if (cache->defaults_ready) {
      for (auto *buffer : {&cache->default_face_mask, &cache->default_inpaint_atlas,
                           &cache->default_inpaint_lookup, &cache->default_local_masks,
                           &cache->default_custom_masks, &cache->default_prepared}) {
        if ((status = trim(*buffer)) != 0)
          return status;
      }
      if ((status = trim(cache->default_inpaint_metadata)) != 0)
        return status;
      for (auto *buffer : {&cache->default_masks, &cache->default_curves,
                           &cache->default_local_curve, &cache->default_local_hsl,
                           &cache->default_color_editor, &cache->tone_parameters}) {
        if ((status = trim(*buffer)) != 0)
          return status;
      }
    }
    return 0;
  } catch (const std::exception &exception) {
    set_error(error, capacity, exception.what());
    return 3;
  } catch (...) {
    set_error(error, capacity, "unknown idle cache reclamation failure");
    return 3;
  }
}

extern "C" int pm_source_install_cleaned(void *handle,halide_buffer_t *buffer,char *error,size_t capacity) {
  auto *cache=static_cast<SourceCache *>(handle);
  try {
    if (!cache || !buffer) throw std::runtime_error("invalid cleaned base");
    Buffer<float> input(*buffer);
    if (input.width()!=cache->linear.width() || input.height()!=cache->linear.height() || input.channels()!=4)
      throw std::runtime_error("denoise oriented crop differs from developed original");
    auto replacement=input.copy();cache->invalidate_prepared();cache->cleaned=std::move(replacement);cache->blended_amount=-1.0f;return 0;
  } catch (const std::exception &e) {set_error(error,capacity,e.what());return 1;}
}

static void prepare_denoise_blend(SourceCache *cache,float amount) {
  if (!std::isfinite(amount) || amount<0 || amount>1) throw std::runtime_error("denoise amount must be in [0,1]");
  if (amount==0 || amount==cache->blended_amount) return;
  if (cache->cleaned.dimensions()!=3) throw std::runtime_error("denoise requested without an accepted cleaned base");
  auto check=[](int status) {if (status) throw std::runtime_error("denoise blend cache AOT failed");};
  auto linear=Buffer<float>::make_interleaved(cache->linear.width(),cache->linear.height(),4);
  check(pm_denoise_blend(cache->linear.raw_buffer(),cache->cleaned.raw_buffer(),amount,linear.raw_buffer()));
  std::vector<Buffer<float>> mips;mips.reserve(14);Buffer<float> *previous=&linear;
  while (previous->width()>1 || previous->height()>1) {
    mips.push_back(Buffer<float>::make_interleaved(std::max(1,(previous->width()+1)/2),std::max(1,(previous->height()+1)/2),4));
    check(pm_u3_source_mip(previous->raw_buffer(),mips.back().raw_buffer()));previous=&mips.back();
  }
  Buffer<float> *small=&linear;
  for (auto &mip:mips) {if (small->width()<=512 && small->height()<=512) break;small=&mip;}
  auto guide=Buffer<float>::make_interleaved(small->width(),small->height(),2);
  check(pm_u6_detail_guide(small->raw_buffer(),guide.raw_buffer()));
  auto analysis=Buffer<float>::make_interleaved(std::min(64,linear.width()),std::min(64,linear.height()),3);
  check(pm_u3_source_analysis(linear.raw_buffer(),analysis.raw_buffer()));
  Buffer<float> statistics(3);check(pm_u8_tone_statistics(analysis.raw_buffer(),statistics.raw_buffer()));check(statistics.copy_to_host());
  cache->blended=std::move(linear);cache->blended_mips=std::move(mips);
  cache->blended_guide=std::move(guide);cache->blended_statistics=std::move(statistics);cache->blended_amount=amount;
}

extern "C" int pm_remove_evaluate(void *handle, const float *points,
    uint32_t count, uint32_t mode, const uint32_t *rect, const float *params,
    uint8_t *rgba, size_t rgba_len, float *scores, char *error, size_t capacity) {
  auto *cache = static_cast<SourceCache *>(handle);
  if (!cache || !points || !rect || !params || count == 0 || count > 1024 || mode > 4 ||
      (mode >= 3 && (count != 1 || scores)) ||
      !valid_inpaint_rect(rect[0],rect[1],rect[2],rect[3],cache->linear.width(),cache->linear.height(),1024)) {
    set_error(error,capacity,"invalid Remove arguments"); return 1;
  }
  for (size_t i=0;i<11;++i) if (!std::isfinite(params[i])) {
    set_error(error,capacity,"non-finite Remove parameters"); return 1;
  }
  if (params[0]<1 || params[0]>64 || params[1]<0 || params[1]>1 || params[2]<0 || params[2]>1 ||
      std::abs(params[3])>cache->linear.width() || std::abs(params[4])>cache->linear.height() ||
      params[5]<1 || params[5]>64 || params[6]<0 || params[6]>1 || params[7]<0 || params[7]>1 ||
      (params[8]!=0 && params[8]!=1) || std::abs(params[9])>1 || std::abs(params[10])>1) {
    set_error(error,capacity,"Remove parameters exceed bounds"); return 1;
  }
  for (uint32_t i=0;i<count;++i) if (!std::isfinite(points[2*i]) || !std::isfinite(points[2*i+1]) ||
      points[2*i]<0.5f || points[2*i+1]<0.5f || points[2*i]>cache->linear.width()-0.5f || points[2*i+1]>cache->linear.height()-0.5f) {
    set_error(error,capacity,"Remove points exceed source"); return 1;
  }
  if ((!scores && (!rgba || rgba_len != uint64_t(rect[2])*rect[3]*4)) || (scores && rgba)) {
    set_error(error,capacity,"Remove output length mismatch"); return 1;
  }
  try {
    Buffer<uint8_t> empty_atlas=Buffer<uint8_t>::make_interleaved(1,1,4); empty_atlas.fill(0);
    Buffer<uint32_t> empty_rects(8,16); empty_rects.fill(0);
    Buffer<uint8_t> empty_lookup(1,1); empty_lookup.fill(0);
    auto *atlas=cache->inpaint ? &cache->inpaint->atlas : &empty_atlas;
    auto *rects=cache->inpaint ? &cache->inpaint->patches : &empty_rects;
    auto *lookup=cache->inpaint ? &cache->inpaint->lookup : &empty_lookup;
    int status;
    if (scores) {
      Buffer<float> output(scores,48);
      status=pm_remove_scores(cache->linear.raw_buffer(),atlas->raw_buffer(),rects->raw_buffer(),lookup->raw_buffer(),points[0],points[1],params[0],output.raw_buffer());
      if (status==0) status=output.copy_to_host();
    } else {
      Buffer<float> pts(count,2);
      for (uint32_t i=0;i<count;++i) { pts(i,0)=points[2*i]; pts(i,1)=points[2*i+1]; }
      pts.set_host_dirty();
      auto output=Buffer<uint8_t>::make_interleaved(rgba,rect[2],rect[3],4);
      if (mode >= 3) {
        status=pm_remove_eye(cache->linear.raw_buffer(),atlas->raw_buffer(),rects->raw_buffer(),lookup->raw_buffer(),
            rect[0],rect[1],mode==4,points[0],points[1],params[0],params[5],params[6],params[7],params[2],
            int32_t(params[8]),params[9],params[10],output.raw_buffer());
      } else {
        status=pm_remove_patch(cache->linear.raw_buffer(),atlas->raw_buffer(),rects->raw_buffer(),lookup->raw_buffer(),pts.raw_buffer(),count,mode,rect[0],rect[1],params[0],params[1],params[2],params[3],params[4],output.raw_buffer());
      }
      if (status==0) status=output.copy_to_host();
    }
    return pipeline_error(status,error,capacity,"Remove AOT");
  } catch (const std::exception &e) { set_error(error,capacity,e.what()); return 3; }
  catch (...) { set_error(error,capacity,"unknown Remove failure"); return 3; }
}

extern "C" int pm_remove_source_cache_preview(void *handle, uint32_t x,
    uint32_t y, uint32_t width, uint32_t height, uint8_t *rgba, size_t byte_len,
    char *error, size_t capacity) {
  auto *cache=static_cast<SourceCache *>(handle);
  if (!cache || !rgba || width>4096 || height>8192 || uint64_t(width)*height>25165824 ||
      byte_len!=uint64_t(width)*height*4 ||
      !valid_inpaint_rect(x,y,width,height,cache->linear.width(),cache->linear.height(),8192)) {
    set_error(error,capacity,"invalid repaired source ROI"); return 1;
  }
  try {
    Buffer<uint8_t> empty_atlas=Buffer<uint8_t>::make_interleaved(1,1,4); empty_atlas.fill(0);
    Buffer<uint32_t> empty_rects(8,16); empty_rects.fill(0);
    Buffer<uint8_t> empty_lookup(1,1); empty_lookup.fill(0);
    auto *atlas=cache->inpaint ? &cache->inpaint->atlas : &empty_atlas;
    auto *rects=cache->inpaint ? &cache->inpaint->patches : &empty_rects;
    auto *lookup=cache->inpaint ? &cache->inpaint->lookup : &empty_lookup;
    auto output=Buffer<uint8_t>::make_interleaved(rgba,width,height,4);
    int status=pm_remove_preview(cache->linear.raw_buffer(),atlas->raw_buffer(),
        rects->raw_buffer(),lookup->raw_buffer(),x,y,output.raw_buffer());
    if (status==0) status=output.copy_to_host();
    return pipeline_error(status,error,capacity,"repaired source preview AOT");
  } catch (const std::exception &e) { set_error(error,capacity,e.what()); return 3; }
  catch (...) { set_error(error,capacity,"unknown repaired source failure"); return 3; }
}

extern "C" int pm_remove_diagnostics(void *handle, const uint8_t *input,
    uint32_t width, uint32_t height, uint32_t sensitivity, uint8_t *rgba,
    size_t byte_len, char *error, size_t capacity) {
  auto *cache=static_cast<SourceCache *>(handle);
  if (!cache || !rgba || !width || !height || width>2048 || height>2048 ||
      (!input && (width>1024 || height>1024)) || sensitivity>100 ||
      byte_len!=uint64_t(width)*height*4) {
    set_error(error,capacity,"invalid Remove diagnostic arguments"); return 1;
  }
  try {
    auto output=Buffer<uint8_t>::make_interleaved(rgba,width,height,4);
    int status;
    if (input) {
      auto frame=Buffer<uint8_t>::make_interleaved(const_cast<uint8_t *>(input),width,height,4);
      frame.set_host_dirty();
      status=pm_remove_visualize(frame.raw_buffer(),sensitivity,output.raw_buffer());
    } else {
      Buffer<uint8_t> empty_atlas=Buffer<uint8_t>::make_interleaved(1,1,4); empty_atlas.fill(0);
      Buffer<uint32_t> empty_rects(8,16); empty_rects.fill(0);
      Buffer<uint8_t> empty_lookup(1,1); empty_lookup.fill(0);
      auto *atlas=cache->inpaint ? &cache->inpaint->atlas : &empty_atlas;
      auto *rects=cache->inpaint ? &cache->inpaint->patches : &empty_rects;
      auto *lookup=cache->inpaint ? &cache->inpaint->lookup : &empty_lookup;
      status=pm_remove_dust(cache->linear.raw_buffer(),atlas->raw_buffer(),rects->raw_buffer(),
          lookup->raw_buffer(),width,height,sensitivity,output.raw_buffer());
    }
    if (status==0) status=output.copy_to_host();
    return pipeline_error(status,error,capacity,"Remove diagnostics AOT");
  } catch (const std::exception &e) { set_error(error,capacity,e.what()); return 3; }
  catch (...) { set_error(error,capacity,"unknown Remove diagnostic failure"); return 3; }
}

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
    cache->invalidate_prepared();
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
    cache->invalidate_prepared();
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
  const uint64_t expected=uint64_t(width)*height*4;
  if (cache == nullptr || bytes == nullptr || channels != 4 || width < 256 ||
      width > 2048 || height == 0 || height > 2048 || source_revision == 0 ||
      expected != byte_len || byte_len < kInpaintHeaderBytes ||
      std::memcmp(bytes, kInpaintMagic, sizeof(kInpaintMagic)) != 0 ||
      read_u32_le(bytes, 8) != 2 ||
      read_u32_le(bytes, 12) != kInpaintHeaderBytes) {
    set_error(error, error_capacity, "invalid U6 inpaint bundle header");
    return 22;
  }
  try {
    const uint32_t source_width = read_u32_le(bytes, 16);
    const uint32_t source_height = read_u32_le(bytes, 20);
    const uint32_t patch_count = read_u32_le(bytes, 24);
    const uint32_t manual_flags=read_u32_le(bytes,28);
    const uint64_t bundle_source_revision = read_u64_le(bytes, 32);
    if (source_width != static_cast<uint32_t>(cache->linear.width()) ||
        source_height != static_cast<uint32_t>(cache->linear.height()) ||
        bundle_source_revision != source_revision ||
        patch_count > kInpaintMaximumPatches || manual_flags>0xffffu || (manual_flags>>patch_count)!=0) {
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
      for (uint32_t word = 0; word < 6; ++word)
        replacement->patches(static_cast<int>(word), static_cast<int>(patch)) = words[word];
      replacement->patches(6, static_cast<int>(patch)) =
          (manual_flags & (1u << patch)) != 0 ? kManualRepairPatchTag : 0;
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
    cache->invalidate_prepared();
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
  if (cache == nullptr || values == nullptr || value_count == 0 || slot >= 11) {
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
    cache->invalidate_prepared();
    cache->float_sidecars[slot] = std::move(replacement);
    if (slot == 5)
      ++cache->local_curve_generation;
    if (slot == 6)
      ++cache->local_hsl_generation;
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
    const int field_width = std::max(1, (cache->linear.width() + 3) / 4);
    const int field_height = std::max(1, (cache->linear.height() + 3) / 4);
    Buffer<float> replacement =
        Buffer<float>::make_interleaved(field_width, field_height, 2);
    int status = pm_u4_warp_build(anchor_buffer.raw_buffer(), anchor_count,
                                  cache->linear.width(), cache->linear.height(),
                                  replacement.raw_buffer());
    if (status != 0)
      return pipeline_error(status, error, error_capacity, "warp build");
    cache->invalidate_prepared();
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
      slot >= 8 ||
      (channels != 1 && channels != 20 && channels != 48 &&
       channels != kLocalToneChannels) ||
      pixels > 100000000ULL) {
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
    cache->invalidate_prepared();
    if (slot == 3 && channels == kLocalToneChannels) {
      // Keep the source-resolution semantic bank compact on the host. Turning
      // 68 U8 channels into float here would inflate a 33MP bank from 2.23GB
      // to 7.86GB before any adjustment is rendered.
      cache->local_masks = std::move(input);
      cache->has_local_masks = true;
    } else {
      const int out_channels = channels == 1 ? 20 : static_cast<int>(channels);
      Buffer<float> replacement = Buffer<float>::make_interleaved(
          static_cast<int>(width), static_cast<int>(height), out_channels);
      int status = pm_u4_mask_cache(input.raw_buffer(), replacement.raw_buffer());
      if (status != 0)
        return pipeline_error(status, error, error_capacity, "mask cache");
      if (slot == 3) {
        cache->local_masks = Buffer<uint8_t>();
        cache->has_local_masks = false;
      }
      cache->mask_sidecars[slot] = std::move(replacement);
    }
    ++cache->local_mask_generation;
    return 0;
  } catch (const std::exception &exception) {
    set_error(error, error_capacity, exception.what());
    return 13;
  }
}

extern "C" int pm_u4_source_cache_load_custom_mask(
    void *opaque_handle, const uint8_t *bytes, size_t byte_len, uint32_t width,
    uint32_t height, uint32_t channels, char *error, size_t error_capacity) {
  auto *cache = static_cast<SourceCache *>(opaque_handle);
  const uint64_t pixels = static_cast<uint64_t>(width) * height;
  if (cache == nullptr || bytes == nullptr || width == 0 || height == 0 ||
      channels == 0 || channels > 8 || byte_len != pixels * channels ||
      pixels > 100000000ULL) {
    set_error(error, error_capacity, "invalid custom-mask sidecar arguments");
    return 24;
  }
  try {
    auto replacement = Buffer<uint8_t>::make_interleaved(
        static_cast<int>(width), static_cast<int>(height), 8);
    for (uint64_t pixel = 0; pixel < pixels; ++pixel) {
      std::memcpy(replacement.data() + pixel * 8, bytes + pixel * channels, channels);
      std::memset(replacement.data() + pixel * 8 + channels, 0, 8 - channels);
    }
    replacement.set_host_dirty();
    cache->invalidate_prepared();
    cache->custom_masks = std::move(replacement);
    cache->has_custom_masks = true;
    ++cache->custom_mask_generation;
    return 0;
  } catch (const std::exception &exception) {
    set_error(error, error_capacity, exception.what());
    return 25;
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
      static_cast<uint64_t>(width) * height > 25165824 || halo > 192 ||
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
  const bool hdr=parameters!=nullptr && parameter_count==1792 && parameters[1741]==1.0f;
  const uint64_t expected=uint64_t(width)*height*(hdr?16:4);
  if (cache == nullptr || parameters == nullptr ||
      parameter_count != 1792 ||
      (purpose != 0 && purpose != 1) || (hdr && (purpose!=1 || width>1024 || height>1024 || parameters[1733]!=1.0f)) || rgba8 == nullptr || width == 0 ||
      height == 0 || expected != byte_len || width > 4096 || height > 8192 ||
      static_cast<uint64_t>(width) * height > 25165824 || halo > 192 ||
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

    cache->ensure_defaults();

    Buffer<uint8_t> *face_mask = &cache->default_face_mask;
    auto cached_face_mask = cache->byte_sidecars.find(0);
    if (cached_face_mask != cache->byte_sidecars.end())
      face_mask = &cached_face_mask->second;

    Buffer<uint8_t> *inpaint_atlas = &cache->default_inpaint_atlas;
    Buffer<uint8_t> *inpaint_lookup = &cache->default_inpaint_lookup;
    Buffer<uint32_t> *inpaint_metadata = &cache->default_inpaint_metadata;
    if (cache->inpaint != nullptr) {
      inpaint_atlas = &cache->inpaint->atlas;
      inpaint_lookup = &cache->inpaint->lookup;
      inpaint_metadata = &cache->inpaint->patches;
    }

    Buffer<float> *masks = &cache->default_masks;
    auto subject = cache->mask_sidecars.find(3);
    if (subject == cache->mask_sidecars.end())
      subject = cache->mask_sidecars.find(1);
    Buffer<uint8_t> *local_masks =
        cache->has_local_masks ? &cache->local_masks : &cache->default_local_masks;
    if (!cache->has_local_masks && subject != cache->mask_sidecars.end())
      masks = &subject->second;
    Buffer<uint8_t> *custom_masks =
        cache->has_custom_masks ? &cache->custom_masks : &cache->default_custom_masks;

    Buffer<float> *curve_buffer = &cache->default_curves;
    int curve_samples = 2;
    auto curve = cache->float_sidecars.find(3);
    if (curve != cache->float_sidecars.end()) {
      curve_buffer = &curve->second;
      curve_samples = curve_buffer->width() / 4;
    }
    Buffer<float> *local_curve_buffer = &cache->default_local_curve;
    auto local_curve = cache->float_sidecars.find(5);
    if (local_curve != cache->float_sidecars.end())
      local_curve_buffer = &local_curve->second;
    Buffer<float> *local_hsl_buffer = &cache->default_local_hsl;
    auto local_hsl = cache->float_sidecars.find(6);
    if (local_hsl != cache->float_sidecars.end())
      local_hsl_buffer = &local_hsl->second;

    Buffer<float> *color_buffer = &cache->default_color_editor;
    int color_selection_count = 0;
    auto color = cache->float_sidecars.find(4);
    if (color != cache->float_sidecars.end()) {
      color_buffer = &color->second;
      color_selection_count = color_buffer->width() / 12;
    }

    prepare_denoise_blend(cache,parameters[1732]);
    Buffer<float> *render_guide=&cache->detail_guide,*render_statistics=&cache->tone_statistics;
    if (parameters[1732]>0) {
      level=&cache->blended;
      for (auto &mip:cache->blended_mips) {
        if (level->width()<=int(canvas_width)*2 && level->height()<=int(canvas_height)*2) break;
        level=&mip;
      }
      render_guide=&cache->blended_guide;render_statistics=&cache->blended_statistics;
    }
    int local_adjustment_count = parameter_count > 174
        ? std::clamp(static_cast<int>(std::lround(parameters[174])), 0,
                     kLocalAdjustmentRecords)
        : 0;
    Buffer<float> &tone_parameters = cache->tone_parameters;
    std::memcpy(tone_parameters.data(), parameters, parameter_count * sizeof(float));
    tone_parameters(168)=(*render_statistics)(0);tone_parameters(169)=(*render_statistics)(1);tone_parameters(170)=(*render_statistics)(2);
    if (local_adjustment_count == 0) {
      const float legacy[12] = {parameters[19], parameters[20], parameters[25], parameters[21],
                                parameters[22], parameters[23], parameters[24], parameters[151],
                                parameters[152], parameters[153], parameters[26], parameters[27]};
      const int mask = static_cast<int>(std::lround(parameters[18]));
      const int semantic = static_cast<int>(std::lround(parameters[171]));
      bool active = false;
      for (float value : legacy) active = active || std::abs(value) > 0.000001f;
      if (active && mask >= 1 && mask <= 6 && semantic >= 0 &&
          semantic < kLocalAdjustmentSemantics) {
        local_adjustment_count = 1;
        tone_parameters(174) = 1.0f;
        tone_parameters(175) = static_cast<float>(mask * 32 + semantic);
        for (int control = 0; control < 12; ++control)
          tone_parameters(176 + control) = legacy[control];
      }
    }
    Buffer<uint8_t> *local_control_masks =
        cache->has_local_masks ? &cache->local_masks : nullptr;
    Buffer<uint8_t> *custom_control_masks =
        cache->has_custom_masks ? &cache->custom_masks : nullptr;
    Buffer<float> *local_controls = prepare_local_controls(
        cache, masks, local_control_masks, custom_control_masks, tone_parameters,
        local_adjustment_count, static_cast<int>(canvas_width),
        static_cast<int>(canvas_height));
    tone_parameters.set_host_dirty();
    if (reinterpret_cast<uintptr_t>(rgba8) % alignof(uint32_t) != 0) {
      set_error(error, error_capacity, "U5 RGBA8 readback target is not uint32 aligned");
      return 20;
    }
    // CUDA readback owns its float staging buffer. Publish only the completed
    // byte layout into the sealed mapping after the device copy succeeds.
    const bool reuse_preview_output = (purpose == 0 && !hdr);
    Buffer<> owned_frame;
    halide_buffer_t *output_raw = nullptr;
    if (reuse_preview_output) {
      if (cache->preview_output.width() != static_cast<int>(width) ||
          cache->preview_output.height() != static_cast<int>(height)) {
        cache->preview_output_pin.reset();
        cache->preview_output =
            Buffer<uint32_t>(static_cast<int>(width), static_cast<int>(height));
        cache->preview_output_pin.pin(cache->preview_output.data(), byte_len);
      } else {
        cache->preview_output_pin.pin(cache->preview_output.data(), byte_len);
      }
      output_raw = cache->preview_output.raw_buffer();
    } else {
      owned_frame = hdr
          ? Buffer<>(Buffer<float>::make_interleaved(int(width), int(height), 4))
          : Buffer<>(Buffer<uint32_t>(reinterpret_cast<uint32_t *>(rgba8),
                                      int(width), int(height)));
      output_raw = owned_frame.raw_buffer();
    }
    if (hdr && std::getenv("PM_HALIDE_WORKER_LOG")) std::fprintf(stderr,"[pm-worker] HDR dispatch %ux%u bytes=%zu\n",width,height,byte_len);
    auto active_beauty = [&](int slot) {
      const float value = parameters[slot];
      return std::isfinite(value) && std::abs(value) <= 65504.0f &&
             std::abs(value) > 0.00001f;
    };
    const bool use_pixcake = canvas_width >= 4 && canvas_height >= 4 &&
        (active_beauty(154) || active_beauty(155) || active_beauty(157) ||
         active_beauty(158) || active_beauty(159) || active_beauty(162) ||
         active_beauty(163) || active_beauty(1605) || active_beauty(1606) ||
         active_beauty(1608) || active_beauty(1609) || active_beauty(1742));
    auto render_preview = use_pixcake ? pm_u5_render_pixcake_preview : pm_u5_render_preview;
    auto render_export = use_pixcake ? pm_u5_render_pixcake_export : pm_u5_render_export;
    auto render_hdr = use_pixcake ? pm_u5_render_pixcake_hdr : pm_u5_render_hdr;
    auto invoke = [&](auto render, halide_buffer_t *output, int32_t ox, int32_t oy,
                      auto... prepared) {
      return render(level->raw_buffer(),render_guide->raw_buffer(),
          face_mask->raw_buffer(), inpaint_atlas->raw_buffer(), inpaint_lookup->raw_buffer(),
          inpaint_metadata->raw_buffer(), cache->warp.raw_buffer(), local_controls->raw_buffer(),
          local_masks->raw_buffer(), custom_masks->raw_buffer(), local_curve_buffer->raw_buffer(),
          local_hsl_buffer->raw_buffer(), local_adjustment_count,
          curve_buffer->raw_buffer(), curve_samples,
          color_buffer->raw_buffer(), color_selection_count, tone_parameters.raw_buffer(),
          cache->linear.width(), cache->linear.height(), static_cast<int32_t>(canvas_width),
          static_cast<int32_t>(canvas_height), ox, oy, prepared..., output);
    };
    // shortcut: keep preparation within the source's existing 100MP allocation
    // envelope; qualify larger canvases before extending this bound.
    const bool tiled_portraiture = use_pixcake && purpose == 1 &&
        (width != canvas_width || height != canvas_height) &&
        uint64_t(canvas_width) * canvas_height <= 100000000;
    const bool preview_portraiture = use_pixcake && purpose == 0 && !hdr &&
        uint64_t(canvas_width) * canvas_height <= 25165824;
    const uint32_t geometry[4] = {canvas_width, canvas_height,
        static_cast<uint32_t>(level->width()), static_cast<uint32_t>(level->height())};
    bool prepared_matches = cache->prepared_parameters.size() == parameter_count &&
        cache->prepared_generation == cache->mutation_generation &&
        std::memcmp(cache->prepared_geometry, geometry, sizeof(geometry)) == 0 &&
        std::memcmp(cache->prepared_parameters.data(), parameters,
                    parameter_count * sizeof(float)) == 0;
    if (!prepared_matches || !tiled_portraiture) {
      cache->prepared_portraiture = Buffer<uint8_t>();
      cache->prepared_parameters.clear();
      prepared_matches = false;
    }
    if (tiled_portraiture && !prepared_matches) {
      try {
        auto prepared = Buffer<uint8_t>::make_interleaved(
            static_cast<int>(canvas_width), static_cast<int>(canvas_height), 3);
        // Release preparation scratch before composition, preserving the
        // caller's allocation policy even when preparation throws.
        struct RestoreDeviceReuse {
          bool previous;
          ~RestoreDeviceReuse() { halide_reuse_device_allocations(nullptr, previous); }
        } restore_device_reuse{halide_can_reuse_device_allocations(nullptr)};
        const int pool_status = halide_reuse_device_allocations(nullptr, false);
        const int prepare_status = pool_status == 0
            ? invoke(pm_u5_prepare_portraiture, prepared.raw_buffer(), 0, 0) : pool_status;
        if (prepare_status == 0 && prepared.device_sync() == 0) {
          // Commit the key only after preparation succeeds. No previous RGB
          // allocation survives into preparation or a changed-parameter tile.
          cache->prepared_parameters.assign(parameters, parameters + parameter_count);
          std::memcpy(cache->prepared_geometry, geometry, sizeof(geometry));
          cache->prepared_generation = cache->mutation_generation;
          cache->prepared_portraiture = std::move(prepared);
          prepared_matches = true;
        }
        if (std::getenv("PM_HALIDE_WORKER_LOG"))
          std::fprintf(stderr, "[pm-worker] Portraiture prepare %ux%u status=%d cached=%d\n",
                       canvas_width, canvas_height, prepare_status, prepared_matches);
      } catch (const std::exception &exception) {
        cache->prepared_portraiture = Buffer<uint8_t>();
        cache->prepared_parameters.clear();
        if (std::getenv("PM_HALIDE_WORKER_LOG"))
          std::fprintf(stderr, "[pm-worker] Portraiture preparation fallback: %s\n", exception.what());
      }
    }

    // GPU-resident preview stage cache (LRU capacity 2):
    // When beauty is active in preview mode, reuse the prepared beauty GPU buffer
    // across all downstream color/tone/curve/HSL/grading/vignette/grain/makeup edits.
    Buffer<uint8_t> *preview_prepared_buf = nullptr;
    if (preview_portraiture) {
      static constexpr int kUpstreamSlots[] = {
          145, 147, 150, 153, 154, 155, 156, 157, 158, 159, 162, 163, 169,
          1605, 1606, 1727, 1728, 1729, 1730, 1732, 1742, 1749, 1752, 1753,
          1754, 1770, 1771, 1772, 1773, 1774, 1775, 1776};
      PreviewPreparedKey key;
      std::memcpy(key.geometry, geometry, sizeof(geometry));
      key.mutation_generation = cache->mutation_generation;
      key.local_mask_generation = cache->local_mask_generation;
      key.custom_mask_generation = cache->custom_mask_generation;
      key.local_controls_generation = cache->local_controls_generation;
      key.local_control_key = cache->local_control_key;
      key.upstream_params.reserve(sizeof(kUpstreamSlots) / sizeof(kUpstreamSlots[0]));
      for (int slot : kUpstreamSlots) {
        key.upstream_params.push_back(tone_parameters(slot));
      }
      for (size_t i = 0; i < cache->preview_prepared_entries.size(); ++i) {
        if (cache->preview_prepared_entries[i].key == key) {
          if (i + 1 < cache->preview_prepared_entries.size()) {
            auto hit = std::move(cache->preview_prepared_entries[i]);
            cache->preview_prepared_entries.erase(
                cache->preview_prepared_entries.begin() + static_cast<ptrdiff_t>(i));
            cache->preview_prepared_entries.push_back(std::move(hit));
          }
          preview_prepared_buf = &cache->preview_prepared_entries.back().prepared;
          break;
        }
      }
      if (preview_prepared_buf == nullptr) {
        try {
          auto prepared = Buffer<uint8_t>::make_interleaved(
              static_cast<int>(canvas_width), static_cast<int>(canvas_height), 3);
          const int prepare_status =
              invoke(pm_u5_prepare_portraiture, prepared.raw_buffer(), 0, 0);
          if (prepare_status == 0) {
            while (cache->preview_prepared_entries.size() >= 2) {
              cache->preview_prepared_entries.erase(
                  cache->preview_prepared_entries.begin());
            }
            cache->preview_prepared_entries.push_back(
                PreviewPreparedEntry{std::move(key), std::move(prepared)});
            preview_prepared_buf = &cache->preview_prepared_entries.back().prepared;
          }
          if (std::getenv("PM_HALIDE_WORKER_LOG"))
            std::fprintf(stderr,
                         "[pm-worker] Preview portraiture stage cache MISS %ux%u status=%d\n",
                         canvas_width, canvas_height, prepare_status);
        } catch (...) {
          preview_prepared_buf = nullptr;
        }
      } else if (std::getenv("PM_HALIDE_WORKER_LOG")) {
        std::fprintf(stderr, "[pm-worker] Preview portraiture stage cache HIT %ux%u\n",
                     canvas_width, canvas_height);
      }
    }

    const bool fast_no_beauty_preview =
        (purpose == 0 && !hdr && !use_pixcake && canvas_width >= 4 && canvas_height >= 4);
    int status = prepared_matches
        ? invoke(hdr ? pm_u5_render_prepared_hdr : pm_u5_render_prepared_export,
                 output_raw, origin_x, origin_y, cache->prepared_portraiture.raw_buffer())
        : (preview_prepared_buf != nullptr
               ? invoke(pm_u5_render_prepared_export, output_raw, origin_x, origin_y,
                        preview_prepared_buf->raw_buffer())
               : (fast_no_beauty_preview
                      ? invoke(pm_u5_render_prepared_export, output_raw, origin_x, origin_y,
                               cache->default_prepared.raw_buffer())
                      : invoke(purpose == 0 ? render_preview : (hdr ? render_hdr : render_export),
                               output_raw, origin_x, origin_y)));
    if (hdr && std::getenv("PM_HALIDE_WORKER_LOG")) std::fprintf(stderr,"[pm-worker] HDR AOT status=%d\n",status);
    if (status != 0)
      return pipeline_error(status, error, error_capacity, "U5 render");
    status = reuse_preview_output ? cache->preview_output.copy_to_host()
                                  : owned_frame.copy_to_host();
    if (hdr && std::getenv("PM_HALIDE_WORKER_LOG")) std::fprintf(stderr,"[pm-worker] HDR readback status=%d\n",status);
    if (status != 0)
      return pipeline_error(status, error, error_capacity, "U5 readback");
    if (reuse_preview_output) {
      std::memcpy(rgba8, cache->preview_output.data(), byte_len);
    } else if (hdr) {
      std::memcpy(rgba8, owned_frame.data(), byte_len);
    }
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

#include "custom_mask_bridge.h"
