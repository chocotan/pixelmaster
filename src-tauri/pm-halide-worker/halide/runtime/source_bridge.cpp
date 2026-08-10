#include "HalideBuffer.h"
#include "pm_u3_source_analysis.h"
#include "pm_u3_source_build.h"
#include "pm_u3_source_mip.h"
#include "pm_u3_source_preview.h"
#include "pm_u3_source_preview_affine.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

using Halide::Runtime::Buffer;

namespace {

struct SourceCache {
    Buffer<float> linear;
    std::vector<Buffer<float>> mips;
    Buffer<float> analysis;
};

void set_error(char *error, size_t capacity, const char *message) {
    if (error != nullptr && capacity != 0) std::snprintf(error, capacity, "%s", message);
}

int pipeline_error(int status, char *error, size_t capacity, const char *name) {
    if (status == 0) return 0;
    if (error != nullptr && capacity != 0) {
        std::snprintf(error, capacity, "%s returned Halide error %d", name, status);
    }
    return status;
}

}  // namespace

extern "C" int pm_u3_source_cache_create(const uint8_t *rgba_f16, size_t byte_len,
                                           uint32_t width, uint32_t height, int32_t encoding,
                                           void **out_handle, char *error,
                                           size_t error_capacity) {
    if (rgba_f16 == nullptr || out_handle == nullptr || width == 0 || height == 0 ||
        (encoding != 0 && encoding != 1)) {
        set_error(error, error_capacity, "invalid U3 source-cache arguments");
        return 1;
    }
    const uint64_t expected = static_cast<uint64_t>(width) * height * 4 * sizeof(uint16_t);
    if (expected != byte_len || width > 16384 || height > 16384 ||
        static_cast<uint64_t>(width) * height > 100000000) {
        set_error(error, error_capacity, "U3 source mapping violates its extent or byte contract");
        return 2;
    }
    try {
        auto cache = std::make_unique<SourceCache>();
        auto source_bits = Buffer<uint16_t>::make_interleaved(static_cast<int>(width),
                                                               static_cast<int>(height), 4);
        std::memcpy(source_bits.data(), rgba_f16, byte_len);
        source_bits.set_host_dirty();
        cache->linear = Buffer<float>::make_interleaved(static_cast<int>(width),
                                                         static_cast<int>(height), 4);
        int status = pm_u3_source_build(source_bits.raw_buffer(), encoding,
                                        cache->linear.raw_buffer());
        if (status != 0) return pipeline_error(status, error, error_capacity, "source build");

        cache->mips.reserve(14);
        int mip_width = static_cast<int>(width);
        int mip_height = static_cast<int>(height);
        Buffer<float> *previous = &cache->linear;
        while ((mip_width > 1 || mip_height > 1) && cache->mips.size() < 14) {
            mip_width = std::max(1, (mip_width + 1) / 2);
            mip_height = std::max(1, (mip_height + 1) / 2);
            cache->mips.push_back(Buffer<float>::make_interleaved(mip_width, mip_height, 4));
            status = pm_u3_source_mip(previous->raw_buffer(), cache->mips.back().raw_buffer());
            if (status != 0) return pipeline_error(status, error, error_capacity, "source mip");
            previous = &cache->mips.back();
        }
        const int analysis_width = std::min<int>(64, width);
        const int analysis_height = std::min<int>(64, height);
        cache->analysis = Buffer<float>::make_interleaved(analysis_width, analysis_height, 3);
        status = pm_u3_source_analysis(cache->linear.raw_buffer(), cache->analysis.raw_buffer());
        if (status != 0) return pipeline_error(status, error, error_capacity, "source analysis");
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

extern "C" int pm_u3_source_cache_rebuild_analysis(void *opaque_handle, char *error,
                                                     size_t error_capacity) {
    auto *cache = static_cast<SourceCache *>(opaque_handle);
    if (cache == nullptr) {
        set_error(error, error_capacity, "source-analysis rebuild has no active cache");
        return 6;
    }
    try {
        Buffer<float> replacement = Buffer<float>::make_interleaved(
            std::min(64, cache->linear.width()), std::min(64, cache->linear.height()), 3);
        int status = pm_u3_source_analysis(cache->linear.raw_buffer(), replacement.raw_buffer());
        if (status != 0) return pipeline_error(status, error, error_capacity, "source analysis");
        cache->analysis = std::move(replacement);
        return 0;
    } catch (const std::exception &exception) {
        set_error(error, error_capacity, exception.what());
        return 7;
    }
}

extern "C" int pm_u3_source_cache_render(void *opaque_handle, uint32_t width,
                                           uint32_t height, uint8_t *rgba8,
                                           size_t byte_len, char *error,
                                           size_t error_capacity) {
    auto *cache = static_cast<SourceCache *>(opaque_handle);
    const uint64_t expected = static_cast<uint64_t>(width) * height * 4;
    if (cache == nullptr || rgba8 == nullptr || width == 0 || height == 0 || expected != byte_len ||
        width > 4096 || height > 8192 || static_cast<uint64_t>(width) * height > 25165824) {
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
        if (status != 0) return pipeline_error(status, error, error_capacity, "source preview");
        status = frame.copy_to_host();
        if (status != 0) {
            return pipeline_error(status, error, error_capacity, "source preview readback");
        }
        std::memcpy(rgba8, frame.data(), byte_len);
        return 0;
    } catch (const std::exception &exception) {
        set_error(error, error_capacity, exception.what());
        return 5;
    }
}

extern "C" int pm_u3_source_cache_render_affine(
    void *opaque_handle, uint32_t width, uint32_t height,
    const float *source_from_output, uint8_t *rgba8, size_t byte_len,
    char *error, size_t error_capacity) {
    auto *cache = static_cast<SourceCache *>(opaque_handle);
    const uint64_t expected = static_cast<uint64_t>(width) * height * 4;
    if (cache == nullptr || source_from_output == nullptr || rgba8 == nullptr ||
        width == 0 || height == 0 || expected != byte_len || width > 4096 ||
        height > 8192 || static_cast<uint64_t>(width) * height > 25165824) {
        set_error(error, error_capacity, "invalid U3 affine source-preview arguments");
        return 8;
    }
    try {
        Buffer<float> transform(const_cast<float *>(source_from_output), 6);
        transform.set_host_dirty();
        Buffer<uint32_t> frame(static_cast<int>(width), static_cast<int>(height));
        int status = pm_u3_source_preview_affine(cache->linear.raw_buffer(),
                                                  transform.raw_buffer(), frame.raw_buffer());
        if (status != 0) return pipeline_error(status, error, error_capacity,
                                                "affine source preview");
        status = frame.copy_to_host();
        if (status != 0) {
            return pipeline_error(status, error, error_capacity, "affine source preview readback");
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
