#pragma once

#include "HalideBuffer.h"
#include "halide_slots.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <vector>

namespace pixelmaster::runtime {

template <typename CacheT>
Halide::Runtime::Buffer<float> *prepare_local_controls(
    CacheT *cache, Halide::Runtime::Buffer<float> *masks,
    Halide::Runtime::Buffer<uint8_t> *local_masks,
    Halide::Runtime::Buffer<uint8_t> *custom_masks,
    Halide::Runtime::Buffer<float> &parameters, int record_count,
    int target_width, int target_height, int32_t purpose) {
  using Halide::Runtime::Buffer;
  namespace S = pixelmaster::runtime::slots;

  const float max_control_edge = (purpose == 0) ? 512.0f : 2048.0f;
  const int key_values = 8 + record_count * S::kLocalAdjustmentRecordValues;
  std::vector<float> key(static_cast<size_t>(key_values));
  key[0] = static_cast<float>(target_width);
  key[1] = static_cast<float>(target_height);
  key[2] = static_cast<float>(cache->local_mask_generation);
  key[3] = static_cast<float>(cache->custom_mask_generation);
  key[4] = static_cast<float>(cache->local_curve_generation);
  key[5] = static_cast<float>(cache->local_hsl_generation);
  key[6] = static_cast<float>(cache->local_controls_generation == UINT64_MAX ? 0 : 1);
  key[7] = max_control_edge;
  for (int i = 0; i < key_values - 8; ++i)
    key[static_cast<size_t>(i + 8)] = parameters(S::kLocalAdjustmentCount + i);
  if (cache->local_control_key == key)
    return &cache->local_controls;

  if (record_count == 0) {
    if (cache->local_controls.width() != 1 || cache->local_controls.height() != 1 ||
        cache->local_controls.channels() != 13) {
      cache->local_controls = Buffer<float>::make_interleaved(1, 1, 13);
    }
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
    const float control_scale = std::min(
        1.0f, max_control_edge /
                  static_cast<float>(std::max(requested_width, requested_height)));
    const int width = std::max(
        1, static_cast<int>(std::lround(requested_width * control_scale)));
    const int height = std::max(
        1, static_cast<int>(std::lround(requested_height * control_scale)));
    const int channels =
        local_masks != nullptr ? local_masks->channels() : masks->channels();
    const int stride = std::max(channels / 4, 1);
    if (cache->local_controls.width() != width || cache->local_controls.height() != height ||
        cache->local_controls.channels() != 13) {
      cache->local_controls =
          Buffer<float>::make_interleaved(width, height, 13);
    }
    auto process_rows = [&](int y_begin, int y_end) {
      for (int y = y_begin; y < y_end; ++y) {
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
            const float cx = std::clamp(
                (static_cast<float>(x) + 0.5f) * custom_masks->width() / width - 0.5f,
                0.0f, static_cast<float>(custom_masks->width() - 1));
            const float cy = std::clamp(
                (static_cast<float>(y) + 0.5f) * custom_masks->height() / height - 0.5f,
                0.0f, static_cast<float>(custom_masks->height() - 1));
            const int x0 = static_cast<int>(std::floor(cx));
            const int y0 = static_cast<int>(std::floor(cy));
            const int x1 = std::min(x0 + 1, custom_masks->width() - 1);
            const int y1 = std::min(y0 + 1, custom_masks->height() - 1);
            const float tx_c = cx - x0;
            const float ty_c = cy - y0;
            auto value = [&](int sx, int sy) {
              return static_cast<float>((*custom_masks)(sx, sy, channel)) / 255.0f;
            };
            const float top = value(x0, y0) * (1.0f - tx_c) + value(x1, y0) * tx_c;
            const float bottom = value(x0, y1) * (1.0f - tx_c) + value(x1, y1) * tx_c;
            return top * (1.0f - ty_c) + bottom * ty_c;
          };
          float whole_union = 0.0f;
          for (int person = 0; person < 4; ++person)
            whole_union = std::max(whole_union, sample(person * stride));
          for (int record = 0; record < record_count; ++record) {
            const int base = S::kLocalAdjustmentBank + record * S::kLocalAdjustmentRecordValues;
            const int packed = static_cast<int>(std::lround(parameters(base)));
            const int mask = packed / 32;
            const int semantic = std::clamp(packed % 32, 0, S::kLocalAdjustmentSemantics - 1);
            float coverage = 0.0f;
            if (mask == 1) {
              for (int person = 0; person < 4; ++person)
                coverage = std::max(coverage, sample(person * stride + semantic));
            } else if (mask == 2 && semantic == 0) {
              coverage = local_masks != nullptr && channels >= S::kLocalToneChannels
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
    };
    const unsigned hw_threads = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    if (hw_threads > 1 && height >= 64) {
      std::vector<std::thread> workers;
      workers.reserve(hw_threads);
      const int chunk = (height + static_cast<int>(hw_threads) - 1) / static_cast<int>(hw_threads);
      for (unsigned t = 0; t < hw_threads; ++t) {
        const int y0 = static_cast<int>(t) * chunk;
        const int y1 = std::min(height, y0 + chunk);
        if (y0 < y1) workers.emplace_back(process_rows, y0, y1);
      }
      for (auto &w : workers) w.join();
    } else {
      process_rows(0, height);
    }
  }
  cache->local_controls.set_host_dirty();
  cache->local_control_key = std::move(key);
  cache->local_controls_generation = cache->local_mask_generation;
  return &cache->local_controls;
}

} // namespace pixelmaster::runtime
