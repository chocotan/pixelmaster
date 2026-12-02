#include "HalideBuffer.h"
#include "pm_u3_ai_argmax.h"
#include "pm_u3_ai_finite_copy.h"
#include "pm_u3_ai_prepare.h"
#include "pm_u3_ai_prepare_affine.h"
#include "pm_u3_lama_mask_prepare.h"
#include "pm_u3_lama_restore_compose.h"
#include "pm_u3_mask_resample.h"
#include "pm_u3_semantic_mask.h"
#include "pm_u3_skin_chroma_reference.h"
#include "pm_u3_skin_morphology.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>

using Halide::Runtime::Buffer;

namespace {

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

bool valid_extent(uint32_t width, uint32_t height) {
    return width != 0 && height != 0 && width <= 16384 && height <= 16384 &&
           static_cast<uint64_t>(width) * height <= 100000000;
}

}  // namespace

extern "C" int pm_u3_ai_prepare_host(const uint8_t *rgba, size_t rgba_len,
                                       uint32_t width, uint32_t height, int32_t model,
                                       const float *source_from_output,
                                       const uint8_t *mask, size_t mask_len,
                                       float *output, size_t output_values,
                                       char *error, size_t error_capacity) {
    if (rgba == nullptr || output == nullptr || source_from_output == nullptr ||
        !valid_extent(width, height) || model < 0 || model > 5 ||
        rgba_len != static_cast<uint64_t>(width) * height * 4) {
        set_error(error, error_capacity, "invalid AI prepare arguments");
        return 1;
    }
    const uint32_t model_extent = model == 0 || model == 2 ? 640 : model == 1 ? 192 : 512;
    const size_t image_values = static_cast<size_t>(model_extent) * model_extent * 3;
    const size_t expected = image_values + (model == 5 ? static_cast<size_t>(model_extent) * model_extent : 0);
    if (output_values != expected || (model == 5 &&
        (mask == nullptr || mask_len != static_cast<uint64_t>(width) * height))) {
        set_error(error, error_capacity, "AI prepare output or auxiliary mask has the wrong size");
        return 2;
    }
    try {
        Buffer<uint32_t> source(reinterpret_cast<uint32_t *>(const_cast<uint8_t *>(rgba)),
                                static_cast<int>(width), static_cast<int>(height));
        Buffer<float> prepared(output, static_cast<int>(model_extent),
                               static_cast<int>(model_extent), 3, 1);
        int status = pm_u3_ai_prepare(source.raw_buffer(), model, prepared.raw_buffer());
        if (status != 0) return pipeline_error(status, error, error_capacity, "AI prepare");
        if (model == 5) {
            Buffer<uint8_t> source_mask(const_cast<uint8_t *>(mask), static_cast<int>(width),
                                        static_cast<int>(height));
            Buffer<float> prepared_mask(output + image_values, static_cast<int>(model_extent),
                                        static_cast<int>(model_extent), 1, 1);
            status = pm_u3_lama_mask_prepare(source_mask.raw_buffer(), prepared_mask.raw_buffer());
            if (status != 0) return pipeline_error(status, error, error_capacity, "LaMa mask prepare");
        }
        return 0;
    } catch (const std::exception &exception) {
        set_error(error, error_capacity, exception.what());
        return 3;
    }
}

extern "C" int pm_u3_ai_finite_copy_host(const float *input, size_t values, float *output,
                                           char *error, size_t error_capacity) {
    if (input == nullptr || output == nullptr || values == 0 || values > 250000000) {
        set_error(error, error_capacity, "invalid AI finite-copy arguments");
        return 4;
    }
    try {
        Buffer<float> source(const_cast<float *>(input), static_cast<int>(values));
        Buffer<float> destination(output, static_cast<int>(values));
        return pipeline_error(pm_u3_ai_finite_copy(source.raw_buffer(), destination.raw_buffer()),
                              error, error_capacity, "AI finite copy");
    } catch (const std::exception &exception) {
        set_error(error, error_capacity, exception.what());
        return 5;
    }
}

extern "C" int pm_u3_ai_parser_postprocess_host(
    const float *logits, size_t logits_values, uint32_t width, uint32_t height,
    uint32_t classes, int32_t model, const uint8_t *rgba, size_t rgba_len,
    uint32_t output_width, uint32_t output_height,
    uint8_t *artifact, size_t artifact_len, char *error, size_t error_capacity) {
    const size_t pixels = static_cast<size_t>(width) * height;
    const size_t expected_logits = pixels * classes;
    const size_t expected_artifact = model == 3 ? pixels * 4 :
        static_cast<size_t>(output_width) * output_height;
    if (logits == nullptr || rgba == nullptr || artifact == nullptr ||
        (model != 3 && model != 4) || !valid_extent(width, height) ||
        !valid_extent(output_width, output_height) || classes == 0 ||
        classes > 256 || logits_values != expected_logits || rgba_len != pixels * 4 ||
        artifact_len != expected_artifact) {
        set_error(error, error_capacity, "invalid parser postprocess arguments");
        return 6;
    }
    try {
        Buffer<float> input(const_cast<float *>(logits), static_cast<int>(width),
                            static_cast<int>(height), static_cast<int>(classes), 1);
        Buffer<uint8_t> class_map(static_cast<int>(width), static_cast<int>(height));
        int status = pm_u3_ai_argmax(input.raw_buffer(), class_map.raw_buffer());
        if (status != 0) return pipeline_error(status, error, error_capacity, "parser argmax");
        if (model == 3) {
            if (output_width != width || output_height != height) {
                set_error(error, error_capacity, "face semantic artifact must retain logits extent");
                return 7;
            }
            auto output = Buffer<uint8_t>::make_interleaved(artifact, static_cast<int>(width),
                                                             static_cast<int>(height), 4);
            status = pm_u3_semantic_mask(class_map.raw_buffer(), output.raw_buffer());
            return pipeline_error(status, error, error_capacity, "face semantic mask");
        }
        Buffer<uint32_t> source(reinterpret_cast<uint32_t *>(const_cast<uint8_t *>(rgba)),
                                static_cast<int>(width), static_cast<int>(height));
        Buffer<float> chroma_reference(2);
        status = pm_u3_skin_chroma_reference(class_map.raw_buffer(), source.raw_buffer(),
                                              chroma_reference.raw_buffer());
        if (status != 0) {
            return pipeline_error(status, error, error_capacity, "body skin chroma reference");
        }
        Buffer<uint8_t> small_mask(static_cast<int>(width), static_cast<int>(height));
        status = pm_u3_skin_morphology(class_map.raw_buffer(), source.raw_buffer(),
                                        chroma_reference(0), chroma_reference(1),
                                        small_mask.raw_buffer());
        if (status != 0) return pipeline_error(status, error, error_capacity, "body skin morphology");
        Buffer<uint8_t> output(artifact, static_cast<int>(output_width),
                               static_cast<int>(output_height));
        status = pm_u3_mask_resample(small_mask.raw_buffer(), output.raw_buffer());
        return pipeline_error(status, error, error_capacity, "body mask resample");
    } catch (const std::exception &exception) {
        set_error(error, error_capacity, exception.what());
        return 7;
    }
}

extern "C" int pm_u3_ai_lama_postprocess_host(
    const float *prediction, size_t prediction_values, uint32_t prediction_width,
    uint32_t prediction_height, const uint8_t *original, size_t original_len,
    uint32_t width, uint32_t height, const uint8_t *mask, size_t mask_len,
    uint8_t *artifact, size_t artifact_len, char *error, size_t error_capacity) {
    const size_t pixels = static_cast<size_t>(width) * height;
    if (prediction == nullptr || original == nullptr || mask == nullptr || artifact == nullptr ||
        !valid_extent(width, height) || !valid_extent(prediction_width, prediction_height) ||
        prediction_values != static_cast<size_t>(prediction_width) * prediction_height * 3 ||
        original_len != pixels * 4 || mask_len != pixels || artifact_len != pixels * 4) {
        set_error(error, error_capacity, "invalid LaMa postprocess arguments");
        return 8;
    }
    try {
        Buffer<float> predicted(const_cast<float *>(prediction), static_cast<int>(prediction_width),
                                static_cast<int>(prediction_height), 3, 1);
        Buffer<uint32_t> source(reinterpret_cast<uint32_t *>(const_cast<uint8_t *>(original)),
                                static_cast<int>(width), static_cast<int>(height));
        Buffer<uint8_t> source_mask(const_cast<uint8_t *>(mask), static_cast<int>(width),
                                    static_cast<int>(height));
        auto output = Buffer<uint8_t>::make_interleaved(artifact, static_cast<int>(width),
                                                         static_cast<int>(height), 4);
        return pipeline_error(pm_u3_lama_restore_compose(
                                  source.raw_buffer(), predicted.raw_buffer(),
                                  source_mask.raw_buffer(), output.raw_buffer()),
                              error, error_capacity, "LaMa restore composition");
    } catch (const std::exception &exception) {
        set_error(error, error_capacity, exception.what());
        return 9;
    }
}
