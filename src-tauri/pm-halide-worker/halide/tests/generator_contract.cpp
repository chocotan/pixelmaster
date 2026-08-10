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

}  // namespace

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
    require(pm_u3_ai_prepare(tall_rgb.raw_buffer(), 4, body_prepared.raw_buffer()) == 0,
            "non-square body-parser preparation executes");
    require(std::abs(body_prepared(0, 0, 0, 0) - body_prepared(1, 0, 0, 0)) < 0.0001f &&
                std::abs(body_prepared(0, 1, 2, 0) - body_prepared(1, 1, 2, 0)) < 0.0001f,
            "body parser stretches the full non-square proxy without letterbox padding");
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
    require(pm_u3_stroke_raster(strokes.raw_buffer(), stroke_mask.raw_buffer()) == 0,
            "stroke raster executes");
    require(stroke_mask(3, 1) == 0 && stroke_mask(2, 1) == 255,
            "stroke raster preserves add/erase order");

    Buffer<uint8_t> tiny(1, 1);
    tiny(0, 0) = 255;
    Buffer<uint8_t> wide(17, 1);
    require(pm_u3_mask_resample(tiny.raw_buffer(), wide.raw_buffer()) == 0,
            "extreme non-square mask resample executes");
    for (int x = 0; x < 17; ++x) require(wide(x, 0) == 255, "thin mask survives resample");

    Buffer<uint8_t> face_classes(2, 1);
    face_classes(0, 0) = 11;
    face_classes(1, 0) = 0;
    Buffer<uint32_t> face_rgb(2, 1);
    face_rgb(0, 0) = 255u | (128u << 8) | (64u << 16);
    face_rgb(1, 0) = 0;
    Buffer<float> chroma_reference(2);
    require(pm_u3_skin_chroma_reference(face_classes.raw_buffer(), face_rgb.raw_buffer(),
                                         chroma_reference.raw_buffer()) == 0,
            "skin chroma reference executes");
    const float expected_cb = 128.0f - 0.168736f * 255.0f - 0.331264f * 128.0f + 0.5f * 64.0f;
    const float expected_cr = 128.0f + 0.5f * 255.0f - 0.418688f * 128.0f - 0.081312f * 64.0f;
    require(std::abs(chroma_reference(0) - expected_cb) < 0.001f &&
                std::abs(chroma_reference(1) - expected_cr) < 0.001f,
            "skin chroma reference averages class-11 face pixels");
    face_classes.fill(0);
    require(pm_u3_skin_chroma_reference(face_classes.raw_buffer(), face_rgb.raw_buffer(),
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
    require(pm_u3_lama_restore_compose(lama_source.raw_buffer(), lama_prediction.raw_buffer(),
                                        lama_mask.raw_buffer(), restored.raw_buffer()) == 0,
            "LaMa byte-domain restore executes");
    require(restored(4, 4, 0) == 0 && restored(4, 4, 1) == 128 &&
                restored(4, 4, 2) == 255,
            "LaMa byte-domain restore clamps -20/128.4/300 without unit scaling");

    return 0;
}
