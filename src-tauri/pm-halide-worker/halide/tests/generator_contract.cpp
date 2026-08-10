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

    Buffer<float> anchors(4, 512);
    anchors.fill(0.0f);
    for (int index = 0; index < 3; ++index) {
        anchors(0, index) = 24.0f + index * 32.0f;
        anchors(1, index) = 32.0f + index * 16.0f;
        anchors(2, index) = anchors(0, index) + (index == 1 ? -10000.0f : 10000.0f);
        anchors(3, index) = anchors(1, index) + (index == 1 ? 10000.0f : -10000.0f);
    }
    auto warp = Buffer<float>::make_interleaved(16, 16, 2);
    require(pm_u4_warp_build(anchors.raw_buffer(), 2, 128, 128, warp.raw_buffer()) == 0,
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
    require(pm_u4_warp_build(anchors.raw_buffer(), 3, 128, 128, warp.raw_buffer()) == 0,
            "extreme warp build executes");
    require(warp.copy_to_host() == 0, "extreme warp readback executes");
    for (int y = 1; y < 15; ++y) {
        for (int x = 1; x < 15; ++x) {
            const float dx = warp_value(x, y, 0);
            const float dy = warp_value(x, y, 1);
            require(std::isfinite(dx) && std::isfinite(dy) && std::hypot(dx, dy) <= 2.57f,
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
    for (int index = 0; index < 5; ++index) byte_input(index) = static_cast<uint8_t>(index * 51);
    require(pm_u4_byte_sidecar_cache(byte_input.raw_buffer(), byte_output.raw_buffer()) == 0,
            "byte sidecar cache executes");
    require(byte_output.copy_to_host() == 0, "byte sidecar readback executes");
    for (int index = 0; index < 5; ++index) {
        require(byte_output.data()[index] == index * 51, "byte sidecar cache preserves payload");
    }
    Buffer<float> float_input(3), float_output(3);
    float_input(0) = 0.25f;
    float_input(1) = NAN;
    float_input(2) = -0.5f;
    require(pm_u4_float_sidecar_cache(float_input.raw_buffer(), float_output.raw_buffer()) == 0,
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
                    std::abs(local_value(x, 0) + local_value(x, 1) - 1.0f) < 0.000001f,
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
    require(pm_u4_render_geometry(render_source.raw_buffer(), identity_warp.raw_buffer(),
                                  4, 2, 4, 2, 0, 0, whole.raw_buffer()) == 0,
            "whole global-coordinate render executes");
    require(pm_u4_render_geometry(render_source.raw_buffer(), identity_warp.raw_buffer(),
                                  4, 2, 4, 2, 0, 0, left.raw_buffer()) == 0,
            "left export tile executes");
    require(pm_u4_render_geometry(render_source.raw_buffer(), identity_warp.raw_buffer(),
                                  4, 2, 4, 2, 2, 0, right.raw_buffer()) == 0,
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

    return 0;
}
