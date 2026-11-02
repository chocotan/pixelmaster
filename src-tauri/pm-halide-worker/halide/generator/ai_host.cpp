#include "Halide.h"

using namespace Halide;

namespace {

Expr finite_or_zero(Expr value) {
    return select(is_nan(value) || abs(value) > 65504.0f, 0.0f, value);
}

class AiPrepare : public Generator<AiPrepare> {
public:
    Input<Buffer<uint32_t, 2>> rgb{"rgb"};
    Input<int32_t> model{"model"};
    Output<Buffer<float, 4>> nchw{"nchw"};

    void generate() {
        Var x{"x"}, y{"y"}, c{"c"}, n{"n"};
        Func bounded = BoundaryConditions::repeat_edge(rgb);
        Expr scale = min(cast<float>(nchw.dim(0).extent()) / cast<float>(rgb.dim(0).extent()),
                         cast<float>(nchw.dim(1).extent()) / cast<float>(rgb.dim(1).extent()));
        Expr scaled_w = max(1, cast<int>(floor(cast<float>(rgb.dim(0).extent()) * scale + 0.5f)));
        Expr scaled_h = max(1, cast<int>(floor(cast<float>(rgb.dim(1).extent()) * scale + 0.5f)));
        Expr offset_x = (nchw.dim(0).extent() - scaled_w) / 2;
        Expr offset_y = (nchw.dim(1).extent() - scaled_h) / 2;
        Expr inside = x >= offset_x && y >= offset_y && x < offset_x + scaled_w &&
                      y < offset_y + scaled_h;
        Expr sx = clamp(cast<int>((cast<float>(x - offset_x) + 0.5f) /
                                 max(scale, 0.000001f)),
                        0, rgb.dim(0).extent() - 1);
        Expr sy = clamp(cast<int>((cast<float>(y - offset_y) + 0.5f) /
                                 max(scale, 0.000001f)),
                        0, rgb.dim(1).extent() - 1);
        Expr body_sx = clamp(cast<int>(floor((cast<float>(x) + 0.5f) * rgb.dim(0).extent() /
                                             nchw.dim(0).extent())),
                             0, rgb.dim(0).extent() - 1);
        Expr body_sy = clamp(cast<int>(floor((cast<float>(y) + 0.5f) * rgb.dim(1).extent() /
                                             nchw.dim(1).extent())),
                             0, rgb.dim(1).extent() - 1);
        Expr packed = bounded(select(model == 4, body_sx, sx), select(model == 4, body_sy, sy));
        Expr raw = cast<float>(select(c == 0, packed & 255,
                                      c == 1, (packed >> 8) & 255,
                                      (packed >> 16) & 255));
        Expr pad = select(model == 2, 114.0f, model == 5, raw, 0.0f);
        raw = select(inside || model == 4 || model == 5, raw, pad);
        Expr unit = raw / 255.0f;
        Expr standard_mean = select(c == 0, 0.485f, c == 1, 0.456f, 0.406f);
        Expr standard_std = select(c == 0, 0.229f, c == 1, 0.224f, 0.225f);
        Expr body_mean = select(c == 0, 0.406f, c == 1, 0.456f, 0.485f);
        Expr body_std = select(c == 0, 0.225f, c == 1, 0.224f, 0.229f);
        Expr normalized = select(model == 0, (raw - 127.5f) / 128.0f,
                                 model == 1, raw,
                                 model == 3, (unit - standard_mean) / standard_std,
                                 model == 4, (unit - body_mean) / body_std,
                                 unit);
        normalized = select(model == 0 && !inside, 0.0f, normalized);
        nchw(x, y, c, n) = finite_or_zero(normalized);

        nchw.dim(2).set_bounds(0, 3);
        nchw.dim(3).set_bounds(0, 1);
        rgb.set_estimates({{0, 1024}, {0, 768}});
        nchw.set_estimates({{0, 512}, {0, 512}, {0, 3}, {0, 1}});
        nchw.compute_root().reorder(x, y, c, n).parallel(c);
    }
};

class AiPrepareAffine : public Generator<AiPrepareAffine> {
public:
    Input<Buffer<uint32_t, 2>> rgb{"rgb"};
    Input<Buffer<float, 1>> source_from_output{"source_from_output"};
    Input<int32_t> model{"model"};
    Output<Buffer<float, 4>> nchw{"nchw"};

    void generate() {
        Var x{"x"}, y{"y"}, c{"c"}, n{"n"};
        Func edge = BoundaryConditions::repeat_edge(rgb);
        Func black = BoundaryConditions::constant_exterior(rgb, cast<uint32_t>(0));
        auto bounded = [&](Expr xx, Expr yy) { return select(model == 1, black(xx, yy), edge(xx, yy)); };
        Expr sx = source_from_output(0) * (cast<float>(x) + 0.5f) +
                  source_from_output(1) * (cast<float>(y) + 0.5f) + source_from_output(2);
        Expr sy = source_from_output(3) * (cast<float>(x) + 0.5f) +
                  source_from_output(4) * (cast<float>(y) + 0.5f) + source_from_output(5);
        Expr x0 = cast<int>(floor(sx));
        Expr y0 = cast<int>(floor(sy));
        Expr fx = sx - floor(sx);
        Expr fy = sy - floor(sy);
        Expr p00 = bounded(x0, y0);
        Expr p10 = bounded(x0 + 1, y0);
        Expr p01 = bounded(x0, y0 + 1);
        Expr p11 = bounded(x0 + 1, y0 + 1);
        Expr v00 = cast<float>(select(c == 0, p00 & 255, c == 1, (p00 >> 8) & 255,
                                         (p00 >> 16) & 255));
        Expr v10 = cast<float>(select(c == 0, p10 & 255, c == 1, (p10 >> 8) & 255,
                                         (p10 >> 16) & 255));
        Expr v01 = cast<float>(select(c == 0, p01 & 255, c == 1, (p01 >> 8) & 255,
                                         (p01 >> 16) & 255));
        Expr v11 = cast<float>(select(c == 0, p11 & 255, c == 1, (p11 >> 8) & 255,
                                         (p11 >> 16) & 255));
        Expr sample = lerp(lerp(v00, v10, fx), lerp(v01, v11, fx), fy);
        Expr unit = sample / 255.0f;
        Expr mean = select(c == 0, 0.485f, c == 1, 0.456f, 0.406f);
        Expr stddev = select(c == 0, 0.229f, c == 1, 0.224f, 0.225f);
        Expr normalized = select(model == 0, (sample - 127.5f) / 128.0f,
                                 model == 1, sample,
                                 model == 3, (unit - mean) / stddev, unit);
        nchw(x, y, c, n) = finite_or_zero(normalized);
        source_from_output.dim(0).set_bounds(0, 6);
        nchw.dim(2).set_bounds(0, 3);
        nchw.dim(3).set_bounds(0, 1);
        rgb.set_estimates({{0, 1024}, {0, 768}});
        source_from_output.set_estimates({{0, 6}});
        nchw.set_estimates({{0, 512}, {0, 512}, {0, 3}, {0, 1}});
        nchw.compute_root().reorder(x, y, c, n).parallel(c);
    }
};

class AiFiniteCopy : public Generator<AiFiniteCopy> {
public:
    Input<Buffer<float, 1>> input{"input"};
    Output<Buffer<float, 1>> output{"output"};

    void generate() {
        Var x{"x"};
        output(x) = finite_or_zero(input(x));
        input.set_estimates({{0, 1000000}});
        output.set_estimates({{0, 1000000}});
        output.compute_root().parallel(x);
    }
};

class LamaMaskPrepare : public Generator<LamaMaskPrepare> {
public:
    Input<Buffer<uint8_t, 2>> mask{"mask"};
    Output<Buffer<float, 4>> nchw{"nchw"};

    void generate() {
        Var x{"x"}, y{"y"}, c{"c"}, n{"n"};
        Func bounded = BoundaryConditions::repeat_edge(mask);
        Expr scale = min(cast<float>(nchw.dim(0).extent()) / cast<float>(mask.dim(0).extent()),
                         cast<float>(nchw.dim(1).extent()) / cast<float>(mask.dim(1).extent()));
        Expr scaled_w = max(1, cast<int>(floor(cast<float>(mask.dim(0).extent()) * scale + 0.5f)));
        Expr scaled_h = max(1, cast<int>(floor(cast<float>(mask.dim(1).extent()) * scale + 0.5f)));
        Expr ox = (nchw.dim(0).extent() - scaled_w) / 2;
        Expr oy = (nchw.dim(1).extent() - scaled_h) / 2;
        Expr inside = x >= ox && y >= oy && x < ox + scaled_w && y < oy + scaled_h;
        Expr sx = clamp(cast<int>((cast<float>(x - ox) + 0.5f) / max(scale, 0.000001f)),
                        0, mask.dim(0).extent() - 1);
        Expr sy = clamp(cast<int>((cast<float>(y - oy) + 0.5f) / max(scale, 0.000001f)),
                        0, mask.dim(1).extent() - 1);
        nchw(x, y, c, n) = select(inside && bounded(sx, sy) > 127, 1.0f, 0.0f);
        nchw.dim(2).set_bounds(0, 1);
        nchw.dim(3).set_bounds(0, 1);
        mask.set_estimates({{0, 512}, {0, 512}});
        nchw.set_estimates({{0, 512}, {0, 512}, {0, 1}, {0, 1}});
        nchw.compute_root().parallel(y);
    }
};

class AiArgmax : public Generator<AiArgmax> {
public:
    Input<Buffer<float, 4>> logits{"logits"};
    Output<Buffer<uint8_t, 2>> classes{"classes"};

    void generate() {
        Var x{"x"}, y{"y"};
        Func best{"best"};
        best(x, y) = Tuple(finite_or_zero(logits(x, y, 0, 0)), cast<uint16_t>(0));
        RDom channel(1, logits.dim(2).extent() - 1, "channel");
        Expr candidate = finite_or_zero(logits(x, y, channel, 0));
        Expr replace = candidate > best(x, y)[0];
        best(x, y) = Tuple(select(replace, candidate, best(x, y)[0]),
                           select(replace, cast<uint16_t>(channel), best(x, y)[1]));
        classes(x, y) = cast<uint8_t>(min(best(x, y)[1], cast<uint16_t>(255)));
        logits.set_estimates({{0, 512}, {0, 512}, {0, 20}, {0, 1}});
        classes.set_estimates({{0, 512}, {0, 512}});
        classes.compute_root().parallel(y);
    }
};

class MaskResample : public Generator<MaskResample> {
public:
    Input<Buffer<uint8_t, 2>> input{"input"};
    Output<Buffer<uint8_t, 2>> output{"output"};

    void generate() {
        Var x{"x"}, y{"y"};
        Expr sx = clamp(cast<int>((cast<float>(x) + 0.5f) * input.dim(0).extent() /
                                 output.dim(0).extent()),
                        0, input.dim(0).extent() - 1);
        Expr sy = clamp(cast<int>((cast<float>(y) + 0.5f) * input.dim(1).extent() /
                                 output.dim(1).extent()),
                        0, input.dim(1).extent() - 1);
        output(x, y) = input(sx, sy);
        input.set_estimates({{0, 512}, {0, 512}});
        output.set_estimates({{0, 1024}, {0, 768}});
        output.compute_root().parallel(y);
    }
};

class SkinChromaReference : public Generator<SkinChromaReference> {
public:
    Input<Buffer<uint8_t, 2>> classes{"classes"};
    Input<Buffer<uint32_t, 2>> rgb{"rgb"};
    Output<Buffer<float, 1>> reference{"reference"};

    void generate() {
        RDom face(0, classes.dim(0).extent(), 0, classes.dim(1).extent(), "face");
        Expr packed = rgb(face.x, face.y);
        Expr r = cast<float>(packed & 255);
        Expr g = cast<float>((packed >> 8) & 255);
        Expr b = cast<float>((packed >> 16) & 255);
        Expr cb = 128.0f - 0.168736f * r - 0.331264f * g + 0.5f * b;
        Expr cr = 128.0f + 0.5f * r - 0.418688f * g - 0.081312f * b;
        Expr is_face = classes(face.x, face.y) == 11;
        Func sum_cb{"sum_cb"}, sum_cr{"sum_cr"}, count{"face_count"};
        sum_cb() = 0.0f;
        sum_cr() = 0.0f;
        count() = 0;
        sum_cb() += select(is_face, cb, 0.0f);
        sum_cr() += select(is_face, cr, 0.0f);
        count() += select(is_face, 1, 0);
        Var channel{"channel"};
        Expr face_count = count();
        Expr face_cb = select(face_count > 0, sum_cb() / cast<float>(face_count), 0.42f * 255.0f);
        Expr face_cr = select(face_count > 0, sum_cr() / cast<float>(face_count), 0.60f * 255.0f);
        reference(channel) = select(channel == 0, face_cb, face_cr);
        classes.set_estimates({{0, 512}, {0, 512}});
        rgb.set_estimates({{0, 512}, {0, 512}});
        reference.dim(0).set_bounds(0, 2);
        reference.set_estimates({{0, 2}});
        reference.compute_root();
    }
};

class SkinMorphology : public Generator<SkinMorphology> {
public:
    Input<Buffer<uint8_t, 2>> classes{"classes"};
    Input<Buffer<uint32_t, 2>> rgb{"rgb"};
    Input<float> reference_cb{"reference_cb"};
    Input<float> reference_cr{"reference_cr"};
    Output<Buffer<uint8_t, 2>> mask{"mask"};

    void generate() {
        Var x{"x"}, y{"y"};
        Func bounded_classes = BoundaryConditions::constant_exterior(classes, cast<uint8_t>(0));
        RDom disk(-14, 29, -14, 29, "disk");
        disk.where(disk.x * disk.x + disk.y * disk.y <= 14 * 14);
        Func near_limb{"near_limb"};
        near_limb(x, y) = cast<uint8_t>(0);
        Expr cls = bounded_classes(x + disk.x, y + disk.y);
        near_limb(x, y) = max(
            near_limb(x, y),
            select(cls >= 12 && cls <= 15, cast<uint8_t>(255), cast<uint8_t>(0)));

        Expr packed = rgb(x, y);
        Expr r = cast<float>(packed & 255);
        Expr g = cast<float>((packed >> 8) & 255);
        Expr b = cast<float>((packed >> 16) & 255);
        Expr cb = 128.0f - 0.168736f * r - 0.331264f * g + 0.5f * b;
        Expr cr = 128.0f + 0.5f * r - 0.418688f * g - 0.081312f * b;
        Expr chroma_distance = sqrt((cb - reference_cb) * (cb - reference_cb) +
                                    (cr - reference_cr) * (cr - reference_cr));
        Expr current = classes(x, y);
        Expr seed = current >= 11 && current <= 15;
        Expr gated = near_limb(x, y) != 0 && chroma_distance <= 34.0f;
        mask(x, y) = select(seed || gated, cast<uint8_t>(255), cast<uint8_t>(0));
        classes.set_estimates({{0, 512}, {0, 512}});
        rgb.set_estimates({{0, 512}, {0, 512}});
        mask.set_estimates({{0, 512}, {0, 512}});
        mask.compute_root().parallel(y);
    }
};

class StrokeRaster : public Generator<StrokeRaster> {
public:
    Input<Buffer<float, 2>> strokes{"strokes"};  // x, y, radius, value by point
    Output<Buffer<uint8_t, 2>> mask{"mask"};

    void generate() {
        Var x{"x"}, y{"y"};
        mask(x, y) = cast<uint8_t>(0);
        RDom point(0, strokes.dim(1).extent(), "point");
        Expr dx = cast<float>(x) + 0.5f - strokes(0, point);
        Expr dy = cast<float>(y) + 0.5f - strokes(1, point);
        Expr radius = max(strokes(2, point), 0.0f);
        Expr inside = dx * dx + dy * dy <= radius * radius;
        mask(x, y) = select(inside, cast<uint8_t>(clamp(strokes(3, point), 0.0f, 1.0f) * 255.0f),
                            mask(x, y));
        strokes.dim(0).set_bounds(0, 4);
        strokes.set_estimates({{0, 4}, {0, 128}});
        mask.set_estimates({{0, 512}, {0, 512}});
        mask.compute_root().parallel(y);
    }
};

class LamaCompose : public Generator<LamaCompose> {
public:
    Input<Buffer<uint8_t, 3>> original{"original"};
    Input<Buffer<uint8_t, 3>> prediction{"prediction"};
    Input<Buffer<uint8_t, 2>> mask{"mask"};
    Output<Buffer<uint8_t, 3>> patch{"patch"};

    void generate() {
        Var x{"x"}, y{"y"}, c{"c"};
        Func bounded_mask = BoundaryConditions::constant_exterior(mask, cast<uint8_t>(0));
        RDom feather(-4, 9, -4, 9, "feather");
        Func coverage{"coverage"};
        coverage(x, y) = 0.0f;
        Expr distance = cast<float>(feather.x * feather.x + feather.y * feather.y);
        Expr weight = exp(-distance / 8.0f);
        coverage(x, y) += weight * cast<float>(bounded_mask(x + feather.x, y + feather.y)) / 255.0f;
        const float weight_sum = 23.990704f;
        Expr inside = mask(x, y) != 0;
        Expr alpha = clamp(coverage(x, y) / weight_sum, 0.0f, 1.0f);
        Expr source = cast<float>(original(x, y, min(c, 2)));
        Expr predicted = cast<float>(prediction(x, y, min(c, 2)));
        Expr composed = select(inside, lerp(source, predicted, alpha), source);
        patch(x, y, c) = select(c == 3, select(inside, cast<uint8_t>(alpha * 255.0f + 0.5f),
                                                    cast<uint8_t>(0)),
                                      cast<uint8_t>(clamp(composed, 0.0f, 255.0f) + 0.5f));
        original.dim(2).set_bounds(0, 3).set_stride(1);
        original.dim(0).set_stride(3);
        prediction.dim(2).set_bounds(0, 3).set_stride(1);
        prediction.dim(0).set_stride(3);
        patch.dim(2).set_bounds(0, 4).set_stride(1);
        patch.dim(0).set_stride(4);
        original.set_estimates({{0, 512}, {0, 512}, {0, 3}});
        prediction.set_estimates({{0, 512}, {0, 512}, {0, 3}});
        mask.set_estimates({{0, 512}, {0, 512}});
        patch.set_estimates({{0, 512}, {0, 512}, {0, 4}});
        patch.compute_root().parallel(y).unroll(c);
    }
};

class LamaRestoreCompose : public Generator<LamaRestoreCompose> {
public:
    Input<Buffer<uint32_t, 2>> original{"original"};
    Input<Buffer<float, 4>> prediction{"prediction"};
    Input<Buffer<uint8_t, 2>> mask{"mask"};
    Output<Buffer<uint8_t, 3>> patch{"patch"};

    void generate() {
        Var x{"x"}, y{"y"}, c{"c"};
        Expr scale = min(cast<float>(prediction.dim(0).extent()) /
                             cast<float>(original.dim(0).extent()),
                         cast<float>(prediction.dim(1).extent()) /
                             cast<float>(original.dim(1).extent()));
        Expr scaled_w = max(1, cast<int>(floor(cast<float>(original.dim(0).extent()) * scale + 0.5f)));
        Expr scaled_h = max(1, cast<int>(floor(cast<float>(original.dim(1).extent()) * scale + 0.5f)));
        Expr ox = (prediction.dim(0).extent() - scaled_w) / 2;
        Expr oy = (prediction.dim(1).extent() - scaled_h) / 2;
        Expr px = clamp(cast<int>(floor(cast<float>(ox) +
                                       (cast<float>(x) + 0.5f) * scaled_w /
                                           original.dim(0).extent())),
                        0, prediction.dim(0).extent() - 1);
        Expr py = clamp(cast<int>(floor(cast<float>(oy) +
                                       (cast<float>(y) + 0.5f) * scaled_h /
                                           original.dim(1).extent())),
                        0, prediction.dim(1).extent() - 1);
        Func bounded_mask = BoundaryConditions::constant_exterior(mask, cast<uint8_t>(0));
        RDom feather(-4, 9, -4, 9, "feather");
        Func coverage{"coverage"};
        coverage(x, y) = 0.0f;
        Expr distance = cast<float>(feather.x * feather.x + feather.y * feather.y);
        Expr weight = exp(-distance / 8.0f);
        coverage(x, y) += weight * cast<float>(bounded_mask(x + feather.x, y + feather.y)) / 255.0f;
        Expr inside = mask(x, y) != 0;
        Expr alpha = clamp(coverage(x, y) / 23.990704f, 0.0f, 1.0f);
        Expr packed = original(x, y);
        Expr source = cast<float>(select(c == 0, packed & 255,
                                         c == 1, (packed >> 8) & 255,
                                         (packed >> 16) & 255));
        Expr predicted = clamp(finite_or_zero(prediction(px, py, min(c, 2), 0)), 0.0f, 255.0f);
        Expr composed = select(inside, lerp(source, predicted, alpha), source);
        patch(x, y, c) = select(c == 3,
                                // RGB already includes feathering. Binary cumulative
                                // coverage avoids applying that blend a second time
                                // and keeps accepted repairs outside the new mask.
                                select((inside && alpha > 0.0f) || ((packed >> 24) != 0),
                                       cast<uint8_t>(255), cast<uint8_t>(0)),
                                cast<uint8_t>(clamp(composed, 0.0f, 255.0f) + 0.5f));
        prediction.dim(2).set_bounds(0, 3);
        prediction.dim(3).set_bounds(0, 1);
        patch.dim(2).set_bounds(0, 4).set_stride(1);
        patch.dim(0).set_stride(4);
        original.set_estimates({{0, 512}, {0, 512}});
        prediction.set_estimates({{0, 512}, {0, 512}, {0, 3}, {0, 1}});
        mask.set_estimates({{0, 512}, {0, 512}});
        patch.set_estimates({{0, 512}, {0, 512}, {0, 4}});
        patch.compute_root().parallel(y).unroll(c);
    }
};

class SemanticMask : public Generator<SemanticMask> {
public:
    Input<Buffer<uint8_t, 2>> classes{"classes"};
    Output<Buffer<uint8_t, 3>> rgba{"rgba"};

    void generate() {
        Var x{"x"}, y{"y"}, c{"c"};
        Expr cls = classes(x, y);
        Expr red = cls == 1 || cls == 2 || cls == 8 || cls == 9;
        Expr green = cls == 10 || cls == 21;
        Expr blue = cls == 4 || cls == 5 || cls == 6 || cls == 7 || cls == 19 || cls == 20;
        Expr alpha = select(cls == 11 || cls == 12, 255, 0);
        Expr red_value = select(red, 255, 0);
        Expr green_value = select(green, 255, 0);
        Expr blue_value = select(blue, 255, 0);
        rgba(x, y, c) = cast<uint8_t>(select(c == 0, red_value, c == 1, green_value,
                                             c == 2, blue_value, alpha));
        classes.set_estimates({{0, 512}, {0, 512}});
        rgba.dim(2).set_bounds(0, 4).set_stride(1);
        rgba.dim(0).set_stride(4);
        rgba.set_estimates({{0, 512}, {0, 512}, {0, 4}});
        rgba.compute_root().parallel(y).unroll(c);
    }
};

}  // namespace

HALIDE_REGISTER_GENERATOR(AiPrepare, pm_u3_ai_prepare)
HALIDE_REGISTER_GENERATOR(AiPrepareAffine, pm_u3_ai_prepare_affine)
HALIDE_REGISTER_GENERATOR(AiFiniteCopy, pm_u3_ai_finite_copy)
HALIDE_REGISTER_GENERATOR(LamaMaskPrepare, pm_u3_lama_mask_prepare)
HALIDE_REGISTER_GENERATOR(AiArgmax, pm_u3_ai_argmax)
HALIDE_REGISTER_GENERATOR(MaskResample, pm_u3_mask_resample)
HALIDE_REGISTER_GENERATOR(SkinChromaReference, pm_u3_skin_chroma_reference)
HALIDE_REGISTER_GENERATOR(SkinMorphology, pm_u3_skin_morphology)
HALIDE_REGISTER_GENERATOR(StrokeRaster, pm_u3_stroke_raster)
HALIDE_REGISTER_GENERATOR(LamaCompose, pm_u3_lama_compose)
HALIDE_REGISTER_GENERATOR(LamaRestoreCompose, pm_u3_lama_restore_compose)
HALIDE_REGISTER_GENERATOR(SemanticMask, pm_u3_semantic_mask)
