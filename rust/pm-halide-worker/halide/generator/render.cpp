#include "Halide.h"

using namespace Halide;

namespace {

Expr finite_or_zero(Expr value) {
    return select(is_nan(value) || abs(value) > 65504.0f, 0.0f, value);
}

Expr linear_to_srgb(Expr value) {
    value = max(value, 0.0f);
    return select(value <= 0.0031308f,
                  value * 12.92f,
                  1.055f * pow(value, 1.0f / 2.4f) - 0.055f);
}

class ByteSidecarCache : public Generator<ByteSidecarCache> {
public:
    Input<Buffer<uint8_t, 1>> input{"input"};
    Output<Buffer<uint8_t, 1>> output{"output"};

    void generate() {
        Var x{"x"};
        output(x) = input(x);
        input.set_estimates({{0, 1048576}});
        output.set_estimates({{0, 1048576}});
        if (get_target().has_gpu_feature()) {
            Var xo{"xo"}, xi{"xi"};
            output.gpu_tile(x, xo, xi, 256, TailStrategy::GuardWithIf);
        } else {
            Var xo{"xo_cpu"}, xi{"xi_cpu"};
            output.split(x, xo, xi, 4096, TailStrategy::GuardWithIf)
                .parallel(xo)
                .vectorize(xi, 32);
        }
    }
};

class FloatSidecarCache : public Generator<FloatSidecarCache> {
public:
    Input<Buffer<float, 1>> input{"input"};
    Output<Buffer<float, 1>> output{"output"};

    void generate() {
        Var x{"x"};
        output(x) = finite_or_zero(input(x));
        input.set_estimates({{0, 16384}});
        output.set_estimates({{0, 16384}});
        if (get_target().has_gpu_feature()) {
            Var xo{"xo"}, xi{"xi"};
            output.gpu_tile(x, xo, xi, 256, TailStrategy::GuardWithIf);
        } else {
            Var xo{"xo_cpu"}, xi{"xi_cpu"};
            output.split(x, xo, xi, 4096, TailStrategy::GuardWithIf)
                .parallel(xo)
                .vectorize(xi, 8);
        }
    }
};

class MaskCache : public Generator<MaskCache> {
public:
    Input<Buffer<uint8_t, 3>> coverage{"coverage"};
    Output<Buffer<float, 3>> local_tone{"local_tone"};

    void generate() {
        Var x{"x"}, y{"y"}, c{"c"};
        Func bounded = BoundaryConditions::repeat_edge(coverage);
        Expr input_channel = select(coverage.dim(2).extent() == 1, 0, c);
        Expr fx = (cast<float>(x) + 0.5f) * cast<float>(coverage.dim(0).extent()) /
                      cast<float>(local_tone.dim(0).extent()) -
                  0.5f;
        Expr fy = (cast<float>(y) + 0.5f) * cast<float>(coverage.dim(1).extent()) /
                      cast<float>(local_tone.dim(1).extent()) -
                  0.5f;
        Expr x0 = cast<int>(floor(fx));
        Expr y0 = cast<int>(floor(fy));
        Expr tx = fx - floor(fx);
        Expr ty = fy - floor(fy);
        Expr top = lerp(cast<float>(bounded(x0, y0, input_channel)),
                        cast<float>(bounded(x0 + 1, y0, input_channel)), tx);
        Expr bottom = lerp(cast<float>(bounded(x0, y0 + 1, input_channel)),
                           cast<float>(bounded(x0 + 1, y0 + 1, input_channel)), tx);
        Expr value = clamp(lerp(top, bottom, ty) / 255.0f, 0.0f, 1.0f);
        value = value * value * (3.0f - 2.0f * value);
        Expr compatibility_channel = c % 5;
        local_tone(x, y, c) =
            select(coverage.dim(2).extent() == 1,
                   select(c < 5 && (compatibility_channel == 0 ||
                                    compatibility_channel == 2),
                          value, 0.0f),
                   value);

        coverage.dim(2).set_min(0).set_stride(1);
        coverage.dim(0).set_stride(coverage.dim(2).extent());
        // Output channels follow the input (the 1-channel legacy input keeps
        // the 20-channel compatibility layout; N-channel banks pass through).
        local_tone.dim(2).set_stride(1);
        local_tone.dim(0).set_stride(local_tone.dim(2).extent());
        coverage.set_estimates({{0, 512}, {0, 512}, {0, 68}});
        local_tone.set_estimates({{0, 512}, {0, 512}, {0, 68}});
        if (get_target().has_gpu_feature()) {
            Var xo{"xo"}, yo{"yo"}, xi{"xi"}, yi{"yi"};
            local_tone.gpu_tile(x, y, xo, yo, xi, yi, 16, 16,
                                TailStrategy::GuardWithIf);
        } else {
            local_tone.vectorize(x, 8, TailStrategy::GuardWithIf).parallel(y);
        }
    }
};

class RenderGeometry : public Generator<RenderGeometry> {
public:
    Input<Buffer<float, 3>> source{"source"};
    Input<Buffer<float, 3>> warp{"warp"};
    Input<int32_t> source_full_width{"source_full_width"};
    Input<int32_t> source_full_height{"source_full_height"};
    Input<int32_t> canvas_width{"canvas_width"};
    Input<int32_t> canvas_height{"canvas_height"};
    Input<int32_t> tile_origin_x{"tile_origin_x"};
    Input<int32_t> tile_origin_y{"tile_origin_y"};
    Output<Buffer<uint32_t, 2>> frame{"frame"};

    void generate() {
        Var x{"x"}, y{"y"};
        Func bounded_source = BoundaryConditions::repeat_edge(source);
        Func bounded_warp = BoundaryConditions::repeat_edge(warp);
        Expr global_x = cast<float>(tile_origin_x + x) + 0.5f;
        Expr global_y = cast<float>(tile_origin_y + y) + 0.5f;
        Expr base_x = global_x * cast<float>(source_full_width) /
                          cast<float>(canvas_width) -
                      0.5f;
        Expr base_y = global_y * cast<float>(source_full_height) /
                          cast<float>(canvas_height) -
                      0.5f;

        Expr wfx = (base_x + 0.5f) * cast<float>(warp.dim(0).extent()) /
                       cast<float>(source_full_width) -
                   0.5f;
        Expr wfy = (base_y + 0.5f) * cast<float>(warp.dim(1).extent()) /
                       cast<float>(source_full_height) -
                   0.5f;
        Expr wx0 = cast<int>(floor(wfx));
        Expr wy0 = cast<int>(floor(wfy));
        Expr wtx = wfx - floor(wfx);
        Expr wty = wfy - floor(wfy);
        auto warp_sample = [&](int channel) {
            Expr top = lerp(bounded_warp(wx0, wy0, channel),
                            bounded_warp(wx0 + 1, wy0, channel), wtx);
            Expr bottom = lerp(bounded_warp(wx0, wy0 + 1, channel),
                               bounded_warp(wx0 + 1, wy0 + 1, channel), wtx);
            return finite_or_zero(lerp(top, bottom, wty));
        };

        Expr wdx = warp_sample(0);
        Expr wdy = warp_sample(1);
        Expr has_warp = wdx != 0.0f || wdy != 0.0f;
        Expr full_x = base_x + wdx;
        Expr full_y = base_y + wdy;
        Expr sx = (full_x + 0.5f) * cast<float>(source.dim(0).extent()) /
                      cast<float>(source_full_width) -
                  0.5f;
        Expr sy = (full_y + 0.5f) * cast<float>(source.dim(1).extent()) /
                      cast<float>(source_full_height) -
                  0.5f;
        Expr sx0 = cast<int>(floor(sx));
        Expr sy0 = cast<int>(floor(sy));
        Expr stx = sx - floor(sx);
        Expr sty = sy - floor(sy);
        // PixCake SampleTextureCatmullRom (FacialRefine_NormalWarp.frag / Local_Warp.frag)
        Expr cwx0 = stx * (-0.5f + stx * (1.0f - 0.5f * stx));
        Expr cwx1 = 1.0f + stx * stx * (-2.5f + 1.5f * stx);
        Expr cwx2 = stx * (0.5f + stx * (2.0f - 1.5f * stx));
        Expr cwx3 = stx * stx * (-0.5f + 0.5f * stx);
        Expr cwy0 = sty * (-0.5f + sty * (1.0f - 0.5f * sty));
        Expr cwy1 = 1.0f + sty * sty * (-2.5f + 1.5f * sty);
        Expr cwy2 = sty * (0.5f + sty * (2.0f - 1.5f * sty));
        Expr cwy3 = sty * sty * (-0.5f + 0.5f * sty);
        auto source_sample = [&](int channel) {
            Expr top = lerp(bounded_source(sx0, sy0, channel),
                            bounded_source(sx0 + 1, sy0, channel), stx);
            Expr bottom = lerp(bounded_source(sx0, sy0 + 1, channel),
                               bounded_source(sx0 + 1, sy0 + 1, channel), stx);
            Expr bilinear = finite_or_zero(lerp(top, bottom, sty));
            auto row_catmull = [&](Expr row_y) {
                return bounded_source(sx0 - 1, row_y, channel) * cwx0 +
                       bounded_source(sx0, row_y, channel) * cwx1 +
                       bounded_source(sx0 + 1, row_y, channel) * cwx2 +
                       bounded_source(sx0 + 2, row_y, channel) * cwx3;
            };
            Expr catmull = finite_or_zero(
                row_catmull(sy0 - 1) * cwy0 + row_catmull(sy0) * cwy1 +
                row_catmull(sy0 + 1) * cwy2 + row_catmull(sy0 + 2) * cwy3);
            return select(has_warp, max(catmull, 0.0f), bilinear);
        };

        Expr r = cast<uint32_t>(clamp(linear_to_srgb(source_sample(0)), 0.0f, 1.0f) * 255.0f + 0.5f);
        Expr g = cast<uint32_t>(clamp(linear_to_srgb(source_sample(1)), 0.0f, 1.0f) * 255.0f + 0.5f);
        Expr b = cast<uint32_t>(clamp(linear_to_srgb(source_sample(2)), 0.0f, 1.0f) * 255.0f + 0.5f);
        Expr a = cast<uint32_t>(clamp(source_sample(3), 0.0f, 1.0f) * 255.0f + 0.5f);
        frame(x, y) = r | (g << 8) | (b << 16) | (a << 24);

        source.dim(2).set_bounds(0, 4).set_stride(1);
        source.dim(0).set_stride(4);
        warp.dim(2).set_bounds(0, 2).set_stride(1);
        warp.dim(0).set_stride(2);
        source.set_estimates({{0, 1024}, {0, 768}, {0, 4}});
        warp.set_estimates({{0, 512}, {0, 512}, {0, 2}});
        frame.set_estimates({{0, 1024}, {0, 768}});
        if (get_target().has_gpu_feature()) {
            Var xo{"xo"}, yo{"yo"}, xi{"xi"}, yi{"yi"};
            frame.gpu_tile(x, y, xo, yo, xi, yi, 16, 16,
                           TailStrategy::GuardWithIf);
        } else {
            Var xo{"xo_cpu"}, xi{"xi_cpu"};
            frame.split(x, xo, xi, 16, TailStrategy::GuardWithIf)
                .parallel(y)
                .vectorize(xi);
        }
    }
};

}  // namespace

HALIDE_REGISTER_GENERATOR(ByteSidecarCache, pm_u4_byte_sidecar_cache)
HALIDE_REGISTER_GENERATOR(FloatSidecarCache, pm_u4_float_sidecar_cache)
HALIDE_REGISTER_GENERATOR(MaskCache, pm_u4_mask_cache)
HALIDE_REGISTER_GENERATOR(RenderGeometry, pm_u4_render_geometry)
