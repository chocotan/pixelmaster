#include "Halide.h"

using namespace Halide;

namespace {

constexpr int kSampleOffsets = 32;
constexpr int kColorChannels = 3;
constexpr int kParameterBranches = 64;
constexpr int kSampleSpacing = 7;
constexpr int kWarpRadius = 4;
constexpr int kMaximumHalo = 32;
constexpr int kInpaintAtlasExtent = 2048;
static_assert(4 * kSampleSpacing + kWarpRadius == kMaximumHalo);

class PixelMasterU1Candidate : public Generator<PixelMasterU1Candidate> {
public:
    Input<Buffer<float, 3>> source{"source"};
    Input<Buffer<float, 3>> masks{"masks"};
    Input<Buffer<float, 2>> detail_guide{"detail_guide"};
    Input<Buffer<float, 2>> dehaze_guide{"dehaze_guide"};
    Input<Buffer<float, 3>> warp{"warp"};
    Input<Buffer<float, 2>> curves{"curves"};
    Input<Buffer<float, 2>> hsl_lut{"hsl_lut"};
    Input<Buffer<float, 2>> color_lut{"color_lut"};
    Input<Buffer<float, 2>> grading_lut{"grading_lut"};
    Input<Buffer<float, 2>> grain_table{"grain_table"};
    Input<Buffer<uint8_t, 3>> inpaint_atlas{"inpaint_atlas"};
    Input<Buffer<float, 2>> patch_mask{"patch_mask"};
    Input<Buffer<float, 2>> face_mask{"face_mask"};
    Input<Buffer<float, 1>> metadata{"metadata"};
    Input<Buffer<float, 1>> params{"params"};
    Output<Buffer<uint32_t, 2>> output{"output"};

    void generate() {
        Var x{"x"}, y{"y"}, c{"c"};
        Func src = BoundaryConditions::repeat_edge(source);
        Func mask = BoundaryConditions::repeat_edge(masks);
        Func detail = BoundaryConditions::repeat_edge(detail_guide);
        Func dehaze = BoundaryConditions::repeat_edge(dehaze_guide);
        Func warp_field = BoundaryConditions::repeat_edge(warp);
        Func patch = BoundaryConditions::repeat_edge(patch_mask);
        Func face = BoundaryConditions::repeat_edge(face_mask);

        Expr warp_x = cast<int32_t>(clamp(warp_field(x, y, 0), -1.0f, 1.0f) * kWarpRadius);
        Expr warp_y = cast<int32_t>(clamp(warp_field(x, y, 1), -1.0f, 1.0f) * kWarpRadius);
        RDom sample_domain(0, kSampleOffsets, "sample_domain");
        Func neighborhood{"neighborhood"};
        neighborhood(x, y, c) = 0.0f;
        Expr sample = sample_domain.x;
        Expr dx = ((sample % 9) - 4) * kSampleSpacing;
        Expr dy = ((sample / 4) - 4) * kSampleSpacing;
        neighborhood(x, y, c) += src(x + warp_x + dx, y + warp_y + dy, c);

        Expr center = src(x + warp_x, y + warp_y, c);
        center = select(is_nan(center) || abs(center) > 65504.0f, 0.0f, center);
        Expr subject = clamp(mask(x, y, 0), 0.0f, 1.0f);
        Expr background = clamp(mask(x, y, 1), 0.0f, 1.0f);
        Expr guide = clamp(detail(x, y) * 0.65f + dehaze(x, y) * 0.35f, 0.0f, 1.0f);
        Expr restored = cast<float>(inpaint_atlas(x % kInpaintAtlasExtent,
                                                   y % kInpaintAtlasExtent, c)) /
                        255.0f;
        Expr restore_mix = clamp(patch(x, y), 0.0f, 1.0f) * 0.05f;
        Expr value = lerp(center, neighborhood(x, y, c) / cast<float>(kSampleOffsets), guide * 0.2f);
        value = lerp(value, restored, restore_mix);
        value *= pow(2.0f, clamp(params(0), -4.0f, 4.0f));

        Expr curve_term = curves((x + y) % 64, c) + hsl_lut((x * 3 + y) % 64, c);
        Expr color_term = color_lut((x + y * 5) % 64, c) + grading_lut((x * 7 + y) % 64, c);
        Expr portrait = clamp(face(x, y), 0.0f, 1.0f) * subject;
        Expr source_scale = max(metadata(0), 0.0001f);
        value = value / source_scale + (curve_term + color_term) * 0.002f;
        value += portrait * metadata(1) * 0.002f;
        value += background * metadata(2) * 0.001f;

        RDom branch_domain(0, kParameterBranches, "branch_domain");
        Func branch_sum{"branch_sum"};
        branch_sum(x, y, c) = 0.0f;
        Expr branch = branch_domain.x;
        Expr control = clamp(params(branch), -2.0f, 2.0f);
        Expr signed_delta = cast<float>((branch % 7) - 3) * 0.00008f;
        branch_sum(x, y, c) += select(
            control > cast<float>((branch % 5) - 2) * 0.25f,
            signed_delta * control,
            -signed_delta * 0.25f);
        value += branch_sum(x, y, c);

        Expr grain = grain_table(x % 256, y % 256) - 0.5f;
        value += grain * params(63) * 0.002f;
        value = select(is_nan(value) || abs(value) > 65504.0f, 0.0f, value);
        value = clamp((value - 0.46135613f) * (1.0f + params(1)) + 0.46135613f,
                      0.0f, 1.0f);

        Func filtered{"filtered"};
        filtered(x, y, c) = value;
        Expr r = cast<uint32_t>(filtered(x, y, 0) * 255.0f + 0.5f);
        Expr g = cast<uint32_t>(filtered(x, y, 1) * 255.0f + 0.5f);
        Expr b = cast<uint32_t>(filtered(x, y, 2) * 255.0f + 0.5f);
        output(x, y) = r | (g << 8) | (b << 16) | (cast<uint32_t>(255) << 24);

        source.dim(2).set_bounds(0, kColorChannels).set_stride(1);
        source.dim(0).set_stride(3);
        masks.dim(2).set_bounds(0, 2).set_stride(1);
        masks.dim(0).set_stride(2);
        warp.dim(2).set_bounds(0, 2).set_stride(1);
        warp.dim(0).set_stride(2);
        inpaint_atlas.dim(2).set_bounds(0, 4).set_stride(1);
        inpaint_atlas.dim(0).set_stride(4);
        params.dim(0).set_bounds(0, 64);
        metadata.dim(0).set_bounds(0, 16384);

        source.set_estimates({{0, 768}, {0, 512}, {0, 3}});
        masks.set_estimates({{0, 512}, {0, 512}, {0, 2}});
        detail_guide.set_estimates({{0, 512}, {0, 512}});
        dehaze_guide.set_estimates({{0, 512}, {0, 512}});
        warp.set_estimates({{0, 512}, {0, 512}, {0, 2}});
        curves.set_estimates({{0, 64}, {0, 4}});
        hsl_lut.set_estimates({{0, 64}, {0, 4}});
        color_lut.set_estimates({{0, 64}, {0, 4}});
        grading_lut.set_estimates({{0, 64}, {0, 4}});
        grain_table.set_estimates({{0, 256}, {0, 256}});
        inpaint_atlas.set_estimates({{0, kInpaintAtlasExtent}, {0, kInpaintAtlasExtent}, {0, 4}});
        patch_mask.set_estimates({{0, 512}, {0, 512}});
        face_mask.set_estimates({{0, 512}, {0, 512}});
        metadata.set_estimates({{0, 16384}});
        params.set_estimates({{0, 64}});
        output.set_estimates({{0, 768}, {0, 512}});

        if (get_target().has_gpu_feature()) {
            Var xo{"xo"}, yo{"yo"}, xi{"xi"}, yi{"yi"};
            output.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 16, 16,
                                           TailStrategy::GuardWithIf);
            neighborhood.compute_at(output, xi);
            branch_sum.compute_at(output, xi);
            filtered.compute_at(output, xi).unroll(c);
        } else {
            output.compute_root()
                .vectorize(x, 16, TailStrategy::GuardWithIf)
                .parallel(y);
        }
    }
};

}  // namespace

HALIDE_REGISTER_GENERATOR(PixelMasterU1Candidate, pm_u1_candidate)
