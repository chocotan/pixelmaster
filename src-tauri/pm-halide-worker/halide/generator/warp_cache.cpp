#include "Halide.h"

using namespace Halide;

namespace {

constexpr int kMaximumAnchors = 512;
constexpr float kMaximumDisplacementFraction = 0.02f;
constexpr float kInfluenceRadiusFraction = 0.20f;

Expr finite_or_zero(Expr value) {
    return select(is_nan(value) || abs(value) > 65504.0f, 0.0f, value);
}

class WarpBuild : public Generator<WarpBuild> {
public:
    Input<Buffer<float, 2>> anchors{"anchors"};  // [origin.x, origin.y, target.x, target.y] x N
    Input<int32_t> anchor_count{"anchor_count"};
    Input<int32_t> source_width{"source_width"};
    Input<int32_t> source_height{"source_height"};
    Output<Buffer<float, 3>> warp{"warp"};

    void generate() {
        Var x{"x"}, y{"y"}, c{"c"};
        Expr valid_count = clamp(anchor_count, 0, kMaximumAnchors);
        Expr minimum_extent = cast<float>(min(source_width, source_height));
        // Validation envelope: broad 20%-of-frame influence with every anchor move
        // capped to 2% prevents a local Jacobian from crossing the 0.2 floor.
        Expr maximum_move = max(minimum_extent * kMaximumDisplacementFraction, 1.0f);
        Expr radius = max(minimum_extent * kInfluenceRadiusFraction, 8.0f);
        Expr gx = (cast<float>(x) + 0.5f) * cast<float>(source_width) /
                  cast<float>(warp.dim(0).extent());
        Expr gy = (cast<float>(y) + 0.5f) * cast<float>(source_height) /
                  cast<float>(warp.dim(1).extent());

        RDom r(0, kMaximumAnchors, "anchor");
        Expr active = r.x < valid_count;
        Expr ox = finite_or_zero(anchors(0, r.x)) * cast<float>(source_width);
        Expr oy = finite_or_zero(anchors(1, r.x)) * cast<float>(source_height);
        Expr dx = finite_or_zero(anchors(2, r.x) - anchors(0, r.x)) *
                  cast<float>(source_width);
        Expr dy = finite_or_zero(anchors(3, r.x) - anchors(1, r.x)) *
                  cast<float>(source_height);
        Expr magnitude = sqrt(dx * dx + dy * dy);
        Expr scale = min(1.0f, maximum_move / max(magnitude, 0.0001f));
        dx *= scale;
        dy *= scale;
        Expr distance2 = (gx - ox) * (gx - ox) + (gy - oy) * (gy - oy);
        Expr weight = select(active, exp(-distance2 / (2.0f * radius * radius)), 0.0f);

        Func sums{"warp_sums"};
        sums(x, y) = Tuple(0.0f, 0.0f, 0.0f);
        sums(x, y) = Tuple(sums(x, y)[0] + weight,
                           sums(x, y)[1] + weight * dx,
                           sums(x, y)[2] + weight * dy);

        Expr enough = valid_count >= 3;
        Expr sum_weight = sums(x, y)[0];
        Expr influence = sum_weight / (sum_weight + 0.05f);
        Expr displacement_x = finite_or_zero(sums(x, y)[1] / max(sum_weight, 0.000001f));
        Expr displacement_y = finite_or_zero(sums(x, y)[2] / max(sum_weight, 0.000001f));
        Expr value = select(c == 0, displacement_x, displacement_y) * influence;
        warp(x, y, c) = select(enough, value, 0.0f);

        anchors.dim(0).set_bounds(0, 4).set_stride(1);
        anchors.dim(1).set_stride(4);
        warp.dim(2).set_bounds(0, 2).set_stride(1);
        warp.dim(0).set_stride(2);
        anchors.set_estimates({{0, 4}, {0, 64}});
        warp.set_estimates({{0, 512}, {0, 512}, {0, 2}});

        if (get_target().has_gpu_feature()) {
            Var xo{"xo"}, yo{"yo"}, xi{"xi"}, yi{"yi"};
            warp.gpu_tile(x, y, xo, yo, xi, yi, 16, 16,
                          TailStrategy::GuardWithIf).unroll(c);
            sums.compute_at(warp, xi);
        } else {
            warp.vectorize(x, 8, TailStrategy::GuardWithIf).parallel(y).unroll(c);
        }
    }
};

}  // namespace

HALIDE_REGISTER_GENERATOR(WarpBuild, pm_u4_warp_build)
