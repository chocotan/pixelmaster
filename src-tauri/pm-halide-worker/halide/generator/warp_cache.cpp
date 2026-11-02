#include "Halide.h"

using namespace Halide;

namespace {

constexpr int kMaximumAnchors = 512;
constexpr float kMaximumDisplacementFraction = 0.02f;
constexpr int kAnchorsPerFace = 64;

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
        Var x{"x"}, y{"y"}, c{"c"}, face{"face"};
        Expr valid_count = clamp(anchor_count, 0, kMaximumAnchors);
        Expr minimum_extent = cast<float>(min(source_width, source_height));
        RDom point(0, kAnchorsPerFace, "face_point");
        Expr row = face * kAnchorsPerFace + point.x;
        Expr ax = finite_or_zero(anchors(0, row)) * cast<float>(source_width);
        Expr ay = finite_or_zero(anchors(1, row)) * cast<float>(source_height);
        Expr present = row < valid_count &&
            (anchors(0, row) != 0.0f || anchors(1, row) != 0.0f ||
             anchors(2, row) != 0.0f || anchors(3, row) != 0.0f);
        Func bounds{"face_anchor_bounds"};
        bounds(face) = Tuple(1e20f, 1e20f, -1e20f, -1e20f, 0);
        bounds(face) = Tuple(min(bounds(face)[0], select(present, ax, 1e20f)),
                             min(bounds(face)[1], select(present, ay, 1e20f)),
                             max(bounds(face)[2], select(present, ax, -1e20f)),
                             max(bounds(face)[3], select(present, ay, -1e20f)),
                             bounds(face)[4] + cast<int>(present));
        bounds.bound(face, 0, kMaximumAnchors / kAnchorsPerFace);
        Expr gx = (cast<float>(x) + 0.5f) * cast<float>(source_width) /
                  cast<float>(warp.dim(0).extent());
        Expr gy = (cast<float>(y) + 0.5f) * cast<float>(source_height) /
                  cast<float>(warp.dim(1).extent());

        RDom r(0, kMaximumAnchors, "anchor");
        Expr group = r.x / kAnchorsPerFace;
        Expr active = r.x < valid_count && bounds(group)[4] >= 3 &&
            (anchors(0, r.x) != 0.0f || anchors(1, r.x) != 0.0f ||
             anchors(2, r.x) != 0.0f || anchors(3, r.x) != 0.0f);
        Expr span = max(bounds(group)[2] - bounds(group)[0],
                        bounds(group)[3] - bounds(group)[1]);
        Expr radius = max(min(span * 0.35f, minimum_extent * 0.20f), 8.0f);
        Expr maximum_move = min(max(minimum_extent * kMaximumDisplacementFraction, 1.0f),
                                radius * 0.10f);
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
        Expr support = max(1.0f - distance2 / (radius * radius), 0.0f);
        Expr weight = select(active, support * support * support, 0.0f);

        Func sums{"warp_sums"};
        sums(x, y) = Tuple(0.0f, 0.0f, 0.0f, 0.0f);
        sums(x, y) = Tuple(sums(x, y)[0] + weight,
                           sums(x, y)[1] + weight * dx,
                           sums(x, y)[2] + weight * dy,
                           max(sums(x, y)[3], weight));

        Expr sum_weight = sums(x, y)[0];
        // Fade to identity independently of how many nearby controls were selected.
        Expr influence = sums(x, y)[3];
        Expr displacement_x = finite_or_zero(sums(x, y)[1] / max(sum_weight, 0.000001f));
        Expr displacement_y = finite_or_zero(sums(x, y)[2] / max(sum_weight, 0.000001f));
        Expr value = select(c == 0, displacement_x, displacement_y) * influence;
        warp(x, y, c) = value;

        anchors.dim(0).set_bounds(0, 4).set_stride(1);
        anchors.dim(1).set_stride(4);
        warp.dim(2).set_bounds(0, 2).set_stride(1);
        warp.dim(0).set_stride(2);
        anchors.set_estimates({{0, 4}, {0, 64}});
        warp.set_estimates({{0, 512}, {0, 512}, {0, 2}});

        if (get_target().has_gpu_feature()) {
            Var xo{"xo"}, yo{"yo"}, xi{"xi"}, yi{"yi"};
            bounds.compute_root().gpu_blocks(face);
            bounds.update().gpu_blocks(face);
            warp.gpu_tile(x, y, xo, yo, xi, yi, 16, 16,
                          TailStrategy::GuardWithIf).unroll(c);
            sums.compute_at(warp, xi);
        } else {
            bounds.compute_root();
            warp.vectorize(x, 8, TailStrategy::GuardWithIf).parallel(y).unroll(c);
        }
    }
};

}  // namespace

HALIDE_REGISTER_GENERATOR(WarpBuild, pm_u4_warp_build)
