#include "Halide.h"

#include <tuple>
#include <utility>

using namespace Halide;

namespace {

constexpr int kMaximumAnchors = 512;
constexpr int kAnchorsPerFace = 64;
constexpr int kMaxFaces = kMaximumAnchors / kAnchorsPerFace;
constexpr float kMaximumDisplacementFraction = 0.0198f;
constexpr float kDivisionPadding = 0.00001f;
constexpr int kPixCakeHeaderRows = 4;
constexpr int kPixCakeMaxOps = 28;
constexpr float kPixCakeSentinel = -5.0f;

Expr finite_or_zero(Expr value) {
    return select(is_nan(value) || abs(value) > 65504.0f, 0.0f, value);
}

Expr cal_border_weight(Expr diff_sq) {
    Expr ref = diff_sq + 0.00001f;
    return 1.0f / (ref * ref);
}

std::pair<Expr, Expr> cal_rigid_step(Expr ddx, Expr ddy, Expr vx, Expr vy,
                                     Expr ax, Expr ay) {
    // PixCake MovePointMLS.frag lines 100-111:
    // trans_mat = mat2(d.x, d.y, d.y, -d.x);
    // trans_mat_add = mat2(a.x, -a.y, a.y, a.x);
    // step = (trans_mat * v) * trans_mat_add  (row-vector product).
    Expr tx = ddx * vx + ddy * vy;
    Expr ty = ddy * vx - ddx * vy;
    return {tx * ax - ty * ay, tx * ay + ty * ax};
}

class WarpBuild : public Generator<WarpBuild> {
public:
    Input<Buffer<float, 2>> anchors{"anchors"};  // [dst_u, dst_v, src_u, src_v] x N
    Input<int32_t> anchor_count{"anchor_count"};
    Input<int32_t> source_width{"source_width"};
    Input<int32_t> source_height{"source_height"};
    Output<Buffer<float, 3>> warp{"warp"};

    void generate() {
        Var x{"x"}, y{"y"}, c{"c"}, face{"face"};
        Expr row_extent = anchors.dim(1).extent();
        Expr valid_count = clamp(anchor_count, 0, min(kMaximumAnchors, row_extent));
        Expr safe_row_max = max(row_extent - 1, 0);
        auto safe_anchor = [&](Expr c_idx, Expr r_idx) {
            return finite_or_zero(anchors(c_idx, clamp(r_idx, 0, safe_row_max)));
        };
        Expr sw = cast<float>(source_width);
        Expr sh = cast<float>(source_height);
        Expr minimum_extent = cast<float>(min(source_width, source_height));

        RDom point(0, kAnchorsPerFace, "face_point");
        Expr row = face * kAnchorsPerFace + point.x;
        Expr face_base = (row / kAnchorsPerFace) * kAnchorsPerFace;
        Expr face_is_mode_a = safe_anchor(0, face_base) >= kPixCakeSentinel;
        Expr ax = finite_or_zero(anchors(0, row)) * sw;
        Expr ay = finite_or_zero(anchors(1, row)) * sh;
        Expr present = row < valid_count && face_is_mode_a &&
            (anchors(0, row) != 0.0f || anchors(1, row) != 0.0f ||
             anchors(2, row) != 0.0f || anchors(3, row) != 0.0f);
        Func bounds{"face_anchor_bounds"};
        bounds(face) = Tuple(1e20f, 1e20f, -1e20f, -1e20f, 0);
        bounds(face) = Tuple(min(bounds(face)[0], select(present, ax, 1e20f)),
                             min(bounds(face)[1], select(present, ay, 1e20f)),
                             max(bounds(face)[2], select(present, ax, -1e20f)),
                             max(bounds(face)[3], select(present, ay, -1e20f)),
                             bounds(face)[4] + cast<int>(present));
        bounds.bound(face, 0, kMaxFaces);

        Expr gx = (cast<float>(x) + 0.5f) * sw / cast<float>(warp.dim(0).extent());
        Expr gy = (cast<float>(y) + 0.5f) * sh / cast<float>(warp.dim(1).extent());

        auto face_roi = [&](Expr g) {
            Expr min_x = bounds(g)[0];
            Expr min_y = bounds(g)[1];
            Expr max_x = bounds(g)[2];
            Expr max_y = bounds(g)[3];
            Expr count = bounds(g)[4];
            Expr span = max(max_x - min_x, max_y - min_y);
            Expr pad = max(min(span * 0.35f, minimum_extent * 0.20f), 8.0f);
            Expr max_move = min(max(minimum_extent * kMaximumDisplacementFraction, 1.0f),
                                pad * 0.16f);
            Expr rx0 = min_x - pad;
            Expr ry0 = min_y - pad;
            Expr rw = max((max_x - min_x) + 2.0f * pad, 16.0f);
            Expr rh = max((max_y - min_y) + 2.0f * pad, 16.0f);
            Expr rscale = max(rw, rh);
            Expr uw = rw / rscale;
            Expr uh = rh / rscale;
            Expr in_roi = (count >= 3) && (gx > rx0) && (gx < rx0 + rw) &&
                          (gy > ry0) && (gy < ry0 + rh);
            Expr cx = clamp((gx - rx0) / rscale, 0.0f, uw);
            Expr cy = clamp((gy - ry0) / rscale, 0.0f, uh);
            return std::make_tuple(rx0, ry0, rw, rh, rscale, uw, uh, max_move,
                                   in_roi, cx, cy);
        };

        auto ctrl_point = [&](Expr g, Expr pt_idx, Expr rx0, Expr ry0,
                              Expr rscale, Expr max_move, Expr in_roi) {
            Expr r_idx = g * kAnchorsPerFace + pt_idx;
            Expr active = in_roi && (r_idx < valid_count) &&
                (anchors(0, r_idx) != 0.0f || anchors(1, r_idx) != 0.0f ||
                 anchors(2, r_idx) != 0.0f || anchors(3, r_idx) != 0.0f);
            Expr ox = finite_or_zero(anchors(0, r_idx)) * sw;
            Expr oy = finite_or_zero(anchors(1, r_idx)) * sh;
            Expr dx = finite_or_zero(anchors(2, r_idx) - anchors(0, r_idx)) * sw;
            Expr dy = finite_or_zero(anchors(3, r_idx) - anchors(1, r_idx)) * sh;
            Expr mag = sqrt(dx * dx + dy * dy);
            Expr sc = min(1.0f, max_move / max(mag, 0.0001f));
            Expr dcx = (ox - rx0) / rscale;
            Expr dcy = (oy - ry0) / rscale;
            Expr scx = (ox + dx * sc - rx0) / rscale;
            Expr scy = (oy + dy * sc - ry0) / rscale;
            return std::make_tuple(active, dcx, dcy, scx, scy);
        };

        // Pass 1 of PixCake MovePointMLS.frag RunM: weighted src/dst centroids + 4 ENABLE_BORDER_PRESERV pins.
        Func mls_centroids{"mls_centroids"};
        {
            auto [rx0, ry0, rw, rh, rscale, uw, uh, max_move, in_roi, cx, cy] =
                face_roi(face);
            Expr top_w = cal_border_weight(cy * cy);
            Expr left_w = cal_border_weight(cx * cx);
            Expr right_w = cal_border_weight((cx - uw) * (cx - uw));
            Expr bottom_w = cal_border_weight((cy - uh) * (cy - uh));
            Expr bsx = cx * top_w + uw * right_w + cx * bottom_w;
            Expr bsy = cy * left_w + cy * right_w + uh * bottom_w;
            Expr bw_sum = top_w + left_w + right_w + bottom_w;

            mls_centroids(x, y, face) = Tuple(
                select(in_roi, bsx, 0.0f),
                select(in_roi, bsy, 0.0f),
                select(in_roi, bsx, 0.0f),
                select(in_roi, bsy, 0.0f),
                select(in_roi, bw_sum, 0.0f));

            RDom p1(0, kAnchorsPerFace, "mls_pass1");
            auto [active, dcx, dcy, scx, scy] =
                ctrl_point(face, p1.x, rx0, ry0, rscale, max_move, in_roi);
            Expr dfx = cx - dcx;
            Expr dfy = cy - dcy;
            Expr wref = dfx * dfx + dfy * dfy + 0.0001f;
            Expr cw = select(active, 3.0f / (wref * wref), 0.0f);
            mls_centroids(x, y, face) = Tuple(
                mls_centroids(x, y, face)[0] + scx * cw,
                mls_centroids(x, y, face)[1] + scy * cw,
                mls_centroids(x, y, face)[2] + dcx * cw,
                mls_centroids(x, y, face)[3] + dcy * cw,
                mls_centroids(x, y, face)[4] + cw);
        }

        // Pass 2 of PixCake MovePointMLS.frag RunM: rigid transformation vector + CalBorderTransVec.
        Func mls_trans{"mls_trans"};
        {
            auto [rx0, ry0, rw, rh, rscale, uw, uh, max_move, in_roi, cx, cy] =
                face_roi(face);
            Expr sum_w = mls_centroids(x, y, face)[4] + kDivisionPadding;
            Expr dstar_x = mls_centroids(x, y, face)[2] / sum_w;
            Expr dstar_y = mls_centroids(x, y, face)[3] / sum_w;
            Expr ddx = cx - dstar_x;
            Expr ddy = cy - dstar_y;

            Expr top_w = cal_border_weight(cy * cy);
            Expr left_w = cal_border_weight(cx * cx);
            Expr right_w = cal_border_weight((cx - uw) * (cx - uw));
            Expr bottom_w = cal_border_weight((cy - uh) * (cy - uh));

            auto [top_tx, top_ty] = cal_rigid_step(
                ddx, ddy, cx - dstar_x, -dstar_y, cx - dstar_x, -dstar_y);
            auto [left_tx, left_ty] = cal_rigid_step(
                ddx, ddy, -dstar_x, cy - dstar_y, -dstar_x, cy - dstar_y);
            auto [right_tx, right_ty] = cal_rigid_step(
                ddx, ddy, uw - dstar_x, cy - dstar_y, uw - dstar_x, cy - dstar_y);
            auto [bot_tx, bot_ty] = cal_rigid_step(
                ddx, ddy, cx - dstar_x, uh - dstar_y, cx - dstar_x, uh - dstar_y);

            Expr btvx = top_w * top_tx + left_w * left_tx +
                        right_w * right_tx + bottom_w * bot_tx;
            Expr btvy = top_w * top_ty + left_w * left_ty +
                        right_w * right_ty + bottom_w * bot_ty;

            mls_trans(x, y, face) = Tuple(select(in_roi, btvx, 0.0f),
                                          select(in_roi, btvy, 0.0f));

            RDom p2(0, kAnchorsPerFace, "mls_pass2");
            auto [active, dcx, dcy, scx, scy] =
                ctrl_point(face, p2.x, rx0, ry0, rscale, max_move, in_roi);
            Expr dfx = cx - dcx;
            Expr dfy = cy - dcy;
            Expr wref = dfx * dfx + dfy * dfy + 0.0001f;
            Expr cw = select(active, 3.0f / (wref * wref), 0.0f);
            // Deliberate PixCake MovePointMLS.frag line 109 convention: offsetSrcDst = src_ctrl - dst_star.
            auto [stx, sty] = cal_rigid_step(
                ddx, ddy, dcx - dstar_x, dcy - dstar_y, scx - dstar_x, scy - dstar_y);
            mls_trans(x, y, face) = Tuple(
                mls_trans(x, y, face)[0] + cw * stx,
                mls_trans(x, y, face)[1] + cw * sty);
        }

        // Accumulate rigid length-preserved MLS displacements across active faces.
        Func face_disp{"face_disp"};
        face_disp(x, y) = Tuple(0.0f, 0.0f);
        RDom f(0, kMaxFaces, "face_sum");
        f.where(bounds(f.x)[4] >= 3);
        {
            auto [rx0, ry0, rw, rh, rscale, uw, uh, max_move, in_roi, cx, cy] =
                face_roi(f.x);
            Expr sum_w = mls_centroids(x, y, f.x)[4] + kDivisionPadding;
            Expr sstar_x = mls_centroids(x, y, f.x)[0] / sum_w;
            Expr sstar_y = mls_centroids(x, y, f.x)[1] / sum_w;
            Expr dstar_x = mls_centroids(x, y, f.x)[2] / sum_w;
            Expr dstar_y = mls_centroids(x, y, f.x)[3] / sum_w;
            Expr ddx = cx - dstar_x;
            Expr ddy = cy - dstar_y;
            Expr tvx = mls_trans(x, y, f.x)[0];
            Expr tvy = mls_trans(x, y, f.x)[1];
            Expr d_norm2 = ddx * ddx + ddy * ddy;
            Expr t_norm2 = tvx * tvx + tvy * tvy;
            Expr ratio = sqrt(max(d_norm2, 0.0f) / (t_norm2 + kDivisionPadding));
            Expr raw_rx = (sstar_x + tvx * ratio - cx) * rscale;
            Expr raw_ry = (sstar_y + tvy * ratio - cy) * rscale;

            Expr ux = (gx - rx0) / rw;
            Expr uy = (gy - ry0) / rh;
            Expr edge_t = clamp(min(min(ux, 1.0f - ux), min(uy, 1.0f - uy)) / 0.15f,
                                0.0f, 1.0f);
            Expr smooth = edge_t * edge_t * (3.0f - 2.0f * edge_t);
            Expr rx = finite_or_zero(raw_rx * smooth);
            Expr ry = finite_or_zero(raw_ry * smooth);
            Expr rmag = sqrt(rx * rx + ry * ry);
            Expr rsc = min(1.0f, max_move / max(rmag, 0.0001f));

            face_disp(x, y) = Tuple(
                face_disp(x, y)[0] + select(in_roi, rx * rsc, 0.0f),
                face_disp(x, y)[1] + select(in_roi, ry * rsc, 0.0f));
        }

        // Mode B (PixCake analytical EyeRefine + Local_Warp + feature protection).
        Func pix_face_info{"pix_face_info"};
        {
            Expr hdr_row = face * kAnchorsPerFace;
            Expr is_b = (hdr_row + kPixCakeHeaderRows < valid_count) &&
                        (safe_anchor(0, hdr_row) < kPixCakeSentinel);
            Expr raw_c = safe_anchor(2, hdr_row);
            Expr raw_s = safe_anchor(3, hdr_row);
            Expr rlen = sqrt(raw_c * raw_c + raw_s * raw_s);
            Expr c_dir = select(rlen > 1e-4f, raw_c / rlen, 1.0f);
            Expr s_dir = select(rlen > 1e-4f, raw_s / rlen, 0.0f);
            Expr n_ops = select(
                is_b,
                clamp(cast<int>(round(safe_anchor(1, hdr_row))), 0, kPixCakeMaxOps),
                0);
            pix_face_info(face) = Tuple(select(is_b, 1, 0), n_ops, c_dir, s_dir);
            pix_face_info.bound(face, 0, kMaxFaces);
        }

        Expr active_faces = clamp(
            (valid_count + kAnchorsPerFace - 1) / kAnchorsPerFace, 0, kMaxFaces);
        Func pix_state{"pix_state"};
        pix_state(x, y) = Tuple(gx, gy);
        RDom pstep(0, kPixCakeMaxOps, 0, kMaxFaces, "pix_step");
        pstep.where(pstep.y < active_faces &&
                    pix_face_info(pstep.y)[0] != 0 &&
                    pstep.x < pix_face_info(pstep.y)[1] &&
                    pstep.y * kAnchorsPerFace + kPixCakeHeaderRows + 2 * pstep.x + 1 <
                        valid_count);
        {
            Expr g = pstep.y;
            Expr op_idx = pstep.x;
            Expr fbase = g * kAnchorsPerFace;
            Expr rowA = fbase + kPixCakeHeaderRows + 2 * op_idx;
            Expr rowB = rowA + 1;

            Expr cos_t = pix_face_info(g)[2];
            Expr sin_t = pix_face_info(g)[3];

            Expr op_type = safe_anchor(0, rowA);
            Expr cx = safe_anchor(1, rowA) * sw;
            Expr cy = safe_anchor(2, rowA) * sh;
            Expr pmask = clamp(cast<int>(round(safe_anchor(3, rowA))), 0, 15);

            Expr rx = max(abs(safe_anchor(0, rowB)) * minimum_extent, 1e-3f);
            Expr ry = max(abs(safe_anchor(1, rowB)) * minimum_extent, 1e-3f);
            Expr param2 = safe_anchor(2, rowB);
            Expr param3 = safe_anchor(3, rowB);

            Expr px = pix_state(x, y)[0];
            Expr py = pix_state(x, y)[1];
            Expr dxp = px - cx;
            Expr dyp = py - cy;
            Expr lx = dxp * cos_t + dyp * sin_t;
            Expr ly = -dxp * sin_t + dyp * cos_t;
            Expr inv_rx = 1.0f / rx;
            Expr inv_ry = 1.0f / ry;
            Expr u = lx * inv_rx;
            Expr v = ly * inv_ry;
            Expr r2 = u * u + v * v;

            Expr op_is_scale = abs(op_type - 1.0f) < 0.25f;
            Expr op_is_push = abs(op_type - 2.0f) < 0.25f;
            Expr inside = (r2 < 1.0f) && (op_is_scale || op_is_push);

            // OP_SCALE: EyeRefine_Liquid / nose_size / mouth_size / face_small.
            Expr strength = clamp(param2, -0.25f, 0.25f);
            Expr edge_s = max(1.0f - r2, 0.0f);
            Expr scale_delta = -strength * edge_s * edge_s;
            Expr rdx_scale = dxp * scale_delta;
            Expr rdy_scale = dyp * scale_delta;

            // OP_PUSH: PixCake Local_WarpTranslate smooth push kernel.
            Expr push_dx = param2 * minimum_extent;
            Expr push_dy = param3 * minimum_extent;
            Expr plx = push_dx * cos_t + push_dy * sin_t;
            Expr ply = -push_dx * sin_t + push_dy * cos_t;
            Expr du = clamp(plx * inv_rx, -0.40f, 0.40f);
            Expr dv = clamp(ply * inv_ry, -0.40f, 0.40f);
            Expr edge_p = max(1.0f - r2, 0.0f);
            Expr msq = (u - du) * (u - du) + (v - dv) * (v - dv);
            Expr factor = edge_p / (msq + edge_p + 1e-6f);
            Expr w_push = factor * factor;
            Expr rdx_push = -w_push * push_dx;
            Expr rdy_push = -w_push * push_dy;

            Expr rdx = select(op_is_scale, rdx_scale, rdx_push);
            Expr rdy = select(op_is_scale, rdy_scale, rdy_push);

            // Two-sided USE_MASK_SRC_PROTECT around eyes, nose, and mouth ovals.
            auto eval_keep = [&](Expr sx, Expr sy) {
                Expr prod = 1.0f;
                for (int z = 0; z < 3; ++z) {
                    Expr bit_on = ((pmask / (1 << z)) % 2) != 0;
                    Expr zrow = fbase + 1 + z;
                    Expr zcx = safe_anchor(0, zrow) * sw;
                    Expr zcy = safe_anchor(1, zrow) * sh;
                    Expr zrx = safe_anchor(2, zrow) * minimum_extent;
                    Expr zry = safe_anchor(3, zrow) * minimum_extent;
                    Expr zlx = (sx - zcx) * cos_t + (sy - zcy) * sin_t;
                    Expr zly = -(sx - zcx) * sin_t + (sy - zcy) * cos_t;
                    Expr inv_zrx = 1.0f / max(zrx, 1e-3f);
                    Expr inv_zry = 1.0f / max(zry, 1e-3f);
                    Expr zd2 = (zlx * inv_zrx) * (zlx * inv_zrx) +
                               (zly * inv_zry) * (zly * inv_zry);
                    Expr zt = clamp((zd2 - 0.8464f) / (2.0164f - 0.8464f), 0.0f, 1.0f);
                    Expr zkeep = select(bit_on && zrx > 1e-4f && zry > 1e-4f,
                                        zt * zt * (3.0f - 2.0f * zt), 1.0f);
                    prod = prod * zkeep;
                }
                Expr prot_strength = select(pmask >= 8, 0.65f, 1.0f);
                return 1.0f - prot_strength * (1.0f - prod);
            };

            Expr w_dst = select(inside && (pmask % 8 != 0), eval_keep(px, py), 1.0f);
            Expr w_src = select(inside && (pmask % 8 != 0),
                                eval_keep(px + rdx * w_dst, py + rdy * w_dst), 1.0f);
            Expr w_eff = w_dst * w_src;

            pix_state(x, y) = Tuple(
                px + select(inside, finite_or_zero(rdx * w_eff), 0.0f),
                py + select(inside, finite_or_zero(rdy * w_eff), 0.0f));
        }

        Expr edge_pad = min(16.0f, minimum_extent * 0.015f);
        Expr border_dist = min(min(gx, sw - 1.0f - gx), min(gy, sh - 1.0f - gy));
        Expr border_t = clamp(border_dist / max(edge_pad, 1.0f), 0.0f, 1.0f);
        Expr border_smooth = border_t * border_t * (3.0f - 2.0f * border_t);
        Expr raw_pix_dx = finite_or_zero(pix_state(x, y)[0] - gx) * border_smooth;
        Expr raw_pix_dy = finite_or_zero(pix_state(x, y)[1] - gy) * border_smooth;
        Expr pix_mag = sqrt(raw_pix_dx * raw_pix_dx + raw_pix_dy * raw_pix_dy);
        Expr max_pix_move = max(minimum_extent * 0.12f, 2.0f);
        Expr pix_scale = min(1.0f, max_pix_move / max(pix_mag, 1e-4f));
        Expr pix_dx = raw_pix_dx * pix_scale;
        Expr pix_dy = raw_pix_dy * pix_scale;

        Expr total_dx = face_disp(x, y)[0] + pix_dx;
        Expr total_dy = face_disp(x, y)[1] + pix_dy;
        warp(x, y, c) = select(c == 0, total_dx, total_dy);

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
            pix_face_info.compute_root().gpu_blocks(face);
            warp.gpu_tile(x, y, xo, yo, xi, yi, 16, 16,
                          TailStrategy::GuardWithIf).unroll(c);
            face_disp.compute_at(warp, xi);
            pix_state.compute_at(warp, xi);
            mls_centroids.compute_at(face_disp, f);
            mls_trans.compute_at(face_disp, f);
        } else {
            bounds.compute_root();
            pix_face_info.compute_root();
            warp.vectorize(x, 8, TailStrategy::GuardWithIf).parallel(y).unroll(c);
            face_disp.compute_at(warp, x);
            pix_state.compute_at(warp, x);
            mls_centroids.compute_at(face_disp, f);
            mls_trans.compute_at(face_disp, f);
        }
    }
};

}  // namespace

HALIDE_REGISTER_GENERATOR(WarpBuild, pm_u4_warp_build)
