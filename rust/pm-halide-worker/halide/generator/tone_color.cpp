#include "../schedule/export.h"
#include "../schedule/preview.h"
#include "graph/common.h"
#include "graph/composition.h"
#include "graph/detail.h"
#include "graph/pixcake_lut_data.h"
#include "graph/portrait.h"
#include "graph/portraiture_cpu.h"
#include "graph/silkworm.h"
#include "graph/skin_translucency_curves.h"
#include "graph/skin_whiten.h"
#include "graph/teeth_whiten.h"

using namespace Halide;
using namespace pixelmaster::graph;

namespace {

class RenderToneColor : public Generator<RenderToneColor> {
public:
  GeneratorParam<bool> export_schedule{"export_schedule", false};
  GeneratorParam<bool> float_variant{"float_variant",false};
  GeneratorParam<bool> enable_portraiture{"enable_portraiture", false};
  GeneratorParam<bool> prepare_portraiture{"prepare_portraiture", false};
  GeneratorParam<bool> use_prepared_portraiture{"use_prepared_portraiture", false};
  Input<Buffer<uint8_t, 3>> *prepared_portraiture = nullptr;
  Input<Buffer<float, 3>> source{"source"};
  Input<Buffer<float, 3>> detail_guide{"detail_guide"};
  Input<Buffer<uint8_t, 3>> face_mask{"face_mask"};
  Input<Buffer<uint8_t, 3>> inpaint_atlas{"inpaint_atlas"};
  Input<Buffer<uint8_t, 2>> inpaint_lookup{"inpaint_lookup"};
  Input<Buffer<uint32_t, 2>> inpaint_metadata{"inpaint_metadata"};
  Input<Buffer<float, 3>> warp{"warp"};
  Input<Buffer<float, 3>> local_controls{"local_controls"};
  Input<Buffer<uint8_t, 3>> local_masks{"local_masks"};
  Input<Buffer<uint8_t, 3>> custom_masks{"custom_masks"};
  Input<Buffer<float, 1>> local_curve{"local_curve"};
  Input<Buffer<float, 1>> local_hsl{"local_hsl"};
  Input<int32_t> local_adjustment_count{"local_adjustment_count"};
  Input<Buffer<float, 1>> curves{"curves"};
  Input<int32_t> curve_samples{"curve_samples"};
  Input<Buffer<float, 1>> color_editor{"color_editor"};
  Input<int32_t> color_selection_count{"color_selection_count"};
  Input<Buffer<float, 1>> params{"params"};
  Input<int32_t> source_full_width{"source_full_width"};
  Input<int32_t> source_full_height{"source_full_height"};
  Input<int32_t> canvas_width{"canvas_width"};
  Input<int32_t> canvas_height{"canvas_height"};
  Input<int32_t> tile_origin_x{"tile_origin_x"};
  Input<int32_t> tile_origin_y{"tile_origin_y"};
  Output<Buffer<>> frame{"frame"};
  void configure() {
    frame.set_type(prepare_portraiture ? UInt(8) : (float_variant ? Float(32) : UInt(32)));
    frame.set_dimensions(prepare_portraiture || float_variant ? 3 : 2);
    if (use_prepared_portraiture)
      prepared_portraiture = add_input<Buffer<uint8_t, 3>>("prepared_portraiture");
  }

  void generate() {
    Var x{"x"}, y{"y"}, c{"c"};
    Func bounded_source = BoundaryConditions::repeat_edge(source);
    Func bounded_guide = BoundaryConditions::repeat_edge(detail_guide);
    Func bounded_face_mask = BoundaryConditions::repeat_edge(face_mask);
    Func bounded_inpaint_atlas =
        BoundaryConditions::constant_exterior(inpaint_atlas, cast<uint8_t>(0));
    Func bounded_inpaint_lookup =
        BoundaryConditions::constant_exterior(inpaint_lookup, cast<uint8_t>(0));
    Func bounded_warp = BoundaryConditions::repeat_edge(warp);
    Func bounded_controls = BoundaryConditions::repeat_edge(local_controls);
    Func bounded_local_masks = BoundaryConditions::repeat_edge(local_masks);
    Func bounded_custom_masks = BoundaryConditions::repeat_edge(custom_masks);
    auto p = [&](Expr index) { return finite_or_zero(params(index)); };
    Expr hdr=float_variant ? (p(1733)>0.5f && p(1741)>0.5f) : (Expr(0)!=0);
    Expr peak=select(hdr,pow(2.0f,clamp(p(1734),0.0f,5.0f)),1.0f);
    auto sdr=[&](int offset) {return select(p(1733)>0.5f && !hdr,p(1735+offset),0.0f);};

    Expr global_x = cast<float>(tile_origin_x + x) + 0.5f;
    Expr global_y = cast<float>(tile_origin_y + y) + 0.5f;
    // LightCraft source-relative crop/rotation convention (MIT, b70ae174).
    // All masks, repairs and AI warp continue sampling the same source coordinates.
    Expr u = global_x / cast<float>(canvas_width);
    Expr v = global_y / cast<float>(canvas_height);
    Expr cropped = p(1770) > 0.5f;
    Expr crop_x = p(1771)*u + p(1772)*v + p(1773);
    Expr crop_y = p(1774)*u + p(1775)*v + p(1776);
    Expr raw_base_x = select(cropped, crop_x,
        global_x*cast<float>(source_full_width)/cast<float>(canvas_width)) - 0.5f;
    Expr raw_base_y = select(cropped, crop_y,
        global_y*cast<float>(source_full_height)/cast<float>(canvas_height)) - 0.5f;

    // Lens geometry: horizontal/vertical perspective keystone + radial Brown-Conrady distortion.
    Expr lens_kd = clamp(p(kDistortion) / 100.0f, -1.0f, 1.0f);
    Expr lens_kv = clamp(p(kKeystoneV) / 100.0f, -1.0f, 1.0f) * 0.35f;
    Expr lens_kh = clamp(p(kKeystoneH) / 100.0f, -1.0f, 1.0f) * 0.35f;
    Expr lens_active = abs(lens_kd) > 1e-4f || abs(lens_kv) > 1e-4f || abs(lens_kh) > 1e-4f;
    Expr sw_full_f = max(cast<float>(source_full_width), 1.0f);
    Expr sh_full_f = max(cast<float>(source_full_height), 1.0f);
    Expr lens_nx = (raw_base_x + 0.5f) / sw_full_f * 2.0f - 1.0f;
    Expr lens_ny = (raw_base_y + 0.5f) / sh_full_f * 2.0f - 1.0f;
    Expr persp_denom = max(1.0f - lens_kv * lens_ny - lens_kh * lens_nx, 0.20f);
    Expr persp_scale = 1.0f / (1.0f + 0.35f * (abs(lens_kv) + abs(lens_kh)));
    Expr pk_x = (lens_nx * persp_scale) / persp_denom;
    Expr pk_y = (lens_ny * persp_scale) / persp_denom;
    Expr diag_aspect = sw_full_f / sh_full_f;
    Expr ax_d = pk_x * select(diag_aspect >= 1.0f, diag_aspect, 1.0f);
    Expr ay_d = pk_y * select(diag_aspect < 1.0f, 1.0f / diag_aspect, 1.0f);
    Expr max_r2 = 1.0f + max(diag_aspect * diag_aspect, 1.0f / (diag_aspect * diag_aspect));
    Expr r2_norm = clamp((ax_d * ax_d + ay_d * ay_d) / max(max_r2 * 0.5f, 1.0f), 0.0f, 2.0f);
    Expr dist_scale = 1.0f / (1.0f + 0.25f * max(-lens_kd, 0.0f));
    Expr r_warp = max(1.0f - 0.35f * lens_kd * r2_norm, 0.20f) * dist_scale;
    Expr warped_u = clamp((pk_x * r_warp + 1.0f) * 0.5f, -0.5f, 1.5f);
    Expr warped_v = clamp((pk_y * r_warp + 1.0f) * 0.5f, -0.5f, 1.5f);
    Expr lens_base_x = select(lens_active, warped_u * sw_full_f - 0.5f, raw_base_x);
    Expr lens_base_y = select(lens_active, warped_v * sh_full_f - 0.5f, raw_base_y);
    Expr lens_fx = 1.5f / sw_full_f;
    Expr lens_fy = 1.5f / sh_full_f;
    Expr lens_bounds = select(lens_active,
        smooth_unit((warped_u + lens_fx) / lens_fx) * smooth_unit((1.0f + lens_fx - warped_u) / lens_fx) *
        smooth_unit((warped_v + lens_fy) / lens_fy) * smooth_unit((1.0f + lens_fy - warped_v) / lens_fy),
        1.0f);

    struct WarpStage {
      Func base_y;
      Func stretched_y;
      Func grid;
    };
    auto make_warp_stage = [&](const std::string &prefix) -> WarpStage {
      Func base_y_fn{prefix + "base_y"};
      base_y_fn(x, y) = Tuple(lens_base_x, lens_base_y, lens_bounds);

      // GlobalStretch.frag cubic vertical stretch for kLongLegs (-100..100).
      Expr leg_k = clamp(p(kLongLegs) / 100.0f, -1.0f, 1.0f);
      Expr by0 = base_y_fn(x, y)[1];
      Expr v_norm = clamp((by0 + 0.5f) / max(cast<float>(source_full_height), 1.0f), 0.0f, 1.0f);
      constexpr float kOrgMin = 0.48f;
      constexpr float kOrgMax = 0.92f;
      constexpr float kStretchFactor = 0.65f;
      // Backward mapping (output v_norm -> source mapped): positive leg_k (+100 = longer legs /
      // taller) maps the output leg band [0.48, 0.92] onto a narrower source interval so legs
      // stretch upward (~1.20x) rather than compressing.
      Expr res_min = kOrgMin + 0.045f * leg_k;
      Expr res_max = kOrgMax - 0.030f * leg_k;
      Expr len_inv = (res_max - res_min) / (kOrgMax - kOrgMin);
      Expr start_inv = res_min / kOrgMin;
      Expr end_inv = (1.0f - res_max) / (1.0f - kOrgMax);
      Expr more_val = (end_inv - len_inv) - 0.25f * (len_inv - start_inv);
      Expr less_val = (len_inv - start_inv) - 0.25f * more_val;
      Expr ref_more = more_val;
      Expr ref_less = (kStretchFactor * 0.5f * less_val) / kOrgMax;
      auto get_cubic = [](Expr x_t) { return (x_t * x_t - 1.0f) * x_t; };
      Expr ratio_less = v_norm / kOrgMin;
      Expr res_less = ratio_less * res_min + (kOrgMin * kOrgMin / kStretchFactor) * get_cubic(ratio_less) * ref_less;
      Expr pad_val = 1.0f - kOrgMax;
      Expr ratio_more = (v_norm - kOrgMax) / pad_val;
      Expr inv_more = 1.0f - ratio_more;
      Expr res_more = inv_more * res_max + ratio_more + (pad_val * pad_val / kStretchFactor) * get_cubic(inv_more) * ref_more;
      Expr seg_len = kOrgMax - kOrgMin;
      Expr ratio_mid = (v_norm - kOrgMin) / seg_len;
      Expr inv_mid = 1.0f - ratio_mid;
      Expr res_mid = inv_mid * res_min + ratio_mid * res_max +
                     (seg_len * seg_len / kStretchFactor) * (get_cubic(inv_mid) * ref_less + get_cubic(ratio_mid) * ref_more);
      Expr mapped = clamp(select(v_norm < kOrgMin, res_less, v_norm > kOrgMax, res_more, res_mid), 0.0f, 1.0f);
      Expr leg_offset = (mapped - v_norm) * cast<float>(source_full_height);
      Func stretched_y{prefix + "stretched_y"};
      stretched_y(x, y) = Tuple(
          base_y_fn(x, y)[0],
          select(abs(leg_k) > 1e-4f, by0 + leg_offset, by0),
          base_y_fn(x, y)[2]);
      Expr base_x = stretched_y(x, y)[0];
      Expr base_y = stretched_y(x, y)[1];
      Expr grid_lens_bounds = stretched_y(x, y)[2];

      Expr warp_x = (base_x + 0.5f) * cast<float>(warp.dim(0).extent()) /
                        cast<float>(source_full_width) -
                    0.5f;
      Expr warp_y = (base_y + 0.5f) * cast<float>(warp.dim(1).extent()) /
                        cast<float>(source_full_height) -
                    0.5f;
      Expr warp_x0 = cast<int>(floor(warp_x));
      Expr warp_y0 = cast<int>(floor(warp_y));
      Expr warp_tx = warp_x - floor(warp_x);
      Expr warp_ty = warp_y - floor(warp_y);
      auto warp_sample = [&](int channel) {
        Expr top = lerp(bounded_warp(warp_x0, warp_y0, channel),
                        bounded_warp(warp_x0 + 1, warp_y0, channel), warp_tx);
        Expr bottom =
            lerp(bounded_warp(warp_x0, warp_y0 + 1, channel),
                 bounded_warp(warp_x0 + 1, warp_y0 + 1, channel), warp_tx);
        return finite_or_zero(lerp(top, bottom, warp_ty));
      };

      Expr raw_full_x = base_x + warp_sample(0);
      Expr raw_full_y = base_y + warp_sample(1);
      Expr raw_sample_x = (raw_full_x + 0.5f) * cast<float>(source.dim(0).extent()) /
                              cast<float>(source_full_width) -
                          0.5f;
      Expr raw_sample_y = (raw_full_y + 0.5f) * cast<float>(source.dim(1).extent()) /
                              cast<float>(source_full_height) -
                          0.5f;
      Func grid{prefix + "warp_grid"};
      grid(x, y) = Tuple(raw_full_x, raw_full_y, raw_sample_x, raw_sample_y, grid_lens_bounds);
      return {base_y_fn, stretched_y, grid};
    };

    const bool split_warp_for_single_kernel =
        !enable_portraiture && !prepare_portraiture && get_target().has_gpu_feature();
    WarpStage frame_warp = make_warp_stage("u6_");
    Func &base_y_fn = frame_warp.base_y;
    Func &stretched_y = frame_warp.stretched_y;
    Func &warp_grid = frame_warp.grid;
    WarpStage sampled_warp = split_warp_for_single_kernel
        ? make_warp_stage("u5_sampled_")
        : frame_warp;
    Expr full_x = warp_grid(x, y)[0];
    Expr full_y = warp_grid(x, y)[1];
    Expr sample_x = warp_grid(x, y)[2];
    Expr sample_y = warp_grid(x, y)[3];
    Expr sampled_full_x = sampled_warp.grid(x, y)[0];
    Expr sampled_full_y = sampled_warp.grid(x, y)[1];
    Expr sampled_sample_x = sampled_warp.grid(x, y)[2];
    Expr sampled_sample_y = sampled_warp.grid(x, y)[3];
    Expr sampled_lens_bounds = sampled_warp.grid(x, y)[4];
    Expr src_min_x = source.dim(0).min();
    Expr src_max_x = source.dim(0).min() + max(source.dim(0).extent() - 1, 0);
    Expr src_min_y = source.dim(1).min();
    Expr src_max_y = source.dim(1).min() + max(source.dim(1).extent() - 1, 0);
    auto clamped_source = [&](Expr ix, Expr iy, Expr channel) {
      return source(clamp(ix, src_min_x, src_max_x),
                    clamp(iy, src_min_y, src_max_y), channel);
    };
    Expr has_warp = (warp.dim(0).extent() > 1) || (warp.dim(1).extent() > 1);
    auto source_sample_at = [&](Expr sx, Expr sy, Expr channel) {
      Expr sx0 = cast<int>(floor(sx));
      Expr sy0 = cast<int>(floor(sy));
      Expr stx = sx - floor(sx);
      Expr sty = sy - floor(sy);
      Expr top =
          lerp(clamped_source(sx0, sy0, channel),
               clamped_source(sx0 + 1, sy0, channel), stx);
      Expr bottom = lerp(clamped_source(sx0, sy0 + 1, channel),
                         clamped_source(sx0 + 1, sy0 + 1, channel),
                         stx);
      return lerp(top, bottom, sty);
    };
    auto source_sample_catmull = [&](Expr sx, Expr sy, Expr channel) {
      Expr sx0 = cast<int>(floor(sx));
      Expr sy0 = cast<int>(floor(sy));
      Expr stx = sx - floor(sx);
      Expr sty = sy - floor(sy);
      Expr cwx0 = stx * (-0.5f + stx * (1.0f - 0.5f * stx));
      Expr cwx1 = 1.0f + stx * stx * (-2.5f + 1.5f * stx);
      Expr cwx2 = stx * (0.5f + stx * (2.0f - 1.5f * stx));
      Expr cwx3 = stx * stx * (-0.5f + 0.5f * stx);
      Expr cwy0 = sty * (-0.5f + sty * (1.0f - 0.5f * sty));
      Expr cwy1 = 1.0f + sty * sty * (-2.5f + 1.5f * sty);
      Expr cwy2 = sty * (0.5f + sty * (2.0f - 1.5f * sty));
      Expr cwy3 = sty * sty * (-0.5f + 0.5f * sty);
      auto row_catmull = [&](Expr row_y) {
        return clamped_source(sx0 - 1, row_y, channel) * cwx0 +
               clamped_source(sx0, row_y, channel) * cwx1 +
               clamped_source(sx0 + 1, row_y, channel) * cwx2 +
               clamped_source(sx0 + 2, row_y, channel) * cwx3;
      };
      Expr catmull = row_catmull(sy0 - 1) * cwy0 + row_catmull(sy0) * cwy1 +
                     row_catmull(sy0 + 1) * cwy2 + row_catmull(sy0 + 2) * cwy3;
      return max(catmull, 0.0f);
    };
    auto source_sample = [&](Expr channel) {
      Expr bilinear = source_sample_at(sampled_sample_x, sampled_sample_y, channel);
      Expr cubic = source_sample_catmull(sampled_sample_x, sampled_sample_y, channel);
      return finite_or_zero(select(has_warp, cubic, bilinear));
    };

    // Optional lens bokeh (portrait_blur), color dispersion (ColorDispersion.frag) +
    // lateral chromatic aberration (kChromaticAberration), and multi-tap bilinear radial blur
    // (RadialBlur.frag) directly over source mip buffer; 0 = exact identity.
    Expr src_w_f = max(cast<float>(source.dim(0).extent()), 1.0f);
    Expr src_h_f = max(cast<float>(source.dim(1).extent()), 1.0f);
    Expr src_min_f = min(src_w_f, src_h_f);
    Expr pb_k = clamp(p(kPortraitBlur) / 100.0f, 0.0f, 1.0f);
    Expr cd_k = clamp(p(kColorDispersion) / 100.0f, 0.0f, 1.0f);
    Expr ca_k = clamp(p(kChromaticAberration) / 100.0f, -1.0f, 1.0f);
    Expr rb_k = clamp(p(kRadialBlur) / 100.0f, 0.0f, 1.0f);
    Expr du_src = (sampled_sample_x + 0.5f) / src_w_f - 0.5f;
    Expr dv_src = (sampled_sample_y + 0.5f) / src_h_f - 0.5f;
    Expr rb_r = max(sqrt(du_src * du_src + dv_src * dv_src) - 0.08f, 0.0f);
    Expr rb_step = rb_k * 0.14f * rb_r * src_min_f;
    // Portrait bokeh uses local_masks person union (channels 0, 17, 34, 51).
    Expr src_lm_x = clamp(cast<int>(floor((sampled_full_x + 0.5f) * cast<float>(local_masks.dim(0).extent()) / cast<float>(source_full_width))), 0, max(local_masks.dim(0).extent() - 1, 0));
    Expr src_lm_y = clamp(cast<int>(floor((sampled_full_y + 0.5f) * cast<float>(local_masks.dim(1).extent()) / cast<float>(source_full_height))), 0, max(local_masks.dim(1).extent() - 1, 0));
    Expr person_cov = clamp(cast<float>(max(bounded_local_masks(src_lm_x, src_lm_y, 0),
                              max(bounded_local_masks(src_lm_x, src_lm_y, 17),
                              max(bounded_local_masks(src_lm_x, src_lm_y, 34),
                                  bounded_local_masks(src_lm_x, src_lm_y, 51))))) / 255.0f, 0.0f, 1.0f);
    Expr bg_hint = cast<float>(bounded_local_masks(src_lm_x, src_lm_y, 11)) / 255.0f;
    Expr bg_mask = select(person_cov > 0.01f || bg_hint > 0.01f, 1.0f - person_cov,
                          smooth_unit((sqrt(du_src * du_src + dv_src * dv_src) - 0.22f) / 0.38f));
    Expr raw_bokeh_rad = pb_k * 0.014f * src_min_f * bg_mask;
    Func source_fx_geom{"u6_source_fx_geom"};
    source_fx_geom(x, y) = Tuple(
        du_src * src_min_f,
        dv_src * src_min_f,
        du_src * rb_step,
        dv_src * rb_step,
        raw_bokeh_rad,
        sampled_lens_bounds);
    Expr cd_dx = source_fx_geom(x, y)[0];
    Expr cd_dy = source_fx_geom(x, y)[1];
    Expr rb_dx = source_fx_geom(x, y)[2];
    Expr rb_dy = source_fx_geom(x, y)[3];
    Expr bokeh_rad = source_fx_geom(x, y)[4];
    Expr fx_lens_bounds = source_fx_geom(x, y)[5];

    Expr base_val = source_sample(c);
    Expr disp_shift = select(c == 0, -cd_k * 0.025f + ca_k * 0.008f,
                             c == 2, cd_k * 0.025f - ca_k * 0.008f, 0.0f);
    Expr disp_active = abs(disp_shift) > 1e-6f;
    Expr eff_sx = select(disp_active, sampled_sample_x + cd_dx * disp_shift, sampled_sample_x);
    Expr eff_sy = select(disp_active, sampled_sample_y + cd_dy * disp_shift, sampled_sample_y);
    Expr disp_val = select(disp_active, source_sample_at(eff_sx, eff_sy, c), base_val);

    Expr rb_val = (disp_val +
        source_sample_at(eff_sx - rb_dx * 0.333333f, eff_sy - rb_dy * 0.333333f, c) +
        source_sample_at(eff_sx - rb_dx * 0.666667f, eff_sy - rb_dy * 0.666667f, c) +
        source_sample_at(eff_sx - rb_dx, eff_sy - rb_dy, c)) * 0.25f;

    Expr bokeh_t0 = source_sample_at(eff_sx + bokeh_rad, eff_sy, c);
    Expr bokeh_t1 = source_sample_at(eff_sx - bokeh_rad, eff_sy, c);
    Expr bokeh_t2 = source_sample_at(eff_sx, eff_sy + bokeh_rad, c);
    Expr bokeh_t3 = source_sample_at(eff_sx, eff_sy - bokeh_rad, c);
    Expr pb_val = select(bokeh_rad > 0.25f,
                         (disp_val + bokeh_t0 + bokeh_t1 + bokeh_t2 + bokeh_t3) * 0.2f,
                         disp_val);

    Expr rb_on = rb_k > 0.001f;
    Expr pb_on = pb_k > 0.001f;
    Expr blurred_src = select(rb_on && pb_on,
                              (pb_val * pb_k + rb_val * rb_k) / max(pb_k + rb_k, 1e-4f),
                              rb_on, rb_val,
                              pb_on, pb_val,
                              disp_val);
    Expr no_lens_fx =
        params(kPortraitBlur) == 0.0f &&
        params(kRadialBlur) == 0.0f &&
        params(kColorDispersion) == 0.0f &&
        params(kChromaticAberration) == 0.0f;
    Expr fx_src = select(c < 3, finite_or_zero(blurred_src) * fx_lens_bounds, base_val);
    Expr final_src = select(c < 3 && (rb_on || pb_on || disp_active || lens_active), fx_src, base_val);
    if (get_target().has_gpu_feature()) {
      Expr lens_only_src =
          select(c < 3 && lens_active, finite_or_zero(base_val) * fx_lens_bounds, base_val);
      final_src = select(no_lens_fx, lens_only_src, final_src);
    }

    // Every stage below is explicitly scheduled inside the output tile. These
    // are lowering boundaries, not extra GPU kernels.
    Func source_sampled{"u6_source_sampled"};
    source_sampled(x, y, c) = final_src;
    Func inpaint_patch{"u6_inpaint_patch"};
    inpaint_patch(x, y, c) = composition::sample_inpaint_patch(
        bounded_inpaint_atlas, bounded_inpaint_lookup, inpaint_metadata,
        inpaint_lookup.dim(0).extent(), inpaint_lookup.dim(1).extent(),
        sampled_full_x, sampled_full_y, source_full_width, source_full_height, c);
    Func repair_coverage{"u6_repair_coverage"};
    auto repair_strength_at = [&](const Expr &fx, const Expr &fy) {
      return select(composition::manual_repair_at(bounded_inpaint_lookup,
          [&](Expr word, Expr patch) { return inpaint_metadata(word, patch); },
          fx, fy, inpaint_lookup.dim(0).extent(), inpaint_lookup.dim(1).extent()),
          1.0f, clamp(p(kBlemish) / 100.0f, 0.0f, 1.0f));
    };
    Expr repair_strength = repair_strength_at(full_x, full_y);
    repair_coverage(x, y) =
        composition::sample_inpaint_patch(
            bounded_inpaint_atlas, bounded_inpaint_lookup, inpaint_metadata,
            inpaint_lookup.dim(0).extent(), inpaint_lookup.dim(1).extent(), full_x,
            full_y, source_full_width, source_full_height, 3) *
        repair_strength;
    Expr sampled_repair_strength = repair_strength_at(sampled_full_x, sampled_full_y);
    Expr retouch_strength = sampled_repair_strength;
    Func retouch_coverage{"u6_retouch_coverage"};
    retouch_coverage(x, y) =
        composition::sample_inpaint_patch(
            bounded_inpaint_atlas, bounded_inpaint_lookup, inpaint_metadata,
            inpaint_lookup.dim(0).extent(), inpaint_lookup.dim(1).extent(),
            sampled_full_x, sampled_full_y, source_full_width, source_full_height, 3) *
        retouch_strength;
    Func sampled{"u6_sampled"};
    sampled(x, y, c) =
        select(c == 3, source_sampled(x, y, c), retouch_coverage(x, y) > 0.0f,
               lerp(source_sampled(x, y, c), inpaint_patch(x, y, c),
                    retouch_coverage(x, y)),
               source_sampled(x, y, c));

    Func sampled_luma{"u6_sampled_luma"};
    sampled_luma(x, y) = detail::luma(sampled, x, y);
    Func fine_luma{"u6_detail_fine_luma"};
    fine_luma(x, y) = detail::cross_blur_luma(sampled_luma, x, y, 1);
    Func chroma_reference{"u6_chroma_reference"};
    Expr chroma_wide=(sampled(x-4,y,c)+sampled(x+4,y,c)+sampled(x,y-4,c)+sampled(x,y+4,c))*0.25f;
    Expr chroma_spread=clamp((p(1730)-50.0f)/50.0f,0.0f,1.0f);
    chroma_reference(x, y, c) = lerp(detail::cardinal_average(sampled, x, y, c),chroma_wide,chroma_spread);
    Func chroma_reference_luma{"u6_chroma_reference_luma"};
    chroma_reference_luma(x, y) =
        lerp(detail::cardinal_average_luma(sampled_luma, x, y),
            (sampled_luma(x-4,y)+sampled_luma(x+4,y)+sampled_luma(x,y-4)+sampled_luma(x,y+4))*0.25f,chroma_spread);
    Func denoised{"u6_denoised"};
    denoised(x, y, c) = detail::denoised_channel(
        sampled, sampled_luma, fine_luma, chroma_reference,
        chroma_reference_luma, x, y, c, p(kNoiseReduction), p(kColorNoise),p(1727),p(1728),p(1729),p(1730));

    Expr control_x =
        (full_x + 0.5f) * cast<float>(local_controls.dim(0).extent()) /
            cast<float>(source_full_width) -
        0.5f;
    Expr control_y =
        (full_y + 0.5f) * cast<float>(local_controls.dim(1).extent()) /
            cast<float>(source_full_height) -
        0.5f;
    Expr control_x_nearest = cast<int>(floor(control_x + 0.5f));
    Expr control_y_nearest = cast<int>(floor(control_y + 0.5f));
    auto control_sample = [&](Expr channel) {
      return finite_or_zero(
          bounded_controls(control_x_nearest, control_y_nearest, channel));
    };
    Func local_control_field{"u6_local_control_field"};
    local_control_field(x, y, c) = control_sample(c);
    auto local_value = [&](int control) {
      return local_control_field(x, y, control);
    };

    Expr face_mask_x = (full_x + 0.5f) *
                           cast<float>(face_mask.dim(0).extent()) /
                           cast<float>(source_full_width) -
                       0.5f;
    Expr face_mask_y = (full_y + 0.5f) *
                           cast<float>(face_mask.dim(1).extent()) /
                           cast<float>(source_full_height) -
                       0.5f;
    Expr face_mask_x0 = cast<int>(floor(face_mask_x));
    Expr face_mask_y0 = cast<int>(floor(face_mask_y));
    Expr face_mask_tx = face_mask_x - floor(face_mask_x);
    Expr face_mask_ty = face_mask_y - floor(face_mask_y);
    auto face_mask_sample = [&](int channel) {
      Expr top = lerp(
          cast<float>(bounded_face_mask(face_mask_x0, face_mask_y0, channel)),
          cast<float>(
              bounded_face_mask(face_mask_x0 + 1, face_mask_y0, channel)),
          face_mask_tx);
      Expr bottom =
          lerp(cast<float>(
                   bounded_face_mask(face_mask_x0, face_mask_y0 + 1, channel)),
               cast<float>(bounded_face_mask(face_mask_x0 + 1, face_mask_y0 + 1,
                                             channel)),
               face_mask_tx);
      return clamp(finite_or_zero(lerp(top, bottom, face_mask_ty)) / 255.0f,
                   0.0f, 1.0f);
    };
    Func feature_protection{"u6_feature_protection"};
    feature_protection(x, y) = face_mask_sample(1);
    Func skin_coverage{"u6_skin_coverage"};
    // Feature margins are prepared once in source-mask space, independent of preview size.
    skin_coverage(x, y) = face_mask_sample(0) * (1.0f - feature_protection(x, y));

    Expr guide_x = (full_x + 0.5f) * cast<float>(detail_guide.dim(0).extent()) /
                       cast<float>(source_full_width) -
                   0.5f;
    Expr guide_y = (full_y + 0.5f) * cast<float>(detail_guide.dim(1).extent()) /
                       cast<float>(source_full_height) -
                   0.5f;
    auto guide_sample = [&](int offset_x, int offset_y, int channel) {
      Expr position_x = guide_x + offset_x;
      Expr position_y = guide_y + offset_y;
      Expr x0 = cast<int>(floor(position_x));
      Expr y0 = cast<int>(floor(position_y));
      Expr tx = position_x - floor(position_x);
      Expr ty = position_y - floor(position_y);
      Expr top = lerp(bounded_guide(x0, y0, channel),
                      bounded_guide(x0 + 1, y0, channel), tx);
      Expr bottom = lerp(bounded_guide(x0, y0 + 1, channel),
                         bounded_guide(x0 + 1, y0 + 1, channel), tx);
      return finite_or_zero(lerp(top, bottom, ty));
    };
    Expr full_luma = detail::luma(denoised, x, y);
    Expr guide_luma = guide_sample(0, 0, 1);
    Expr guide_base_luma =
        (guide_luma * 4.0f + guide_sample(-3, 0, 1) + guide_sample(3, 0, 1) +
         guide_sample(0, -3, 1) + guide_sample(0, 3, 1) +
         guide_sample(-6, 0, 1) + guide_sample(6, 0, 1) +
         guide_sample(0, -6, 1) + guide_sample(0, 6, 1)) /
        12.0f;
    Expr guide_dark = clamp(guide_sample(0, 0, 0), 0.0f, 1.0f);
    Expr minimum_rgb =
        min(denoised(x, y, 0), min(denoised(x, y, 1), denoised(x, y, 2)));
    // PixCake CPUDehaze: use the smooth guided-filtered dark channel directly
    // (no unsmoothed per-pixel minimum_rgb lerp, eliminating edge halos/oversharpening).
    Expr dark_ratio = guide_dark;
    Expr effective_dehaze =
        clamp(p(kDehaze) + local_value(9), -100.0f, 100.0f);
    Func recovered_luma{"u13_dehazed_luma"};
    recovered_luma(x, y) = detail::dehazed_luma(
        full_luma, minimum_rgb, dark_ratio, effective_dehaze, p(kToneMedianEv));
    Func dehazed{"u6_dehazed"};
    dehazed(x, y, c) = detail::pixcake_dehaze_channel(
        denoised(x, y, c), recovered_luma(x, y), effective_dehaze,
        p(kToneHighEv));

    Expr local_mask_x = (full_x + 0.5f) * cast<float>(local_masks.dim(0).extent()) /
                            cast<float>(source_full_width) - 0.5f;
    Expr local_mask_y = (full_y + 0.5f) * cast<float>(local_masks.dim(1).extent()) /
                            cast<float>(source_full_height) - 0.5f;
    auto sample_u8 = [&](Func bounded, Expr fx, Expr fy, Expr channel) {
      Expr x0 = cast<int>(floor(fx));
      Expr y0 = cast<int>(floor(fy));
      Expr tx = fx - floor(fx);
      Expr ty = fy - floor(fy);
      Expr top = lerp(cast<float>(bounded(x0, y0, channel)),
                      cast<float>(bounded(x0 + 1, y0, channel)), tx);
      Expr bottom = lerp(cast<float>(bounded(x0, y0 + 1, channel)),
                         cast<float>(bounded(x0 + 1, y0 + 1, channel)), tx);
      return clamp(finite_or_zero(lerp(top, bottom, ty)) / 255.0f, 0.0f, 1.0f);
    };
    auto local_ai_sample = [&](Expr channel) {
      return sample_u8(bounded_local_masks, local_mask_x, local_mask_y, channel);
    };
    auto semantic_union = [&](int semantic) {
      return max(local_ai_sample(semantic),
                 max(local_ai_sample(17 + semantic),
                     max(local_ai_sample(34 + semantic), local_ai_sample(51 + semantic))));
    };
    auto semantic_union_at = [&](int semantic, Expr mx, Expr my) {
      return max(sample_u8(bounded_local_masks, mx, my, semantic),
                 max(sample_u8(bounded_local_masks, mx, my, 17 + semantic),
                     max(sample_u8(bounded_local_masks, mx, my, 34 + semantic),
                         sample_u8(bounded_local_masks, mx, my, 51 + semantic))));
    };

    portraiture_cpu::Result pixcake;
    Func pixcake_linear{"u6_pixcake_linear"};
    Expr body_skin_coverage =
        face_mask_sample(2) * (1.0f - feature_protection(x, y));
    Expr pouch_coverage = face_mask_sample(3) * face_mask_sample(0);
    Expr pixcake_enabled =
        abs(p(kSkinSmooth)) > 0.00001f ||
        abs(p(kNeutralGrayStereoscopic)) > 0.00001f ||
        abs(p(kSkinGlow)) > 0.00001f ||
        abs(p(kBlemish)) > 0.00001f ||
        abs(p(kDeoil)) > 0.00001f ||
        abs(p(kSkinTexture)) > 0.00001f ||
        abs(p(kFaceSkinUniform)) > 0.00001f ||
        abs(p(kBodySkinUniform)) > 0.00001f ||
        abs(p(kDarkCircle)) > 0.00001f ||
        abs(p(kSkinClarity)) > 0.00001f ||
        abs(p(kFaceHLSmooth)) > 0.00001f ||
        abs(p(kBodyHLSmooth)) > 0.00001f ||
        abs(p(kFaceMoisturize)) > 0.00001f ||
        abs(p(kBodyMoisturize)) > 0.00001f;
    Expr beauty_mask_active =
        skin_coverage(x, y) > 0.0f || body_skin_coverage > 0.0f ||
        (clamp(p(kDarkCircle) / 100.0f, 0.0f, 1.0f) > 0.0f &&
         pouch_coverage > 0.0f);
    if (enable_portraiture && !use_prepared_portraiture) {
    // Portrait beauty stages consume byte RGB and masks in full-canvas coordinates so
    // preview, whole export, and tiled export remain pixel-identical.
    Func pixcake_source{"u6_pixcake_source_rgb8"};
    pixcake_source(x, y, c) = cast<uint8_t>(clamp(cast<int32_t>(round(
        linear_to_srgb(dehazed(x - tile_origin_x, y - tile_origin_y, min(c, 2))) *
        255.0f)), 0, 255));
    Expr lookup_ix = clamp(cast<int>(floor(full_x + 0.5f)), 0,
                           max(inpaint_lookup.dim(0).extent() - 1, 0));
    Expr lookup_iy = clamp(cast<int>(floor(full_y + 0.5f)), 0,
                           max(inpaint_lookup.dim(1).extent() - 1, 0));
    Expr inpaint_covered = cast<int>(bounded_inpaint_lookup(lookup_ix, lookup_iy)) > 0;
    Expr mask_feat_prot = face_mask_sample(1);
    Expr mask_face_cov = face_mask_sample(0) * (1.0f - mask_feat_prot);
    Expr mask_body_cov = face_mask_sample(2) * (1.0f - mask_feat_prot);
    Func tile_beauty_masks{"u6_tile_beauty_masks"};
    tile_beauty_masks(x, y, c) = cast<uint8_t>(clamp(
        cast<int32_t>(round(
            select(c == 0, mask_face_cov,
                   c == 1, mask_body_cov,
                   c == 2, pouch_coverage,
                   select(inpaint_covered, 0.0f, mask_face_cov)) *
            255.0f)),
        0, 255));
    Func pixcake_masks{"u6_pixcake_masks"};
    pixcake_masks(x, y, c) =
        tile_beauty_masks(x - tile_origin_x, y - tile_origin_y, c);
    Func tile_person_body_weights{"u6_tile_person_body_weights"};
    tile_person_body_weights(x, y, c) = select(
        p(kBodySkinUniform) > 0.00001f,
        select(c == 0, max(local_ai_sample(4), local_ai_sample(13)),
               c == 1, max(local_ai_sample(17 + 4), local_ai_sample(17 + 13)),
               c == 2, max(local_ai_sample(34 + 4), local_ai_sample(34 + 13)),
               max(local_ai_sample(51 + 4), local_ai_sample(51 + 13))),
        0.0f);
    Func person_body_weights{"u6_person_body_weights"};
    person_body_weights(x, y, c) =
        tile_person_body_weights(x - tile_origin_x, y - tile_origin_y, c);
    std::array<std::array<Expr, 4>, 5> body_unify_deltas{};
    for (int slot = 0; slot < 5; ++slot) {
      const int base = kInternalBodyUnifyBase + slot * 4;
      body_unify_deltas[slot] = {p(base + 0), p(base + 1), p(base + 2), p(base + 3)};
    }
    portrait::PixcakeBeautyInputs beauty_inputs{
        pixcake_source,
        pixcake_masks,
        canvas_width,
        canvas_height,
        p(kSkinSmooth),
        p(kNeutralGrayStereoscopic),
        p(kKeepTexture),
        p(kSkinGlow),
        p(kBlemish),
        p(kDarkCircle),
        p(kDeoil),
        p(kSkinTexture),
        p(kFaceSkinUniform),
        p(kBodySkinUniform),
        p(kFaceBright),
        p(kSkinClarity),
        p(kFaceHLSmooth),
        p(kFaceHLHigh),
        p(kFaceHLLow),
        p(kFaceMoisturize),
        p(kBodyMoisturize),
        !get_target().has_feature(Target::Metal) &&
            (!get_target().has_feature(Target::OpenCL) ||
             get_target().has_feature(Target::CLDoubles)),
        p(kInternalSkipClarity),
        person_body_weights,
        body_unify_deltas,
        p(kBodyHLSmooth),
        p(kBodyHLHigh),
        p(kBodyHLLow)};
    pixcake = portrait::build_pixcake_beauty(beauty_inputs);
    if (prepare_portraiture) {
      // Match render_pixcake_export's symbolic tile_origin consumer bounds so
      // warp_grid, local_control_field, pixcake_masks, and pb_post lower
      // identically without GuardWithIf peeling or FFMA contraction drift.
      Expr prepared_out = pixcake.rgb(
          clamp(x + tile_origin_x, 0, max(canvas_width - 1, 0)),
          clamp(y + tile_origin_y, 0, max(canvas_height - 1, 0)),
          min(c, 2));
      frame(x, y, c) = select(
          tile_origin_x < 0 && pixcake_enabled && beauty_mask_active,
          cast<uint8_t>(clamp(dehazed(x, y, min(c, 2)) * 255.0f, 0.0f, 255.0f)),
          prepared_out);
      frame.dim(2).set_bounds(0, 3).set_stride(1);
      frame.dim(0).set_stride(3);
      source.dim(2).set_bounds(0, 4).set_stride(1);
      source.dim(0).set_stride(4);
      detail_guide.dim(2).set_bounds(0, detail::kDetailGuideChannels).set_stride(1);
      detail_guide.dim(0).set_stride(detail::kDetailGuideChannels);
      face_mask.dim(2).set_bounds(0, 4).set_stride(1);
      face_mask.dim(0).set_stride(4);
      inpaint_atlas.dim(2).set_bounds(0, 4).set_stride(1);
      inpaint_atlas.dim(0).set_stride(4);
      inpaint_metadata.dim(0).set_bounds(0, 8);
      inpaint_metadata.dim(1).set_bounds(0, 16);
      warp.dim(2).set_bounds(0, 2).set_stride(1);
      warp.dim(0).set_stride(2);
      local_controls.dim(2).set_bounds(0, 13).set_stride(1);
      local_controls.dim(0).set_stride(13);
      local_masks.dim(2).set_bounds(0, kLocalToneChannels).set_stride(1);
      local_masks.dim(0).set_stride(kLocalToneChannels);
      params.dim(0).set_bounds(0, kRenderParameterFloats);
      // Inline controls and coverage: preparation must replace, not extend,
      // the full-canvas render scratch lifetime.
      if (get_target().has_gpu_feature()) {
        Var bx{"prepare_bx"}, by{"prepare_by"}, tx{"prepare_tx"}, ty{"prepare_ty"};
        frame.bound(c, 0, 3).gpu_tile(x, y, bx, by, tx, ty, 16, 16, TailStrategy::GuardWithIf);
        warp_grid.compute_root().gpu_tile(x, y, bx, by, tx, ty, 16, 16, TailStrategy::GuardWithIf);
        stretched_y.compute_at(warp_grid, tx);
        base_y_fn.compute_at(stretched_y, x);
        sampled.compute_root().bound(c, 0, 4);
        sampled.specialize(no_lens_fx)
            .gpu_tile(x, y, bx, by, tx, ty, 16, 16, TailStrategy::GuardWithIf);
        sampled.gpu_tile(x, y, bx, by, tx, ty, 16, 16, TailStrategy::GuardWithIf);
        source_fx_geom.compute_at(sampled, tx);
        source_sampled.compute_at(sampled, tx).bound(c, 0, 4);
        inpaint_patch.compute_at(sampled, tx).bound(c, 0, 4);
        retouch_coverage.compute_at(sampled, tx);
        denoised.compute_root().bound(c, 0, 3)
            .gpu_tile(x, y, bx, by, tx, ty, 16, 16, TailStrategy::GuardWithIf);
        local_control_field.compute_root().bound(c, 0, 13)
            .gpu_tile(x, y, bx, by, tx, ty, 16, 16, TailStrategy::GuardWithIf);
        recovered_luma.compute_root().gpu_tile(x, y, bx, by, tx, ty, 16, 16, TailStrategy::GuardWithIf);
        dehazed.compute_root().bound(c, 0, 3)
            .gpu_tile(x, y, bx, by, tx, ty, 16, 16, TailStrategy::GuardWithIf);
        for (Func &stage : pixcake.stages) {
          const auto args = stage.args();
          stage.compute_root().gpu_tile(args[0], args[1], bx, by, tx, ty, 16, 16, TailStrategy::GuardWithIf);
        }
      } else {
        frame.bound(c, 0, 3).unroll(c).vectorize(x, 8, TailStrategy::GuardWithIf).parallel(y);
        warp_grid.compute_root().vectorize(x, 8).parallel(y);
        stretched_y.compute_at(warp_grid, x);
        base_y_fn.compute_at(stretched_y, x);
        sampled.compute_root().bound(c, 0, 4).vectorize(x, 8).unroll(c).parallel(y);
        source_fx_geom.compute_at(sampled, x);
        source_sampled.compute_at(sampled, x).bound(c, 0, 4);
        inpaint_patch.compute_at(sampled, x).bound(c, 0, 4).unroll(c);
        retouch_coverage.compute_at(sampled, x);
        recovered_luma.compute_root().vectorize(x, 8).parallel(y);
        dehazed.compute_root().bound(c, 0, 3).vectorize(x, 8).unroll(c).parallel(y);
        for (Func &stage : pixcake.stages) {
          const auto args = stage.args();
          bool has_x_bound = false;
          for (const auto &b : stage.function().schedule().bounds()) {
            if (b.var == args[0].name()) {
              has_x_bound = true;
              break;
            }
          }
          stage.compute_root()
              .vectorize(args[0], 8,
                         has_x_bound ? TailStrategy::GuardWithIf
                                     : TailStrategy::RoundUp)
              .parallel(args[1]);
        }
      }
      return;
    }
    pixcake_linear(x, y, c) = select(
        pixcake_enabled && beauty_mask_active,
        composition::srgb_to_linear(
            cast<float>(pixcake.rgb(
                clamp(x + tile_origin_x, 0, max(canvas_width - 1, 0)),
                clamp(y + tile_origin_y, 0, max(canvas_height - 1, 0)),
                min(c, 2))) /
            255.0f) +
            max(dehazed(x, y, c) - 1.0f, 0.0f),
        dehazed(x, y, c));
    } else if (use_prepared_portraiture) {
      auto &prepared = *prepared_portraiture;
      prepared.dim(2).set_bounds(0, 3).set_stride(1);
      prepared.dim(0).set_stride(3);
      Func bounded_prepared = BoundaryConditions::repeat_edge(prepared);
      pixcake_linear(x, y, c) = select(
          pixcake_enabled && beauty_mask_active,
          composition::srgb_to_linear(cast<float>(bounded_prepared(
              x + tile_origin_x, y + tile_origin_y, min(c, 2))) / 255.0f) +
              max(dehazed(x, y, c) - 1.0f, 0.0f),
          dehazed(x, y, c));
    } else {
      pixcake_linear(x, y, c) = dehazed(x, y, c);
    }

    Func blemish_reference{"u6_blemish_reference"};
    blemish_reference(x, y, c) =
        portrait::neighborhood_average(sampled, x, y, c);
    Func blemish_difference{"u6_blemish_difference"};
    blemish_difference(x, y) = max(
        portrait::isolated_difference(sampled, x, y, 0),
        max(portrait::isolated_difference(sampled, x, y, 1),
            portrait::isolated_difference(sampled, x, y, 2)));
    Func neighborhood_difference{"u6_skin_neighborhood_difference"};
    neighborhood_difference(x, y) = max(
        abs(sampled(x, y, 0) - blemish_reference(x, y, 0)),
        max(abs(sampled(x, y, 1) - blemish_reference(x, y, 1)),
            abs(sampled(x, y, 2) - blemish_reference(x, y, 2))));
    Func blemish_interior{"u6_blemish_interior"};
    blemish_interior(x, y) = portrait::interior_coverage(skin_coverage, x, y);
    Func portrait_adjusted{"u6_portrait_adjusted"};
    portrait_adjusted(x, y, c) = portrait::adjusted_channel(
        pixcake_linear(x, y, c), sampled(x, y, c), blemish_reference(x, y, c),
        sampled_luma(x, y), neighborhood_difference(x, y),
        blemish_interior(x, y), blemish_difference(x, y), 0.0f,
        p(kSkinGlow));

    auto strength = [&](int index) { return clamp(p(index) / 100.0f, 0.0f, 1.0f); };
    Expr face_coverage = skin_coverage(x, y);
    Expr body_coverage = face_mask_sample(2);
    Expr all_skin = max(face_coverage, body_coverage);
    Expr skin_value;
    if (enable_portraiture) {
      skin_value = pixcake_linear(x, y, c);
    } else {
      Expr reference_luma = detail::luma(blemish_reference, x, y);
      Expr source_luma = sampled_luma(x, y);
      Expr uniform_amount = clamp(face_coverage * strength(kFaceSkinUniform) +
                                     body_coverage * strength(kBodySkinUniform), 0.0f, 1.0f);
      Expr chroma_delta = (blemish_reference(x, y, c) - reference_luma) -
                         (sampled(x, y, c) - source_luma);
      Expr texture_delta = clamp(source_luma - fine_luma(x, y), -0.04f, 0.04f) *
                           clamp(p(kSkinTexture) / 100.0f, -1.0f, 1.0f) * face_coverage;
      Expr oil_delta = (max(source_luma - guide_base_luma, 0.0f) * 0.8f +
                        smooth_unit((source_luma - 0.55f) / 0.35f) * 0.10f) *
                       face_coverage * strength(kDeoil);
      Expr eye_shadow_delta = face_mask_sample(3) * face_mask_sample(0) * strength(kDarkCircle) *
                              (max(guide_base_luma - source_luma, 0.0f) * 0.8f + 0.025f);
      if (get_target().has_feature(Target::OpenCL)) {
        Expr legacy_skin_active =
            (face_coverage > 0.0f || body_coverage > 0.0f) && pixcake_enabled;
        skin_value = select(
            legacy_skin_active,
            portrait_adjusted(x, y, c) +
                clamp(chroma_delta, -0.08f, 0.08f) * uniform_amount * 0.8f +
                texture_delta - oil_delta + eye_shadow_delta,
            pixcake_linear(x, y, c));
      } else {
        skin_value = portrait_adjusted(x, y, c) +
                     clamp(chroma_delta, -0.08f, 0.08f) * uniform_amount * 0.8f +
                     texture_delta - oil_delta + eye_shadow_delta;
      }
    }
    Func whitening_input{"u14_whitening_input"};
    whitening_input(x, y, c) = skin_value;
    auto whitening_rgb = [&](int channel) {
      return clamp(linear_to_srgb(whitening_input(x, y, channel)), 0.0f, 1.0f);
    };
    Expr whitening_alpha = all_skin * strength(kSkinWhiten);
    Expr ruddy_alpha = all_skin * strength(kSkinRuddy);
    Func whitened_srgb{"u14_whitened_srgb"};
    whitened_srgb(x, y, c) = skin_whiten::apply(skin_whiten::lut(), whitening_rgb(0),
        whitening_rgb(1), whitening_rgb(2), c, all_skin, strength(kSkinWhiten));
    Func ruddy_srgb{"u14_ruddy_srgb"};
    ruddy_srgb(x, y, c) = skin_whiten::apply(skin_whiten::ruddy_lut(), whitened_srgb(x, y, 0),
        whitened_srgb(x, y, 1), whitened_srgb(x, y, 2), c, all_skin, strength(kSkinRuddy));
    Expr temperature_amount = clamp(abs(p(kSkinTemperature)) / 100.0f, 0.0f, 1.0f);
    Expr tint_amount = clamp(abs(p(kSkinTint)) / 100.0f, 0.0f, 1.0f);
    Expr lightness_amount = strength(kFaceBright);
    Func temperature_lut{"u14_temperature_lut"}, tint_lut{"u14_tint_lut"};
    // Target signed controls select the config's cold/warm and green/magenta LUTs.
    temperature_lut(x, y, c) = skin_whiten::temperature_lut()(
        x, y, c + select(p(kSkinTemperature) < 0.0f, 0, 3));
    tint_lut(x, y, c) = skin_whiten::tint_lut()(
        x, y, c + select(p(kSkinTint) < 0.0f, 0, 3));
    Func temperature_srgb{"u14_temperature_srgb"};
    temperature_srgb(x, y, c) = skin_whiten::apply(temperature_lut, ruddy_srgb(x, y, 0),
        ruddy_srgb(x, y, 1), ruddy_srgb(x, y, 2), c, all_skin, temperature_amount);
    Func tinted_srgb{"u14_tinted_srgb"};
    tinted_srgb(x, y, c) = skin_whiten::apply(tint_lut, temperature_srgb(x, y, 0),
        temperature_srgb(x, y, 1), temperature_srgb(x, y, 2), c, all_skin, tint_amount);
    Func lightened_srgb{"u14_lightened_srgb"};
    lightened_srgb(x, y, c) = skin_whiten::apply(skin_whiten::lightness_lut(), tinted_srgb(x, y, 0),
        tinted_srgb(x, y, 1), tinted_srgb(x, y, 2), c, all_skin, lightness_amount);
    auto smooth_display_hsl_rgb = [&](Expr red, Expr green, Expr blue,
                                      const auto &read_hsl) -> std::array<Expr, 3> {
      GraphLets lets;
      Expr r_in = lets.bind(red, "hsl_r");
      Expr g_in = lets.bind(green, "hsl_g");
      Expr b_in = lets.bind(blue, "hsl_b");
      Expr maximum = lets.bind(max(r_in, max(g_in, b_in)), "hsl_max");
      Expr minimum = lets.bind(min(r_in, min(g_in, b_in)), "hsl_min");
      Expr chroma = lets.bind(maximum - minimum, "hsl_chroma");
      Expr hue_numerator = select(chroma <= 1e-6f, 0.0f, maximum == r_in,
          (g_in - b_in) / chroma, maximum == g_in,
          2.0f + (b_in - r_in) / chroma, 4.0f + (r_in - g_in) / chroma);
      Expr hue = lets.bind(wrap_unit(hue_numerator / 6.0f), "hsl_hue");
      // 8-sector non-uniform HSL model {0, 30, 55, 95, 160, 230, 275, 330}
      // with piecewise-linear adjacent sector interpolation, sign-dependent hue shifts,
      // chroma-gated twice-iterated quadratic lightness lift, and asymmetric saturation.
      constexpr float centers[8] = {0.0f, 30.0f, 55.0f, 95.0f, 160.0f, 230.0f, 275.0f, 330.0f};
      constexpr float left_gaps[8] = {30.0f, 30.0f, 25.0f, 40.0f, 65.0f, 70.0f, 45.0f, 55.0f};
      constexpr float right_gaps[8] = {30.0f, 25.0f, 40.0f, 65.0f, 70.0f, 45.0f, 55.0f, 30.0f};
      constexpr float neg_spans[8] = {30.0f, 30.0f, 30.0f, 36.0f, 58.5f, 63.0f, 40.5f, 49.5f};
      constexpr float pos_spans[8] = {30.0f, 30.0f, 36.0f, 58.5f, 63.0f, 40.5f, 49.5f, 30.0f};
      Expr hue_shift_acc = 0.0f;
      Expr sat_acc = 0.0f;
      Expr light_acc = 0.0f;
      for (int sector = 0; sector < 8; ++sector) {
        Expr raw_diff = hue - centers[sector] / 360.0f;
        Expr signed_deg = lets.bind((raw_diff - round(raw_diff)) * 360.0f, "hsl_deg");
        Expr gap = select(signed_deg < 0.0f, left_gaps[sector], right_gaps[sector]);
        Expr weight = lets.bind(max(0.0f, 1.0f - abs(signed_deg) / gap), "hsl_w");
        Expr h_s = lets.bind(clamp(read_hsl(sector, 0), -100.0f, 100.0f) / 100.0f, "hsl_hs");
        Expr s_s = clamp(read_hsl(sector, 1), -100.0f, 100.0f) / 100.0f;
        Expr l_s = clamp(read_hsl(sector, 2), -100.0f, 100.0f) / 100.0f;
        Expr span = select(h_s < 0.0f, neg_spans[sector], pos_spans[sector]);
        hue_shift_acc += weight * h_s * span;
        sat_acc += weight * s_s;
        light_acc += weight * l_s;
      }
      Expr hue_shift_deg = lets.bind(hue_shift_acc, "hsl_hshift");
      Expr sat_delta = lets.bind(sat_acc, "hsl_sdelta");
      Expr light_delta = lets.bind(light_acc, "hsl_ldelta");
      Expr c2 = lets.bind(chroma * (2.0f - chroma), "hsl_c2");
      Expr c4 = lets.bind(c2 * (2.0f - c2), "hsl_c4");
      Expr c8 = lets.bind(c4 * (2.0f - c4), "hsl_c8");
      Expr l_eff = lets.bind(light_delta * c8, "hsl_leff");
      auto lift_step = [](Expr v, Expr k) { return v * (1.0f + k * (1.0f - v)); };
      Expr lo1 = lets.bind(lift_step(minimum, l_eff), "hsl_lo1");
      Expr hi1 = lets.bind(lift_step(maximum, l_eff), "hsl_hi1");
      Expr use_l = lets.bind(abs(l_eff) > 1e-6f, "hsl_usel");
      Expr lo_l = lets.bind(select(use_l, clamp(lift_step(lo1, l_eff), 0.0f, 1.0f), minimum), "hsl_lol");
      Expr hi_l = lets.bind(select(use_l, clamp(lift_step(hi1, l_eff), 0.0f, 1.0f), maximum), "hsl_hil");
      Expr chroma_l = lets.bind(hi_l - lo_l, "hsl_chl");
      Expr s_after_l = lets.bind(select(hi_l > 1e-6f, chroma_l / max(hi_l, 1e-6f), 0.0f), "hsl_sal");
      Expr t_hi = lets.bind(clamp(hi_l * 16.0f, 0.0f, 1.0f), "hsl_thi");
      Expr fade_hi = lets.bind(t_hi * (2.0f - t_hi), "hsl_fhi");
      Expr sat_k = lets.bind(0.8333333f * sat_delta * fade_hi * (1.0f - s_after_l), "hsl_sk");
      Expr den = lets.bind(max(1.0f - (1.0f - lo_l) * sat_k, 1e-4f), "hsl_den");
      Expr lo_pos = hi_l - chroma_l / den;
      Expr mid_l = lets.bind(0.5f * (lo_l + hi_l), "hsl_mid");
      Expr lo_neg = lo_l - (mid_l - lo_l) * sat_delta;
      Expr hi_neg = hi_l + (hi_l - mid_l) * sat_delta;
      Expr lo_out = lets.bind(clamp(select(sat_delta > 0.0f, lo_pos, lo_neg), 0.0f, 1.0f), "hsl_loo");
      Expr hi_out = lets.bind(clamp(select(sat_delta > 0.0f, hi_l, hi_neg), 0.0f, 1.0f), "hsl_hio");
      Expr h6 = lets.bind(wrap_unit(hue + hue_shift_deg / 360.0f) * 6.0f, "hsl_h6");
      Expr span_out = lets.bind(hi_out - lo_out, "hsl_span");
      Expr zero_chroma = lets.bind(chroma <= 1e-6f, "hsl_zc");
      auto emit_ch = [&](float offset, Expr fallback) {
        Expr rk = h6 + offset;
        Expr k = rk - floor(rk / 6.0f) * 6.0f;
        Expr ramp = 1.0f - clamp(min(k, 4.0f - k), 0.0f, 1.0f);
        Expr rgb_out = lo_out + span_out * ramp;
        return lets.finish(select(zero_chroma, fallback, clamp(rgb_out, 0.0f, 1.0f)));
      };
      return {emit_ch(5.0f, r_in), emit_ch(3.0f, g_in), emit_ch(1.0f, b_in)};
    };

    // Masked sRGB -> linear -> ProPhoto -> inv_contrast (ei) -> 8-sector HSL
    // -> contrast (ek) -> linear sRGB -> sRGB helper for portrait skin toning.
    auto apply_skin_prophoto_hsl = [&](Expr sr, Expr sg, Expr sb,
                                       const auto &read_hsl,
                                       Expr mask) -> std::array<Expr, 3> {
      GraphLets lets;
      Expr r_c0 = lets.bind(clamp(sr, 0.0f, 1.0f), "sh_r0");
      Expr g_c0 = lets.bind(clamp(sg, 0.0f, 1.0f), "sh_g0");
      Expr b_c0 = lets.bind(clamp(sb, 0.0f, 1.0f), "sh_b0");
      Expr lr = lets.bind(composition::srgb_to_linear(r_c0), "sh_lr");
      Expr lg = lets.bind(composition::srgb_to_linear(g_c0), "sh_lg");
      Expr lb = lets.bind(composition::srgb_to_linear(b_c0), "sh_lb");
      Expr pr = lets.bind(clamp(lr * 0.5290189743f + lg * 0.3302165866f + lb * 0.1407644302f, 0.0f, 1.0f), "sh_pr");
      Expr pg = lets.bind(clamp(lr * 0.0982636809f + lg * 0.8732445240f + lb * 0.0284917951f, 0.0f, 1.0f), "sh_pg");
      Expr pb = lets.bind(clamp(lr * 0.0168586187f + lg * 0.1177721843f + lb * 0.8653692007f, 0.0f, 1.0f), "sh_pb");
      auto tone_preserve = [&](Expr r_c, Expr g_c, Expr b_c,
                               const Halide::Buffer<float, 1> &lut) -> std::array<Expr, 3> {
        Expr hi = lets.bind(max(r_c, max(g_c, b_c)), "sh_hi");
        Expr lo = lets.bind(min(r_c, min(g_c, b_c)), "sh_lo");
        Expr n_hi = lets.bind(pixcake_lut::sample_lut_257(lut, hi), "sh_nhi");
        Expr n_lo = lets.bind(pixcake_lut::sample_lut_257(lut, lo), "sh_nlo");
        Expr span = lets.bind(hi - lo, "sh_sp");
        Expr sc = lets.bind(select(span > 1e-6f, (n_hi - n_lo) / max(span, 1e-6f), 0.0f), "sh_sc");
        auto mp = [&](Expr v) {
          return clamp(select(span > 1e-6f, n_lo + (v - lo) * sc, n_hi), 0.0f, 1.0f);
        };
        return {lets.bind(mp(r_c), "sh_tr"),
                lets.bind(mp(g_c), "sh_tg"),
                lets.bind(mp(b_c), "sh_tb")};
      };
      auto ei = tone_preserve(pr, pg, pb, pixcake_lut::inv_contrast_lut());
      auto tuned = smooth_display_hsl_rgb(ei[0], ei[1], ei[2], read_hsl);
      Expr tr = lets.bind(tuned[0], "sh_hr");
      Expr tg = lets.bind(tuned[1], "sh_hg");
      Expr tb = lets.bind(tuned[2], "sh_hb");
      auto ek = tone_preserve(tr, tg, tb, pixcake_lut::contrast_lut());
      Expr olr = lets.bind(clamp( 2.0342894559f * ek[0] - 0.7273081487f * ek[1] - 0.3069813072f * ek[2], 0.0f, 1.0f), "sh_olr");
      Expr olg = lets.bind(clamp(-0.2289247533f * ek[0] + 1.2317165835f * ek[1] - 0.0027918302f * ek[2], 0.0f, 1.0f), "sh_olg");
      Expr olb = lets.bind(clamp(-0.0084694439f * ek[0] - 0.1533260005f * ek[1] + 1.1617954445f * ek[2], 0.0f, 1.0f), "sh_olb");
      Expr osr = lets.bind(clamp(linear_to_srgb(olr), 0.0f, 1.0f), "sh_osr");
      Expr osg = lets.bind(clamp(linear_to_srgb(olg), 0.0f, 1.0f), "sh_osg");
      Expr osb = lets.bind(clamp(linear_to_srgb(olb), 0.0f, 1.0f), "sh_osb");
      Expr m = lets.bind(clamp(mask, 0.0f, 1.0f), "sh_m");
      return {
          lets.finish(select(m > 0.001f, lerp(r_c0, osr, m), r_c0)),
          lets.finish(select(m > 0.001f, lerp(g_c0, osg, m), g_c0)),
          lets.finish(select(m > 0.001f, lerp(b_c0, osb, m), b_c0))};
    };

    // #30 Adaptive skin translucency: 11-row degree table + 7-knot mean-luma multiplier
    // -> brightness/contrast curves (skin_postprocess::skin_retune_brightness)
    // -> uniform 8-sector ProPhoto HSL.
    Expr translucency_deg = clamp(p(kSkinTranslucency), 0.0f, 100.0f);
    Expr translucency_amount = translucency_deg * 0.01f;
    Func translucency_tuple{"u14_translucency_tuple"};
    {
      Expr sr = lightened_srgb(x, y, 0);
      Expr sg = lightened_srgb(x, y, 1);
      Expr sb = lightened_srgb(x, y, 2);
      Expr tr_on = translucency_deg > 0.05f && all_skin > 0.001f;
      Expr deg = translucency_deg;
      Expr b_f = clamp((deg - 20.0f) * 0.1f, 0.0f, 1.0f) +
                 clamp((deg - 50.0f) * 0.1f, 0.0f, 1.0f);
      Expr c_f = -0.3f * deg;
      Expr h_f = clamp(deg * 0.1f, 0.0f, 1.0f) +
                 clamp((deg - 60.0f) * 0.1f, 0.0f, 1.0f);
      Expr s_f = max(-5.0f, -0.1f * deg);
      Expr l_f = select(deg <= 50.0f, 0.5f * deg, 25.0f + 0.6f * (deg - 50.0f));
      Expr b_int = select(deg > 90.0f, 2, cast<int>(floor(b_f + 0.5f)));
      Expr c_int = select(deg > 90.0f, -30, cast<int>(round(c_f)));
      Expr h_val = cast<float>(select(deg > 90.0f, 2, cast<int>(floor(h_f + 0.5f))));
      Expr s_val = cast<float>(select(deg > 90.0f, -5, cast<int>(round(s_f))));
      Expr l_int = select(deg > 90.0f, 55, cast<int>(floor(l_f + 0.5f)));
      Expr avg_y = select(p(kInternalSkinMeanLuma) > 1.0f,
                          clamp(p(kInternalSkinMeanLuma), 0.0f, 255.0f), 160.0f);
      Expr l_mul = select(
          avg_y <= 130.0f, lerp(1.15f, 1.10f, avg_y * (1.0f / 130.0f)),
          avg_y <= 140.0f, lerp(1.10f, 1.05f, (avg_y - 130.0f) * 0.1f),
          avg_y <= 160.0f, lerp(1.05f, 1.00f, (avg_y - 140.0f) * 0.05f),
          avg_y <= 180.0f, lerp(1.00f, 0.90f, (avg_y - 160.0f) * 0.05f),
          avg_y <= 200.0f, lerp(0.90f, 0.95f, (avg_y - 180.0f) * 0.05f),
                           lerp(0.95f, 0.80f, (avg_y - 200.0f) * (1.0f / 55.0f)));
      Expr l_eff = clamp(floor(cast<float>(l_int) * l_mul), 0.0f, 100.0f);
      Expr b_row = clamp(b_int, 0, 2);
      Expr c_arg = select(c_int < 0,
                          clamp(cast<int>(cast<float>(c_int) * 0.5f - 0.5f), -15, 0), 0);
      Expr c_row = clamp(skin_translucency::kContrastRowOffset + 15 + c_arg,
                         skin_translucency::kContrastRowOffset,
                         skin_translucency::kNumCurveRows - 1);
      const auto &tr_curves = skin_translucency::curves_lut();
      auto sample_tr_curve = [&](Expr val, Expr row) -> Expr {
        Expr pos = clamp(val, 0.0f, 1.0f) * 255.0f;
        Expr i0 = clamp(cast<int>(floor(pos)), 0, 255);
        Expr i1 = min(i0 + 1, 255);
        Expr frac = pos - cast<float>(i0);
        return lerp(cast<float>(tr_curves(i0, row)),
                    cast<float>(tr_curves(i1, row)), frac) * (1.0f / 255.0f);
      };
      auto b_curve = [&](Expr val, Expr, int) -> Expr { return sample_tr_curve(val, b_row); };
      auto c_curve = [&](Expr val, Expr, int) -> Expr { return sample_tr_curve(val, c_row); };
      skin_postprocess::RGBA tr_step1 =
          skin_postprocess::skin_retune_brightness<true, true, false>(
              {sr, sg, sb, Expr(1.0f)},
              {all_skin, Expr(0.0f), Expr(0.0f), Expr(1.0f)},
              {Expr(0.0f), Expr(0.0f), Expr(0.0f), Expr(0.0f)},
              {Expr(0.0f), Expr(0.0f), Expr(0.0f), Expr(0.0f)},
              b_curve, c_curve);
      auto tr_step2 = apply_skin_prophoto_hsl(
          tr_step1[0], tr_step1[1], tr_step1[2],
          [&](int, int comp) -> Expr {
            return comp == 0 ? h_val : (comp == 1 ? s_val : l_eff);
          },
          all_skin);
      translucency_tuple(x, y) = Tuple(
          select(tr_on, tr_step2[0], sr),
          select(tr_on, tr_step2[1], sg),
          select(tr_on, tr_step2[2], sb));
    }

    // #33 8-preset portrait skin tone: packed 33^3 3D LUT + chained ProPhoto 8-sector HSL.
    Expr skin_preset_id = cast<int>(round(p(kSkinTonePreset)));
    Expr skin_preset_amount = select(skin_preset_id >= 1 && skin_preset_id <= 8,
        strength(kSkinTonePresetAmount), 0.0f);
    Expr skin_preset_teeth_excl = select(
        skin_preset_id >= 1 && skin_preset_id <= 4,
        1.0f - clamp(semantic_union(9) * face_mask_sample(1), 0.0f, 1.0f),
        1.0f);
    Expr skin_preset_mask = clamp(all_skin * skin_preset_teeth_excl, 0.0f, 1.0f);
    Func skin_preset_lut_tuple{"u14_skin_preset_lut_tuple"};
    {
      Expr r1 = translucency_tuple(x, y)[0];
      Expr g1 = translucency_tuple(x, y)[1];
      Expr b1 = translucency_tuple(x, y)[2];
      Expr p_idx = clamp(skin_preset_id - 1, 0, 7);
      Expr p_alpha = skin_preset_mask * skin_preset_amount;
      Expr p_on = skin_preset_amount > 0.001f && p_alpha > 0.001f;
      Expr lr0 = skin_whiten::lookup_skin_tone_preset(r1, g1, b1, 0, p_idx);
      Expr lg0 = skin_whiten::lookup_skin_tone_preset(r1, g1, b1, 1, p_idx);
      Expr lb0 = skin_whiten::lookup_skin_tone_preset(r1, g1, b1, 2, p_idx);
      skin_preset_lut_tuple(x, y) = Tuple(
          select(p_on, lerp(r1, lr0, p_alpha), r1),
          select(p_on, lerp(g1, lg0, p_alpha), g1),
          select(p_on, lerp(b1, lb0, p_alpha), b1));
    }
    Func skin_preset_tuple{"u14_skin_preset_tuple"};
    {
      Expr r1 = skin_preset_lut_tuple(x, y)[0];
      Expr g1 = skin_preset_lut_tuple(x, y)[1];
      Expr b1 = skin_preset_lut_tuple(x, y)[2];
      Expr pid = skin_preset_id;
      Expr amt = skin_preset_amount;
      Expr p_on = amt > 0.001f && skin_preset_mask > 0.001f;
      // 8 skin-tone presets: only Red(0), Orange(1), Yellow(2) sectors are non-zero.
      Expr h0 = select(pid == 1, 5.0f, pid == 2, -8.0f, pid == 3, 8.0f,
                       pid == 4, -8.0f, pid == 7, 2.0f, 0.0f) * amt;
      Expr h1 = select(pid == 1, 1.0f, pid == 2, 5.0f, pid == 4, 5.0f,
                       pid == 5, 5.0f, pid == 6, -4.0f, pid == 7, -9.0f,
                       pid == 8, -10.0f, 0.0f) * amt;
      Expr h2 = select(pid == 5, -6.0f, pid == 7, -8.0f, pid == 8, -5.0f, 0.0f) * amt;
      Expr s0 = select(pid == 1, 15.0f, pid == 2, 8.0f, pid == 3, 6.0f,
                       pid == 4, 8.0f, pid == 5, 8.0f, pid == 6, 8.0f,
                       pid == 8, 12.0f, 0.0f) * amt;
      Expr s1 = select(pid == 1, -15.0f, pid == 2, -8.0f, pid == 3, -18.0f,
                       pid == 4, -8.0f, pid == 5, 14.0f, pid == 6, 8.0f,
                       pid == 7, 6.0f, pid == 8, 19.0f, 0.0f) * amt;
      Expr s2 = select(pid == 1, -10.0f, pid == 7, -8.0f, 0.0f) * amt;
      Expr l0 = select(pid == 1, -3.0f, pid == 2, -5.0f, pid == 4, -5.0f,
                       pid == 7, -5.0f, 0.0f) * amt;
      Expr l1 = select(pid == 1, 13.0f, pid == 2, 8.0f, pid == 3, 23.0f,
                       pid == 4, 8.0f, pid == 5, -11.0f, pid == 6, -11.0f,
                       pid == 7, -13.0f, pid == 8, -11.0f, 0.0f) * amt;
      Expr l2 = select(pid == 1, 8.0f, 0.0f) * amt;
      auto hsl_out = apply_skin_prophoto_hsl(
          r1, g1, b1,
          [&](int sector, int comp) -> Expr {
            if (sector == 0) return comp == 0 ? h0 : (comp == 1 ? s0 : l0);
            if (sector == 1) return comp == 0 ? h1 : (comp == 1 ? s1 : l1);
            if (sector == 2) return comp == 0 ? h2 : (comp == 1 ? s2 : l2);
            return Expr(0.0f);
          },
          skin_preset_mask);
      skin_preset_tuple(x, y) = Tuple(
          select(p_on, hsl_out[0], r1),
          select(p_on, hsl_out[1], g1),
          select(p_on, hsl_out[2], b1));
    }
    Expr skin_tone_srgb = select(
        c == 0, skin_preset_tuple(x, y)[0],
        c == 1, skin_preset_tuple(x, y)[1],
        skin_preset_tuple(x, y)[2]);
    // Original LUTs run consecutively in sRGB; retain scene-linear HDR headroom once.
    skin_value = select(whitening_alpha > 0.001f || ruddy_alpha > 0.001f ||
        all_skin * temperature_amount > 0.001f || all_skin * tint_amount > 0.001f ||
        all_skin * lightness_amount > 0.001f || all_skin * translucency_amount > 0.001f ||
        all_skin * skin_preset_amount > 0.001f,
        composition::srgb_to_linear(skin_tone_srgb) + max(whitening_input(x, y, c) - 1.0f, 0.0f),
        whitening_input(x, y, c));
    Func skin_adjusted{"u14_skin_adjusted"};
    skin_adjusted(x, y, c) = max(finite_or_zero(skin_value), 0.0f);

    std::vector<Func> tone_stages;
    auto build_hue_preserve_stage = [&](const std::string &prefix, Expr r,
                                        Expr g, Expr b, auto scalar_fn) {
      Expr cr = max(finite_or_zero(r), 0.0f);
      Expr cg = max(finite_or_zero(g), 0.0f);
      Expr cb = max(finite_or_zero(b), 0.0f);
      Expr mn = min(cr, min(cg, cb));
      Expr mx = max(cr, max(cg, cb));
      Func mm{prefix + "_mm"};
      mm(x, y) = Tuple(mn, mx, scalar_fn(mn), scalar_fn(mx));
      Func mapped{prefix};
      Expr mm_mn = mm(x, y)[0];
      Expr mm_mx = mm(x, y)[1];
      Expr mn1 = mm(x, y)[2];
      Expr mx1 = mm(x, y)[3];
      Expr span = mm_mx - mm_mn;
      Expr slope = select(span > 1e-6f, (mx1 - mn1) / max(span, 1e-6f), 0.0f);
      auto ch = [&](Expr c_val) {
        return max(
            finite_or_zero(select(span > 1e-6f, mn1 + (c_val - mm_mn) * slope, mx1)),
            0.0f);
      };
      mapped(x, y) = Tuple(ch(cr), ch(cg), ch(cb));
      tone_stages.push_back(mm);
      tone_stages.push_back(mapped);
      return mapped;
    };

    auto build_hue_preserve_lut_stage = [&](const std::string &prefix, Expr r,
                                            Expr g, Expr b,
                                            const Halide::Buffer<float, 1> &lut,
                                            std::vector<Func> &stage_list) {
      Expr cr = clamp(finite_or_zero(r), 0.0f, 1.0f);
      Expr cg = clamp(finite_or_zero(g), 0.0f, 1.0f);
      Expr cb = clamp(finite_or_zero(b), 0.0f, 1.0f);
      Expr mn = min(cr, min(cg, cb));
      Expr mx = max(cr, max(cg, cb));
      Func mm{prefix + "_mm"};
      mm(x, y) = Tuple(mn, mx, pixcake_lut::sample_lut_257(lut, mn),
                       pixcake_lut::sample_lut_257(lut, mx));
      Func mapped{prefix};
      Expr mm_mn = mm(x, y)[0];
      Expr mm_mx = mm(x, y)[1];
      Expr mn1 = mm(x, y)[2];
      Expr mx1 = mm(x, y)[3];
      Expr span = mm_mx - mm_mn;
      Expr slope = select(span > 1e-6f, (mx1 - mn1) / max(span, 1e-6f), 0.0f);
      auto ch = [&](Expr c_val) {
        return clamp(
            finite_or_zero(select(span > 1e-6f, mn1 + (c_val - mm_mn) * slope, mx1)),
            0.0f, 1.0f);
      };
      mapped(x, y) = Tuple(ch(cr), ch(cg), ch(cb));
      stage_list.push_back(mm);
      stage_list.push_back(mapped);
      return mapped;
    };

    Expr exposure_ev = clamp(p(kExposure) + sdr(0) / 100.0f, -5.0f, 5.0f);
    Expr exp_active = abs(exposure_ev) > 1e-5f;

    // RAW Kelvin white balance (identity when non-RAW PixCake TempTint is active).
    Func raw_wb_tuple{"u8_raw_wb_tuple"};
    raw_wb_tuple(x, y) = Tuple(
        white_balance_channel(skin_adjusted(x, y, 0), skin_adjusted(x, y, 1),
                              skin_adjusted(x, y, 2), 0, p(kKelvin),
                              p(kTemperature), p(kTint)),
        white_balance_channel(skin_adjusted(x, y, 0), skin_adjusted(x, y, 1),
                              skin_adjusted(x, y, 2), 1, p(kKelvin),
                              p(kTemperature), p(kTint)),
        white_balance_channel(skin_adjusted(x, y, 0), skin_adjusted(x, y, 1),
                              skin_adjusted(x, y, 2), 2, p(kKelvin),
                              p(kTemperature), p(kTint)));
    tone_stages.push_back(raw_wb_tuple);

    // Exact PixCake SIMDExposure (0x14671fef0 / 0x1453d4100) + TempTint.frag (0x940247c):
    // linear sRGB -> ProPhoto -> inv_contrast (ei) -> Exposure -> TempTint M_wb ->
    // contrast (ek) -> linear sRGB. Zero extra conversion passes when both are active.
    Expr pc_wb_enabled = p(kPixCakeWbEnabled) > 0.5f;
    Expr pc_exp_wb_enabled = pc_wb_enabled || exp_active;
    Func wb_pp_in{"u8_wb_pp_in"};
    Expr wr0 = clamp(raw_wb_tuple(x, y)[0], 0.0f, 1.0f);
    Expr wg0 = clamp(raw_wb_tuple(x, y)[1], 0.0f, 1.0f);
    Expr wb0 = clamp(raw_wb_tuple(x, y)[2], 0.0f, 1.0f);
    wb_pp_in(x, y) = Tuple(
        wr0 * 0.52925831f + wg0 * 0.33015621f + wb0 * 0.14058548f,
        wr0 * 0.098386407f + wg0 * 0.87345207f + wb0 * 0.028161526f,
        wr0 * 0.016864598f + wg0 * 0.11764175f + wb0 * 0.86549366f);
    tone_stages.push_back(wb_pp_in);
    Func wb_pp_ei = build_hue_preserve_lut_stage(
        "u8_wb_pp_ei", wb_pp_in(x, y)[0], wb_pp_in(x, y)[1], wb_pp_in(x, y)[2],
        pixcake_lut::inv_contrast_lut(), tone_stages);
    Func wb_pp_exp = build_hue_preserve_stage(
        "u8_wb_pp_exp", wb_pp_ei(x, y)[0], wb_pp_ei(x, y)[1], wb_pp_ei(x, y)[2],
        [&](Expr v) { return pixcake_exposure_scalar(v, exposure_ev); });
    Func wb_pp_mat{"u8_wb_pp_mat"};
    Expr e0 = select(exp_active, wb_pp_exp(x, y)[0], wb_pp_ei(x, y)[0]);
    Expr e1 = select(exp_active, wb_pp_exp(x, y)[1], wb_pp_ei(x, y)[1]);
    Expr e2 = select(exp_active, wb_pp_exp(x, y)[2], wb_pp_ei(x, y)[2]);
    wb_pp_mat(x, y) = Tuple(
        select(pc_wb_enabled,
               clamp(e0 * p(kPixCakeWbMatrixBase + 0) + e1 * p(kPixCakeWbMatrixBase + 1) +
                         e2 * p(kPixCakeWbMatrixBase + 2),
                     0.0f, 1.0f),
               e0),
        select(pc_wb_enabled,
               clamp(e0 * p(kPixCakeWbMatrixBase + 3) + e1 * p(kPixCakeWbMatrixBase + 4) +
                         e2 * p(kPixCakeWbMatrixBase + 5),
                     0.0f, 1.0f),
               e1),
        select(pc_wb_enabled,
               clamp(e0 * p(kPixCakeWbMatrixBase + 6) + e1 * p(kPixCakeWbMatrixBase + 7) +
                         e2 * p(kPixCakeWbMatrixBase + 8),
                     0.0f, 1.0f),
               e2));
    tone_stages.push_back(wb_pp_mat);
    Func wb_pp_ek = build_hue_preserve_lut_stage(
        "u8_wb_pp_ek", wb_pp_mat(x, y)[0], wb_pp_mat(x, y)[1], wb_pp_mat(x, y)[2],
        pixcake_lut::contrast_lut(), tone_stages);
    Expr k0 = wb_pp_ek(x, y)[0], k1 = wb_pp_ek(x, y)[1], k2 = wb_pp_ek(x, y)[2];
    Expr pc_wb_r = max(k0 * 2.03448720f - k1 * 0.72769541f - k2 * 0.30679179f, 0.0f);
    Expr pc_wb_g = max(-k0 * 0.22889137f + k1 * 1.23179183f - k2 * 0.00290047f, 0.0f);
    Expr pc_wb_b = max(-k0 * 0.00853112f - k1 * 0.15325110f + k2 * 1.16178221f, 0.0f);
    Func white_balanced{"u8_white_balanced"};
    auto finish_exp_wb = [&](Expr orig_c, Expr pc_c) {
      Expr hdr_scaled = orig_c * pow(2.0f, exposure_ev);
      return select(pc_exp_wb_enabled,
                    select(hdr && orig_c > 1.0f, hdr_scaled, pc_c),
                    orig_c);
    };
    white_balanced(x, y, c) = select(
        c == 0, finish_exp_wb(raw_wb_tuple(x, y)[0], pc_wb_r),
        c == 1, finish_exp_wb(raw_wb_tuple(x, y)[1], pc_wb_g),
        finish_exp_wb(raw_wb_tuple(x, y)[2], pc_wb_b));
    Expr calibration_enabled = p(kCalibrationMatrixEnabled) > 0.5f;
    Expr calibrated_value =
        white_balanced(x, y, 0) * p(kCalibrationMatrixBase + c * 3) +
        white_balanced(x, y, 1) * p(kCalibrationMatrixBase + c * 3 + 1) +
        white_balanced(x, y, 2) * p(kCalibrationMatrixBase + c * 3 + 2);
    Func calibrated{"u5_calibrated"};
    calibrated(x, y, c) =
        max(finite_or_zero(select(calibration_enabled, calibrated_value,
                                  white_balanced(x, y, c))),
            0.0f);

    // Split each PixCake tone stage into small Tuple Funcs scheduled compute_at
    // alongside the caller so Halide Simplifier / PTX lowering sees a shallow
    // linear pipeline rather than nested exponential Expr trees.
    auto tone_rgb_stages = [&](const std::string &prefix, Func color,
                               Expr contrast, Expr highlights, Expr shadows,
                               Expr whites, Expr blacks, Expr brightness) {
      Expr cr = max(finite_or_zero(color(x, y, 0)), 0.0f);
      Expr cg = max(finite_or_zero(color(x, y, 1)), 0.0f);
      Expr cb = max(finite_or_zero(color(x, y, 2)), 0.0f);
      // 1. Highlights & Shadows in log-luminance with local-contrast retention.
      Expr luma = cr * 0.30f + cg * 0.59f + cb * 0.11f;
      Func hl_sh_luma_f{prefix + "_hl_sh_luma"};
      hl_sh_luma_f(x, y) = Tuple(
          luma, pixcake_tonemap_hl_sh_luma(
                    luma, guide_luma, guide_base_luma, p(kToneLowEv),
                    p(kToneMedianEv), p(kToneHighEv), highlights, shadows));
      Func hl_sh_rgb{prefix + "_hl_sh_rgb"};
      Expr hl_in = hl_sh_luma_f(x, y)[0];
      Expr hl_out = hl_sh_luma_f(x, y)[1];
      Expr hl_active = hl_in > 1.0f / 65536.0f;
      Expr hl_ratio =
          select(hl_active, hl_out / max(hl_in, 1.0f / 65536.0f), 0.0f);
      hl_sh_rgb(x, y) = Tuple(select(hl_active, cr * hl_ratio, hl_out),
                              select(hl_active, cg * hl_ratio, hl_out),
                              select(hl_active, cb * hl_ratio, hl_out));
      tone_stages.push_back(hl_sh_luma_f);
      tone_stages.push_back(hl_sh_rgb);

      // 2. Whites -> Blacks -> Contrast in ProPhoto ei space (exact PixCake/Tuling ACR3 working space).
      Expr wr_lin = max(finite_or_zero(hl_sh_rgb(x, y)[0]), 0.0f);
      Expr wg_lin = max(finite_or_zero(hl_sh_rgb(x, y)[1]), 0.0f);
      Expr wb_lin = max(finite_or_zero(hl_sh_rgb(x, y)[2]), 0.0f);
      Expr wbc_active = abs(whites) > 1e-4f || abs(blacks) > 1e-4f || abs(contrast) > 1e-4f;
      Func wbc_pp_in{prefix + "_wbc_pp_in"};
      Expr w0 = clamp(wr_lin, 0.0f, 1.0f);
      Expr w1 = clamp(wg_lin, 0.0f, 1.0f);
      Expr w2 = clamp(wb_lin, 0.0f, 1.0f);
      wbc_pp_in(x, y) = Tuple(
          w0 * 0.52925831f + w1 * 0.33015621f + w2 * 0.14058548f,
          w0 * 0.098386407f + w1 * 0.87345207f + w2 * 0.028161526f,
          w0 * 0.016864598f + w1 * 0.11764175f + w2 * 0.86549366f);
      tone_stages.push_back(wbc_pp_in);
      Func wbc_pp_ei = build_hue_preserve_lut_stage(
          prefix + "_wbc_pp_ei", wbc_pp_in(x, y)[0], wbc_pp_in(x, y)[1],
          wbc_pp_in(x, y)[2], pixcake_lut::inv_contrast_lut(), tone_stages);

      // 2a. Whites (Tuling p610_1 / PixCake luminance-ratio L = 0.25*R + 0.5*G + 0.25*B in ei space).
      Expr wr = wbc_pp_ei(x, y)[0];
      Expr wg = wbc_pp_ei(x, y)[1];
      Expr wb = wbc_pp_ei(x, y)[2];
      Expr w_luma = wr * 0.25f + wg * 0.50f + wb * 0.25f;
      Func whites_luma{prefix + "_whites_luma"};
      whites_luma(x, y) = Tuple(w_luma, pixcake_whites_scalar(w_luma, whites));
      Func whites_rgb{prefix + "_whites"};
      Expr wl_in = whites_luma(x, y)[0];
      Expr wl_out = whites_luma(x, y)[1];
      Expr wl_active = abs(whites) > 1e-4f;
      Expr wl_scale = select(wl_in > 1e-6f, wl_out / max(wl_in, 1e-6f), 1.0f);
      whites_rgb(x, y) = Tuple(
          select(wl_active, clamp(finite_or_zero(wr * wl_scale), 0.0f, 1.0f), wr),
          select(wl_active, clamp(finite_or_zero(wg * wl_scale), 0.0f, 1.0f), wg),
          select(wl_active, clamp(finite_or_zero(wb * wl_scale), 0.0f, 1.0f), wb));
      tone_stages.push_back(whites_luma);
      tone_stages.push_back(whites_rgb);

      // 2b. Blacks -> Contrast in ei-ProPhoto space.
      Func blacks_rgb = build_hue_preserve_stage(
          prefix + "_blacks", whites_rgb(x, y)[0], whites_rgb(x, y)[1],
          whites_rgb(x, y)[2],
          [&](Expr v) { return pixcake_blacks_scalar(v, blacks); });
      Func contrast_ei = build_hue_preserve_stage(
          prefix + "_contrast_ei", blacks_rgb(x, y)[0], blacks_rgb(x, y)[1],
          blacks_rgb(x, y)[2],
          [&](Expr v) { return pixcake_contrast_scalar(v, contrast); });
      Func wbc_pp_ek = build_hue_preserve_lut_stage(
          prefix + "_wbc_pp_ek", contrast_ei(x, y)[0], contrast_ei(x, y)[1],
          contrast_ei(x, y)[2], pixcake_lut::contrast_lut(), tone_stages);
      Expr wk0 = wbc_pp_ek(x, y)[0], wk1 = wbc_pp_ek(x, y)[1], wk2 = wbc_pp_ek(x, y)[2];
      Expr wbc_r = max(wk0 * 2.03448720f - wk1 * 0.72769541f - wk2 * 0.30679179f, 0.0f);
      Expr wbc_g = max(-wk0 * 0.22889137f + wk1 * 1.23179183f - wk2 * 0.00290047f, 0.0f);
      Expr wbc_b = max(-wk0 * 0.00853112f - wk1 * 0.15325110f + wk2 * 1.16178221f, 0.0f);
      Func contrast_rgb{prefix + "_contrast"};
      contrast_rgb(x, y) = Tuple(
          select(wbc_active && (!hdr || wr_lin <= 1.0f), wbc_r, wr_lin),
          select(wbc_active && (!hdr || wg_lin <= 1.0f), wbc_g, wg_lin),
          select(wbc_active && (!hdr || wb_lin <= 1.0f), wbc_b, wb_lin));
      tone_stages.push_back(contrast_rgb);

      // 3. Brightness: endpoint-locked Möbius curve with HSV saturation preservation.
      Expr b_norm = clamp(brightness / 100.0f, -1.0f, 1.0f);
      Expr b_active = abs(b_norm) > 1e-5f;
      Expr b_k = exp(b_norm * 1.8f);
      Expr b_km1 = b_k - 1.0f;
      Expr c0 = contrast_rgb(x, y)[0];
      Expr c1 = contrast_rgb(x, y)[1];
      Expr c2 = contrast_rgb(x, y)[2];
      Expr sr = linear_to_srgb(clamp(c0, 0.0f, 1.0f));
      Expr sg = linear_to_srgb(clamp(c1, 0.0f, 1.0f));
      Expr sb = linear_to_srgb(clamp(c2, 0.0f, 1.0f));
      Expr r1 = (b_k * sr) / max(b_km1 * sr + 1.0f, 1e-5f);
      Expr g1 = (b_k * sg) / max(b_km1 * sg + 1.0f, 1e-5f);
      Expr b1 = (b_k * sb) / max(b_km1 * sb + 1.0f, 1e-5f);
      Expr mx0 = max(sr, max(sg, sb));
      Expr mn0 = min(sr, min(sg, sb));
      Expr mx1 = max(r1, max(g1, b1));
      Expr mn1 = min(r1, min(g1, b1));
      Expr sat0 = 1.0f - mn0 / (mx0 + 1e-6f);
      Expr sat1 = 1.0f - mn1 / (mx1 + 1e-6f);
      Expr sat_out = 0.75f * sat1 + 0.25f * sat0;
      Expr span0 = mx0 - mn0;
      Func bright_prep{prefix + "_bright_prep"};
      bright_prep(x, y) = Tuple(sr, sg, sb, mx0, span0, mx1, sat_out);
      auto bright_ch = [&](Expr orig_c, Expr sc) {
        Expr pmx0 = bright_prep(x, y)[3];
        Expr pspan0 = bright_prep(x, y)[4];
        Expr pmx1 = bright_prep(x, y)[5];
        Expr psat = bright_prep(x, y)[6];
        Expr out_s = clamp(
            select(pspan0 > 1e-6f,
                   pmx1 * (1.0f - psat * (pmx0 - sc) / max(pspan0, 1e-6f)),
                   pmx1),
            0.0f, 1.0f);
        Expr out_lin = select(hdr && orig_c > 1.0f, orig_c, srgb_to_linear(out_s));
        return select(b_active, max(finite_or_zero(out_lin), 0.0f), orig_c);
      };
      Func bright_rgb{prefix + "_tone_tuple"};
      bright_rgb(x, y) = Tuple(bright_ch(c0, bright_prep(x, y)[0]),
                               bright_ch(c1, bright_prep(x, y)[1]),
                               bright_ch(c2, bright_prep(x, y)[2]));
      tone_stages.push_back(bright_prep);
      tone_stages.push_back(bright_rgb);
      return bright_rgb;
    };

    Func global_tone_tuple = tone_rgb_stages(
        "u5_global", calibrated, clamp(p(kContrast) + sdr(1), -100.0f, 100.0f),
        clamp(p(kHighlights) + sdr(2), -100.0f, 100.0f),
        clamp(p(kShadows) + sdr(3), -100.0f, 100.0f),
        clamp(p(kWhites) + sdr(4), -100.0f, 100.0f), p(kBlacks),
        p(kBrightness));
    Func global_tone{"u5_global_tone"};
    global_tone(x, y, c) =
        select(c == 0, global_tone_tuple(x, y)[0],
               c == 1, global_tone_tuple(x, y)[1],
               global_tone_tuple(x, y)[2]);

    Expr local_exposure_ev = clamp(local_value(0), -5.0f, 5.0f);
    Func local_exposed_tuple = build_hue_preserve_stage(
        "u5_local_exposed_tuple", global_tone(x, y, 0), global_tone(x, y, 1),
        global_tone(x, y, 2),
        [&](Expr v) { return pixcake_exposure_scalar(v, local_exposure_ev); });
    Func local_exposed{"u5_local_exposed"};
    local_exposed(x, y, c) =
        select(c == 0, local_exposed_tuple(x, y)[0],
               c == 1, local_exposed_tuple(x, y)[1],
               local_exposed_tuple(x, y)[2]);
    Func local_tone_tuple = tone_rgb_stages(
        "u5_local", local_exposed, local_value(1), local_value(3),
        local_value(4), local_value(5), local_value(6), local_value(2));
    Func local_tone{"u5_local_tone"};
    local_tone(x, y, c) =
        select(c == 0, local_tone_tuple(x, y)[0],
               c == 1, local_tone_tuple(x, y)[1],
               local_tone_tuple(x, y)[2]);
    Expr local_luma = local_tone(x, y, 0) * 0.2126f +
                      local_tone(x, y, 1) * 0.7152f +
                      local_tone(x, y, 2) * 0.0722f;
    Expr local_chroma =
        max(local_tone(x, y, 0),
            max(local_tone(x, y, 1), local_tone(x, y, 2))) -
        min(local_tone(x, y, 0), min(local_tone(x, y, 1), local_tone(x, y, 2)));
    Expr local_factor =
        max(0.0f, 1.0f +
                      clamp(local_value(11) / 100.0f, -1.0f, 1.0f) +
                      clamp(local_value(10) / 100.0f, -1.0f, 1.0f) *
                          (1.0f - local_chroma));
    Expr local_adjusted =
        local_luma + (local_tone(x, y, c) - local_luma) * local_factor;
    Func blended_tone{"u8_blended_tone"};
    blended_tone(x, y, c) = local_adjusted;
    Func blended_luma{"u8_blended_luma"};
    blended_luma(x, y) = detail::luma(blended_tone, x, y);

    // Preserve the legacy clamped global+local response, then calibrate only
    // the global layer to 3x texture and 4x clarity. Equal-and-opposite local
    // values remove the legacy global term, not the added global response;
    // local-only behavior and mask coverage remain unchanged at global zero.
    constexpr float kGlobalTextureResponseBoost = 2.0f;
    constexpr float kGlobalClarityResponseBoost = 0.35f;
    Expr texture_response =
        slider_response(clamp(p(kTexture) + local_value(7), -100.0f, 100.0f));
    texture_response +=
        slider_response(p(kTexture)) * kGlobalTextureResponseBoost;
    Expr clarity_response =
        slider_response(clamp(p(kClarity)+sdr(5)+local_value(8), -100.0f, 100.0f));
    clarity_response +=
        slider_response(clamp(p(kClarity)+sdr(5),-100.0f,100.0f)) * kGlobalClarityResponseBoost;
    Expr noise_detail_guard =
        1.0f - clamp(p(kNoiseReduction) / 100.0f, 0.0f, 1.0f) * 0.70f;
    Expr structure_ev =
        detail::structure_correction_ev(
            sampled_luma(x, y), fine_luma(x, y), guide_luma, guide_base_luma,
            blended_luma(x, y), texture_response, clarity_response,
            p(kSharpen)*select(p(1731)<=0.0f,1.0f,
                pixelmaster::graph::smooth_unit((abs(sampled_luma(x+1,y)-sampled_luma(x-1,y))+
                    abs(sampled_luma(x,y+1)-sampled_luma(x,y-1)))/(0.004f+p(1731)*0.0015f))),
            p(kSharpenRadius), p(kSharpenDetail)) *
        noise_detail_guard * (1.0f - repair_coverage(x, y));
    Func detailed_tone{"u8_detailed_tone"};
    detailed_tone(x, y, c) =
        max(blended_tone(x, y, c) * pow(2.0f, structure_ev), 0.0f);
    Expr detailed_luma = detail::luma(detailed_tone, x, y);
    Expr display_luma = exposure_highlight_luma(detailed_luma, Expr(1.0f));
    Expr display_ratio = select(detailed_luma > 1.0f / 65536.0f,
                                display_luma / detailed_luma, 0.0f);
    Expr display_linear = select(detailed_luma > 1.0f / 65536.0f,
                                 detailed_tone(x, y, c) * display_ratio,
                                 display_luma);
    Expr raw_defaults_enabled = p(kSourceRawDefaults) > 0.5f;
    Expr raw_display_luma = raw_default_mapped_luma(display_luma, p(kRawDefaultGain));
    Expr raw_display_ratio = select(display_luma > 1.0f / 65536.0f,
                                    raw_display_luma / display_luma, 0.0f);
    display_linear = select(
        raw_defaults_enabled,
        select(display_luma > 1.0f / 65536.0f,
               display_linear * raw_display_ratio, raw_display_luma),
        display_linear);
    // LightCraft b70ae174 ToneMap::hdr/display_hdr (MIT), Copyright (c) 2026
    // ArtCraft Team and contributors. Carry scene headroom alongside bounded
    // chromaticity processing and restore it before the linear float output.
    Expr scene_ev=log(max(detailed_luma,1e-6f)/0.18f)/0.69314718056f;
    Expr white_ev=2.9f-1.6f*clamp(p(kWhites)/100.0f,-1.0f,1.0f);
    Expr lifted_luma=clamp(display_luma,0.0f,1.0f)+(peak-1.0f)*smooth_unit(
        (scene_ev-1.5f)/(max(white_ev+p(1734)+1.0f,2.0f)-1.5f));
    Expr shoulder=1.0f+(peak-1.0f)*(1.0f-exp(-max(detailed_luma-1.0f,0.0f)/max(peak-1.0f,1e-6f)));
    Expr hdr_luma=select(raw_defaults_enabled,lifted_luma,select(detailed_luma<=1.0f,detailed_luma,shoulder));
    Func hdr_linear{"hdr_linear"},hdr_scale{"hdr_scale"};
    hdr_linear(x,y,c)=max(detailed_tone(x,y,c),0.0f)*select(detailed_luma>1e-6f,hdr_luma/max(detailed_luma,1e-6f),0.0f);
    hdr_scale(x,y)=select(hdr && peak>1.0f,max(1.0f,max(hdr_linear(x,y,0),max(hdr_linear(x,y,1),hdr_linear(x,y,2)))),1.0f);
    display_linear=select(hdr && peak>1.0f,hdr_linear(x,y,c)/hdr_scale(x,y),display_linear);
    Func display_rgb{"u5_display_rgb"};
    display_rgb(x, y, c) =
        clamp(linear_to_srgb(display_linear), 0.0f, 1.0f);

    Expr selected_features = face_mask_sample(1);
    Expr teeth = semantic_union(9) * selected_features;
    Expr eyes = semantic_union(7) * selected_features;
    Expr eye_white = semantic_union(15) * (1.0f - semantic_union(16)) * selected_features;
    Expr teeth_w_alpha = teeth * strength(kTeethDesaturation);
    Expr teeth_b_alpha = teeth * strength(kTeethBrightness);
    Expr teeth_deg = strength(kTeethWhite);
    const auto &teeth_pair = portrait::pixcake_detail::teeth_pair_lut();
    Func teeth_whiten_slice{"u14_teeth_whiten_slice"},
        teeth_bright_slice{"u14_teeth_bright_slice"},
        teeth_whitened{"u14_teeth_whitened"},
        teeth_color{"u14_teeth_color"};
    teeth_whiten_slice(x, y, c) = teeth_pair(x, y, c);
    teeth_bright_slice(x, y, c) = teeth_pair(x, y, c + 3);
    teeth_whitened(x, y, c) = skin_whiten::apply(
        teeth_whiten_slice, display_rgb(x, y, 0), display_rgb(x, y, 1),
        display_rgb(x, y, 2), c, teeth_w_alpha, teeth_deg);
    teeth_color(x, y, c) = skin_whiten::apply(
        teeth_bright_slice, teeth_whitened(x, y, 0), teeth_whitened(x, y, 1),
        teeth_whitened(x, y, 2), c, teeth_b_alpha, teeth_deg);

    const bool device_supports_fp64 =
        !get_target().has_feature(Target::Metal) &&
        (!get_target().has_feature(Target::OpenCL) ||
         get_target().has_feature(Target::CLDoubles));
    Expr eye_region = clamp(
        max(eyes, max(semantic_union(15), semantic_union(16)) * selected_features),
        0.0f, 1.0f);
    Expr eye_pupil = clamp(semantic_union(16) * selected_features, 0.0f, 1.0f);
    Expr eye_white_scale = clamp(p(kEyeBrightWhite) / 100.0f, 0.0f, 1.0f);
    Expr eye_hl_scale = clamp(p(kEyeBrightHighlight) / 100.0f, 0.0f, 1.0f);
    Expr eye_pupil_scale = clamp(p(kEyeBrightPupil) / 100.0f, 0.0f, 1.0f);
    Func eye_catchlight_raw{"u14_eye_catchlight_raw"};
    Func eye_catchlight_h{"u14_eye_catchlight_h"};
    Expr eye_high_feathered;
    if (enable_portraiture) {
      Expr min_tx = -tile_origin_x;
      Expr max_tx = max(canvas_width - 1 - tile_origin_x, 0);
      Expr min_ty = -tile_origin_y;
      Expr max_ty = max(canvas_height - 1 - tile_origin_y, 0);
      Expr cl_raw_f = portrait::pixcake_detail::detect_eye_catchlight_raw(
          display_rgb, x, y, eye_pupil, strength(kEyeBright), tile_origin_x,
          tile_origin_y, canvas_width, canvas_height);
      eye_catchlight_raw(x, y) = cast<uint8_t>(clamp(
          cast<int32_t>(round(clamp(cl_raw_f, 0.0f, 1.0f) * 255.0f)), 0, 255));
      static constexpr float kGauss7[7] = {
          0.06f, 0.13f, 0.19f, 0.24f, 0.19f, 0.13f, 0.06f};
      Expr f_step = clamp(
          cast<int32_t>(round(min(cast<float>(canvas_width), cast<float>(canvas_height)) *
                              (1.0f / 1024.0f))),
          1, 3);
      Expr cl_h_acc = Expr(0.0f);
      for (int d = -3; d <= 3; ++d) {
        Expr sx = clamp(x + d * f_step, min_tx, max_tx);
        cl_h_acc = cl_h_acc + Expr(kGauss7[d + 3]) * cast<float>(eye_catchlight_raw(sx, y));
      }
      eye_catchlight_h(x, y) = select(
          strength(kEyeBright) > 0.001f,
          cast<uint8_t>(clamp(cast<int32_t>(round(cl_h_acc)), 0, 255)),
          cast<uint8_t>(0));
      Expr cl_v_acc = Expr(0.0f);
      for (int d = -3; d <= 3; ++d) {
        Expr sy = clamp(y + d * f_step, min_ty, max_ty);
        cl_v_acc = cl_v_acc + Expr(kGauss7[d + 3]) * cast<float>(eye_catchlight_h(x, sy));
      }
      eye_high_feathered = select(
          strength(kEyeBright) > 0.001f,
          clamp(cl_v_acc * (1.0f / 255.0f), 0.0f, 1.0f),
          0.0f);
    }
    auto eye_bright_vals =
        portrait::pixcake_detail::apply_pixcake_bright_eye_rgb(
            teeth_color, display_rgb, x, y, eye_region, eye_pupil,
            strength(kEyeBright), tile_origin_x, tile_origin_y, canvas_width,
            canvas_height, enable_portraiture,
            eye_white_scale, eye_hl_scale, eye_pupil_scale, eye_high_feathered);
    Func eye_bright_tuple{"u14_eye_bright_tuple"};
    eye_bright_tuple(x, y) =
        Tuple(eye_bright_vals[0], eye_bright_vals[1], eye_bright_vals[2]);
    auto eye_red_vals =
        portrait::pixcake_detail::apply_pixcake_eye_whiten_rgb(
            {eye_bright_tuple(x, y)[0], eye_bright_tuple(x, y)[1],
             eye_bright_tuple(x, y)[2]},
            display_rgb, x, y, eye_white, strength(kEyeRed), tile_origin_x,
            tile_origin_y, canvas_width, canvas_height, enable_portraiture,
            device_supports_fp64);
    Func eye_red_tuple{"u14_eye_red_tuple"};
    eye_red_tuple(x, y) = Tuple(
        clamp(finite_or_zero(eye_red_vals[0]), 0.0f, 1.0f),
        clamp(finite_or_zero(eye_red_vals[1]), 0.0f, 1.0f),
        clamp(finite_or_zero(eye_red_vals[2]), 0.0f, 1.0f));
    Expr silkworm_deg = strength(kSilkworm);
    Expr sw_mask = clamp(pouch_coverage, 0.0f, 1.0f);
    silkworm::RGBA er_rgba{
        eye_red_tuple(x, y)[0],
        eye_red_tuple(x, y)[1],
        eye_red_tuple(x, y)[2],
        Expr(1.0f)};
    silkworm::Uniforms sw_u{
        silkworm_deg * 0.75f, Expr(1.14f), {Expr(1.29f), Expr(1.29f), Expr(1.29f)}};
    silkworm::RGBA sw_out = silkworm::enhance(er_rgba, sw_mask, sw_mask, sw_u);
    Expr sw_active = silkworm_deg > 0.001f && sw_mask > 0.0f;

    // Portrait makeup & 3D contour adjustment stages (eyebrows, eye makeup, lips, highlight/shadow).
    Func eye_sat_lut{"u14_eye_sat_lut"}, eye_luma_lut{"u14_eye_luma_lut"},
        lip_sat_lut{"u14_lip_sat_lut"}, lip_luma_lut{"u14_lip_luma_lut"};
    eye_sat_lut(x, y, c) = skin_whiten::eye_sat_lut()(
        x, y, c + select(p(kEyeMakeupSat) < 0.0f, 0, 3));
    eye_luma_lut(x, y, c) = skin_whiten::eye_luma_lut()(
        x, y, c + select(p(kEyeMakeupLuma) < 0.0f, 0, 3));
    lip_sat_lut(x, y, c) = skin_whiten::lip_sat_lut()(
        x, y, c + select(p(kLipSat) < 0.0f, 0, 3));
    lip_luma_lut(x, y, c) = skin_whiten::lip_luma_lut()(
        x, y, c + select(p(kLipLuma) < 0.0f, 0, 3));

    auto blend_soft_light = [](Expr base, Expr blend) {
      Expr b = clamp(base, 0.0f, 1.0f);
      Expr s = clamp(blend, 0.0f, 1.0f);
      Expr lo = 2.0f * b * s + b * b * (1.0f - 2.0f * s);
      Expr hi = sqrt(max(b, 0.0f)) * (2.0f * s - 1.0f) + 2.0f * b * (1.0f - s);
      return clamp(select(s < 0.5f, lo, hi), 0.0f, 1.0f);
    };

    Func makeup_eye_rgb{"u14_makeup_eye_rgb"};
    {
      GraphLets lets;
      Expr r0 = lets.bind(select(sw_active, sw_out[0], er_rgba[0]), "mk_r0");
      Expr g0 = lets.bind(select(sw_active, sw_out[1], er_rgba[1]), "mk_g0");
      Expr b0 = lets.bind(select(sw_active, sw_out[2], er_rgba[2]), "mk_b0");

      // Normalized source coordinates mapped to canonical portrait template per person.
      Expr src_nx = lets.bind((full_x + 0.5f) / sw_full_f, "mk_nx");
      Expr src_ny = lets.bind((full_y + 0.5f) / sh_full_f, "mk_ny");

      Expr sh_hl_deg = strength(kStereoHighlight);
      Expr sh_sd_deg = strength(kStereoShadow);
      Expr contour_on = sh_hl_deg > 0.001f || sh_sd_deg > 0.001f;
      Expr em_enh = strength(kEyeMakeupEnhance);
      Expr em_sat = clamp(abs(p(kEyeMakeupSat)) / 100.0f, 0.0f, 1.0f);
      Expr em_lum = clamp(abs(p(kEyeMakeupLuma)) / 100.0f, 0.0f, 1.0f);
      Expr em_str = strength(kEyeMakeupStereo);
      Expr em_any = em_enh > 0.001f || em_sat > 0.001f || em_lum > 0.001f || em_str > 0.001f;

      std::array<Expr, 4> pose_valid;
      std::array<Expr, 4> pose_sx;
      std::array<Expr, 4> pose_sy;
      for (int pid = 0; pid < 4; ++pid) {
        const int pb = kInternalFacePoseBase + pid * 7;
        pose_valid[pid] = lets.bind(p(pb + 6) > 0.5f, "mk_pv");
        pose_sx[pid] = lets.bind(p(pb + 0) * src_nx + p(pb + 1) * src_ny + p(pb + 2), "mk_psx");
        pose_sy[pid] = lets.bind(p(pb + 3) * src_nx + p(pb + 4) * src_ny + p(pb + 5), "mk_psy");
      }
      Expr any_pose_valid = lets.bind(
          pose_valid[0] || pose_valid[1] || pose_valid[2] || pose_valid[3], "mk_apv");

      // #38 Anatomical 3D facial highlight & shadow SoftLight contour.
      Expr fskin_m = lets.bind(
          clamp(semantic_union(3) * (1.0f - selected_features), 0.0f, 1.0f), "mk_fsm");
      Expr hl_num = Expr(0.0f), sd_num = Expr(0.0f), fc_wsum = Expr(0.0f);
      for (int pid = 0; pid < 4; ++pid) {
        Expr u_f = (pose_sx[pid] - 95.0f) * (1.0f / 901.0f);
        Expr v_f = (pose_sy[pid] - 40.0f) * (1.0f / 1081.0f);
        Expr hl_p = select(contour_on && pose_valid[pid],
                           skin_whiten::sample_contour_atlas(u_f, v_f, 0, 0.5f), 0.5f);
        Expr sd_p = select(contour_on && pose_valid[pid],
                           skin_whiten::sample_contour_atlas(u_f, v_f, 1, 0.5f), 0.5f);
        Expr wp = lets.bind(
            select(contour_on && pose_valid[pid],
                   max(local_ai_sample(pid * 17 + 3), local_ai_sample(pid * 17 + 12)), 0.0f),
            "mk_fcw");
        hl_num = hl_num + wp * hl_p;
        sd_num = sd_num + wp * sd_p;
        fc_wsum = fc_wsum + wp;
      }
      Expr inv_fcw = 1.0f / max(fc_wsum, 1e-4f);
      Expr hl_raw = lets.bind(select(fc_wsum > 1e-4f, hl_num * inv_fcw, 0.5f), "mk_hlr");
      Expr sd_raw = lets.bind(select(fc_wsum > 1e-4f, sd_num * inv_fcw, 0.5f), "mk_sdr");
      Expr hl_s = lets.bind(clamp(hl_raw - (128.0f / 255.0f - 0.5f), 0.0f, 1.0f), "mk_hls");
      Expr sd_s = lets.bind(clamp(sd_raw - (128.0f / 255.0f - 0.5f), 0.0f, 1.0f), "mk_sds");
      Expr hl_a = lets.bind(fskin_m * sh_hl_deg, "mk_hla");
      Expr sd_a = lets.bind(fskin_m * sh_sd_deg, "mk_sda");
      Expr r_hl = lets.bind(select(sh_hl_deg > 0.001f && hl_a > 0.001f,
                                   lerp(r0, blend_soft_light(r0, hl_s), hl_a), r0), "mk_rhl");
      Expr g_hl = lets.bind(select(sh_hl_deg > 0.001f && hl_a > 0.001f,
                                   lerp(g0, blend_soft_light(g0, hl_s), hl_a), g0), "mk_ghl");
      Expr b_hl = lets.bind(select(sh_hl_deg > 0.001f && hl_a > 0.001f,
                                   lerp(b0, blend_soft_light(b0, hl_s), hl_a), b0), "mk_bhl");
      Expr r1 = lets.bind(select(sh_sd_deg > 0.001f && sd_a > 0.001f,
                                 lerp(r_hl, blend_soft_light(r_hl, sd_s), sd_a), r_hl), "mk_r1");
      Expr g1 = lets.bind(select(sh_sd_deg > 0.001f && sd_a > 0.001f,
                                 lerp(g_hl, blend_soft_light(g_hl, sd_s), sd_a), g_hl), "mk_g1");
      Expr b1 = lets.bind(select(sh_sd_deg > 0.001f && sd_a > 0.001f,
                                 lerp(b_hl, blend_soft_light(b_hl, sd_s), sd_a), b_hl), "mk_b1");

      // Eyebrow enhancement LUT on brows semantic region.
      Expr brow_deg = strength(kBrowEnhance);
      Expr brow_m = lets.bind(semantic_union(6) * selected_features, "mk_bm");
      Expr r2 = lets.bind(skin_whiten::apply(skin_whiten::eyebrow_lut(), r1, g1, b1, 0, brow_m, brow_deg), "mk_r2");
      Expr g2 = lets.bind(skin_whiten::apply(skin_whiten::eyebrow_lut(), r1, g1, b1, 1, brow_m, brow_deg), "mk_g2");
      Expr b2 = lets.bind(skin_whiten::apply(skin_whiten::eyebrow_lut(), r1, g1, b1, 2, brow_m, brow_deg), "mk_b2");

      // #40 Anatomical eyelid makeup mask & SoftLight stereo contour (excluding sclera/pupil).
      Expr warped_eye_m = Expr(0.0f);
      Expr es_best_a = Expr(0.0f);
      Expr es_best_v = Expr(0.5f);
      for (int pid = 0; pid < 4; ++pid) {
        Expr u_l = (pose_sx[pid] - 200.0f) * (1.0f / 300.0f);
        Expr v_l = (pose_sy[pid] - 400.0f) * (1.0f / 300.0f);
        Expr u_r = (pose_sx[pid] - 500.0f) * (1.0f / 300.0f);
        Expr v_r = (pose_sy[pid] - 400.0f) * (1.0f / 300.0f);
        Expr ml = select(em_any && pose_valid[pid],
                         skin_whiten::sample_contour_atlas(u_l, v_l, 2, 0.0f), 0.0f);
        Expr mr = select(em_any && pose_valid[pid],
                         skin_whiten::sample_contour_atlas(u_r, v_r, 3, 0.0f), 0.0f);
        warped_eye_m = max(warped_eye_m, max(ml, mr));
        Expr esl_v = select(em_str > 0.001f && pose_valid[pid],
                            skin_whiten::sample_contour_atlas(u_l, v_l, 4, 0.5f), 0.5f);
        Expr esl_a = select(em_str > 0.001f && pose_valid[pid],
                            skin_whiten::sample_contour_atlas(u_l, v_l, 5, 0.0f), 0.0f);
        Expr esr_v = select(em_str > 0.001f && pose_valid[pid],
                            skin_whiten::sample_contour_atlas(u_r, v_r, 6, 0.5f), 0.5f);
        Expr esr_a = select(em_str > 0.001f && pose_valid[pid],
                            skin_whiten::sample_contour_atlas(u_r, v_r, 7, 0.0f), 0.0f);
        Expr esp_a = lets.bind(max(esl_a, esr_a), "mk_esa");
        Expr esp_v = lets.bind(select(esl_a >= esr_a, esl_v, esr_v), "mk_esv");
        Expr take_p = esp_a > es_best_a;
        es_best_v = select(take_p, esp_v, es_best_v);
        es_best_a = max(es_best_a, esp_a);
      }
      Expr eye_dil = max(
          max(semantic_union_at(7, local_mask_x - 3.5f, local_mask_y - 2.5f),
              semantic_union_at(7, local_mask_x + 3.5f, local_mask_y - 2.5f)),
          max(semantic_union_at(7, local_mask_x, local_mask_y - 5.0f),
              semantic_union_at(7, local_mask_x, local_mask_y + 3.0f)));
      Expr face_sil = lets.bind(
          clamp(semantic_union(3) + semantic_union(6) + semantic_union(7), 0.0f, 1.0f),
          "mk_fsil");
      Expr eyeball = lets.bind(clamp(max(semantic_union(15), semantic_union(16)), 0.0f, 1.0f), "mk_eb");
      Expr raw_eyelid = select(any_pose_valid, warped_eye_m * face_sil, max(eyes, eye_dil * 0.85f));
      Expr eyelid_m = lets.bind(
          select(em_any, clamp(raw_eyelid * (1.0f - eyeball), 0.0f, 1.0f), 0.0f),
          "mk_elm");
      Expr r3 = lets.bind(skin_whiten::apply(skin_whiten::eyeshadow_lut(), r2, g2, b2, 0, eyelid_m, em_enh), "mk_r3");
      Expr g3 = lets.bind(skin_whiten::apply(skin_whiten::eyeshadow_lut(), r2, g2, b2, 1, eyelid_m, em_enh), "mk_g3");
      Expr b3 = lets.bind(skin_whiten::apply(skin_whiten::eyeshadow_lut(), r2, g2, b2, 2, eyelid_m, em_enh), "mk_b3");
      Expr r4 = lets.bind(skin_whiten::apply(eye_sat_lut, r3, g3, b3, 0, eyelid_m, em_sat), "mk_r4");
      Expr g4 = lets.bind(skin_whiten::apply(eye_sat_lut, r3, g3, b3, 1, eyelid_m, em_sat), "mk_g4");
      Expr b4 = lets.bind(skin_whiten::apply(eye_sat_lut, r3, g3, b3, 2, eyelid_m, em_sat), "mk_b4");
      Expr em_lum_eff = em_lum * 0.70f;
      Expr r5 = lets.bind(skin_whiten::apply(eye_luma_lut, r4, g4, b4, 0, eyelid_m, em_lum_eff), "mk_r5");
      Expr g5 = lets.bind(skin_whiten::apply(eye_luma_lut, r4, g4, b4, 1, eyelid_m, em_lum_eff), "mk_g5");
      Expr b5 = lets.bind(skin_whiten::apply(eye_luma_lut, r4, g4, b4, 2, eyelid_m, em_lum_eff), "mk_b5");
      Expr es_alpha = lets.bind(
          clamp(es_best_a * face_sil * (1.0f - eyeball) * em_str, 0.0f, 1.0f),
          "mk_esal");
      Expr ch_in = select(c == 0, r5, c == 1, g5, b5);
      Expr ch_out = select(em_str > 0.001f && es_alpha > 0.001f,
                           lerp(ch_in, blend_soft_light(ch_in, es_best_v), es_alpha), ch_in);
      makeup_eye_rgb(x, y, c) = lets.finish(clamp(finite_or_zero(ch_out), 0.0f, 1.0f));
    }

    Func makeup_lip_rgb{"u14_makeup_lip_rgb"};
    {
      GraphLets lets;
      Expr r0 = lets.bind(makeup_eye_rgb(x, y, 0), "ml_r0");
      Expr g0 = lets.bind(makeup_eye_rgb(x, y, 1), "ml_g0");
      Expr b0 = lets.bind(makeup_eye_rgb(x, y, 2), "ml_b0");
      Expr lip_enh = strength(kLipEnhance);
      Expr lip_sat = clamp(abs(p(kLipSat)) / 100.0f, 0.0f, 1.0f);
      Expr lip_lum = clamp(abs(p(kLipLuma)) / 100.0f, 0.0f, 1.0f);
      Expr lip_str = strength(kLipStereo);
      // #41 Soft thin-lip mask expansion (protecting teeth & oral cavity) + 0.80 opacity calibration.
      Expr lip_raw = semantic_union(8);
      Expr lip_dil = max(
          max(semantic_union_at(8, local_mask_x - 1.2f, local_mask_y),
              semantic_union_at(8, local_mask_x + 1.2f, local_mask_y)),
          max(semantic_union_at(8, local_mask_x, local_mask_y - 1.2f),
              semantic_union_at(8, local_mask_x, local_mask_y + 1.2f)));
      Expr mouth_inner = clamp(max(semantic_union(9), semantic_union(14)), 0.0f, 1.0f);
      Expr lips_m = lets.bind(
          clamp(max(lip_raw, lip_dil * 0.65f) * (1.0f - mouth_inner) * selected_features,
                0.0f, 1.0f),
          "ml_lm");

      // Lip enhance: healthy rose richness + gentle glossy plump contrast.
      Expr r1 = lets.bind(skin_whiten::apply(skin_whiten::lip_sat_pos_lut(), r0, g0, b0, 0, lips_m, lip_enh * 0.65f), "ml_r1");
      Expr g1 = lets.bind(skin_whiten::apply(skin_whiten::lip_sat_pos_lut(), r0, g0, b0, 1, lips_m, lip_enh * 0.65f), "ml_g1");
      Expr b1 = lets.bind(skin_whiten::apply(skin_whiten::lip_sat_pos_lut(), r0, g0, b0, 2, lips_m, lip_enh * 0.65f), "ml_b1");
      Expr r2 = lets.bind(skin_whiten::apply(lip_sat_lut, r1, g1, b1, 0, lips_m, lip_sat * 0.80f), "ml_r2");
      Expr g2 = lets.bind(skin_whiten::apply(lip_sat_lut, r1, g1, b1, 1, lips_m, lip_sat * 0.80f), "ml_g2");
      Expr b2 = lets.bind(skin_whiten::apply(lip_sat_lut, r1, g1, b1, 2, lips_m, lip_sat * 0.80f), "ml_b2");
      Expr r3 = lets.bind(skin_whiten::apply(lip_luma_lut, r2, g2, b2, 0, lips_m, lip_lum * 0.80f), "ml_r3");
      Expr g3 = lets.bind(skin_whiten::apply(lip_luma_lut, r2, g2, b2, 1, lips_m, lip_lum * 0.80f), "ml_g3");
      Expr b3 = lets.bind(skin_whiten::apply(lip_luma_lut, r2, g2, b2, 2, lips_m, lip_lum * 0.80f), "ml_b3");
      Expr yl = lets.bind(0.299f * r3 + 0.587f * g3 + 0.114f * b3, "ml_yl");
      Expr stereo_w = lets.bind(clamp(lip_str + lip_enh * 0.30f, 0.0f, 1.0f) * lips_m, "ml_sw");
      Expr l_hl = clamp((yl - 0.42f) / 0.38f, 0.0f, 1.0f);
      Expr gloss = lets.bind(l_hl * l_hl * (3.0f - 2.0f * l_hl) * stereo_w * 0.14f, "ml_gl");
      Expr depth = lets.bind(1.0f - clamp((0.40f - yl) / 0.30f, 0.0f, 1.0f) * stereo_w * 0.18f, "ml_dp");
      Expr ch_in = select(c == 0, r3, c == 1, g3, b3);
      Expr gloss_k = select(c == 0, gloss, c == 1, gloss * 0.88f, gloss * 0.85f);
      Expr ch_out = select(stereo_w > 0.001f, clamp(ch_in * depth + gloss_k, 0.0f, 1.0f), ch_in);
      makeup_lip_rgb(x, y, c) = lets.finish(clamp(finite_or_zero(ch_out), 0.0f, 1.0f));
    }

    Func beauty_display_tuple{"u14_beauty_display_tuple"};
    Expr no_beauty_display =
        params(kTeethDesaturation) == 0.0f &&
        params(kTeethBrightness) == 0.0f &&
        params(kTeethWhite) == 0.0f &&
        params(kEyeBright) == 0.0f &&
        params(kEyeRed) == 0.0f &&
        params(kSilkworm) == 0.0f &&
        params(kStereoHighlight) == 0.0f &&
        params(kStereoShadow) == 0.0f &&
        params(kBrowEnhance) == 0.0f &&
        params(kEyeMakeupEnhance) == 0.0f &&
        params(kEyeMakeupSat) == 0.0f &&
        params(kEyeMakeupLuma) == 0.0f &&
        params(kEyeMakeupStereo) == 0.0f &&
        params(kLipEnhance) == 0.0f &&
        params(kLipSat) == 0.0f &&
        params(kLipLuma) == 0.0f &&
        params(kLipStereo) == 0.0f;
    if (get_target().has_gpu_feature()) {
      beauty_display_tuple(x, y) = Tuple(
          clamp(finite_or_zero(select(no_beauty_display, display_rgb(x, y, 0),
                                      makeup_lip_rgb(x, y, 0))), 0.0f, 1.0f),
          clamp(finite_or_zero(select(no_beauty_display, display_rgb(x, y, 1),
                                      makeup_lip_rgb(x, y, 1))), 0.0f, 1.0f),
          clamp(finite_or_zero(select(no_beauty_display, display_rgb(x, y, 2),
                                      makeup_lip_rgb(x, y, 2))), 0.0f, 1.0f));
    } else {
      beauty_display_tuple(x, y) = Tuple(
          clamp(finite_or_zero(makeup_lip_rgb(x, y, 0)), 0.0f, 1.0f),
          clamp(finite_or_zero(makeup_lip_rgb(x, y, 1)), 0.0f, 1.0f),
          clamp(finite_or_zero(makeup_lip_rgb(x, y, 2)), 0.0f, 1.0f));
    }

    Expr custom_mask_x = (full_x + 0.5f) * cast<float>(custom_masks.dim(0).extent()) /
                             cast<float>(source_full_width) - 0.5f;
    Expr custom_mask_y = (full_y + 0.5f) * cast<float>(custom_masks.dim(1).extent()) /
                             cast<float>(source_full_height) - 0.5f;
    auto local_custom_sample = [&](Expr channel) {
      return sample_u8(bounded_custom_masks, custom_mask_x, custom_mask_y, channel);
    };
    auto local_curve_sample = [&](Expr value, Expr record, Expr channel) {
      Expr scaled = clamp(value, 0.0f, 1.0f) * 255.0f;
      Expr base = cast<int>(floor(scaled));
      Expr frac = scaled - floor(scaled);
      Expr lo = (record * 256 + clamp(base, 0, 255)) * 4 + channel;
      Expr hi = (record * 256 + clamp(base + 1, 0, 255)) * 4 + channel;
      return finite_or_zero(lerp(local_curve(lo), local_curve(hi), frac));
    };
    Expr global_hsl_active = p(kHslBase) != 0.0f;
    for (int i = 1; i < 24; ++i) global_hsl_active = global_hsl_active || p(kHslBase + i) != 0.0f;
    auto local_hsl_rgb = [&](Expr red, Expr green, Expr blue, Expr record) {
      return smooth_display_hsl_rgb(
          red, green, blue,
          [&](int sector, int comp) {
            return local_hsl(record * 24 + sector * 3 + comp);
          });
    };

    RDom local_record_domain(
        0, clamp(local_adjustment_count, 0, kLocalAdjustmentMaxRecords),
        "local_record_domain");
    Expr dense = local_record_domain.x;
    Func local_weight{"u8_local_effect_weight"};
    Func local_sum{"u8_local_effect_sum"};
    local_weight(x, y) = 0.0f;
    local_sum(x, y) = Tuple(0.0f, 0.0f, 0.0f);
    Expr packed = cast<int>(round(p(kLocalAdjustmentBank + dense * kLocalAdjustmentRecordValues)));
    Expr mask = packed / 32;
    Expr raw_semantic = packed % 32;
    Expr semantic = clamp(raw_semantic, 0, kLocalAdjustmentSemantics - 1);
    Expr valid_ai = ((mask == 1) || (mask >= 3 && mask <= 6)) &&
                    raw_semantic >= 0 && raw_semantic < kLocalAdjustmentSemantics;
    Expr valid_background = mask == 2 && raw_semantic == 0;
    Expr valid_custom = mask >= 7 && mask <= 14 && raw_semantic == 0;
    Expr record = clamp(select(mask <= 6, (mask - 1) * kLocalAdjustmentSemantics + semantic,
                               kLocalAdjustmentAiRecords + mask - 7), 0,
                       kLocalAdjustmentMaxRecords - 1);
    Expr coverage = select(
        mask == 2, local_ai_sample(11), mask == 1,
        max(local_ai_sample(semantic),
            max(local_ai_sample(kLocalAdjustmentSemantics + semantic),
                max(local_ai_sample(2 * kLocalAdjustmentSemantics + semantic),
                    local_ai_sample(3 * kLocalAdjustmentSemantics + semantic)))),
        mask >= 3 && mask <= 6,
        local_ai_sample((mask - 3) * kLocalAdjustmentSemantics + semantic),
        mask >= 7 && mask <= 14, local_custom_sample(mask - 7), 0.0f);
    coverage = select(mask == 2 && raw_semantic != 0, 0.0f, clamp(coverage, 0.0f, 1.0f));
    Expr active = valid_ai || valid_background || valid_custom;
    coverage = select(active, coverage, 0.0f);
    Expr bd0 = beauty_display_tuple(x, y)[0];
    Expr bd1 = beauty_display_tuple(x, y)[1];
    Expr bd2 = beauty_display_tuple(x, y)[2];
    Expr r0 = local_curve_sample(bd0, record, 0);
    Expr g0 = local_curve_sample(bd1, record, 0);
    Expr b0 = local_curve_sample(bd2, record, 0);
    Expr r = local_curve_sample(r0, record, 1);
    Expr g = local_curve_sample(g0, record, 2);
    Expr b = local_curve_sample(b0, record, 3);
    auto local_adj = local_hsl_rgb(r, g, b, record);
    local_weight(x, y) += coverage;
    local_sum(x, y) += Tuple(coverage * (local_adj[0] - bd0),
                             coverage * (local_adj[1] - bd1),
                             coverage * (local_adj[2] - bd2));
    Expr local_denominator = max(1.0f, local_weight(x, y));
    Func local_display_rgb{"u8_local_display_rgb"};
    local_display_rgb(x, y, c) = select(c == 0,
        clamp(bd0 + local_sum(x, y)[0] / local_denominator, 0.0f, 1.0f),
        c == 1,
        clamp(bd1 + local_sum(x, y)[1] / local_denominator, 0.0f, 1.0f),
        clamp(bd2 + local_sum(x, y)[2] / local_denominator, 0.0f, 1.0f));


    // Tone-curve sidecar: 1D float LUT, sample-major channel-minor
    // (sample * 4 + channel), channel 0 = master (RGB), 1..3 = R/G/B.
    // Master is applied first, then the per-channel curve, matching the
    // legacy Lightroom-style stage order.
    auto curve_sample = [&](Expr value, Expr channel) {
      Expr scaled =
          clamp(value, 0.0f, 1.0f) * cast<float>(curve_samples - 1);
      Expr base = cast<int>(floor(scaled));
      Expr frac = scaled - floor(scaled);
      Expr lo = clamp(base, 0, curve_samples - 1) * 4 + channel;
      Expr hi = clamp(base + 1, 0, curve_samples - 1) * 4 + channel;
      return finite_or_zero(lerp(curves(lo), curves(hi), frac));
    };
    // Exact PixCake HSLTuner.frag + CPUHSLTuner (0x1473700f0) Vibrance + CPUSaturation (0x147394860):
    // sRGB -> linear -> ProPhoto -> inv_contrast (ei) -> [Vibrance -> HSL] -> contrast (ek)
    // -> ProPhoto Y-preserving Saturation -> linear sRGB -> sRGB.
    std::vector<Func> color_stages;
    Expr vib_active = abs(p(kVibrance)) > 1e-4f;
    Expr sat_active = abs(p(kSaturation)) > 1e-4f;
    Expr pixcake_color_active = global_hsl_active || vib_active || sat_active;

    Func color_pp_in{"u26_color_pp_in"};
    Expr lr_in = composition::srgb_to_linear(local_display_rgb(x, y, 0));
    Expr lg_in = composition::srgb_to_linear(local_display_rgb(x, y, 1));
    Expr lb_in = composition::srgb_to_linear(local_display_rgb(x, y, 2));
    color_pp_in(x, y) = Tuple(
        clamp(lr_in * 0.52925831f + lg_in * 0.33015621f + lb_in * 0.14058548f, 0.0f, 1.0f),
        clamp(lr_in * 0.098386407f + lg_in * 0.87345207f + lb_in * 0.028161526f, 0.0f, 1.0f),
        clamp(lr_in * 0.016864598f + lg_in * 0.11764175f + lb_in * 0.86549366f, 0.0f, 1.0f));
    color_stages.push_back(color_pp_in);

    Func color_pp_ei = build_hue_preserve_lut_stage(
        "u26_color_pp_ei", color_pp_in(x, y)[0], color_pp_in(x, y)[1], color_pp_in(x, y)[2],
        pixcake_lut::inv_contrast_lut(), color_stages);

    // PixCake CPUHSLTuner (0x1473700f0) skin-protected HSV Vibrance in ei-ProPhoto space.
    Func color_pp_vib_stats{"u26_color_pp_vib_stats"};
    Expr vr = color_pp_ei(x, y)[0], vg = color_pp_ei(x, y)[1], vb = color_pp_ei(x, y)[2];
    Expr v_mx = max(vr, max(vg, vb));
    Expr v_mn = min(vr, min(vg, vb));
    Expr v_ch = v_mx - v_mn;
    Expr v_sat = select(v_mx > 1e-6f, v_ch / max(v_mx, 1e-6f), 0.0f);
    Expr v_hnum = select(v_ch <= 1e-6f, 0.0f,
                         v_mx == vr, (vg - vb) / max(v_ch, 1e-6f),
                         v_mx == vg, 2.0f + (vb - vr) / max(v_ch, 1e-6f),
                         4.0f + (vr - vg) / max(v_ch, 1e-6f));
    Expr v_h6 = wrap_unit(v_hnum / 6.0f) * 6.0f;
    color_pp_vib_stats(x, y) = Tuple(v_mn, v_mx, v_ch, v_sat, v_h6);
    color_stages.push_back(color_pp_vib_stats);

    Func color_pp_vib_bounds{"u26_color_pp_vib_bounds"};
    Expr smn = color_pp_vib_stats(x, y)[0];
    Expr smx = color_pp_vib_stats(x, y)[1];
    Expr ssat = color_pp_vib_stats(x, y)[3];
    Expr sh6 = color_pp_vib_stats(x, y)[4];
    Expr vv = clamp(p(kVibrance) / 100.0f, -1.0f, 1.0f);
    Expr m16 = clamp(smx * 16.0f, 0.0f, 1.0f);
    Expr g_sh = m16 * (2.0f - m16);
    Expr t_mid = ssat * (1.0f - ssat);
    Expr w_mid = t_mid * (2.0f - t_mid);
    Expr h_skin_raw = sh6 + 1.0f;
    Expr h_skin = select(h_skin_raw < 6.0f, h_skin_raw, h_skin_raw - 6.0f);
    Expr skin_w = clamp(min(h_skin, 1.0f - 4.0f * (h_skin - 1.5f)), 0.0f, 1.0f);
    Expr s_guard = (1.0f - ssat * ssat) * skin_w;
    Expr v_skin = vv * (1.0f - s_guard + s_guard * vv);
    Expr mx_pos = smx * (1.0f + (1.0f - smx) * (0.25f * w_mid * g_sh * v_skin));
    Expr boost_pos = (0.8333333f - 0.404762f * s_guard) * g_sh * v_skin;
    Expr den_pos = max(1.0f - (1.0f - smn) * boost_pos * (1.0f - ssat), 1e-4f);
    Expr mn_pos = mx_pos * (1.0f - ssat / den_pos);
    Expr mx_neg = smx * (1.0f + (1.0f - smx) * (w_mid * g_sh * vv));
    Expr neg_term = (1.0f + 0.25f * vv) * ssat * (1.0f + vv - vv * ssat * 0.5f * (ssat + 1.0f) * g_sh);
    Expr mn_neg = mx_neg * (1.0f - neg_term);
    Expr out_mn = clamp(select(vv > 0.0f, mn_pos, mn_neg), 0.0f, 1.0f);
    Expr out_mx = clamp(select(vv > 0.0f, mx_pos, mx_neg), 0.0f, 1.0f);
    color_pp_vib_bounds(x, y) = Tuple(out_mn, out_mx);
    color_stages.push_back(color_pp_vib_bounds);

    Func color_pp_vib{"u26_color_pp_vib"};
    Expr v_orig_mn = color_pp_vib_stats(x, y)[0];
    Expr v_orig_ch = color_pp_vib_stats(x, y)[2];
    Expr v_new_mn = color_pp_vib_bounds(x, y)[0];
    Expr v_new_mx = color_pp_vib_bounds(x, y)[1];
    Expr v_slope = select(v_orig_ch > 1e-6f, (v_new_mx - v_new_mn) / max(v_orig_ch, 1e-6f), 0.0f);
    auto v_apply = [&](Expr c_val) {
      Expr mapped = clamp(select(v_orig_ch > 1e-6f, v_new_mn + (c_val - v_orig_mn) * v_slope, c_val), 0.0f, 1.0f);
      return select(vib_active, mapped, c_val);
    };
    color_pp_vib(x, y) = Tuple(v_apply(vr), v_apply(vg), v_apply(vb));
    color_stages.push_back(color_pp_vib);

    // PixCake HSLTuner.frag 8-sector HSL in ei-ProPhoto space.
    Func color_pp_hsl{"u26_color_pp_hsl"};
    auto global_hsl_adj = smooth_display_hsl_rgb(
        color_pp_vib(x, y)[0],
        color_pp_vib(x, y)[1],
        color_pp_vib(x, y)[2],
        [&](int sector, int comp) { return p(kHslBase + sector * 3 + comp); });
    color_pp_hsl(x, y) = Tuple(
        select(global_hsl_active, global_hsl_adj[0], color_pp_vib(x, y)[0]),
        select(global_hsl_active, global_hsl_adj[1], color_pp_vib(x, y)[1]),
        select(global_hsl_active, global_hsl_adj[2], color_pp_vib(x, y)[2]));
    color_stages.push_back(color_pp_hsl);

    // Exact Tuling ETEffect_11_9_0_LrSaturation (p1488_1.dxbc) in ei-ProPhoto space
    // BEFORE contrast_lut (ek): Y = 0.288086*R + 0.711914*G.
    Func color_pp_sat{"u26_color_pp_sat"};
    Expr sr_p = color_pp_hsl(x, y)[0], sg_p = color_pp_hsl(x, y)[1], sb_p = color_pp_hsl(x, y)[2];
    Expr sat_scale = 1.0f + clamp(p(kSaturation) / 100.0f, -1.0f, 1.0f);
    Expr pp_y = sr_p * 0.28808594f + sg_p * 0.71191406f;
    Expr sat_r = clamp(pp_y + (sr_p - pp_y) * sat_scale, 0.0f, 1.0f);
    Expr sat_g = clamp(pp_y + (sg_p - pp_y) * sat_scale, 0.0f, 1.0f);
    Expr sat_b = clamp(pp_y + (sb_p - pp_y) * sat_scale, 0.0f, 1.0f);
    color_pp_sat(x, y) = Tuple(
        select(sat_active, sat_r, sr_p),
        select(sat_active, sat_g, sg_p),
        select(sat_active, sat_b, sb_p));
    color_stages.push_back(color_pp_sat);

    Func color_pp_ek = build_hue_preserve_lut_stage(
        "u26_color_pp_ek", color_pp_sat(x, y)[0], color_pp_sat(x, y)[1], color_pp_sat(x, y)[2],
        pixcake_lut::contrast_lut(), color_stages);

    Expr pr_o = color_pp_ek(x, y)[0], pg_o = color_pp_ek(x, y)[1], pb_o = color_pp_ek(x, y)[2];
    Expr out_lin_r = clamp(pr_o * 2.03448720f - pg_o * 0.72769541f - pb_o * 0.30679179f, 0.0f, 1.0f);
    Expr out_lin_g = clamp(-pr_o * 0.22889137f + pg_o * 1.23179183f - pb_o * 0.00290047f, 0.0f, 1.0f);
    Expr out_lin_b = clamp(-pr_o * 0.00853112f - pg_o * 0.15325110f + pb_o * 1.16178221f, 0.0f, 1.0f);
    Func color_pre_calib{"u26_color_pre_calib"};
    color_pre_calib(x, y) = Tuple(
        select(pixcake_color_active, linear_to_srgb(out_lin_r), local_display_rgb(x, y, 0)),
        select(pixcake_color_active, linear_to_srgb(out_lin_g), local_display_rgb(x, y, 1)),
        select(pixcake_color_active, linear_to_srgb(out_lin_b), local_display_rgb(x, y, 2)));
    color_stages.push_back(color_pre_calib);

    // Exact Tuling ETEffect_11_1_0_LrCalibration pass 2 (p565_2.dxbc):
    // Primary saturation (calib_rs/gs/bs) with exact HSV primary weighting & neutral preservation.
    Expr crs_in = clamp(p(kCalibrationBase + 1) / 100.0f, -1.0f, 1.0f);
    Expr cgs_in = clamp(p(kCalibrationBase + 3) / 100.0f, -1.0f, 1.0f);
    Expr cbs_in = clamp(p(kCalibrationBase + 5) / 100.0f, -1.0f, 1.0f);
    Expr calib_sat_active = abs(crs_in) > 1e-4f || abs(cgs_in) > 1e-4f || abs(cbs_in) > 1e-4f;
    Func calib_sat_hsv{"u26_calib_sat_hsv"};
    Expr csr = color_pre_calib(x, y)[0], csg = color_pre_calib(x, y)[1], csb = color_pre_calib(x, y)[2];
    Expr cs_mx = max(csr, max(csg, csb));
    Expr cs_mn = min(csr, min(csg, csb));
    Expr cs_d = cs_mx - cs_mn;
    Expr cs_sat = cs_d / (cs_mx + 1e-10f);
    Expr cs_hraw = select(cs_d <= 1e-10f, 0.0f,
                          cs_mx == csr, wrap_unit((csg - csb) / (6.0f * cs_d + 1e-10f)),
                          cs_mx == csg, (csb - csr) / (6.0f * cs_d + 1e-10f) + (1.0f / 3.0f),
                          (csr - csg) / (6.0f * cs_d + 1e-10f) + (2.0f / 3.0f));
    Expr cs_h = abs(cs_hraw);
    calib_sat_hsv(x, y) = Tuple(cs_h, cs_sat);
    color_stages.push_back(calib_sat_hsv);

    Func hsl_display_tuple{"u26_hsl_display_tuple"};
    {
      GraphLets cl;
      Expr h = cl.bind(calib_sat_hsv(x, y)[0], "cs_h");
      Expr sat = cl.bind(calib_sat_hsv(x, y)[1], "cs_s");
      Expr r2x = cl.bind(crs_in * select(crs_in < 0.0f, 0.8f, 1.0f), "cs_r2x");
      Expr r2y = cl.bind(cgs_in * select(cgs_in < 0.0f, 0.8f, 1.0f), "cs_r2y");
      Expr r2z = cl.bind(cbs_in * select(cbs_in < 0.0f, 0.8f, 1.0f), "cs_r2z");
      Expr s_sum = cl.bind(r2x + r2y + r2z, "cs_sum");
      Expr r1x = cl.bind(clamp((s_sum + 1.6f) * (-2.5f), 0.0f, 1.0f), "cs_r1x");
      Expr r1y = clamp((s_sum + 2.0f) * 2.5f, 0.0f, 1.0f);
      Expr adj_r = cl.bind((-r2x - 1.0f) * r1x + r2x, "cs_ar");
      Expr adj_g = cl.bind((-r2y - 1.0f) * r1x + r2y, "cs_ag");
      Expr adj_b = cl.bind((-r2z - 1.0f) * r1x + r2z, "cs_ab");
      Expr eff_s = cl.bind(select(s_sum < -1.6f, (sat - 1.0f) * r1y + 1.0f, sat), "cs_es");
      Expr tr0 = min(h * 6.06061f, 1.0f);
      Expr r6x = clamp((h - 0.839f) * 6.21118f, 0.0f, 1.0f);
      Expr r6y = clamp((h - 0.333f) * (-5.95238f), 0.0f, 1.0f);
      Expr r6z = clamp((h - 0.165f) * 5.95238f, 0.0f, 1.0f);
      Expr r6w = max((h - 0.165f) * (-6.06061f), 0.0f);
      Expr r4x = clamp((h - 0.498f) * (-6.06061f), 0.0f, 1.0f);
      Expr r4y = clamp((h - 0.333f) * 6.06061f, 0.0f, 1.0f);
      Expr r4z = clamp((h - 0.498f) * 5.78035f, 0.0f, 1.0f);
      Expr r4w = clamp((h - 0.839f) * (-5.95238f), 0.0f, 1.0f);
      Expr r3x = clamp((h - 0.671f) * (-5.78035f), 0.0f, 1.0f);
      Expr r3z = clamp((h - 0.671f) * 5.95238f, 0.0f, 1.0f);
      Expr r3w = clamp((h - 1.0f) * (-6.21118f), 0.0f, 1.0f);
      Expr a_r0 = cl.bind(r6x + r6w, "cs_ar0");
      Expr a_m  = cl.bind(r3z * r3w, "cs_am");
      Expr a_ry = cl.bind(tr0 * r6y, "cs_ary");
      Expr a_yg = cl.bind(r4x * r6z, "cs_ayg");
      Expr a_gc = cl.bind(r4y * r3x, "cs_agc");
      Expr a_cb = cl.bind(r4w * r4z, "cs_acb");
      Expr r7x = a_ry + a_m + a_r0;
      Expr r7y = a_ry + a_yg + a_gc;
      Expr r7z = a_cb + a_gc + a_m;
      Expr m_r = (1.0f - r7x) * 0.52f + r7x;
      Expr m_g = (1.0f - r7y) * 0.10f + r7y;
      Expr m_b = (1.0f - r7z) * 0.38f + r7z;
      Expr l_r = (a_r0 * 0.543f + a_ry * 0.349f + a_m * 0.38f) + (1.0f - sat) * 0.165f;
      Expr l_g = (a_yg * 0.642f + a_ry * 0.349f + a_gc * 0.321f) + (1.0f - sat) * 0.165f;
      Expr l_b = (a_cb * 0.55f + a_gc * 0.321f + a_m * 0.38f) + (1.0f - sat) * 0.165f;
      Expr Y = cl.bind(csr * l_r + csg * l_g + csb * l_b, "cs_Y");
      Expr kr = cl.bind(adj_r * eff_s * m_r, "cs_kr");
      Expr kg = cl.bind(adj_g * eff_s * m_g, "cs_kg");
      Expr kb = cl.bind(adj_b * eff_s * m_b, "cs_kb");
      auto apply_cs = [&](Expr c_in) {
        Expr v1 = c_in - kr * (Y - c_in);
        Expr v2 = v1 - kg * (Y - v1);
        Expr v3 = clamp(v2 - kb * (Y - v2), 0.0f, 1.0f);
        return cl.finish(select(calib_sat_active, v3, c_in));
      };
      hsl_display_tuple(x, y) = Tuple(apply_cs(csr), apply_cs(csg), apply_cs(csb));
    }
    Func hsl_display_rgb{"u26_hsl_display_rgb"};
    hsl_display_rgb(x, y, c) = select(c == 0, hsl_display_tuple(x, y)[0],
                                      c == 1, hsl_display_tuple(x, y)[1],
                                      hsl_display_tuple(x, y)[2]);

    auto lab = composition::lightcraft_lab(
        composition::srgb_to_linear(hsl_display_rgb(x, y, 0)),
        composition::srgb_to_linear(hsl_display_rgb(x, y, 1)),
        composition::srgb_to_linear(hsl_display_rgb(x, y, 2)));
    Func color_lab{"u26_color_lab"};
    color_lab(x, y, c) = select(c == 0, lab[0], c == 1, lab[1], lab[2]);
    Expr color_active = p(kSourceRawDefaults) > 0.5f ||
                        p(composition::kBwEnabled) > 0.5f ||
                        p(composition::kColorGradingEnabled) > 0.5f ||
                        p(1634) > 0.5f;
    Func point_lch{"edit_point_lch"};
    point_lch(x,y)=Tuple(color_lab(x, y, 0),
        sqrt(color_lab(x, y, 1)*color_lab(x, y, 1) + color_lab(x, y, 2)*color_lab(x, y, 2)),
        atan2(color_lab(x, y, 2), color_lab(x, y, 1)));
    RDom point_index(0,8,"edit_point_index");
    point_index.where(point_index.x<clamp(cast<int>(round(p(1634))),0,8)&&p(composition::kBwEnabled)<=0.5f);
    auto point_adjusted=composition::lightcraft_point_lch(point_lch(x,y)[0],point_lch(x,y)[1],point_lch(x,y)[2],point_index.x,p);
    point_lch(x,y)=Tuple(point_adjusted[0],point_adjusted[1],point_adjusted[2]);
    auto adjusted=composition::lightcraft_finish_lch(point_lch(x,y)[0],point_lch(x,y)[1],point_lch(x,y)[2],p,false);
    Func adjusted_lab{"u26_adjusted_lab"};
    adjusted_lab(x, y, c) = select(c == 0, adjusted[0], c == 1, adjusted[1], adjusted[2]);
    auto color = composition::lightcraft_rgb(
        adjusted_lab(x, y, 0), adjusted_lab(x, y, 1), adjusted_lab(x, y, 2));
    Func color_encoded{"edit_color_encoded"};
    Expr neutral_max = max(hsl_display_rgb(x,y,0), max(hsl_display_rgb(x,y,1), hsl_display_rgb(x,y,2)));
    Expr neutral_min = min(hsl_display_rgb(x,y,0), min(hsl_display_rgb(x,y,1), hsl_display_rgb(x,y,2)));
    // Preserve the former HSL identity's neutral-axis cleanup, so sub-ulp
    // white-balance differences do not turn achromatic grain into color noise.
    Expr identity_color = select(neutral_max-neutral_min <= 1e-6f,
        (neutral_max+neutral_min)*0.5f, hsl_display_rgb(x,y,c));
    auto working=[&](int channel){return select(color_active,color[channel],composition::srgb_to_linear(hsl_display_rgb(x,y,channel)));};
    Expr vignetted=composition::lightcraft_vignette(working(0),working(1),working(2),c,
        global_x,global_y,canvas_width,canvas_height,p);
    color_encoded(x, y, c) = select(color_active||p(kVignette)!=0.0f,
        clamp(linear_to_srgb(max(finite_or_zero(vignetted), 0.0f)), 0.0f, 1.0f),
        identity_color);
    // Point Color's probe and application both precede the global display curve,
    // as in LightCraft. Local curves remain part of local adjustment composition.
    // LightCraft finish.rs::curve_luts, b70ae174 (MIT), Copyright (c) 2026
    // ArtCraft Team and the LightCraft contributors. Region cosine windows,
    // endpoint envelope and cumulative maximum precede master/RGB point curves.
    Var curve_index{"parametric_index"};
    std::vector<Func> parametric_intermediates;
    Func region_monotone=composition::parametric_curve(p, &parametric_intermediates);
    if (parametric_intermediates.size() == 3) {
      parametric_intermediates[0].compute_root().bound(parametric_intermediates[0].args()[0], 0, 13);
      parametric_intermediates[1].compute_root().bound(parametric_intermediates[1].args()[0], 0, 1024);
      parametric_intermediates[2].compute_root().bound(parametric_intermediates[2].args()[0], 0, 1024);
    }
    curve_index=region_monotone.args()[0];
    region_monotone.compute_root().bound(curve_index,0,1024);
    Expr parametric_active=p(1720)!=0.0f || p(1721)!=0.0f || p(1722)!=0.0f || p(1723)!=0.0f;
    Expr parametric_position=clamp(color_encoded(x,y,c),0.0f,1.0f)*1023.0f;
    Expr parametric_lo=clamp(cast<int>(floor(parametric_position)),0,1023);
    Expr parametric_value=lerp(region_monotone(parametric_lo),region_monotone(min(parametric_lo+1,1023)),
        parametric_position-floor(parametric_position));
    Expr curve_input=select(parametric_active,parametric_value,color_encoded(x,y,c));
    Func curved{"u5_curved"};
    curved(x,y,c)=select(p(kApplyCurve)>0.5f,
        clamp(curve_sample(curve_sample(curve_input,0),c+1),0.0f,1.0f),color_encoded(x,y,c));
    // Fade.frag polynomial film fade + GlowOverlay.frag soft highlight glow; 0 = exact identity.
    Expr curved_c = curved(x, y, c);
    Expr fade_k = clamp(p(kFade) / 100.0f, 0.0f, 1.0f);
    Expr fade_curve = ((-0.87f * curved_c + 1.515f) * curved_c) * curved_c + 0.24f;
    Func faded_rgb{"u5_faded_rgb"};
    faded_rgb(x, y, c) = select(fade_k > 0.001f, lerp(curved_c, fade_curve, fade_k), curved_c);
    Expr faded_c = faded_rgb(x, y, c);
    Expr glow_k = clamp(p(kSoftGlow) / 100.0f, 0.0f, 1.0f);
    auto glow_tap = [&](int dx, int dy) {
      Expr g = sqrt(clamp(guide_sample(dx, dy, 1), 0.0f, 1.0f));
      return smooth_unit((g - 0.35f) / 0.55f) * g;
    };
    Func glow_field{"u5_glow_field"};
    Expr glow_center = sqrt(clamp(guide_sample(0, 0, 1), 0.0f, 1.0f));
    Expr glow_bloom = select(glow_k > 0.001f,
        (glow_tap(0, 0) * 4.0f + glow_tap(-4, -4) + glow_tap(4, -4) + glow_tap(-4, 4) + glow_tap(4, 4)) * 0.125f,
        0.0f);
    Expr glow_local = select(glow_k > 0.001f, smooth_unit((glow_center - 0.30f) / 0.55f), 0.0f);
    glow_field(x, y) = Tuple(glow_bloom, glow_local);
    Expr glow_val = clamp((glow_field(x, y)[0] * 0.72f + faded_c * glow_field(x, y)[1] * 0.35f) * glow_k, 0.0f, 1.0f);
    Expr glowed_c = select(glow_k > 0.001f, clamp(faded_c + glow_val - faded_c * glow_val, 0.0f, 1.0f), faded_c);
    Func final_rgb{"u5_final_rgb"};
    final_rgb(x,y,c)=glowed_c;

    Expr final_luma = final_rgb(x, y, 0) * 0.2126f +
                      final_rgb(x, y, 1) * 0.7152f +
                      final_rgb(x, y, 2) * 0.0722f;
    Func finish_controls{"u6_finish_controls"};
    Expr finish_gain=1.0f;
    Expr crop_width=sqrt(p(1771)*p(1771)+p(1774)*p(1774));
    Expr crop_height=sqrt(p(1772)*p(1772)+p(1775)*p(1775));
    Expr pixel_scale=min(cast<float>(canvas_width)/max(select(p(1770)>0.5f,crop_width,cast<float>(source_full_width)),1.0f),
        cast<float>(canvas_height)/max(select(p(1770)>0.5f,crop_height,cast<float>(source_full_height)),1.0f));
    Expr finish_grain=composition::grain_offset(global_x,global_y,
        clamp(final_luma*finish_gain,0.0f,1.0f),p);
    finish_controls(x, y, c) =
        select(c == 0, finish_gain, c == 1, finish_grain, 0.0f);
    Func composed_rgb{"u6_composed_rgb"};
    composed_rgb(x, y, c) =
        clamp(finite_or_zero(final_rgb(x, y, c) * finish_controls(x, y, 0) +
                             finish_controls(x, y, 1)),
              0.0f, 1.0f);

    if (float_variant) {
      frame(x,y,c)=select(c==3,clamp(sampled(x,y,3),0.0f,1.0f),
          clamp(composition::srgb_to_linear(composed_rgb(x,y,min(c,2)))*hdr_scale(x,y),0.0f,peak));
      frame.dim(2).set_bounds(0,4).set_stride(1);frame.dim(0).set_stride(4);
      frame.bound(c,0,4).reorder(c,x,y).unroll(c);
    } else {
      frame(x,y)=composition::pack_rgba8(composed_rgb(x,y,0),composed_rgb(x,y,1),composed_rgb(x,y,2),sampled(x,y,3));
    }

    source.dim(2).set_bounds(0, 4).set_stride(1);
    source.dim(0).set_stride(4);
    detail_guide.dim(2)
        .set_bounds(0, detail::kDetailGuideChannels)
        .set_stride(1);
    detail_guide.dim(0).set_stride(detail::kDetailGuideChannels);
    face_mask.dim(2).set_bounds(0, 4).set_stride(1);
    face_mask.dim(0).set_stride(4);
    inpaint_atlas.dim(2).set_bounds(0, 4).set_stride(1);
    inpaint_atlas.dim(0).set_stride(4);
    inpaint_metadata.dim(0).set_bounds(0, 8);
    inpaint_metadata.dim(1).set_bounds(0, 16);
    warp.dim(2).set_bounds(0, 2).set_stride(1);
    warp.dim(0).set_stride(2);
    local_controls.dim(2).set_bounds(0, 13).set_stride(1);
    local_controls.dim(0).set_stride(13);
    local_masks.dim(2).set_bounds(0, kLocalToneChannels).set_stride(1);
    local_masks.dim(0).set_stride(kLocalToneChannels);
    custom_masks.dim(2).set_bounds(0, 8).set_stride(1);
    custom_masks.dim(0).set_stride(8);
    local_curve.dim(0).set_bounds(0, kLocalAdjustmentMaxRecords * 256 * 4);
    local_hsl.dim(0).set_bounds(0, kLocalAdjustmentMaxRecords * 24);
    params.dim(0).set_bounds(0, kRenderParameterFloats);
    source.set_estimates({{0, 1024}, {0, 768}, {0, 4}});
    detail_guide.set_estimates({{0, 256}, {0, 192}, {0, 2}});
    face_mask.set_estimates({{0, 512}, {0, 512}, {0, 4}});
    inpaint_atlas.set_estimates({{0, 512}, {0, 512}, {0, 4}});
    inpaint_lookup.set_estimates({{0, 1024}, {0, 768}});
    inpaint_metadata.set_estimates({{0, 8}, {0, 16}});
    warp.set_estimates({{0, 512}, {0, 512}, {0, 2}});
    local_controls.set_estimates({{0, 512}, {0, 512}, {0, 13}});
    local_masks.set_estimates({{0, 512}, {0, 512}, {0, kLocalToneChannels}});
    custom_masks.set_estimates({{0, 512}, {0, 512}, {0, 8}});
    local_curve.set_estimates({{0, kLocalAdjustmentMaxRecords * 256 * 4}});
    local_hsl.set_estimates({{0, kLocalAdjustmentMaxRecords * 24}});
    local_adjustment_count.set_estimate(8);
    curves.set_estimates({{0, 1024}});
    color_editor.set_estimates({{0, 48}});
    params.set_estimates({{0, kRenderParameterFloats}});
    if (float_variant) frame.set_estimates({{0,1024},{0,768},{0,4}});
    else frame.set_estimates({{0,1024},{0,768}});

    if (get_target().has_gpu_feature()) {
      Var xo{"xo"}, yo{"yo"}, xi{"xi"}, yi{"yi"};
      const bool opencl = get_target().has_feature(Target::OpenCL);
      int tile_width =
          export_schedule
              ? (opencl ? pixelmaster::schedule::kOpenClExportTileWidth
                        : pixelmaster::schedule::kExportTileWidth)
              : (opencl ? pixelmaster::schedule::kOpenClPreviewTileWidth
                        : pixelmaster::schedule::kPreviewTileWidth);
      int tile_height =
          export_schedule
              ? (opencl ? pixelmaster::schedule::kOpenClExportTileHeight
                        : pixelmaster::schedule::kExportTileHeight)
              : (opencl ? pixelmaster::schedule::kOpenClPreviewTileHeight
                        : pixelmaster::schedule::kPreviewTileHeight);
      frame.gpu_tile(x, y, xo, yo, xi, yi, tile_width, tile_height,
                     TailStrategy::GuardWithIf);
      Var pixcake_bx{"pixcake_bx"}, pixcake_by{"pixcake_by"};
      Var pixcake_tx{"pixcake_tx"}, pixcake_ty{"pixcake_ty"};
      if (float_variant) {
        if (enable_portraiture) {
          hdr_linear.compute_root().bound(c, 0, 3)
              .gpu_tile(x, y, pixcake_bx, pixcake_by, pixcake_tx, pixcake_ty,
                        16, 16, TailStrategy::GuardWithIf);
          hdr_scale.compute_root()
              .gpu_tile(x, y, pixcake_bx, pixcake_by, pixcake_tx, pixcake_ty,
                        16, 16, TailStrategy::GuardWithIf);
        } else {
          hdr_scale.compute_at(frame, xi);
          hdr_linear.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        }
      }
      if (enable_portraiture) {
        warp_grid.compute_root()
            .gpu_tile(x, y, pixcake_bx, pixcake_by, pixcake_tx, pixcake_ty,
                      16, 16, TailStrategy::GuardWithIf);
        stretched_y.compute_at(warp_grid, pixcake_tx);
        base_y_fn.compute_at(stretched_y, x);
        sampled.compute_root()
            .bound(c, 0, 4);
        sampled.specialize(no_lens_fx)
            .gpu_tile(x, y, pixcake_bx, pixcake_by, pixcake_tx, pixcake_ty,
                      16, 16, TailStrategy::GuardWithIf);
        sampled.gpu_tile(x, y, pixcake_bx, pixcake_by, pixcake_tx, pixcake_ty,
                         16, 16, TailStrategy::GuardWithIf);
        source_fx_geom.compute_at(sampled, pixcake_tx);
        source_sampled.compute_at(sampled, pixcake_tx).bound(c, 0, 4);
        inpaint_patch.compute_at(sampled, pixcake_tx).bound(c, 0, 4);
        retouch_coverage.compute_at(sampled, pixcake_tx);
      } else {
        sampled.compute_at(frame, xo)
            .store_in(MemoryType::GPUShared)
            .bound(c, 0, 4)
            .unroll(c)
            .gpu_threads(x, y);
        sampled_warp.grid.compute_at(sampled, x);
        sampled_warp.stretched_y.compute_at(sampled, x);
        sampled_warp.base_y.compute_at(sampled, x);
        source_fx_geom.compute_at(sampled, x);
        source_sampled.compute_at(sampled, x).bound(c, 0, 4);
        inpaint_patch.compute_at(sampled, x).bound(c, 0, 4).unroll(c);
        retouch_coverage.compute_at(sampled, x);
        warp_grid.compute_at(frame, xi);
        stretched_y.compute_at(frame, xi);
        base_y_fn.compute_at(frame, xi);
      }
      for (Func &stage : pixcake.stages) {
        const auto args = stage.args();
        stage.compute_root()
            .gpu_tile(args[0], args[1], pixcake_bx, pixcake_by, pixcake_tx,
                      pixcake_ty, 16, 16, TailStrategy::GuardWithIf);
      }
      if (enable_portraiture) {
        if (use_prepared_portraiture) {
          // Prepared-portraiture fast-path (`pm_u5_render_prepared_export` / `_hdr`):
          // `pixcake.stages` is empty, so fuse point-wise denoise/dehaze/prepared-read
          // into a single `pixcake_linear` kernel and keep `local_control_field`,
          // `feature_protection`, and `skin_coverage` inline. This eliminates 6 full-frame
          // GPU kernel launches and ~88 B/px (~385 MB at 2560px) of intermediate VRAM!
          pixcake_linear.compute_root().bound(c, 0, 3)
              .gpu_tile(x, y, pixcake_bx, pixcake_by, pixcake_tx, pixcake_ty,
                        16, 16, TailStrategy::GuardWithIf);
          denoised.compute_at(pixcake_linear, pixcake_tx).bound(c, 0, 3).unroll(c);
          recovered_luma.compute_at(pixcake_linear, pixcake_tx);
          dehazed.compute_at(pixcake_linear, pixcake_tx).bound(c, 0, 3).unroll(c);
        } else {
          denoised.compute_root().bound(c, 0, 3)
              .gpu_tile(x, y, pixcake_bx, pixcake_by, pixcake_tx, pixcake_ty,
                        16, 16, TailStrategy::GuardWithIf);
          recovered_luma.compute_root()
              .gpu_tile(x, y, pixcake_bx, pixcake_by, pixcake_tx, pixcake_ty,
                        16, 16, TailStrategy::GuardWithIf);
          dehazed.compute_root().bound(c, 0, 3)
              .gpu_tile(x, y, pixcake_bx, pixcake_by, pixcake_tx, pixcake_ty,
                        16, 16, TailStrategy::GuardWithIf);
          pixcake_linear.compute_root().bound(c, 0, 3)
              .gpu_tile(x, y, pixcake_bx, pixcake_by, pixcake_tx, pixcake_ty,
                        16, 16, TailStrategy::GuardWithIf);
          // Coverage is reused across the pyramid boundary and display pass.
          feature_protection.compute_root()
              .gpu_tile(x, y, pixcake_bx, pixcake_by, pixcake_tx, pixcake_ty,
                        16, 16, TailStrategy::GuardWithIf);
          skin_coverage.compute_root()
              .gpu_tile(x, y, pixcake_bx, pixcake_by, pixcake_tx, pixcake_ty,
                        16, 16, TailStrategy::GuardWithIf);
          local_control_field.compute_root().bound(c, 0, 13)
              .gpu_tile(x, y, pixcake_bx, pixcake_by, pixcake_tx, pixcake_ty,
                        16, 16, TailStrategy::GuardWithIf);
        }

        Func tone_parent = float_variant ? detailed_tone : display_rgb;
        if (float_variant) {
          detailed_tone.compute_root().bound(c, 0, 3)
              .gpu_tile(x, y, pixcake_bx, pixcake_by, pixcake_tx, pixcake_ty,
                        16, 16, TailStrategy::GuardWithIf);
        } else {
          detailed_tone.compute_at(display_rgb, pixcake_tx).bound(c, 0, 3).unroll(c);
        }
        display_rgb.compute_root().bound(c, 0, 3)
            .gpu_tile(x, y, pixcake_bx, pixcake_by, pixcake_tx, pixcake_ty,
                      16, 16, TailStrategy::GuardWithIf);
        repair_coverage.compute_at(tone_parent, pixcake_tx);
        whitening_input.compute_at(tone_parent, pixcake_tx).bound(c, 0, 3).unroll(c);
        whitened_srgb.compute_at(tone_parent, pixcake_tx).bound(c, 0, 3).unroll(c);
        ruddy_srgb.compute_at(tone_parent, pixcake_tx).bound(c, 0, 3).unroll(c);
        temperature_srgb.compute_at(tone_parent, pixcake_tx).bound(c, 0, 3).unroll(c);
        tinted_srgb.compute_at(tone_parent, pixcake_tx).bound(c, 0, 3).unroll(c);
        lightened_srgb.compute_at(tone_parent, pixcake_tx).bound(c, 0, 3).unroll(c);
        translucency_tuple.compute_at(tone_parent, pixcake_tx);
        skin_preset_lut_tuple.compute_at(tone_parent, pixcake_tx);
        skin_preset_tuple.compute_at(tone_parent, pixcake_tx);
        for (Func &stage : tone_stages) {
          stage.compute_at(tone_parent, pixcake_tx);
        }
        skin_adjusted.compute_at(tone_parent, pixcake_tx).bound(c, 0, 3).unroll(c);
        white_balanced.compute_at(tone_parent, pixcake_tx).bound(c, 0, 3).unroll(c);
        calibrated.compute_at(tone_parent, pixcake_tx).bound(c, 0, 3).unroll(c);
        global_tone.compute_at(tone_parent, pixcake_tx).bound(c, 0, 3).unroll(c);
        local_exposed.compute_at(tone_parent, pixcake_tx).bound(c, 0, 3).unroll(c);
        local_tone.compute_at(tone_parent, pixcake_tx).bound(c, 0, 3).unroll(c);
        blended_tone.compute_at(tone_parent, pixcake_tx).bound(c, 0, 3).unroll(c);
        blended_luma.compute_at(tone_parent, pixcake_tx);

        eye_catchlight_raw.compute_root()
            .gpu_tile(x, y, pixcake_bx, pixcake_by, pixcake_tx, pixcake_ty,
                      16, 16, TailStrategy::GuardWithIf);
        eye_catchlight_h.compute_root()
            .gpu_tile(x, y, pixcake_bx, pixcake_by, pixcake_tx, pixcake_ty,
                      16, 16, TailStrategy::GuardWithIf);
        beauty_display_tuple.compute_root()
            .gpu_tile(x, y, pixcake_bx, pixcake_by, pixcake_tx, pixcake_ty,
                      16, 16, TailStrategy::GuardWithIf);
        teeth_whitened.compute_at(beauty_display_tuple, pixcake_tx).bound(c, 0, 3);
        teeth_color.compute_at(beauty_display_tuple, pixcake_tx).bound(c, 0, 3);
        eye_bright_tuple.compute_at(beauty_display_tuple, pixcake_tx);
        eye_red_tuple.compute_at(beauty_display_tuple, pixcake_tx);
        makeup_eye_rgb.compute_at(beauty_display_tuple, pixcake_tx).bound(c, 0, 3).unroll(c);
        makeup_lip_rgb.compute_at(beauty_display_tuple, pixcake_tx).bound(c, 0, 3).unroll(c);
      } else {
        repair_coverage.compute_at(frame, xi);
        for (Func &stage : tone_stages) {
          stage.compute_at(frame, xi);
        }
        white_balanced.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        calibrated.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        recovered_luma.compute_at(frame, xi);
        dehazed.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        pixcake_linear.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        feature_protection.compute_at(frame, xi);
        skin_coverage.compute_at(frame, xi);
        blemish_reference.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        blemish_difference.compute_at(frame, xi);
        neighborhood_difference.compute_at(frame, xi);
        blemish_interior.compute_at(frame, xi);
        portrait_adjusted.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        whitening_input.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        whitened_srgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        ruddy_srgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        temperature_srgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        tinted_srgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        lightened_srgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        translucency_tuple.compute_at(frame, xi);
        skin_preset_lut_tuple.compute_at(frame, xi);
        skin_preset_tuple.compute_at(frame, xi);
        skin_adjusted.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        global_tone.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        local_control_field.compute_at(frame, xi).bound(c, 0, 13);
        local_exposed.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        local_tone.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        blended_tone.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        blended_luma.compute_at(frame, xi);
        detailed_tone.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        display_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        teeth_whitened.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        teeth_color.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        eye_bright_tuple.compute_at(frame, xi);
        eye_red_tuple.compute_at(frame, xi);
        makeup_eye_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        makeup_lip_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
        beauty_display_tuple.compute_at(frame, xi);
      }

      local_display_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      for (Func &stage : color_stages) {
        stage.compute_at(frame, xi);
      }
      hsl_display_tuple.compute_at(frame, xi);
      hsl_display_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      curved.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      color_lab.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      point_lch.compute_at(frame,xi);
      color_encoded.compute_at(frame,xi).bound(c,0,3).unroll(c);
      adjusted_lab.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      faded_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      glow_field.compute_at(frame, xi);
      final_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      finish_controls.compute_at(frame, xi).bound(c, 0, 2).unroll(c);
      composed_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
    } else {
      // Match native 128-bit SIMD width on SSE4.1 / ARM64 NEON (4 floats) so
      // LLVM avoids 2x register-spill pressure and compiles 3-4x faster.
      constexpr int kCpuVec = 4;
      frame.vectorize(x, kCpuVec, TailStrategy::GuardWithIf).parallel(y).never_partition(y);
      if (float_variant) {
        if (enable_portraiture) {
          hdr_linear.compute_root()
              .bound(c, 0, 3)
              .reorder(x, c, y)
              .vectorize(x, kCpuVec)
              .unroll(c)
              .parallel(y)
              .never_partition(y);
          hdr_scale.compute_root().vectorize(x, kCpuVec).parallel(y).never_partition(y);
        } else {
          hdr_scale.compute_at(frame, y).vectorize(x, kCpuVec);
          hdr_linear.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        }
      }
      warp_grid.compute_root().vectorize(x, kCpuVec).parallel(y).never_partition(y);
      stretched_y.compute_at(warp_grid, x);
      base_y_fn.compute_at(stretched_y, x);
      sampled.compute_root()
          .bound(c, 0, 4)
          .reorder(c, x, y)
          .unroll(c)
          .vectorize(x, kCpuVec)
          .parallel(y)
          .never_partition(y);
      source_fx_geom.compute_at(sampled, x);
      source_sampled.compute_at(sampled, x).bound(c, 0, 4);
      inpaint_patch.compute_at(sampled, x).bound(c, 0, 4).unroll(c);
      retouch_coverage.compute_at(sampled, x);
      for (Func &stage : pixcake.stages) {
        const auto args = stage.args();
        bool has_x_bound = false;
        for (const auto &b : stage.function().schedule().bounds()) {
          if (b.var == args[0].name()) {
            has_x_bound = true;
            break;
          }
        }
        stage.compute_root()
            .vectorize(args[0], 8,
                       has_x_bound ? TailStrategy::GuardWithIf
                                   : TailStrategy::RoundUp)
            .parallel(args[1]);
      }
      if (enable_portraiture) {
        recovered_luma.compute_root().vectorize(x, kCpuVec).parallel(y).never_partition(y);
        dehazed.compute_root()
            .bound(c, 0, 3)
            .reorder(x, c, y)
            .vectorize(x, kCpuVec)
            .unroll(c)
            .parallel(y)
            .never_partition(y);
        local_control_field.compute_root()
            .bound(c, 0, 13)
            .reorder(x, c, y)
            .vectorize(x, kCpuVec)
            .parallel(y)
            .never_partition(y);
        Func tone_parent = float_variant ? detailed_tone : display_rgb;
        if (float_variant) {
          detailed_tone.compute_root()
              .bound(c, 0, 3)
              .reorder(x, c, y)
              .vectorize(x, kCpuVec)
              .unroll(c)
              .parallel(y)
              .never_partition(y);
        } else {
          detailed_tone.compute_at(display_rgb, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        }
        display_rgb.compute_root()
            .bound(c, 0, 3)
            .reorder(x, c, y)
            .vectorize(x, kCpuVec)
            .unroll(c)
            .parallel(y)
            .never_partition(y);
        pixcake_linear.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        feature_protection.compute_at(tone_parent, y).vectorize(x, kCpuVec);
        skin_coverage.compute_at(tone_parent, y).vectorize(x, kCpuVec);
        repair_coverage.compute_at(tone_parent, y).vectorize(x, kCpuVec);
        white_balanced.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        calibrated.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        whitening_input.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        whitened_srgb.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        ruddy_srgb.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        temperature_srgb.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        tinted_srgb.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        lightened_srgb.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        translucency_tuple.compute_at(tone_parent, y).vectorize(x, kCpuVec);
        skin_preset_lut_tuple.compute_at(tone_parent, y).vectorize(x, kCpuVec);
        skin_preset_tuple.compute_at(tone_parent, y).vectorize(x, kCpuVec);
        for (Func &stage : tone_stages) {
          stage.compute_at(tone_parent, y).vectorize(x, kCpuVec);
        }
        skin_adjusted.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        global_tone.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        local_exposed.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        local_tone.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        blended_tone.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        blended_luma.compute_at(tone_parent, y).vectorize(x, kCpuVec);

        eye_catchlight_raw.compute_root().vectorize(x, kCpuVec).parallel(y).never_partition(y);
        eye_catchlight_h.compute_root().vectorize(x, kCpuVec).parallel(y).never_partition(y);
        beauty_display_tuple.compute_root().vectorize(x, kCpuVec).parallel(y).never_partition(y);
        teeth_whitened.compute_at(beauty_display_tuple, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        teeth_color.compute_at(beauty_display_tuple, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        eye_bright_tuple.compute_at(beauty_display_tuple, y).vectorize(x, kCpuVec);
        eye_red_tuple.compute_at(beauty_display_tuple, y).vectorize(x, kCpuVec);
        makeup_eye_rgb.compute_at(beauty_display_tuple, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        makeup_lip_rgb.compute_at(beauty_display_tuple, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
      } else {
        repair_coverage.compute_at(frame, y).vectorize(x, kCpuVec);
        for (Func &stage : tone_stages) {
          stage.compute_at(frame, y).vectorize(x, kCpuVec);
        }
        white_balanced.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        calibrated.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        recovered_luma.compute_at(frame, y).vectorize(x, kCpuVec);
        dehazed.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        pixcake_linear.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        feature_protection.compute_at(frame, y).vectorize(x, kCpuVec);
        skin_coverage.compute_at(frame, y).vectorize(x, kCpuVec);
        blemish_reference.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        blemish_difference.compute_at(frame, y).vectorize(x, kCpuVec);
        neighborhood_difference.compute_at(frame, y).vectorize(x, kCpuVec);
        blemish_interior.compute_at(frame, y).vectorize(x, kCpuVec);
        portrait_adjusted.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        whitening_input.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        whitened_srgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        ruddy_srgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        temperature_srgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        tinted_srgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        lightened_srgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        translucency_tuple.compute_at(frame, y).vectorize(x, kCpuVec);
        skin_preset_lut_tuple.compute_at(frame, y).vectorize(x, kCpuVec);
        skin_preset_tuple.compute_at(frame, y).vectorize(x, kCpuVec);
        skin_adjusted.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        global_tone.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        local_control_field.compute_at(frame, y).bound(c, 0, 13).vectorize(x, kCpuVec);
        local_exposed.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        local_tone.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        blended_tone.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        blended_luma.compute_at(frame, y).vectorize(x, kCpuVec);
        detailed_tone.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        display_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        teeth_whitened.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        teeth_color.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        eye_bright_tuple.compute_at(frame, y).vectorize(x, kCpuVec);
        eye_red_tuple.compute_at(frame, y).vectorize(x, kCpuVec);
        makeup_eye_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        makeup_lip_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
        beauty_display_tuple.compute_at(frame, y).vectorize(x, kCpuVec);
      }
      local_sum.compute_at(frame, y).vectorize(x, kCpuVec);
      local_sum.update().vectorize(x, kCpuVec);
      local_display_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
      for (Func &stage : color_stages) {
        stage.compute_at(frame, y).vectorize(x, kCpuVec);
      }
      hsl_display_tuple.compute_at(frame, y).vectorize(x, kCpuVec);
      hsl_display_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
      curved.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
      color_lab.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
      point_lch.compute_at(frame, y).vectorize(x, kCpuVec);
      color_encoded.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
      adjusted_lab.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
      faded_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
      glow_field.compute_at(frame, y).vectorize(x, kCpuVec);
      final_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
      finish_controls.compute_at(frame, y).bound(c, 0, 2).vectorize(x, kCpuVec).unroll(c);
      composed_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, kCpuVec).unroll(c);
    }
  }
};

} // namespace

HALIDE_REGISTER_GENERATOR(RenderToneColor, pm_u5_render)
