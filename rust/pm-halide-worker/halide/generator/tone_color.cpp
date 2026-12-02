#include "../schedule/export.h"
#include "../schedule/preview.h"
#include "graph/common.h"
#include "graph/composition.h"
#include "graph/detail.h"
#include "graph/portrait.h"
#include "graph/portraiture_cpu.h"
#include "graph/silkworm.h"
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
      Expr res_min = kOrgMin - 0.045f * leg_k;
      Expr res_max = kOrgMax + 0.030f * leg_k;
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
    auto source_sample = [&](Expr channel) {
      return finite_or_zero(source_sample_at(sampled_sample_x, sampled_sample_y, channel));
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
    Expr fx_src = select(c < 3, finite_or_zero(blurred_src) * fx_lens_bounds, base_val);
    Expr final_src = select(c < 3 && (rb_on || pb_on || disp_active || lens_active), fx_src, base_val);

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
    Expr guide_dark = guide_sample(0, 0, 0);
    Expr guide_difference = guide_luma - full_luma;
    Expr range_weight =
        1.0f / (1.0f + guide_difference * guide_difference / (0.06f * 0.06f));
    Expr minimum_rgb =
        min(denoised(x, y, 0), min(denoised(x, y, 1), denoised(x, y, 2)));
    Expr dark_ratio =
        clamp(lerp(clamp(minimum_rgb, 0.0f, 1.0f), guide_dark, range_weight),
              0.0f, 1.0f);
    Expr effective_dehaze =
        clamp(p(kDehaze) + local_value(9), -100.0f, 100.0f);
    Func recovered_luma{"u13_dehazed_luma"};
    recovered_luma(x, y) = detail::dehazed_luma(
        full_luma, minimum_rgb, dark_ratio, effective_dehaze, p(kToneMedianEv));
    Expr dehaze_ratio = select(full_luma > 1.0f / 65536.0f,
                               recovered_luma(x, y) / full_luma, 0.0f);
    Func dehazed{"u6_dehazed"};
    dehazed(x, y, c) =
        select(abs(effective_dehaze) <= 0.00001f, denoised(x, y, c),
               full_luma > 1.0f / 65536.0f,
               max(finite_or_zero(denoised(x, y, c) * dehaze_ratio), 0.0f),
               recovered_luma(x, y));
    Expr dehazed_luma = recovered_luma(x, y);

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
        abs(p(kFaceBright)) > 0.00001f ||
        abs(p(kFaceSkinUniform)) > 0.00001f ||
        abs(p(kBodySkinUniform)) > 0.00001f ||
        abs(p(kDarkCircle)) > 0.00001f;
    Expr beauty_mask_active =
        skin_coverage(x, y) > 0.0f || body_skin_coverage > 0.0f ||
        (clamp(p(kDarkCircle) / 100.0f, 0.0f, 1.0f) > 0.0f &&
         pouch_coverage > 0.0f);
    if (enable_portraiture && !use_prepared_portraiture) {
    // PixCake beauty stages (including portraiture_cpu::process, HLFreq,
    // Hessian+Spotless, FacialSmoothV2, Moisturizing, SkinTexture, and
    // SharpnessSkin) consume byte RGB and masks in full-canvas coordinates so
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
    // Legacy compatibility note: p(kNeutralGrayStereoscopic) * 0.8f was the
    // prior PortraitureCPU binding; stereoscopic now drives AISoftLight 3D contour.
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
        !get_target().has_feature(Target::OpenCL) ||
            get_target().has_feature(Target::CLDoubles)};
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
        sampled.compute_root().bound(c, 0, 4)
            .gpu_tile(x, y, bx, by, tx, ty, 16, 16, TailStrategy::GuardWithIf);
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
    Func temperature_lut{"u14_temperature_lut"}, tint_lut{"u14_tint_lut"};
    // Target signed controls select the config's cold/warm and green/magenta LUTs.
    temperature_lut(x, y, c) = skin_whiten::temperature_lut()(
        x, y, c + select(p(kSkinTemperature) < 0.0f, 0, 3));
    tint_lut(x, y, c) = skin_whiten::tint_lut()(
        x, y, c + select(p(kSkinTint) < 0.0f, 0, 3));
    Func temperature_srgb{"u14_temperature_srgb"};
    temperature_srgb(x, y, c) = skin_whiten::apply(temperature_lut, ruddy_srgb(x, y, 0),
        ruddy_srgb(x, y, 1), ruddy_srgb(x, y, 2), c, all_skin, temperature_amount);
    Expr tinted = skin_whiten::apply(tint_lut, temperature_srgb(x, y, 0),
        temperature_srgb(x, y, 1), temperature_srgb(x, y, 2), c, all_skin, tint_amount);
    // Original LUTs run consecutively in sRGB; retain scene-linear HDR headroom once.
    skin_value = select(whitening_alpha > 0.001f || ruddy_alpha > 0.001f ||
        all_skin * temperature_amount > 0.001f || all_skin * tint_amount > 0.001f,
        composition::srgb_to_linear(tinted) + max(whitening_input(x, y, c) - 1.0f, 0.0f),
        whitening_input(x, y, c));
    if (!enable_portraiture) {
      if (get_target().has_feature(Target::OpenCL)) {
        skin_value = select(
            face_coverage > 0.0f && strength(kFaceBright) > 0.0f,
            skin_value * pow(2.0f, face_coverage * strength(kFaceBright) * 0.4f),
            skin_value);
      } else {
        skin_value *= pow(2.0f, face_coverage * strength(kFaceBright) * 0.4f);
      }
    }
    Func skin_adjusted{"u14_skin_adjusted"};
    skin_adjusted(x, y, c) = max(finite_or_zero(skin_value), 0.0f);

    Expr exposure_gain = pow(2.0f, clamp(p(kExposure)+sdr(0)/100.0f, -5.0f, 5.0f));
    Expr exposed_red = max(skin_adjusted(x, y, 0), 0.0f) * exposure_gain;
    Expr exposed_green = max(skin_adjusted(x, y, 1), 0.0f) * exposure_gain;
    Expr exposed_blue = max(skin_adjusted(x, y, 2), 0.0f) * exposure_gain;
    Func white_balanced{"u8_white_balanced"};
    white_balanced(x, y, c) =
        white_balance_channel(exposed_red, exposed_green, exposed_blue, c,
                              p(kKelvin), p(kTemperature), p(kTint));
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

    auto tone_channel = [&](Func color, Expr channel, Expr contrast,
                            Expr highlights, Expr shadows, Expr whites,
                            Expr blacks, Expr brightness) {
      Expr luma = color(x, y, 0) * 0.2126f + color(x, y, 1) * 0.7152f +
                  color(x, y, 2) * 0.0722f;
      Expr brightness_luma = brightness_mapped_luma(luma, brightness);
      Expr contrast_luma = contrast_mapped_luma(brightness_luma, contrast);
      Expr correction_ev = tone_zone_correction_ev(
          guide_luma, p(kToneLowEv), p(kToneMedianEv), p(kToneHighEv),
          highlights, shadows, whites, blacks);
      Expr mapped_luma = contrast_luma * pow(2.0f, correction_ev);
      Expr ratio = select(luma > 1.0f / 65536.0f, mapped_luma / luma, 0.0f);
      return max(select(luma > 1.0f / 65536.0f, color(x, y, channel) * ratio,
                        mapped_luma),
                 0.0f);
    };

    Func global_tone{"u5_global_tone"};
    global_tone(x, y, c) =
        tone_channel(calibrated,c,clamp(p(kContrast)+sdr(1),-100.0f,100.0f),
            clamp(p(kHighlights)+sdr(2),-100.0f,100.0f),clamp(p(kShadows)+sdr(3),-100.0f,100.0f),
            clamp(p(kWhites)+sdr(4),-100.0f,100.0f),p(kBlacks),p(kBrightness));

    Expr local_exposure_gain =
        pow(2.0f, clamp(local_value(0), -10.0f, 10.0f));
    Func local_exposed{"u5_local_exposed"};
    local_exposed(x, y, c) = global_tone(x, y, c) * local_exposure_gain;
    Func local_tone{"u5_local_tone"};
    local_tone(x, y, c) = tone_channel(
        local_exposed, c, local_value(1), local_value(3), local_value(4),
        local_value(5), local_value(6), local_value(2));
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
    constexpr float kGlobalClarityResponseBoost = 3.0f;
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
    Expr effective_exposure_gain = exposure_gain;
    Expr display_luma =
        exposure_highlight_luma(detailed_luma, effective_exposure_gain);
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
        !get_target().has_feature(Target::OpenCL) ||
        get_target().has_feature(Target::CLDoubles);
    Expr eye_region = clamp(
        max(eyes, max(semantic_union(15), semantic_union(16)) * selected_features),
        0.0f, 1.0f);
    Expr eye_pupil = clamp(semantic_union(16) * selected_features, 0.0f, 1.0f);
    auto eye_bright_vals =
        portrait::pixcake_detail::apply_pixcake_bright_eye_rgb(
            teeth_color, display_rgb, x, y, eye_region, eye_pupil,
            strength(kEyeBright), tile_origin_x, tile_origin_y, canvas_width,
            canvas_height, enable_portraiture);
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
    Func beauty_display_tuple{"u14_beauty_display_tuple"};
    beauty_display_tuple(x, y) = Tuple(
        clamp(finite_or_zero(select(sw_active, sw_out[0], er_rgba[0])), 0.0f, 1.0f),
        clamp(finite_or_zero(select(sw_active, sw_out[1], er_rgba[1])), 0.0f, 1.0f),
        clamp(finite_or_zero(select(sw_active, sw_out[2], er_rgba[2])), 0.0f, 1.0f));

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
    auto smooth_display_hsl_channel = [&](Expr red, Expr green, Expr blue,
                                          const auto &read_hsl, Expr channel) {
      Expr maximum = max(red, max(green, blue));
      Expr minimum = min(red, min(green, blue));
      Expr chroma = maximum - minimum;
      Expr lightness = (maximum + minimum) * 0.5f;
      Expr saturation = select(chroma <= 1e-6f, 0.0f,
                              chroma / max(1.0f - abs(lightness * 2.0f - 1.0f), 1e-6f));
      Expr hue_numerator = select(chroma <= 1e-6f, 0.0f, maximum == red,
          (green - blue) / chroma, maximum == green,
          2.0f + (blue - red) / chroma, 4.0f + (red - green) / chroma);
      Expr hue = wrap_unit(hue_numerator / 6.0f);
      Expr hue_shift = 0.0f;
      Expr sat_gain = 1.0f;
      Expr light_delta = 0.0f;
      constexpr float centers[8] = {0.0f, 30.0f, 60.0f, 120.0f, 180.0f, 240.0f, 275.0f, 320.0f};
      // Partition adjacent sectors cleanly so Red stops before Orange/skin/warm walls and does not
      // pull in neighboring hues (consistent with LightCraft band_weights and PixCake/Mojing LUTs).
      constexpr float left_spans[8] = {36.0f, 28.0f, 30.0f, 55.0f, 55.0f, 55.0f, 35.0f, 45.0f};
      constexpr float right_spans[8] = {26.0f, 30.0f, 55.0f, 55.0f, 55.0f, 35.0f, 45.0f, 36.0f};
      for (int sector = 0; sector < 8; ++sector) {
        Expr center = centers[sector] / 360.0f;
        Expr raw_diff = hue - center;
        Expr signed_distance = raw_diff - round(raw_diff);
        Expr distance = abs(signed_distance);
        Expr span = select(signed_distance < 0.0f, left_spans[sector] / 360.0f,
                           right_spans[sector] / 360.0f);
        Expr weight = smooth_unit(1.0f - distance / span);
        hue_shift += weight * clamp(read_hsl(sector, 0), -100.0f, 100.0f) * 0.35f / 360.0f;
        sat_gain += weight * clamp(read_hsl(sector, 1), -100.0f, 100.0f) / 100.0f;
        light_delta += weight * clamp(read_hsl(sector, 2), -100.0f, 100.0f) / 100.0f * 0.25f;
      }
      // Combined chroma + saturation gate + PixCake [-0.25, +0.25] endpoint-locked lightness curve
      // protects low-saturation backgrounds/shadows and keeps dark skin free of noise exaggeration.
      Expr gate = smooth_unit((chroma - 0.03f) / 0.16f) * smooth_unit((saturation - 0.06f) / 0.34f);
      Expr adj_s = clamp(saturation * max(1.0f + gate * (sat_gain - 1.0f), 0.0f), 0.0f, 1.0f);
      Expr hs_rgb = clamp(hsl_to_rgb_channel(wrap_unit(hue + gate * hue_shift),
          adj_s, lightness, channel), 0.0f, 1.0f);
      Expr half_c = adj_s * min(lightness, 1.0f - lightness);
      Expr mn = lightness - half_c;
      Expr mx = lightness + half_c;
      Expr k = clamp(gate * light_delta, -0.28f, 0.28f);
      Expr mn1 = mn * ((1.0f - mn) * k + 1.0f);
      Expr mx1 = mx * ((1.0f - mx) * k + 1.0f);
      Expr span_out = mx1 - mn1;
      Expr lifted = select(mx - mn > 1e-6f,
          mn1 + (hs_rgb - mn) * (span_out / max(mx - mn, 1e-6f)),
          clamp(lightness * ((1.0f - lightness) * k + 1.0f), 0.0f, 1.0f));
      Expr fallback = select(channel == 0, red, channel == 1, green, blue);
      return select(chroma <= 1e-6f, fallback, clamp(lifted, 0.0f, 1.0f));
    };
    auto local_hsl_channel = [&](Expr red, Expr green, Expr blue, Expr record,
                                 Expr channel) {
      return smooth_display_hsl_channel(
          red, green, blue,
          [&](int sector, int comp) {
            return local_hsl(record * 24 + sector * 3 + comp);
          },
          channel);
    };

    RDom local_record_domain(
        0, clamp(local_adjustment_count, 0, kLocalAdjustmentMaxRecords),
        "local_record_domain");
    Expr dense = local_record_domain.x;
    Func local_weight{"u8_local_effect_weight"};
    Func local_sum_r{"u8_local_effect_sum_r"};
    Func local_sum_g{"u8_local_effect_sum_g"};
    Func local_sum_b{"u8_local_effect_sum_b"};
    local_weight(x, y) = 0.0f;
    local_sum_r(x, y) = 0.0f;
    local_sum_g(x, y) = 0.0f;
    local_sum_b(x, y) = 0.0f;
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
    local_weight(x, y) += coverage;
    local_sum_r(x, y) += coverage * (local_hsl_channel(r, g, b, record, 0) - bd0);
    local_sum_g(x, y) += coverage * (local_hsl_channel(r, g, b, record, 1) - bd1);
    local_sum_b(x, y) += coverage * (local_hsl_channel(r, g, b, record, 2) - bd2);
    Expr local_denominator = max(1.0f, local_weight(x, y));
    Func local_display_rgb{"u8_local_display_rgb"};
    local_display_rgb(x, y, c) = select(c == 0,
        clamp(bd0 + local_sum_r(x, y) / local_denominator, 0.0f, 1.0f),
        c == 1,
        clamp(bd1 + local_sum_g(x, y) / local_denominator, 0.0f, 1.0f),
        clamp(bd2 + local_sum_b(x, y) / local_denominator, 0.0f, 1.0f));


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
    // LightCraft's perceptual color tools, evaluated in linear light. Keep
    // PixelMaster's AI/local composition and public slider units.
    Func hsl_display_rgb{"u26_hsl_display_rgb"};
    hsl_display_rgb(x, y, c) = select(global_hsl_active,
        smooth_display_hsl_channel(
            local_display_rgb(x, y, 0),
            local_display_rgb(x, y, 1),
            local_display_rgb(x, y, 2),
            [&](int sector, int comp) { return p(kHslBase + sector * 3 + comp); },
            c),
        local_display_rgb(x, y, c));

    auto lab = composition::lightcraft_lab(
        composition::srgb_to_linear(hsl_display_rgb(x, y, 0)),
        composition::srgb_to_linear(hsl_display_rgb(x, y, 1)),
        composition::srgb_to_linear(hsl_display_rgb(x, y, 2)));
    Func color_lab{"u26_color_lab"};
    color_lab(x, y, c) = select(c == 0, lab[0], c == 1, lab[1], lab[2]);
    Expr color_active = p(kVibrance) != 0.0f || p(kSaturation) != 0.0f ||
                        p(kSourceRawDefaults) > 0.5f ||
                         p(composition::kBwEnabled)>0.5f || p(composition::kColorGradingEnabled)>0.5f;
    color_active=color_active||p(1634)>0.5f;
    Func point_lch{"edit_point_lch"};
    point_lch(x,y)=Tuple(color_lab(x, y, 0),
        sqrt(color_lab(x, y, 1)*color_lab(x, y, 1) + color_lab(x, y, 2)*color_lab(x, y, 2)),
        atan2(color_lab(x, y, 2), color_lab(x, y, 1)));
    RDom point_index(0,8,"edit_point_index");
    point_index.where(point_index.x<clamp(cast<int>(round(p(1634))),0,8)&&p(composition::kBwEnabled)<=0.5f);
    auto point_adjusted=composition::lightcraft_point_lch(point_lch(x,y)[0],point_lch(x,y)[1],point_lch(x,y)[2],point_index.x,p);
    point_lch(x,y)=Tuple(point_adjusted[0],point_adjusted[1],point_adjusted[2]);
    auto adjusted=composition::lightcraft_finish_lch(point_lch(x,y)[0],point_lch(x,y)[1],point_lch(x,y)[2],p);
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
    Func region_monotone=composition::parametric_curve(p);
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
            .bound(c, 0, 4)
            .gpu_tile(x, y, pixcake_bx, pixcake_by, pixcake_tx, pixcake_ty,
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
        skin_adjusted.compute_at(tone_parent, pixcake_tx).bound(c, 0, 3).unroll(c);
        white_balanced.compute_at(tone_parent, pixcake_tx).bound(c, 0, 3).unroll(c);
        calibrated.compute_at(tone_parent, pixcake_tx).bound(c, 0, 3).unroll(c);
        global_tone.compute_at(tone_parent, pixcake_tx).bound(c, 0, 3).unroll(c);
        local_exposed.compute_at(tone_parent, pixcake_tx).bound(c, 0, 3).unroll(c);
        local_tone.compute_at(tone_parent, pixcake_tx).bound(c, 0, 3).unroll(c);
        blended_tone.compute_at(tone_parent, pixcake_tx).bound(c, 0, 3).unroll(c);
        blended_luma.compute_at(tone_parent, pixcake_tx);

        beauty_display_tuple.compute_root()
            .gpu_tile(x, y, pixcake_bx, pixcake_by, pixcake_tx, pixcake_ty,
                      16, 16, TailStrategy::GuardWithIf);
        teeth_whitened.compute_at(beauty_display_tuple, pixcake_tx).bound(c, 0, 3);
        teeth_color.compute_at(beauty_display_tuple, pixcake_tx).bound(c, 0, 3);
        eye_bright_tuple.compute_at(beauty_display_tuple, pixcake_tx);
        eye_red_tuple.compute_at(beauty_display_tuple, pixcake_tx);
      } else {
        repair_coverage.compute_at(frame, xi);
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
        beauty_display_tuple.compute_at(frame, xi);
      }

      local_display_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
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
      frame.vectorize(x, 8, TailStrategy::GuardWithIf).parallel(y);
      if (float_variant) {
        if (enable_portraiture) {
          hdr_linear.compute_root().bound(c, 0, 3).vectorize(x, 8).unroll(c).parallel(y);
          hdr_scale.compute_root().vectorize(x, 8).parallel(y);
        } else {
          hdr_scale.compute_at(frame, y).vectorize(x, 8);
          hdr_linear.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        }
      }
      warp_grid.compute_root().vectorize(x, 8).parallel(y);
      stretched_y.compute_at(warp_grid, x);
      base_y_fn.compute_at(stretched_y, x);
      sampled.compute_root().bound(c, 0, 4).vectorize(x, 8).unroll(c).parallel(y);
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
        recovered_luma.compute_root().vectorize(x, 8).parallel(y);
        dehazed.compute_root().bound(c, 0, 3).vectorize(x, 8).unroll(c).parallel(y);
        local_control_field.compute_root()
            .bound(c, 0, 13)
            .vectorize(x, 8)
            .unroll(c)
            .parallel(y);
        Func tone_parent = float_variant ? detailed_tone : display_rgb;
        if (float_variant) {
          detailed_tone.compute_root().bound(c, 0, 3).vectorize(x, 8).unroll(c).parallel(y);
        } else {
          detailed_tone.compute_at(display_rgb, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        }
        display_rgb.compute_root().bound(c, 0, 3).vectorize(x, 8).unroll(c).parallel(y);
        pixcake_linear.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        feature_protection.compute_at(tone_parent, y).vectorize(x, 8);
        skin_coverage.compute_at(tone_parent, y).vectorize(x, 8);
        repair_coverage.compute_at(tone_parent, y).vectorize(x, 8);
        white_balanced.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        calibrated.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        whitening_input.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        whitened_srgb.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        ruddy_srgb.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        temperature_srgb.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        skin_adjusted.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        global_tone.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        local_exposed.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        local_tone.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        blended_tone.compute_at(tone_parent, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        blended_luma.compute_at(tone_parent, y).vectorize(x, 8);

        beauty_display_tuple.compute_root().vectorize(x, 8).parallel(y);
        teeth_whitened.compute_at(beauty_display_tuple, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        teeth_color.compute_at(beauty_display_tuple, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        eye_bright_tuple.compute_at(beauty_display_tuple, y).vectorize(x, 8);
        eye_red_tuple.compute_at(beauty_display_tuple, y).vectorize(x, 8);
      } else {
        repair_coverage.compute_at(frame, y).vectorize(x, 8);
        white_balanced.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        calibrated.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        recovered_luma.compute_at(frame, y).vectorize(x, 8);
        dehazed.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        pixcake_linear.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        feature_protection.compute_at(frame, y).vectorize(x, 8);
        skin_coverage.compute_at(frame, y).vectorize(x, 8);
        blemish_reference.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        blemish_difference.compute_at(frame, y).vectorize(x, 8);
        neighborhood_difference.compute_at(frame, y).vectorize(x, 8);
        blemish_interior.compute_at(frame, y).vectorize(x, 8);
        portrait_adjusted.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        whitening_input.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        whitened_srgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        ruddy_srgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        temperature_srgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        skin_adjusted.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        global_tone.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        local_control_field.compute_at(frame, y).bound(c, 0, 13).vectorize(x, 8).unroll(c);
        local_exposed.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        local_tone.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        blended_tone.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        blended_luma.compute_at(frame, y).vectorize(x, 8);
        detailed_tone.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        display_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        teeth_whitened.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        teeth_color.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
        eye_bright_tuple.compute_at(frame, y).vectorize(x, 8);
        eye_red_tuple.compute_at(frame, y).vectorize(x, 8);
        beauty_display_tuple.compute_at(frame, y).vectorize(x, 8);
      }
      local_display_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      hsl_display_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      curved.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      color_lab.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      point_lch.compute_at(frame, y).vectorize(x, 8);
      color_encoded.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      adjusted_lab.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      faded_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      glow_field.compute_at(frame, y).vectorize(x, 8);
      final_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      finish_controls.compute_at(frame, y).bound(c, 0, 2).vectorize(x, 8).unroll(c);
      composed_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
    }
  }
};

} // namespace

HALIDE_REGISTER_GENERATOR(RenderToneColor, pm_u5_render)
