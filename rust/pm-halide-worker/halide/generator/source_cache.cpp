#include "Halide.h"
#include "graph/detail.h"

using namespace Halide;

namespace {

Expr finite_or_zero(Expr value) {
  return select(is_nan(value) || abs(value) > 65504.0f, 0.0f, value);
}

Expr srgb_to_linear(Expr value) {
  value = max(value, 0.0f);
  return select(value <= 0.04045f, value / 12.92f,
                pow((value + 0.055f) / 1.055f, 2.4f));
}

Expr linear_to_srgb(Expr value) {
  value = max(value, 0.0f);
  return select(value <= 0.0031308f, value * 12.92f,
                1.055f * pow(value, 1.0f / 2.4f) - 0.055f);
}

class SourceBuild : public Generator<SourceBuild> {
public:
  Input<Buffer<uint16_t, 3>> source_bits{"source_bits"};
  Input<int32_t> encoding{"encoding"}; // 0=linear-sRGB, 1=gamma-sRGB
  Output<Buffer<float, 3>> linear_source{"linear_source"};

  void generate() {
    Var x{"x"}, y{"y"}, c{"c"};
    Expr half_value = reinterpret(Float(16), source_bits(x, y, c));
    // OpenCL 1.2 devices may lack half arithmetic; unpack IEEE bits in float32.
    Expr value = finite_or_zero(get_target().has_feature(Target::OpenCL)
                                    ? Internal::float16_to_float32(half_value)
                                    : cast<float>(half_value));
    Expr rgb = select(encoding == 1 && c < 3, srgb_to_linear(value), value);
    linear_source(x, y, c) =
        select(c == 3, clamp(value, 0.0f, 1.0f), max(rgb, 0.0f));

    source_bits.dim(2).set_bounds(0, 4).set_stride(1);
    source_bits.dim(0).set_stride(4);
    linear_source.dim(2).set_bounds(0, 4).set_stride(1);
    linear_source.dim(0).set_stride(4);
    source_bits.set_estimates({{0, 1024}, {0, 768}, {0, 4}});
    linear_source.set_estimates({{0, 1024}, {0, 768}, {0, 4}});

    if (get_target().has_gpu_feature()) {
      Var xo{"xo"}, yo{"yo"}, xi{"xi"}, yi{"yi"};
      linear_source
          .gpu_tile(x, y, xo, yo, xi, yi, 16, 16, TailStrategy::GuardWithIf)
          .unroll(c);
    } else {
      linear_source.vectorize(x, 8, TailStrategy::GuardWithIf)
          .parallel(y)
          .unroll(c);
    }
  }
};

class SourceMip : public Generator<SourceMip> {
public:
  Input<Buffer<float, 3>> input{"input"};
  Output<Buffer<float, 3>> output{"output"};

  void generate() {
    Var x{"x"}, y{"y"}, c{"c"};
    Func bounded = BoundaryConditions::repeat_edge(input);
    output(x, y, c) =
        (bounded(x * 2, y * 2, c) + bounded(x * 2 + 1, y * 2, c) +
         bounded(x * 2, y * 2 + 1, c) + bounded(x * 2 + 1, y * 2 + 1, c)) *
        0.25f;
    input.dim(2).set_bounds(0, 4).set_stride(1);
    input.dim(0).set_stride(4);
    output.dim(2).set_bounds(0, 4).set_stride(1);
    output.dim(0).set_stride(4);
    input.set_estimates({{0, 1024}, {0, 768}, {0, 4}});
    output.set_estimates({{0, 512}, {0, 384}, {0, 4}});
    if (get_target().has_gpu_feature()) {
      Var xo{"xo"}, yo{"yo"}, xi{"xi"}, yi{"yi"};
      output.gpu_tile(x, y, xo, yo, xi, yi, 16, 16, TailStrategy::GuardWithIf)
          .unroll(c);
    } else {
      output.vectorize(x, 8, TailStrategy::GuardWithIf).parallel(y).unroll(c);
    }
  }
};

class DetailGuide : public Generator<DetailGuide> {
public:
  Input<Buffer<float, 3>> source{"source"};
  Output<Buffer<float, 3>> guide{"guide"};

  void generate() {
    Var x{"x"}, y{"y"}, c{"c"};
    Func bounded = BoundaryConditions::repeat_edge(source);
    // PixCake CPUDehazeInit: compute 3x3 dark channel then guided-filter it against luma
    // on the <=512 detail guide mip so Dehaze transmission is smooth and edge-preserving
    // with zero haloing or artificial oversharpening.
    Func base_fields{"u6_detail_base"};
    Expr dark = 1.0f;
    for (int offset_y = -1; offset_y <= 1; ++offset_y) {
      for (int offset_x = -1; offset_x <= 1; ++offset_x) {
        Expr sample_min = min(bounded(x + offset_x, y + offset_y, 0),
                              min(bounded(x + offset_x, y + offset_y, 1),
                                  bounded(x + offset_x, y + offset_y, 2)));
        dark = min(dark, clamp(finite_or_zero(sample_min), 0.0f, 1.0f));
      }
    }
    Expr luma = clamp(finite_or_zero(bounded(x, y, 0) * 0.2126f +
                                     bounded(x, y, 1) * 0.7152f +
                                     bounded(x, y, 2) * 0.0722f),
                      0.0f, 1.0f);
    base_fields(x, y) = Tuple(dark, luma, luma * luma, luma * dark);

    // Separable radius-4 (9x9) box stats for guided filter (a, b) with eps = 0.015.
    constexpr int kR = 4;
    constexpr float kInvSpan = 1.0f / static_cast<float>(2 * kR + 1);
    Func box_h{"u6_detail_box_h"};
    Expr h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
    for (int dx = -kR; dx <= kR; ++dx) {
      h0 += base_fields(x + dx, y)[0];
      h1 += base_fields(x + dx, y)[1];
      h2 += base_fields(x + dx, y)[2];
      h3 += base_fields(x + dx, y)[3];
    }
    box_h(x, y) = Tuple(h0 * kInvSpan, h1 * kInvSpan, h2 * kInvSpan, h3 * kInvSpan);

    Func ab_field{"u6_detail_ab"};
    Expr m_p = 0.0f, m_i = 0.0f, m_ii = 0.0f, m_ip = 0.0f;
    for (int dy = -kR; dy <= kR; ++dy) {
      m_p += box_h(x, y + dy)[0];
      m_i += box_h(x, y + dy)[1];
      m_ii += box_h(x, y + dy)[2];
      m_ip += box_h(x, y + dy)[3];
    }
    m_p *= kInvSpan;
    m_i *= kInvSpan;
    m_ii *= kInvSpan;
    m_ip *= kInvSpan;
    Expr var_i = max(m_ii - m_i * m_i, 0.0f);
    Expr cov_ip = m_ip - m_i * m_p;
    Expr gf_a = cov_ip / (var_i + 0.015f);
    Expr gf_b = m_p - gf_a * m_i;
    ab_field(x, y) = Tuple(gf_a, gf_b);

    Func ab_h{"u6_detail_ab_h"};
    Expr ah = 0.0f, bh = 0.0f;
    for (int dx = -kR; dx <= kR; ++dx) {
      ah += ab_field(x + dx, y)[0];
      bh += ab_field(x + dx, y)[1];
    }
    ab_h(x, y) = Tuple(ah * kInvSpan, bh * kInvSpan);

    Expr mean_a = 0.0f, mean_b = 0.0f;
    for (int dy = -kR; dy <= kR; ++dy) {
      mean_a += ab_h(x, y + dy)[0];
      mean_b += ab_h(x, y + dy)[1];
    }
    mean_a *= kInvSpan;
    mean_b *= kInvSpan;
    Expr guided_dark = clamp(mean_a * base_fields(x, y)[1] + mean_b, 0.0f, 1.0f);
    Expr raw_luma = max(finite_or_zero(bounded(x, y, 0) * 0.2126f +
                                       bounded(x, y, 1) * 0.7152f +
                                       bounded(x, y, 2) * 0.0722f),
                        0.0f);
    guide(x, y, c) = select(c == 0, guided_dark, raw_luma);

    source.dim(2).set_bounds(0, 4).set_stride(1);
    source.dim(0).set_stride(4);
    guide.dim(2)
        .set_bounds(0, pixelmaster::graph::detail::kDetailGuideChannels)
        .set_stride(1);
    guide.dim(0).set_stride(pixelmaster::graph::detail::kDetailGuideChannels);
    source.set_estimates({{0, 512}, {0, 512}, {0, 4}});
    guide.set_estimates({{0, 512}, {0, 512}, {0, 2}});

    if (get_target().has_gpu_feature()) {
      Var xo{"xo"}, yo{"yo"}, xi{"xi"}, yi{"yi"};
      base_fields.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 16, 16, TailStrategy::GuardWithIf);
      box_h.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 16, 16, TailStrategy::GuardWithIf);
      ab_field.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 16, 16, TailStrategy::GuardWithIf);
      ab_h.compute_root().gpu_tile(x, y, xo, yo, xi, yi, 16, 16, TailStrategy::GuardWithIf);
      guide.gpu_tile(x, y, xo, yo, xi, yi, 16, 16, TailStrategy::GuardWithIf)
          .unroll(c);
    } else {
      base_fields.compute_root().vectorize(x, 8, TailStrategy::GuardWithIf).parallel(y);
      box_h.compute_root().vectorize(x, 8, TailStrategy::GuardWithIf).parallel(y);
      ab_field.compute_root().vectorize(x, 8, TailStrategy::GuardWithIf).parallel(y);
      ab_h.compute_root().vectorize(x, 8, TailStrategy::GuardWithIf).parallel(y);
      guide.vectorize(x, 8, TailStrategy::GuardWithIf).parallel(y).unroll(c);
    }
  }
};

class SourceAnalysis : public Generator<SourceAnalysis> {
public:
  Input<Buffer<float, 3>> source{"source"};
  Output<Buffer<float, 3>> proxy{"proxy"};

  void generate() {
    Var x{"x"}, y{"y"}, c{"c"};
    Func bounded = BoundaryConditions::repeat_edge(source);
    Expr sx = clamp(cast<int>((cast<float>(x) + 0.5f) *
                              cast<float>(source.dim(0).extent()) /
                              cast<float>(proxy.dim(0).extent())),
                    0, source.dim(0).extent() - 1);
    Expr sy = clamp(cast<int>((cast<float>(y) + 0.5f) *
                              cast<float>(source.dim(1).extent()) /
                              cast<float>(proxy.dim(1).extent())),
                    0, source.dim(1).extent() - 1);
    proxy(x, y, c) = finite_or_zero(bounded(sx, sy, c));
    source.dim(2).set_bounds(0, 4).set_stride(1);
    source.dim(0).set_stride(4);
    proxy.dim(2).set_bounds(0, 3).set_stride(1);
    proxy.dim(0).set_stride(3);
    source.set_estimates({{0, 1024}, {0, 768}, {0, 4}});
    proxy.set_estimates({{0, 64}, {0, 64}, {0, 3}});
    if (get_target().has_gpu_feature()) {
      Var xo{"xo"}, yo{"yo"}, xi{"xi"}, yi{"yi"};
      proxy.gpu_tile(x, y, xo, yo, xi, yi, 16, 16, TailStrategy::GuardWithIf)
          .unroll(c);
    } else {
      proxy.vectorize(x, 8, TailStrategy::GuardWithIf).parallel(y).unroll(c);
    }
  }
};

class ToneStatistics : public Generator<ToneStatistics> {
public:
  Input<Buffer<float, 3>> proxy{"proxy"};
  Output<Buffer<float, 1>> statistics{"statistics"};

  void generate() {
    Var bin{"bin"}, statistic{"statistic"};
    constexpr int kHistogramBins = 256;
    constexpr float kMinimumEv = -16.0f;
    constexpr float kMaximumEv = 8.0f;
    constexpr float kEvRange = kMaximumEv - kMinimumEv;

    Func histogram{"tone_histogram"};
    histogram(bin) = 0;
    RDom samples(0, proxy.dim(0).extent(), 0, proxy.dim(1).extent());
    Expr luma = proxy(samples.x, samples.y, 0) * 0.2126f +
                proxy(samples.x, samples.y, 1) * 0.7152f +
                proxy(samples.x, samples.y, 2) * 0.0722f;
    Expr ev =
        log(max(finite_or_zero(luma), 1.0f / 65536.0f)) * 1.4426950408889634f;
    Expr bucket =
        clamp(cast<int>((clamp(ev, kMinimumEv, kMaximumEv) - kMinimumEv) /
                        kEvRange * (kHistogramBins - 1)),
              0, kHistogramBins - 1);
    histogram(bucket) += 1;

    Func cumulative{"tone_histogram_cumulative"};
    RDom prefix(0, kHistogramBins);
    cumulative(bin) = sum(select(prefix.x <= bin, histogram(prefix.x), 0));

    Expr total = max(proxy.dim(0).extent() * proxy.dim(1).extent(), 1);
    Expr fraction = select(statistic == 0, 0.02f, statistic == 1, 0.50f, 0.98f);
    Expr target = max(cast<int>(ceil(cast<float>(total) * fraction)), 1);
    RDom candidate(0, kHistogramBins);
    Expr count = cumulative(candidate.x);
    Expr penalty =
        select(count >= target, count - target, total + target - count);
    Expr selected_bin = argmin(penalty)[0];
    statistics(statistic) = kMinimumEv + cast<float>(selected_bin) /
                                             cast<float>(kHistogramBins - 1) *
                                             kEvRange;

    proxy.dim(2).set_bounds(0, 3).set_stride(1);
    proxy.dim(0).set_stride(3);
    statistics.dim(0).set_bounds(0, 3);
    proxy.set_estimates({{0, 64}, {0, 64}, {0, 3}});
    statistics.set_estimates({{0, 3}});
    histogram.compute_root();
    cumulative.compute_root();
    statistics.compute_root();
  }
};

class SourceRgbStatistics : public Generator<SourceRgbStatistics> {
public:
  Input<Buffer<float, 3>> source{"source"};
  Input<int32_t> origin_x{"origin_x"};
  Input<int32_t> origin_y{"origin_y"};
  Input<int32_t> region_width{"region_width"};
  Input<int32_t> region_height{"region_height"};
  Input<int32_t> exclude_extremes{"exclude_extremes"};
  Output<Buffer<float, 1>> statistics{"statistics"};

  void generate() {
    Var channel{"channel"};
    RDom sample(0, region_width, 0, region_height);
    Func sums{"source_rgb_sums"};
    sums(channel) = 0.0f;
    Expr red =
        finite_or_zero(source(origin_x + sample.x, origin_y + sample.y, 0));
    Expr green =
        finite_or_zero(source(origin_x + sample.x, origin_y + sample.y, 1));
    Expr blue =
        finite_or_zero(source(origin_x + sample.x, origin_y + sample.y, 2));
    Expr luma = red * 0.2126f + green * 0.7152f + blue * 0.0722f;
    Expr maximum = max(red, max(green, blue));
    Expr valid = select(
        exclude_extremes != 0,
        select(luma > 1.0f / 4096.0f && maximum < 0.98f, 1.0f, 0.0f), 1.0f);
    Expr sample_value = select(channel == 0, red, channel == 1, green,
                               channel == 2, blue, 1.0f);
    sums(channel) += sample_value * valid;
    Expr valid_samples = max(sums(3), 1.0f);
    statistics(channel) =
        select(channel < 3, sums(channel) / valid_samples, sums(3));

    source.dim(2).set_min(0).set_stride(1);
    source.dim(0).set_stride(source.dim(2).extent());
    statistics.dim(0).set_bounds(0, 4);
    source.set_estimates({{0, 1024}, {0, 768}, {0, 3}});
    origin_x.set_estimate(0);
    origin_y.set_estimate(0);
    region_width.set_estimate(32);
    region_height.set_estimate(32);
    exclude_extremes.set_estimate(0);
    statistics.set_estimates({{0, 4}});

    if (get_target().has_gpu_feature()) {
      sums.compute_root().gpu_single_thread();
      sums.update().gpu_single_thread();
      statistics.compute_root().gpu_single_thread();
    } else {
      sums.compute_root();
      statistics.compute_root().vectorize(channel, 4);
    }
  }
};

class SourcePreview : public Generator<SourcePreview> {
public:
  Input<Buffer<float, 3>> source{"source"};
  Output<Buffer<uint32_t, 2>> frame{"frame"};

  void generate() {
    Var x{"x"}, y{"y"};
    Func bounded = BoundaryConditions::repeat_edge(source);
    Expr fx = (cast<float>(x) + 0.5f) * cast<float>(source.dim(0).extent()) /
                  cast<float>(frame.dim(0).extent()) -
              0.5f;
    Expr fy = (cast<float>(y) + 0.5f) * cast<float>(source.dim(1).extent()) /
                  cast<float>(frame.dim(1).extent()) -
              0.5f;
    Expr x0 = cast<int>(floor(fx));
    Expr y0 = cast<int>(floor(fy));
    Expr tx = fx - floor(fx);
    Expr ty = fy - floor(fy);
    auto sample = [&](int channel) {
      Expr top =
          lerp(bounded(x0, y0, channel), bounded(x0 + 1, y0, channel), tx);
      Expr bottom = lerp(bounded(x0, y0 + 1, channel),
                         bounded(x0 + 1, y0 + 1, channel), tx);
      return finite_or_zero(lerp(top, bottom, ty));
    };
    Expr r = cast<uint32_t>(
        clamp(linear_to_srgb(sample(0)), 0.0f, 1.0f) * 255.0f + 0.5f);
    Expr g = cast<uint32_t>(
        clamp(linear_to_srgb(sample(1)), 0.0f, 1.0f) * 255.0f + 0.5f);
    Expr b = cast<uint32_t>(
        clamp(linear_to_srgb(sample(2)), 0.0f, 1.0f) * 255.0f + 0.5f);
    frame(x, y) = r | (g << 8) | (b << 16) | (cast<uint32_t>(255) << 24);

    source.dim(2).set_bounds(0, 4).set_stride(1);
    source.dim(0).set_stride(4);
    source.set_estimates({{0, 1024}, {0, 768}, {0, 4}});
    frame.set_estimates({{0, 1024}, {0, 768}});
    if (get_target().has_gpu_feature()) {
      Var xo{"xo"}, yo{"yo"}, xi{"xi"}, yi{"yi"};
      frame.gpu_tile(x, y, xo, yo, xi, yi, 16, 16, TailStrategy::GuardWithIf);
    } else {
      frame.vectorize(x, 16, TailStrategy::GuardWithIf).parallel(y);
    }
  }
};

class SourcePreviewAffine : public Generator<SourcePreviewAffine> {
public:
  Input<Buffer<float, 3>> source{"source"};
  Input<Buffer<float, 1>> source_from_output{"source_from_output"};
  Output<Buffer<uint32_t, 2>> frame{"frame"};

  void generate() {
    Var x{"x"}, y{"y"};
    Func bounded = BoundaryConditions::repeat_edge(source);
    Expr fx = source_from_output(0) * (cast<float>(x) + 0.5f) +
              source_from_output(1) * (cast<float>(y) + 0.5f) +
              source_from_output(2);
    Expr fy = source_from_output(3) * (cast<float>(x) + 0.5f) +
              source_from_output(4) * (cast<float>(y) + 0.5f) +
              source_from_output(5);
    Expr x0 = cast<int>(floor(fx));
    Expr y0 = cast<int>(floor(fy));
    Expr tx = fx - floor(fx);
    Expr ty = fy - floor(fy);
    auto sample = [&](int channel) {
      Expr top =
          lerp(bounded(x0, y0, channel), bounded(x0 + 1, y0, channel), tx);
      Expr bottom = lerp(bounded(x0, y0 + 1, channel),
                         bounded(x0 + 1, y0 + 1, channel), tx);
      return finite_or_zero(lerp(top, bottom, ty));
    };
    Expr r = cast<uint32_t>(
        clamp(linear_to_srgb(sample(0)), 0.0f, 1.0f) * 255.0f + 0.5f);
    Expr g = cast<uint32_t>(
        clamp(linear_to_srgb(sample(1)), 0.0f, 1.0f) * 255.0f + 0.5f);
    Expr b = cast<uint32_t>(
        clamp(linear_to_srgb(sample(2)), 0.0f, 1.0f) * 255.0f + 0.5f);
    frame(x, y) = r | (g << 8) | (b << 16) | (cast<uint32_t>(255) << 24);
    source.dim(2).set_bounds(0, 4).set_stride(1);
    source.dim(0).set_stride(4);
    source_from_output.dim(0).set_bounds(0, 6);
    source.set_estimates({{0, 1024}, {0, 768}, {0, 4}});
    source_from_output.set_estimates({{0, 6}});
    frame.set_estimates({{0, 512}, {0, 512}});
    if (get_target().has_gpu_feature()) {
      Var xo{"xo"}, yo{"yo"}, xi{"xi"}, yi{"yi"};
      frame.gpu_tile(x, y, xo, yo, xi, yi, 16, 16, TailStrategy::GuardWithIf);
    } else {
      frame.vectorize(x, 16, TailStrategy::GuardWithIf).parallel(y);
    }
  }
};

class InpaintLookup : public Generator<InpaintLookup> {
public:
  Input<Buffer<uint32_t, 2>> patches{"patches"};
  Input<int32_t> patch_count{"patch_count"};
  Output<Buffer<uint8_t, 2>> lookup{"lookup"};

  void generate() {
    Var x{"x"}, y{"y"};
    Expr selected = cast<uint8_t>(0);
    for (int patch = 0; patch < 16; ++patch) {
      Expr source_x = patches(0, patch);
      Expr source_y = patches(1, patch);
      Expr width = patches(2, patch);
      Expr height = patches(3, patch);
      Expr inside = patch < patch_count && cast<uint32_t>(x) >= source_x &&
                    cast<uint32_t>(y) >= source_y &&
                    cast<uint32_t>(x) - source_x < width &&
                    cast<uint32_t>(y) - source_y < height;
      selected = select(inside, cast<uint8_t>(patch + 1), selected);
    }
    lookup(x, y) = selected;

    patches.dim(0).set_bounds(0, 8);
    patches.dim(1).set_bounds(0, 16);
    patches.set_estimates({{0, 8}, {0, 16}});
    lookup.set_estimates({{0, 1024}, {0, 768}});
    if (get_target().has_gpu_feature()) {
      Var xo{"xo"}, yo{"yo"}, xi{"xi"}, yi{"yi"};
      lookup.gpu_tile(x, y, xo, yo, xi, yi, 32, 8, TailStrategy::GuardWithIf);
    } else {
      lookup.vectorize(x, 16, TailStrategy::GuardWithIf).parallel(y);
    }
  }
};

} // namespace

HALIDE_REGISTER_GENERATOR(SourceBuild, pm_u3_source_build)
HALIDE_REGISTER_GENERATOR(SourceMip, pm_u3_source_mip)
HALIDE_REGISTER_GENERATOR(DetailGuide, pm_u6_detail_guide)
HALIDE_REGISTER_GENERATOR(SourceAnalysis, pm_u3_source_analysis)
HALIDE_REGISTER_GENERATOR(ToneStatistics, pm_u8_tone_statistics)
HALIDE_REGISTER_GENERATOR(SourceRgbStatistics, pm_u8_source_rgb_statistics)
HALIDE_REGISTER_GENERATOR(SourcePreview, pm_u3_source_preview)
HALIDE_REGISTER_GENERATOR(SourcePreviewAffine, pm_u3_source_preview_affine)
HALIDE_REGISTER_GENERATOR(InpaintLookup, pm_u6_inpaint_lookup)
