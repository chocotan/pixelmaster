#pragma once

#include "HalideBuffer.h"
#include "halide_slots.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace pixelmaster::runtime {

struct PortraitHostAnalysis {
  bool valid = false;
  uint64_t mutation_generation = UINT64_MAX;
  uint64_t local_mask_generation = UINT64_MAX;
  float denoise_amount = -1.0f;
  float skin_mean_luma = 160.0f;
  float body_unify_deltas[5][4] = {};
  float face_poses[4][7] = {};
};

inline float host_linear_to_srgb(float v) {
  const float x = std::clamp(std::isfinite(v) ? v : 0.0f, 0.0f, 1.0f);
  return x <= 0.0031308f ? x * 12.92f : 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
}

inline void host_linear_to_lab(float lr, float lg, float lb, float &out_L, float &out_a, float &out_b) {
  const float r = std::clamp(std::isfinite(lr) ? lr : 0.0f, 0.0f, 1.0f);
  const float g = std::clamp(std::isfinite(lg) ? lg : 0.0f, 0.0f, 1.0f);
  const float b = std::clamp(std::isfinite(lb) ? lb : 0.0f, 0.0f, 1.0f);
  const float xn = (0.412453f * r + 0.357580f * g + 0.180423f * b) * (1.0f / 0.950456f);
  const float yn =  0.212671f * r + 0.715160f * g + 0.072169f * b;
  const float zn = (0.019334f * r + 0.119193f * g + 0.950227f * b) * (1.0f / 1.088754f);
  auto f_lab = [](float t) {
    const float tp = std::max(t, 0.0f);
    return tp > 0.008856f ? std::cbrt(tp) : (7.787f * tp + 16.0f / 116.0f);
  };
  const float fx = f_lab(xn);
  const float fy = f_lab(yn);
  const float fz = f_lab(zn);
  out_L = 116.0f * fy - 16.0f;
  out_a = 500.0f * (fx - fy);
  out_b = 200.0f * (fy - fz);
}

inline float host_median(std::vector<float> &values) {
  const size_t mid = values.size() / 2;
  std::nth_element(values.begin(), values.begin() + static_cast<ptrdiff_t>(mid), values.end());
  return values[mid];
}

template <typename CacheT>
void ensure_portrait_host_analysis(CacheT *cache, Halide::Runtime::Buffer<uint8_t> *face_mask,
                                   float denoise_amount) {
  using Halide::Runtime::Buffer;
  namespace S = pixelmaster::runtime::slots;

  PortraitHostAnalysis &out = cache->portrait_analysis;
  const float effective_denoise = denoise_amount > 0.0f ? denoise_amount : 0.0f;
  if (out.valid &&
      out.mutation_generation == cache->mutation_generation &&
      out.local_mask_generation == cache->local_mask_generation &&
      out.denoise_amount == effective_denoise) {
    return;
  }

  out = PortraitHostAnalysis{};
  out.valid = true;
  out.mutation_generation = cache->mutation_generation;
  out.local_mask_generation = cache->local_mask_generation;
  out.denoise_amount = effective_denoise;
  out.skin_mean_luma = 160.0f;

  const bool use_blended = effective_denoise > 0.0f && cache->blended.data() != nullptr &&
                           cache->blended.width() > 0 && cache->blended.height() > 0;
  Buffer<float> *stat_src = use_blended ? &cache->blended : &cache->linear;
  auto &stat_mips = use_blended ? cache->blended_mips : cache->mips;
  if (stat_src->width() > 512 || stat_src->height() > 512) {
    for (auto &mip : stat_mips) {
      stat_src = &mip;
      if (mip.width() <= 512 && mip.height() <= 512)
        break;
    }
  }
  if (stat_src->data() == nullptr || stat_src->width() <= 0 || stat_src->height() <= 0 ||
      stat_src->copy_to_host() != 0)
    return;

  const bool has_fm = face_mask != nullptr && face_mask->data() != nullptr &&
                      face_mask->channels() >= 4 &&
                      (face_mask->width() > 1 || face_mask->height() > 1) &&
                      face_mask->copy_to_host() == 0;
  const bool has_lm = cache->has_local_masks && cache->local_masks.data() != nullptr &&
                      cache->local_masks.width() > 0 && cache->local_masks.height() > 0 &&
                      cache->local_masks.channels() >= S::kLocalToneChannels &&
                      cache->local_masks.copy_to_host() == 0;

  const int mw = stat_src->width();
  const int mh = stat_src->height();
  double skin_y_sum = 0.0;
  size_t skin_y_cnt = 0;

  std::vector<float> g_fL, g_fa, g_fb, g_bL, g_ba, g_bb;
  std::array<std::vector<float>, 4> p_fL, p_fa, p_fb, p_bL, p_ba, p_bb;

  const int fm_w = has_fm ? face_mask->width() : 1;
  const int fm_h = has_fm ? face_mask->height() : 1;
  const int lm_w = has_lm ? cache->local_masks.width() : 1;
  const int lm_h = has_lm ? cache->local_masks.height() : 1;

  for (int y = 0; y < mh; ++y) {
    const float ny = (static_cast<float>(y) + 0.5f) / static_cast<float>(mh);
    const int fmy = has_fm ? std::clamp(static_cast<int>(ny * fm_h), 0, fm_h - 1) : 0;
    const int lmy = has_lm ? std::clamp(static_cast<int>(ny * lm_h), 0, lm_h - 1) : 0;
    for (int x = 0; x < mw; ++x) {
      const float nx = (static_cast<float>(x) + 0.5f) / static_cast<float>(mw);
      const float lr = (*stat_src)(x, y, 0);
      const float lg = (*stat_src)(x, y, 1);
      const float lb = (*stat_src)(x, y, 2);
      bool lab_computed = false;
      float pix_L = 0.0f, pix_a = 0.0f, pix_b = 0.0f;
      auto ensure_lab = [&]() {
        if (!lab_computed) {
          host_linear_to_lab(lr, lg, lb, pix_L, pix_a, pix_b);
          lab_computed = true;
        }
      };

      if (has_fm) {
        const int fmx = std::clamp(static_cast<int>(nx * fm_w), 0, fm_w - 1);
        const float fm0 = static_cast<float>((*face_mask)(fmx, fmy, 0)) * (1.0f / 255.0f);
        const float fm1 = static_cast<float>((*face_mask)(fmx, fmy, 1)) * (1.0f / 255.0f);
        const float fm2 = static_cast<float>((*face_mask)(fmx, fmy, 2)) * (1.0f / 255.0f);
        const float face_w = fm0 * (1.0f - fm1);
        const float body_w = fm2 * (1.0f - fm1);
        if (std::max(face_w, body_w) > 0.5f) {
          const float sr = host_linear_to_srgb(lr) * 255.0f;
          const float sg = host_linear_to_srgb(lg) * 255.0f;
          const float sb = host_linear_to_srgb(lb) * 255.0f;
          skin_y_sum += static_cast<double>(0.299f * sr + 0.587f * sg + 0.114f * sb);
          ++skin_y_cnt;
        }
        if (face_w > 0.5f) {
          ensure_lab();
          g_fL.push_back(pix_L); g_fa.push_back(pix_a); g_fb.push_back(pix_b);
        } else if (body_w > 0.5f) {
          ensure_lab();
          g_bL.push_back(pix_L); g_ba.push_back(pix_a); g_bb.push_back(pix_b);
        }
      }

      if (has_lm) {
        const int lmx = std::clamp(static_cast<int>(nx * lm_w), 0, lm_w - 1);
        for (int pid = 0; pid < 4; ++pid) {
          const int base = pid * S::kLocalAdjustmentSemantics;
          const uint8_t f_u8 = cache->local_masks(lmx, lmy, base + 3);
          const uint8_t b_u8 = std::max(cache->local_masks(lmx, lmy, base + 4),
                                        cache->local_masks(lmx, lmy, base + 13));
          if (f_u8 <= 127 && b_u8 <= 127) continue;
          const uint8_t prot = std::max({
              cache->local_masks(lmx, lmy, base + 6),
              cache->local_masks(lmx, lmy, base + 7),
              cache->local_masks(lmx, lmy, base + 8),
              cache->local_masks(lmx, lmy, base + 9),
              cache->local_masks(lmx, lmy, base + 10),
              cache->local_masks(lmx, lmy, base + 14),
              cache->local_masks(lmx, lmy, base + 15),
              cache->local_masks(lmx, lmy, base + 16)});
          if (prot >= 64) continue;
          ensure_lab();
          if (f_u8 > 127) {
            p_fL[static_cast<size_t>(pid)].push_back(pix_L);
            p_fa[static_cast<size_t>(pid)].push_back(pix_a);
            p_fb[static_cast<size_t>(pid)].push_back(pix_b);
          } else {
            p_bL[static_cast<size_t>(pid)].push_back(pix_L);
            p_ba[static_cast<size_t>(pid)].push_back(pix_a);
            p_bb[static_cast<size_t>(pid)].push_back(pix_b);
          }
        }
      }
    }
  }

  if (skin_y_cnt >= 16) {
    out.skin_mean_luma = std::clamp(
        static_cast<float>(skin_y_sum / static_cast<double>(skin_y_cnt)), 0.0f, 255.0f);
  }

  const bool have_g_face = g_fL.size() >= 16;
  float gLf = 0.0f, gaf = 0.0f, gbf = 0.0f;
  if (have_g_face) {
    gLf = host_median(g_fL);
    gaf = host_median(g_fa);
    gbf = host_median(g_fb);
  }
  if (have_g_face && g_bL.size() >= 16) {
    const float gLb = host_median(g_bL);
    const float gab = host_median(g_ba);
    const float gbb = host_median(g_bb);
    out.body_unify_deltas[4][0] = std::clamp((gLf - gLb) * 0.72f, -14.12f, 14.12f);
    out.body_unify_deltas[4][1] = std::clamp((gaf - gab) * 0.85f, -18.0f, 18.0f);
    out.body_unify_deltas[4][2] = std::clamp((gbf - gbb) * 0.85f, -22.0f, 22.0f);
    out.body_unify_deltas[4][3] = 1.0f;
  }

  for (int pid = 0; pid < 4; ++pid) {
    const size_t idx = static_cast<size_t>(pid);
    if (p_bL[idx].size() < 16) continue;
    float Lf = 0.0f, af = 0.0f, bf = 0.0f;
    if (p_fL[idx].size() >= 16) {
      Lf = host_median(p_fL[idx]);
      af = host_median(p_fa[idx]);
      bf = host_median(p_fb[idx]);
    } else if (have_g_face) {
      Lf = gLf; af = gaf; bf = gbf;
    } else {
      continue;
    }
    const float Lb = host_median(p_bL[idx]);
    const float ab = host_median(p_ba[idx]);
    const float bb = host_median(p_bb[idx]);
    out.body_unify_deltas[pid][0] = std::clamp((Lf - Lb) * 0.72f, -14.12f, 14.12f);
    out.body_unify_deltas[pid][1] = std::clamp((af - ab) * 0.85f, -18.0f, 18.0f);
    out.body_unify_deltas[pid][2] = std::clamp((bf - bb) * 0.85f, -22.0f, 22.0f);
    out.body_unify_deltas[pid][3] = 1.0f;
  }

  if (has_lm) {
    const float full_w = static_cast<float>(std::max(cache->linear.width(), 1));
    const float full_h = static_cast<float>(std::max(cache->linear.height(), 1));
    const int step = std::max(1, std::max(lm_w, lm_h) / 512);
    struct WeightedPt { float x, y, w; };
    for (int pid = 0; pid < 4; ++pid) {
      const int base = pid * S::kLocalAdjustmentSemantics;
      std::vector<WeightedPt> eye_pts;
      std::vector<WeightedPt> eye_fb_pts;
      double mouth_wx = 0.0, mouth_wy = 0.0, mouth_w = 0.0;
      double mouth_fb_wx = 0.0, mouth_fb_wy = 0.0, mouth_fb_w = 0.0;
      for (int ly = 0; ly < lm_h; ly += step) {
        const float py = (static_cast<float>(ly) + 0.5f) / static_cast<float>(lm_h) * full_h;
        for (int lx = 0; lx < lm_w; lx += step) {
          const float px = (static_cast<float>(lx) + 0.5f) / static_cast<float>(lm_w) * full_w;
          const uint8_t e7 = cache->local_masks(lx, ly, base + 7);
          if (e7 > 32) {
            eye_pts.push_back({px, py, static_cast<float>(e7)});
          } else {
            const uint8_t eb = std::max(cache->local_masks(lx, ly, base + 15),
                                        cache->local_masks(lx, ly, base + 16));
            if (eb > 32) eye_fb_pts.push_back({px, py, static_cast<float>(eb)});
          }
          const uint8_t l8 = cache->local_masks(lx, ly, base + 8);
          if (l8 > 32) {
            mouth_wx += static_cast<double>(px) * l8;
            mouth_wy += static_cast<double>(py) * l8;
            mouth_w += l8;
          }
          const uint8_t m10 = cache->local_masks(lx, ly, base + 10);
          if (m10 > 32) {
            mouth_fb_wx += static_cast<double>(px) * m10;
            mouth_fb_wy += static_cast<double>(py) * m10;
            mouth_fb_w += m10;
          }
        }
      }
      if (eye_pts.size() < 4 && eye_fb_pts.size() >= 4) {
        eye_pts.swap(eye_fb_pts);
      }
      if (mouth_w < 100.0 && mouth_fb_w >= 100.0) {
        mouth_wx = mouth_fb_wx; mouth_wy = mouth_fb_wy; mouth_w = mouth_fb_w;
      }
      if (eye_pts.size() < 4 || mouth_w < 100.0) continue;

      const float mx = static_cast<float>(mouth_wx / mouth_w);
      const float my = static_cast<float>(mouth_wy / mouth_w);
      double ex_s = 0.0, ey_s = 0.0, ew_s = 0.0;
      for (const auto &pt : eye_pts) {
        ex_s += static_cast<double>(pt.x) * pt.w;
        ey_s += static_cast<double>(pt.y) * pt.w;
        ew_s += pt.w;
      }
      if (ew_s < 100.0) continue;
      const float ex = static_cast<float>(ex_s / ew_s);
      const float ey = static_cast<float>(ey_s / ew_s);
      const float dx = mx - ex;
      const float dy = my - ey;
      const float d_len = std::hypot(dx, dy);
      if (d_len < 8.0f) continue;

      const float rx = dy / d_len;
      const float ry = -dx / d_len;
      float u_min = 1e30f, u_max = -1e30f;
      for (const auto &pt : eye_pts) {
        const float u = (pt.x - ex) * rx + (pt.y - ey) * ry;
        u_min = std::min(u_min, u);
        u_max = std::max(u_max, u);
      }
      if (u_max - u_min < 0.30f * d_len) continue;

      float cL = u_min + 0.25f * (u_max - u_min);
      float cR = u_min + 0.75f * (u_max - u_min);
      for (int iter = 0; iter < 6; ++iter) {
        double sL = 0.0, wL = 0.0, sR = 0.0, wR = 0.0;
        for (const auto &pt : eye_pts) {
          const float u = (pt.x - ex) * rx + (pt.y - ey) * ry;
          if (std::abs(u - cL) <= std::abs(u - cR)) {
            sL += static_cast<double>(u) * pt.w; wL += pt.w;
          } else {
            sR += static_cast<double>(u) * pt.w; wR += pt.w;
          }
        }
        if (wL > 0.0) cL = static_cast<float>(sL / wL);
        if (wR > 0.0) cR = static_cast<float>(sR / wR);
        if (cL > cR) std::swap(cL, cR);
      }
      double lx_s = 0.0, ly_s = 0.0, lw_s = 0.0;
      double rx_s = 0.0, ry_s = 0.0, rw_s = 0.0;
      for (const auto &pt : eye_pts) {
        const float u = (pt.x - ex) * rx + (pt.y - ey) * ry;
        if (std::abs(u - cL) <= std::abs(u - cR)) {
          lx_s += static_cast<double>(pt.x) * pt.w;
          ly_s += static_cast<double>(pt.y) * pt.w;
          lw_s += pt.w;
        } else {
          rx_s += static_cast<double>(pt.x) * pt.w;
          ry_s += static_cast<double>(pt.y) * pt.w;
          rw_s += pt.w;
        }
      }
      if (lw_s < 30.0 || rw_s < 30.0) continue;
      const float lx_c = static_cast<float>(lx_s / lw_s);
      const float ly_c = static_cast<float>(ly_s / lw_s);
      const float rx_c = static_cast<float>(rx_s / rw_s);
      const float ry_c = static_cast<float>(ry_s / rw_s);

      const float dRx = rx_c - lx_c, dRy = ry_c - ly_c;
      const float dMx = mx - lx_c, dMy = my - ly_c;
      const float ipd = std::hypot(dRx, dRy);
      const float em_dist = std::hypot(mx - 0.5f * (lx_c + rx_c), my - 0.5f * (ly_c + ry_c));
      const float det = dRx * dMy - dRy * dMx;
      if (ipd < 0.30f * em_dist || ipd > 2.2f * em_dist || det <= 0.15f * ipd * em_dist)
        continue;

      constexpr float kSLx = 358.03f, kSLy = 549.96f;
      constexpr float kSRx = 656.34f, kSRy = 542.63f;
      constexpr float kSMx = 509.72f, kSMy = 853.45f;
      const float inv_det = 1.0f / det;
      const float sRx = kSRx - kSLx, sRy = kSRy - kSLy;
      const float sMx = kSMx - kSLx, sMy = kSMy - kSLy;
      const float b00 = ( dMy * sRx - dRy * sMx) * inv_det;
      const float b01 = (-dMx * sRx + dRx * sMx) * inv_det;
      const float b02 = kSLx - b00 * lx_c - b01 * ly_c;
      const float b10 = ( dMy * sRy - dRy * sMy) * inv_det;
      const float b11 = (-dMx * sRy + dRx * sMy) * inv_det;
      const float b12 = kSLy - b10 * lx_c - b11 * ly_c;
      if (!std::isfinite(b00) || !std::isfinite(b01) || !std::isfinite(b02) ||
          !std::isfinite(b10) || !std::isfinite(b11) || !std::isfinite(b12))
        continue;

      out.face_poses[pid][0] = b00 * full_w;
      out.face_poses[pid][1] = b01 * full_h;
      out.face_poses[pid][2] = b02;
      out.face_poses[pid][3] = b10 * full_w;
      out.face_poses[pid][4] = b11 * full_h;
      out.face_poses[pid][5] = b12;
      out.face_poses[pid][6] = 1.0f;
    }
  }
}

} // namespace pixelmaster::runtime
