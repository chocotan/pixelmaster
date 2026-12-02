#pragma once

#include "common.h"

#include <array>
#include <cstdint>
#include <vector>
#include <vector>

// Fixed-point PortraitureCPU pipeline recovered from pix-worker.exe. The
// pipeline operates on interleaved RGB samples in the 0..255 domain. A Func
// abstracts the byte stride; the caller owns the actual buffer layout.
namespace pixelmaster::graph::portraiture_cpu {

using namespace Halide;

// Worst-case source dependency: top radius 11, then 2*r+1 per UpSample.
// 11 -> 23 -> 47 -> 95 -> 191; the pipeline resource cap is 192.
inline constexpr int kMaximumSourceHalo = 191;

struct Plane {
  Func f;
  Expr width;
  Expr height;
};

struct Triple {
  Plane y;
  Plane c1;
  Plane c2;
};

namespace detail {
inline void bind_stage(Plane &plane) {
  auto args = plane.f.args();
  plane.f.bound(args[0], 0, plane.width).bound(args[1], 0, plane.height);
}
} // namespace detail

struct Result {
  Plane y;
  Plane c1;
  Plane c2;
  Func rgb;
  // Dependency-ordered intermediate buffers; the final rgb is deliberately
  // excluded so callers can schedule these stages without re-evaluating the
  // pyramid independently per output pixel.
  std::vector<Func> stages;
};

namespace detail {

inline Expr low16(Expr v) { return cast<int32_t>(cast<int16_t>(v)); }
inline Expr low8(Expr v) { return cast<int32_t>(cast<uint8_t>(v)); }
inline Expr bin16(Expr v) { return cast<int32_t>(cast<uint16_t>(v)) >> 11; }
inline Expr R(Expr q) { return (q >> 2) + ((~q & 3) == 0); }
inline Expr average(Expr sum, Expr count) { return R((sum << 2) / count); }
inline Expr round17(Expr v) { return (v >> 17) + ((v >> 16) & 1); }
inline Expr clamp255(Expr v) { return clamp(v, 0, 255); }

inline Plane bounded(Plane p) {
  p.f = BoundaryConditions::constant_exterior(
      p.f, cast(p.f.function().output_types()[0], 0), {{0, p.width}, {0, p.height}});
  return p;
}

inline Expr at(const Plane &p, Expr x, Expr y) {
  return cast<int32_t>(p.f(x, y));
}

inline Expr inside(const Plane &p, Expr x, Expr y) {
  return x >= 0 && x < p.width && y >= 0 && y < p.height;
}

inline Expr clamped_at(const Plane &p, Expr x, Expr y) {
  Expr cx = clamp(x, 0, p.width - 1);
  Expr cy = clamp(y, 0, p.height - 1);
  return at(p, unsafe_promise_clamped(cx, 0, p.width - 1),
            unsafe_promise_clamped(cy, 0, p.height - 1));
}

inline Expr zero_at(const Plane &p, Expr x, Expr y) {
  return select(inside(p, x, y), clamped_at(p, x, y), 0);
}

// Downsampling in the binary uses a flat int16 pointer, not a 2D border mode.
// Preserve row-crossing reads. Only the allocation-ending read is guarded,
// because the original allocation padding is not part of the recovered spec.
inline Expr linear_at(const Plane &p, Expr x, Expr y) {
  // DownSample only crosses from the last column into the next row. Avoid
  // runtime div/mod so Halide can infer the required source rectangle.
  Expr row = y + (x >= p.width);
  Expr column = select(x < 0, 0, select(x >= p.width, 0, x));
  // shortcut: original terminal padding is unproven, clamp only reads past
  // the allocation; upgrade if the native allocator contract is recovered.
  return select(row >= p.height, at(p, p.width - 1, p.height - 1),
                clamped_at(p, column, row));
}

template <size_t N>
inline Expr lookup(const std::array<Expr, N> &values, Expr index) {
  Expr result = values[N - 1];
  for (size_t i = N - 1; i-- > 0;) {
    result = select(index == static_cast<int>(i), values[i], result);
  }
  return result;
}

template <size_t N>
inline Expr constants(const int32_t (&values)[N], Expr index) {
  Expr result = values[N - 1];
  for (size_t i = N - 1; i-- > 0;) {
    result = select(index == static_cast<int>(i), values[i], result);
  }
  return result;
}

constexpr int32_t kBlendLut[11] = {64, 80, 96, 112, 128, 128,
                                   128, 128, 128, 128, 128};
constexpr int32_t kBaseLut[11] = {128, 144, 160, 192, 192, 192,
                                  192, 192, 192, 160, 144};
constexpr int32_t kLateChromaWeight[11] = {704, 704, 640, 640, 576, 576,
                                           512, 512, 448, 448, 384};

constexpr int32_t kDirectionY[80] = {
    1, -1, 2, -2, 3, -3, 4, -4, 5, -5,
    -1, 1, -2, 2, -3, 3, -4, 4, -5, 5,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, -1, 2, -2, 3, -3, 4, -4, 5, -5,
    0, 0, 1, -1, 1, -1, 2, -2, 2, -2,
    0, 0, -1, 1, -1, 1, -2, 2, -2, 2,
    1, -1, 2, -2, 3, -3, 4, -4, 5, -5,
    -1, 1, -2, 2, -3, 3, -4, 4, -5, 5};

constexpr int32_t kDirectionX[80] = {
    1, -1, 2, -2, 3, -3, 4, -4, 5, -5,
    1, -1, 2, -2, 3, -3, 4, -4, 5, -5,
    1, -1, 2, -2, 3, -3, 4, -4, 5, -5,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, -1, 2, -2, 3, -3, 4, -4, 5, -5,
    1, -1, 2, -2, 3, -3, 4, -4, 5, -5,
    0, 0, 1, -1, 1, -1, 2, -2, 2, -2,
    0, 0, 1, -1, 1, -1, 2, -2, 2, -2};

inline Expr direction_y(Expr direction, int index) {
  Expr result = kDirectionY[70 + index];
  for (int d = 6; d >= 0; --d) {
    result = select(direction == d + 1, kDirectionY[d * 10 + index], result);
  }
  return result;
}

inline Expr direction_x(Expr direction, int index) {
  Expr result = kDirectionX[70 + index];
  for (int d = 6; d >= 0; --d) {
    result = select(direction == d + 1, kDirectionX[d * 10 + index], result);
  }
  return result;
}

// Independent constructor tables recovered at object 0x370/0x390.
constexpr int32_t kGetInitY[8] = {-2, 2, 2, -2, 3, -3, 0, 0};
constexpr int32_t kGetInitX[8] = {-2, 2, -2, 2, 0, 0, 3, -3};
// Four interleaved pairs at 0x3b0/0x3d0 and 0x3f0/0x410.
constexpr int32_t kChromaY[16] = {-1, 1, 1, -1, 0, 0, -1, 1,
                                  -1, 0, 0, -1, -1, 1, 1, -1};
constexpr int32_t kChromaX[16] = {-1, 1, -1, 1, -1, 1, 0, 0,
                                  -1, 1, -1, 1, -1, 0, -1, 0};

struct LutSet {
  std::array<Expr, 7> strength;
  std::array<Expr, 7> mode;
  Expr chroma_strength;
  std::array<std::array<Expr, 11>, 7> luma;
  std::array<std::array<Expr, 11>, 7> chroma;
};

inline LutSet make_luts(Expr width, Expr height, Expr u0, Expr u1, Expr u2,
                        Expr lut_scale, Expr class_override) {
  LutSet out;
  Expr s0 = cast<int32_t>((cast<float>(u0 + 20) * 0.625f + 10.0f) * 3.2f);
  Expr s1 = cast<int32_t>((cast<float>(u1 + 20) * 0.625f + 15.0f) * 3.2f);
  Expr s2 = cast<int32_t>((cast<float>(u2 + 20) * 0.5f + 20.0f) * 3.2f);
  Expr largest = max(width, height);
  Expr cls = select(class_override != 0, class_override,
                    select(largest < 1500, 1, select(largest < 4200, 2, 3)));
  for (int level = 0; level < 7; ++level) {
    Expr c1, c2, c3;
    if (level == 0) {
      c1 = s0 / 2;
      c2 = 0;
      c3 = 0;
    } else if (level == 1) {
      c1 = s1;
      c2 = s0;
      c3 = s0 / 2;
    } else if (level == 2) {
      c1 = s2;
      c2 = s1;
      c3 = s0;
    } else if (level == 3) {
      c1 = s2 / 2;
      c2 = s2;
      c3 = s1;
    } else if (level == 6) {
      c1 = 0;
      c2 = s2 / 2;
      c3 = s2;
    } else {
      c1 = 0;
      c2 = s2;
      c3 = s2;
    }
    out.strength[level] = select(cls == 1, c1, select(cls == 2, c2, c3));
  }
  out.chroma_strength =
      min(128, (((u0 + u1 + u2) / 3) * 128 + 2560) / 40);

  for (int level = 0; level < 7; ++level) {
    Expr s = out.strength[level];
    Expr adjusted = 100 + ((s - select(s >= 64, 64, 61)) >> 2);
    Expr q = adjusted * lut_scale * 5 / 100;
    Expr sum = 0;
    for (int b = 0; b < 11; ++b) {
      Expr base = kBaseLut[b] >> level;
      out.luma[level][b] = (base * q / 100) * 64;
      Expr t = ((base >> 2) * q) / 100;
      out.chroma[level][b] =
          level < 3 ? t * 64 : ((kLateChromaWeight[b] * t / 11) * 9) / 10;
      sum += out.luma[level][b];
    }
    Expr metric = (level + 1) * (sum / 11);
    out.mode[level] = select(
        metric < 1096, 2,
        select(metric < 1461, select(s <= 64, 2, 1),
               select(s > 76, 0, select(s <= 64, 2, 1))));
  }
  return out;
}

inline Triple build_color(Func source_rgb, Expr width, Expr height) {
  Var x, y;
  Triple out{Plane{Func("pixcake_original_y"), width, height},
             Plane{Func("pixcake_original_c1"), width, height},
             Plane{Func("pixcake_original_c2"), width, height}};
  Expr bx = unsafe_promise_clamped(clamp(x, 0, width - 1), 0, width - 1);
  Expr by = unsafe_promise_clamped(clamp(y, 0, height - 1), 0, height - 1);
  Expr c0 = cast<int32_t>(source_rgb(bx, by, 0));
  Expr c1 = cast<int32_t>(source_rgb(bx, by, 1));
  Expr c2 = cast<int32_t>(source_rgb(bx, by, 2));
  out.y.f(x, y) = cast<int16_t>((0x66d * c0 + 0xc9a * c1 + 0x273 * c2) >> 6);
  out.c1.f(x, y) = cast<int16_t>((0xafa * c0 - 0x933 * c1 - 0x1c6 * c2) >> 6);
  out.c2.f(x, y) = cast<int16_t>((-0x3b3 * c0 - 0x746 * c1 + 0xafa * c2) >> 6);
  return Triple{bounded(out.y), bounded(out.c1), bounded(out.c2)};
}

inline Plane downsample(const Plane &source) {
  Var x, y;
  Expr width = (source.width + 1) / 2;
  Expr height = (source.height + 1) / 2;
  Plane out{Func(), width, height};
  auto sample = [&](Expr sx, Expr sy) { return linear_at(source, sx, sy); };
  Expr X = 2 * x;
  Expr Y = 2 * y;
  Expr sum22 = sample(0, 0) + sample(1, 0) + sample(0, 1) + sample(1, 1);
  Expr sum23 = 0, sum32 = 0, sum33 = 0;
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      sum33 += sample(X + dx, Y + dy);
    }
  }
  for (int dy = 0; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      sum23 += sample(X + dx, dy);
    }
  }
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = 0; dx <= 1; ++dx) {
      sum32 += sample(dx, Y + dy);
    }
  }
  Expr q23 = 1020 * sum23 / 1530;
  Expr q32 = 1020 * sum32 / 1530;
  Expr q33 = 1020 * sum33 / 2295;
  Expr result = select(y == 0, select(x == 0, R(sum22), R(q23)),
                       select(x == 0, R(q32), R(q33)));
  out.f(x, y) = cast<int16_t>(result);
  return bounded(out);
}

struct Masks {
  Plane m0;
  Plane m1;
  Plane m2;
};

inline Expr initial_code(Expr center, Expr neighbor, Expr threshold,
                         int low_shift, int high_shift, Expr valid) {
  Expr z = threshold - abs(center - neighbor);
  Expr code = select(z < (threshold >> low_shift), 3,
                     select(z < (threshold >> high_shift), 4, 0));
  return select(valid, code, 0);
}

inline Masks get_init(const Triple &current, const Triple &next, int level,
                      bool deepest, const LutSet &luts) {
  Var x, y;
  Expr w = current.y.width, h = current.y.height;
  Masks out{Plane{Func(), w, h}, Plane{Func(), w, h}, Plane{Func(), w, h}};
  Expr gx = deepest ? x : (x & ~1);
  Expr gy = deepest ? y : (y >> 1);
  const Plane &guide_source = deepest ? current.y : next.y;
  Expr g = clamped_at(guide_source, gx, gy);
  Expr b = bin16(g);
  Expr t0 = lookup(luts.luma[level], b);
  if (!deepest) {
    Expr f = g & 0x7ff;
    Expr interpolated =
        (f * lookup(luts.luma[level], b + 1) +
         (2048 - f) * lookup(luts.luma[level], b)) >>
        11;
    t0 = select(b <= 9, interpolated, t0);
  }
  if (level == 1) {
    t0 = select(g < 0x800, t0 >> 4, t0);
  }
  Expr t1 = lookup(luts.chroma[level], b);
  if (level > 1) {
    const Plane &gc1_source = deepest ? current.c1 : next.c1;
    const Plane &gc2_source = deepest ? current.c2 : next.c2;
    Expr texture = max(0, clamped_at(gc2_source, gx, gy) -
                              abs(clamped_at(gc1_source, gx, gy)));
    Expr scale = level < 4 ? 16 * level : 64;
    t1 -= ((abs(b - 5) + 6) * scale * texture) >> (level + 7);
    t1 = select(clamped_at(gc2_source, gx, gy) > 0, t1,
                lookup(luts.chroma[level], b));
  }

  Expr cy = at(current.y, x, y), cc1 = at(current.c1, x, y),
       cc2 = at(current.c2, x, y);
  Expr m0 = 0, m1 = 0, m2 = 0;
  for (int i = 0; i < 8; ++i) {
    Expr nx = x + kGetInitX[i], ny = y + kGetInitY[i];
    Expr valid = inside(current.y, nx, ny);
    Expr ny_value = zero_at(current.y, nx, ny);
    Expr nc1 = zero_at(current.c1, nx, ny);
    Expr nc2 = zero_at(current.c2, nx, ny);
    m0 = select(m0 != 0, m0,
                initial_code(cy, ny_value, t0, 3, 2, valid));
    m1 = select(m1 != 0, m1,
                initial_code(cc1, nc1, t1, 10, 8, valid));
    m2 = select(m2 != 0, m2,
                initial_code(cc2, nc2, t1, 10, 8, valid));
  }
  out.m0.f(x, y) = cast<uint8_t>(m0);
  out.m1.f(x, y) = cast<uint8_t>(m1);
  out.m2.f(x, y) = cast<uint8_t>(m2);
  return Masks{bounded(out.m0), bounded(out.m1), bounded(out.m2)};
}

inline Plane refine(const Plane &source, int radius, int threshold, int K) {
  Var x, y;
  Plane out{Func(), source.width, source.height};
  Expr center = at(source, x, y);
  Expr count = 0;
  for (int dy = -radius; dy <= radius; ++dy) {
    for (int dx = -radius; dx <= radius; ++dx) {
      count += zero_at(source, x + dx, y + dy) > threshold;
    }
  }
  // Refine uses a fixed two-pixel border for Y and both chroma planes;
  // radius controls only the neighborhood, not the writable interior.
  Expr interior = x >= 2 && x < source.width - 2 && y >= 2 &&
                  y < source.height - 2;
  Expr changed = select(center != 0,
                        select(count > K, low8(center - 2), 0), center);
  out.f(x, y) = cast<uint8_t>(select(interior, changed, center));
  return bounded(out);
}

inline Plane remove_noise(const Plane &source, int radius) {
  Var x, y;
  Plane out{Func(), source.width, source.height};
  Expr center = at(source, x, y);
  Expr result = center;
  for (int r = 2; r < radius; ++r) {
    Expr nonzero = 0;
    for (int dy = -r; dy <= r; ++dy) {
      for (int dx = -r; dx <= r; ++dx) {
        if (dx == r || dx == -r || dy == r || dy == -r) {
          nonzero += zero_at(source, x + dx, y + dy) != 0;
        }
      }
    }
    result = select(nonzero == 0, 0, result);
  }
  out.f(x, y) = cast<uint8_t>(select(center != 0, result, center));
  return bounded(out);
}

inline Masks prepare_masks(const Triple &current, const Triple &next, int level,
                           const LutSet &luts,
                           std::vector<Func> *stages = nullptr) {
  Masks initial = get_init(current, next, level, level == 4, luts);
  Masks refined{refine(initial.m0, 2, 1, 2), refine(initial.m1, 1, 0, 1),
                refine(initial.m2, 1, 0, 1)};
  if (stages) {
    for (const Func *f : {&initial.m0.f, &initial.m1.f, &initial.m2.f,
                          &refined.m0.f, &refined.m1.f, &refined.m2.f}) {
      stages->push_back(*f);
    }
  }
  Masks out = refined;
  if (level == 1) {
    out.m0 = remove_noise(refined.m0, 4);
  }
  out.m1 = remove_noise(refined.m1, 8 - level);
  out.m2 = remove_noise(refined.m2, 8 - level);
  return out;
}

struct Accumulator {
  Expr weight;
  Expr sum;
  Expr active;
};

inline void weighted_add(Accumulator &a, const Plane &source, Expr x, Expr y,
                         Expr valid, Expr center, Expr w0, Expr cutoff) {
  Expr n = zero_at(source, x, y);
  Expr w = w0 - (abs(n - center) >> 6);
  Expr take = a.active && valid && w >= cutoff;
  a.weight += select(take, w, 0);
  a.sum += select(take, n * w, 0);
  a.active = a.active && !(valid && w < cutoff);
}

inline Expr apply_luma_strength(Expr center, Expr mean, int level,
                                const LutSet &luts) {
  Expr delta = (mean - center) * luts.strength[level];
  Expr mixed = low16(center + cast<int32_t>(cast<uint32_t>(delta) >> 7));
  return select(level == 6, mixed, mean);
}

inline Plane cal_top_luma(const Plane &source, int level, const LutSet &luts) {
  Var x, y;
  Plane out{Func(), source.width, source.height};
  Expr center = at(source, x, y);
  Expr q = lookup(luts.luma[level], bin16(center));
  Expr w0 = q >> 6;
  Expr cutoff = select(level == 0, q >> 9, q >> 8);
  Accumulator a{w0, center * w0, Halide::Internal::const_true()};
  for (int i = 0; i < 10; ++i) {
    Expr nx = x, ny = y;
    Expr valid = Halide::Internal::const_false();
    for (int d = 0; d < 4; ++d) {
      Expr tx = x + kDirectionX[d * 10 + i];
      Expr ty = y + kDirectionY[d * 10 + i];
      Expr ok = inside(source, tx, ty);
      nx = select(valid, nx, select(ok, tx, nx));
      ny = select(valid, ny, select(ok, ty, ny));
      valid = valid || ok;
    }
    weighted_add(a, source, nx, ny, valid, center, w0, cutoff);
  }
  Expr mean = select(a.weight != 0, average(a.sum, a.weight), center);
  out.f(x, y) = cast<int16_t>(apply_luma_strength(center, mean, level, luts));
  return bounded(out);
}

inline Expr half_guide(const Plane &guide, Expr x, Expr y) {
  return clamped_at(guide, x & ~1, y >> 1);
}

inline Plane cal_dir_luma(const Plane &source, const Plane &direction,
                          const Plane &active_mask, const Plane &next_y,
                          int level, bool non_top, const LutSet &luts,
                          const Plane *fallback = nullptr) {
  Var x, y;
  Plane out{Func(), source.width, source.height};
  Expr center = at(source, x, y);
  Expr guide = non_top ? half_guide(next_y, x, y) : center;
  Expr q = lookup(luts.luma[level], bin16(guide));
  Expr w0 = q >> 6;
  Expr cutoff = select(level == 0, q >> 9, q >> 8);
  Expr mode = luts.mode[level];
  Expr base = select(mode == 2, 2 - (level == 0),
                     select(mode == 1, 2 + (level == 0), 5));
  Expr special = (at(active_mask, x, y) & 0xf) == 3;
  Expr count = min(10, select(special, base + 3, base + 5));
  Expr d = at(direction, x, y) & 0xf;
  Accumulator a{w0, center * w0, (at(active_mask, x, y) & 0xf) != 0};
  for (int i = 0; i < 10; ++i) {
    Expr nx = x + direction_x(d, i), ny = y + direction_y(d, i);
    Expr valid = i < count && inside(source, nx, ny);
    weighted_add(a, source, nx, ny, valid, center, w0, cutoff);
  }
  Expr mean = select(a.weight != 0, average(a.sum, a.weight), center);
  Expr value = apply_luma_strength(center, mean, level, luts);
  Expr previous = fallback ? at(*fallback, x, y) : center;
  out.f(x, y) = cast<int16_t>(select(
      (at(active_mask, x, y) & 0xf) != 0, value, previous));
  return bounded(out);
}

inline Expr chroma_filter(const Plane &guide_y, const Plane &source,
                          const Plane *direction, const Plane *activity,
                          const Plane *plane_mask, int level,
                          const LutSet &luts, Expr x, Expr y,
                          const Plane *fallback = nullptr) {
  Expr center = at(source, x, y);
  Expr guide = at(guide_y, x, y);
  Expr q = lookup(luts.chroma[level], bin16(guide));
  Expr sum = center, count = 1;
  Expr active = plane_mask ? (at(*plane_mask, x, y) & 1) != 0
                            : Halide::Internal::const_true();
  Expr start = 0, end = 4, cutoff = q >> 3;
  Expr skip = Halide::Internal::const_false();
  if (direction) {
    Expr m0 = at(*activity, x, y);
    Expr raw = at(*direction, x, y);
    Expr code = raw & 0xf;
    Expr special = level > 0 && luts.mode[level] == 0 && m0 != 0;
    start = select(special, code - 1, 0);
    end = select(special, code, 4);
    cutoff = q >> 1;
    skip = special && (raw & 0x10) != 0;
  }
  for (int pair = 0; pair < 8; ++pair) {
    for (int tap = 0; tap < 2; ++tap) {
      int i = pair * 2 + tap;
      Expr nx = x + kChromaX[i], ny = y + kChromaY[i];
      Expr valid = active && pair >= start && pair < end;
      Expr n = clamped_at(source, nx, ny);
      Expr w = q - (abs(n - center) >> 6);
      n = select(w <= 0, 0, n);
      sum += select(valid, n, 0);
      count += select(valid && w > 0, 1, 0);
      active = active && !(valid && !(w >= cutoff && w > 0));
    }
  }
  Expr previous = fallback ? at(*fallback, x, y) : center;
  return select(!skip && count >= 2, average(sum, count), previous);
}

inline Triple cal_top_chroma(const Triple &source, int level,
                             const LutSet &luts) {
  Var x, y;
  Triple out = source;
  out.c1.f = Func();
  out.c2.f = Func();
  out.c1.f(x, y) = cast<int16_t>(
      chroma_filter(source.y, source.c1, nullptr, nullptr, nullptr, level, luts, x, y));
  out.c2.f(x, y) = cast<int16_t>(
      chroma_filter(source.y, source.c2, nullptr, nullptr, nullptr, level, luts, x, y));
  out.c1 = bounded(out.c1);
  out.c2 = bounded(out.c2);
  return out;
}

inline Triple cal_dir_chroma(const Triple &source, const Plane &next_y,
                             const Plane &direction, const Masks &masks,
                             int level, bool non_top, const LutSet &luts,
                             const Triple *fallback = nullptr) {
  Var x, y;
  Plane guide = non_top ? Plane{Func(), next_y.width, next_y.height} : source.y;
  if (non_top) {
    guide.f(x, y) = half_guide(next_y, x, y);
  }
  Triple out = source;
  out.c1.f = Func();
  out.c2.f = Func();
  out.c1.f(x, y) = cast<int16_t>(chroma_filter(
      guide, source.c1, &direction, &masks.m0, &masks.m1, level, luts, x, y,
      fallback ? &fallback->c1 : nullptr));
  out.c2.f(x, y) = cast<int16_t>(chroma_filter(
      guide, source.c2, &direction, &masks.m0, &masks.m2, level, luts, x, y,
      fallback ? &fallback->c2 : nullptr));
  out.c1 = bounded(out.c1);
  out.c2 = bounded(out.c2);
  return out;
}

inline Plane build_direction(const Plane &guide, const Plane &activity,
                             int level, const LutSet &luts,
                             std::vector<Func> *stages = nullptr) {
  Var x, y;
  Expr width = guide.width, height = guide.height;
  Plane initial{Func(), width, height};
  Expr n_dir = select(luts.mode[level] < 2, 8, 4);
  Expr center = at(guide, x, y);
  Expr best_cost = 0x7fffffff, best = 0;
  for (int d = 0; d < 8; ++d) {
    Expr cost = 0;
    int taps = d < 4 ? 3 : 2;
    for (int i = 0; i < taps; ++i) {
      int index = d < 4 ? i : i + 2;
      Expr nx = x + kDirectionX[d * 10 + index];
      Expr ny = y + kDirectionY[d * 10 + index];
      Expr delta = (zero_at(guide, nx, ny) - center) >> 6;
      cost += select(inside(guide, nx, ny), delta * delta, 0);
    }
    Expr better = d < n_dir && cost < best_cost;
    best = select(better, d, best);
    best_cost = select(better, cost, best_cost);
  }
  initial.f(x, y) = cast<uint8_t>(select(at(activity, x, y) != 0, best + 1, 0));
  initial = bounded(initial);
  if (stages) {
    stages->push_back(initial.f);
  }

  Plane out{Func(), width, height};
  Expr enabled = level > 0 && luts.mode[level] == 0 && width >= 5 && height >= 5;
  std::array<Expr, 9> histogram;
  histogram.fill(0);
  for (int dy = -2; dy <= 2; ++dy) {
    for (int dx = -2; dx <= 2; ++dx) {
      Expr label = zero_at(initial, x + dx, y + dy);
      for (int d = 1; d <= 8; ++d) {
        histogram[d] += label == d;
      }
    }
  }
  Expr max_count = histogram[1], winner = 1;
  for (int d = 2; d <= 8; ++d) {
    winner = select(histogram[d] > max_count, d, winner);
    max_count = max(max_count, histogram[d]);
  }
  Expr center_label = at(initial, x, y);
  Expr center_count = lookup(histogram, center_label);
  Expr interior = x >= 2 && x < width - 2 && y >= 2 && y < height - 2;
  Expr majority = select(center_count < max_count, winner, center_label);
  out.f(x, y) = cast<uint8_t>(select(
      enabled && interior && at(activity, x, y) != 0, majority, center_label));
  return bounded(out);
}

inline Tuple upsample_plane(const Plane &next_original, const Plane &next_processed,
                            Expr x, Expr y) {
  Expr sx = x >> 1, sy = y >> 1;
  Expr horizontal_original = select(
      (x & 1) != 0 && sx + 1 < next_original.width,
      (clamped_at(next_original, sx, sy) +
       clamped_at(next_original, sx + 1, sy)) >>
          1,
      clamped_at(next_original, sx, sy));
  Expr horizontal_processed = select(
      (x & 1) != 0 && sx + 1 < next_processed.width,
      (clamped_at(next_processed, sx, sy) +
       clamped_at(next_processed, sx + 1, sy)) >>
          1,
      clamped_at(next_processed, sx, sy));
  Expr original = select(
      (y & 1) != 0 && sy + 1 < next_original.height,
      (horizontal_original +
       select((x & 1) != 0 && sx + 1 < next_original.width,
              (clamped_at(next_original, sx, sy + 1) +
               clamped_at(next_original, sx + 1, sy + 1)) >>
                  1,
              clamped_at(next_original, sx, sy + 1))) >>
          1,
      horizontal_original);
  Expr processed = select(
      (y & 1) != 0 && sy + 1 < next_processed.height,
      (horizontal_processed +
       select((x & 1) != 0 && sx + 1 < next_processed.width,
              (clamped_at(next_processed, sx, sy + 1) +
               clamped_at(next_processed, sx + 1, sy + 1)) >>
                  1,
              clamped_at(next_processed, sx, sy + 1))) >>
          1,
      horizontal_processed);
  return Tuple{original, processed};
}

inline Expr direction_h(Expr d, Expr q) {
  return select(q == 1, 0, select(q == 2, d >> 3,
                                  select(q == 3, d >> 2, select(q == 4, d >> 1, d))));
}

inline Expr direction_f(Expr d, Expr q) {
  return select(q == 1, d >> 3,
                select(q == 2, d >> 1, select(q == 3, d - (d >> 2), d)));
}

inline Expr upsample_luma_strength(Expr processed_y, int level,
                                   const LutSet &luts) {
  Expr strength = luts.strength[level];
  if (level > 1) {
    return strength;
  }
  Expr shift = max((1 - level) - (processed_y >> 11), 0);
  shift = select(processed_y < 0x800, 6 - level, shift);
  return strength >> shift;
}

inline Triple upsample(const Triple &current_original, const Triple &current,
                       const Triple &next_original, const Triple &next_processed,
                       const Masks &masks, int level, const LutSet &luts) {
  Var x, y;
  Triple out = current;
  out.y.f = Func();
  out.c1.f = Func();
  out.c2.f = Func();
  Tuple oy = upsample_plane(next_original.y, next_processed.y, x, y);
  Tuple oc1 = upsample_plane(next_original.c1, next_processed.c1, x, y);
  Tuple oc2 = upsample_plane(next_original.c2, next_processed.c2, x, y);
  Expr O[3] = {oy[0], oc1[0], oc2[0]};
  Expr P[3] = {oy[1], oc1[1], oc2[1]};
  Expr S[3] = {at(current_original.y, x, y), at(current_original.c1, x, y),
               at(current_original.c2, x, y)};
  Expr C[3] = {at(current.y, x, y), at(current.c1, x, y), at(current.c2, x, y)};
  Expr q0 = at(masks.m0, x, y) & 7;
  Expr q1 = at(masks.m1, x, y);
  Expr q2 = at(masks.m2, x, y);
  Expr D[3] = {direction_f(P[0] - C[0], q0), direction_h(P[1] - C[1], q1),
               direction_h(P[2] - C[2], q2)};
  if (level + 1 >= 2) {
    Expr limit = lookup(luts.chroma[level + 1], bin16(C[0]));
    D[1] = clamp(D[1], -limit, limit);
    D[2] = clamp(D[2], -limit, limit);
  }
  Expr sy = upsample_luma_strength(P[0], level, luts);
  Expr strength[3] = {sy, luts.chroma_strength, luts.chroma_strength};
  out.y.f(x, y) = cast<int16_t>(max(
      0, C[0] + D[0] + (((P[0] - (O[0] + D[0] + C[0])) + S[0]) *
                        (128 - strength[0]) >> 7)));
  out.c1.f(x, y) = cast<int16_t>(
      C[1] + D[1] + (((P[1] + S[1]) - (O[1] + C[1] + D[1])) *
                     (128 - strength[1]) >> 7));
  out.c2.f(x, y) = cast<int16_t>(
      C[2] + D[2] + (((P[2] + S[2]) - (O[2] + C[2] + D[2])) *
                     (128 - strength[2]) >> 7));
  return Triple{bounded(out.y), bounded(out.c1), bounded(out.c2)};
}

inline Func convert_to_rgb(Func source_rgb, const Triple &original,
                           const Triple &processed, const Plane &next_y,
                           Func skin_coverage) {
  Var x, y, c;
  Func out;
  Expr guide = half_guide(next_y, x, y);
  Expr amount = constants(kBlendLut, bin16(guide));
  Expr O[3] = {at(original.y, x, y), at(original.c1, x, y),
               at(original.c2, x, y)};
  Expr P[3] = {at(processed.y, x, y), at(processed.c1, x, y),
               at(processed.c2, x, y)};
  Expr V[3];
  for (int i = 0; i < 3; ++i) {
    V[i] = select(amount != 0x80, O[i] + ((P[i] - O[i]) * amount >> 7), P[i]);
  }
  Expr t = 0x5f6 * V[0];
  Expr value = select(c == 0, round17(t + 0x82c * V[1]),
                      select(c == 1, round17(t - 0x42a * V[1] - 0x204 * V[2]),
                             round17(t + 0xa54 * V[2])));
  value = clamp255(value);
  // Coverage is an integration boundary, not a PortraitureCPU formula. Full
  // coverage preserves the recovered byte-exact output conversion.
  Expr coverage = clamp(cast<float>(skin_coverage(x, y)), 0.0f, 1.0f);
  Expr source = cast<int32_t>(source_rgb(x, y, min(c, 2)));
  Expr covered = cast<int32_t>(round(source + (value - source) * coverage));
  out(x, y, c) = cast<uint8_t>(clamp255(covered));
  return out;
}

} // namespace detail

inline Result process(Func source_rgb, Expr width, Expr height, Expr u0, Expr u1,
                      Expr u2, Expr lut_scale, Expr class_override,
                      Func skin_coverage) {
  using namespace detail;
  LutSet luts = make_luts(width, height, u0, u1, u2, lut_scale, class_override);
  std::vector<Func> stages;
  auto append_triple = [&](Triple triple) {
    bind_stage(triple.y);
    bind_stage(triple.c1);
    bind_stage(triple.c2);
    stages.push_back(triple.y.f);
    stages.push_back(triple.c1.f);
    stages.push_back(triple.c2.f);
  };
  auto append_masks = [&](Masks mask) {
    bind_stage(mask.m0);
    bind_stage(mask.m1);
    bind_stage(mask.m2);
    stages.push_back(mask.m0.f);
    stages.push_back(mask.m1.f);
    stages.push_back(mask.m2.f);
  };

  std::array<Triple, 5> original;
  original[0] = build_color(source_rgb, width, height);
  append_triple(original[0]);
  for (int level = 1; level < 5; ++level) {
    original[level] = Triple{downsample(original[level - 1].y),
                             downsample(original[level - 1].c1),
                             downsample(original[level - 1].c2)};
    append_triple(original[level]);
  }

  std::array<Masks, 5> masks;
  for (int level = 1; level < 5; ++level) {
    masks[level] = prepare_masks(
        original[level], original[level == 4 ? level : level + 1], level, luts,
        &stages);
    if (level == 1) {
      stages.push_back(masks[level].m0.f);
    }
    stages.push_back(masks[level].m1.f);
    stages.push_back(masks[level].m2.f);
  }
  masks[0] = Masks{Plane{Func(), width, height}, Plane{Func(), width, height},
                   Plane{Func(), width, height}};
  Var x, y;
  masks[0].m0.f(x, y) = cast<uint8_t>(0);
  masks[0].m1.f(x, y) = cast<uint8_t>(0);
  masks[0].m2.f(x, y) = cast<uint8_t>(0);
  append_masks(masks[0]);

  Triple processed;
  processed.y = cal_top_luma(original[4].y, 4, luts);
  bind_stage(processed.y);
  stages.push_back(processed.y.f);
  Triple top_chroma = cal_top_chroma(original[4], 4, luts);
  processed.c1 = top_chroma.c1;
  processed.c2 = top_chroma.c2;
  bind_stage(processed.c1);
  bind_stage(processed.c2);
  stages.push_back(processed.c1.f);
  stages.push_back(processed.c2.f);
  Triple first_top = processed;
  Plane direction4 = build_direction(processed.y, masks[4].m0, 4, luts, &stages);
  bind_stage(direction4);
  stages.push_back(direction4.f);
  processed.y = cal_dir_luma(original[4].y, direction4, masks[4].m0,
                             original[4].y, 4, false, luts, &first_top.y);
  bind_stage(processed.y);
  stages.push_back(processed.y.f);
  Triple directed4 = cal_dir_chroma(original[4], original[4].y, direction4,
                                    masks[4], 4, false, luts, &first_top);
  processed.c1 = directed4.c1;
  processed.c2 = directed4.c2;
  bind_stage(processed.c1);
  bind_stage(processed.c2);
  stages.push_back(processed.c1.f);
  stages.push_back(processed.c2.f);

  for (int level = 3; level >= 0; --level) {
    Triple current = original[level];
    if (level >= 2) {
      Plane direction =
          build_direction(current.y, masks[level].m0, level, luts, &stages);
      bind_stage(direction);
      stages.push_back(direction.f);
      current.y = cal_dir_luma(original[level].y, direction, masks[level].m0,
                               original[level + 1].y, level, true, luts,
                               &original[level].y);
      Triple directed = cal_dir_chroma(original[level], original[level + 1].y,
                                       direction, masks[level], level, true, luts,
                                       &original[level]);
      current.c1 = directed.c1;
      current.c2 = directed.c2;
      append_triple(current);
    }
    processed = upsample(original[level], current, original[level + 1], processed,
                         masks[level], level, luts);
    append_triple(processed);
  }
  Func rgb = convert_to_rgb(source_rgb, original[0], processed, original[1].y,
                            skin_coverage);
  return Result{processed.y, processed.c1, processed.c2, rgb, stages};
}

} // namespace pixelmaster::graph::portraiture_cpu
