#pragma once

// Exact fixed-point 5-level directional skin smoothing (moisturizing beauty stage)
// matching the portraiture_cpu.h reference specification with preset [0, 0, 0, 20, 3],
// plus optional area-preserving micro-pore sharpness pass when clarity is also active.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

namespace pixelmaster::runtime::portraiture_water {

namespace detail {

inline int32_t low16(int32_t v) { return static_cast<int32_t>(static_cast<int16_t>(v)); }
inline int32_t low8(int32_t v) { return static_cast<int32_t>(static_cast<uint8_t>(v)); }
inline int32_t bin16(int32_t v) { return static_cast<int32_t>(static_cast<uint16_t>(v)) >> 11; }
inline int32_t round_q(int32_t q) { return (q >> 2) + (((~q) & 3) == 0 ? 1 : 0); }
inline int32_t avg_q(int32_t sum, int32_t count) { return round_q((sum << 2) / count); }
inline int32_t round17(int32_t v) { return (v >> 17) + ((v >> 16) & 1); }
inline int32_t clamp255(int32_t v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }

constexpr int32_t kBlendLut[11] = {64, 80, 96, 112, 128, 128, 128, 128, 128, 128, 128};
constexpr int32_t kBaseLut[11] = {128, 144, 160, 192, 192, 192, 192, 192, 192, 160, 144};
constexpr int32_t kLateChromaWeight[11] = {704, 704, 640, 640, 576, 576, 512, 512, 448, 448, 384};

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

constexpr int32_t kGetInitY[8] = {-2, 2, 2, -2, 3, -3, 0, 0};
constexpr int32_t kGetInitX[8] = {-2, 2, -2, 2, 0, 0, 3, -3};

constexpr int32_t kChromaY[16] = {-1, 1, 1, -1, 0, 0, -1, 1,
                                  -1, 0, 0, -1, -1, 1, 1, -1};
constexpr int32_t kChromaX[16] = {-1, 1, -1, 1, -1, 1, 0, 0,
                                  -1, 1, -1, 1, -1, 0, -1, 0};

struct LutSet {
  int32_t strength[7];
  int32_t mode[7];
  int32_t chroma_strength;
  int32_t luma[7][11];
  int32_t chroma[7][11];
};

inline LutSet make_luts(int32_t width, int32_t height, int32_t u0, int32_t u1,
                        int32_t u2, int32_t lut_scale, int32_t class_override) {
  LutSet out{};
  int32_t s0 = static_cast<int32_t>((static_cast<float>(u0 + 20) * 0.625f + 10.0f) * 3.2f);
  int32_t s1 = static_cast<int32_t>((static_cast<float>(u1 + 20) * 0.625f + 15.0f) * 3.2f);
  int32_t s2 = static_cast<int32_t>((static_cast<float>(u2 + 20) * 0.5f + 20.0f) * 3.2f);
  int32_t largest = std::max(width, height);
  int32_t cls = class_override != 0 ? class_override : (largest < 1500 ? 1 : (largest < 4200 ? 2 : 3));
  for (int level = 0; level < 7; ++level) {
    int32_t c1 = 0, c2 = 0, c3 = 0;
    if (level == 0) {
      c1 = s0 / 2; c2 = 0; c3 = 0;
    } else if (level == 1) {
      c1 = s1; c2 = s0; c3 = s0 / 2;
    } else if (level == 2) {
      c1 = s2; c2 = s1; c3 = s0;
    } else if (level == 3) {
      c1 = s2 / 2; c2 = s2; c3 = s1;
    } else if (level == 6) {
      c1 = 0; c2 = s2 / 2; c3 = s2;
    } else {
      c1 = 0; c2 = s2; c3 = s2;
    }
    out.strength[level] = cls == 1 ? c1 : (cls == 2 ? c2 : c3);
  }
  out.chroma_strength = std::min(128, (((u0 + u1 + u2) / 3) * 128 + 2560) / 40);
  for (int level = 0; level < 7; ++level) {
    int32_t s = out.strength[level];
    int32_t adjusted = 100 + ((s - (s >= 64 ? 64 : 61)) >> 2);
    int32_t q = adjusted * lut_scale * 5 / 100;
    int32_t sum = 0;
    for (int b = 0; b < 11; ++b) {
      int32_t base = kBaseLut[b] >> level;
      out.luma[level][b] = (base * q / 100) * 64;
      int32_t t = ((base >> 2) * q) / 100;
      out.chroma[level][b] = level < 3 ? t * 64 : ((kLateChromaWeight[b] * t / 11) * 9) / 10;
      sum += out.luma[level][b];
    }
    int32_t metric = (level + 1) * (sum / 11);
    out.mode[level] = metric < 1096 ? 2 : (metric < 1461 ? (s <= 64 ? 2 : 1) : (s > 76 ? 0 : (s <= 64 ? 2 : 1)));
  }
  return out;
}

template <typename T>
struct Plane {
  int w = 0;
  int h = 0;
  std::vector<T> data;
  Plane() = default;
  Plane(int width, int height) : w(width), h(height), data(static_cast<size_t>(width) * height, T(0)) {}
  inline T &operator()(int x, int y) { return data[static_cast<size_t>(y) * w + x]; }
  inline T operator()(int x, int y) const { return data[static_cast<size_t>(y) * w + x]; }
  inline int32_t clamped(int x, int y) const {
    x = x < 0 ? 0 : (x >= w ? w - 1 : x);
    y = y < 0 ? 0 : (y >= h ? h - 1 : y);
    return static_cast<int32_t>(data[static_cast<size_t>(y) * w + x]);
  }
  inline int32_t zero_at(int x, int y) const {
    if (x < 0 || x >= w || y < 0 || y >= h) return 0;
    return static_cast<int32_t>(data[static_cast<size_t>(y) * w + x]);
  }
  inline int32_t linear_at(int x, int y) const {
    int row = y + (x >= w ? 1 : 0);
    int col = x < 0 ? 0 : (x >= w ? 0 : x);
    if (row >= h) return static_cast<int32_t>(data[static_cast<size_t>(h - 1) * w + (w - 1)]);
    return clamped(col, row);
  }
};

struct Triple {
  Plane<int16_t> y, c1, c2;
};

struct Masks {
  Plane<uint8_t> m0, m1, m2;
};

template <typename Fn>
inline void parallel_rows(int height, Fn &&fn) {
  const int n_threads = std::min<int>(height >= 64 ? 8 : 1, std::max<int>(1, static_cast<int>(std::thread::hardware_concurrency())));
  if (n_threads <= 1 || height < 64) {
    fn(0, height);
    return;
  }
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(n_threads));
  for (int t = 0; t < n_threads; ++t) {
    int y0 = (height * t) / n_threads;
    int y1 = (height * (t + 1)) / n_threads;
    workers.emplace_back([&, y0, y1]() { fn(y0, y1); });
  }
  for (auto &w : workers) w.join();
}

inline int32_t lookup11(const int32_t table[11], int32_t idx) {
  return table[idx < 0 ? 0 : (idx > 10 ? 10 : idx)];
}

inline Plane<int16_t> downsample(const Plane<int16_t> &src) {
  int nw = (src.w + 1) / 2;
  int nh = (src.h + 1) / 2;
  Plane<int16_t> out(nw, nh);
  parallel_rows(nh, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      int Y = 2 * y;
      for (int x = 0; x < nw; ++x) {
        int X = 2 * x;
        int32_t val = 0;
        if (y == 0) {
          if (x == 0) {
            int32_t s = src.linear_at(0, 0) + src.linear_at(1, 0) + src.linear_at(0, 1) + src.linear_at(1, 1);
            val = round_q(s);
          } else {
            int32_t s = 0;
            for (int dy = 0; dy <= 1; ++dy)
              for (int dx = -1; dx <= 1; ++dx) s += src.linear_at(X + dx, dy);
            val = round_q(1020 * s / 1530);
          }
        } else if (x == 0) {
          int32_t s = 0;
          for (int dy = -1; dy <= 1; ++dy)
            for (int dx = 0; dx <= 1; ++dx) s += src.linear_at(dx, Y + dy);
          val = round_q(1020 * s / 1530);
        } else {
          int32_t s = 0;
          for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) s += src.linear_at(X + dx, Y + dy);
          val = round_q(1020 * s / 2295);
        }
        out(x, y) = static_cast<int16_t>(val);
      }
    }
  });
  return out;
}

inline int32_t initial_code(int32_t center, int32_t neighbor, int32_t threshold,
                            int low_shift, int high_shift, bool valid) {
  if (!valid) return 0;
  int32_t z = threshold - std::abs(center - neighbor);
  if (z < (threshold >> low_shift)) return 3;
  if (z < (threshold >> high_shift)) return 4;
  return 0;
}

inline Masks get_init(const Triple &cur, const Triple &nxt, int level, bool deepest, const LutSet &luts) {
  int w = cur.y.w, h = cur.y.h;
  Masks out{Plane<uint8_t>(w, h), Plane<uint8_t>(w, h), Plane<uint8_t>(w, h)};
  const Plane<int16_t> &guide_src = deepest ? cur.y : nxt.y;
  const Plane<int16_t> &gc1_src = deepest ? cur.c1 : nxt.c1;
  const Plane<int16_t> &gc2_src = deepest ? cur.c2 : nxt.c2;
  parallel_rows(h, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      int gy = deepest ? y : (y >> 1);
      for (int x = 0; x < w; ++x) {
        int gx = deepest ? x : (x & ~1);
        int32_t g = guide_src.clamped(gx, gy);
        int32_t b = bin16(g);
        int32_t t0 = lookup11(luts.luma[level], b);
        if (!deepest && b <= 9) {
          int32_t f = g & 0x7ff;
          t0 = (f * lookup11(luts.luma[level], b + 1) + (2048 - f) * lookup11(luts.luma[level], b)) >> 11;
        }
        if (level == 1 && g < 0x800) t0 >>= 4;
        int32_t t1 = lookup11(luts.chroma[level], b);
        if (level > 1) {
          int32_t c2v = gc2_src.clamped(gx, gy);
          if (c2v > 0) {
            int32_t texture = std::max(0, c2v - std::abs(gc1_src.clamped(gx, gy)));
            int32_t scale = level < 4 ? 16 * level : 64;
            t1 -= ((std::abs(b - 5) + 6) * scale * texture) >> (level + 7);
          }
        }
        int32_t cy = cur.y(x, y), cc1 = cur.c1(x, y), cc2 = cur.c2(x, y);
        int32_t m0 = 0, m1 = 0, m2 = 0;
        for (int i = 0; i < 8; ++i) {
          int nx = x + kGetInitX[i], ny = y + kGetInitY[i];
          bool valid = nx >= 0 && nx < w && ny >= 0 && ny < h;
          int32_t nyv = valid ? cur.y(nx, ny) : 0;
          int32_t nc1 = valid ? cur.c1(nx, ny) : 0;
          int32_t nc2 = valid ? cur.c2(nx, ny) : 0;
          if (!m0) m0 = initial_code(cy, nyv, t0, 3, 2, valid);
          if (!m1) m1 = initial_code(cc1, nc1, t1, 10, 8, valid);
          if (!m2) m2 = initial_code(cc2, nc2, t1, 10, 8, valid);
        }
        out.m0(x, y) = static_cast<uint8_t>(m0);
        out.m1(x, y) = static_cast<uint8_t>(m1);
        out.m2(x, y) = static_cast<uint8_t>(m2);
      }
    }
  });
  return out;
}

inline Plane<uint8_t> refine(const Plane<uint8_t> &src, int radius, int threshold, int K) {
  int w = src.w, h = src.h;
  Plane<uint8_t> out(w, h);
  parallel_rows(h, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      bool y_in = y >= 2 && y < h - 2;
      for (int x = 0; x < w; ++x) {
        int32_t center = src(x, y);
        if (!y_in || x < 2 || x >= w - 2 || center == 0) {
          out(x, y) = static_cast<uint8_t>(center);
          continue;
        }
        int count = 0;
        for (int dy = -radius; dy <= radius; ++dy)
          for (int dx = -radius; dx <= radius; ++dx)
            if (src.zero_at(x + dx, y + dy) > threshold) ++count;
        out(x, y) = static_cast<uint8_t>(count > K ? low8(center - 2) : 0);
      }
    }
  });
  return out;
}

inline Plane<uint8_t> remove_noise(const Plane<uint8_t> &src, int radius) {
  int w = src.w, h = src.h;
  Plane<uint8_t> out(w, h);
  parallel_rows(h, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      for (int x = 0; x < w; ++x) {
        uint8_t center = src(x, y);
        if (center == 0) {
          out(x, y) = 0;
          continue;
        }
        uint8_t res = center;
        for (int r = 2; r < radius; ++r) {
          int nz = 0;
          for (int dy = -r; dy <= r; ++dy) {
            for (int dx = -r; dx <= r; ++dx) {
              if (dx == r || dx == -r || dy == r || dy == -r) {
                if (src.zero_at(x + dx, y + dy) != 0) ++nz;
              }
            }
          }
          if (nz == 0) res = 0;
        }
        out(x, y) = res;
      }
    }
  });
  return out;
}

inline Masks prepare_masks(const Triple &cur, const Triple &nxt, int level, const LutSet &luts) {
  Masks init = get_init(cur, nxt, level, level == 4, luts);
  Masks ref{refine(init.m0, 2, 1, 2), refine(init.m1, 1, 0, 1), refine(init.m2, 1, 0, 1)};
  if (level == 1) ref.m0 = remove_noise(ref.m0, 4);
  ref.m1 = remove_noise(ref.m1, 8 - level);
  ref.m2 = remove_noise(ref.m2, 8 - level);
  return ref;
}

inline int32_t apply_luma_strength(int32_t center, int32_t mean, int level, const LutSet &luts) {
  if (level != 6) return mean;
  int32_t delta = (mean - center) * luts.strength[level];
  return low16(center + static_cast<int32_t>(static_cast<uint32_t>(delta) >> 7));
}

inline Plane<int16_t> cal_top_luma(const Plane<int16_t> &src, int level, const LutSet &luts) {
  int w = src.w, h = src.h;
  Plane<int16_t> out(w, h);
  parallel_rows(h, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      for (int x = 0; x < w; ++x) {
        int32_t center = src(x, y);
        int32_t q = lookup11(luts.luma[level], bin16(center));
        int32_t w0 = q >> 6;
        int32_t cutoff = level == 0 ? (q >> 9) : (q >> 8);
        int32_t weight = w0, sum = center * w0;
        bool active = true;
        for (int i = 0; i < 10 && active; ++i) {
          int nx = x, ny = y;
          bool valid = false;
          for (int d = 0; d < 4; ++d) {
            int tx = x + kDirectionX[d * 10 + i], ty = y + kDirectionY[d * 10 + i];
            if (tx >= 0 && tx < w && ty >= 0 && ty < h) {
              nx = tx; ny = ty; valid = true; break;
            }
          }
          if (!valid) continue;
          int32_t n = src(nx, ny);
          int32_t wt = w0 - (std::abs(n - center) >> 6);
          if (wt >= cutoff) {
            weight += wt;
            sum += n * wt;
          } else {
            active = false;
          }
        }
        int32_t mean = weight != 0 ? avg_q(sum, weight) : center;
        out(x, y) = static_cast<int16_t>(apply_luma_strength(center, mean, level, luts));
      }
    }
  });
  return out;
}

inline Plane<uint8_t> build_direction(const Plane<int16_t> &guide, const Plane<uint8_t> &act,
                                      int level, const LutSet &luts) {
  int w = guide.w, h = guide.h;
  Plane<uint8_t> init(w, h);
  int n_dir = luts.mode[level] < 2 ? 8 : 4;
  parallel_rows(h, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      for (int x = 0; x < w; ++x) {
        if (act(x, y) == 0) { init(x, y) = 0; continue; }
        int32_t center = guide(x, y);
        int32_t best_cost = 0x7fffffff, best = 0;
        for (int d = 0; d < n_dir; ++d) {
          int32_t cost = 0;
          int taps = d < 4 ? 3 : 2;
          for (int i = 0; i < taps; ++i) {
            int idx = d < 4 ? i : i + 2;
            int nx = x + kDirectionX[d * 10 + idx], ny = y + kDirectionY[d * 10 + idx];
            if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
              int32_t delta = (guide(nx, ny) - center) >> 6;
              cost += delta * delta;
            }
          }
          if (cost < best_cost) { best_cost = cost; best = d; }
        }
        init(x, y) = static_cast<uint8_t>(best + 1);
      }
    }
  });
  bool enabled = level > 0 && luts.mode[level] == 0 && w >= 5 && h >= 5;
  if (!enabled) return init;
  Plane<uint8_t> out(w, h);
  parallel_rows(h, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      bool y_in = y >= 2 && y < h - 2;
      for (int x = 0; x < w; ++x) {
        uint8_t cl = init(x, y);
        if (!y_in || x < 2 || x >= w - 2 || act(x, y) == 0) {
          out(x, y) = cl;
          continue;
        }
        int hist[9] = {};
        for (int dy = -2; dy <= 2; ++dy)
          for (int dx = -2; dx <= 2; ++dx)
            ++hist[init(x + dx, y + dy)];
        int max_c = hist[1], winner = 1;
        for (int d = 2; d <= 8; ++d) {
          if (hist[d] > max_c) { max_c = hist[d]; winner = d; }
        }
        out(x, y) = static_cast<uint8_t>(hist[cl] < max_c ? winner : cl);
      }
    }
  });
  return out;
}

inline Plane<int16_t> cal_dir_luma(const Plane<int16_t> &src, const Plane<uint8_t> &dir,
                                   const Plane<uint8_t> &act, const Plane<int16_t> &next_y,
                                   int level, bool non_top, const LutSet &luts,
                                   const Plane<int16_t> &fallback) {
  int w = src.w, h = src.h;
  Plane<int16_t> out(w, h);
  int32_t mode = luts.mode[level];
  int32_t base = mode == 2 ? (2 - (level == 0 ? 1 : 0)) : (mode == 1 ? (2 + (level == 0 ? 1 : 0)) : 5);
  parallel_rows(h, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      for (int x = 0; x < w; ++x) {
        int32_t m = act(x, y) & 0xf;
        if (m == 0) {
          out(x, y) = fallback(x, y);
          continue;
        }
        int32_t center = src(x, y);
        int32_t guide = non_top ? next_y.clamped(x & ~1, y >> 1) : center;
        int32_t q = lookup11(luts.luma[level], bin16(guide));
        int32_t w0 = q >> 6;
        int32_t cutoff = level == 0 ? (q >> 9) : (q >> 8);
        int count = std::min(10, (m == 3) ? base + 3 : base + 5);
        int d = std::clamp<int>(dir(x, y) & 0xf, 1, 8) - 1;
        int32_t weight = w0, sum = center * w0;
        for (int i = 0; i < count; ++i) {
          int nx = x + kDirectionX[d * 10 + i], ny = y + kDirectionY[d * 10 + i];
          if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
          int32_t n = src(nx, ny);
          int32_t wt = w0 - (std::abs(n - center) >> 6);
          if (wt >= cutoff) {
            weight += wt;
            sum += n * wt;
          } else {
            break;
          }
        }
        int32_t mean = weight != 0 ? avg_q(sum, weight) : center;
        out(x, y) = static_cast<int16_t>(apply_luma_strength(center, mean, level, luts));
      }
    }
  });
  return out;
}

inline int32_t chroma_pixel(int32_t guide, const Plane<int16_t> &src,
                            const Plane<uint8_t> *dir, const Plane<uint8_t> *act,
                            const Plane<uint8_t> *pmask, int level,
                            const LutSet &luts, int x, int y,
                            const Plane<int16_t> *fallback) {
  int32_t center = src(x, y);
  int32_t prev = fallback ? (*fallback)(x, y) : center;
  if (pmask && (((*pmask)(x, y) & 1) == 0)) return prev;
  int32_t q = lookup11(luts.chroma[level], bin16(guide));
  int start = 0, end = 4;
  int32_t cutoff = q >> 3;
  if (dir) {
    uint8_t m0 = (*act)(x, y);
    uint8_t raw = (*dir)(x, y);
    int code = raw & 0xf;
    bool special = level > 0 && luts.mode[level] == 0 && m0 != 0;
    if (special) {
      if ((raw & 0x10) != 0) return prev;
      start = code - 1;
      end = code;
    }
    cutoff = q >> 1;
  }
  int32_t sum = center, count = 1;
  for (int pair = std::max(0, start); pair < std::min(8, end); ++pair) {
    bool stop = false;
    for (int tap = 0; tap < 2; ++tap) {
      int i = pair * 2 + tap;
      int32_t n = src.clamped(x + kChromaX[i], y + kChromaY[i]);
      int32_t wt = q - (std::abs(n - center) >> 6);
      if (wt > 0) {
        sum += n;
        ++count;
      }
      if (!(wt >= cutoff && wt > 0)) {
        stop = true;
        break;
      }
    }
    if (stop) break;
  }
  return count >= 2 ? avg_q(sum, count) : prev;
}

inline void cal_top_chroma(const Triple &src, int level, const LutSet &luts,
                           Plane<int16_t> &out_c1, Plane<int16_t> &out_c2) {
  int w = src.y.w, h = src.y.h;
  out_c1 = Plane<int16_t>(w, h);
  out_c2 = Plane<int16_t>(w, h);
  parallel_rows(h, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      for (int x = 0; x < w; ++x) {
        int32_t g = src.y(x, y);
        out_c1(x, y) = static_cast<int16_t>(chroma_pixel(g, src.c1, nullptr, nullptr, nullptr, level, luts, x, y, nullptr));
        out_c2(x, y) = static_cast<int16_t>(chroma_pixel(g, src.c2, nullptr, nullptr, nullptr, level, luts, x, y, nullptr));
      }
    }
  });
}

inline void cal_dir_chroma(const Triple &src, const Plane<int16_t> &next_y,
                           const Plane<uint8_t> &dir, const Masks &masks,
                           int level, bool non_top, const LutSet &luts,
                           const Triple &fallback,
                           Plane<int16_t> &out_c1, Plane<int16_t> &out_c2) {
  int w = src.y.w, h = src.y.h;
  out_c1 = Plane<int16_t>(w, h);
  out_c2 = Plane<int16_t>(w, h);
  parallel_rows(h, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      for (int x = 0; x < w; ++x) {
        int32_t g = non_top ? next_y.clamped(x & ~1, y >> 1) : src.y(x, y);
        out_c1(x, y) = static_cast<int16_t>(chroma_pixel(g, src.c1, &dir, &masks.m0, &masks.m1, level, luts, x, y, &fallback.c1));
        out_c2(x, y) = static_cast<int16_t>(chroma_pixel(g, src.c2, &dir, &masks.m0, &masks.m2, level, luts, x, y, &fallback.c2));
      }
    }
  });
}

inline std::pair<int32_t, int32_t> upsample_sample(const Plane<int16_t> &no,
                                                   const Plane<int16_t> &np,
                                                   int x, int y) {
  int sx = x >> 1, sy = y >> 1;
  bool ox = (x & 1) != 0 && sx + 1 < no.w;
  bool oy = (y & 1) != 0 && sy + 1 < no.h;
  int32_t ho = ox ? ((no.clamped(sx, sy) + no.clamped(sx + 1, sy)) >> 1) : no.clamped(sx, sy);
  int32_t hp = ox ? ((np.clamped(sx, sy) + np.clamped(sx + 1, sy)) >> 1) : np.clamped(sx, sy);
  if (!oy) return {ho, hp};
  int32_t bo = ox ? ((no.clamped(sx, sy + 1) + no.clamped(sx + 1, sy + 1)) >> 1) : no.clamped(sx, sy + 1);
  int32_t bp = ox ? ((np.clamped(sx, sy + 1) + np.clamped(sx + 1, sy + 1)) >> 1) : np.clamped(sx, sy + 1);
  return {(ho + bo) >> 1, (hp + bp) >> 1};
}

inline int32_t dir_h(int32_t d, int32_t q) {
  if (q == 1) return 0;
  if (q == 2) return d >> 3;
  if (q == 3) return d >> 2;
  if (q == 4) return d >> 1;
  return d;
}

inline int32_t dir_f(int32_t d, int32_t q) {
  if (q == 1) return d >> 3;
  if (q == 2) return d >> 1;
  if (q == 3) return d - (d >> 2);
  return d;
}

inline Triple upsample(const Triple &cur_orig, const Triple &cur,
                       const Triple &nxt_orig, const Triple &nxt_proc,
                       const Masks &masks, int level, const LutSet &luts) {
  int w = cur.y.w, h = cur.y.h;
  Triple out{Plane<int16_t>(w, h), Plane<int16_t>(w, h), Plane<int16_t>(w, h)};
  parallel_rows(h, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      for (int x = 0; x < w; ++x) {
        auto [o0, p0] = upsample_sample(nxt_orig.y, nxt_proc.y, x, y);
        auto [o1, p1] = upsample_sample(nxt_orig.c1, nxt_proc.c1, x, y);
        auto [o2, p2] = upsample_sample(nxt_orig.c2, nxt_proc.c2, x, y);
        int32_t s0 = cur_orig.y(x, y), s1 = cur_orig.c1(x, y), s2 = cur_orig.c2(x, y);
        int32_t c0 = cur.y(x, y), c1 = cur.c1(x, y), c2 = cur.c2(x, y);
        int32_t q0 = masks.m0(x, y) & 7;
        int32_t q1 = masks.m1(x, y);
        int32_t q2 = masks.m2(x, y);
        int32_t d0 = dir_f(p0 - c0, q0);
        int32_t d1 = dir_h(p1 - c1, q1);
        int32_t d2 = dir_h(p2 - c2, q2);
        if (level + 1 >= 2) {
          int32_t lim = lookup11(luts.chroma[level + 1], bin16(c0));
          d1 = std::clamp(d1, -lim, lim);
          d2 = std::clamp(d2, -lim, lim);
        }
        int32_t sy = luts.strength[level];
        if (level <= 1) {
          int32_t shift = p0 < 0x800 ? (6 - level) : std::max((1 - level) - (p0 >> 11), 0);
          sy >>= shift;
        }
        int32_t sc = luts.chroma_strength;
        out.y(x, y) = static_cast<int16_t>(std::max(0, c0 + d0 + (((p0 - (o0 + d0 + c0)) + s0) * (128 - sy) >> 7)));
        out.c1(x, y) = static_cast<int16_t>(c1 + d1 + (((p1 + s1) - (o1 + c1 + d1)) * (128 - sc) >> 7));
        out.c2(x, y) = static_cast<int16_t>(c2 + d2 + (((p2 + s2) - (o2 + c2 + d2)) * (128 - sc) >> 7));
      }
    }
  });
  return out;
}

} // namespace detail

// Apply exact 5-level directional smooth ([0,0,0,20,3]) to interleaved RGB8 buffer in-place,
// blended with face_moist_deg (face skin) and body_moist_deg (body skin).
// If clarity_deg != 0, applies exact area-preserving micro-pore sharpness (R=0.73, factor=4.68,
// threshold=0.0025) immediately afterward so moisturize -> clarity stage order is exact.
inline void apply_in_place(uint8_t *rgb, int width, int height,
                           const uint8_t *face_mask_rgba, int mask_w, int mask_h,
                           float face_moist_deg, float body_moist_deg,
                           float clarity_deg) {
  using namespace detail;
  if (width <= 0 || height <= 0 || rgb == nullptr) return;
  const float f_deg = std::clamp(face_moist_deg, 0.0f, 1.0f);
  const float b_deg = std::clamp(body_moist_deg, 0.0f, 1.0f);
  if (f_deg <= 0.0001f && b_deg <= 0.0001f) return;

  // Pad to multiple of 64 (replicate edge) matching native pyramid geometry.
  const int pW = ((width + 63) / 64) * 64;
  const int pH = ((height + 63) / 64) * 64;
  const LutSet luts = make_luts(pW, pH, 0, 0, 0, 20, 3);

  std::array<Triple, 5> orig;
  orig[0].y = Plane<int16_t>(pW, pH);
  orig[0].c1 = Plane<int16_t>(pW, pH);
  orig[0].c2 = Plane<int16_t>(pW, pH);
  parallel_rows(pH, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      int sy = std::min(y, height - 1);
      const uint8_t *row = rgb + static_cast<size_t>(sy) * width * 3;
      for (int x = 0; x < pW; ++x) {
        int sx = std::min(x, width - 1);
        int32_t r = row[sx * 3 + 0];
        int32_t g = row[sx * 3 + 1];
        int32_t b = row[sx * 3 + 2];
        orig[0].y(x, y) = static_cast<int16_t>((0x66d * r + 0xc9a * g + 0x273 * b) >> 6);
        orig[0].c1(x, y) = static_cast<int16_t>((0xafa * r - 0x933 * g - 0x1c6 * b) >> 6);
        orig[0].c2(x, y) = static_cast<int16_t>((-0x3b3 * r - 0x746 * g + 0xafa * b) >> 6);
      }
    }
  });
  for (int lv = 1; lv < 5; ++lv) {
    orig[lv].y = downsample(orig[lv - 1].y);
    orig[lv].c1 = downsample(orig[lv - 1].c1);
    orig[lv].c2 = downsample(orig[lv - 1].c2);
  }

  std::array<Masks, 5> masks;
  for (int lv = 1; lv < 5; ++lv) {
    masks[lv] = prepare_masks(orig[lv], orig[lv == 4 ? lv : lv + 1], lv, luts);
  }
  masks[0] = Masks{Plane<uint8_t>(pW, pH), Plane<uint8_t>(pW, pH), Plane<uint8_t>(pW, pH)};

  Triple proc;
  proc.y = cal_top_luma(orig[4].y, 4, luts);
  cal_top_chroma(orig[4], 4, luts, proc.c1, proc.c2);
  Triple first_top = proc;
  Plane<uint8_t> dir4 = build_direction(proc.y, masks[4].m0, 4, luts);
  proc.y = cal_dir_luma(orig[4].y, dir4, masks[4].m0, orig[4].y, 4, false, luts, first_top.y);
  cal_dir_chroma(orig[4], orig[4].y, dir4, masks[4], 4, false, luts, first_top, proc.c1, proc.c2);

  for (int lv = 3; lv >= 0; --lv) {
    Triple cur = orig[lv];
    if (lv >= 2) {
      Plane<uint8_t> dir = build_direction(cur.y, masks[lv].m0, lv, luts);
      cur.y = cal_dir_luma(orig[lv].y, dir, masks[lv].m0, orig[lv + 1].y, lv, true, luts, orig[lv].y);
      cal_dir_chroma(orig[lv], orig[lv + 1].y, dir, masks[lv], lv, true, luts, orig[lv], cur.c1, cur.c2);
    }
    proc = upsample(orig[lv], cur, orig[lv + 1], proc, masks[lv], lv, luts);
  }

  // Sample mask helper (bilinear on face_mask_rgba: [face_skin, protection, body_skin, pouch])
  auto sample_mask = [&](int x, int y, float &out_face, float &out_body) {
    if (!face_mask_rgba || mask_w <= 0 || mask_h <= 0) {
      out_face = 0.0f; out_body = 0.0f; return;
    }
    float fx = (static_cast<float>(x) + 0.5f) * static_cast<float>(mask_w) / static_cast<float>(width) - 0.5f;
    float fy = (static_cast<float>(y) + 0.5f) * static_cast<float>(mask_h) / static_cast<float>(height) - 0.5f;
    int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, mask_w - 1);
    int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, mask_h - 1);
    int x1 = std::min(x0 + 1, mask_w - 1);
    int y1 = std::min(y0 + 1, mask_h - 1);
    float tx = std::clamp(fx - std::floor(fx), 0.0f, 1.0f);
    float ty = std::clamp(fy - std::floor(fy), 0.0f, 1.0f);
    auto at = [&](int ch) {
      const uint8_t *p00 = face_mask_rgba + (static_cast<size_t>(y0) * mask_w + x0) * 4;
      const uint8_t *p10 = face_mask_rgba + (static_cast<size_t>(y0) * mask_w + x1) * 4;
      const uint8_t *p01 = face_mask_rgba + (static_cast<size_t>(y1) * mask_w + x0) * 4;
      const uint8_t *p11 = face_mask_rgba + (static_cast<size_t>(y1) * mask_w + x1) * 4;
      float top = p00[ch] * (1.0f - tx) + p10[ch] * tx;
      float bot = p01[ch] * (1.0f - tx) + p11[ch] * tx;
      return (top * (1.0f - ty) + bot * ty) * (1.0f / 255.0f);
    };
    float prot = at(1);
    out_face = at(0) * (1.0f - prot);
    out_body = at(2) * (1.0f - prot);
  };

  parallel_rows(height, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      uint8_t *row = rgb + static_cast<size_t>(y) * width * 3;
      for (int x = 0; x < width; ++x) {
        float fm = 0.0f, bm = 0.0f;
        sample_mask(x, y, fm, bm);
        const float fw = fm * f_deg;
        const float bw = bm * b_deg;
        const float eff_mask = std::clamp(std::max(fm * (f_deg > 0.0f ? 1.0f : 0.0f),
                                                   bm * (b_deg > 0.0f ? 1.0f : 0.0f)), 0.0f, 1.0f);
        const float eff_deg = eff_mask > 1e-4f ? std::clamp(std::max(fw, bw) / eff_mask, 0.0f, 1.0f) : 0.0f;
        if (eff_deg <= 0.0001f || eff_mask <= 0.0001f) continue;

        int32_t guide = orig[1].y.clamped(x & ~1, y >> 1);
        int32_t amount = lookup11(kBlendLut, bin16(guide));
        int32_t O[3] = {orig[0].y(x, y), orig[0].c1(x, y), orig[0].c2(x, y)};
        int32_t P[3] = {proc.y(x, y), proc.c1(x, y), proc.c2(x, y)};
        int32_t V[3];
        for (int i = 0; i < 3; ++i) {
          V[i] = amount != 0x80 ? O[i] + (((P[i] - O[i]) * amount) >> 7) : P[i];
        }
        int32_t t = 0x5f6 * V[0];
        int32_t p_rgb[3] = {
            clamp255(round17(t + 0x82c * V[1])),
            clamp255(round17(t - 0x42a * V[1] - 0x204 * V[2])),
            clamp255(round17(t + 0xa54 * V[2])),
        };
        const int32_t m_u8 = std::clamp(static_cast<int32_t>(std::lround(eff_mask * 255.0f)), 0, 255);
        for (int c = 0; c < 3; ++c) {
          int32_t o_val = row[x * 3 + c];
          int32_t inter = static_cast<int32_t>(static_cast<float>(o_val) * (1.0f - eff_deg) +
                                               static_cast<float>(p_rgb[c]) * eff_deg);
          int32_t mixed = ((inter * m_u8 + o_val * (255 - m_u8)) >> 8) & 255;
          row[x * 3 + c] = static_cast<uint8_t>(mixed);
        }
      }
    }
  });

  // If skin clarity is also active, apply area-preserving micro-pore sharpness right after moisturize.
  const float cl_deg = std::clamp(clarity_deg, -1.0f, 1.0f);
  if (std::abs(cl_deg) > 0.001f) {
    std::vector<uint8_t> src_copy(rgb, rgb + static_cast<size_t>(width) * height * 3);
    const float area = static_cast<float>(width) * static_cast<float>(height);
    const float scale = area > 4000000.0f ? std::sqrt(area / 4000000.0f) : 1.0f;
    const float r = 0.730000019f * scale;
    auto bilin = [&](float fx, float fy, int ch) -> float {
      fx = std::clamp(fx, 0.0f, static_cast<float>(width - 1));
      fy = std::clamp(fy, 0.0f, static_cast<float>(height - 1));
      int x0 = static_cast<int>(std::floor(fx));
      int y0 = static_cast<int>(std::floor(fy));
      int x1 = std::min(x0 + 1, width - 1);
      int y1 = std::min(y0 + 1, height - 1);
      float tx = fx - static_cast<float>(x0);
      float ty = fy - static_cast<float>(y0);
      float v00 = src_copy[(static_cast<size_t>(y0) * width + x0) * 3 + ch];
      float v10 = src_copy[(static_cast<size_t>(y0) * width + x1) * 3 + ch];
      float v01 = src_copy[(static_cast<size_t>(y1) * width + x0) * 3 + ch];
      float v11 = src_copy[(static_cast<size_t>(y1) * width + x1) * 3 + ch];
      return ((v00 * (1.0f - tx) + v10 * tx) * (1.0f - ty) +
              (v01 * (1.0f - tx) + v11 * tx) * ty) * (1.0f / 255.0f);
    };
    parallel_rows(height, [&](int y0, int y1) {
      for (int y = y0; y < y1; ++y) {
        uint8_t *row = rgb + static_cast<size_t>(y) * width * 3;
        for (int x = 0; x < width; ++x) {
          float fm = 0.0f, bm = 0.0f;
          sample_mask(x, y, fm, bm);
          float sm = std::max(fm, bm);
          if (sm <= 0.001f) continue;
          float fx = static_cast<float>(x), fy = static_cast<float>(y);
          for (int c = 0; c < 3; ++c) {
            float sc = src_copy[(static_cast<size_t>(y) * width + x) * 3 + c] * (1.0f / 255.0f);
            float blur = 0.25f * sc +
                0.125f * (bilin(fx - r, fy, c) + bilin(fx + r, fy, c) + bilin(fx, fy - r, c) + bilin(fx, fy + r, c)) +
                0.0625f * (bilin(fx - r, fy - r, c) + bilin(fx + r, fy - r, c) + bilin(fx - r, fy + r, c) + bilin(fx + r, fy + r, c));
            float out_v = sc;
            if (cl_deg > 0.0f) {
              float d = sc - blur;
              float pos = std::max(d - 0.0025f, 0.0f);
              float neg = std::max(-d - 0.0025f, 0.0f);
              float ref = std::clamp(sc + 4.68f * (pos - neg), 0.0f, 1.0f);
              float amt = cl_deg * sm;
              out_v = sc * (1.0f - amt) + ref * amt;
            } else {
              float amt = (-cl_deg) * sm;
              out_v = sc * (1.0f - amt) + blur * amt;
            }
            row[x * 3 + c] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(out_v * 255.0f)), 0, 255));
          }
        }
      }
    });
  }
}

} // namespace pixelmaster::runtime::portraiture_water
