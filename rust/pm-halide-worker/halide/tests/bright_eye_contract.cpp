#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../generator/graph/bright_eye.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

using Halide::Buffer;
namespace eye = pixelmaster::graph::bright_eye;
using RGB = std::array<double, 3>;

// Independent scalar normalized GL_LINEAR reference, with explicit texel edges.
template <typename T>
static double sample(const Buffer<T> &image, double px, double py, int c) {
  int x = int(std::floor(px)), y = int(std::floor(py));
  double fx = px - x, fy = py - y;
  auto at = [&](int xx, int yy) {
    return double(image(std::clamp(xx, 0, image.width() - 1),
                        std::clamp(yy, 0, image.height() - 1), c));
  };
  return (at(x, y) * (1 - fx) + at(x + 1, y) * fx) * (1 - fy) +
         (at(x, y + 1) * (1 - fx) + at(x + 1, y + 1) * fx) * fy;
}

static double curve(const Buffer<uint8_t> &lut, double color) {
  double pos = color * 256 - .5;
  int i = int(std::floor(pos));
  double f = pos - i;
  return (lut(std::clamp(i, 0, 255)) * (1 - f) + lut(std::clamp(i + 1, 0, 255)) * f) /
         255.;
}

static RGB saturation(const Buffer<uint8_t> &atlas, const RGB &rgb) {
  double blue = rgb[2] * 63, lo = std::floor(blue), hi = std::ceil(blue);
  RGB result{};
  for (int c = 0; c < 3; ++c) {
    auto plane = [&](double slice) {
      double tileY = std::floor(slice / 8), tileX = slice - 8 * tileY;
      return std::clamp(
          sample(atlas, tileX * 64 + rgb[0] * 63, tileY * 64 + rgb[1] * 63, c) / 255., 0.,
          1.);
    };
    result[c] =
        std::clamp(plane(lo) * (1 - (blue - lo)) + plane(hi) * (blue - lo), 0., 1.);
  }
  return result;
}

struct Settings {
  float amount, white, other, highlight, sat, sharp;
  bool screen;
};

// Literal scalar execution order of WithPupilAndExtraMask, using synthetic LUTs.
static RGB reference(const Buffer<float> &src, const Buffer<float> &mask,
                     const Buffer<float> &pupil, const Buffer<float> &high,
                     const Buffer<float> &screen, const Buffer<float> &extra,
                     const Buffer<uint8_t> &white, const Buffer<uint8_t> &other,
                     const Buffer<uint8_t> &highlight, const Buffer<uint8_t> &atlas,
                     int x, int y, const Settings &u) {
  RGB color{src(x, y, 0), src(x, y, 1), src(x, y, 2)};
  if (mask(x, y, 0) <= .05f || extra(x, y) <= 0)
    return color;
  RGB whiteColor = color, pupilColor = color;
  for (int c = 0; c < 3; ++c)
    if (u.white > 0)
      whiteColor[c] = color[c] + (curve(white, color[c]) - color[c]) * u.white;
  if (pupil(x, y, 0) > 0 && (u.other > 0 || u.highlight > 0)) {
    RGB mapped = color, lit = color;
    if (u.other > 0)
      for (int c = 0; c < 3; ++c) {
        double lookup = curve(other, color[c]);
        if (u.sharp > 0) {
          double blur = .25 * color[c];
          for (auto offset : std::array<std::array<double, 2>, 8>{{{{-1.5, 0}},
                                                                   {{1.5, 0}},
                                                                   {{0, -2.25}},
                                                                   {{0, 2.25}},
                                                                   {{1.5, 2.25}},
                                                                   {{-1.5, -2.25}},
                                                                   {{-1.5, 2.25}},
                                                                   {{1.5, -2.25}}}})
            blur += (offset[0] == 0 || offset[1] == 0 ? .125 : .0625) *
                    sample(src, x + offset[0], y + offset[1], c);
          double d = color[c] - blur;
          double delta = std::max(d - 13.f / 255.f, 0.) - std::max(-d - 13.f / 255.f, 0.);
          double sharp = std::clamp(lookup + double(2.11f) * delta, 0., 1.);
          lookup += (sharp - lookup) * u.sharp;
        }
        mapped[c] = color[c] + (lookup - color[c]) * u.other;
      }
    double highWeight = high(x, y, 0);
    if (u.screen)
      highWeight *= screen(x, y, 0);
    else if (pupil(x, y, 0) < .5)
      highWeight = 0;
    if (highWeight > 0 && u.highlight > 0)
      for (int c = 0; c < 3; ++c)
        lit[c] = std::clamp(
            color[c] + (curve(highlight, color[c]) - color[c]) * u.highlight, 0., 1.);
    for (int c = 0; c < 3; ++c)
      pupilColor[c] = mapped[c] + (lit[c] - mapped[c]) * highWeight;
    if (u.sat > 0) {
      auto sat = saturation(atlas, pupilColor);
      for (int c = 0; c < 3; ++c)
        pupilColor[c] += (sat[c] - pupilColor[c]) * u.sat;
    }
  }
  // Explicit float32 multiplication order of original E*extraGreen*eyeGreen.
  float amount = u.amount * extra(x, y) * mask(x, y, 1);
  RGB result{};
  for (int c = 0; c < 3; ++c) {
    double mixed = whiteColor[c] + (pupilColor[c] - whiteColor[c]) * pupil(x, y, 0);
    result[c] = color[c] + (mixed - color[c]) * amount;
  }
  return result;
}

static void image_contract(const Halide::Target &target, bool gpu) {
  constexpr int W = 13, H = 11;
  Buffer<float> src(W, H, 4), mask(W, H, 3), pupil(W, H, 1), high(W, H, 1),
      screen(W, H, 1), extra(W, H);
  float eyeMasks[] = {0, .05f, std::nextafter(.05f, 1.f), .4f, 1};
  float extraMasks[] = {-.25f, 0, .125f, .7f, 1, 1.2f};
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      for (int c = 0; c < 3; ++c)
        src(x, y, c) = float((x * (19 + 7 * c) + y * (23 + 3 * c) + 17 * c) % 251) / 250;
      src(x, y, 3) = float(x % 5) / 4;
      mask(x, y, 0) = eyeMasks[x % 5];
      mask(x, y, 1) = float((x + 3 * y) % 7) / 6;
      mask(x, y, 2) = 1;
      pupil(x, y, 0) = float((x + y) % 5) / 4;
      high(x, y, 0) = float((2 * x + y) % 7) / 6;
      screen(x, y, 0) = float((x + 2 * y) % 9) / 8;
      extra(x, y) = extraMasks[(x + y) % 6];
    }
  Buffer<uint8_t> white(256), other(256), highlight(256), atlas(512, 512, 3);
  for (int i = 0; i < 256; ++i) {
    white(i) = std::min(255, i + 31);
    other(i) = std::min(255, (i * 7 + 3) / 6);
    highlight(i) = std::min(255, i * 2);
  }
  for (int y = 0; y < 512; ++y)
    for (int x = 0; x < 512; ++x) {
      int r = x % 64, g = y % 64, b = (y / 64) * 8 + x / 64;
      atlas(x, y, 0) = r * 3 + b;
      atlas(x, y, 1) = g * 3 + r;
      atlas(x, y, 2) = b * 3 + g;
    }
  Halide::Var x, y, c;
  Halide::Func source, em, pm, hm, sm, xm;
  source(x, y, c) = src(x, y, c);
  em(x, y, c) = mask(x, y, c);
  pm(x, y, c) = pupil(x, y, c);
  hm(x, y, c) = high(x, y, c);
  sm(x, y, c) = screen(x, y, c);
  xm(x, y) = extra(x, y);
  Halide::Param<float> amount, wa, oa, ha, sa, sha;
  size_t compared = 0, exact = 0, changed = 0;
  double maxError = 0;
  for (bool enabled : {false, true}) {
    eye::PupilUniforms uniforms{amount, wa, oa, ha, sa, sha, 13.f / 255.f, 2.11f};
    auto output = eye::apply(source, em, pm, hm, sm, W, H, white, other, highlight, atlas,
                             uniforms, 1.5f, 2.25f, enabled, xm);
    if (gpu) {
      auto a = output.args();
      Halide::Var bx, by, tx, ty;
      output.bound(a[2], 0, 4)
          .gpu_tile(a[0], a[1], bx, by, tx, ty, 16, 16,
                    Halide::TailStrategy::GuardWithIf);
    }
    output.compile_jit(target);
    for (float degree : {0.f, .25f, 1.f})
      for (int branch = 0; branch < 6; ++branch) {
        Settings u{degree,
                   branch == 1 ? 0.f : .8f,
                   branch == 2 ? 0.f : .8f,
                   branch == 3 ? 0.f : .4f * 1.79f,
                   branch == 4 ? 0.f : .51f,
                   branch == 5 ? 0.f : .8f * .66f,
                   enabled};
        amount.set(u.amount);
        wa.set(u.white);
        oa.set(u.other);
        ha.set(u.highlight);
        sa.set(u.sat);
        sha.set(u.sharp);
        Buffer<float> actual(W, H, 4);
        output.realize(actual, target);
        actual.copy_to_host();
        for (int yy = 0; yy < H; ++yy)
          for (int xx = 0; xx < W; ++xx) {
            auto expected = reference(src, mask, pupil, high, screen, extra, white, other,
                                      highlight, atlas, xx, yy, u);
            for (int cc = 0; cc < 4; ++cc) {
              double want = cc == 3 ? src(xx, yy, 3) : expected[cc];
              double error = std::abs(actual(xx, yy, cc) - want);
              maxError = std::max(maxError, error);
              if (!std::isfinite(actual(xx, yy, cc)) || error > 5e-5) {
                std::cerr << "image mismatch screen=" << enabled << " branch=" << branch
                          << " degree=" << degree << " pixel=" << xx << "," << yy << ","
                          << cc << " actual=" << actual(xx, yy, cc)
                          << " reference=" << want << '\n';
                throw std::runtime_error("original bright-eye image contract failed");
              }
              if (cc == 3 || degree == 0 || mask(xx, yy, 0) <= .05f ||
                  extra(xx, yy) <= 0) {
                assert(actual(xx, yy, cc) == src(xx, yy, cc));
                ++exact;
              }
              changed += std::abs(actual(xx, yy, cc) - src(xx, yy, cc)) > 1e-4;
              ++compared;
            }
          }
      }
  }
  assert(changed > 0 && exact > 0);
  for (int badInput = 0; badInput < 4; ++badInput) {
    bool rejected = false;
    try {
      Buffer<uint8_t> badCurve(badInput == 0 ? 255 : 256), badAtlas(512, 511, 3);
      if (badInput == 1)
        badCurve.set_min(1);
      eye::PupilUniforms u{1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 0.f, 1.f};
      auto invalid = eye::apply(source, em, pm, hm, sm, badInput == 3 ? 0 : W, H,
                                badInput < 2 ? badCurve : white, other, highlight,
                                badInput == 2 ? badAtlas : atlas, u, 1.f, 1.f, false);
      (void)invalid;
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    assert(rejected);
  }
  std::cout << "bright-eye scalar reference " << compared << " channels; max=" << maxError
            << "; exact gated/alpha=" << exact << '\n';
}

// Max-priority propagation is independent of the Halide Jacobi iteration.
static std::vector<uint8_t> widest_path(const Buffer<uint8_t> &mask,
                                        const Buffer<uint8_t> &seed) {
  int w = mask.width(), h = mask.height();
  std::vector<uint8_t> out(w * h);
  std::priority_queue<std::pair<int, int>> todo;
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      out[y * w + x] = std::min(mask(x, y), seed(x, y));
      todo.emplace(out[y * w + x], y * w + x);
    }
  while (!todo.empty()) {
    auto [value, p] = todo.top();
    todo.pop();
    if (value != out[p])
      continue;
    for (int dy = -1; dy <= 1; ++dy)
      for (int dx = -1; dx <= 1; ++dx) {
        int x = p % w + dx, y = p / w + dy;
        if (x < 0 || y < 0 || x >= w || y >= h)
          continue;
        int candidate = std::min(value, int(mask(x, y)));
        if (candidate > out[y * w + x]) {
          out[y * w + x] = candidate;
          todo.emplace(candidate, y * w + x);
        }
      }
  }
  return out;
}

static void reconstruction_contract(const Halide::Target &target, bool gpu) {
  Halide::ImageParam mask(Halide::UInt(8), 2), current(Halide::UInt(8), 2);
  Halide::Var x, y;
  Halide::Func mf, cf;
  mf(x, y) = mask(x, y);
  cf(x, y) = current(x, y);
  auto next = eye::reconstruct8_step(mf, cf, mask.dim(0).extent(), mask.dim(1).extent());
  if (gpu) {
    auto a = next.args();
    Halide::Var bx, by, tx, ty;
    next.gpu_tile(a[0], a[1], bx, by, tx, ty, 16, 16, Halide::TailStrategy::GuardWithIf);
  }
  next.compile_jit(target);
  int cases = 0;
  for (auto size :
       std::array<std::array<int, 2>, 4>{{{{1, 1}}, {{4, 4}}, {{13, 9}}, {{31, 33}}}})
    for (int sample = 0; sample < 4; ++sample) {
      int w = size[0], h = size[1];
      Buffer<uint8_t> m(w, h), a(w, h), b(w, h);
      for (int yy = 0; yy < h; ++yy)
        for (int xx = 0; xx < w; ++xx) {
          m(xx, yy) =
              sample == 0 ? 255 : uint8_t((xx * 67 + yy * 31 + sample * 11) % 256);
          a(xx, yy) = (xx == 0 || yy == 0 || xx == w - 1 || yy == h - 1) ? m(xx, yy) : 0;
        }
      if (sample == 2) {
        m.fill(0);
        a.fill(0);
        for (int i = 0; i < std::min(w, h); ++i)
          m(i, i) = 255;
        a(0, 0) = 255;
      }
      auto expected = widest_path(m, a);
      m.set_host_dirty();
      a.set_host_dirty();
      mask.set(m);
      bool converged = false;
      for (int step = 0; step <= w * h; ++step) {
        current.set(a);
        next.realize(b, target);
        b.copy_to_host();
        bool equal = true;
        for (int yy = 0; yy < h; ++yy)
          for (int xx = 0; xx < w; ++xx)
            equal &= a(xx, yy) == b(xx, yy);
        if (equal) {
          converged = true;
          break;
        }
        std::swap(a, b);
      }
      assert(converged);
      for (int yy = 0; yy < h; ++yy)
        for (int xx = 0; xx < w; ++xx)
          assert(b(xx, yy) == expected[yy * w + xx]);
      ++cases;
    }
  std::cout << "8-connected reconstruction " << cases << " widest-path cases exact\n";
}

static void gray_contract(const Halide::Target &target, bool gpu) {
  Halide::Var x, y;
  Halide::Func gray, residual;
  gray(x, y) = eye::grayscale_u8(Halide::cast<uint8_t>(x), Halide::cast<uint8_t>(y),
                                 Halide::cast<uint8_t>((x * 73 + y * 19) % 256));
  residual(x, y) = eye::highlight_residual(x, y, 8);
  if (gpu) {
    Halide::Var bx, by, tx, ty;
    gray.gpu_tile(x, y, bx, by, tx, ty, 16, 16);
    residual.gpu_tile(x, y, bx, by, tx, ty, 16, 16);
  }
  Buffer<uint8_t> g(256, 256), r(256, 256);
  gray.realize(g, target);
  residual.realize(r, target);
  g.copy_to_host();
  r.copy_to_host();
  for (int yy = 0; yy < 256; ++yy)
    for (int xx = 0; xx < 256; ++xx) {
      int sum = xx * 9798 + yy * 19235 + ((xx * 73 + yy * 19) % 256) * 3735;
      assert(g(xx, yy) == (sum + 16384) / 32768);
      assert(r(xx, yy) == (xx - yy >= 8 ? 255 : 0));
    }
  std::cout << "grayscale and signed residual >=8: 131072 byte values exact\n";
}

int main(int argc, char **argv) {
  try {
    std::string backend = argc == 2 ? argv[1] : "cpu";
    if (argc > 2 || (backend != "cpu" && backend != "cuda" && backend != "opencl"))
      throw std::invalid_argument("usage: pm_bright_eye_contract [cuda|opencl]");
    bool gpu = backend != "cpu";
    auto target = Halide::get_host_target().with_feature(Halide::Target::StrictFloat);
    if (backend == "cuda") {
      target.set_feature(Halide::Target::CUDA);
      target.set_feature(Halide::Target::CUDACapability86);
    } else if (backend == "opencl") {
      target.set_feature(Halide::Target::OpenCL);
    }
    gray_contract(target, gpu);
    reconstruction_contract(target, gpu);
    image_contract(target, gpu);
    std::cout << backend
              << " BRIGHT_EYE_CONTRACT_PASS (explicit caller inputs; no original ROI "
                 "equivalence claimed)\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
