#include "../generator/graph/silkworm_mesh.h"

#include <algorithm>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include <immintrin.h>

namespace mesh = pixelmaster::graph::silkworm_mesh;
using mesh::Point;
using mesh::Controls;
using mesh::Vertices;
using Ring = std::array<Point, 8>;

// Same pinned PE as implementation: 509d22938469906d353d44c355f4aa1e445f81ea56ca288a540ae5553cc96b84.
// Independent hardware SSE2 oracle for 0x143607e10 / 0x1436080b0 / 0x143608990.
// Tail oracle uses scalar SSE boundaries and platform float libm, never the original PE/Windows CRT.
static void check(bool condition, const char *message) { if (!condition) throw std::runtime_error(message); }
static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float add(float a, float b) { return _mm_cvtss_f32(_mm_add_ss(_mm_set_ss(a), _mm_set_ss(b))); }
static float sub(float a, float b) { return _mm_cvtss_f32(_mm_sub_ss(_mm_set_ss(a), _mm_set_ss(b))); }
static float mul(float a, float b) { return _mm_cvtss_f32(_mm_mul_ss(_mm_set_ss(a), _mm_set_ss(b))); }
static float divf(float a, float b) { return _mm_cvtss_f32(_mm_div_ss(_mm_set_ss(a), _mm_set_ss(b))); }
static float root(float a) { return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(a))); }
static float flip(float a) { return _mm_cvtss_f32(_mm_xor_ps(_mm_set_ss(a), _mm_set1_ps(-0.0f))); }
static void exact(Point a, Point b, const char *why) {
  check(bits(a[0]) == bits(b[0]) && bits(a[1]) == bits(b[1]), why);
}
static void close(Point a, Point b, double tolerance, const char *why) {
  check(std::abs(double(a[0]) - b[0]) < tolerance && std::abs(double(a[1]) - b[1]) < tolerance, why);
}

static Ring sse_mls(const Vertices &t, const Controls &p, const Controls &q) {
  Ring out{};
  for (size_t block = 0; block < 8; block += 4) {
    __m128 weights[5], px = _mm_setzero_ps(), py = px, qx = px, qy = px, total = px;
    const __m128 v0 = _mm_loadu_ps(t[5 + block].data()), v1 = _mm_loadu_ps(t[7 + block].data());
    const __m128 vx = _mm_shuffle_ps(v0, v1, 0x88), vy = _mm_shuffle_ps(v0, v1, 0xdd);
    for (size_t i = 0; i < 5; ++i) {
      const __m128 dx = _mm_sub_ps(_mm_set1_ps(p[i][0]), vx), dy = _mm_sub_ps(_mm_set1_ps(p[i][1]), vy);
      const __m128 d2 = _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy));
      const __m128 d4 = _mm_mul_ps(d2, d2);
      const __m128d lo = _mm_add_pd(_mm_cvtps_pd(d4), _mm_set1_pd(1e-8));
      const __m128d hi = _mm_add_pd(_mm_cvtps_pd(_mm_movehl_ps(d4, d4)), _mm_set1_pd(1e-8));
      weights[i] = _mm_movelh_ps(_mm_cvtpd_ps(_mm_div_pd(_mm_set1_pd(1.0), lo)),
                                 _mm_cvtpd_ps(_mm_div_pd(_mm_set1_pd(1.0), hi)));
      total = _mm_add_ps(total, weights[i]);
      px = _mm_add_ps(px, _mm_mul_ps(_mm_set1_ps(p[i][0]), weights[i]));
      py = _mm_add_ps(py, _mm_mul_ps(_mm_set1_ps(p[i][1]), weights[i]));
      qx = _mm_add_ps(qx, _mm_mul_ps(_mm_set1_ps(q[i][0]), weights[i]));
      qy = _mm_add_ps(qy, _mm_mul_ps(_mm_set1_ps(q[i][1]), weights[i]));
    }
    px = _mm_div_ps(px, total); py = _mm_div_ps(py, total);
    qx = _mm_div_ps(qx, total); qy = _mm_div_ps(qy, total);
    __m128 acc[3]{_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()};
    __m128 hx[5], hy[5];
    for (size_t i = 0; i < 5; ++i) {
      hx[i] = _mm_sub_ps(_mm_set1_ps(p[i][0]), px); hy[i] = _mm_sub_ps(_mm_set1_ps(p[i][1]), py);
      // Actual source register shuffles 0x143608430..0x1436084d4, interleaved covariance triples.
      __m128 x0 = _mm_mul_ps(weights[i], hx[i]), x1 = weights[i], x2 = hy[i];
      __m128 x5 = acc[0], x6 = acc[1], x7 = acc[2];
      __m128 x8 = _mm_shuffle_ps(x6, x5, 0x21);
      x8 = _mm_shuffle_ps(x8, x7, 0xc2);
      x1 = _mm_add_ps(_mm_mul_ps(_mm_mul_ps(x1, x2), x2), x8);
      __m128 x4 = _mm_shuffle_ps(x7, x6, 0x21);
      x8 = _mm_shuffle_ps(x5, x4, 0x2c);
      x7 = _mm_shuffle_ps(x7, x6, 0xf6);
      x5 = _mm_shuffle_ps(x5, x6, 0x01); x5 = _mm_shuffle_ps(x5, x7, 0x28);
      x2 = _mm_add_ps(_mm_mul_ps(x2, x0), x5);
      x0 = _mm_add_ps(_mm_mul_ps(x0, hx[i]), x8);
      __m128 x3 = _mm_castpd_ps(_mm_unpackhi_pd(_mm_castps_pd(x0), _mm_castps_pd(x2)));
      x4 = _mm_shuffle_ps(x1, x0, 0xd4); x5 = _mm_movelh_ps(x2, x0);
      x0 = _mm_shuffle_ps(x0, x2, 0xff); x0 = _mm_shuffle_ps(x0, x1, 0xe9);
      x1 = _mm_shuffle_ps(x1, x2, 0x55); x1 = _mm_shuffle_ps(x1, x3, 0x82);
      acc[0] = _mm_shuffle_ps(x5, x4, 0x82); acc[1] = x1; acc[2] = _mm_shuffle_ps(x0, x0, 0xd2);
    }
    // Actual source inverse/query shuffles 0x1436085c0..0x14360866d.
    __m128 x3 = acc[0], x1 = acc[1], x4 = acc[2];
    __m128 x5 = _mm_shuffle_ps(x4, x1, 0x21), x6 = _mm_shuffle_ps(x4, x1, 0xf6);
    __m128 x2 = _mm_shuffle_ps(x3, x1, 0x01);
    x1 = _mm_shuffle_ps(x1, x3, 0x21); x3 = _mm_shuffle_ps(x3, x5, 0x2c);
    x2 = _mm_shuffle_ps(x2, x6, 0x28); x1 = _mm_shuffle_ps(x1, x4, 0xc2);
    x5 = _mm_sub_ps(_mm_mul_ps(x3, x1), _mm_mul_ps(x2, x2));
    x1 = _mm_div_ps(x1, x5); x3 = _mm_div_ps(x3, x5);
    x2 = _mm_div_ps(x2, _mm_xor_ps(x5, _mm_set1_ps(-0.0f)));
    const __m128 dx = _mm_sub_ps(vx, px), dy = _mm_sub_ps(vy, py);
    const __m128 bx = _mm_add_ps(_mm_mul_ps(x1, dx), _mm_mul_ps(x2, dy));
    const __m128 by = _mm_add_ps(_mm_mul_ps(x2, dx), _mm_mul_ps(x3, dy));
    __m128 zx = qx, zy = qy;
    for (size_t i = 0; i < 5; ++i) {
      const __m128 a = _mm_mul_ps(weights[i], _mm_add_ps(_mm_mul_ps(hx[i], bx), _mm_mul_ps(hy[i], by)));
      zx = _mm_add_ps(zx, _mm_mul_ps(a, _mm_sub_ps(_mm_set1_ps(q[i][0]), qx)));
      zy = _mm_add_ps(zy, _mm_mul_ps(a, _mm_sub_ps(_mm_set1_ps(q[i][1]), qy)));
    }
    _mm_storeu_ps(out[block].data(), _mm_unpacklo_ps(zx, zy));
    _mm_storeu_ps(out[block + 2].data(), _mm_unpackhi_ps(zx, zy));
  }
  return out;
}

static Ring sse_tail(Ring z, Point q3, const mesh::Rectangle &rect, bool left) {
  const Point a = z[left ? 0 : 2], b = z[left ? 2 : 0];
  const float theta = std::atan2(sub(b[0], a[0]), flip(sub(b[1], a[1])));
  const float phi = std::atan2(sub(q3[1], a[1]), sub(q3[0], a[0]));
  const float rx = sub(a[0], q3[0]), ry = sub(q3[1], a[1]);
  const float r = root(add(mul(rx, rx), mul(ry, ry)));
  const float projection = mul(std::cos(sub(phi, theta)), add(r, r));
  const float dx = sub(b[0], a[0]), dy = sub(b[1], a[1]);
  const float floor = mul(divf(float(rect[3]), float(rect[2])), root(add(mul(dx, dx), mul(dy, dy))));
  const float radius = _mm_cvtss_f32(_mm_max_ss(_mm_set_ss(floor), _mm_set_ss(projection)));
  const Point delta{mul(radius, std::cos(theta)), mul(radius, std::sin(theta))};
  for (size_t i = 0; i < 3; ++i) for (size_t k = 0; k < 2; ++k) z[4 + i][k] = add(z[2 - i][k], delta[k]);
  return z;
}

static std::array<double, 3> solve(double a[3][4]) {
  for (int c = 0; c < 3; ++c) {
    int pivot = c;
    for (int r = c + 1; r < 3; ++r) if (std::abs(a[r][c]) > std::abs(a[pivot][c])) pivot = r;
    for (int k = 0; k < 4; ++k) std::swap(a[c][k], a[pivot][k]);
    check(std::abs(a[c][c]) > 1e-20, "independent fit singular");
    const double d = a[c][c];
    for (int k = 0; k < 4; ++k) a[c][k] /= d;
    for (int r = 0; r < 3; ++r) if (r != c) {
      const double s = a[r][c];
      for (int k = 0; k < 4; ++k) a[r][k] -= s * a[c][k];
    }
  }
  return {a[0][3], a[1][3], a[2][3]};
}
static Point fit(Point v, const Controls &p, const Controls &q) {
  Point out{};
  for (size_t lane = 0; lane < 2; ++lane) {
    double matrix[3][4]{};
    for (size_t i = 0; i < 5; ++i) {
      const double dx = double(p[i][0]) - v[0], dy = double(p[i][1]) - v[1];
      const double w = 1.0 / (std::pow(dx * dx + dy * dy, 2) + 1e-8);
      const double row[3]{p[i][0], p[i][1], 1};
      for (size_t j = 0; j < 3; ++j) {
        for (size_t k = 0; k < 3; ++k) matrix[j][k] += w * row[j] * row[k];
        matrix[j][3] += w * row[j] * q[i][lane];
      }
    }
    const auto coeff = solve(matrix);
    out[lane] = float(coeff[0] * v[0] + coeff[1] * v[1] + coeff[2]);
  }
  return out;
}
static Ring geometric_tail(Ring z, Point q3, const mesh::Rectangle &rect, bool left) {
  const Point a = z[left ? 0 : 2], b = z[left ? 2 : 0];
  const double dx = double(b[0]) - a[0], dy = double(b[1]) - a[1], length = std::hypot(dx, dy);
  const double nx = -dy / length, ny = dx / length;
  const double projection = 2 * ((double(q3[0]) - a[0]) * nx + (double(q3[1]) - a[1]) * ny);
  const double radius = std::max(double(rect[3]) / rect[2] * length, projection);
  for (size_t i = 0; i < 3; ++i) {
    z[4 + i] = {float(z[2 - i][0] + radius * nx), float(z[2 - i][1] + radius * ny)};
  }
  return z;
}
static Point move(Point p, double angle, double scale, double tx, double ty) {
  const double c = std::cos(angle) * scale, s = std::sin(angle) * scale;
  return {float(c * p[0] - s * p[1] + tx), float(s * p[0] + c * p[1] + ty)};
}
static double area(Point a, Point b, Point c) {
  return (double(b[0]) - a[0]) * (double(c[1]) - a[1]) - (double(b[1]) - a[1]) * (double(c[0]) - a[0]);
}
static void corpus() {
  const Controls p{{{2,3}, {5,4}, {8,3}, {6,6}, {1,6}}};
  const mesh::Rectangle rect{0,0,10,8};
  std::mt19937 rng(145731990);
  std::uniform_real_distribution<float> perturb(-1, 1), angle(-3.1f, 3.1f), scale(.25f, 4), offset(-20, 20);
  int base_cases = 0, transforms = 0;
  for (bool left : {false, true}) for (int sample = 0; sample < 64; ++sample) {
    Controls q = p;
    for (Point &point : q) { point[0] += perturb(rng); point[1] += perturb(rng) * 2; }
    const Vertices t = mesh::template_vertices(p, rect, left);
    const Ring raw = sse_mls(t, p, q), expected = sse_tail(raw, q[3], rect, left);
    const Ring projection = geometric_tail(raw, q[3], rect, left);
    const mesh::Mesh got = mesh::prepare(p, q, t, rect, 3, 7, left);
    for (size_t i = 0; i < 13; ++i) {
      exact(got.positions[i], i < 5 ? q[i] : expected[i - 5], "SSE position parity");
      for (size_t k = 0; k < 2; ++k) {
        check(bits(got.source_uv[i][k]) == bits(mul(got.positions[i][k], divf(1, k ? 7 : 3))), "reciprocal source UV");
        check(bits(got.mask_uv[i][k]) == bits(mul(sub(t[i][k], float(rect[k])), divf(1, float(rect[k + 2])))), "reciprocal mask UV");
      }
    }
    for (size_t i = 0; i < 8; ++i) {
      close(raw[i], fit(t[5 + i], p, q), 1e-4, "independent weighted fit");
      close(expected[i], projection[i], 1e-4, "independent normal projection");
    }
    for (size_t i : {0u, 1u, 2u, 3u, 7u}) exact(got.positions[5 + i], raw[i], "untouched MLS ring point");
    for (int transform = 0; transform < 4; ++transform) {
      const double a = transform == 0 || transform == 2 ? 0 : angle(rng);
      const double s = transform < 2 ? 1 : scale(rng);
      const double tx = transform == 0 || transform == 3 ? offset(rng) : 0;
      const double ty = transform == 0 || transform == 3 ? offset(rng) : 0;
      Controls moved = q;
      for (Point &point : moved) point = move(point, a, s, tx, ty);
      const auto transformed = mesh::prepare(p, moved, t, rect, 3, 7, left);
      for (size_t i = 0; i < 13; ++i) close(transformed.positions[i], move(got.positions[i], a, s, tx, ty), 1e-3, "similarity equivariance");
      ++transforms;
    }
    for (size_t i = 0; i < mesh::indices.size(); i += 3) {
      const auto a = mesh::indices[i], b = mesh::indices[i + 1], c = mesh::indices[i + 2];
      check(a < 13 && b < 13 && c < 13 && a != b && b != c && a != c, "triangle index validity");
      const auto ref = [&](size_t j) { return j < 5 ? q[j] : expected[j - 5]; };
      check(area(got.positions[a], got.positions[b], got.positions[c]) == area(ref(a), ref(b), ref(c)), "source winding parity");
    }
    ++base_cases;
  }
  check(base_cases == 128 && transforms == 512, "report corpus coverage");
  for (bool left : {false, true}) {
    const Vertices t = mesh::template_vertices(p, rect, left);
    Controls affine = p;
    for (Point &v : affine) v = {1.25f * v[0] + .5f * v[1] + 3, -.25f * v[0] + .75f * v[1] - 2};
    const Ring got = sse_mls(t, p, affine);
    for (size_t i = 0; i < 8; ++i)
      close(got[i], {1.25f * t[5+i][0] + .5f * t[5+i][1] + 3, -.25f * t[5+i][0] + .75f * t[5+i][1] - 2}, 1e-4, "affine reproduction");
    for (size_t i = 0; i < 5; ++i) close(mesh::detail::mls(p[i], p, affine), affine[i], 1e-4, "control interpolation");
    Controls deformed = p; deformed[1][0] += .75f; deformed[3][1] -= 1.25f;
    for (size_t i = 0; i < 5; ++i) close(mesh::detail::mls(p[i], p, deformed), deformed[i], 1e-4, "nonaffine control interpolation with source epsilon");
  }
  std::cout << "PASS: 128 five-control meshes, 512 similarities, exact SSE2 staged positions/UVs, independent fit/projection\n";
}

static void edges() {
  const Controls p{{{2,3}, {5,4}, {8,3}, {6,6}, {1,6}}};
  const mesh::Rectangle rect{0,0,10,8};
  check(bits(mesh::detail::maxss(0.0f, -0.0f)) == bits(-0.0f), "MAXSS equal -zero second operand");
  check(bits(mesh::detail::maxss(-0.0f, 0.0f)) == bits(0.0f), "MAXSS equal +zero second operand");
  check(bits(mesh::detail::neg(-0.0f)) == bits(0.0f), "source XOR negation");
  check(bits(mul(5, divf(1,3))) != bits(divf(5,3)), "UV division counterexample");
  check(mesh::template_vertices(p, {16777201,0,16,8}, true)[6][0] == 16777208.0f, "staged rectangle midpoint");
  const std::array<uint16_t,78> pinned{
    9,10,1,10,2,1,10,3,2,11,3,10,2,3,6,1,2,6,12,5,4,9,1,0,0,9,1,8,9,0,8,7,0,1,0,9,
    0,6,1,6,7,0,7,0,6,7,0,8,0,6,1,0,6,7,4,5,6,6,4,5,3,6,4,11,12,4,4,3,6,3,11,4,11,4,3,11,4,12};
  check(mesh::indices == pinned, "all 78 source indices, including repeated/reversed winding");
  for (bool left : {false,true}) for (double angle : {-3.1415926, -1.5707963, -0.001, 0., 1.5707963, 3.1415926})
    for (float y : {-1000.f, -3.f, 4.f, 10.f, 1000.f}) {
      const Vertices t = mesh::template_vertices(p, rect, left);
      Ring z{};
      for (size_t i = 0; i < 8; ++i) z[i] = move(t[5+i], angle, 1, 0, 0);
      const Point q3 = move({5,y}, angle, 1, 0, 0);
      const auto expected = sse_tail(z, q3, rect, left), geometry = geometric_tail(z, q3, rect, left);
      Ring got = z; mesh::detail::lower_ring(got, q3, rect, left);
      for (size_t i = 0; i < 8; ++i) { exact(got[i], expected[i], "strong tail SSE parity"); close(got[i], geometry[i], .002, "strong tail normal projection"); }
      Ring corrupt = z;
      for (size_t i : {4u,5u,6u}) corrupt[i] = {999,-999};
      mesh::detail::lower_ring(corrupt, q3, rect, left);
      for (size_t i = 0; i < 8; ++i) exact(corrupt[i], got[i], "only lower slots overwritten");
    }
  // Only canonical covariance is inverted; collinear targets still get an extruded lower ring.
  for (const Controls q : {Controls{{{1,0}, {3,0}, {5,0}, {7,0}, {9,0}}},
                           Controls{{{2,0}, {5,0}, {12,0}, {8,0}, {-1,0}}}}) for (bool left : {false,true}) {
    const auto t = mesh::template_vertices(p, rect, left);
    const auto raw = sse_mls(t, p, q), ref = sse_tail(raw, q[3], rect, left);
    check(raw[0][0] != raw[2][0], "collinear targets retain a nonzero transformed top edge");
    const auto got = mesh::prepare(p, q, t, rect, 3, 7, left);
    for (size_t i = 0; i < 13; ++i) {
      exact(got.positions[i], i < 5 ? q[i] : ref[i-5], "collinear target SSE position parity");
      for (size_t k = 0; k < 2; ++k) {
        check(std::isfinite(got.positions[i][k]) && std::isfinite(got.source_uv[i][k]) && std::isfinite(got.mask_uv[i][k]), "finite collinear target outputs");
        check(bits(got.source_uv[i][k]) == bits(mul(got.positions[i][k], divf(1, k ? 7 : 3))), "collinear target source UV");
        check(bits(got.mask_uv[i][k]) == bits(mul(sub(t[i][k], float(rect[k])), divf(1, float(rect[k+2])))), "collinear target mask UV");
      }
    }
    for (size_t i = 0; i < 8; ++i) close(raw[i], fit(t[5+i], p, q), 1e-4, "collinear target independent weighted fit");
    const auto projection = geometric_tail(raw, q[3], rect, left);
    for (size_t i = 0; i < 8; ++i) close(ref[i], projection[i], 1e-4, "collinear target aspect-floor extrusion");
    for (size_t i : {4u,5u,6u}) check(got.positions[5+i][1] != raw[i][1], "collinear target lower displacement is nonzero");
    check(area(got.positions[5], got.positions[7], got.positions[9]) != 0, "collinear target extruded ring has nonzero area");
  }
  // Mirrored actual controls reverse winding; side chooses the original ordered edge.
  for (bool left : {false,true}) {
    Controls mirrored = p;
    for (auto &v : mirrored) v[0] = -v[0];
    const auto t = mesh::template_vertices(p, rect, left);
    const auto got = mesh::prepare(p, mirrored, t, rect, 3, 7, left);
    const auto ref = sse_tail(sse_mls(t, p, mirrored), mirrored[3], rect, left);
    for (size_t i = 0; i < 8; ++i) exact(got.positions[5+i], ref[i], "flipped orientation");
    check(area(got.positions[0],got.positions[1],got.positions[3]) * area(p[0],p[1],p[3]) < 0, "reflection winding flips");
  }
  Controls zeros = p; zeros[0][0] = -0.0f;
  const auto z = mesh::prepare(zeros, zeros, mesh::template_vertices(zeros,rect,true),rect,3,7,true);
  check(bits(z.positions[0][0]) == bits(-0.0f) && bits(z.source_uv[0][0]) == bits(-0.0f), "copied position/source UV signed zero");
  Controls flat = p;
  for (auto &v : flat) v[1] *= 1e-4f;
  const auto narrow = mesh::prepare(flat, flat, mesh::template_vertices(flat,rect,true), rect, 3,7,true);
  for (auto point : narrow.positions) for (float value : point) check(std::isfinite(value), "finite invertible near-flat accepted");
  // Large queries make the F64 epsilon/cast and weight normalization visible in the SSE oracle.
  Vertices t = mesh::template_vertices(p, rect, true);
  for (size_t i = 5; i < 13; ++i) { t[i][0] += 80; t[i][1] -= 40; }
  const auto got = mesh::prepare(p,p,t,rect,3,7,true);
  const auto expected = sse_tail(sse_mls(t,p,p),p[3],rect,true);
  for (size_t i = 0; i < 8; ++i) exact(got.positions[5+i],expected[i],"supplied queries retained independently of rectangle");
  // Independently supplied canonical/query scale exercises epsilon and covariance conditioning.
  for (float factor : {0.001f, 0.01f, 0.25f, 8.0f}) for (bool left : {false,true}) {
    Controls small = p, actual = p;
    for (size_t i = 0; i < 5; ++i) {
      for (size_t k = 0; k < 2; ++k) small[i][k] *= factor;
      actual[i] = {small[i][0] + float(i * i) * factor * .125f, small[i][1] - float(i) * factor * .25f};
    }
    auto supplied = mesh::template_vertices(p, rect, left);
    for (size_t i = 0; i < 13; ++i) for (size_t k = 0; k < 2; ++k) supplied[i][k] *= factor;
    const auto result = mesh::prepare(small,actual,supplied,rect,3,7,left);
    const auto reference = sse_tail(sse_mls(supplied,small,actual),actual[3],rect,left);
    for (size_t i = 0; i < 8; ++i) exact(result.positions[5+i],reference[i],"scaled covariance/epsilon SSE parity");
  }
  for (const mesh::Rectangle r : {mesh::Rectangle{-5,2,3,7}, mesh::Rectangle{2,-5,16,8}}) {
    const auto supplied = mesh::template_vertices(p,r,true);
    const auto result = mesh::prepare(p,p,supplied,r,16777217,3,true);
    for (size_t i = 0; i < 13; ++i) for (size_t k = 0; k < 2; ++k) {
      check(bits(result.mask_uv[i][k]) == bits(mul(sub(supplied[i][k],float(r[k])),divf(1,float(r[k+2])))),"nonzero template origin reciprocal UV");
      check(bits(result.source_uv[i][k]) == bits(mul(result.positions[i][k],divf(1,k ? 3.0f : float(16777217)))),"int32-to-float source dimension");
    }
  }
  std::cout << "PASS: side/reflection, 4 collinear-target meshes (uniform/nonuniform, both sides), strong angle/radius, overwrite, signed-zero, midpoint, reciprocal and topology cases\n";
}

template<class Fn> static void rejects(Fn fn) {
  try { fn(); } catch (const std::invalid_argument &) { return; }
  throw std::runtime_error("invalid geometry/profile was accepted");
}
static void invalid() {
  const Controls p{{{2,3}, {5,4}, {8,3}, {6,6}, {1,6}}};
  const mesh::Rectangle rect{0,0,10,8};
  const auto t = mesh::template_vertices(p,rect,true);
  for (float bad : {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
    for (size_t i = 0; i < 5; ++i) for (size_t k = 0; k < 2; ++k) {
      Controls x = p; x[i][k] = bad;
      rejects([&] { mesh::prepare(x,p,t,rect,3,7,true); });
      rejects([&] { mesh::prepare(p,x,t,rect,3,7,true); });
    }
    for (size_t i = 0; i < 13; ++i) for (size_t k = 0; k < 2; ++k) {
      auto x = t; x[i][k] = bad;
      rejects([&] { mesh::prepare(p,p,x,rect,3,7,true); });
    }
  }
  for (int32_t bad : {0, -1}) {
    rejects([&] { mesh::prepare(p,p,t,rect,bad,7,true); });
    rejects([&] { mesh::prepare(p,p,t,rect,3,bad,true); });
    for (size_t i : {2u,3u}) { auto r = rect; r[i] = bad; rejects([&] { mesh::prepare(p,p,t,r,3,7,true); }); }
  }
  Controls singular{};
  for (Point point : {Point{0,0}, Point{1,-1}}) for (bool left : {false,true}) {
    Controls coincident{}; coincident.fill(point);
    const auto supplied = mesh::template_vertices(p, rect, left);
    auto raw = sse_mls(supplied, p, coincident);
    exact(raw[0], raw[2], "all-coincident targets collapse the transformed top edge");
    rejects([&] { mesh::detail::lower_ring(raw, coincident[3], rect, left); });
    rejects([&] { mesh::prepare(p,coincident,supplied,rect,3,7,left); });
  }
  rejects([&] { mesh::prepare(singular,p,mesh::template_vertices(singular,rect,true),rect,3,7,true); });
  for (size_t i = 0; i < 5; ++i) singular[i] = {float(i),float(i) + (i == 2 ? 1e-8f : 0)};
  rejects([&] { mesh::prepare(singular,p,mesh::template_vertices(singular,rect,true),rect,3,7,true); });
  for (size_t i = 0; i < 5; ++i) singular[i] = {float(i),float(i) + (i == 2 ? 1e-4f : 0)};
  mesh::detail::control_geometry(singular); // Noncollinear in double, singular in the source F32 covariance.
  rejects([&] { mesh::prepare(singular,p,mesh::template_vertices(singular,rect,true),rect,3,7,true); });
  auto mismatched = t; mismatched[0][0] += 1;
  rejects([&] { mesh::prepare(p,p,mismatched,rect,3,7,true); });
  auto collapsed = t; collapsed[7] = collapsed[5];
  rejects([&] { mesh::prepare(p,p,collapsed,rect,3,7,true); });
  auto overflowing = t; overflowing[5][0] = std::numeric_limits<float>::max();
  rejects([&] { mesh::prepare(p,p,overflowing,rect,3,7,true); });
  const int oldround = std::fegetround();
  check(std::fesetround(FE_DOWNWARD) == 0, "set test rounding");
  rejects([&] { mesh::prepare(p,p,t,rect,3,7,true); });
  check(std::fesetround(oldround) == 0, "restore test rounding");
  const unsigned csr = _mm_getcsr();
  for (unsigned mode : {1u << 15, 1u << 6, unsigned(_MM_ROUND_UP)}) {
    _mm_setcsr(csr | mode);
    rejects([&] { mesh::prepare(p,p,t,rect,3,7,true); });
    _mm_setcsr(csr);
  }
  std::cout << "PASS: finite arrays/dimensions, singular/collapsed/overflow geometry and RNE/FTZ/DAZ boundary rejection\n";
}

int main(int argc, char **) {
  if (argc != 1) { std::cerr << "CPU geometry contract takes no options or pixel input\n"; return 2; }
  try { corpus(); edges(); invalid(); }
  catch (const std::exception &e) { std::cerr << "FAIL: " << e.what() << '\n'; return 1; }
}
