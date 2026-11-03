#include "../PortraitMask.h"
#include <iostream>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
struct Bank {
    int w, h;
    QByteArray bytes;
    Bank(int width, int height) : w(width), h(height), bytes(qsizetype(w) * h * 68, '\0') {}
    void set(int x, int y, int slot, int semantic, int value) {
        bytes[(qsizetype(y) * w + x) * 68 + slot * 17 + semantic] = char(value);
    }
};
int channel(const QImage &image, int x, int y, int c = 1) {
    return image.constScanLine(y)[4 * x + c];
}
const std::array<int, 4> faces{0, 1, -1, -1};

void invalidAndEmpty() {
    Bank bank(4, 3);
    check(buildPortraitMask({}, 0, 0, {}, faces, -1).isNull(), "empty dimensions");
    for (int size : {-1, 0, 4097, std::numeric_limits<int>::max()}) {
        check(buildPortraitMask({}, size, 1, {}, faces, -1).isNull(), "invalid width");
        check(buildPortraitMask({}, 1, size, {}, faces, -1).isNull(), "invalid height");
    }
    check(buildPortraitMask(bank.bytes.chopped(1), 4, 3, {}, faces, -1).isNull(), "short bank");
    check(buildPortraitMask(bank.bytes + 'x', 4, 3, {}, faces, -1).isNull(), "long bank");
    const QByteArray hugeView = QByteArray::fromRawData("x", std::numeric_limits<int>::max());
    check(buildPortraitMask(hugeView, 1, 1, {}, faces, -1).isNull(), "oversized Qt array view");
    const QImage empty = buildPortraitMask(bank.bytes, 4, 3, {}, faces, -1);
    check(empty.size() == QSize(4, 3), "empty bank keeps dimensions");
    for (int y = 0; y < 3; ++y) for (int x = 0; x < 4; ++x)
        check(channel(empty, x, y, 0) == 0 && channel(empty, x, y) == 0 &&
              channel(empty, x, y, 2) == 0 && channel(empty, x, y, 3) == 0, "empty semantic RGBA ABI");
    bank.set(1, 1, 0, 3, 137);
    const QByteArray view = QByteArray::fromRawData(bank.bytes.constData(), bank.bytes.size());
    const QImage owned = buildPortraitMask(view, 4, 3, {}, faces, -1);
    bank.set(1, 1, 0, 3, 0);
    check(channel(owned, 1, 1, 0) == 137, "output owns storage independently of bank view");
    Bank longest(4096, 1);
    check(!buildPortraitMask(longest.bytes, 4096, 1, {0, 0, 1, 1}, faces, -1).isNull(),
          "maximum source extent accepted");
    std::cout << "PASS invalid/empty/view ownership/source extent\n";
}

void twoFacesAndRawSemantics() {
    Bank bank(800, 600);
    const QVector<float> boxes{0.1f, 0.1f, 0.3f, 0.5f, 0.55f, 0.15f, 0.95f, 0.95f};
    for (int y = 0; y < bank.h; ++y) for (int x = 0; x < bank.w; ++x) {
        bank.set(x, y, 0, 3, (x + y) % 256);
        bank.set(x, y, 1, 3, 73);
    }
    bank.set(150, 180, 0, 7, 255);
    bank.set(170, 180, 0, 15, 255);
    bank.set(600, 300, 1, 16, 255);
    bank.set(180, 300, 0, 8, 211);
    bank.set(120, 130, 0, 6, 169);
    int index = 0;
    for (int semantic : {6, 7, 8, 9, 10, 14, 15, 16})
        bank.set(40 + index++ * 60, 500, 0, semantic, 100 + semantic);
    const QImage all = buildPortraitMask(bank.bytes, bank.w, bank.h, boxes, faces, -1);
    const QImage first = buildPortraitMask(bank.bytes, bank.w, bank.h, boxes, faces, 0);
    const QImage second = buildPortraitMask(bank.bytes, bank.w, bank.h, boxes, faces, 1);
    const QImage missing = buildPortraitMask(bank.bytes, bank.w, bank.h, boxes, faces, 9);
    check(all.size() == QSize(bank.w, bank.h) && all.format() == QImage::Format_RGBA8888,
          "same dimensions and RGBA format");
    for (int y = 0; y < bank.h; ++y) for (int x = 0; x < bank.w; ++x) {
        check(channel(first, x, y, 0) == (x + y) % 256, "soft skin unchanged");
        check(channel(all, x, y, 0) == std::max((x + y) % 256, 73), "skin slot max");
        check(channel(all, x, y) == std::max(channel(first, x, y), channel(second, x, y)),
              "merge slots after individual halos");
        check(channel(missing, x, y, 0) == 0 && channel(missing, x, y) == 0 &&
              channel(missing, x, y, 2) == 0 && channel(missing, x, y, 3) == 0,
              "unmatched face has zero coverage in every channel");
        check(channel(all, x, y, 2) == 0, "absent body skin stays zero");
        check(channel(all, x, y, 3) == std::max(channel(first, x, y, 3), channel(second, x, y, 3)),
              "eye-shadow channels merge only selected faces");
    }
    check(channel(all, 158, 180) == 0 && channel(all, 608, 300) > 0,
          "different face sizes have distinct radii");
    check(channel(first, 600, 300) == 0 && channel(second, 150, 180) == 0, "face selection");
    check(channel(all, 160, 183) == 0 && channel(all, 150, 188) == 0, "nose and cheek survive");
    check(channel(all, 155, 185) == 0, "disk corner outside radius is zero");
    check(channel(all, 181, 300) == 0 && channel(all, 121, 130) == 0, "mouth/brow not enlarged");
    check(channel(all, 180, 300) == 211 && channel(all, 120, 130) == 169, "mouth/brow cores intact");
    index = 0;
    for (int semantic : {6, 7, 8, 9, 10, 14, 15, 16})
        check(channel(all, 40 + index++ * 60, 500) >= 100 + semantic, "every feature core intact");
    for (int d = 1; d <= 12; ++d) {
        const int prev = channel(all, 600 + d - 1, 300), next = channel(all, 600 + d, 300);
        check(next < prev && prev - next < 45, "eye edge has continuous radial taper");
    }
    std::cout << "PASS two faces/selection/raw semantics/nose/cheek/disk corner/soft edge\n";
}

void bodyAndUnderEyes() {
    Bank bank(400, 400);
    for (int y = 60; y < 300; ++y) for (int x = 70; x < 330; ++x)
        bank.set(x, y, 0, 3, 255);
    for (int cx : {140, 260}) for (int y = 135; y <= 145; ++y)
        for (int x = cx - 15; x <= cx + 15; ++x) {
            bank.set(x, y, 0, 7, 255);
            bank.set(x, y, 0, 3, 0);
        }
    bank.set(180, 330, 0, 4, 173);
    bank.set(220, 330, 1, 4, 207);
    const QVector<float> boxes{0.175f, 0.15f, 0.825f, 0.75f, 0, 0, 1, 1};
    const auto first = buildPortraitMask(bank.bytes, bank.w, bank.h, boxes, faces, 0);
    const auto all = buildPortraitMask(bank.bytes, bank.w, bank.h, boxes, faces, -1);
    check(channel(first, 180, 330, 2) == 173 && channel(first, 220, 330, 2) == 0 &&
          channel(all, 220, 330, 2) == 207, "body skin blue channel and face selection");
    check(channel(first, 140, 154, 3) > 200 && channel(first, 260, 154, 3) > 200,
          "eye shadows below both actual eyes");
    check(channel(first, 140, 140, 3) == 0 && channel(first, 260, 140, 3) == 0 &&
          channel(first, 140, 110, 3) == 0 && channel(first, 200, 250, 3) == 0 &&
          channel(first, 180, 330, 3) == 0, "eye-shadow alpha excludes eye cores, forehead, mouth and body");
    std::cout << "PASS body skin B/eye-shadow A/anatomic regions/selected faces\n";
}

void tiltedUnderEyes() {
    for (double angle : {-0.6, 0.6}) {
        Bank bank(400, 400);
        const double hx = std::cos(angle), hy = std::sin(angle);
        const auto point = [&](double x, double y) { return QPointF(200 + x * hx - y * hy, 160 + x * hy + y * hx); };
        for (int y = 10; y < 390; ++y) for (int x = 10; x < 390; ++x) bank.set(x, y, 0, 3, 255);
        for (double center : {-60, 60}) {
            for (int y = 0; y < 400; ++y) for (int x = 0; x < 400; ++x) {
                const double dx = (x - 200) * hx + (y - 160) * hy - center;
                const double dy = -(x - 200) * hy + (y - 160) * hx;
                if (dx * dx / 225.0 + dy * dy / 25.0 <= 1) {
                    bank.set(x, y, 0, 7, 255); bank.set(x, y, 0, 3, 0);
                }
            }
        }
        const auto mask = buildPortraitMask(bank.bytes, 400, 400, {0.1f, 0.1f, 0.9f, 0.9f}, faces, 0);
        for (double center : {-60, 60}) {
            const auto below = point(center, 14), above = point(center, -14), core = point(center, 0);
            check(channel(mask, qRound(below.x()), qRound(below.y()), 3) > 180,
                  "tilted eye-shadow follows eye axis rather than screen vertical");
            check(channel(mask, qRound(above.x()), qRound(above.y()), 3) == 0 &&
                  channel(mask, qRound(core.x()), qRound(core.y()), 3) == 0,
                  "tilted forehead and eye core remain protected");
        }
    }
    std::cout << "PASS tilted eye-shadow axis/forehead/eye cores\n";
}

void noReliableBox() {
    Bank bank(200, 200);
    bank.set(100, 100, 0, 7, 187);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (const QVector<float> &boxes : {QVector<float>{}, {0, 0, 1}, {nan, 0, 1, 1},
                                       {0.8f, 0, 0.2f, 1}, {-100, 0, 100, 1}}) {
        const QImage mask = buildPortraitMask(bank.bytes, 200, 200, boxes, faces, -1);
        check(channel(mask, 100, 100) == 187 && channel(mask, 101, 100) == 0,
              "unreliable bbox preserves raw only");
    }
    const QImage capped = buildPortraitMask(bank.bytes, 200, 200, {0, 0, 1, 1}, faces, -1);
    check(channel(capped, 103, 100) > 0 && channel(capped, 104, 100) == 0, "radius bounded to 2% source");
    std::cout << "PASS missing/malformed/nonfinite/abnormal bbox and source radius cap\n";
}

void radialReference() {
    Bank bank(240, 200);
    struct Seed { int x, y, semantic, value; };
    const Seed seeds[]{{100, 80, 7, 255}, {102, 82, 15, 143}, {106, 80, 16, 201},
                       {0, 0, 7, 219}, {239, 199, 15, 255}, {50, 50, 16, 1}};
    for (const auto &seed : seeds) bank.set(seed.x, seed.y, 0, seed.semantic, seed.value);
    const QImage mask = buildPortraitMask(bank.bytes, bank.w, bank.h, {0, 0, 1, 1}, faces, 0);
    for (int y = 0; y < bank.h; ++y) for (int x = 0; x < bank.w; ++x) {
        double expected = 0;
        for (const auto &seed : seeds) {
            const double dx = x - seed.x, dy = y - seed.y;
            expected = std::max(expected, seed.value - 255 * (dx * dx + dy * dy) / 16);
        }
        check(std::abs(channel(mask, x, y) - qRound(expected)) <= 1, "radial max matches brute force");
    }
    std::cout << "PASS exact radial reference/overlapping soft probabilities/image edges\n";
}

void scaleConsistency() {
    double firstArea = 0, firstEffective = 0;
    for (int size : {400, 800, 1600}) {
        Bank bank(size, size);
        for (int y = 0; y < size; ++y) for (int x = 0; x < size; ++x) bank.set(x, y, 0, 3, 149);
        bank.set(size * 2 / 5, size * 2 / 5, 0, 7, 255);
        bank.set(size * 3 / 5, size * 2 / 5, 0, 16, 255);
        const QImage mask = buildPortraitMask(bank.bytes, size, size, {0.25f, 0.25f, 0.75f, 0.75f}, faces, 0);
        double area = 0, effective = 0;
        for (int y = 0; y < size; ++y) for (int x = 0; x < size; ++x) {
            area += channel(mask, x, y) / 255.0;
            effective += channel(mask, x, y, 0) / 255.0 * (1 - channel(mask, x, y) / 255.0);
        }
        area /= double(size) * size;
        effective /= double(size) * size;
        if (!firstArea) { firstArea = area; firstEffective = effective; }
        check(std::abs(area / firstArea - 1) < 0.025, "normalized protection area scales within 2.5%");
        check(std::abs(effective / firstEffective - 1) < 0.0001, "normalized effective whitening area stable");
        std::cout << "PASS scale " << size << ": protection=" << area << ", effective=" << effective << '\n';
    }
}
} // namespace

int main() {
    try {
        invalidAndEmpty();
        twoFacesAndRawSemantics();
        bodyAndUnderEyes();
        tiltedUnderEyes();
        noReliableBox();
        radialReference();
        scaleConsistency();
        std::cout << "All portrait mask synthetic checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
